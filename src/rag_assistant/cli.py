import utils.session
import asyncio
import json
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from rag_assistant.eval.baseline import (
    DEFAULT_TOLERANCE,
    BaselineNotFound,
    BaselineStale,
    compare,
    load_baseline,
    provenance_mismatch,
    save_baseline,
)
from rag_assistant.eval.golden_dataset import load_golden_dataset
from rag_assistant.backup import (
    create_backup,
    prune_backups,
    read_backup_metadata,
    restore_backup,
)
from rag_assistant.config import get_settings
from rag_assistant.graph.build_graph import build_graph
from rag_assistant.ingestion.build_index import build_index
from rag_assistant.llm import (
    get_chat_model,
    primary_chat_provider_name,
    responding_provider_name,
)
from rag_assistant.logging_conf import configure_logging
from rag_assistant.retrieval.vector_store import get_retriever
from rag_assistant.retrieval.web_search import WebSearchTool

# Graph execution alone costs ~4 Gemini calls/question (route, decompose, grade, synthesize),
# independent of whether --llm-judge adds further scoring calls -- this is the dominant,
# easy-to-underestimate cost against the 20-calls/day free-tier quota.
_GRAPH_CALLS_PER_QUESTION = 4
_LLM_JUDGE_CALLS_PER_QUESTION = 2  # Faithfulness + ResponseRelevancy, each one extra call

app = typer.Typer(help="Adaptive RAG Research Assistant")
console = Console()


@app.callback()
def callback() -> None:
    pass


@app.command()
def hello() -> None:
    """Prove end-to-end connectivity to the configured chat model (Anthropic if set, else Gemini)."""
    configure_logging()
    configured = primary_chat_provider_name()
    try:
        response = get_chat_model().invoke("Reply with a short one-sentence greeting.")
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    # Report who *answered*, not who was configured to be asked first. The two differ exactly
    # when the fallback chain fired, which is the case worth knowing about: a dead primary
    # credential otherwise hides behind a series of successful-looking commands.
    responder = responding_provider_name(response)
    console.print(f"[green]{responder or configured} says:[/green] {response.text}")
    if responder and configured.split()[0].lower() not in responder.lower():
        console.print(
            f"[yellow]Note:[/yellow] {configured} is configured as primary but did not answer -- "
            f"the fallback chain handled this request. Check that provider's credentials."
        )


@app.command()
def ingest(
    full: bool = typer.Option(
        False, "--full", help="Reset the collection and re-embed every file from scratch."
    ),
) -> None:
    """Load, chunk, embed, and index the corpus into Chroma. Incremental by default: only
    new or changed files are (re)embedded, and files removed from the corpus have their
    chunks removed too. Pass --full to force a clean rebuild."""
    configure_logging()
    try:
        result = build_index(incremental=not full)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]Indexed[/green] {result.indexed_chunks} chunks across "
        f"{result.changed_files} changed file(s); {result.skipped_files} unchanged file(s) "
        f"skipped; {result.removed_files} removed file(s) cleaned up."
    )


@app.command()
def retrieve(question: str, k: int = 4) -> None:
    """Debug command: run a raw vector-store retrieval for a question."""
    configure_logging()
    try:
        docs = get_retriever(k=k).invoke(question)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    if not docs:
        console.print("[yellow]No results.[/yellow]")
        return
    for i, doc in enumerate(docs, start=1):
        console.print(f"[bold]{i}. {doc.metadata.get('source', 'unknown')}[/bold]")
        console.print(doc.page_content[:200] + ("..." if len(doc.page_content) > 200 else ""))
        console.print()


@app.command()
def search(query: str, max_results: int = 5) -> None:
    """Debug command: run a raw DuckDuckGo web search for a query."""
    configure_logging()
    try:
        results = WebSearchTool().search(query, max_results=max_results)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    if not results:
        console.print("[yellow]No results.[/yellow]")
        return
    for i, doc in enumerate(results, start=1):
        title = doc.metadata.get("title", "unknown")
        url = doc.metadata.get("url", "")
        console.print(f"[bold]{i}. {title}[/bold] ({url})")
        console.print(doc.content[:200] + ("..." if len(doc.content) > 200 else ""))
        console.print()


@app.command(name="loadtest")
def loadtest_(
    url: str = typer.Option("http://127.0.0.1:8000", help="Base URL of a running server."),
    path: str = typer.Option("/health", help="Path to hit."),
    requests: int = typer.Option(200, help="Total requests to send."),
    concurrency: int = typer.Option(10, help="Requests in flight at once."),
    question: str | None = typer.Option(
        None, help="Send this question to /api/v1/research instead (costs LLM calls)."
    ),
    api_key: str | None = typer.Option(None, help="X-API-Key, if the server requires one."),
) -> None:
    """Measure latency and throughput under concurrency against a running server.

    Defaults to /health, which exercises the HTTP stack, middleware chain and event loop for
    free. Passing --question points it at the research endpoint instead, which costs several
    LLM calls per request -- the estimate is printed before anything is sent.
    """
    configure_logging()
    method, payload = "GET", None
    target = path
    if question:
        method, target = "POST", "/api/v1/research"
        payload = {"question": question, "save": False}
        console.print(
            f"[yellow]This sends {requests} research requests -- roughly "
            f"{requests * _GRAPH_CALLS_PER_QUESTION} model calls. Ctrl-C now if that isn't "
            f"what you want.[/yellow]"
        )

    headers = {"X-API-Key": api_key} if api_key else None
    console.print(f"[bold]{method} {url}{target}[/bold] x{requests} at concurrency {concurrency}")

    import asyncio

    from rag_assistant.loadtest import run_load_test

    result = asyncio.run(
        run_load_test(
            base_url=url,
            path=target,
            method=method,
            total_requests=requests,
            concurrency=concurrency,
            payload=payload,
            headers=headers,
        )
    )

    summary = result.summary()
    table = Table(title="Load test")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    for key in ("total_requests", "concurrency", "wall_seconds", "throughput_rps", "error_rate"):
        table.add_row(key, str(summary[key]))
    for key in ("p50_ms", "p95_ms", "p99_ms", "max_ms"):
        table.add_row(key, str(summary[key]))
    table.add_row("status_counts", str(summary["status_counts"]))
    console.print(table)

    if result.errors:
        console.print(
            f"[red]{len(result.errors)} connection error(s)[/red]; first: {result.errors[0]}"
        )
    if summary["error_rate"] > 0:
        raise typer.Exit(code=1)


@app.command()
def backup(
    output: Path | None = typer.Option(None, help="Directory to write the archive into."),
    keep: int = typer.Option(0, help="Delete all but this many newest archives (0 = keep all)."),
) -> None:
    """Snapshot the Chroma index, the ingestion manifest, the conversation database, and the
    corpus into one timestamped archive. SQLite files are captured with SQLite's online backup
    API, so the archive is consistent even if the server is running."""
    configure_logging()
    try:
        archive = create_backup(output_dir=output)
    except Exception as exc:
        console.print(f"[red]Backup failed: {exc}[/red]")
        raise typer.Exit(code=1) from exc

    metadata = read_backup_metadata(archive)
    size_mb = archive.stat().st_size / (1024 * 1024)
    console.print(f"[green]Wrote[/green] {archive} ({size_mb:.1f} MB)")
    console.print(
        f"  {metadata.indexed_sources} indexed source(s), {metadata.corpus_files} corpus file(s), "
        f"{metadata.conversations} conversation(s), embeddings={metadata.embedding_model}"
    )

    if keep:
        removed = prune_backups(archive.parent, keep=keep)
        if removed:
            console.print(f"[yellow]Pruned {len(removed)} older archive(s).[/yellow]")


@app.command()
def restore(
    archive: Path = typer.Argument(..., help="Backup archive produced by `backup`."),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
    discard_previous: bool = typer.Option(
        False, "--discard-previous", help="Delete the current data instead of moving it aside."
    ),
) -> None:
    """Replace the index and corpus with a backup's contents.

    The current data is moved aside (not deleted) unless --discard-previous, and the swap
    happens only after the archive extracts cleanly -- a corrupt archive fails with the live
    data untouched.
    """
    configure_logging()
    if not archive.exists():
        console.print(f"[red]No such archive: {archive}[/red]")
        raise typer.Exit(code=1)

    try:
        metadata = read_backup_metadata(archive)
    except Exception as exc:
        console.print(f"[red]Not a readable rag-assistant backup: {exc}[/red]")
        raise typer.Exit(code=1) from exc

    console.print(f"[bold]Archive:[/bold] {archive}")
    console.print(f"  created {metadata.created_at}")
    console.print(
        f"  {metadata.indexed_sources} indexed source(s), {metadata.corpus_files} corpus file(s), "
        f"{metadata.conversations} conversation(s)"
    )
    console.print(f"  embeddings: {metadata.embedding_model}")

    if not yes:
        settings = get_settings()
        console.print(
            f"\n[yellow]This replaces {settings.chroma_persist_dir} and {settings.corpus_dir}."
            "[/yellow]"
        )
        typer.confirm("Continue?", abort=True)

    try:
        result = restore_backup(archive, keep_previous=not discard_previous)
    except Exception as exc:
        console.print(f"[red]Restore failed (live data left in place): {exc}[/red]")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Restored[/green] index={result.restored_chroma} corpus={result.restored_corpus}"
    )
    if result.previous_kept_at:
        console.print(f"  previous data kept alongside it in {result.previous_kept_at}")
    if result.embedding_model_changed:
        # Restoring an index built with a different embedding model is the silent-corruption
        # case index_metadata.py exists to catch -- say so now rather than let /ready say it.
        console.print(
            f"[red]Warning:[/red] this backup was built with embeddings "
            f"{metadata.embedding_model!r} but {get_settings().embedding_model_name!r} is "
            f"configured. /ready will report unavailable until you re-index with "
            f"`rag-assistant ingest --full` or restore the previous model setting."
        )
    console.print(
        "[yellow]Restart the server[/yellow] -- the index, BM25 and conversation "
        "caches are process-local and still hold pre-restore state."
    )


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Run the FastAPI server exposing POST /research."""
    import uvicorn

    configure_logging()
    uvicorn.run("rag_assistant.api:app", host=host, port=port, reload=reload)


@app.command()
def mcp() -> None:
    """Run the MCP server over stdio, exposing the research pipeline as tools for MCP
    clients (Claude Desktop, Claude Code, agent frameworks). Configure the client to launch
    this command; logs go to stderr so the protocol stream on stdout stays clean."""
    configure_logging()
    from rag_assistant.mcp_server import run

    run()


@app.command()
def ask(question: str) -> None:
    """Run the full adaptive research graph on a question."""
    configure_logging()
    try:
        # The graph's LLM-bound nodes are coroutines, so it is driven through `ainvoke`.
        # `asyncio.run` is the whole event loop for a one-shot CLI command: there is nothing
        # else to share it with, and it keeps this a plain synchronous Typer command.
        result = asyncio.run(
            build_graph().ainvoke({"question": question}, config={"recursion_limit": 50})
        )
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    console.print(Markdown(result["research_report"]))


@app.command(name="eval")
def eval_(
    llm_judge: bool = False,
    limit: int = 3,
    output: Path | None = None,
    check: bool = typer.Option(
        False,
        "--check",
        help="Compare against the recorded baseline and exit non-zero on regression.",
    ),
    record_baseline: bool = typer.Option(
        False, "--record-baseline", help="Overwrite the baseline with this run's scores."
    ),
    tolerance: float = typer.Option(
        DEFAULT_TOLERANCE, help="How far a metric may fall below baseline before --check fails."
    ),
    dataset: Path | None = typer.Option(
        None, help="Golden dataset to run. Defaults to the sample-corpus set CI gates on."
    ),
    baseline_path: Path | None = typer.Option(
        None,
        "--baseline",
        help="Baseline to record to or check against. Each dataset needs its own: scores "
        "are only comparable against a baseline recorded on the same questions and corpus.",
    ),
) -> None:
    """Run the RAGAS eval harness against the golden dataset. `limit` defaults to 3 (not the
    full dataset) because graph execution alone costs ~4 chat-model calls/question -- the
    primary quota lever when running on the Gemini free tier, independent of --llm-judge
    which only adds further scoring calls."""
    configure_logging()

    provider = primary_chat_provider_name()
    graph_calls = limit * _GRAPH_CALLS_PER_QUESTION
    judge_calls = limit * _LLM_JUDGE_CALLS_PER_QUESTION if llm_judge else 0
    total = graph_calls + judge_calls
    quota_note = (
        " against the 20/day free-tier quota"
        if provider == "Gemini"
        else " (Gemini free-tier"
        " quota no longer applies since Anthropic is primary; embeddings still call Gemini"
        " separately)"
    )
    console.print(
        f"[yellow]Estimated {provider} calls: ~{graph_calls} for graph execution"
        + (f" + ~{judge_calls} for LLM-judge scoring" if llm_judge else "")
        + f" = ~{total} total{quota_note}.[/yellow]"
    )

    from rag_assistant.eval.run_eval import compute_metrics, run_eval

    try:
        results, eval_result = run_eval(limit=limit, llm_judge=llm_judge, dataset_path=dataset)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    table = Table(title="Golden question checks")
    table.add_column("Question")
    table.add_column("Category")
    table.add_column("Route")
    table.add_column("Sources")
    for r in results:
        route_cell = (
            f"{r.actual_route} ({'✓' if r.route_match else '✗ expected ' + r.expected_route})"
        )
        if r.expected_sources:
            sources_cell = "✓" if r.source_overlap else f"✗ expected {r.expected_sources}"
        else:
            # Nothing to retrieve: the check is whether it correctly declined to cite.
            sources_cell = "✓ abstained" if r.citation_count == 0 else f"✗ cited {r.citation_count}"
        table.add_row(r.question, r.category, route_cell, sources_cell)
    console.print(table)

    deterministic = compute_metrics(results)
    scores = deterministic.gated_scores()
    console.print("[bold]Retrieval metrics (deterministic):[/bold]")
    for name, value in scores.items():
        console.print(f"  {name}: {value:.3f}")

    ragas_metrics = eval_result.to_pandas().mean(numeric_only=True).to_dict()
    console.print("[bold]RAGAS metrics:[/bold]", ragas_metrics)

    if output:
        output.write_text(
            json.dumps(
                {
                    "results": [r.__dict__ for r in results],
                    "retrieval_metrics": scores,
                    "ragas_metrics": ragas_metrics,
                },
                indent=2,
            )
        )
        console.print(f"[green]Wrote results to {output}[/green]")

    if record_baseline:
        written = save_baseline(deterministic, baseline_path)
        console.print(f"[green]Recorded baseline to {written}[/green]")

    if check:
        # A partial run can't be compared against a whole-dataset baseline: --limit 3 scores
        # three questions, and whether those three are the easy ones is luck, not quality.
        dataset_size = len(load_golden_dataset(dataset))
        if limit < dataset_size:
            console.print(
                f"[red]--check needs the full dataset ({dataset_size} questions); "
                f"--limit is {limit}. Re-run with --limit {dataset_size}.[/red]"
            )
            raise typer.Exit(code=2)

        try:
            baseline = load_baseline(baseline_path)
        except (BaselineNotFound, BaselineStale) as exc:
            # Exit 2, distinct from the exit 1 a real regression produces: "the gate could not
            # run" and "the gate ran and failed" call for completely different responses, and
            # a shared exit code makes a misconfiguration look like a quality regression.
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=2) from exc

        mismatch = provenance_mismatch(baseline_path)
        if mismatch:
            console.print(
                f"[yellow]Note: this run used different models than the baseline "
                f"({mismatch}). A difference here is not necessarily a regression.[/yellow]"
            )

        comparison = compare(deterministic, baseline, tolerance=tolerance)
        gate = Table(title=f"Baseline comparison (tolerance {tolerance:.2f})")
        gate.add_column("Metric")
        gate.add_column("Baseline", justify="right")
        gate.add_column("Current", justify="right")
        gate.add_column("Delta", justify="right")
        for c in comparison.comparisons:
            marker = "[red]REGRESSED[/red]" if c.regressed else "[green]ok[/green]"
            gate.add_row(
                c.name, f"{c.baseline:.3f}", f"{c.current:.3f}", f"{c.delta:+.3f} {marker}"
            )
        console.print(gate)

        if not comparison.passed:
            names = ", ".join(c.name for c in comparison.regressions)
            console.print(f"[red]Eval gate failed -- regressed: {names}[/red]")
            raise typer.Exit(code=1)
        console.print("[green]Eval gate passed.[/green]")


@app.command()
def labels(
    relabel: str | None = typer.Option(
        None, help="Re-describe this source from the text already in the index (no re-parse)."
    ),
    set_to: str | None = typer.Option(
        None, "--set", help="Use this exact label instead of asking the model."
    ),
) -> None:
    """Show the one-line label each indexed document carries, and fix a wrong one.

    The label prefixes every chunk of its document and is what the router reads to decide
    whether a question belongs to the local corpus -- so it is worth being able to see them."""
    configure_logging()
    from rag_assistant.ingestion.build_index import relabel_source
    from rag_assistant.ingestion.manifest import load_manifest

    from rag_assistant.ingestion.generations import active_index_dir

    persist_dir = active_index_dir()
    if relabel:
        try:
            new = relabel_source(relabel, persist_dir, label=set_to)
        except KeyError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from exc
        console.print(f"[green]{relabel}[/green] -> {new!r}")
        console.print(
            "[yellow]The router sees this now; retrieval sees it after that file is "
            "re-indexed, since the label is baked into its stored chunks.[/yellow]"
        )
        return

    manifest = load_manifest(persist_dir)
    table = Table(title="Document labels")
    table.add_column("Source")
    table.add_column("Label")
    for source in sorted(manifest):
        description = manifest[source].get("description")
        table.add_row(source, description or "[dim]none -- router sees the filename[/dim]")
    console.print(table)


@app.command()
def feedback(
    export: bool = typer.Option(
        False, "--export", help="Append downvoted questions to the eval candidates file."
    ),
    owner: str = typer.Option("public", help="Tenant whose feedback to read."),
    limit: int = typer.Option(100, help="How many recent feedback rows to consider."),
) -> None:
    """Show answer ratings, and turn the downvoted questions into eval-dataset candidates.

    The gate measures regressions against a fixed set of questions, which is what makes it a
    regression test and what makes it go stale -- it cannot tell you the set stopped
    resembling what people actually ask. Downvotes are the one signal here that comes from a
    human, and this is what consumes them."""
    configure_logging()
    from rag_assistant.conversations import store as conversations_store
    from rag_assistant.eval.golden_dataset import export_feedback_candidates

    summary = conversations_store.feedback_summary(owner=owner)
    console.print(
        f"[bold]{summary['up']}[/bold] up, [bold]{summary['down']}[/bold] down"
        + (
            f" ({summary['satisfaction']:.0%} satisfaction)"
            if summary.get("satisfaction") is not None
            else ""
        )
    )

    rows = [
        {
            "question": row.question,
            "route": row.route,
            "note": row.note,
            "confidence_score": row.confidence_score,
        }
        for row in conversations_store.list_feedback(owner=owner, limit=limit)
        if row.rating == "down"
    ]
    if not rows:
        console.print("[dim]No downvoted answers to review.[/dim]")
        return

    table = Table(title="Downvoted questions")
    table.add_column("Question")
    table.add_column("Route")
    table.add_column("Confidence")
    for row in rows:
        confidence = row["confidence_score"]
        table.add_row(
            row["question"][:90],
            row["route"] or "[dim]-[/dim]",
            f"{confidence:.2f}" if confidence is not None else "[dim]-[/dim]",
        )
    console.print(table)

    if not export:
        console.print("[dim]Re-run with --export to queue these for the golden dataset.[/dim]")
        return

    path, written, skipped = export_feedback_candidates(rows)
    console.print(
        f"[green]{written}[/green] candidate(s) appended to {path}"
        + (f", {skipped} already known" if skipped else "")
    )
    console.print(
        "[yellow]Each row needs a ground truth, reference contexts and expected sources "
        "before it belongs in the dataset. They are left blank deliberately: filling them "
        "from the answer that was downvoted would make the gate defend the bug.[/yellow]"
    )


@app.command(name="delete")
def delete_(
    source: str = typer.Argument(
        ..., help="Manifest source key, as `rag-assistant labels` lists it."
    ),
    owner: str = typer.Option(
        "public", help="Tenant that owns it. Tenant files are keyed `_t/<owner>/<file>`."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
) -> None:
    """Remove one indexed document: its chunks, parent sections, manifest entry and file.

    The CLI counterpart of `DELETE /api/v1/sources/{source}`, for the cases that never come
    through the API -- a document pulled after a takedown request, or one whose parse was bad
    enough that re-ingesting it would only reproduce the problem."""
    configure_logging()
    from rag_assistant import tenancy

    if not yes:
        typer.confirm(
            f"Delete {source!r} (owner {owner!r}) from the index and the corpus?", abort=True
        )
    try:
        result = tenancy.purge_source(source, owner)
    except tenancy.SourceNotFound:
        console.print(
            f"[red]No indexed source {source!r} owned by {owner!r}.[/red] "
            "Run `rag-assistant labels` to see what is indexed."
        )
        raise typer.Exit(code=1) from None

    console.print(
        f"[green]Removed[/green] {result.source}: {result.chunks} chunk(s)"
        + (", corpus file deleted" if result.file_removed else ", no corpus file on disk")
    )


reindex_app = typer.Typer(
    help="Rebuild the index beside the serving one and switch to it without downtime."
)
app.add_typer(reindex_app, name="reindex")


@reindex_app.command(name="status")
def reindex_status() -> None:
    """List index generations: which serves, which is the rollback target, and what built
    each one."""
    configure_logging()
    from rag_assistant.ingestion.reindex import describe_generations

    table = Table(title="Index generations")
    for column in ("generation", "state", "embedding model", "sources", "chunks", "notes"):
        table.add_column(column)
    for info in describe_generations():
        state = "serving" if info.active else "rollback target" if info.previous else ""
        table.add_row(
            info.generation or "legacy",
            state,
            info.embedding_model or "(none recorded)",
            str(info.sources),
            str(info.chunks),
            "; ".join(info.notes),
        )
    console.print(table)


@reindex_app.command(name="build")
def reindex_build(
    embedding_model: str = typer.Option(
        None,
        help="Model to embed with, as the index records it: `models/gemini-embedding-001`, "
        "`openai/text-embedding-3-large`, `local/nomic-embed-text`. Defaults to the "
        "configured EMBEDDING_PROVIDER's model.",
    ),
    from_corpus: bool = typer.Option(
        False,
        "--from-corpus",
        help="Re-parse every file instead of re-embedding the text already indexed. Repeats "
        "every vision and description call; needed only when the text itself must change.",
    ),
    activate_after: bool = typer.Option(
        False, "--activate", help="Switch to the new generation as soon as it is built."
    ),
) -> None:
    """Build a new index generation beside the serving one. Serving is unaffected.

    With embedded Chroma the API process holds the index open, so run this while the server
    is stopped, or use POST /api/v1/admin/index/reindex instead. With Chroma server mode or
    pgvector it is safe to run alongside a live deployment."""
    configure_logging()
    from rag_assistant.ingestion.reindex import activate, build_generation

    result = build_generation(
        embedding_model=embedding_model,
        from_corpus=from_corpus,
        on_progress=lambda message: console.print(f"  {message}"),
    )
    console.print(
        f"[green]Built[/green] {result.generation} with {result.embedding_model}: "
        f"{result.sources} source(s), {result.chunks} chunk(s) in {result.seconds}s"
    )
    if activate_after:
        activate(result.generation)
        console.print(f"[green]Now serving[/green] {result.generation}")
    else:
        console.print(f"Activate with: rag-assistant reindex activate {result.generation}")


@reindex_app.command(name="activate")
def reindex_activate(generation: str) -> None:
    """Catch a built generation up with the corpus and make it the one that serves. Every
    replica switches within INDEX_POINTER_POLL_SECONDS."""
    configure_logging()
    from rag_assistant.ingestion.reindex import ReindexError, activate

    try:
        pointer = activate("" if generation == "legacy" else generation)
    except (ReindexError, ValueError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]Serving[/green] {pointer.generation or 'legacy'} "
        f"(previously {pointer.previous or 'legacy'}; `rag-assistant reindex rollback` undoes this)"
    )


@reindex_app.command(name="rollback")
def reindex_rollback() -> None:
    """Switch back to the generation that served before the last activation."""
    configure_logging()
    from rag_assistant.ingestion.reindex import ReindexError, rollback

    try:
        pointer = rollback()
    except ReindexError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]Serving[/green] {pointer.generation or 'legacy'} again")


@reindex_app.command(name="gc")
def reindex_gc(
    keep_previous: bool = typer.Option(
        True, help="Keep the rollback target. Without it, rollback is no longer possible."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
) -> None:
    """Delete generations that neither serve nor are the rollback target."""
    configure_logging()
    from rag_assistant.ingestion.reindex import garbage_collect

    doomed = garbage_collect(keep_previous=keep_previous, dry_run=True)
    if not doomed:
        console.print("Nothing to delete.")
        return
    if not yes:
        typer.confirm(f"Delete generation(s) {', '.join(doomed)}?", abort=True)
    garbage_collect(keep_previous=keep_previous)
    console.print(f"[green]Deleted[/green] {', '.join(doomed)}")


connectors_app = typer.Typer(help="Sync documents from Confluence, Google Drive and file shares.")
app.add_typer(connectors_app, name="connectors")


@connectors_app.command(name="list")
def connectors_list() -> None:
    """Show every configured connector and what its last sync did."""
    configure_logging()
    import datetime

    from rag_assistant.connectors.base import load_connector_configs
    from rag_assistant.connectors.sync import connector_status

    table = Table(title="Connectors")
    for column in ("name", "type", "tenant", "documents", "last success", "last outcome"):
        table.add_column(column)
    for config in load_connector_configs():
        status = connector_status(config)
        last = status["last_success_at"]
        table.add_row(
            config.name,
            config.type,
            config.owner,
            str(status["documents"]),
            datetime.datetime.fromtimestamp(last).isoformat(timespec="seconds")
            if last
            else "never",
            (status["last_run"] or {}).get("outcome", "-"),
        )
    console.print(table)


@connectors_app.command(name="sync")
def connectors_sync(
    name: str = typer.Argument(None, help="One connector; omit to sync them all."),
    due: bool = typer.Option(
        False, "--due", help="Only connectors whose interval has elapsed (for cron)."
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Apply deletions even past CONNECTOR_MAX_DELETE_FRACTION. Use after confirming "
        "the documents really were deleted at the source.",
    ),
) -> None:
    """Mirror connectors into their tenants' corpora and re-index what changed."""
    configure_logging()
    from rag_assistant.connectors.base import load_connector_configs
    from rag_assistant.connectors.sync import SyncInProgress, connector_status, sync_connector

import utils.transport
    configs = load_connector_configs()
    if name:
        configs = [c for c in configs if c.name == name]
        if not configs:
            console.print(f"[red]No connector named {name!r}.[/red]")
            raise typer.Exit(code=1)
    exit_code = 0
    for config in configs:
        if due and not connector_status(config)["due"]:
            continue
        try:
            result = sync_connector(config, force=force)
        except SyncInProgress:
            console.print(f"[yellow]{config.name}: already syncing elsewhere; skipped[/yellow]")
            continue
        colour = {"ok": "green", "partial": "yellow"}.get(result.outcome, "red")
        console.print(
            f"[{colour}]{config.name}: {result.outcome}[/{colour}] -- listed {result.listed}, "
            f"added {result.added}, updated {result.updated}, deleted {result.deleted}, "
            f"permissions {result.permissions_changed}, failed {len(result.failed)}"
        )
        if result.error:
            console.print(f"  {result.error}")
        if result.outcome in ("error", "refused"):
            exit_code = 1
    raise typer.Exit(code=exit_code)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
