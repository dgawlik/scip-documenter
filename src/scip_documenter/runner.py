"""Main Init -> Loop -> Finish orchestrator for scip-documenter."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from scip_documenter.config import (
    DEFAULT_MODELS,
    SUGGESTED_MODELS,
    ConfigError,
    RunConfig,
    detect_available_providers,
    resolve_provider_and_key,
)
from scip_documenter.discovery import discover_source_files
from scip_documenter.git_ops import GitError, GitManager
from scip_documenter.harness.base import AgentHarness, create_harness
from scip_documenter.language import detect_file_language, detect_project_languages
from scip_documenter.models import FileResult, RunSummary, TokenUsage
from scip_documenter.prompts import (
    build_file_user_prompt,
    build_system_prompt,
    load_scip_reader_skill,
)
from scip_documenter.scip_client import ScipClient, ScipError, find_scip_file
from scip_documenter.tools import FileToolExecutor
from scip_documenter.ui import TerminalUI

HarnessFactory = Callable[[RunConfig], AgentHarness]


def _default_harness_factory(config: RunConfig) -> AgentHarness:
    return create_harness(
        provider=config.provider,
        model=config.model,
        api_key=config.api_key,
        max_turns=config.max_turns,
        base_url=config.base_url,
    )


def _detect_line_ending(raw_bytes: bytes) -> str:
    return "\r\n" if b"\r\n" in raw_bytes else "\n"


def document_single_file(
    relative_path: str,
    language: str,
    primary_language: str,
    config: RunConfig,
    scip_client: ScipClient,
    git: GitManager,
    skill_text: str,
    harness_factory: HarnessFactory,
) -> FileResult:
    """Run a freshly initialized harness for a single file and commit its changes."""
    started = time.perf_counter()
    abs_path = (config.project_root / relative_path).resolve()

    try:
        raw_bytes = abs_path.read_bytes()
        line_ending = _detect_line_ending(raw_bytes)
        file_content = raw_bytes.decode("utf-8", errors="replace")

        dep_context = scip_client.build_file_context(relative_path)
        system_prompt = build_system_prompt(
            language=language,
            primary_project_language=primary_language,
            skill_text=skill_text,
        )
        user_prompt = build_file_user_prompt(
            relative_path=relative_path,
            language=language,
            file_content=file_content,
            dep_context=dep_context,
        )

        # Fresh tool executor & fresh programmatic harness per file.
        executor = FileToolExecutor(
            project_root=config.project_root,
            target_relative_path=relative_path,
            scip_client=scip_client,
            original_line_ending=line_ending,
        )
        harness = harness_factory(config)
        harness_res = harness.run(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            executor=executor,
        )

        commit_sha: str | None = None
        if harness_res.file_written:
            commit_sha = git.commit_file(relative_path)

        status = "documented" if commit_sha else "unchanged"
        return FileResult(
            relative_path=relative_path,
            language=language,
            status=status,
            usage=harness_res.usage,
            commit_sha=commit_sha,
            elapsed_seconds=time.perf_counter() - started,
            summary=harness_res.summary,
        )
    except Exception as exc:  # noqa: BLE001 - isolate per-file failures so loop continues
        return FileResult(
            relative_path=relative_path,
            language=language,
            status="failed",
            usage=TokenUsage(),
            elapsed_seconds=time.perf_counter() - started,
            error=str(exc),
        )


def run_documenter(
    config: RunConfig,
    ui: TerminalUI | None = None,
    harness_factory: HarnessFactory | None = None,
    scip_executable: str | None = None,
) -> tuple[int, RunSummary | None]:
    """Execute the full Init -> Loop -> Finish pipeline.

    Returns `(exit_code, RunSummary | None)`.
    """
    terminal = ui or TerminalUI()
    factory = harness_factory or _default_harness_factory
    terminal.print_banner()

    # ── Init Phase ──────────────────────────────────────────────────────────
    project_root = config.project_root
    if not project_root.is_dir():
        terminal.print_error("Invalid Directory", f"Project directory does not exist: {project_root}")
        return 1, None

    scip_path = find_scip_file(project_root, config.scip_path)
    if scip_path is None:
        expected = str(config.scip_path) if config.scip_path else "*.scip"
        terminal.print_error(
            "SCIP Index Not Found",
            f"No SCIP index file ({expected}) was found in {project_root}.\n"
            "Run a SCIP indexer for your project first, then run scip-documenter from the project root.",
        )
        return 1, None

    git = GitManager(project_root)
    if not git.has_git_catalog():
        terminal.print_error(
            "Git Repository Not Found",
            f"No .git catalog was found in {project_root}.\n"
            "Initialize a git repository before running scip-documenter.",
        )
        return 1, None

    if git.has_uncommitted_changes():
        terminal.print_warning(
            "Working tree has uncommitted tracked changes. Only files documented by "
            "scip-documenter will be staged and committed (one commit per file)."
        )

    terminal.print_info(f"Unpacking SCIP index [bold]{scip_path.name}[/bold] via scip-reader...")
    with ScipClient(project_root, scip_path, executable=scip_executable) as scip_client:
        try:
            index_info = scip_client.unpack()
        except ScipError as exc:
            terminal.print_error("SCIP Unpack Failed", str(exc))
            return 1, None

        source_files = discover_source_files(
            project_root=project_root,
            indexed_files=index_info.indexed_files,
            git=git,
            include_patterns=config.include_patterns or None,
            exclude_patterns=config.exclude_patterns or None,
        )
        if config.max_files is not None:
            source_files = source_files[: config.max_files]

        if not source_files:
            terminal.print_error(
                "No Source Files Found",
                f"No documentable source files were found in {project_root}.",
            )
            return 1, None

        scip_doc_langs = scip_client.get_document_languages()
        primary_language, lang_counts = detect_project_languages(
            source_files=source_files,
            scip_language_counts=index_info.languages,
        )

        current_branch = git.current_branch()
        target_branch = config.branch_name or git.default_branch_name()
        indexer_label = (
            f"{index_info.tool_name} {index_info.tool_version}".strip()
            if index_info.tool_name
            else ""
        )

        # Interactive provider & model selection when not explicitly passed on CLI.
        if not config.yes and not config.dry_run:
            if not config.provider_explicit:
                chosen_provider = terminal.select_provider(
                    default_provider=config.provider,
                    available_providers=detect_available_providers(project_root=project_root),
                )
                if chosen_provider != config.provider:
                    try:
                        _, chosen_key = resolve_provider_and_key(
                            chosen_provider,
                            project_root=project_root,
                        )
                    except ConfigError as exc:
                        terminal.print_error("API Key Missing", str(exc))
                        return 1, None
                    config.provider = chosen_provider
                    config.api_key = chosen_key
                    if not config.model_explicit:
                        config.model = DEFAULT_MODELS[chosen_provider]

            if not config.model_explicit:
                config.model = terminal.select_model(
                    provider=config.provider,
                    default_model=config.model,
                    suggested_models=SUGGESTED_MODELS[config.provider],
                )

        terminal.print_init_summary(
            project_root=project_root,
            scip_path=scip_path,
            scip_size_bytes=index_info.scip_size_bytes,
            file_count=len(source_files),
            primary_language=primary_language,
            language_counts=lang_counts,
            current_branch=current_branch,
            target_branch=target_branch,
            provider=config.provider,
            model=config.model,
            concurrency=config.concurrency,
            indexer_tool=indexer_label,
        )

        if config.dry_run:
            terminal.print_success("Dry run complete. No branch created and no files modified.")
            return 0, None

        if not config.yes and not terminal.confirm_proceed():
            terminal.print_info("Aborted by user. No branch was created and no files were modified.")
            return 0, None

        try:
            git.create_and_checkout_branch(target_branch)
        except GitError as exc:
            terminal.print_error("Git Branch Creation Failed", str(exc))
            return 1, None

        terminal.print_success(f"Checked out new branch [bold green]{target_branch}[/bold green]")

        # ── Loop Phase ──────────────────────────────────────────────────────
        skill_text = load_scip_reader_skill(project_root)
        run_started = time.perf_counter()
        summary = RunSummary(
            project_root=project_root,
            scip_path=scip_path,
            scip_size_bytes=index_info.scip_size_bytes,
            branch_name=target_branch,
            provider=config.provider,
            model=config.model,
            primary_language=primary_language,
            total_files=len(source_files),
        )

        file_langs = {
            rel: detect_file_language(rel, scip_doc_langs) for rel in source_files
        }

        with terminal.create_progress() as progress:
            task_id = progress.add_task("Documenting files", total=len(source_files))

            if config.concurrency <= 1:
                for rel in source_files:
                    progress.update(task_id, description=f"Documenting {Path(rel).name}")
                    result = document_single_file(
                        relative_path=rel,
                        language=file_langs[rel],
                        primary_language=primary_language,
                        config=config,
                        scip_client=scip_client,
                        git=git,
                        skill_text=skill_text,
                        harness_factory=factory,
                    )
                    summary.results.append(result)
                    summary.total_usage.add(result.usage)
                    terminal.print_file_result(result, progress=progress)
                    progress.advance(task_id, 1)
            else:
                progress.update(
                    task_id,
                    description=f"Documenting ({config.concurrency} workers)",
                )
                with ThreadPoolExecutor(max_workers=config.concurrency) as pool:
                    future_map = {
                        pool.submit(
                            document_single_file,
                            rel,
                            file_langs[rel],
                            primary_language,
                            config,
                            scip_client,
                            git,
                            skill_text,
                            factory,
                        ): rel
                        for rel in source_files
                    }
                    for fut in as_completed(future_map):
                        result = fut.result()
                        summary.results.append(result)
                        summary.total_usage.add(result.usage)
                        terminal.print_file_result(result, progress=progress)
                        progress.advance(task_id, 1)

            progress.update(task_id, description="Documentation complete")

        summary.elapsed_seconds = time.perf_counter() - run_started

    # ── Finish Phase ────────────────────────────────────────────────────────
    terminal.print_finish_summary(summary)
    exit_code = 0 if summary.failed_count == 0 else 1
    return exit_code, summary
