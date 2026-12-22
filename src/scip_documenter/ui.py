"""Rich terminal UI for scip-documenter."""

from __future__ import annotations

from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.prompt import Confirm, Prompt
from rich.table import Table
from rich.text import Text

from scip_documenter import __version__
from scip_documenter.config import DEFAULT_MODELS
from scip_documenter.models import FileResult, ProviderName, RunSummary
from scip_documenter.pricing import format_bytes


class TerminalUI:
    """Pretty-printed, colored console interface backed by Rich."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def print_banner(self) -> None:
        title = Text("scip-documenter", style="bold cyan")
        subtitle = Text(f" v{__version__}  •  SCIP-Powered API Documentation Generator", style="dim")
        header = Text.assemble(title, subtitle)
        self.console.print(
            Panel(
                header,
                border_style="cyan",
                box=box.ROUNDED,
                padding=(0, 2),
            )
        )

    def print_error(self, title: str, message: str) -> None:
        self.console.print(
            Panel(
                f"[bold red]{message}[/bold red]",
                title=f"[bold red]✗ {title}[/bold red]",
                border_style="red",
                box=box.ROUNDED,
            )
        )

    def print_warning(self, message: str) -> None:
        self.console.print(f"[bold yellow]⚠ Warning:[/bold yellow] {message}")

    def print_info(self, message: str) -> None:
        self.console.print(f"[cyan]ℹ[/cyan] {message}")

    def print_success(self, message: str) -> None:
        self.console.print(f"[bold green]✓[/bold green] {message}")

    def print_init_summary(
        self,
        project_root: Path,
        scip_path: Path,
        scip_size_bytes: int,
        file_count: int,
        primary_language: str,
        language_counts: dict[str, int],
        current_branch: str,
        target_branch: str,
        provider: ProviderName,
        model: str,
        concurrency: int,
        indexer_tool: str = "",
    ) -> None:
        table = Table(show_header=False, box=box.SIMPLE, pad_edge=False)
        table.add_column("Field", style="bold cyan", no_wrap=True)
        table.add_column("Value", style="white")

        rel_scip = scip_path.name
        try:
            rel_scip = scip_path.relative_to(project_root).as_posix()
        except ValueError:
            rel_scip = str(scip_path)

        lang_breakdown = ", ".join(
            f"{lang} ({cnt})" for lang, cnt in list(language_counts.items())[:5]
        )
        lang_display = (
            f"[bold magenta]{primary_language}[/bold magenta]  [dim]({lang_breakdown})[/dim]"
            if lang_breakdown
            else f"[bold magenta]{primary_language}[/bold magenta]"
        )

        table.add_row("Project Root", str(project_root))
        table.add_row(
            "SCIP Index",
            f"[green]{rel_scip}[/green]  ([bold]{format_bytes(scip_size_bytes)}[/bold])"
            + (f"  [dim]via {indexer_tool}[/dim]" if indexer_tool else ""),
        )
        table.add_row("Source Files", f"[bold yellow]{file_count}[/bold yellow] file(s) discovered recursively")
        table.add_row("Language", lang_display)
        table.add_row(
            "Git Branch",
            f"[dim]{current_branch}[/dim] → [bold green]{target_branch}[/bold green]",
        )
        table.add_row(
            "LLM Harness",
            f"[bold blue]{provider}[/bold blue] / [bold]{model}[/bold]  "
            f"[dim](fresh per file, concurrency={concurrency})[/dim]",
        )

        self.console.print(
            Panel(
                table,
                title="[bold cyan]Pre-Flight Summary[/bold cyan]",
                border_style="cyan",
                box=box.ROUNDED,
            )
        )

    def select_provider(
        self,
        default_provider: ProviderName,
        available_providers: dict[ProviderName, str | None],
    ) -> ProviderName:
        """Interactively prompt the user to choose an LLM provider."""
        providers: tuple[ProviderName, ...] = ("openai", "gemini")
        labels = {
            "openai": f"OpenAI (default model: {DEFAULT_MODELS['openai']})",
            "gemini": f"Google Gemini (default model: {DEFAULT_MODELS['gemini']})",
        }
        missing_hints = {
            "openai": "missing OPENAI_API_KEY",
            "gemini": "missing GEMINI_API_KEY / GOOGLE_API_KEY",
        }
        table = Table(show_header=False, box=box.SIMPLE, pad_edge=False)
        table.add_column("#", style="bold cyan", no_wrap=True)
        table.add_column("Provider", style="white")
        table.add_column("API Key", no_wrap=True)

        for idx, prov in enumerate(providers, start=1):
            detected_var = available_providers.get(prov)
            key_badge = (
                f"[green]detected ({detected_var})[/green]"
                if detected_var
                else f"[dim red]{missing_hints[prov]}[/dim red]"
            )
            default_tag = " [bold cyan](default)[/bold cyan]" if prov == default_provider else ""
            table.add_row(str(idx), f"{labels[prov]}{default_tag}", key_badge)

        self.console.print(
            Panel(
                table,
                title="[bold cyan]Select Model Provider[/bold cyan]",
                border_style="cyan",
                box=box.ROUNDED,
            )
        )

        default_choice = "1" if default_provider == "openai" else "2"
        while True:
            raw = Prompt.ask(
                "[bold yellow]Choose provider[/bold yellow] ([cyan]1[/cyan]=openai, [cyan]2[/cyan]=gemini)",
                default=default_choice,
                console=self.console,
            ).strip().lower()
            if raw in ("1", "openai"):
                return "openai"
            if raw in ("2", "gemini"):
                return "gemini"
            self.print_warning("Please enter 1 (openai) or 2 (gemini).")

    def select_model(
        self,
        provider: ProviderName,
        default_model: str,
        suggested_models: tuple[str, ...],
    ) -> str:
        """Interactively prompt the user to choose a preset or custom model."""
        choices: list[str] = [default_model]
        for model in suggested_models:
            if model not in choices:
                choices.append(model)

        table = Table(show_header=False, box=box.SIMPLE, pad_edge=False)
        table.add_column("#", style="bold cyan", no_wrap=True)
        table.add_column("Model", style="white")
        for idx, model in enumerate(choices, start=1):
            tag = " [bold cyan](default)[/bold cyan]" if idx == 1 else ""
            table.add_row(str(idx), f"{model}{tag}")

        self.console.print(
            Panel(
                table,
                title=f"[bold cyan]Select {provider.title()} Model[/bold cyan]",
                border_style="cyan",
                box=box.ROUNDED,
            )
        )

        raw = Prompt.ask(
            "[bold yellow]Enter model number or custom model ID[/bold yellow]",
            default="1",
            console=self.console,
        ).strip()
        if not raw:
            return default_model
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(choices):
                return choices[idx - 1]
        return raw

    def confirm_proceed(self) -> bool:
        return Confirm.ask(
            "[bold yellow]Create the branch and begin documenting these files?[/bold yellow]",
            default=False,
            console=self.console,
        )

    def create_progress(self) -> Progress:
        return Progress(
            SpinnerColumn(style="cyan"),
            TextColumn("[bold cyan]{task.description}[/bold cyan]"),
            BarColumn(bar_width=32, complete_style="green", finished_style="bold green"),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=self.console,
            transient=False,
        )

    def print_file_result(self, result: FileResult, progress: Progress | None = None) -> None:
        printer = progress.console.print if progress is not None else self.console.print

        if result.status == "documented":
            badge = "[bold green]✓ DOCS[/bold green]"
            commit_part = f" [cyan]commit:{result.commit_sha}[/cyan]" if result.commit_sha else ""
            cost_part = (
                f"${result.usage.estimated_cost_usd:.4f}"
                if result.usage.pricing_known
                else "cost:n/a"
            )
            stats = (
                f"[dim]({result.language} • {result.usage.total_tokens:,} tok • "
                f"{result.usage.api_calls} calls • {cost_part} • {result.elapsed_seconds:.1f}s)[/dim]"
            )
            printer(f"  {badge} [white]{result.relative_path}[/white]{commit_part} {stats}")
        elif result.status == "unchanged":
            badge = "[bold yellow]• SKIP[/bold yellow]"
            stats = (
                f"[dim]({result.language} • no changes • "
                f"{result.usage.total_tokens:,} tok • {result.elapsed_seconds:.1f}s)[/dim]"
            )
            printer(f"  {badge} [white]{result.relative_path}[/white] {stats}")
        else:
            badge = "[bold red]✗ FAIL[/bold red]"
            err = result.error or "unknown error"
            printer(f"  {badge} [white]{result.relative_path}[/white] [red]{err}[/red]")

    def print_finish_summary(self, summary: RunSummary) -> None:
        self.console.print()
        usage = summary.total_usage

        table = Table(show_header=False, box=box.SIMPLE, pad_edge=False)
        table.add_column("Metric", style="bold cyan", no_wrap=True)
        table.add_column("Value", style="white")

        table.add_row("Branch", f"[bold green]{summary.branch_name}[/bold green]")
        table.add_row(
            "Files Processed",
            f"[bold green]{summary.documented_count} documented[/bold green], "
            f"[yellow]{summary.unchanged_count} unchanged[/yellow], "
            f"[red]{summary.failed_count} failed[/red] "
            f"[dim](out of {summary.total_files})[/dim]",
        )
        table.add_row("Git Commits", f"[bold]{summary.commits_created}[/bold] (1 commit per documented file)")
        table.add_row("Provider / Model", f"[bold blue]{summary.provider}[/bold blue] / [bold]{summary.model}[/bold]")
        table.add_row(
            "API & Tool Calls",
            f"[bold]{usage.api_calls:,}[/bold] LLM calls  •  [bold]{usage.tool_calls:,}[/bold] tool calls",
        )
        cached_note = f"  [dim]({usage.cached_tokens:,} cached)[/dim]" if usage.cached_tokens > 0 else ""
        table.add_row(
            "Tokens (AIC)",
            f"Input: [bold]{usage.input_tokens:,}[/bold]{cached_note}  •  "
            f"Output: [bold]{usage.output_tokens:,}[/bold]  •  "
            f"Total: [bold magenta]{usage.total_tokens:,}[/bold magenta]",
        )
        if usage.pricing_known:
            cost_str = f"[bold green]${usage.estimated_cost_usd:.4f} USD[/bold green]"
        else:
            cost_str = f"[yellow]~${usage.estimated_cost_usd:.4f} USD (unlisted model rate)[/yellow]"
        table.add_row("Estimated Cost", cost_str)
        table.add_row("Elapsed Time", f"{summary.elapsed_seconds:.2f}s")

        border = "green" if summary.failed_count == 0 else "yellow"
        title = (
            "[bold green]✓ Finished — AIC Usage Summary[/bold green]"
            if summary.failed_count == 0
            else "[bold yellow]⚠ Finished with Errors — AIC Usage Summary[/bold yellow]"
        )
        self.console.print(Panel(table, title=title, border_style=border, box=box.ROUNDED))

        failed = [r for r in summary.results if r.status == "failed"]
        if failed:
            err_table = Table(title="Failed Files", box=box.ROUNDED, border_style="red")
            err_table.add_column("File", style="white")
            err_table.add_column("Error", style="red")
            for item in failed:
                err_table.add_row(item.relative_path, item.error or "Unknown error")
            self.console.print(err_table)
