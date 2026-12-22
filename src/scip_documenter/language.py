"""Language detection and idiomatic API documentation style rules."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LanguageSpec:
    """Documentation conventions for a programming language."""

    name: str
    comment_style: str
    doc_conventions: str


EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "Python",
    ".pyi": "Python",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".mts": "TypeScript",
    ".cts": "TypeScript",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".go": "Go",
    ".rs": "Rust",
    ".java": "Java",
    ".kt": "Kotlin",
    ".kts": "Kotlin",
    ".cs": "C#",
    ".cpp": "C++",
    ".cc": "C++",
    ".cxx": "C++",
    ".hpp": "C++",
    ".hh": "C++",
    ".hxx": "C++",
    ".c": "C",
    ".h": "C",
    ".rb": "Ruby",
    ".php": "PHP",
    ".swift": "Swift",
    ".scala": "Scala",
    ".dart": "Dart",
    ".ex": "Elixir",
    ".exs": "Elixir",
    ".zig": "Zig",
    ".lua": "Lua",
    ".sh": "Shell",
    ".bash": "Shell",
}

SCIP_LANGUAGE_NORMALIZATION: dict[str, str] = {
    "python": "Python",
    "typescript": "TypeScript",
    "typescriptreact": "TypeScript",
    "javascript": "JavaScript",
    "javascriptreact": "JavaScript",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "java": "Java",
    "kotlin": "Kotlin",
    "csharp": "C#",
    "c#": "C#",
    "cpp": "C++",
    "c++": "C++",
    "c": "C",
    "ruby": "Ruby",
    "php": "PHP",
    "swift": "Swift",
    "scala": "Scala",
    "dart": "Dart",
    "elixir": "Elixir",
    "zig": "Zig",
    "lua": "Lua",
}

LANGUAGE_SPECS: dict[str, LanguageSpec] = {
    "Python": LanguageSpec(
        name="Python",
        comment_style='Triple-quoted docstrings (`"""..."""`) and `#` comments',
        doc_conventions=(
            "Use PEP 257 / Google-style triple-quoted docstrings for modules, classes, "
            "and functions/methods (documenting purpose, Args, Returns, Raises). "
            "Use concise `#` comments for important non-obvious code blocks."
        ),
    ),
    "TypeScript": LanguageSpec(
        name="TypeScript",
        comment_style="TSDoc/JSDoc (`/** ... */`) and `//` comments",
        doc_conventions=(
            "Use TSDoc/JSDoc (`/** ... */`) blocks at the top of the file (`@module` or overview), "
            "above interfaces, types, enums, classes, functions, and methods (`@param`, `@returns`, `@throws`). "
            "Use concise `//` comments for important non-obvious code blocks."
        ),
    ),
    "JavaScript": LanguageSpec(
        name="JavaScript",
        comment_style="JSDoc (`/** ... */`) and `//` comments",
        doc_conventions=(
            "Use JSDoc (`/** ... */`) blocks for file overviews, classes, functions, and methods "
            "(`@param`, `@returns`). Use concise `//` comments for important non-obvious code blocks."
        ),
    ),
    "Go": LanguageSpec(
        name="Go",
        comment_style="Go doc comments (`// ...`) immediately preceding declarations",
        doc_conventions=(
            "Follow Go doc comment conventions: package/file comment above `package`, "
            "and `// TypeName ...` / `// FuncName ...` starting with the identifier name above "
            "exported and important unexported types, functions, and methods. "
            "Use concise `//` comments inside complex code sections."
        ),
    ),
    "Rust": LanguageSpec(
        name="Rust",
        comment_style="Rustdoc (`//!` inner module docs, `///` item docs) and `//` comments",
        doc_conventions=(
            "Use `//!` at the top of the file for module-level documentation, `///` above structs, "
            "enums, traits, type aliases, functions, and methods (including `# Arguments`, `# Returns`, "
            "`# Errors` / `# Panics` where relevant). Use `//` for important inline explanations."
        ),
    ),
    "Java": LanguageSpec(
        name="Java",
        comment_style="Javadoc (`/** ... */`) and `//` comments",
        doc_conventions=(
            "Use Javadoc (`/** ... */`) for file/type overviews, classes, interfaces, enums, records, "
            "and methods (`@param`, `@return`, `@throws`). Use `//` for important inline logic."
        ),
    ),
    "C#": LanguageSpec(
        name="C#",
        comment_style="XML doc comments (`/// <summary>...`) and `//` comments",
        doc_conventions=(
            "Use C# XML documentation comments (`/// <summary>`, `<param>`, `<returns>`) "
            "for types and methods, a file-header comment for file overview, and `//` for key logic."
        ),
    ),
    "C++": LanguageSpec(
        name="C++",
        comment_style="Doxygen (`/** ... */` or `///`) and `//` comments",
        doc_conventions=(
            "Use Doxygen-style `/** ... */` or `///` comments for file overview, structs/classes/enums, "
            "and functions/methods (`@param`, `@return`). Use `//` for important inline logic."
        ),
    ),
    "C": LanguageSpec(
        name="C",
        comment_style="Doxygen (`/** ... */`) and `//` or `/* ... */` comments",
        doc_conventions=(
            "Use Doxygen-style `/** ... */` comments for file overview, structs/typedefs/enums, "
            "and functions (`@param`, `@return`). Use concise inline comments for key invariants."
        ),
    ),
    "Kotlin": LanguageSpec(
        name="Kotlin",
        comment_style="KDoc (`/** ... */`) and `//` comments",
        doc_conventions=(
            "Use KDoc (`/** ... */`) with `@param` and `@return` for classes, interfaces, objects, "
            "and functions, plus file-level overview comments and concise `//` inline comments."
        ),
    ),
    "Ruby": LanguageSpec(
        name="Ruby",
        comment_style="YARD/RDoc (`# ...`) comments",
        doc_conventions=(
            "Use YARD-style `#` doc comments (`@param`, `@return`) for file overview, modules, classes, "
            "and methods, plus concise `#` inline comments for non-obvious logic."
        ),
    ),
    "PHP": LanguageSpec(
        name="PHP",
        comment_style="PHPDoc (`/** ... */`) and `//` comments",
        doc_conventions=(
            "Use PHPDoc (`/** ... */`) with `@param` and `@return` for files, classes, interfaces, "
            "traits, and functions/methods, plus concise `//` inline comments."
        ),
    ),
    "Swift": LanguageSpec(
        name="Swift",
        comment_style="Swift DocC (`/// ...`) and `//` comments",
        doc_conventions=(
            "Use `///` documentation comments (`- Parameter`, `- Returns`, `- Throws`) for types "
            "and functions/methods, a file-level comment header, and `//` for important inline logic."
        ),
    ),
}

DEFAULT_LANGUAGE_SPEC = LanguageSpec(
    name="Unknown",
    comment_style="Idiomatic language doc comments and inline comments",
    doc_conventions=(
        "Use the language's standard documentation comment syntax for file, type, "
        "and function/method documentation, plus concise inline comments for non-obvious logic."
    ),
)


def normalize_scip_language(raw: str) -> str | None:
    """Normalize a raw SCIP document language string into a display language name."""
    cleaned = raw.strip().lower()
    if not cleaned:
        return None
    return SCIP_LANGUAGE_NORMALIZATION.get(cleaned, raw.strip().title())


def detect_file_language(relative_path: str, scip_language_map: dict[str, str] | None = None) -> str:
    """Determine the programming language of a source file."""
    posix = relative_path.replace("\\", "/")
    if scip_language_map and posix in scip_language_map:
        norm = normalize_scip_language(scip_language_map[posix])
        if norm:
            return norm

    suffix = Path(posix).suffix.lower()
    return EXTENSION_TO_LANGUAGE.get(suffix, "Unknown")


def detect_project_languages(
    source_files: list[str],
    scip_language_counts: dict[str, int] | None = None,
) -> tuple[str, dict[str, int]]:
    """Detect the project's primary language and language distribution."""
    counts: Counter[str] = Counter()

    if scip_language_counts:
        for raw_lang, count in scip_language_counts.items():
            norm = normalize_scip_language(raw_lang)
            if norm and count > 0:
                counts[norm] += count

    if not counts:
        for rel in source_files:
            lang = detect_file_language(rel)
            if lang != "Unknown":
                counts[lang] += 1

    if not counts:
        return "Unknown", {}

    ordered = dict(counts.most_common())
    primary = next(iter(ordered))
    return primary, ordered


def get_language_spec(language: str) -> LanguageSpec:
    """Return documentation conventions for the given language."""
    return LANGUAGE_SPECS.get(language, DEFAULT_LANGUAGE_SPEC)


def is_known_source_extension(path: Path) -> bool:
    """Return True if the file extension belongs to a supported source language."""
    return path.suffix.lower() in EXTENSION_TO_LANGUAGE
