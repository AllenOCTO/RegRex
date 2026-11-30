"""Generate one reference page per public API symbol, plus the summary tables.

The curated surface is declared inline in `docs/api/*.md` with autosummary
markers, so a symbol is listed where its prose already lives:

    <!-- autosummary:
    regrex.models.model_zoo.list_models
    regrex.models.model_zoo.load_model
    -->

A trailing `.*` expands to every public class and function in a module, which
keeps modules whose whole surface is public (plotting, sequence encoding) short.

At build time this script replaces each marker with a two-column table of symbol
name and docstring summary and writes a page per symbol under `api/reference/`.
Those pages are deliberately absent from `nav`: they are reached through the
summary tables, so the sidebar keeps listing the module pages alone. Nothing is
written to the working tree; every file goes through `mkdocs_gen_files`.
"""

from __future__ import annotations

import re
from pathlib import Path

import griffe
import mkdocs_gen_files

# Marker body is a newline-separated list of dotted paths, `#` comments allowed.
# `[ \t]*$` rather than `\s*$`: a greedy `\s*` eats the blank line after the
# marker, which would glue the following heading onto the generated table.
MARKER = re.compile(
    r"^<!--[ \t]*autosummary:[ \t]*\n(.*?)^-->[ \t]*$", re.MULTILINE | re.DOTALL
)

# Anchored to this file, not the working directory: `mkdocs serve -f path/to/
# mkdocs.yml` runs from wherever it was invoked, and a relative path there would
# silently resolve against the wrong tree.
REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
DOCS_API = DOCS_DIR / "api"
REFERENCE_DIR = "api/reference"

# The codebase mixes Google and NumPy docstrings. The global style is Google, so
# a NumPy section header (an underlined `Parameters`) has to be detected and the
# parser overridden per symbol; otherwise griffe parses nothing and the whole
# block renders as one run-on paragraph.
NUMPY_SECTION = re.compile(
    r"^[ \t]*(Parameters|Returns|Yields|Raises|Attributes|Other Parameters|"
    r"Warns|See Also|Notes|References|Examples)[ \t]*\n[ \t]*-{3,}[ \t]*$",
    re.MULTILINE,
)

# Rendering options for a single symbol page. `list` sections give the Sphinx
# field-list look (name, type, then description) rather than mkdocstrings' table.
SYMBOL_OPTIONS = """    options:
      heading_level: 1
      show_root_heading: true
      show_root_full_path: true
      show_symbol_type_heading: true
      show_bases: true
      separate_signature: true
      show_signature_annotations: true
      signature_crossrefs: true
      docstring_section_style: list
      merge_init_into_class: true
      members_order: source
      show_source: true
      filters: ["!^_"]
"""


def load_package() -> griffe.Module:
    """Load `regrex` statically, so the docs build needs no ML dependencies."""
    return griffe.load("regrex", search_paths=[REPO_ROOT], allow_inspection=False)


def resolve(pkg: griffe.Module, path: str) -> griffe.Object:
    """Look up a dotted path inside the loaded package."""
    obj: griffe.Object = pkg
    for part in path.split(".")[1:]:
        obj = obj.members[part]
    return obj


def public_members(module: griffe.Object) -> list[str]:
    """Public classes and functions defined in a module, in source order."""
    names = []
    for name, member in module.members.items():
        if name.startswith("_"):
            continue
        try:
            if member.is_alias:
                continue
            if member.is_class or member.is_function:
                names.append(name)
        except Exception:  # noqa: BLE001 - unresolvable alias, nothing to document
            continue
    return names


def expand(pkg: griffe.Module, entry: str) -> list[str]:
    """Expand one marker line into concrete dotted paths."""
    if entry.endswith(".*"):
        module_path = entry[: -len(".*")]
        module = resolve(pkg, module_path)
        return [f"{module_path}.{name}" for name in public_members(module)]
    return [entry]


def summary_of(obj: griffe.Object) -> str:
    """First sentence of the docstring, for the summary table."""
    if not obj.docstring:
        return ""
    first = obj.docstring.value.strip().split("\n\n")[0]
    return " ".join(first.split())


def display_name(pkg: griffe.Module, path: str) -> str:
    """Prefer the short public path when the package re-exports the symbol."""
    leaf = path.rsplit(".", 1)[-1]
    try:
        if leaf in pkg.members and resolve(pkg, path) is pkg.members[leaf].final_target:
            return f"regrex.{leaf}"
    except Exception:  # noqa: BLE001 - alias that griffe cannot follow statically
        pass
    return path


def docstring_style(obj: griffe.Object) -> str | None:
    """`numpy` when this object's docstring uses NumPy section underlines."""
    text = obj.docstring.value if obj.docstring else ""
    if NUMPY_SECTION.search(text):
        return "numpy"
    return None


def build_uris(pkg: griffe.Module, paths: list[str]) -> dict[str, str]:
    """Reference page per dotted path, named by the path readers would import.

    A symbol re-exported at the package root is published as `regrex.Data`, not
    `regrex.api.data.Data`. If two symbols ever claim the same short name, both
    keep their full path rather than one silently overwriting the other.
    """
    wanted: dict[str, list[str]] = {}
    for path in paths:
        wanted.setdefault(display_name(pkg, path), []).append(path)
    uris = {}
    for name, claimants in wanted.items():
        for path in claimants:
            slug = name if len(claimants) == 1 else path
            uris[path] = f"{REFERENCE_DIR}/{slug}.md"
    return uris


def collect() -> tuple[griffe.Module, dict[Path, list[tuple[str, list[str]]]]]:
    """Read every autosummary marker, keyed by the page that declares it."""
    pkg = load_package()
    by_page: dict[Path, list[tuple[str, list[str]]]] = {}
    for page in sorted(DOCS_API.glob("*.md")):
        text = page.read_text()
        blocks = []
        for match in MARKER.finditer(text):
            entries = [
                line.strip()
                for line in match.group(1).splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
            paths: list[str] = []
            for entry in entries:
                paths.extend(expand(pkg, entry))
            blocks.append((match.group(0), paths))
        if blocks:
            by_page[page] = blocks
    return pkg, by_page


def render_table(
    pkg: griffe.Module, paths: list[str], from_page: Path, uris: dict[str, str]
) -> str:
    """Two-column summary table linking each symbol to its own page."""
    depth = len(from_page.relative_to(DOCS_DIR).parts) - 1
    prefix = "../" * depth
    rows = ["| | |", "| --- | --- |"]
    for path in paths:
        obj = resolve(pkg, path)
        link = f"{prefix}{uris[path]}"
        rows.append(f"| [`{display_name(pkg, path)}`]({link}) | {summary_of(obj)} |")
    # Wrapped so the stylesheet can drop the empty header row these tables need
    # in Markdown but should not show.
    table = "\n".join(rows)
    return f'<div class="api-summary" markdown="1">\n\n{table}\n\n</div>'


def main() -> None:
    pkg, by_page = collect()

    # Which overview page declares each symbol, in declaration order.
    seen: dict[str, str] = {}
    for page, blocks in by_page.items():
        for _, paths in blocks:
            for path in paths:
                seen.setdefault(path, page.stem)

    # Built over every symbol at once, so a short name taken by two symbols is
    # detected rather than resolved differently on each page.
    uris = build_uris(pkg, list(seen))

    for page, blocks in by_page.items():
        text = page.read_text()
        for marker, paths in blocks:
            text = text.replace(marker, render_table(pkg, paths, page, uris))
        with mkdocs_gen_files.open(str(page.relative_to(DOCS_DIR)), "w") as handle:
            handle.write(text)

    for path in seen:
        options = SYMBOL_OPTIONS
        style = docstring_style(resolve(pkg, path))
        if style:
            options += f"      docstring_style: {style}\n"
        # Title the page by the import readers write, matching its URL and the
        # summary table, rather than the module the symbol happens to live in.
        name = display_name(pkg, path)
        if name != path:
            options += f"      heading: {name}\n"
        with mkdocs_gen_files.open(uris[path], "w") as handle:
            handle.write(f"::: {path}\n{options}")
        mkdocs_gen_files.set_edit_path(uris[path], "scripts/gen_api_pages.py")


main()
