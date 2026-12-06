#!/usr/bin/env python3
"""Expand the math aliases of ``math_macros.json`` into paired notebooks.

Notebook sources are the Jupytext percent ``.py`` files paired with the
``.ipynb`` files under ``notebooks/``.  This helper converts one way, from
``.py`` to ``.ipynb``, and only Markdown: it splices every alias (an exact TeX
control word) inside Markdown math, as parsed with the MyST markdown-it setup
of ``conf.py``, into the Markdown cells of the existing ``.ipynb``.  Code
cells, outputs and metadata keep their bytes.  If any code cell or the cell
layout differs, it writes nothing.

    python expand_math_macros.py [--check] [notebooks/<dir>/<name>.py ...]

Without paths, only notebooks whose ``.py`` Markdown math uses an alias are
written, so it does nothing where those gitignored sources are absent.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import tempfile
from pathlib import Path

DOCS = Path(__file__).resolve().parent
MACROS_FILE = DOCS / "math_macros.json"
MATH_TOKENS = {"math_inline", "math_inline_double", "math_block", "math_block_label", "amsmath"}
# Directive fences whose body MyST shows verbatim; other directive bodies are nested Markdown.
LITERAL_DIRECTIVES = {"{code}", "{code-block}", "{code-cell}", "{sourcecode}"}
# MyST extensions mirrored in myst_parser() below, or that only affect rendering.
KNOWN_EXTENSIONS = {"amsmath", "colon_fence", "deflist", "dollarmath", "html_admonition", "html_image"}
# One TeX control sequence: a control word (group 1) or a control symbol.
CONTROL = re.compile(r"\\(?:([A-Za-z]+)|.|\Z)", re.S)


class AliasError(Exception):
    """Refuse to write anything."""


class Skip(Exception):
    """Leave this notebook alone."""


def load_macros(path: Path = MACROS_FILE) -> dict[str, str]:
    """Return ``{control word name: expansion}``."""
    macros = {}
    for name, body in json.loads(path.read_text(encoding="utf-8")).items():
        depth = 0
        for char in re.sub(r"\\.", "", body):  # braces after a backslash do not count
            depth += {"{": 1, "}": -1}.get(char, 0)
            if depth < 0:
                break
        if not re.fullmatch(r"\\[A-Za-z]+", name) or not body or depth or body.endswith("\\") or re.search(r"[$%\n]", body):
            raise AliasError(f"{path.name}: unsupported alias {name!r}: {body!r}")
        macros[name[1:]] = body
    if any(m.group(1) in macros for body in macros.values() for m in CONTROL.finditer(body)):
        raise AliasError(f"{path.name}: an expansion uses another alias")
    return macros


def alias_spans(text: str, macros: dict[str, str]) -> list[tuple[int, int, str]]:
    """``(start, end, replacement)`` for each alias control word of ``text``."""
    spans = []
    for m in CONTROL.finditer(text):
        if m.group(1) in macros:
            body = macros[m.group(1)]
            before = text[: m.start()].rstrip(" \t\n")
            backslashes = len(before[:-1]) - len(before[:-1].rstrip("\\"))
            if before[-1:] in ("_", "^") and backslashes % 2 == 0:
                body = "{" + body + "}"  # a bare sub/superscript argument stays one group
            spans.append((m.start(), m.end(), body))
    return spans


def splice(text: str, spans) -> str:
    for start, end, body in sorted(spans, reverse=True):
        text = text[:start] + body + text[end:]
    return text


def myst_parser():
    """A markdown-it parser mirroring MyST's ``create_md_parser`` for conf.py."""
    settings = {}
    for node in ast.parse((DOCS / "conf.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == "myst_enable_extensions" or name.startswith("myst_dmath_"):
                settings[name] = ast.literal_eval(node.value)
    extensions = set(settings.pop("myst_enable_extensions", ()))
    if extensions - KNOWN_EXTENSIONS:
        raise AliasError(f"conf.py enables MyST extensions not mirrored here: {sorted(extensions - KNOWN_EXTENSIONS)}")

    from markdown_it import MarkdownIt
    from mdit_py_plugins.amsmath import amsmath_plugin
    from mdit_py_plugins.colon_fence import colon_fence_plugin
    from mdit_py_plugins.deflist import deflist_plugin
    from mdit_py_plugins.dollarmath import dollarmath_plugin
    from mdit_py_plugins.footnote import footnote_plugin
    from mdit_py_plugins.front_matter import front_matter_plugin
    from mdit_py_plugins.myst_blocks import myst_block_plugin
    from mdit_py_plugins.myst_role import myst_role_plugin

    md = MarkdownIt("commonmark").enable("table")
    md.use(front_matter_plugin).use(myst_block_plugin).use(myst_role_plugin).use(footnote_plugin)
    md.disable(["footnote_inline", "footnote_tail"], ignoreInvalid=True)
    if "dollarmath" in extensions:
        options = {"allow_labels": True, "allow_space": True, "allow_digits": True, "double_inline": False}
        options.update({key[len("myst_dmath_") :]: value for key, value in settings.items()})
        md.use(dollarmath_plugin, **options)
    if "colon_fence" in extensions:
        md.use(colon_fence_plugin)
    if "amsmath" in extensions:
        md.use(amsmath_plugin)
    if "deflist" in extensions:
        md.use(deflist_plugin)
    return md


def _flat(tokens):
    for token in tokens:
        yield token
        yield from _flat(token.children or ())


def _kind(token) -> str | None:
    """``"math"``, ``"directive"`` (nested Markdown this parser cannot see) or None."""
    if token.type in MATH_TOKENS or (token.type == "myst_role" and token.meta.get("name") == "math"):
        return "math"
    if token.type in ("fence", "colon_fence"):
        name = token.info.split()[0] if token.info.strip() else ""
        if name == "{math}":
            return "math"
        if name.startswith("{") and name not in LITERAL_DIRECTIVES:
            return "directive"
    return None


def _parse(md, text):
    """Token shapes with math content blanked out, math contents, directive bodies."""
    shapes, maths, directives = [], [], []
    for t in _flat(md.parse(text)):
        kind = _kind(t)
        hidden = kind == "math" or t.type == "inline"  # inline content is re-checked via its children
        shapes.append((t.type, t.tag, t.nesting, t.markup, t.info, t.attrs, t.map, repr(t.meta), None if hidden else t.content))
        if kind == "math":
            maths.append(t.content)
        elif kind == "directive":
            directives.append(t.content)
    return shapes, maths, directives


def expand_markdown(md, text: str, macros: dict[str, str]) -> str:
    """Expand the aliases of ``text`` that lie inside Markdown math, and no others."""
    spans = alias_spans(text, macros)
    if not spans:
        return text
    shapes, maths, directives = _parse(md, text)
    if any(alias_spans(body, macros) for body in directives):
        raise AliasError("an alias inside a MyST directive body is not supported")
    accepted = []
    for span in spans:  # keep a splice only if it changes exactly one math token and nothing else
        new_shapes, new_maths, _ = _parse(md, splice(text, [span]))
        if new_shapes == shapes and sum(a != b for a, b in zip(maths, new_maths)) == 1:
            accepted.append(span)
    result = splice(text, accepted)
    new_shapes, new_maths, _ = _parse(md, result)
    if new_shapes != shapes or new_maths != [splice(m, alias_spans(m, macros)) for m in maths]:
        raise AliasError("an alias inside Markdown math could not be spliced exactly")
    return result


def dumps(nb) -> bytes:
    """Serialize like nbformat/Jupytext."""
    return (json.dumps(nb, sort_keys=True, indent=1, ensure_ascii=False, separators=(",", ": ")) + "\n").encode()


def show(path: Path) -> str:
    relative = os.path.relpath(path)
    return str(path) if relative.startswith("..") else relative


def refresh(py: Path, md, macros: dict[str, str], math_only: bool = False) -> tuple[Path, bytes, bytes]:
    """Return ``(ipynb, current bytes, refreshed bytes)`` for the source ``py``.

    With ``math_only``, skip ``py`` unless an alias expands inside its Markdown math.
    """
    import jupytext

    ipynb = py.with_suffix(".ipynb")
    if not py.is_file():
        raise Skip("no Jupytext .py source")
    if not ipynb.is_file():
        raise Skip(f"no {ipynb.name}; create it with Jupytext first")
    try:
        source = jupytext.read(py)
    except ValueError as error:
        raise AliasError(f"{show(py)}: {error}") from None
    if "ipynb" not in source.metadata.get("jupytext", {}).get("formats", "").split(","):
        raise Skip("its Jupytext header does not pair it with .ipynb")
    texts = []
    for index, src in enumerate(source.cells):
        try:
            texts.append(expand_markdown(md, src.source, macros) if src.cell_type == "markdown" else src.source)
        except AliasError as error:
            raise AliasError(f"{show(py)}: cell {index}: {error}") from None
    if math_only and all(text == src.source for text, src in zip(texts, source.cells)):
        raise Skip("no alias inside Markdown math")
    old = ipynb.read_bytes()
    try:
        nb = json.loads(old)
    except ValueError as error:
        raise AliasError(f"{show(ipynb)}: {error}") from None
    if dumps(nb) != old:
        raise AliasError(f"{show(ipynb)}: not in nbformat's JSON layout; rewrite it with Jupytext first")
    if [c["cell_type"] for c in nb["cells"]] != [c.cell_type for c in source.cells]:
        raise AliasError(f"{show(py)}: cell layout differs from {ipynb.name}; convert it with Jupytext first")
    for index, (cell, src, text) in enumerate(zip(nb["cells"], source.cells, texts)):
        current = cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
        if cell["cell_type"] != "markdown":
            if current != src.source:
                raise AliasError(f"{show(py)}: cell {index} differs from {ipynb.name}; convert it with Jupytext first")
        elif current != text:
            cell["source"] = text.splitlines(True) if isinstance(cell["source"], list) else text
    return ipynb, old, dumps(nb)


def write_atomic(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.chmod(tmp, path.stat().st_mode & 0o7777)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def uses_alias(path: Path, macros: dict[str, str]) -> bool:
    text = path.read_text(encoding="utf-8", errors="replace")
    return any(m.group(1) in macros for m in CONTROL.finditer(text))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Expand docs/math_macros.json aliases into paired notebooks.")
    parser.add_argument("paths", nargs="*", type=Path, help="notebook .py (or .ipynb) paths; default: sources using an alias")
    parser.add_argument("--check", action="store_true", help="only report stale notebooks (exit 1 if any)")
    args = parser.parse_args(argv)
    try:
        macros = load_macros()
        if args.paths:
            sources = list(dict.fromkeys(p.with_suffix(".py") for p in args.paths))
        else:
            found = sorted((DOCS / "notebooks").rglob("*.py"))
            hidden = [p for p in found if any(part.startswith(".") for part in p.relative_to(DOCS).parts)]
            sources = [p for p in found if p not in hidden and uses_alias(p, macros)]
        if not sources:
            return 0
        md = myst_parser()
    except (AliasError, ImportError) as error:
        print(f"error: {error}; nothing written", file=sys.stderr)
        return 2

    plans, errors = [], []
    for py in sources:
        try:
            ipynb, old, new = refresh(py, md, macros, math_only=not args.paths)
        except Skip as skip:
            print(f"skip {show(py)}: {skip}")
        except (AliasError, ImportError) as error:
            errors.append(error)
        else:
            if new == old:
                print(f"up to date {show(ipynb)}")
            else:
                plans.append((ipynb, old, new))
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        print("nothing written", file=sys.stderr)
        return 2
    if args.check:
        for ipynb, _, _ in plans:
            print(f"stale {show(ipynb)}")
        return 1 if plans else 0
    if any(ipynb.read_bytes() != old for ipynb, old, _ in plans):
        print("error: a notebook changed while expanding; nothing written", file=sys.stderr)
        return 2
    for ipynb, _, new in plans:
        write_atomic(ipynb, new)
        print(f"expanded {show(ipynb)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
