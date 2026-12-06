#!/usr/bin/env python3
"""Audit rendered notebook outputs in the built docs (read-only).

Run after a docs build (from the repo root):

    python tools/check_notebook_outputs.py

Canonical notebook pages are the toctree entries of ``docs/index.rst`` whose
source is ``<entry>.ipynb`` next to the index. Their rendered pages under
``docs/_build/html`` are parsed with ``html.parser``; only myst-nb output
blocks (``div.cell > div.cell_output > div.output.<kind> pre``) of kinds
stream (stdout), stderr, traceback and text_plain are inspected. Code input
and page prose are never read. Nothing is filtered or rewritten.

Categories (severity): chatter, progress (1); review, warning (2); error (3).
  chatter   exact known setup lines (Matplotlib font cache; KeOps CPU fallback
            on stdout only)
  progress  complete tqdm bars on stderr (and partial updates of a bar that
            completes in the same block)
  warning   Python warnings and other "Warning:" / "not guaranteed" messages,
            on any stream; a Python warning groups at most the immediately
            adjacent indented source line, so every other line is classified
  error     traceback blocks, tracebacks and exception lines in streams
  review    any other stderr line, incomplete progress, other [KeOps] lines,
            stdout lines starting error:/failed: or mentioning deprecat*

Exit codes: 0 clean; 1 findings at or above --fail-on; 2 usage or unreadable
index; 3 scan incomplete (canonical source/page missing, truncated, no myst-nb
cells parsed although the source has code cells, or, with --check-stale, page
older than its .ipynb), which takes precedence over 1. Totals count
occurrences; repeated identical messages within one output block are printed
once with (xN).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

CHATTER = {
    "Matplotlib is building the font cache; this may take a moment.": ("matplotlib-font-cache", None),
    "[KeOps] Warning : CUDA libraries not found or could not be loaded; Switching to CPU only.": (
        "keops-cpu-fallback",
        {"stream"},  # only observed (harmless) on stdout
    ),
}
SEVERITY = {"chatter": 1, "progress": 1, "review": 2, "warning": 2, "error": 3}
FAIL_ON = {"any": 1, "review": 2, "error": 3}
SCANNED_KINDS = {"stream", "stderr", "traceback", "text_plain"}

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
TQDM_RE = re.compile(r"^\s*(?P<desc>[^|]*?:\s*)?(?P<pct>\d{1,3})%\|[^|]*\|\s*(?P<n>\d+)/(?P<total>\d+) \[[^\]]*\]\s*$")
TB_START_RE = re.compile(r"Traceback \(most recent call last\)")
EXC_LINE_RE = re.compile(
    r"^(?:[A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit)(?::|$)|(?:\[[^\]]*\]\s*)?(?:ERROR|Error|FATAL)\b\s*:"
    r"|Fatal Python error|Segmentation fault|.*core dumped|terminate called)"
)
EXC_END_RE = re.compile(r"^[A-Za-z_][\w.]*(?::|$)")  # final line of a traceback, e.g. "pkg.SomeError: msg"
PY_WARNING_RE = re.compile(r"\S+:\d+: [A-Z]\w*Warning: ")
WARNING_RE = re.compile(r"\b\w*warning\s*:|\bnot guaranteed\b", re.I)
PATH_PREFIX_RE = re.compile(r"^\S*/(?=[^/\s]+:\d+: )")
STDOUT_SUSPECT_RE = re.compile(r"^\s*(?:\[[^\]]*\]\s*)?(?:error|exception|fail(?:ed|ure)?|fatal)\b\s*[:!]|\bdeprecat", re.I)


def toctree_entries(index: Path) -> list[str]:
    entries, in_tree = [], False
    for raw in index.read_text(encoding="utf-8").splitlines():
        if re.match(r"^\s*\.\. toctree::", raw):
            in_tree = True
            continue
        if not in_tree:
            continue
        if not raw.strip():
            continue
        if not raw[:1].isspace():
            in_tree = False
            continue
        line = raw.strip()
        if line.startswith(":") or "://" in line:
            continue
        m = re.search(r"<([^>]+)>\s*$", line)
        entries.append((m.group(1) if m else line).strip())
    return entries


class OutputBlocks(HTMLParser):
    """Collects (cell_no, out_no, kind, html_line, text) for myst-nb output blocks."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []  # role of each open div: cell/cell_output/output/other
        self.cell_no = self.out_no = 0
        self.kind = None
        self.pre_line = None
        self.buf: list[str] | None = None
        self.blocks: list[tuple[int, int, str, int, str]] = []
        self.cells = 0

    def handle_starttag(self, tag, attrs):
        if tag == "div":
            classes = (dict(attrs).get("class") or "").split()
            role = "other"
            if "cell" in classes:
                role = "cell"
                self.cells += 1
                self.cell_no, self.out_no = self.cells, 0
            elif "cell_output" in classes and "cell" in self.stack:
                role = "cell_output"
            elif classes[:1] == ["output"] and len(classes) > 1 and "cell_output" in self.stack:
                role = "output"
                self.out_no += 1
                self.kind = classes[1]
            self.stack.append(role)
        elif tag == "pre" and self.kind in SCANNED_KINDS and self.buf is None:
            self.buf, self.pre_line = [], self.getpos()[0]

    def handle_endtag(self, tag):
        if tag == "pre" and self.buf is not None:
            text = ANSI_RE.sub("", "".join(self.buf))
            self.blocks.append((self.cell_no, self.out_no, self.kind, self.pre_line, text))
            self.buf = None
        elif tag == "div" and self.stack:
            if self.stack.pop() == "output":
                self.kind = None

    def handle_data(self, data):
        if self.buf is not None:
            self.buf.append(data)


def classify(kind: str, text: str) -> list[tuple[str, int, int, str, int]]:
    """Return (category, first_line, last_line, example, count) for one block (0-based lines)."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if kind == "traceback":
        last = next((ln.strip() for ln in reversed(lines) if ln.strip()), "")
        return [("error", 0, max(len(lines) - 1, 0), last, 1)] if lines else []
    tqdm = [TQDM_RE.match(ln) for ln in lines]
    done = {(m["desc"], m["total"]) for m in tqdm if m and m["pct"] == "100" and m["n"] == m["total"]}
    out: list[list] = []
    i = 0
    while i < len(lines):
        ln, s = lines[i], lines[i].strip()
        j = i
        if not s:
            i += 1
            continue
        if s in CHATTER and (CHATTER[s][1] is None or kind in CHATTER[s][1]):
            cat, ex = "chatter", CHATTER[s][0]
        elif TB_START_RE.search(ln):
            # group indented frame lines, then the next line only if it is an exception terminator
            while j + 1 < len(lines) and lines[j + 1].strip() not in CHATTER and (
                not lines[j + 1].strip() or lines[j + 1][:1].isspace()
            ):
                j += 1
            ex = s
            if j + 1 < len(lines) and EXC_END_RE.match(lines[j + 1]):
                j += 1
                ex = lines[j].strip()
            cat = "error"
        elif EXC_LINE_RE.match(s):
            cat, ex = "error", s
        elif WARNING_RE.search(ln):
            cat, ex = "warning", s
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if PY_WARNING_RE.search(ln) and nxt[:1].isspace() and nxt.strip() and nxt.strip() not in CHATTER:
                j = i + 1  # only the immediately adjacent indented source line from the warnings module
        elif tqdm[i]:
            m = tqdm[i]
            cat = "progress" if kind == "stderr" and (m["desc"], m["total"]) in done else "review"
            ex = s
        elif s.startswith("[KeOps]"):
            cat, ex = "review", s
        elif kind == "stderr" or STDOUT_SUSPECT_RE.search(ln):  # unknown stderr is never benign
            cat, ex = "review", s
        else:
            i += 1
            continue
        ex = PATH_PREFIX_RE.sub("", ex)
        same = next((f for f in out if f[0] == cat and f[3] == ex), None)
        if cat in ("review", "progress") and out and out[-1][0] == cat and out[-1][2] == i - 1:
            out[-1][2] = j  # merge consecutive lines of the same low-information category
            out[-1][4] += 1
        elif same:
            same[4] += 1  # identical message repeated in this block: count it once with xN
        else:
            out.append([cat, i, j, ex, 1])
        i = j + 1
    return [tuple(f) for f in out]


def rendered_code_cells(src: Path):
    """Code cells myst-nb should render (non-empty, not remove-cell); None if unreadable."""
    try:
        cells = json.loads(src.read_text(encoding="utf-8"))["cells"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return sum(
        1
        for c in cells
        if c.get("cell_type") == "code"
        and "".join(c.get("source", "")).strip()
        and "remove-cell" not in c.get("metadata", {}).get("tags", [])
    )


def scan_page(path: Path, src: Path | None = None, check_stale: bool = False):
    """Return (findings, problem). problem is a string when the page cannot be certified."""
    try:
        html = path.read_text(encoding="utf-8")
        stale = check_stale and src is not None and src.stat().st_mtime > path.stat().st_mtime
    except OSError as e:
        return [], f"unreadable: {e.strerror}"
    if "</html>" not in html[-4096:]:
        return [], "truncated (no </html>); page may still be building"
    p = OutputBlocks()
    p.feed(html)
    p.close()
    findings = []
    for cell, out, kind, pre_line, text in p.blocks:
        for cat, a, b, ex, n in classify(kind, text):
            findings.append((cat, pre_line + a, b - a + 1, cell, out, kind, ex, n))
    if p.cells == 0 and (src is None or rendered_code_cells(src) != 0):
        return findings, "no myst-nb cells parsed (markup changed or page not a notebook)"
    if stale:
        return findings, "stale: source .ipynb is newer than the page; rebuild"
    return findings, None


def report(rel: str, findings, width: int):
    for cat, line, nlines, cell, out, kind, ex, n in findings:
        span = f" +{nlines - 1}" if nlines > 1 else ""
        times = f" (x{n})" if n > 1 else ""
        ex = ex if len(ex) <= width else ex[: width - 1] + "…"
        print(f"{rel}:{line}{span}  cell {cell} out {out} {kind}  [{cat}]{times} {ex}")


def main(argv=None) -> int:
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--html-root", type=Path, default=repo / "docs/_build/html", help="built HTML root")
    ap.add_argument("--index", type=Path, default=repo / "docs/index.rst", help="toctree source (rst)")
    ap.add_argument("--fail-on", choices=FAIL_ON, default="any", help="lowest category that fails (default any)")
    ap.add_argument("--legacy", action="store_true", help="also scan unlinked notebook pages (never affects exit)")
    ap.add_argument("--width", type=int, default=140, help="truncate examples to this many characters")
    ap.add_argument(
        "--check-stale", action="store_true", help="also fail (exit 3) when a page is older than its .ipynb (local rebuilds)"
    )
    args = ap.parse_args(argv)

    try:
        entries = toctree_entries(args.index)
    except OSError as e:
        print(f"error: cannot read index {args.index}: {e.strerror}", file=sys.stderr)
        return 2
    src_dir = args.index.parent
    problems, canonical = [], []
    for doc in entries:
        if (src_dir / f"{doc}.ipynb").is_file():
            canonical.append(doc)
        elif not any((src_dir / f"{doc}{s}").is_file() for s in (".rst", ".md", ".txt")):
            problems.append((f"{doc}.html", "toctree entry has no source"))
    if not canonical:
        problems.append((str(args.index), "no notebook toctree entries found"))

    totals = dict.fromkeys(SEVERITY, 0)
    chatter_by: dict[str, int] = {}
    pages_with = 0
    for doc in canonical:
        rel = f"{doc}.html"
        page = args.html_root / rel
        if not page.is_file():
            problems.append((rel, "page missing"))
            continue
        findings, problem = scan_page(page, src_dir / f"{doc}.ipynb", args.check_stale)
        if problem:
            problems.append((rel, problem))
        if findings:
            pages_with += 1
            report(rel, findings, args.width)
        for f in findings:
            totals[f[0]] += f[7]
            if f[0] == "chatter":
                chatter_by[f[6]] = chatter_by.get(f[6], 0) + f[7]

    for rel, why in problems:
        print(f"{rel}  [missing] {why}")

    canon_set = {f"{d}.html" for d in canonical}
    legacy = []
    if args.html_root.is_dir():
        for page in sorted(args.html_root.rglob("*.html")):
            rel = page.relative_to(args.html_root).as_posix()
            if rel in canon_set or rel.startswith(("_", "source/")):
                continue
            try:
                if 'class="cell_input' in page.read_text(encoding="utf-8", errors="replace"):
                    legacy.append((rel, page))
            except OSError:
                pass
    legacy_totals = dict.fromkeys(SEVERITY, 0)
    if args.legacy and legacy:
        print("-- legacy (unlinked; excluded from exit status)")
        for rel, page in legacy:
            findings, _ = scan_page(page)
            report(rel, findings, args.width)
            for f in findings:
                legacy_totals[f[0]] += f[7]

    worst = max((SEVERITY[c] for c, n in totals.items() if n), default=0)
    code = 3 if problems else (1 if worst >= FAIL_ON[args.fail_on] else 0)
    counts = ", ".join(f"{c} {n}" for c, n in totals.items())
    chat = ", ".join(f"{k} {v}" for k, v in sorted(chatter_by.items())) or "none"
    print(
        f"summary: {len(canonical)} canonical notebook pages, {pages_with} with findings, "
        f"{len(problems)} missing/incomplete; {counts}; chatter by kind: {chat}"
    )
    leg = f"legacy unlinked notebook pages: {len(legacy)} (excluded)"
    if args.legacy:
        leg += "; " + ", ".join(f"{c} {n}" for c, n in legacy_totals.items())
    print(f"{leg}; exit {code}")
    return code


if __name__ == "__main__":
    sys.exit(main())
