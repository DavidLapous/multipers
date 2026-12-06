"""Neovim-like roles for Python tokens in the Sphinx docs.

Pygments' Python lexers emit a plain ``Name`` for every identifier that is not a
keyword, builtin or definition. This extension refines those tokens with the
roles Neovim's Tree-sitter highlighting gives them, so that the Tokyo Night
colours of ``_static/tokyonight.css`` follow the editor:

* called functions and methods become ``Name.Function``; called names starting
  with an ASCII capital become ``Name.Class`` (constructors);
* keyword-argument names and parameters become ``Name.Variable``;
* any other ASCII upper-case name (``X``, ``MAX_N``) becomes ``Name.Constant``;
* the ``,`` ``:`` ``;`` punctuation tokens become ``Punctuation.Delimiter``.

The roles come from :mod:`ast` positions in the lexer's own token text; nothing
is re-lexed and no other token changes. Source that does not parse (IPython
magics, incomplete snippets) keeps its names as they are.
"""

from __future__ import annotations

import ast
import re
import warnings
from itertools import accumulate
from string import ascii_uppercase

from pygments.filter import Filter
from pygments.lexers import PythonLexer, get_lexer_by_name
from pygments.token import Name, Punctuation
from pygments.util import ClassNotFound

_CONSTANT = re.compile(r"[A-Z][A-Z0-9_]*")
_DELIMITERS = frozenset(",:;")


def _roles(source):
    """Return name roles keyed by ``(start, end)`` character offsets, or ``None``."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # e.g. invalid escape sequences
            tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None

    # Pygments has normalised newlines to "\n", which is all ast splits on here.
    lines = source.split("\n")
    line_starts = list(accumulate((len(line) + 1 for line in lines), initial=0))

    def offset(lineno, col):
        # ast columns count UTF-8 bytes; token offsets count characters.
        line = lines[lineno - 1]
        if not line.isascii():
            col = len(line.encode()[:col].decode(errors="ignore"))
        return line_starts[lineno - 1] + col

    by_start, by_end = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, (ast.Name, ast.Attribute)):
                # The called name is the last identifier of ``f`` or ``a.b.f``.
                name = func.id if isinstance(func, ast.Name) else func.attr
                role = Name.Class if name[0] in ascii_uppercase else Name.Function
                by_end[offset(func.end_lineno, func.end_col_offset)] = role
        elif isinstance(node, ast.arg) or (isinstance(node, ast.keyword) and node.arg is not None):
            by_start[offset(node.lineno, node.col_offset)] = Name.Variable
    return by_start, by_end


class PythonRolesFilter(Filter):
    """Give plain ``Name`` and delimiter tokens their Python syntactic role."""

    def filter(self, lexer, stream):
        tokens = list(stream)
        roles = _roles("".join(value for _, value in tokens))
        end = 0
        for ttype, value in tokens:
            start, end = end, end + len(value)
            if ttype is Name and roles is not None:
                by_start, by_end = roles
                role = by_end.get(end) or by_start.get(start)
                if role is None and _CONSTANT.fullmatch(value):
                    role = Name.Constant
                ttype = role or ttype
            elif ttype is Punctuation and value in _DELIMITERS:
                ttype = Punctuation.Delimiter
            yield ttype, value


class _RolesMixin:
    """Attach :class:`PythonRolesFilter` to an existing Pygments lexer."""

    option_defaults: dict = {}

    def __init__(self, **options):
        super().__init__(**{**self.option_defaults, **options})
        self.add_filter(PythonRolesFilter())


class PythonRolesLexer(_RolesMixin, PythonLexer):
    """Sphinx's ``python`` lexer, which is ``PythonLexer(stripnl=False)``, with roles."""

    option_defaults = {"stripnl": False}


try:
    _IPython3Lexer = type(get_lexer_by_name("ipython3"))
except ClassNotFound:  # IPython (or its lexers package) is not installed
    IPython3RolesLexer = None
else:

    class IPython3RolesLexer(_RolesMixin, _IPython3Lexer):
        """The installed ``ipython3`` lexer (notebook code cells), with roles."""


def setup(app):
    app.add_lexer("python", PythonRolesLexer)
    if IPython3RolesLexer is not None:
        app.add_lexer("ipython3", IPython3RolesLexer)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
