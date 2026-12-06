#!/usr/bin/env sh
set -eu

# Expand math_macros.json aliases from the local Jupytext .py sources into the
# paired notebooks; nothing to do when no source uses an alias (e.g. on CI).
python expand_math_macros.py
rm -rf source
# Generate API stubs from the installed multipers package, which the docs
# import, rather than the source tree. Exclude its native core library (not a
# Python module), projected_barcode.py (its only public function is documented
# from multipers.invariants), and the persistable integration when persistable
# is missing. Patterns are absolute and glob-escaped, and they are passed as
# argv, so the shell never parses them.
python - <<'PY'
import glob
import os
import subprocess
from importlib.util import find_spec

spec = find_spec("multipers")
if spec is None or spec.origin is None:
    raise SystemExit("build_doc.sh: multipers is not installed for this interpreter")
package_dir = os.path.dirname(os.path.realpath(spec.origin))
pattern_root = glob.escape(package_dir)
excludes = [
    os.path.join(pattern_root, "libmultipers_core*"),
    os.path.join(pattern_root, "invariants", "projected_barcode.py"),
]
if find_spec("persistable") is None:
    excludes.append(os.path.join(pattern_root, "ml", "invariants_with_persistable.py"))
raise SystemExit(
    subprocess.call(["sphinx-apidoc", "-f", "-o", "source", package_dir, *excludes])
)
PY
rm -rf _build
sphinx-build -M html . _build ${SPHINXOPTS:-} ${O:-}

# Findings are advisory for a successful HTML build. Keep checker failures fatal.
python - <<'PY'
from runpy import run_path

check_outputs = run_path("../tools/check_notebook_outputs.py")["main"]
status = check_outputs([])
raise SystemExit(0 if status == 1 else status)
PY
