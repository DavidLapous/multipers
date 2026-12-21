#!/usr/bin/env python3
"""Check that the installed ``_slicer_nanobind`` takes the Slicer backend rows from ``libmultipers_core``, and that no
other image instantiates a bundled GUDHI persistence backend.

On Windows also verify the optional backends shipped in the full CI wheel.
Run it outside the source tree so the installed package is inspected.
"""

import importlib
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

# multipers::persistence_provider::backends()
FACTORY = "_ZN9multipers20persistence_provider8backendsEv"
# RTTI names survive the stripping of extension modules; only the core may instantiate these backends.
BACKEND_RTTI = "Persistence_interface_"


def run(*command):
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def require(condition, message):
    if not condition:
        sys.exit(f"::error::{message}")


pkg = Path(next(iter(importlib.util.find_spec("multipers").submodule_search_locations)))
if sys.platform == "win32":
    require(any(pkg.glob("*multipers_core*.dll")), f"no multipers core DLL in {pkg}")
    importlib.import_module("multipers._slicer_nanobind")
    importlib.import_module("multipers._simplex_tree_multi_nanobind")
    for backend in (
        "mpfree", "muphasa", "function_delaunay", "graphcode", "deg_rips", "2pac",
        "aida", "multi_critical", "rhomboid_tiling", "hera", "persistence_algebra", "skyscraper",
    ):
        interface = importlib.import_module(f"multipers._{backend}_interface")
        interface.require()
        print(f"{backend} enabled")
else:
    (core,) = pkg.glob("libmultipers_core*")
    (module,) = pkg.glob("_slicer_nanobind*.so")
    if sys.platform == "darwin":
        symbol = "_" + FACTORY  # Mach-O prefixes C symbols with an underscore
        require(symbol in run("/usr/bin/nm", "-gU", str(core)).split(), f"{core.name} does not export the rows")
        # Two-level namespace: the import names the dylib it binds to.
        bound = re.findall(rf"\(undefined\) external {symbol} \(from (\S+)\)", run("/usr/bin/nm", "-gm", str(module)))
        require(len(bound) == 1 and "multipers_core" in bound[0], f"{module.name} does not import the rows from core")
        (name,) = re.findall(r"^\s+(\S*multipers_core\S*) \(compatibility", run("/usr/bin/otool", "-L", str(module)), re.M)
        rpaths = re.findall(r"^\s+path (.+) \(offset \d+\)$", run("/usr/bin/otool", "-l", str(module)), re.M)
        candidates = [r + name.removeprefix("@rpath") for r in rpaths] if name.startswith("@rpath/") else [name]
        linked = [Path(c.replace("@loader_path", str(module.parent))) for c in candidates]
        linked = next((p for p in linked if p.exists()), None)
    else:
        symbol = FACTORY
        require(symbol in run("nm", "-D", "--defined-only", str(core)).split(), f"{core.name} does not export the rows")
        require(symbol in run("nm", "-D", "--undefined-only", str(module)).split(), f"{module.name} does not import the rows")
        linked = re.search(r"multipers_core\S* => (\S+)", run("ldd", str(module)))
        linked = linked and Path(linked.group(1))
    require(linked is not None and linked.samefile(core), f"{module.name} loads {linked}, not {core}")
    require(BACKEND_RTTI in run("strings", "-a", str(core)), f"{core.name} does not own the persistence backends")
    for image in sorted(pkg.glob("_*.so")):
        require(BACKEND_RTTI not in run("strings", "-a", str(image)), f"{image.name} instantiates a persistence backend")
print("slicer core ownership check passed")
