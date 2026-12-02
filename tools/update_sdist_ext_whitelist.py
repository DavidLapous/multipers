#!/usr/bin/env python3

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


BEGIN_MARKER = "  # BEGIN GENERATED SDIST EXT INCLUDE"
END_MARKER = "  # END GENERATED SDIST EXT INCLUDE"
LICENSE_NAMES = ("LICENSE", "COPYING", "COPYING.LESSER")


def _repo_root() -> Path:
    root = Path(__file__).resolve().parent.parent
    if not (root / "CMakeLists.txt").is_file():
        raise RuntimeError(f"Missing CMakeLists.txt in {root}")
    if not (root / "pyproject.toml").is_file():
        raise RuntimeError(f"Missing pyproject.toml in {root}")
    if not (root / "multipers").is_dir():
        raise RuntimeError(f"Missing multipers/ in {root}")
    return root


def _config_only_ext_files(root: Path) -> set[str]:
    required = {
        # CMake validates this vanilla PHAT header at configure time even though
        # the active Ninja dependency closure does not consume it directly.
        "ext/phat/include/phat/representations/bit_tree_pivot_column.h",
        # Source builds generate build-local patch overlays from these tracked
        # inputs before compiling vendored backends.
        "ext/patches/generate_ext_patches.py",
        "ext/patches/gudhi_slice_sweep_blocks.patch",
        "ext/patches/function_delaunay_runtime_logs.patch",
        "ext/patches/deg_rips_edge_copy_reducer.patch",
        "ext/patches/mpfree_features.patch",
        "ext/patches/mpfree_runtime_logs.patch",
        "ext/patches/muphasa_runtime_logs.patch",
        "ext/patches/multi_critical_features.patch",
        "ext/patches/multi_critical_runtime_logs.patch",
        "ext/patches/function_delaunay_supports.patch",
        # AIDA loads these runtime tables; compiler dependencies do not list them.
        "ext/AIDA/lists_of_decompositions/transitions_reduced_1.bin",
        "ext/AIDA/lists_of_decompositions/transitions_reduced_2.bin",
        "ext/AIDA/lists_of_decompositions/transitions_reduced_3.bin",
        "ext/AIDA/lists_of_decompositions/transitions_reduced_4.bin",
        "ext/AIDA/lists_of_decompositions/transitions_reduced_5.bin",
        "ext/AIDA/lists_of_decompositions/transitions_reduced_6.bin",
        "ext/AIDA/lists_of_decompositions/transitions_reduced_7.bin",
        "ext/AIDA/lists_of_decompositions/transitions_reduced_8.bin",
    }

    overlay_source_dirs = (
        "ext/mpfree/include",
        "ext/mpfree/mpp_utils_mod/include",
        "ext/mpfree/phat_mod/include",
        "ext/mpfree/scc_mod/include",
        "ext/function_delaunay/include",
        "ext/function_delaunay/mpfree_mod/include",
        "ext/function_delaunay/mpp_utils_mod/include",
        "ext/function_delaunay/multi_chunk_mod/include",
        "ext/function_delaunay/phat/include",
        "ext/function_delaunay/scc_mod/include",
        "ext/graphcode/include",
        "ext/graphcode/mpp_utils_mod/include",
        "ext/graphcode/phat_mod/include",
        "ext/Skyscraper-Invariant/include",
        "ext/Skyscraper-Invariant/src",
        "ext/deg_rips/include",
        "ext/multi_critical/include",
        "ext/multi_critical/mpfree_mod/include",
        "ext/multi_critical/mpp_utils_mod/include",
        "ext/multi_critical/multi_chunk_mod/include",
        "ext/multi_critical/phat_mod/include",
        "ext/multi_critical/scc_mod/include",
    )
    for rel_dir in overlay_source_dirs:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.name != ".DS_Store":
                required.add(path.relative_to(root).as_posix())

    muphasa_core = root / "ext/muphasa/mph"
    if muphasa_core.is_dir():
        for pattern in ("*.cpp", "*.h"):
            for path in sorted(muphasa_core.glob(pattern)):
                if path.is_file():
                    required.add(path.relative_to(root).as_posix())

    return {path for path in required if (root / path).is_file()}


def _ninja_dry_run_has_pending_work(output: str) -> bool:
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line == "ninja: no work to do.":
            continue
        if line.startswith("ninja: Entering directory"):
            continue
        if "Re-checking globbed directories" in line:
            continue
        if "Re-running CMake" in line:
            continue
        return True
    return False


def _wheel_build_dir(root: Path) -> Path:
    # pyproject.toml builds wheels in build/{wheel_tag}; use the one that was built.
    found = sorted(path.parent for path in (root / "build").glob("*/.ninja_deps"))
    if len(found) != 1:
        raise RuntimeError(
            f"Expected one build/<wheel_tag>/.ninja_deps, found {len(found)}; "
            "build a wheel first or pass --build-dir"
        )
    return found[0]


def _required_ext_files(root: Path, build_dir: Path) -> set[str]:
    if not (build_dir / ".ninja_deps").is_file():
        raise RuntimeError(f"Missing {build_dir}/.ninja_deps, run a local build first")

    try:
        dry_run_output = subprocess.check_output(
            ["ninja", "-C", str(build_dir), "-n"],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Could not find `ninja` on PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"`ninja -C {build_dir} -n` failed:\n{exc.output}") from exc
    if _ninja_dry_run_has_pending_work(dry_run_output):
        raise RuntimeError(
            "Build tree is not up to date. Run a clean full build before updating "
            f"the sdist ext whitelist.\nPending dry-run output:\n{dry_run_output}"
        )

    try:
        output = subprocess.check_output(
            ["ninja", "-C", str(build_dir), "-t", "deps"],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Could not find `ninja` on PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"`ninja -C {build_dir} -t deps` failed:\n{exc.output}") from exc

    ext_root = (root / "ext").resolve()
    required: set[str] = set()
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("ninja:", "warning:")):
            continue
        if line.endswith(("(VALID)", "(STALE)", "(MISSING)")):
            continue
        if line.startswith("CMakeFiles/") and ": #deps" in line:
            continue

        candidate = Path(line)
        if not candidate.is_absolute():
            candidate = (build_dir / candidate).resolve()
        else:
            candidate = candidate.resolve()

        if candidate.is_file() and ext_root in candidate.parents:
            required.add(candidate.relative_to(root).as_posix())

    required.update(_config_only_ext_files(root))

    return required


def _vendored_license_files(root: Path, required_ext_files: set[str]) -> set[str]:
    ext_root = root / "ext"
    licenses: set[str] = set()

    for rel_path in required_ext_files:
        current = (root / rel_path).parent
        while current == ext_root or ext_root in current.parents:
            for license_name in LICENSE_NAMES:
                candidate = current / license_name
                if candidate.is_file():
                    licenses.add(candidate.relative_to(root).as_posix())
            if current == ext_root:
                break
            current = current.parent

    return licenses


def _generated_block(
    required_ext_files: set[str], vendored_license_files: set[str]
) -> str:
    lines = [
        BEGIN_MARKER,
        "  # Generated from `ninja -C build/<wheel_tag> -t deps` plus config-only ext checks; update with",
        "  # `python tools/update_sdist_ext_whitelist.py --write`.",
    ]
    for path in sorted(required_ext_files):
        lines.append(f'  "{path}",')
    if vendored_license_files:
        lines.append("  # Vendored license files kept in the sdist.")
        for path in sorted(vendored_license_files):
            lines.append(f'  "{path}",')
    lines.append(END_MARKER)
    return "\n".join(lines)


def _replace_generated_block(pyproject_text: str, generated_block: str) -> str:
    try:
        before, rest = pyproject_text.split(BEGIN_MARKER, 1)
        _, after = rest.split(END_MARKER, 1)
    except ValueError as exc:
        raise RuntimeError(
            "Could not find generated ext include markers in pyproject.toml"
        ) from exc
    return before + generated_block + after


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Check or update the generated ext include block in pyproject.toml from "
            "the local Ninja dependency closure."
        )
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="rewrite pyproject.toml; without this flag the script only checks",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="Ninja build tree to read (default: the single build/<wheel_tag>)",
    )
    args = parser.parse_args()

    root = _repo_root()
    pyproject_path = root / "pyproject.toml"
    build_dir = _wheel_build_dir(root) if args.build_dir is None else args.build_dir.resolve()
    required_ext_files = _required_ext_files(root, build_dir)
    vendored_license_files = _vendored_license_files(root, required_ext_files)
    generated_block = _generated_block(required_ext_files, vendored_license_files)

    original = pyproject_path.read_text(encoding="utf-8")
    updated = _replace_generated_block(original, generated_block)

    summary = (
        f"{len(required_ext_files)} ext files + "
        f"{len(vendored_license_files)} license files"
    )
    if updated == original:
        print(f"{pyproject_path} already matches Ninja deps: {summary}")
        return 0

    if not args.write:
        print(
            f"{pyproject_path} is out of date: {summary}. "
            "Run `python tools/update_sdist_ext_whitelist.py --write`."
        )
        return 1

    pyproject_path.write_text(updated, encoding="utf-8")
    print(f"Updated {pyproject_path}: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
