Compilation from sources
========================

`multipers` compilation
***********************

Use a C++20 toolchain, CMake, Ninja and GNU patch. For a full-feature build,
create a separate conda-forge environment:

.. code-block:: bash

   micromamba create -n multipers-build -c conda-forge \
     python=3.13 pip pytest 'gudhi>=3.13' 'numpy>=2' \
     cmake ninja cxx-compiler libboost-devel tbb-devel llvm-openmp \
     cgal-cpp gmp mpfr eigen
   micromamba activate multipers-build

On Windows, use the x64 MSVC tools with the Windows SDK and run these commands
in Git Bash. Git for Windows provides GNU patch in its ``usr/bin`` directory.
If another ``patch.exe`` is found first, pass
``-DMULTIPERS_PATCH_EXECUTABLE="C:/Program Files/Git/usr/bin/patch.exe"``
to CMake. Use a fresh build directory when upgrading from a build that cached
the Windows backend options as ``OFF``. Individual backends can still be
disabled explicitly, for example with ``-DMULTIPERS_ENABLE_AIDA=OFF``.

Clone with the bundled native backends and install:

.. code-block:: bash

   git clone --recurse-submodules https://github.com/DavidLapous/multipers.git
   cd multipers
   python -m pip install .

In an existing clone, use ``git submodule update --init --recursive`` first.
The Python GUDHI package is a runtime dependency; it does not replace the
GUDHI headers in the checkout. On a Python/platform combination without a
compatible PyPI GUDHI wheel, install GUDHI with conda-forge first.

For native development, configure and build directly if you want a compilation
database for your editor:

.. code-block:: bash

   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
   cmake --build build --parallel

Testing
*******

Run the tests against the installed package:

.. code-block:: bash

   (cd tests && PYTHONPATH="" python -m pytest -rv .)

External patches
****************

MSVC builds also apply the ``*_msvc.patch`` files in ``ext/patches/`` for
Muphasa, 2PAC, AIDA, Persistence-Algebra and Skyscraper. These changes apply to build
directory copies of the vendored sources. AIDA decomposition tables are generated
on demand rather than bundled in the wheels or source distribution.

For ``mpfree``, ``multi_critical``, and ``function_delaunay``, the build
automatically applies generated runtime-log patch overlays from:

.. code-block:: bash

  ext/patches/function_delaunay_runtime_logs.patch
  ext/patches/mpfree_runtime_logs.patch
  ext/patches/multi_critical_runtime_logs.patch

onto build-local header overlays before compiling the native extensions. The
vendored checkouts under ``ext/`` are not edited in place.
Vendored log patch workflow lives under ``ext/patches/``. Generate the tracked
patch artifacts from a configured build tree with:

.. code-block:: bash

  cmake --build build --target multipers_generate_ext_patches

Normal builds generate and apply overlays in the build tree; they do not
rewrite the tracked patch files. To refresh a tracked patch explicitly:

.. code-block:: bash

  python ext/patches/generate_ext_patches.py function_delaunay
  python ext/patches/generate_ext_patches.py mpfree
  python ext/patches/generate_ext_patches.py multi_critical_logs

Licensing of full-feature builds
********************************

When building `multipers` with the compiled external interfaces enabled
(`AIDA <https://github.com/JanJend/AIDA>`__,
`Persistence-Algebra <https://github.com/JanJend/Persistence-Algebra>`__,
`function_delaunay <https://bitbucket.org/mkerber/function_delaunay/>`__,
`mpfree <https://bitbucket.org/mkerber/mpfree/>`__,
`multi_critical <https://bitbucket.org/mkerber/multi_critical/>`__,
`multi_chunk <https://bitbucket.org/mkerber/multi_chunk/>`__),
the resulting distribution is provided under **GPL-3.0-or-later**.

See `THIRD_PARTY_NOTICES.md` at the repository root for the list of third-party components,
upstream references, and pinned revisions.
