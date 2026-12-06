Contributions
#############

Feel free to contribute, report a bug, or ask for documentation
by `opening an issue <https://github.com/DavidLapous/multipers/issues>`_ or
sending me an email.

Example zoo
***********

There are not enough examples of utilization in the example zoo;
if you can, and have a new example in mind please fill an issue and open a pull request
or contact me via email to add it.

Building the documentation
==========================

These examples are build with :code:`sphinx`, with the :code:`sphinxcontrib-bibtex` and :code:`myst_nb` extensions 
to compile the notebooks that are located in :code:`docs/notebooks`, and that are in the list given in 
the block 
of the :code:`docs/index.rst` file


.. code-block:: rst

  .. toctree::
    :caption: Example zoo:


Then, the following command builds the documentation of multipers, in the
:code:`_build/html` folder.


.. code-block:: sh

  sh build_doc.sh

The script runs :code:`sphinx-apidoc` and then calls Sphinx directly with
:code:`sphinx-build -M html . _build`, so it does not require a docs
:code:`Makefile`.

After a successful HTML build, the script reports findings from the
read-only notebook output checker. Findings are advisory for the build.
To run the checker separately, use :code:`python ../tools/check_notebook_outputs.py`
from :code:`docs/`.

Math aliases
------------

Notebooks are written in their Jupytext percent :code:`.py` files, paired with
the :code:`.ipynb` files that Sphinx renders (the :code:`.py` files are local
authoring sources). The :code:`docs/math_macros.json` registry defines
``\CoeffField`` for ``\mathbb{k}``, the generic coefficient field,
``\Hilb`` for ``\mathrm{HF}``, and ``\Rank`` for ``\operatorname{rank}``.
Use these aliases in notebook Markdown math.

Before building, :code:`build_doc.sh` runs

.. code-block:: sh

  python expand_math_macros.py

which converts one way, from each :code:`.py` whose Markdown math uses an
alias to its :code:`.ipynb`: it rewrites the Markdown cells from the
:code:`.py` with the aliases expanded inside Markdown math only, and keeps code
cells, outputs and metadata byte for byte. Rebuild after editing
:code:`math_macros.json` to refresh the notebooks.
Notebooks whose :code:`.py` is absent, as on CI, are skipped.
To refresh or check given notebooks only, pass their paths:

.. code-block:: sh

  python expand_math_macros.py --check notebooks/invariants/rank_invariant.py

The helper writes nothing if a code cell or the cell layout differs between
the two files. Convert with Jupytext first, for example
:code:`jupytext --to ipynb --update notebooks/invariants/rank_invariant.py`,
which keeps existing outputs, then run the helper again.
Use the one-way commands above for subsequent updates. :code:`jupytext --sync`
can copy the expanded math back into the :code:`.py` source.

Feature additions
*****************

The :code:`multipers` library is meant to be a general multiparameter persistence library for machine learning;
if you find an invariant that is not implemented in multipers, and want to help me 
integrate it, your contribution is welcome!
This library doesn't have a stable API, so the preferable 
way to add features to this library is to contact me by email.


Bug reports
***********

If you find a bug somewhere in the library, or find that some feature are not
properly documented, please open an issue on GitHub.
Regarding errors, minimal examples are preferred. 
Also, please mention if you're willing to fix the issue with a pull request.

Discussions
***********

Other matters can be discussed in the 
`discussion tab of GitHub <https://github.com/DavidLapous/multipers/discussions>`_.

