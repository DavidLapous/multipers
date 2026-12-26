`multipers` : Multiparameter Persistence for Machine Learning
===============================================================


This library focuses on providing easy to use and performant tools for
applied **multi**\parameter **pers**\istence.
It is also meant to be integrated in the `Gudhi Library <https://gudhi.inria.fr>`_, 
so you can expect to see some similar implementations, for instance
the `SimplexTreeMulti <notebooks/simplex_tree_by_hand.html>`_.




Quick introduction to Multiparameter Persistence
************************************************

This library allows computing several representations from "geometrical datasets," e.g., point clouds, images, graphs, that have multiple scales.

A well-known example is the following one.
Pick a point cloud that has diffuse noise, or on which the sampling measure has some interesting properties, e.g., in the following example, the measure has three modes.

Then, one can define a two-parameter grid (filtration) of topological spaces (on the left) from a point cloud :math:`P` on which we compute the persistence of some topological structures (here cycles).

Let :math:`c(p)` be a codensity score, with smaller values for denser points.
The filtration :math:`X` uses offset radius :math:`r` and codensity threshold
:math:`s`.

.. math::
  X_{r,s} = \bigcup_{p \in P,\, c(p)\le s} B(p,r)
  = \{x\in\mathbb{R}^2\mid \exists p\in P,\ c(p)\le s,\ d(x,p)\le r\}.

The green shape on the left represents the lifetime of the biggest annulus. On the right, each cycle appearing on the left gets a colored shape (the color is only a label), and the shape of this colored shape represents the lifetime of this cycle in this two-parameter grid.

In our case, the big green shape on the left corresponds to the largest green shape appearing on the right, recovering the structure of the annulus here.

.. image:: 1.png
  :alt: Alt text

The magic part is that we never had to choose any parameter to remove the noise in this construction, but the annulus still naturally appears!

A more striking example is the following one.

Using the same constructions, we can identify topological structure, and their size, in a parameter-free approach, even when the majority of the signal is noise.

In this example, the shape associated with each cycle can be identified from:

 * Their radius: The smaller cycle will naturally live more on the "left" (smaller radius).
 * Their concentration: Cycles having more concentration will appear lower than others (smaller co-density).

Notice that this construction is also very stable with respect to noise. The more noise is added, the smaller the "rainbow strip" is, and the more the "large shape" (i.e., significant cycles) are visible.


.. image:: 2.png
  :alt: alt text

We also provide several other descriptors. In the following example from the same dataset, the Hilbert decomposition signed measure, the Euler decomposition signed measure, and the rank decomposition signed measure.

.. image:: 3.png
  :alt: alt text


Quickstart
**********

Install the published package in your Python environment:

.. code-block:: bash

   python -m pip install multipers

For an upcoming version or when a dependency has no compatible PyPI wheel,
see :doc:`compilation`.

Citation
********

Please cite `multipers` if using it in a research paper. You can use the key 

.. code-block:: bibtex

  @article{multipers,
    title = {Multipers: {{Multiparameter Persistence}} for {{Machine Learning}}},
    shorttitle = {Multipers},
    author = {Loiseaux, David and Schreiber, Hannah},
    year = {2024},
    month = nov,
    journal = {Journal of Open Source Software},
    volume = {9},
    number = {103},
    pages = {6773},
    issn = {2475-9066},
    doi = {10.21105/joss.06773},
    langid = {english},
  }


For theoretical references:
 - Module Approximation :cite:p:`loiseauxMultiparameterModuleApproximation2025`
 - Module Decomposition Representations :cite:p:`loiseauxFrameworkFastStable2023`
 - Signed Barcodes as Signed Measures :cite:p:`loiseauxStableVectorizationMultiparameter2023`
 - Differentiability and Multiparameter Persistence :cite:p:`scoccolaDifferentiabilityOptimizationMultiparameter2024`
 - AIDA decomposition :cite:p:`deyDecomposingMultiparameterPersistence2025`
 - multipers :cite:p:`loiseauxMultipersMultiparameterPersistence2024`
 - mpfree :cite:p:`kerberFastMinimalPresentations2021`
 - function_delaunay :cite:p:`alonsoDelaunayBifiltrationsFunctions2024`
 - Filtration-domination edge collapse :cite:p:`alonsoFiltrationdominationBifilteredGraphs2023`
 - Core bifiltration :cite:p:`blaserCoreBifiltration2025`
 - MCbiF :cite:p:`schindlerMCbiFMeasuringTopological2025`


.. toctree::
  :caption: Build, contribs, and bib

  compilation
  contributions
  bibliography


.. toctree::
  :caption: Introduction

  notebooks/multipers_intro
  notebooks/simplex_tree_by_hand
  notebooks/plots



.. toctree::
  :caption: Filtrations

  notebooks/filtrations/rips
  notebooks/filtrations/function_delaunay
  notebooks/filtrations/delaunay_core_bifiltration
  notebooks/filtrations/mcbif_toy_examples
  notebooks/filtrations/cubical
  notebooks/filtrations/degree_rips_interface
  notebooks/filtrations/rhomboid_bifiltration


.. toctree::
  :caption: Operations

  notebooks/representative_cycles
  notebooks/ops/AIDA
  notebooks/ops/minimal_presentations_resolutions
  notebooks/ops/multicritical_free_implicit_resolution

.. toctree::
  :caption: Invariants

  notebooks/invariants/hilbert_function
  notebooks/invariants/rank_invariant
  notebooks/invariants/signed_measure
  notebooks/invariants/fibered_barcode
  notebooks/invariants/projected_barcode
  notebooks/invariants/skyscraper_filtered_landscape
  notebooks/invariants/birth_curves
  notebooks/invariants/betti_table
  notebooks/invariants/module_approximation

.. toctree::
  :caption: Distances

  notebooks/distances/matching_distance
  notebooks/distances/sm_distance
  notebooks/distances/integral_distance
  notebooks/distances/signed_integral_distance

.. toctree::
  :caption: Example zoo

  notebooks/example_zoo/time_series_classification
  notebooks/example_zoo/graph_classification
  notebooks/example_zoo/molecular_embedding
  notebooks/example_zoo/immuno_img
  notebooks/example_zoo/mcbif_wild_mice
  notebooks/example_zoo/barcode_from_rank_signed_measure

.. toctree::
  :caption: Differentiation

  notebooks/differentiability/differentiability_by_hand
  notebooks/differentiability/rips_density_autodiff
  notebooks/differentiability/graph_autodiff

.. toctree::
  :caption: Modules and Functions tree
  :maxdepth: 2

  source/modules






Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
