import threading

import numpy as np

import multipers as mp


def _graph_slicer(scale=1.0, n=4000, m=12000):
    rng = np.random.default_rng(0)
    edges = rng.integers(0, n, size=(m, 2))
    edges = np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1)
    vertices = rng.random((n, 2))
    grades = np.r_[vertices, np.maximum(vertices[edges[:, 0]], vertices[edges[:, 1]]) + rng.random((len(edges), 2))]
    return mp.Slicer(return_type_only=True, dtype=np.float64)(
        np.r_[np.zeros(n + 1, np.int64), 2 * np.arange(1, len(edges) + 1, dtype=np.int64)],
        edges.astype(np.int32).ravel(),
        np.r_[np.zeros(n, np.int32), np.ones(len(edges), np.int32)],
        grades * scale,
    )


def test_graph_h0_reads_a_snapshot_while_the_slicer_is_replaced():
    # Before the fix, the unlocked sweep kept reading grades that an in-place replacement had freed; macOS
    # MallocScribble=1 turns those stale reads into wrong presentations or "relation grade must dominate" errors.
    def presentation(slicer):
        return slicer.minpres(degree=0, backend="graph", full_resolution=False)

    references = [presentation(_graph_slicer(scale)) for scale in (1.0, 0.5)]
    slicer = _graph_slicer()
    stop = threading.Event()

    def replace_in_place():  # Alternates exactly between the two reference filtrations.
        while not stop.is_set():
            slicer.normalize_filtrations([[0, 0], [2, 2]])
            slicer.normalize_filtrations([[0, 0], [0.5, 0.5]])

    thread = threading.Thread(target=replace_in_place)
    thread.start()
    try:
        results = [presentation(slicer) for _ in range(8)]
    finally:
        stop.set()
        thread.join()
    assert all(out == references[0] or out == references[1] for out in results)
