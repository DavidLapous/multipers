"""Internal registry for Tempita code-generation option IDs."""

# ID -> (C++ type, Python dtype symbol, short suffix)
VALUE_TYPE_REGISTRY = {
    "int32": ("int32_t", "np.int32", "i32"),
    "int64": ("int64_t", "np.int64", "i64"),
    "float32": ("float", "np.float32", "f32"),
    "float64": ("double", "np.float64", "f64"),
}

# Value type ID -> fixed GUDHI Grade_scalar tag, in canonical order: the order of the stored grade dtype rows and of
# `available_dtype`. Generated SimplexTree and MMA IDs keep the configured VALUE_TYPES order.
GRADE_SCALAR_TAGS = {
    "int32": "Int32",
    "int64": "Int64",
    "float32": "Float32",
    "float64": "Float64",
}

# Stored grade dtypes every build needs: int32 for coordinate (squeezed) grades, float64 for real grades, packed
# Slicers and module approximation.
REQUIRED_VALUE_TYPES = ("int32", "float64")

# Container ID -> short name used in generated class names
FILTRATION_CONTAINER_SHORT_NAMES = {
    "Nested_container": "Dynamic",
    "Degree_rips": "Flat",
    "Flat_container": "Contiguous",
}

# Persistence backend ID -> its rows, as calls to the row helpers of multipers/gudhi/Persistence_provider_interface.cpp.
# A row naming {column} is emitted once per enabled column; the others have UNORDERED_SET columns only.
PERSISTENCE_BACKEND_ROWS = {
    "Matrix": (
        'matrix_row<Column_types::{column}>("{column}", false)',
        'matrix_row<Column_types::{column}>("{column}", true)',
    ),
    "Clement": ('clement_row<Column_types::{column}>("{column}")',),
    "Graph": ("graph_row(false)", "graph_row(true)"),
    "GudhiCohomology": ("cohomology_row()",),
}

# Column IDs: Gudhi::persistence_matrix::Column_types identifiers.
COLUMN_TYPES = ("UNORDERED_SET", "VECTOR", "INTRUSIVE_SET")

# Rows every build needs. Matrix with UNORDERED_SET columns is GUDHI's Slicer(complex) default and backs packed
# Slicers, minimal resolutions and end curves; its vineyard rows back module approximation and landscapes; Graph backs
# degree-0 minimal presentations; GudhiCohomology is the default non-vineyard Python Slicer.
REQUIRED_PERSISTENCE_BACKENDS = ("Matrix", "Graph", "GudhiCohomology")
REQUIRED_COLUMN_TYPES = ("UNORDERED_SET",)
