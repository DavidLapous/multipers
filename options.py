"""Editable generation options for grade, SimplexTree and MMA scalar types, and Slicer persistence backends.

Persistence backends and columns select the backend rows compiled into libmultipers_core.
Verbose C++/Python metadata is resolved from tools/codegen/_registry.py.
"""

# Value type IDs: SimplexTree, MMA and stored Slicer grade dtypes. Slicer inputs of any of the four dtypes are
# converted to an enabled one.
VALUE_TYPES = [
    "int32",  # required: coordinate (squeezed) grades
    "float64",  # required: real grades, packed Slicers and MMA
    "int64",
    "float32",
]

# k-critical options
KCRITICAL = [
    True,  # needed for multi-critical filtrations
    False,
]

# Filtration container IDs
FILTRATION_CONTAINERS = [
    "Degree_rips",  # needed for DegreeRips
    "Flat_container",
    # "Nested_container",
]

# Scalar aliases used by generated SimplexTree conversion wrappers.
COARSENED_VALUE_TYPE = "int32"
REAL_VALUE_TYPE = "float64"

# Slicer persistence backend IDs, in display order
PERSISTENCE_BACKENDS = [
    "Matrix",  # required: default Slicer backend, minimal resolutions, module approximation
    "Clement",
    "Graph",  # required: degree-0 minimal presentations
    "GudhiCohomology",  # required: default non-vineyard Slicer
]

# Matrix and Clement column IDs (Gudhi::persistence_matrix::Column_types), in display order
COLUMN_TYPES = [
    "UNORDERED_SET",  # required: default column, Graph and GudhiCohomology
    "VECTOR",
    "INTRUSIVE_SET",
]
