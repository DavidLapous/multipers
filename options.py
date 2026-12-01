"""Editable generation options for grade, SimplexTree and MMA scalar types.

Persistence backends and columns are runtime choices, not generated types.
Verbose C++/Python metadata is resolved from tools/codegen/_registry.py.
"""

# Value type IDs
VALUE_TYPES = [
    "int32",  # required
    "float64",  # required for MMA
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
