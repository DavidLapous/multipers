"""Internal registry for Tempita code-generation option IDs."""

# ID -> (C++ type, Python dtype symbol, short suffix)
VALUE_TYPE_REGISTRY = {
    "int32": ("int32_t", "np.int32", "i32"),
    "int64": ("int64_t", "np.int64", "i64"),
    "float32": ("float", "np.float32", "f32"),
    "float64": ("double", "np.float64", "f64"),
}

# Container ID -> short name used in generated class names
FILTRATION_CONTAINER_SHORT_NAMES = {
    "Nested_container": "Dynamic",
    "Degree_rips": "Flat",
    "Flat_container": "Contiguous",
}
