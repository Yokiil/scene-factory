"""XML-to-3D spatial geometry, analytical collision checking, S-Space benchmark, and readout math."""

from .benchmark import (
    ALL_BENCHMARK_LEVELS,
    BENCHMARK_SCHEMA_VERSION,
    DEFAULT_BENCHMARK_LEVELS,
    XML_PROMPT_TEMPLATES,
    BenchmarkSample,
    build_compact_xml,
    generate_xml_spatial_benchmark,
)
from .geometry import (
    BodyGeometry,
    GeomOBB,
    PairCollision,
    SpatialAnalysis,
    analyze_xml_spatial,
    geom_signed_distance,
    obb_signed_distance,
    z_align_rot,
)
from .sspace_probe import (
    SpatialBoxProbe,
    cross_modal_subspace_alignment,
    evaluate_collision_methods,
    fit_contrast_axis,
    fit_spatial_box_probe,
    predict_box_collision,
    steering_delta_for_separation,
)

__all__ = [
    "ALL_BENCHMARK_LEVELS",
    "BENCHMARK_SCHEMA_VERSION",
    "BenchmarkSample",
    "BodyGeometry",
    "DEFAULT_BENCHMARK_LEVELS",
    "GeomOBB",
    "PairCollision",
    "SpatialAnalysis",
    "SpatialBoxProbe",
    "XML_PROMPT_TEMPLATES",
    "analyze_xml_spatial",
    "build_compact_xml",
    "cross_modal_subspace_alignment",
    "evaluate_collision_methods",
    "fit_contrast_axis",
    "fit_spatial_box_probe",
    "generate_xml_spatial_benchmark",
    "geom_signed_distance",
    "obb_signed_distance",
    "predict_box_collision",
    "steering_delta_for_separation",
    "z_align_rot",
]
