"""Core Scene-to-MJCF v2 engine: multimodal Agent, MuJoCo verifier, randomizer, and trace."""

from .agent import AgentResult, SceneAgent
from .assets import AssetCatalog, AssetEntry
from .eval_baseline import (
    DEFAULT_EVAL_CASES,
    EvalCase,
    ScenePlausibilityReport,
    evaluate_scene_plausibility,
    run_baseline_evaluation,
)
from .glb import convert_glb_to_geometry, extract_cavity_profile, parse_glb_primitives
from .image_ops import crop_and_annotate_image
from .llm import LLMClient, LLMConfig, LLMResponse, ToolCall, load_llm_config
from .mjcf import (
    FragmentCache,
    compute_camera_pose,
    create_base_xml,
    inspect_xml_summary,
    merge_fragment,
    set_xml_camera,
)
from .randomizer import RandomizedVariant, randomize_xml
from .tools import NAKED_EDIT_TOOLS, SceneToolbox, SceneWorkspace, resolve_lean_placement, resolve_support_placement
from .trace import AgentTrace, export_sft_jsonl
from .verifier import VerificationReport, encode_png, is_mujoco_available, settle_xml_poses, verify_mujoco_xml

__all__ = [
    "AgentResult",
    "AgentTrace",
    "AssetCatalog",
    "AssetEntry",
    "DEFAULT_EVAL_CASES",
    "EvalCase",
    "FragmentCache",
    "LLMClient",
    "LLMConfig",
    "LLMResponse",
    "NAKED_EDIT_TOOLS",
    "RandomizedVariant",
    "SceneAgent",
    "ScenePlausibilityReport",
    "SceneToolbox",
    "SceneWorkspace",
    "ToolCall",
    "VerificationReport",
    "compute_camera_pose",
    "convert_glb_to_geometry",
    "create_base_xml",
    "crop_and_annotate_image",
    "encode_png",
    "evaluate_scene_plausibility",
    "export_sft_jsonl",
    "extract_cavity_profile",
    "inspect_xml_summary",
    "is_mujoco_available",
    "load_llm_config",
    "merge_fragment",
    "parse_glb_primitives",
    "randomize_xml",
    "resolve_lean_placement",
    "resolve_support_placement",
    "run_baseline_evaluation",
    "set_xml_camera",
    "settle_xml_poses",
    "verify_mujoco_xml",
]
