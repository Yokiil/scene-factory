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
from .llm import LLMClient, LLMConfig, LLMResponse, ToolCall, load_llm_config
from .mjcf import FragmentCache, create_base_xml, inspect_xml_summary, merge_fragment
from .randomizer import RandomizedVariant, randomize_xml
from .tools import NAKED_EDIT_TOOLS, SceneToolbox, SceneWorkspace
from .trace import AgentTrace, export_sft_jsonl
from .verifier import VerificationReport, encode_png, is_mujoco_available, verify_mujoco_xml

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
    "create_base_xml",
    "encode_png",
    "evaluate_scene_plausibility",
    "export_sft_jsonl",
    "inspect_xml_summary",
    "is_mujoco_available",
    "load_llm_config",
    "merge_fragment",
    "randomize_xml",
    "run_baseline_evaluation",
    "verify_mujoco_xml",
]
