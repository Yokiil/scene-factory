"""Tests for naked-LLM file-edit mode and collision/geometric plausibility evaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from conftest import require_mujoco
from scene_factory.core import (
    EvalCase,
    LLMConfig,
    LLMResponse,
    NAKED_EDIT_TOOLS,
    SceneAgent,
    ToolCall,
    evaluate_scene_plausibility,
    run_baseline_evaluation,
)


class _NakedMockModel:
    model = "naked-mock-v1"

    def __init__(self, xml_to_write: str) -> None:
        self.xml_to_write = xml_to_write
        self.seen_tool_names: list[list[str]] = []
        self.calls = 0

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        self.calls += 1
        self.seen_tool_names.append([t["function"]["name"] for t in (tools or [])])
        if self.calls == 1:
            return LLMResponse(
                content="Writing raw XML directly without simulator tools.",
                reasoning="Calculating tabletop height and half-extents internally.",
                tool_calls=(ToolCall("t1", "write_xml", {"xml": self.xml_to_write}),),
                usage={"prompt_tokens": 100, "completion_tokens": 80},
            )
        # Verify reasoning_content was echoed on follow-up turn for reasoning models.
        asst_msgs = [m for m in messages if m.get("role") == "assistant"]
        assert asst_msgs and asst_msgs[0].get("reasoning_content") == "Calculating tabletop height and half-extents internally."
        return LLMResponse(content="Scene written.", tool_calls=(), usage={"prompt_tokens": 140, "completion_tokens": 10})


def test_llm_config_root_url_normalizes_to_v1_chat_completions() -> None:
    assert LLMConfig("https://api.example.com", "gpt-6.2-sol").endpoint == "https://api.example.com/v1/chat/completions"
    assert LLMConfig("https://api.example.com/v1", "gpt-6.2-sol").endpoint == "https://api.example.com/v1/chat/completions"
    assert (
        LLMConfig("https://api.example.com/v1/chat/completions", "gpt-6.2-sol").endpoint
        == "https://api.example.com/v1/chat/completions"
    )


def test_naked_mode_exposes_only_edit_tools_and_blocks_verify(tmp_path: Path) -> None:
    clean_xml = """<mujoco model="clean_table">
      <worldbody>
        <geom type="plane" pos="0 0 0" size="3 3 0.05"/>
        <body name="table" pos="0 0 0.375">
          <geom type="box" size="0.45 0.35 0.375"/>
          <body name="welded_leg" pos="0.40 0.30 -0.002">
            <geom type="box" size="0.03 0.03 0.37"/>
          </body>
        </body>
        <body name="mug" pos="-0.15 0 0.802">
          <freejoint/>
          <geom type="cylinder" size="0.04 0.05" mass="0.25"/>
        </body>
        <body name="bowl" pos="0.18 0 0.782">
          <freejoint/>
          <geom type="box" size="0.07 0.07 0.03" mass="0.3"/>
        </body>
      </worldbody>
    </mujoco>"""
    mock = _NakedMockModel(clean_xml)
    agent = SceneAgent(mock, mode="naked", max_turns=4)
    res = agent.run("table with mug and bowl", output_dir=tmp_path / "naked_run", verify_final=False)

    assert res.wrote_xml is True
    assert tuple(res.trace.exposed_tools) == NAKED_EDIT_TOOLS
    assert mock.seen_tool_names[0] == ["write_xml", "edit_xml"]
    assert "verify_xml" not in mock.seen_tool_names[0]


def test_plausibility_evaluator_distinguishes_collision_floating_oob_and_valid(tmp_path: Path) -> None:
    # 1. Analytical checks work even without MuJoCo; full physics checks run when MuJoCo is installed.
    colliding_xml = """<mujoco><worldbody>
      <geom type="plane" pos="0 0 0" size="3 3 0.05"/>
      <body name="table" pos="0 0 0.375"><geom type="box" size="0.4 0.3 0.375"/></body>
      <body name="cup" pos="0 0 0.73"><freejoint/><geom type="box" size="0.05 0.05 0.06" mass="0.2"/></body>
    </worldbody></mujoco>"""
    rep_col = evaluate_scene_plausibility(colliding_xml, expected_min_bodies=2, expected_min_dynamic=1)
    assert rep_col.has_direct_collision is True
    assert "direct_collision" in rep_col.failure_reasons
    assert rep_col.geometry_plausible is False

    # 2. Floating + Out-of-bounds elevated object (placed at x=1.2 outside 0.4m table)
    oob_floating_xml = """<mujoco><worldbody>
      <geom type="plane" pos="0 0 0" size="3 3 0.05"/>
      <body name="table" pos="0 0 0.375"><geom type="box" size="0.4 0.3 0.375"/></body>
      <body name="cup" pos="1.2 0 0.85"><freejoint/><geom type="box" size="0.04 0.04 0.05" mass="0.2"/></body>
    </worldbody></mujoco>"""
    rep_oob = evaluate_scene_plausibility(oob_floating_xml, expected_min_bodies=2, expected_min_dynamic=1)
    assert rep_oob.has_floating is True
    assert rep_oob.has_out_of_bounds is True
    assert "support_out_of_bounds" in rep_oob.failure_reasons

    # 3. Scale hallucination (50m giant cup written in cm instead of m)
    giant_xml = """<mujoco><worldbody>
      <geom type="plane" pos="0 0 0" size="200 200 0.05"/>
      <body name="table" pos="0 0 0.375"><geom type="box" size="0.4 0.3 0.375"/></body>
      <body name="giant_cup" pos="0 0 26.0"><freejoint/><geom type="box" size="5.0 5.0 25.0" mass="1.0"/></body>
    </worldbody></mujoco>"""
    rep_scale = evaluate_scene_plausibility(giant_xml, expected_min_bodies=2, expected_min_dynamic=1)
    assert rep_scale.scale_plausible is False
    assert "scale_anomaly" in rep_scale.failure_reasons

    # 4. Full valid scene when MuJoCo is available
    require_mujoco()
    valid_xml = """<mujoco><worldbody>
      <geom type="plane" pos="0 0 0" size="3 3 0.05"/>
      <body name="table" pos="0 0 0.375"><geom type="box" size="0.45 0.35 0.375"/></body>
      <body name="mug" pos="-0.12 0 0.802"><freejoint/><geom type="cylinder" size="0.04 0.05" mass="0.25"/></body>
      <body name="box" pos="0.14 0 0.792"><freejoint/><geom type="box" size="0.05 0.05 0.04" mass="0.25"/></body>
    </worldbody></mujoco>"""
    cases = (EvalCase("mini_valid", "tier1_tabletop", "valid table", min_bodies=3, min_dynamic_bodies=2),)
    summary = run_baseline_evaluation(
        lambda: _NakedMockModel(valid_xml),
        tmp_path / "eval_out",
        mode="naked",
        no_plugins=True,
        cases=cases,
    )
    assert summary["overall"]["compile_rate"] == 1.0
    assert summary["overall"]["scene_collision_rate_among_compiled"] == 0.0
    assert summary["overall"]["geometry_plausible_rate"] == 1.0
    assert (tmp_path / "eval_out" / "REPORT.md").is_file()


def test_spatial_defaults_childclass_worldbody_fixture_and_rotated_support() -> None:
    xml_with_defaults_and_world_fixture = """<mujoco model="defaults_and_world_fixture">
      <compiler angle="degree"/>
      <default>
        <geom friction="0.8 0.01 0.001"/>
        <default class="dish"><geom type="cylinder" size="0.08 0.002"/></default>
        <default class="bottle"><geom type="cylinder"/></default>
      </default>
      <worldbody>
        <geom name="floor" type="plane" pos="0 0 0" size="4 4 0.05"/>
        <geom name="rear_wall" type="box" pos="0 2.0 1.2" size="2.5 0.05 1.2"/>
        <geom name="pedestal" type="box" pos="0 0 0.375" size="0.55 0.30 0.375" euler="0 0 35"/>
        <body name="plate_on_rotated" pos="-0.3277 -0.2294 0.753" euler="0 0 35">
          <freejoint/>
          <geom class="dish" mass="0.2"/>
        </body>
        <body name="bottle_on_rotated" pos="0.2457 0.1721 0.831" childclass="bottle">
          <freejoint/>
          <geom size="0.035 0.08" mass="0.3"/>
        </body>
      </worldbody>
    </mujoco>"""
    rep = evaluate_scene_plausibility(
        xml_with_defaults_and_world_fixture,
        expected_min_bodies=3,
        expected_min_dynamic=2,
    )
    assert rep.body_count == 3  # pedestal (_world_static non-wall) + 2 dynamic bodies; rear_wall excluded from count
    assert rep.dynamic_body_count == 2
    assert rep.non_trivial is True
    assert rep.has_floating is False
    assert rep.has_out_of_bounds is False
    assert rep.scale_plausible is True

    # Corner outside the 35-deg rotated 0.55x0.30 rectangle (even though inside its unrotated AABB!)
    oob_on_rotated_xml = xml_with_defaults_and_world_fixture.replace(
        'pos="-0.3277 -0.2294 0.753"',
        'pos="-0.48 0.45 0.753"',
    )
    rep_rot_oob = evaluate_scene_plausibility(
        oob_on_rotated_xml,
        expected_min_bodies=3,
        expected_min_dynamic=2,
    )
    assert rep_rot_oob.has_out_of_bounds is True
    assert "plate_on_rotated" in rep_rot_oob.out_of_bounds_bodies


def test_sspace_pairwise_relation_accuracy_detects_depth_y_inversion() -> None:
    ref_xml = """<mujoco><worldbody>
      <geom type="plane" size="3 3 0.05"/>
      <body name="table" pos="0 0 0.375"><geom type="box" size="0.45 0.35 0.375"/></body>
      <body name="plate" pos="-0.22 -0.14 0.77"><freejoint/><geom type="cylinder" size="0.09 0.015"/></body>
      <body name="bowl" pos="0.20 -0.12 0.78"><freejoint/><geom type="cylinder" size="0.07 0.025"/></body>
      <body name="mug" pos="-0.18 0.16 0.80"><freejoint/><geom type="cylinder" size="0.04 0.05"/></body>
      <body name="bottle" pos="0.24 0.18 0.84"><freejoint/><geom type="cylinder" size="0.035 0.09"/></body>
    </worldbody></mujoco>"""
    anchors = (
        ("plate", ("plate", "dish")),
        ("bowl", ("bowl",)),
        ("mug", ("mug", "cup")),
        ("bottle", ("bottle",)),
    )
    rep_aligned = evaluate_scene_plausibility(ref_xml, reference_xml=ref_xml, semantic_anchors=anchors)
    assert rep_aligned.sspace_total_relations >= 6
    assert rep_aligned.sspace_relation_accuracy == 1.0
    assert rep_aligned.sspace_flipped_relations == []

    # Invert Y depth coordinates (foreground <-> background mirror flip)
    inverted_y_xml = """<mujoco><worldbody>
      <geom type="plane" size="3 3 0.05"/>
      <body name="table" pos="0 0 0.375"><geom type="box" size="0.45 0.35 0.375"/></body>
      <body name="plate" pos="-0.22 0.14 0.77"><freejoint/><geom type="cylinder" size="0.09 0.015"/></body>
      <body name="bowl" pos="0.20 0.12 0.78"><freejoint/><geom type="cylinder" size="0.07 0.025"/></body>
      <body name="mug" pos="-0.18 -0.16 0.80"><freejoint/><geom type="cylinder" size="0.04 0.05"/></body>
      <body name="bottle" pos="0.24 -0.18 0.84"><freejoint/><geom type="cylinder" size="0.035 0.09"/></body>
    </worldbody></mujoco>"""
    rep_flipped = evaluate_scene_plausibility(inverted_y_xml, reference_xml=ref_xml, semantic_anchors=anchors)
    assert rep_flipped.sspace_relation_accuracy is not None
    assert rep_flipped.sspace_relation_accuracy < 1.0
    assert any(tag.startswith("Y(") for tag in rep_flipped.sspace_flipped_relations)

