"""End-to-end tests for the multimodal SceneAgent, self-correction loop, and SFT trace export."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from typing import Any

from conftest import require_mujoco
from scene_factory.cordis import CordisContext, apply_cordis_config
from scene_factory.core import (
    AssetCatalog,
    LLMResponse,
    SceneAgent,
    ToolCall,
    export_sft_jsonl,
)


def _tiny_png_bytes() -> bytes:
    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    raw = b"\x00\xff\x00\x00\x00\xff\x00\x00\x00\x00\xff\xff\xff\xff"
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


class ScriptedSelfCorrectingVLM:
    """Simulates a VLM that builds, sees MuJoCo failure/renders, self-corrects, and verifies."""

    model = "mock-vlm-2026"

    def __init__(self, table_h: float, mug_h: float) -> None:
        self.table_h = table_h
        self.mug_h = mug_h
        self.calls = 0
        self.seen_messages: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        self.calls += 1
        self.seen_messages.append(list(messages))

        if self.calls == 1:
            return LLMResponse(
                content="Let me search for a table and mug in the asset library first.",
                tool_calls=(ToolCall("c1", "search_assets", {"query": "table mug"}),),
                usage={"prompt_tokens": 120, "completion_tokens": 30},
            )
        if self.calls == 2:
            # Deliberately place the mug intersecting the table to trigger physical self-correction.
            return LLMResponse(
                content="Inserting table and mug, then running MuJoCo verification.",
                tool_calls=(
                    ToolCall(
                        "c2",
                        "insert_asset",
                        {"asset_id": "kd_table_01", "name": "table_1", "pos": [0.0, 0.0, self.table_h / 2.0], "dynamic": False},
                    ),
                    ToolCall(
                        "c3",
                        "insert_asset",
                        {"asset_id": "kd_mug_01", "name": "mug_1", "pos": [0.0, 0.0, self.table_h - 0.04], "dynamic": True},
                    ),
                    ToolCall("c4", "verify_xml", {"settle_steps": 80, "render": True}),
                ),
                usage={"prompt_tokens": 220, "completion_tokens": 60},
            )
        if self.calls == 3:
            # Self-correct mug z height after reading MuJoCo diagnostics and rendered views.
            return LLMResponse(
                content="The mug penetrated the tabletop and moved. Raising it cleanly onto the top surface.",
                tool_calls=(
                    ToolCall(
                        "c5",
                        "insert_asset",
                        {
                            "asset_id": "kd_mug_01",
                            "name": "mug_1",
                            "pos": [0.0, 0.0, self.table_h + self.mug_h / 2.0 + 0.002],
                            "dynamic": True,
                        },
                    ),
                    ToolCall("c6", "verify_xml", {"settle_steps": 80, "render": True}),
                ),
                usage={"prompt_tokens": 350, "completion_tokens": 55},
            )
        return LLMResponse(
            content="The high-fidelity MuJoCo XML scene is verified and stable.",
            tool_calls=(),
            usage={"prompt_tokens": 410, "completion_tokens": 20},
        )


def test_multimodal_self_correcting_agent_and_sft_export(tmp_path: Path) -> None:
    require_mujoco()
    ref_img = tmp_path / "reference.png"
    ref_img.write_bytes(_tiny_png_bytes())

    catalog = AssetCatalog()
    table_h = catalog.get("kd_table_01").bbox_m[2]
    mug_h = catalog.get("kd_mug_01").bbox_m[2]

    cordis = CordisContext()
    apply_cordis_config(cordis, Path("config/cordis.toml"))

    vlm = ScriptedSelfCorrectingVLM(table_h, mug_h)
    agent = SceneAgent(vlm, catalog=catalog, cordis=cordis, max_turns=8)
    out_dir = tmp_path / "run_01"
    result = agent.run(
        "根据参考图生成一个餐桌和马克杯的 MuJoCo 场景",
        images=[ref_img],
        output_dir=out_dir,
        randomize_count=3,
        seed=7,
    )

    assert result.verification.compiled is True
    assert result.verification.settled_stable is True
    assert result.verification.score == 1.0
    assert result.trace.turns == 4
    assert len(result.variants) == 3
    assert (out_dir / "scene.xml").is_file()
    assert (out_dir / "trace.json").is_file()
    assert len(list((out_dir / "variants").glob("variant_*.xml"))) == 3

    # Verify input image reached turn 1 and rendered MuJoCo views reached turn 3.
    first_user = vlm.seen_messages[0][1]["content"]
    assert isinstance(first_user, list) and any(item.get("type") == "image_url" for item in first_user)
    if result.verification.render_error is None:
        turn3_roles = [m["role"] for m in vlm.seen_messages[2]]
        assert turn3_roles.count("user") >= 2

    # Export SFT JSONL directly from saved trace.json.
    sft_out = tmp_path / "sft.jsonl"
    export_info = export_sft_jsonl([out_dir / "trace.json"], sft_out, min_score=0.9)
    assert export_info["exported"] == 1
    row = json.loads(sft_out.read_text(encoding="utf-8").strip())
    assert row["reward"] == 1.0
    assert "mjcf_prompt_hints" in row["cordis_plugin_names"]
    assert any(m["role"] == "tool" for m in row["messages"])


def test_naked_agent_runs_with_zero_cordis_plugins(tmp_path: Path) -> None:
    require_mujoco()
    catalog = AssetCatalog()
    table_h = catalog.get("kd_table_01").bbox_m[2]
    mug_h = catalog.get("kd_mug_01").bbox_m[2]

    # Empty CordisContext proves no constraints are welded into SceneAgent.
    agent = SceneAgent(
        ScriptedSelfCorrectingVLM(table_h, mug_h),
        catalog=catalog,
        cordis=CordisContext(),
    )
    result = agent.run("table and mug", output_dir=tmp_path / "naked")
    assert result.verification.settled_stable is True
    assert result.trace.cordis_plugins == []


def test_declared_movable_static_replacement_and_stale_cleanup() -> None:
    from scene_factory.core.tools import SceneToolbox
    from scene_factory.core.verifier import is_mujoco_available

    tb = SceneToolbox()
    ws = tb.workspace

    # Path 1: accidentally inserting a static table with default dynamic=True, then replacing with dynamic=False
    r1, _ = tb.execute(
        "insert_asset",
        {"asset_id": "kd_table_01", "name": "table_1", "support": "floor", "dynamic": True},
    )
    assert r1["ok"] is True and "table_1" in ws.declared_movable

    r2, _ = tb.execute(
        "insert_asset",
        {"asset_id": "kd_table_01", "name": "table_1", "support": "floor", "dynamic": False},
    )
    assert r2["ok"] is True and "table_1" not in ws.declared_movable

    # Insert a movable mug on table_1
    r3, _ = tb.execute(
        "insert_asset",
        {"asset_id": "kd_mug_01", "name": "mug_1", "support": "table_1", "dynamic": True},
    )
    assert r3["ok"] is True and "mug_1" in ws.declared_movable

    # Anti-cheat check: stripping <freejoint .../> via edit_xml keeps mug_1 in required_dynamic
    import re

    fj_match = re.search(r"<freejoint\b[^>]*/>", ws.xml)
    assert fj_match is not None
    frozen_res, _ = tb.execute("edit_xml", {"old_text": fj_match.group(0), "new_text": ""})
    assert frozen_res["ok"] is True
    assert "mug_1" in ws.physics_contract()["required_dynamic"]
    if is_mujoco_available():
        ver_cheat, _ = tb.execute("verify_xml", {"settle_steps": 60, "render": False})
        assert ver_cheat["verification"]["settled_stable"] is False
        assert any("missing_free_body: mug_1" in f for f in ver_cheat["verification"]["failure_reasons"])

    # Path 2: renaming mug_1 -> mug_2 via edit_xml leaves stale mug_1 in declared_movable until removed via edit_object
    assert tb.execute("edit_xml", {"old_text": 'name="mug_1"', "new_text": 'name="mug_2"'})[0]["ok"]
    assert "mug_1" in ws.declared_movable

    # Moving a body no longer in <worldbody> must fail, and completely unknown names must fail
    assert tb.execute("edit_object", {"name": "mug_1", "action": "move", "delta_m": [0.01, 0, 0]})[0]["ok"] is False
    assert tb.execute("edit_object", {"name": "ghost_body", "action": "remove"})[0]["ok"] is False

    # Removing stale mug_1 via edit_object cleanly unregisters it from workspace state
    rem_stale, _ = tb.execute("edit_object", {"name": "mug_1", "action": "remove"})
    assert rem_stale["ok"] is True and rem_stale["affected"] == ["mug_1"]
    assert "mug_1" not in ws.declared_movable


def test_insert_asset_top_level_schema_and_single_item_settle_rollback(monkeypatch) -> None:
    from scene_factory.core import tools as tools_mod
    from scene_factory.core.tools import TOOL_SCHEMAS, SceneToolbox

    insert_schema = next(s["function"] for s in TOOL_SCHEMAS if s["function"]["name"] == "insert_asset")
    top_props = insert_schema["parameters"]["properties"]
    item_props = top_props["items"]["items"]["properties"]
    assert "material_crop" in top_props and "material_crop" in item_props
    assert "rgba" in top_props and "rgba" in item_props

    tb = SceneToolbox()
    ws = tb.workspace
    ok_single, _ = tb.execute(
        "insert_asset",
        {
            "asset_id": "shape:box:0.20x0.20x0.02",
            "name": "coaster",
            "support": "floor",
            "dynamic": False,
            "rgba": [0.8, 0.6, 0.4, 1.0],
            "material_crop": [0.1, 0.1, 0.5, 0.5],
        },
    )
    assert ok_single["ok"] is True
    assert ws.material_crops["coaster"] == (0.1, 0.1, 0.5, 0.5)

    snap_xml = ws.xml
    monkeypatch.setattr(
        tools_mod,
        "settle_xml_poses",
        lambda xml, **_kw: (
            xml,
            {
                "ok": True,
                "settled_count": 0,
                "steps_run": 100,
                "max_displacement_m": 0.4,
                "final_max_penetration_m": 0.0,
                "rolled_back_falls": ["unstable_berry"],
                "bodies": [],
            },
        ),
    )
    bad_settle, _ = tb.execute(
        "insert_asset",
        {
            "asset_id": "shape:ellipsoid:0.03x0.03x0.03",
            "name": "unstable_berry",
            "support": "coaster",
            "settle": True,
            "material_crop": [0.2, 0.2, 0.4, 0.4],
        },
    )
    assert bad_settle["ok"] is False
    assert bad_settle["rolled_back"] is True
    assert ws.xml == snap_xml
    assert "unstable_berry" not in ws.declared_movable
    assert "unstable_berry" not in ws.body_assets
    assert "unstable_berry" not in ws.material_crops
    assert "unstable_berry" not in ws.body_supports


def test_edit_object_replace_bowl_preserves_contents_without_duplicates() -> None:
    import xml.etree.ElementTree as ET
    from scene_factory.core.tools import SceneToolbox
    from scene_factory.core.verifier import (
        is_mujoco_available,
        verify_lift_separation,
        verify_mujoco_xml,
    )

    tb = SceneToolbox()
    ws = tb.workspace
    use_settle = is_mujoco_available()

    init_res, _ = tb.execute(
        "insert_asset",
        {
            "settle": use_settle,
            "items": [
                {"asset_id": "shape:box:1.2x1.0x0.06", "name": "table", "pos": [0, 0, 0.7], "dynamic": False},
                {"asset_id": "shape:box:0.58x0.295x0.016", "name": "tray", "mass_kg": 0.75, "support": "table"},
                {
                    "asset_id": "bowl_001",
                    "name": "bowl_0",
                    "support": "tray",
                    "surface_xy": [-0.14, 0.0],
                },
                {
                    "asset_id": "kd_bowl_01",
                    "name": "bowl_1",
                    "scale": 1.04,
                    "support": "tray",
                    "surface_xy": [0.13, 0.0],
                },
                {
                    "asset_id": "shape:ellipsoid:0.085x0.08x0.065",
                    "name": "icecream",
                    "relation": "inside",
                    "support": "bowl_0",
                },
                {
                    "asset_id": "shape:cylinder:0.11x0.11x0.035",
                    "name": "crumble",
                    "relation": "inside",
                    "support": "bowl_1",
                },
                {
                    "asset_id": "shape:ellipsoid:0.032x0.032x0.026",
                    "name": "fruit",
                    "support": "crumble",
                },
            ],
        },
    )
    assert init_res["ok"] is True
    pre_replace_xml = ws.xml

    # Invalid replacement asset must roll back atomically
    bad_rep, _ = tb.execute(
        "edit_object",
        {"name": "bowl_0", "action": "replace", "asset_id": "nonexistent_bowl_999"},
    )
    assert bad_rep["ok"] is False and bad_rep["rolled_back"] is True
    assert ws.xml == pre_replace_xml

    # Replace bowl_0 with kd_bowl_01 while preserving icecream inside it and leaving zero duplicate bodies/meshes
    rep, _ = tb.execute(
        "edit_object",
        {
            "name": "bowl_0",
            "action": "replace",
            "asset_id": "kd_bowl_01",
            "scale": 0.90,
            "rgba": [0.95, 0.94, 0.9, 1.0],
            "settle": use_settle,
        },
    )
    assert rep["ok"] is True, rep
    assert rep["replaced"] == "bowl_0"
    assert "icecream" in rep["repositioned_children"]
    assert ws.body_assets["bowl_0"] == ("kd_bowl_01", 0.9)

    root = ET.fromstring(ws.xml)
    world = root.find("worldbody")
    assert world is not None
    body_names = [b.get("name") for b in world.findall("body")]
    assert body_names.count("bowl_0") == 1
    assert body_names.count("icecream") == 1
    assert len(body_names) == 7

    asset_el = root.find("asset")
    if asset_el is not None:
        referenced_meshes = {g.get("mesh") for g in world.iter("geom") if g.get("mesh")}
        defined_meshes = {m.get("name") for m in asset_el.findall("mesh")}
        assert defined_meshes == referenced_meshes

    if use_settle:
        vrep = verify_mujoco_xml(ws.xml, settle_steps=180, render=False, **ws.physics_contract())
        assert vrep.compiled is True
        assert vrep.settled_stable is True
        assert vrep.score == 1.0
        assert ("icecream", "bowl_0") in vrep.support_pairs

        lift = verify_lift_separation(
            ws.xml,
            "bowl_0",
            stationary_bodies=("bowl_1", "tray"),
            carried_bodies=("icecream",),
            lift_height_m=0.12,
            steps=120,
        )
        assert lift["passed"] is True, lift


def test_draw_bbox_comparison_overlay_pure_stdlib() -> None:
    from scene_factory.core.image_ops import (
        decode_image_rgb,
        draw_bbox_comparison_overlay,
        encode_rgb_png,
    )

    base_png = encode_rgb_png(160, 120, bytes([210, 215, 220] * (160 * 120)))
    overlay_png = draw_bbox_comparison_overlay(
        base_png,
        [
            {
                "bbox_norm": [0.12, 0.18, 0.48, 0.76],
                "label": "REF:BOWL_0 (0.94)",
                "rgb": (40, 220, 120),
                "dashed": False,
            },
            {
                "bbox_norm": [0.14, 0.20, 0.50, 0.78],
                "label": "PROJ:BOWL_0 [IOU=0.86]",
                "rgb": (1.0, 0.45, 0.15),
                "dashed": True,
            },
        ],
        target_long_side=320,
    )
    assert overlay_png[:8] == b"\x89PNG\r\n\x1a\n"
    w, h, rgb = decode_image_rgb(overlay_png)
    assert (w, h) == (320, 240)
    # Verify overlay altered background pixels with box strokes & label pills
    bg_triplet = bytes([210, 215, 220])
    diff_pixels = sum(1 for i in range(0, len(rgb), 3) if rgb[i : i + 3] != bg_triplet)
    assert diff_pixels > 400
