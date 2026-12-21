"""Tests for AssetCatalog, multi-part convex meshes, FragmentCache, and MJCF assembly."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from scene_factory.core import (
    AssetCatalog,
    FragmentCache,
    SceneToolbox,
    create_base_xml,
    inspect_xml_summary,
    merge_fragment,
)
from scene_factory.core.mjcf import patch_xml
from scene_factory.spatial import analyze_xml_spatial
from scene_factory.studio.server import extract_render_geoms


def test_asset_catalog_bilingual_search_and_detailed_meshes() -> None:
    catalog = AssetCatalog()
    assert len(catalog) >= 40

    zh_mugs = catalog.search("马克杯")
    assert any("mug" in item["category"] for item in zh_mugs)

    detailed = catalog.search("table", detailed_only=True)
    assert any(item["asset_id"] == "kd_table_01" and item["has_detailed_mesh"] for item in detailed)

    # Both kitchen_dining_pack and dessert assets load multi-part geometry cleanly.
    for aid in ("kd_table_01", "kd_mug_01", "dessert_tiered_stand_01"):
        parts = catalog.load_mesh_parts(aid)
        assert parts and len(parts) >= 1


def test_fragment_cache_and_merge_replace() -> None:
    catalog = AssetCatalog()
    cache = FragmentCache(catalog)

    xml = create_base_xml("demo_kitchen")
    a1, b1, d1, hit1 = cache.get_or_build(
        "kd_table_01", name="table_1", pos=(0.0, 0.0, 0.375), dynamic=False
    )
    assert d1 is True and hit1 is False
    xml = merge_fragment(xml, a1, b1, enable_multiccd=d1)

    # Identical call hits the content-addressed fragment cache.
    a2, b2, d2, hit2 = cache.get_or_build(
        "kd_table_01", name="table_1", pos=(0.0, 0.0, 0.375), dynamic=False
    )
    assert hit2 is True and d2 is True
    xml = merge_fragment(xml, a2, b2, enable_multiccd=d2, replace_existing=True)

    summary = inspect_xml_summary(xml)
    assert summary["body_count"] == 1
    assert summary["mesh_count"] == len(a1)
    assert 'multiccd="enable"' in xml
    assert cache.stats()["hits"] == 1 and cache.stats()["misses"] == 1


def test_patch_xml_exact_and_ambiguity_checks() -> None:
    xml = create_base_xml("patch_test")
    updated = patch_xml(xml, 'model="patch_test"', 'model="renamed_scene"')
    assert 'model="renamed_scene"' in updated

    with pytest.raises(ValueError, match="not found"):
        patch_xml(xml, "nonexistent_token", "x")


def _build_minimal_test_glb(path: Path) -> Path:
    """Construct a valid binary glTF 2.0 (.glb) pyramid mesh in Y-up coordinates."""
    verts = [
        (-0.10, 0.0, -0.08),
        (0.10, 0.0, -0.08),
        (0.10, 0.0, 0.08),
        (-0.10, 0.0, 0.08),
        (0.0, 0.16, 0.0),
    ]
    indices = [0, 2, 1, 0, 3, 2, 0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4]
    v_bytes = b"".join(struct.pack("<fff", *v) for v in verts)
    i_bytes = b"".join(struct.pack("<H", idx) for idx in indices)
    if len(i_bytes) % 4 != 0:
        i_bytes += b"\x00" * (4 - (len(i_bytes) % 4))
    bin_buf = v_bytes + i_bytes

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "pyramid_node"}],
        "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [0.85, 0.32, 0.18, 1.0]}}],
        "meshes": [
            {
                "name": "pyramid",
                "primitives": [
                    {"attributes": {"POSITION": 0}, "indices": 1, "material": 0, "mode": 4}
                ],
            }
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(v_bytes)},
            {"buffer": 0, "byteOffset": len(v_bytes), "byteLength": len(indices) * 2},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(verts), "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": len(indices), "type": "SCALAR"},
        ],
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    glb_bytes = (
        struct.pack("<III", 0x46546C67, 2, total_len)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A)
        + json_bytes
        + struct.pack("<II", len(bin_buf), 0x004E4942)
        + bin_buf
    )
    path.write_bytes(glb_bytes)
    return path


def test_all_42_glb_assets_activated_and_dynamic_glb_import(tmp_path: Path) -> None:
    catalog = AssetCatalog()
    detailed_ids = [a.asset_id for a in catalog.list_all() if a.has_mesh_geometry]
    assert len(detailed_ids) >= 43
    for must_have in (
        "coffee_table_oak",
        "sofa_basic",
        "electric_kettle_basic",
        "cutting_board_wood",
        "bowl_001",
        "plate_001",
        "knife_001",
        "mug_001",
        "mug_blue",
    ):
        assert must_have in detailed_ids
        parts = catalog.load_mesh_parts(must_have)
        assert parts and any(p.get("role") == "visual" for p in parts)
        assert any(p.get("role") == "collision" for p in parts)

    mug_entry = catalog.get("mug_001")
    assert mug_entry.has_mesh_geometry is True
    assert mug_entry.cavity is not None
    mug_parts = catalog.load_mesh_parts("mug_001")
    assert mug_parts is not None
    assert sum(1 for p in mug_parts if p.get("role") == "collision") == 30

    # Dynamic import of a fresh external .glb into an isolated temporary catalog
    mini_assets = tmp_path / "assets"
    (mini_assets / "source").mkdir(parents=True)
    (mini_assets / "registry.jsonl").write_text("", encoding="utf-8")
    temp_cat = AssetCatalog(mini_assets)

    glb_file = _build_minimal_test_glb(tmp_path / "custom_decor.glb")
    entry = temp_cat.import_glb(
        glb_file,
        asset_id="custom_pyramid_01",
        name="Custom Pyramid",
        category="decor",
        mass_kg=0.35,
        up_axis="Y",
    )
    assert entry.has_mesh_geometry is True
    assert entry.bbox_m == pytest.approx((0.20, 0.16, 0.16), abs=1e-4)

    a_el, b_el, det = temp_cat.build_mjcf_fragment(
        "custom_pyramid_01", name="pyr_1", pos=(0.0, 0.0, 0.082), dynamic=True
    )
    assert det is True
    scene_xml = merge_fragment(create_base_xml("glb_import_test"), a_el, b_el, enable_multiccd=det)
    # Studio 3D extractor must strip hidden group=3 collision proxy meshes and keep only visible meshes.
    s3d = extract_render_geoms(scene_xml)
    pyr_geoms = next(b["geoms"] for b in s3d["bodies"] if b["name"] == "pyr_1")
    assert len(pyr_geoms) == 1
    assert len(s3d["meshes"]) == 1


def test_image_to_3d_support_uv_stacking_collision_nudge_and_camera_config() -> None:
    toolbox = SceneToolbox()

    # 1) Place oak coffee table on floor, cutting board on table via surface_uv, and apple on cutting board!
    r_tab, _ = toolbox.execute(
        "insert_asset",
        {
            "asset_id": "coffee_table_oak",
            "name": "coffee_table",
            "support": "floor",
            "dynamic": False,
        },
    )
    assert r_tab["ok"] is True and r_tab["detailed_mesh"] is True

    r_board, _ = toolbox.execute(
        "insert_asset",
        {
            "asset_id": "cutting_board_wood",
            "name": "board",
            "support": "coffee_table",
            "surface_uv": [-0.6, -0.85],
            "dynamic": True,
        },
    )
    assert r_board["ok"] is True

    r_apple, _ = toolbox.execute(
        "insert_asset",
        {
            "asset_id": "apple_basic",
            "name": "apple",
            "support": "board",
            "surface_uv": [0.0, 0.0],
            "dynamic": True,
        },
    )
    assert r_apple["ok"] is True

    # 2) Place two mugs at identical surface_uv -> automatic spiral de-penetration nudges the second mug!
    r_m1, _ = toolbox.execute(
        "insert_asset",
        {
            "asset_id": "mug_blue",
            "name": "mug_near",
            "support": "coffee_table",
            "surface_uv": [0.4, -0.5],
        },
    )
    r_m2, _ = toolbox.execute(
        "insert_asset",
        {
            "asset_id": "mug_cream",
            "name": "mug_overlap",
            "support": "coffee_table",
            "surface_uv": [0.4, -0.5],
        },
    )
    assert r_m1["ok"] is True and r_m2["ok"] is True
    assert "collision_nudge_xy_m" in r_m2

    # 3) Place background kettle at +v (`surface_uv=[0.4, 0.6]`), concave plate + apple in plate well,
    #    and rotated 180-deg shelf with camera-aligned `surface_uv`!
    r_ket, _ = toolbox.execute(
        "insert_asset",
        {
            "asset_id": "electric_kettle_basic",
            "name": "kettle_back",
            "support": "coffee_table",
            "surface_uv": [0.4, 0.6],
        },
    )
    assert r_ket["ok"] is True

    r_plate, _ = toolbox.execute(
        "insert_asset",
        {
            "asset_id": "plate_001",
            "name": "plate_concave",
            "support": "coffee_table",
            "surface_uv": [-0.6, 0.85],
        },
    )
    r_apple_in_plate, _ = toolbox.execute(
        "insert_asset",
        {
            "asset_id": "apple_basic",
            "name": "apple_in_plate",
            "support": "plate_concave",
            "surface_uv": [0.0, 0.0],
        },
    )
    assert r_plate["ok"] is True and r_apple_in_plate["ok"] is True

    r_shelf, _ = toolbox.execute(
        "insert_asset",
        {
            "asset_id": "kd_shelf_01",
            "name": "shelf_rot",
            "support": "floor",
            "pos": [0.0, 1.1, 0.0],
            "yaw_deg": 180.0,
            "dynamic": False,
        },
    )
    r_box_right, _ = toolbox.execute(
        "insert_asset",
        {
            "asset_id": "kd_box_01",
            "name": "box_cam_right",
            "support": "shelf_rot",
            "support_surface": "shelf_1",
            "surface_uv": [0.6, 0.0],
        },
    )
    assert r_shelf["ok"] is True and r_box_right["ok"] is True
    assert (
        r_box_right["resolved_pos_m"][0] > 0.1
    )  # u=+0.6 remains camera-right (+X) despite shelf yaw=180!

    r_cam, _ = toolbox.execute(
        "configure_camera",
        {"name": "cam_front", "preset": "front", "elevation_deg": 32.0},
    )
    assert r_cam["ok"] is True

    sp = analyze_xml_spatial(toolbox.workspace.xml)
    assert sp.colliding_pairs == []
    assert sp.floating_bodies == []
    # Foreground mug_near (v=-0.5) must be closer to cam_front than background kettle_back (v=+0.6)!
    assert (
        sp.camera_sspace_coords["mug_near"]["distance"]
        > sp.camera_sspace_coords["kettle_back"]["distance"]
    )

    # 4) Moving a parent supporter (`coffee_table`) automatically carries supported children (`board`, `apple`, etc.),
    #    and batch `insert_asset(items=[...])` assembles multi-object hierarchies in a single call!
    old_apple_y = sp.bodies["apple"].world_pos[1]
    r_move_tab, _ = toolbox.execute(
        "insert_asset",
        {
            "asset_id": "coffee_table_oak",
            "name": "coffee_table",
            "support": "floor",
            "pos": [0.0, -0.25, 0.0],
            "dynamic": False,
        },
    )
    assert r_move_tab["ok"] is True
    assert "apple" in r_move_tab.get("moved_supported_children", [])
    sp_moved = analyze_xml_spatial(toolbox.workspace.xml)
    assert sp_moved.bodies["apple"].world_pos[1] == pytest.approx(old_apple_y - 0.25, abs=1e-4)
    assert sp_moved.colliding_pairs == []
    assert sp_moved.floating_bodies == []

    batch_tb = SceneToolbox()
    r_batch, _ = batch_tb.execute(
        "insert_asset",
        {
            "items": [
                {
                    "asset_id": "coffee_table_oak",
                    "name": "tab",
                    "support": "floor",
                    "dynamic": False,
                },
                {
                    "asset_id": "cutting_board_wood",
                    "name": "cb",
                    "support": "tab",
                    "surface_uv": [-0.4, 0.0],
                },
                {
                    "asset_id": "apple_basic",
                    "name": "ap",
                    "support": "cb",
                    "surface_uv": [0.0, 0.0],
                },
            ]
        },
    )
    assert r_batch["ok"] is True and r_batch["inserted_count"] == 3 and r_batch["body_count"] == 3


def test_cavity_pack_inside_lean_on_and_image_crop_uv_ruler(tmp_path: Path) -> None:
    import base64
    import math
    from scene_factory.core.image_ops import decode_image_rgb, encode_rgb_png
    from scene_factory.core.tools import SceneWorkspace

    cat = AssetCatalog()
    for vid in (
        "plate_001",
        "kd_plate_01",
        "bowl_001",
        "kd_bowl_01",
        "mug_001",
        "frying_pan_basic",
    ):
        assert cat.get(vid).cavity is not None, f"expected cavity metadata on {vid}"
    for non_vid in ("coffee_table_oak", "sofa_basic", "cutting_board_wood"):
        assert cat.get(non_vid).cavity is None, f"unexpected cavity on {non_vid}"

    # Create a synthetic 240x160 RGB PNG reference image (stdlib-only, zero Pillow needed)
    rgb = bytearray(240 * 160 * 3)
    for y in range(160):
        for x in range(240):
            off = (y * 240 + x) * 3
            rgb[off] = (x * 255) // 240
            rgb[off + 1] = (y * 255) // 160
            rgb[off + 2] = 140
    ref_png = tmp_path / "ref_scene.png"
    ref_png.write_bytes(encode_rgb_png(240, 160, rgb))

    ws = SceneWorkspace(render_root=tmp_path / "renders", reference_images=(ref_png,))
    tb = SceneToolbox(catalog=cat, workspace=ws)

    # 1) Test ROI Crop-and-Zoom with `[-1, +1]` UV ruler overlay
    crop_res, crop_imgs = tb.execute(
        "inspect_image_crop",
        {"bbox_norm": [0.25, 0.20, 0.75, 0.80], "label": "plate_zoom", "draw_uv_grid": True},
    )
    assert crop_res["ok"] is True and len(crop_imgs) == 1
    cw, ch, _ = decode_image_rgb(base64.b64decode(crop_imgs[0]["png_base64"]))
    assert max(cw, ch) == 560

    # 2) Jointly pack 3 food items inside `plate_001` AND lean a wooden spoon inside `kd_bowl_01`
    res, _ = tb.execute(
        "insert_asset",
        {
            "items": [
                {
                    "asset_id": "coffee_table_oak",
                    "name": "table",
                    "support": "floor",
                    "dynamic": False,
                },
                {
                    "asset_id": "plate_001",
                    "name": "dinner_plate",
                    "support": "table",
                    "surface_uv": [-0.45, 0.0],
                },
                {
                    "asset_id": "apple_basic",
                    "name": "food_apple",
                    "support": "dinner_plate",
                    "relation": "pack_inside",
                    "surface_uv": [-0.6, -0.2],
                },
                {
                    "asset_id": "avocado_basic",
                    "name": "food_avocado",
                    "support": "dinner_plate",
                    "relation": "pack_inside",
                    "surface_uv": [0.6, -0.2],
                },
                {
                    "asset_id": "dessert_strawberry_square_01",
                    "name": "food_cake",
                    "support": "dinner_plate",
                    "relation": "pack_inside",
                    "surface_uv": [0.0, 0.6],
                },
                {
                    "asset_id": "kd_bowl_01",
                    "name": "soup_bowl",
                    "support": "table",
                    "surface_uv": [0.50, 0.0],
                },
                {
                    "asset_id": "dessert_pink_mini_cake_01",
                    "name": "bowl_item",
                    "support": "soup_bowl",
                    "relation": "inside",
                    "surface_uv": [-0.3, 0.0],
                },
                {
                    "asset_id": "wooden_spoon_basic",
                    "name": "spoon_lean",
                    "support": "soup_bowl",
                    "relation": "lean_on",
                    "surface_uv": [0.8, 0.2],
                },
            ]
        },
    )
    assert res["ok"] is True and res["inserted_count"] == 8

    spoon_item = next(it for it in res["items"] if it["inserted"] == "spoon_lean")
    sq = spoon_item["resolved_quat_wxyz"]
    # Spoon must have a non-trivial 3D pitch/roll tilt (not flat upright `[w, 0, 0, z]`)
    assert abs(sq[1]) + abs(sq[2]) > 0.12

    sp = analyze_xml_spatial(tb.workspace.xml)
    assert sp.colliding_pairs == []
    assert sp.floating_bodies == []

    # Verify all 3 plate foods stayed inside the plate opening and preserved left/right order
    plate_pos = sp.bodies["dinner_plate"].world_pos
    for fname in ("food_apple", "food_avocado", "food_cake"):
        fpos = sp.bodies[fname].world_pos
        assert math.hypot(fpos[0] - plate_pos[0], fpos[1] - plate_pos[1]) < 0.095
    assert sp.bodies["food_apple"].world_pos[0] < sp.bodies["food_avocado"].world_pos[0]


def test_mujoco_drop_and_settle_6dof_baking() -> None:
    from conftest import require_mujoco
    from scene_factory.core.eval_baseline import evaluate_scene_plausibility

    require_mujoco()
    tb = SceneToolbox()
    res, _ = tb.execute(
        "insert_asset",
        {
            "settle": True,
            "items": [
                {
                    "asset_id": "coffee_table_oak",
                    "name": "table",
                    "support": "floor",
                    "dynamic": False,
                },
                {
                    "asset_id": "plate_001",
                    "name": "plate",
                    "support": "table",
                    "surface_uv": [-0.45, 0.0],
                },
                {
                    "asset_id": "apple_basic",
                    "name": "f1",
                    "support": "plate",
                    "relation": "pack_inside",
                    "surface_uv": [-0.5, 0.0],
                },
                {
                    "asset_id": "dessert_cream_cupcake_01",
                    "name": "f2",
                    "support": "plate",
                    "relation": "pack_inside",
                    "surface_uv": [0.5, 0.0],
                },
                {
                    "asset_id": "kd_bowl_01",
                    "name": "bowl",
                    "support": "table",
                    "surface_uv": [0.45, 0.0],
                },
                {
                    "asset_id": "apple_basic",
                    "name": "b_apple",
                    "support": "bowl",
                    "relation": "inside",
                    "surface_uv": [-0.25, 0.0],
                },
                {
                    "asset_id": "wooden_spoon_basic",
                    "name": "spoon",
                    "support": "bowl",
                    "relation": "lean_on",
                    "surface_uv": [0.75, 0.15],
                },
            ],
        },
    )
    assert res["ok"] is True
    assert res["settle_report"]["ok"] is True
    assert res["settle_report"]["settled_count"] == 6

    plaus = evaluate_scene_plausibility(
        tb.workspace.xml, expected_min_bodies=7, expected_min_dynamic=6
    )
    assert plaus.compiled is True
    assert plaus.has_direct_collision is False
    assert plaus.has_floating is False
    assert plaus.has_out_of_bounds is False
    assert plaus.settled_stable is True
    assert plaus.geometry_plausible is True
    assert plaus.max_settle_displacement_m < 0.005


def test_mug_001_mujoco_settle_and_cavity_support() -> None:
    from conftest import require_mujoco
    from scene_factory.core.verifier import verify_mujoco_xml

    require_mujoco()
    tb = SceneToolbox()
    res, _ = tb.execute(
        "insert_asset",
        {
            "settle": True,
            "items": [
                {
                    "asset_id": "coffee_table_oak",
                    "name": "table",
                    "support": "floor",
                    "dynamic": False,
                },
                {
                    "asset_id": "mug_001",
                    "name": "ycb_mug",
                    "support": "table",
                    "surface_uv": [0.0, 0.0],
                },
                {
                    "asset_id": "wooden_spoon_basic",
                    "name": "spoon",
                    "support": "ycb_mug",
                    "relation": "lean_on",
                    "surface_uv": [0.8, 0.1],
                },
            ],
        },
    )
    assert res["ok"] is True
    report = verify_mujoco_xml(tb.workspace.xml, render=False, settle_steps=200)
    assert report.compiled is True
    assert report.settled_stable is True
    assert report.score == 1.0
    assert ("ycb_mug", "table") in report.support_pairs
    assert ("spoon", "ycb_mug") in report.support_pairs


def test_rank_candidates_top_k_geometry_cavity_and_substitute_flags() -> None:
    cat = AssetCatalog()

    # 1) Exact category + metric bbox + cavity match ranks `mug_001` #1 with approximate_substitute=False
    mug_cands = cat.rank_candidates(
        "马克杯 mug",
        category="mug",
        target_bbox_m=(0.117, 0.093, 0.081),
        require_cavity=True,
        top_k=3,
    )
    assert len(mug_cands) == 3
    assert mug_cands[0]["asset_id"] == "mug_001"
    assert mug_cands[0]["approximate_substitute"] is False
    assert mug_cands[0]["cavity"] is not None
    assert all(c["category"] == "mug" for c in mug_cands)

    # 2) Flat shallow aspect ratio prioritizes concave plates over deep bowls/mugs
    plate_cands = cat.rank_candidates(
        "ceramic plate",
        target_bbox_m=(0.26, 0.26, 0.027),
        require_cavity=True,
        top_k=3,
    )
    assert len(plate_cands) == 3
    assert plate_cands[0]["asset_id"] in {"plate_001", "kd_plate_01"}
    assert plate_cands[0]["approximate_substitute"] is False

    # 3) Out-of-catalog category ("ramekin") returns cavity substitutes flagged with approximate_substitute=True
    sub_cands = cat.rank_candidates(
        "sauce ramekin",
        category="ramekin",
        target_bbox_m=(0.065, 0.065, 0.028),
        require_cavity=True,
        top_k=3,
    )
    assert len(sub_cands) == 3
    assert all(c["cavity"] is not None for c in sub_cands)
    assert all(c["approximate_substitute"] is True and c["substitute_note"] for c in sub_cands)
    assert sub_cands[0]["recommended_scale"] < 0.65


def test_textured_source_glb_export_extras_and_roundtrip_consistency(tmp_path: Path) -> None:
    from conftest import require_mujoco
    from scene_factory.core.glb import load_glb_visual_scene
    from scene_factory.core.image_ops import encode_rgb_png
    from scene_factory.core.preview_glb import export_glb, verify_glb_roundtrip

    require_mujoco()
    cat = AssetCatalog()
    tb = SceneToolbox(catalog=cat)
    res, _ = tb.execute(
        "insert_asset",
        {
            "settle": True,
            "items": [
                {
                    "asset_id": "coffee_table_oak",
                    "name": "table",
                    "support": "floor",
                    "dynamic": False,
                },
                {
                    "asset_id": "mug_001",
                    "name": "red_mug",
                    "support": "table",
                    "surface_uv": [-0.35, 0.10],
                    "yaw_deg": 35.0,
                },
                {
                    "asset_id": "wooden_spoon_basic",
                    "name": "spoon",
                    "support": "red_mug",
                    "relation": "lean_on",
                    "surface_uv": [0.85, 0.10],
                },
                {
                    "asset_id": "plate_001",
                    "name": "main_plate",
                    "support": "table",
                    "surface_uv": [0.30, -0.10],
                    "scale": 1.22,
                },
                {
                    "asset_id": "shape:ellipsoid:0.06x0.05x0.04",
                    "name": "pastry",
                    "support": "main_plate",
                    "relation": "inside",
                    "surface_uv": [0.0, 0.0],
                },
            ],
        },
    )
    assert res["ok"] is True

    swatch = encode_rgb_png(4, 4, bytes([210, 145, 70] * 16))
    glb_path = tmp_path / "scene_textured.glb"
    str_body_assets = {k: v[0] for k, v in tb.workspace.body_assets.items()}
    summary = export_glb(
        tb.workspace.xml,
        glb_path,
        {"pastry": swatch},
        body_assets=str_body_assets,
        catalog=cat,
    )
    assert summary["nodes"] == 5
    assert summary["node_object_ids"] == ["table", "red_mug", "spoon", "main_plate", "pastry"]
    assert set(summary["textured_asset_bodies"]) == {"table", "red_mug", "spoon", "main_plate"}
    assert summary["proxy_patch_bodies"] == ["pastry"]

    parsed = load_glb_visual_scene(glb_path)
    assert len(parsed["images"]) >= 4
    by_id = {nd["extras"]["object_id"]: nd for nd in parsed["nodes_world"]}
    assert set(by_id) == {"table", "red_mug", "spoon", "main_plate", "pastry"}
    assert by_id["red_mug"]["extras"]["asset_id"] == "mug_001"
    assert by_id["red_mug"]["extras"]["coord_convention"] == "gltf_yup_meters_from_mjcf_zup"
    assert any(pr["uvs"] is not None for pr in by_id["red_mug"]["primitives"])
    assert any(pr["uvs"] is not None for pr in by_id["pastry"]["primitives"])

    rt = verify_glb_roundtrip(glb_path, tb.workspace.xml, tol_m=0.02)
    assert rt["consistent"] is True
    assert rt["missing_bodies"] == []
    assert rt["has_textures"] is True
    assert rt["node_count"] == 5
    assert rt["max_center_drift_m"] < 0.008

    # Also verify tuple-valued `workspace.body_assets` and automatic signature inference (`body_assets=None`)
    glb_auto = tmp_path / "scene_auto.glb"
    sum_auto = export_glb(
        tb.workspace.xml, glb_auto, {"pastry": swatch}, body_assets=None, catalog=cat
    )
    assert "red_mug" in sum_auto["textured_asset_bodies"]
    assert verify_glb_roundtrip(glb_auto, tb.workspace.xml, tol_m=0.02)["consistent"] is True

    # Negative check: extra body in XML not present in GLB must be flagged inconsistent
    extra_xml = tb.workspace.xml.replace(
        "</worldbody>",
        '<body name="ghost_cup" pos="0 0 0.5"><geom type="cylinder" size="0.04 0.05"/></body></worldbody>',
    )
    bad_rt = verify_glb_roundtrip(glb_path, extra_xml, tol_m=0.02)
    assert bad_rt["consistent"] is False
    assert "ghost_cup" in bad_rt["missing_bodies"]
