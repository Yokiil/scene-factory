"""Regression tests for tabletop photo assembly and final acceptance."""

import json
import struct
from pathlib import Path

from conftest import require_mujoco
from scene_factory.core.assets import AssetCatalog
from scene_factory.core.image_ops import encode_rgb_png
from scene_factory.core.llm import LLMResponse, ToolCall
from scene_factory.core.photo import assemble_photo, infer_layout, reference_size
from scene_factory.core.tools import SceneToolbox
from scene_factory.core.trace import AgentTrace, export_sft_jsonl
from scene_factory.core.verifier import verify_mujoco_xml


SCENE = '<mujoco><worldbody><geom type="plane" size="1 1 0.1"/><body name="item" pos="0 0 .04"><freejoint/><geom type="sphere" size=".04"/></body></worldbody></mujoco>'


def test_static_preview_missing_and_disabled_physics(tmp_path: Path):
    require_mujoco()
    static = SCENE.replace("<freejoint/>", "")
    for xml, opts in [
        (static, {}),
        (SCENE, {"settle_steps": 0}),
        (SCENE, {"required_dynamic": ("other",)}),
        (SCENE.replace("<worldbody>", '<option gravity="0 0 0"/><worldbody>'), {}),
        (SCENE.replace('type="sphere"', 'type="sphere" contype="0" conaffinity="0"'), {}),
    ]:
        report = verify_mujoco_xml(xml, render=False, **opts)
        assert report.compiled and not report.settled_stable and not report.training_eligible
        assert report.score < 0.8 and report.failure_reasons
    decorative = verify_mujoco_xml(static, render=False, allow_static=True)
    assert decorative.settled_stable and not decorative.training_eligible
    trace = AgentTrace("photo", "dummy", verifier_score=1.0, verification={"settled_stable": True})
    saved = trace.save(tmp_path / "old.json")
    assert export_sft_jsonl([saved], tmp_path / "out.jsonl")["exported"] == 0


def test_local_edits_and_batch_rollback():
    box = SceneToolbox()
    base = dict(name="board", asset_id="shape:box:0.3x0.3x0.02", support="floor")
    child = dict(name="fruit", asset_id="shape:ellipsoid:0.06x0.05x0.04", support="board")
    ws = box.workspace
    start = ws.xml
    bad, _ = box.execute("insert_asset", {"items": [base, dict(child, asset_id="bad")]})
    assert not bad["ok"] and bad["rolled_back"] and ws.xml == start and not ws.body_assets
    assert box.execute("insert_asset", {"items": [base, child]})[0]["ok"]
    assert not box.execute("edit_object", dict(action="remove", name="board"))[0]["ok"]
    moved, _ = box.execute("edit_object", dict(action="move", name="board", delta_m=[0.01, 0, 0]))
    assert moved["affected"] == ["board", "fruit"]
    assert box.execute("edit_object", dict(action="remove", name="fruit"))[0]["ok"]
    assert "fruit" not in ws.body_supports and "fruit" not in ws.xml


def test_photo_single_call_and_delivery(tmp_path: Path):
    require_mujoco()
    photo = tmp_path / "sample.png"
    photo.write_bytes(encode_rgb_png(8, 4, bytes([180, 120, 90] * 32)))
    assert reference_size([photo]) == {"width": 720, "height": 360}
    layout = {
        "items": [
            dict(asset_id="kd_plate_01", name="plate", support="floor"),
            dict(
                asset_id="shape:ellipsoid:0.06x0.05x0.04",
                name="fruit",
                support="plate",
                relation="inside",
                material_crop=[0.1, 0.1, 0.5, 0.5],
            ),
        ],
        "camera": dict(anchor="plate", bbox_norm=[0.3, 0.2, 0.7, 0.8]),
    }

    class Stub:
        calls = 0

        def chat(self, messages, tools):
            self.calls += 1
            assert messages[0]["content"][1]["image_url"]["url"].startswith("data:image/png")
            assert tools[0]["function"]["name"] == "plan_photo"
            return LLMResponse("", (ToolCall("1", "plan_photo", layout),))

    client = Stub()
    plan = infer_layout(photo, client, AssetCatalog())
    report = assemble_photo(photo, plan, tmp_path)
    assert client.calls == 1 and report["training_eligible"] and report["free_body_count"] == 2
    assert ("fruit", "plate") in report["contact_pairs"]
    assert report["glb"]["textured_objects"] == ["fruit"]
    assert (tmp_path / "scene_graph.json").is_file()
    glb = (tmp_path / "scene.glb").read_bytes()
    magic, version, total, size = struct.unpack_from("<4sIII", glb)
    assert magic == b"glTF" and version == 2 and total == len(glb)
    doc = json.loads(glb[20 : 20 + size])
    assert len(doc["nodes"]) == 2 and len(doc["images"]) == 1
    if report["renders"]:
        assert (tmp_path / "comparison.png").is_file()
        assert report["renders"][0]["height"] == 360


def test_static_fixture_audit_with_one_innocent_movable():
    require_mujoco()
    extra = """<body name="plate" pos=".4 0 .02"><geom type="cylinder" size=".12 .02"/></body>
    <body name="cup" pos=".4 0 .08"><geom type="cylinder" size=".05 .06"/></body>"""
    xml = SCENE.replace("</worldbody>", extra + "</worldbody>")
    report = verify_mujoco_xml(xml, render=False)
    assert report.free_body_names == ["item"] and not report.training_eligible
    assert "static_interpenetration" in report.failure_reasons and report.score < 0.8
    assert report.static_overlaps[0] == dict(bodies=["cup", "plate"], penetration_m=0.02)
    # Separate visual parts of the same static assembly must not be rejected.
    nested = xml.replace('</body>\n    <body name="cup"', '<body name="cup"').replace(
        "</body></worldbody>", "</body></body></worldbody>"
    )
    assert verify_mujoco_xml(nested, render=False).settled_stable


def test_positive_distance_loaded_contact_and_direction():
    mj = require_mujoco()
    xml = """<mujoco><worldbody><body name="base" pos="0 0 .1"><geom type="box" size="1 1 .1" margin=".0002"/></body>
        <body name="piece" pos="0 0 .211"><freejoint/><geom type="box" size=".02 .02 .01" mass=".01"/></body></worldbody></mujoco>"""
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    mj.mj_step(m, d, nstep=300)
    mj.mj_forward(m, d)
    assert d.ncon and all(c.dist > 0 for c in d.contact)
    report = verify_mujoco_xml(
        xml, render=False, settle_steps=300, required_supports=(("piece", "base"),)
    )
    assert report.support_pairs == [("piece", "base")] and report.training_eligible
    reverse = verify_mujoco_xml(xml, render=False, required_supports=(("base", "piece"),))
    assert not reverse.settled_stable and not reverse.training_eligible


def test_tolerant_cylinder_and_oblique_projection():
    import pytest
    from scene_factory.core.photo import _project_items, fit_camera

    cat = AssetCatalog()
    assert cat.get("shape:cylinder:0.08x0.079x0.1").bbox_m == pytest.approx((0.0795, 0.0795, 0.1))
    with pytest.raises(ValueError):
        cat.get("shape:cylinder:0.08x0.05x0.1")
    box = [0.1, 0.4, 0.5, 0.7]
    camera = dict(anchor="item", bbox_norm=box, azimuth_deg=0, elevation_deg=50)
    size = dict(width=720, height=720)
    fit = fit_camera(SCENE, camera, size)
    assert fit["azimuth_deg"] == 0 and fit["lookat"][1] > 0
    items = [
        dict(name="item", asset_id="kd_plate_01", support="floor", bbox_norm=box),
        dict(
            name="right", asset_id="kd_plate_01", support="floor", bbox_norm=[0.55, 0.4, 0.95, 0.7]
        ),
        dict(
            name="fruit", asset_id="apple_basic", support="item", bbox_norm=[0.32, 0.46, 0.39, 0.59]
        ),
    ]
    _project_items(items, camera, size, cat)
    x, y = items[1]["surface_xy"]
    assert abs(x) < 1e-6 and y > 0
    assert items[2]["surface_uv"][0] > 0 and "surface_xy" not in items[2]


def test_glb_corner_normals_and_face_specific_texture(tmp_path: Path):
    require_mujoco()
    import numpy as np
    from scene_factory.core.preview_glb import export_glb

    xml = """<mujoco><worldbody><body name="sign"><geom type="box" size=".12 .04 .17"/></body>
    <body name="cup"><geom type="cylinder" size=".06 .09"/></body></worldbody></mujoco>"""
    path = tmp_path / "materials.glb"
    patch = encode_rgb_png(2, 2, bytes([200, 90, 80] * 4))
    export_glb(xml, path, {"sign": patch, "cup": patch})
    raw = path.read_bytes()
    length = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + length])

    def vectors(idx):
        a = doc["accessors"][idx]
        view = doc["bufferViews"][a["bufferView"]]
        return np.frombuffer(raw, "<f4", a["count"] * 3, 28 + length + view["byteOffset"]).reshape(
            -1, 3
        )

    for mesh in doc["meshes"]:
        assert len(mesh["primitives"]) == 2
        for pr in mesh["primitives"]:
            attr = pr["attributes"]
            normals = vectors(attr["NORMAL"])
            assert np.allclose(np.linalg.norm(normals, axis=1), 1)
            if "TEXCOORD_0" in attr:
                normal = [0, -1, 0] if mesh["name"] == "sign" else [0, 0, 1]
                assert np.allclose(normals, normal)
            elif mesh["name"] == "cup":
                pos = vectors(attr["POSITION"])
                wall = np.abs(normals[:, 2]) < 0.001
                assert wall.any() and np.allclose(
                    normals[wall, :2] * 0.06, pos[wall, :2], atol=1e-5
                )


def test_photo_repair_and_visual_review_preserve_valid_layout(tmp_path: Path):
    require_mujoco()
    from scene_factory.core.photo import reconstruct_photo

    image = tmp_path / "test.png"
    image.write_bytes(encode_rgb_png(80, 60, bytes([160, 150, 90] * 80 * 60)))
    camera = dict(
        anchor="plate", bbox_norm=[0.2, 0.18, 0.80, 0.83], elevation_deg=52, azimuth_deg=-76
    )
    plate = dict(
        name="plate",
        asset_id="kd_plate_01",
        support="floor",
        role="movable",
        bbox_norm=camera["bbox_norm"],
    )
    fruit = dict(
        name="fruit",
        asset_id="shape:ellipsoid:0.03x0.03x0.02",
        support="plate",
        bbox_norm=[0.46, 0.46, 0.54, 0.54],
        relation="inside",
    )

    class Reviewer:
        def __init__(self, bad_first):
            self.bad_first = bad_first
            self.calls = 0

        def chat(self, messages, tools):
            self.calls += 1
            content = messages[0]["content"]
            prompt = content[0]["text"]
            assert "well_radius_m" in prompt and "1.4x1.1" not in prompt
            if self.calls == 1:
                objects = [plate, dict(fruit, asset_id="unknown") if self.bad_first else fruit]
            else:
                if self.bad_first:
                    assert "unknown" in content[2]["text"]
                    objects = [fruit]
                else:
                    assert sum(m["type"] == "image_url" for m in content) >= 2
                    assert "support_pairs" in content[2]["text"]
                    objects = [dict(fruit, asset_id="missing")]
            return LLMResponse(
                "", (ToolCall("1", "plan_photo", dict(items=objects, camera=camera)),)
            )

    for bad_first, turn in [(True, 2), (False, 1)]:
        client = Reviewer(bad_first)
        folder = tmp_path / str(turn)
        q = reconstruct_photo(image, client, AssetCatalog(), folder)
        assert client.calls == 2 and q["selected_turn"] == turn and q["settled_stable"]
        assert q["free_body_count"] == 2 and (folder / "attempts.json").exists()
        assert (
            json.loads((folder / "layout.json").read_text())["items"][1]["asset_id"]
            == fruit["asset_id"]
        )


def test_photo_headless_no_render_mode(tmp_path: Path):
    require_mujoco()
    from scene_factory.core.photo import reconstruct_photo

    image = tmp_path / "headless.png"
    image.write_bytes(encode_rgb_png(48, 36, bytes([155, 140, 105] * (48 * 36))))
    plan = {
        "items": [
            {
                "name": "plate",
                "asset_id": "kd_plate_01",
                "support": "floor",
                "role": "movable",
                "bbox_norm": [0.22, 0.20, 0.78, 0.82],
            },
            {
                "name": "fruit",
                "asset_id": "shape:ellipsoid:0.04x0.04x0.03",
                "support": "plate",
                "role": "movable",
                "relation": "inside",
                "bbox_norm": [0.45, 0.45, 0.55, 0.55],
            },
        ],
        "camera": {
            "anchor": "plate",
            "bbox_norm": [0.22, 0.20, 0.78, 0.82],
            "elevation_deg": 50,
            "azimuth_deg": -85,
        },
    }

    class HeadlessStub:
        calls = 0

        def chat(self, messages, tools):
            self.calls += 1
            return LLMResponse("", (ToolCall("1", "plan_photo", plan),))

    out_dir = tmp_path / "reconstruct_no_render"
    report = reconstruct_photo(
        image, HeadlessStub(), AssetCatalog(), out_dir, max_turns=2, render=False
    )
    assert report["settled_stable"] is True
    assert report["renders"] == []
    assert "glb" in report and (out_dir / "scene.glb").is_file()


def test_photo_bundle_multiview_replace_lift_and_blind_eval_isolation(tmp_path: Path):
    require_mujoco()
    import hashlib
    from scene_factory.core.eval_photo import evaluate_photo_reconstruction, run_photo_benchmark
    from scene_factory.core.verifier import verify_lift_separation

    img_bytes = encode_rgb_png(96, 72, bytes([185, 175, 160] * (96 * 72)))
    photo = tmp_path / "synth_cafe.png"
    photo.write_bytes(img_bytes)
    img_sha = hashlib.sha256(img_bytes).hexdigest()

    layout = {
        "camera": {
            "anchor": "main_plate",
            "bbox_norm": [0.28, 0.42, 0.78, 0.88],
            "elevation_deg": 52,
            "fovy": 35,
        },
        "items": [
            {
                "asset_id": "shape:box:1.2x0.9x0.05",
                "name": "table",
                "dynamic": False,
                "pos": [0, 0, 0.7],
                "rgba": [0.85, 0.82, 0.76, 1],
            },
            {
                "asset_id": "kd_plate_01",
                "name": "main_plate",
                "support": "table",
                "surface_xy": [0.02, -0.04],
            },
            {
                "asset_id": "shape:ellipsoid:0.06x0.05x0.035",
                "name": "pastry",
                "relation": "inside",
                "support": "main_plate",
                "surface_xy": [0.0, 0.0],
                "material_crop": [0.2, 0.2, 0.5, 0.5],
            },
            {
                "asset_id": "kd_plate_01",
                "name": "saucer",
                "scale": 0.66,
                "support": "table",
                "surface_xy": [-0.20, 0.14],
            },
            {
                "asset_id": "mug_001",
                "name": "mug",
                "relation": "inside",
                "support": "saucer",
                "surface_xy": [0.0, 0.0],
            },
            {
                "asset_id": "bowl_001",
                "name": "bowl_0",
                "support": "table",
                "surface_xy": [0.24, 0.14],
            },
            {
                "asset_id": "shape:ellipsoid:0.045x0.045x0.035",
                "name": "icecream",
                "relation": "inside",
                "support": "bowl_0",
                "surface_xy": [0.0, 0.0],
            },
        ],
    }
    bundle_dir = tmp_path / "bundle_01"
    rep = assemble_photo(photo, layout, bundle_dir)
    assert rep["settled_stable"] is True
    assert rep["glb_roundtrip"]["consistent"] is True
    assert rep["glb_roundtrip"]["max_center_drift_m"] <= 0.02
    assert rep["proxy_main_objects"] == []
    assert rep["max_visual_grade"] == "high"
    assert "main_plate" in rep["reprojection"]["projected_boxes"]
    assert (bundle_dir / "views" / "reprojection_overlay.png").is_file()
    if rep["renders"]:
        for vname in ("main", "left_30", "right_30", "topdown"):
            assert (bundle_dir / "views" / f"{vname}.png").is_file()

    # Replace bowl_0 in-place with kd_bowl_01 while preserving icecream inside and zero duplicates
    tb = SceneToolbox()
    tb.execute("insert_asset", {"items": layout["items"], "settle": True})
    rep_res, _ = tb.execute(
        "edit_object",
        {"action": "replace", "name": "bowl_0", "asset_id": "kd_bowl_01", "settle": True},
    )
    assert rep_res["ok"] is True
    assert tb.workspace.xml.count('body name="bowl_0"') == 1
    lift_mug = verify_lift_separation(
        tb.workspace.xml, "mug", stationary_bodies=("saucer", "main_plate")
    )
    assert lift_mug["passed"] is True
    lift_bowl = verify_lift_separation(
        tb.workspace.xml,
        "bowl_0",
        stationary_bodies=("saucer", "main_plate"),
        carried_bodies=("icecream",),
    )
    assert lift_bowl["passed"] is True

    # Evaluator-isolated blind benchmark (ensures ground-truth spec never leaks into VLM messages,
    # and main-vessel coarse proxy fails overall_passed & caps visual grade)
    proj = rep["reprojection"]["projected_boxes"]
    specs_dir = tmp_path / "specs"
    specs_dir.mkdir()
    secret_marker = "SECRET_SPEC_MARKER_DO_NOT_LEAK"
    spec = {
        "case_id": "s01",
        "title": secret_marker,
        "image_relpath": photo.name,
        "image_sha256": img_sha,
        "image_size": [96, 72],
        "anchor": {
            "role_id": "main_plate",
            "aliases": ["main_plate", "plate"],
            "bbox_norm": proj["main_plate"]["bbox_norm"],
            "target_width_ratio": proj["main_plate"]["width_ratio"],
            "max_width_error": 0.08,
        },
        "objects": [
            {
                "role_id": "main_plate",
                "category": "plate",
                "aliases": ["main_plate"],
                "bbox_norm": proj["main_plate"]["bbox_norm"],
                "key_instance": True,
                "required_movable": True,
                "is_main_vessel_or_utensil": True,
                "must_not_clip": True,
            },
            {
                "role_id": "saucer",
                "category": "plate",
                "aliases": ["saucer"],
                "bbox_norm": proj["saucer"]["bbox_norm"],
                "key_instance": True,
                "required_movable": True,
                "is_main_vessel_or_utensil": True,
                "must_not_clip": True,
            },
            {
                "role_id": "mug",
                "category": "mug",
                "aliases": ["mug"],
                "bbox_norm": proj["mug"]["bbox_norm"],
                "key_instance": True,
                "required_movable": True,
                "is_main_vessel_or_utensil": True,
                "must_not_clip": True,
            },
            {
                "role_id": "pastry",
                "category": "food",
                "aliases": ["pastry"],
                "bbox_norm": proj["pastry"]["bbox_norm"],
                "key_instance": False,
                "required_movable": True,
                "is_main_vessel_or_utensil": False,
            },
        ],
        "confirmed_relations": [
            {"subject": "mug", "relation": "inside", "target": "saucer"},
            {"subject": "pastry", "relation": "inside", "target": "main_plate"},
        ],
        "lift_checks": [
            {
                "name": "lift_mug_from_saucer",
                "target": "mug",
                "stationary": ["saucer", "main_plate"],
                "carried": [],
            }
        ],
        "unconfirmable_whitelist": ["synthetic_hidden_backside"],
    }
    (specs_dir / "s01.json").write_text(json.dumps(spec), encoding="utf-8")

    offline_ev = evaluate_photo_reconstruction(bundle_dir, spec, image_path=photo)
    assert offline_ev["overall_passed"] is True
    assert offline_ev["physics"]["lift_pass_rate"] == 1.0

    # Blind VLM run 1 uses real meshes (passes), run 2 uses coarse cylinder proxy for mug (rejected!)
    run_counter = [0]

    class BlindStub:
        model = "blind-stub-v1"

        def __init__(self, idx: int):
            self.idx = idx

        def chat(self, messages, tools):
            serialized = json.dumps(messages)
            assert secret_marker not in serialized
            mug_aid = "mug_001" if self.idx == 1 else "shape:cylinder:0.08x0.08x0.09"
            plan = {
                "camera": {
                    "anchor": "main_plate",
                    "bbox_norm": proj["main_plate"]["bbox_norm"],
                    "elevation_deg": 52,
                    "fovy": 35,
                },
                "items": [
                    {
                        "name": "main_plate",
                        "asset_id": "kd_plate_01",
                        "role": "movable",
                        "support": "floor",
                        "bbox_norm": proj["main_plate"]["bbox_norm"],
                    },
                    {
                        "name": "pastry",
                        "asset_id": "shape:ellipsoid:0.06x0.05x0.035",
                        "role": "movable",
                        "support": "main_plate",
                        "relation": "inside",
                        "bbox_norm": proj["pastry"]["bbox_norm"],
                    },
                    {
                        "name": "saucer",
                        "asset_id": "kd_plate_01",
                        "scale": 0.66,
                        "role": "movable",
                        "support": "floor",
                        "bbox_norm": proj["saucer"]["bbox_norm"],
                    },
                    {
                        "name": "mug",
                        "asset_id": mug_aid,
                        "role": "movable",
                        "support": "saucer",
                        "relation": "inside",
                        "bbox_norm": proj["mug"]["bbox_norm"],
                    },
                ],
            }
            return LLMResponse("", (ToolCall("1", "plan_photo", plan),))

    def make_client():
        run_counter[0] += 1
        return BlindStub(run_counter[0])

    bench_summary = run_photo_benchmark(
        tmp_path / "blind_bench",
        specs_dir=specs_dir,
        images_dir=tmp_path,
        client_factory=make_client,
        runs_per_image=2,
        photo_turns=1,
        render=False,
    )
    assert bench_summary["overall"]["total_runs"] == 2
    assert bench_summary["runs"][0]["overall_passed"] is True
    assert bench_summary["runs"][1]["overall_passed"] is False
    assert bench_summary["runs"][1]["completeness"]["proxy_main_object_count"] == 1
    assert bench_summary["runs"][1]["delivery"]["max_visual_grade"] == "medium"
    assert (tmp_path / "blind_bench" / "REPORT.md").is_file()
