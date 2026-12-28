"""Tests for the zero-dependency MCP stdio plugin server and v2 CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from conftest import require_mujoco
from scene_factory.cli import main as cli_main
from scene_factory.core import create_base_xml
from scene_factory.plugin_api import run_stdio_server


def test_mcp_stdio_plugin_roundtrip() -> None:
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "search_assets", "arguments": {"query": "mug", "limit": 5}},
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "compose_assets_xml",
                "arguments": {
                    "model_name": "mcp_demo",
                    "objects": [
                        {
                            "asset_id": "kd_mug_01",
                            "name": "mug_1",
                            "pos": [0.0, 0.0, 0.055],
                            "dynamic": True,
                        }
                    ],
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "spatial_check_xml",
                "arguments": {
                    "xml": '<mujoco><worldbody><geom type="plane" size="2 2 0.05"/><body name="b1" pos="0 0 0.05"><freejoint/><geom type="box" size="0.05 0.05 0.05"/></body></worldbody></mujoco>'
                },
            },
        },
    ]
    stdin = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
    stdout = io.StringIO()
    assert run_stdio_server(stdin=stdin, stdout=stdout) == 0

    replies = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    assert len(replies) == 5
    assert replies[0]["result"]["serverInfo"]["name"] == "scene-factory"
    tool_names = {t["name"] for t in replies[1]["result"]["tools"]}
    assert len(tool_names) == 8
    assert tool_names == {
        "search_assets",
        "compose_assets_xml",
        "import_glb_asset",
        "verify_mujoco_xml",
        "randomize_mujoco_xml",
        "spatial_check_xml",
        "export_scene_glb",
        "assemble_photo_scene",
    }

    composed = json.loads(replies[3]["result"]["content"][0]["text"])
    assert "<mujoco" in composed["xml"] and "mug_1" in composed["xml"]
    spatial = json.loads(replies[4]["result"]["content"][0]["text"])
    assert spatial["body_count"] == 1 and spatial["assembly_valid"] is True


def test_cli_assets_plugins_verify_and_randomize(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli_main(["assets", "--query", "table", "--limit", "5"]) == 0
    assets_out = json.loads(capsys.readouterr().out)
    assert assets_out["matches"]

    assert cli_main(["plugins"]) == 0
    plugins_out = json.loads(capsys.readouterr().out)
    assert len(plugins_out["plugins"]) >= 2

    require_mujoco()
    xml_path = tmp_path / "base.xml"
    xml_path.write_text(
        create_base_xml("cli_demo").replace(
            "</worldbody>",
            '  <body name="box_1" pos="0 0 0.051"><freejoint/><geom type="box" size="0.05 0.05 0.05" mass="0.2"/></body>\n  </worldbody>',
        ),
        encoding="utf-8",
    )
    assert cli_main(["verify", str(xml_path), "--settle-steps", "100", "--no-render"]) == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["compiled"] is True and ver_out["settled_stable"] is True

    rnd_dir = tmp_path / "variants"
    assert (
        cli_main(
            ["randomize", str(xml_path), "--count", "3", "--seed", "9", "--output", str(rnd_dir)]
        )
        == 0
    )
    rnd_out = json.loads(capsys.readouterr().out)
    assert rnd_out["stats"]["generated_count"] == 3
    assert len(list(rnd_dir.glob("variant_*.xml"))) == 3


def test_mcp_verify_emits_image_blocks_when_rendered(monkeypatch: pytest.MonkeyPatch) -> None:
    from scene_factory.core.verifier import VerificationReport
    from scene_factory.plugin_api import mcp_server as mcp_mod

    fake_report = VerificationReport(
        compiled=True,
        xml_sha256="deadbeef",
        settled_stable=True,
        score=1.0,
        renders=[
            {
                "camera": "cam_front",
                "width": 64,
                "height": 48,
                "sha256": "abc123",
                "png_base64": "iVBORw0KGgo=",
            }
        ],
    )
    monkeypatch.setattr(mcp_mod, "verify_mujoco_xml", lambda *a, **kw: fake_report)

    req = {
        "jsonrpc": "2.0",
        "id": 99,
        "method": "tools/call",
        "params": {"name": "verify_mujoco_xml", "arguments": {"xml": "<mujoco/>", "render": True}},
    }
    stdin = io.StringIO(json.dumps(req) + "\n")
    stdout = io.StringIO()
    assert run_stdio_server(stdin=stdin, stdout=stdout) == 0
    reply = json.loads(stdout.getvalue().strip())
    blocks = reply["result"]["content"]
    assert len(blocks) == 2
    assert blocks[0]["type"] == "text"
    assert blocks[1] == {"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"}


def test_mcp_jsonrpc_errors_and_extended_contracts(tmp_path: Path) -> None:
    from scene_factory.core.image_ops import encode_rgb_png
    from scene_factory.plugin_api import MCPServer

    # 1. JSON-RPC error branches (-32700 parse error, -32601 unknown method, -32602 unknown tool, isError)
    raw_lines = [
        "{broken json",
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"}),
        json.dumps({"jsonrpc": "2.0", "id": 11, "method": "unknown/method"}),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "nonexistent_tool", "arguments": {}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "compose_assets_xml",
                    "arguments": {
                        "objects": [
                            {"asset_id": "missing_asset_xyz", "name": "bad", "support": "floor"}
                        ]
                    },
                },
            }
        ),
    ]
    stdin = io.StringIO("\n".join(raw_lines) + "\n")
    stdout = io.StringIO()
    assert run_stdio_server(stdin=stdin, stdout=stdout) == 0
    replies = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    assert len(replies) == 5  # notifications/initialized emits no reply
    assert replies[0]["error"]["code"] == -32700
    assert replies[1]["result"] == {}
    assert replies[2]["error"]["code"] == -32601
    assert replies[3]["error"]["code"] == -32602
    assert replies[4]["result"]["isError"] is True

    # 2. compose_assets_xml with `relation` (`pack_inside` + `lean_on`) works analytically
    server = MCPServer()
    comp_reply = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {
                "name": "compose_assets_xml",
                "arguments": {
                    "model_name": "mcp_relations",
                    "settle": False,
                    "objects": [
                        {
                            "asset_id": "kd_bowl_01",
                            "name": "bowl",
                            "support": "floor",
                            "dynamic": False,
                        },
                        {
                            "asset_id": "apple_basic",
                            "name": "apple",
                            "support": "bowl",
                            "relation": "inside",
                            "surface_uv": [-0.2, 0.0],
                        },
                        {
                            "asset_id": "wooden_spoon_basic",
                            "name": "spoon",
                            "support": "bowl",
                            "relation": "lean_on",
                            "surface_uv": [0.75, 0.1],
                        },
                    ],
                },
            },
        }
    )
    assert comp_reply is not None and "isError" not in comp_reply["result"]
    comp_data = json.loads(comp_reply["result"]["content"][0]["text"])
    assert "spoon" in comp_data["xml"] and "quat=" in comp_data["xml"]

    # 3. Real MuJoCo contracts: settle=True, allow_static / required_dynamic, export_scene_glb, assemble_photo_scene
    require_mujoco()
    settled_reply = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {
                "name": "compose_assets_xml",
                "arguments": {
                    "model_name": "mcp_settled",
                    "settle": True,
                    "objects": [
                        {
                            "asset_id": "kd_plate_01",
                            "name": "plate",
                            "support": "floor",
                            "dynamic": False,
                        },
                        {
                            "asset_id": "apple_basic",
                            "name": "apple",
                            "support": "plate",
                            "relation": "pack_inside",
                            "surface_uv": [0.0, 0.0],
                        },
                    ],
                },
            },
        }
    )
    settled_data = json.loads(settled_reply["result"]["content"][0]["text"])
    assert settled_data["settle_report"]["ok"] is True

    static_xml = '<mujoco><worldbody><geom type="plane" size="1 1 0.05"/><body name="stat_box" pos="0 0 0.05"><geom type="box" size="0.05 0.05 0.05"/></body></worldbody></mujoco>'
    ver_disallow = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": {
                "name": "verify_mujoco_xml",
                "arguments": {"xml": static_xml, "allow_static": False, "render": False},
            },
        }
    )
    ver_allow = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 23,
            "method": "tools/call",
            "params": {
                "name": "verify_mujoco_xml",
                "arguments": {"xml": static_xml, "allow_static": True, "render": False},
            },
        }
    )
    ver_req_missing = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 24,
            "method": "tools/call",
            "params": {
                "name": "verify_mujoco_xml",
                "arguments": {
                    "xml": settled_data["xml"],
                    "required_dynamic": ["apple", "missing_cup"],
                    "render": False,
                },
            },
        }
    )
    d_disallow = json.loads(ver_disallow["result"]["content"][0]["text"])
    d_allow = json.loads(ver_allow["result"]["content"][0]["text"])
    d_req = json.loads(ver_req_missing["result"]["content"][0]["text"])
    assert d_disallow["settled_stable"] is False
    assert d_allow["settled_stable"] is True and d_allow["training_eligible"] is False
    assert d_req["settled_stable"] is False and any(
        r.startswith("missing_free_body") for r in d_req["failure_reasons"]
    )

    glb_out = tmp_path / "exported.glb"
    glb_reply = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 25,
            "method": "tools/call",
            "params": {
                "name": "export_scene_glb",
                "arguments": {"xml": settled_data["xml"], "output_path": str(glb_out)},
            },
        }
    )
    glb_data = json.loads(glb_reply["result"]["content"][0]["text"])
    assert glb_out.is_file() and glb_out.read_bytes()[:4] == b"glTF"
    assert glb_data["nodes"] >= 2

    photo_path = tmp_path / "photo.png"
    photo_path.write_bytes(encode_rgb_png(16, 12, bytes([180, 140, 100] * (16 * 12))))
    photo_dir = tmp_path / "mcp_photo_out"
    photo_layout = {
        "items": [
            {"asset_id": "kd_plate_01", "name": "plate", "support": "floor"},
            {
                "asset_id": "shape:ellipsoid:0.06x0.05x0.04",
                "name": "fruit",
                "support": "plate",
                "relation": "inside",
            },
        ],
        "camera": {"anchor": "plate", "bbox_norm": [0.25, 0.2, 0.75, 0.8]},
    }
    photo_reply = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 26,
            "method": "tools/call",
            "params": {
                "name": "assemble_photo_scene",
                "arguments": {
                    "image_path": str(photo_path),
                    "layout": photo_layout,
                    "output_dir": str(photo_dir),
                    "render": False,
                },
            },
        }
    )
    photo_res = json.loads(photo_reply["result"]["content"][0]["text"])
    assert photo_res["quality"]["settled_stable"] is True
    assert (photo_dir / "scene.glb").is_file()


def test_cli_assemble_photo_headless_success_and_static_failure(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scene_factory.core import verifier as verifier_mod
    from scene_factory.core.image_ops import encode_rgb_png

    require_mujoco()
    image_path = tmp_path / "input.png"
    image_path.write_bytes(encode_rgb_png(16, 12, bytes([175, 135, 95] * (16 * 12))))

    valid_layout = {
        "items": [
            {"asset_id": "kd_plate_01", "name": "plate", "support": "floor"},
            {
                "asset_id": "shape:ellipsoid:0.06x0.05x0.04",
                "name": "fruit",
                "support": "plate",
                "relation": "inside",
                "material_crop": [0.1, 0.1, 0.5, 0.5],
            },
        ],
        "camera": {"anchor": "plate", "bbox_norm": [0.25, 0.2, 0.75, 0.8]},
    }
    valid_layout_path = tmp_path / "valid_layout.json"
    valid_layout_path.write_text(json.dumps(valid_layout), encoding="utf-8")

    # 1. Explicit --no-render succeeds with exit code 0
    out_no_render = tmp_path / "out_no_render"
    rc_ok = cli_main(
        [
            "assemble-photo",
            "--image",
            str(image_path),
            "--layout",
            str(valid_layout_path),
            "--no-render",
            "--output",
            str(out_no_render),
        ]
    )
    rep_ok = json.loads(capsys.readouterr().out)
    assert rc_ok == 0
    assert rep_ok["settled_stable"] is True
    assert rep_ok["renders"] == []
    assert (out_no_render / "scene.glb").is_file()

    # 2. Headless environment without OpenGL (e.g. MUJOCO_GL=disable) also exits 0 cleanly
    mujoco = require_mujoco()
    monkeypatch.setattr(mujoco.gl_context, "GLContext", None, raising=False)
    verifier_mod._GL_PROBE_CACHE.clear()
    out_headless = tmp_path / "out_headless_gl"
    rc_headless = cli_main(
        [
            "assemble-photo",
            "--image",
            str(image_path),
            "--layout",
            str(valid_layout_path),
            "--output",
            str(out_headless),
        ]
    )
    rep_headless = json.loads(capsys.readouterr().out)
    assert rc_headless == 0
    assert rep_headless["render_error"] is not None
    verifier_mod._GL_PROBE_CACHE.clear()

    # 3. Static-only layout violates physics contract and exits 2
    static_layout = {
        "items": [
            {"asset_id": "kd_plate_01", "name": "plate", "support": "floor", "dynamic": False},
        ],
        "camera": {"anchor": "plate", "bbox_norm": [0.25, 0.2, 0.75, 0.8]},
    }
    static_layout_path = tmp_path / "static_layout.json"
    static_layout_path.write_text(json.dumps(static_layout), encoding="utf-8")
    out_static = tmp_path / "out_static_fail"
    rc_fail = cli_main(
        [
            "assemble-photo",
            "--image",
            str(image_path),
            "--layout",
            str(static_layout_path),
            "--no-render",
            "--output",
            str(out_static),
        ]
    )
    rep_fail = json.loads(capsys.readouterr().out)
    assert rc_fail == 2
    assert rep_fail["settled_stable"] is False


def test_cli_eval_photo_and_benchmark_xml_v2_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import hashlib
    from scene_factory.core.image_ops import encode_rgb_png

    # 1. CLI benchmark-xml with --all-levels and --near-tie-tol (pure Python, no MuJoCo required)
    bm_dir = tmp_path / "bm_v2"
    rc_bm = cli_main(
        [
            "benchmark-xml",
            "--output",
            str(bm_dir),
            "--per-level",
            "1",
            "--all-levels",
            "--near-tie-tol",
            "0.02",
            "--no-mujoco-crosscheck",
        ]
    )
    assert rc_bm == 0
    bm_manifest = json.loads(capsys.readouterr().out)
    assert bm_manifest["total_samples"] == 12
    assert (bm_dir / "samples.jsonl").is_file()

    # 2. CLI eval-photo --layout-replay (requires MuJoCo for physics & GLB roundtrip)
    require_mujoco()
    img_bytes = encode_rgb_png(32, 24, bytes([170, 145, 115] * (32 * 24)))
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    img_file = img_dir / "c01.png"
    img_file.write_bytes(img_bytes)

    layouts_dir = tmp_path / "layouts"
    layouts_dir.mkdir()
    layout = {
        "items": [
            {"asset_id": "kd_plate_01", "name": "plate", "support": "floor"},
            {
                "asset_id": "shape:ellipsoid:0.05x0.05x0.035",
                "name": "food",
                "support": "plate",
                "relation": "inside",
            },
        ],
        "camera": {"anchor": "plate", "bbox_norm": [0.25, 0.20, 0.75, 0.80]},
    }
    (layouts_dir / "c01.json").write_text(json.dumps(layout), encoding="utf-8")

    specs_dir = tmp_path / "specs"
    specs_dir.mkdir()
    spec = {
        "case_id": "c01",
        "title": "CLI Photo Eval Smoke",
        "image_relpath": "c01.png",
        "image_sha256": hashlib.sha256(img_bytes).hexdigest(),
        "image_size": [32, 24],
        "anchor": {
            "role_id": "plate",
            "aliases": ["plate"],
            "bbox_norm": [0.25, 0.20, 0.75, 0.80],
            "target_width_ratio": 0.50,
            "max_width_error": 0.12,
        },
        "objects": [
            {
                "role_id": "plate",
                "category": "plate",
                "aliases": ["plate"],
                "bbox_norm": [0.25, 0.20, 0.75, 0.80],
                "key_instance": True,
                "required_movable": True,
                "is_main_vessel_or_utensil": True,
                "must_not_clip": True,
            },
            {
                "role_id": "food",
                "category": "food",
                "aliases": ["food"],
                "bbox_norm": [0.40, 0.40, 0.60, 0.60],
                "key_instance": True,
                "required_movable": True,
                "is_main_vessel_or_utensil": False,
            },
        ],
        "confirmed_relations": [{"subject": "food", "relation": "inside", "target": "plate"}],
        "lift_checks": [],
    }
    (specs_dir / "c01.json").write_text(json.dumps(spec), encoding="utf-8")

    eval_out = tmp_path / "eval_photo_out"
    rc_ev = cli_main(
        [
            "eval-photo",
            "--specs-dir",
            str(specs_dir),
            "--images-dir",
            str(img_dir),
            "--layout-replay",
            str(layouts_dir),
            "--no-render",
            "--output",
            str(eval_out),
        ]
    )
    assert rc_ev == 0
    ev_out = json.loads(capsys.readouterr().out)
    assert ev_out["overall"]["first_run_pass_rate"] == 1.0
    assert (eval_out / "REPORT.md").is_file()


def test_eval_photo_transitive_support_and_multi_item_matching(tmp_path: Path) -> None:
    from scene_factory.core.eval_photo import (
        _check_support_chain,
        _match_objects,
        evaluate_photo_reconstruction,
    )
    from scene_factory.core.image_ops import encode_rgb_png
    from scene_factory.core.photo import assemble_photo
    from scene_factory.core.verifier import is_mujoco_available

    # 1. Pure-Python <=3-hop directed support graph checks
    pairs = [
        ("sandwich", "paper_napkin"),
        ("paper_napkin", "floral_plate"),
        ("floral_plate", "wood_tabletop"),
        ("bun", "bacon"),
        ("bacon", "sandwich"),
        ("mug", "wood_tabletop"),
    ]
    d1, t1, c1 = _check_support_chain(pairs, "paper_napkin", {"floral_plate"}, max_hops=3)
    assert d1 is True and t1 is True and c1 == ["paper_napkin", "floral_plate"]

    d2, t2, c2 = _check_support_chain(pairs, "sandwich", {"floral_plate"}, max_hops=3)
    assert d2 is False and t2 is True and c2 == ["sandwich", "paper_napkin", "floral_plate"]

    d3, t3, c3 = _check_support_chain(pairs, "bacon", {"floral_plate"}, max_hops=3)
    assert d3 is False and t3 is True and len(c3) == 4  # 3 hops: bacon -> sandwich -> napkin -> plate

    # 4 hops exceeds max_hops=3
    d4, t4, c4 = _check_support_chain(pairs, "bun", {"floral_plate"}, max_hops=3)
    assert d4 is False and t4 is False and c4 == []

    d_unrel, t_unrel, _ = _check_support_chain(pairs, "mug", {"floral_plate"}, max_hops=3)
    assert d_unrel is False and t_unrel is False

    # 2. Multi-food / multi-utensil / 1-based index matching without cross-stealing
    spec_objs = [
        {
            "role_id": "bread_base",
            "category": "food",
            "aliases": ["bread_base", "bread", "bottom_bun", "roll_base", "sandwich"],
            "bbox_norm": [0.14, 0.48, 0.61, 0.65],
        },
        {
            "role_id": "bun",
            "category": "food",
            "aliases": ["bun", "top_bun", "roll_top", "roll", "bread_top"],
            "bbox_norm": [0.14, 0.24, 0.62, 0.46],
        },
        {
            "role_id": "bacon",
            "category": "food",
            "aliases": ["bacon", "meat", "ham"],
            "bbox_norm": [0.18, 0.42, 0.61, 0.58],
        },
        {
            "role_id": "knife",
            "category": "knife",
            "aliases": ["knife", "cutlery_knife"],
            "bbox_norm": [0.12, 0.58, 0.22, 0.91],
        },
        {
            "role_id": "fork",
            "category": "fork",
            "aliases": ["fork", "cutlery_fork"],
            "bbox_norm": [0.17, 0.58, 0.24, 0.89],
        },
        {
            "role_id": "bowl_0",
            "category": "bowl",
            "aliases": ["bowl_0", "left_bowl", "bowl_left"],
            "bbox_norm": [0.13, 0.11, 0.40, 0.57],
        },
        {
            "role_id": "bowl_1",
            "category": "bowl",
            "aliases": ["bowl_1", "right_bowl", "bowl_right"],
            "bbox_norm": [0.54, 0.12, 0.86, 0.80],
        },
        {
            "role_id": "sauce2",
            "category": "bowl",
            "aliases": ["sauce2", "sauce_cup_red", "ramekin_2"],
            "bbox_norm": [0.35, 0.68, 0.50, 0.83],
        },
    ]
    proj_boxes = {
        "bun_bottom": {"bbox_norm": [0.15, 0.49, 0.60, 0.64], "is_background_support": False},
        "top_bread": {"bbox_norm": [0.15, 0.25, 0.61, 0.45], "is_background_support": False},
        "paper_napkin": {"bbox_norm": [0.18, 0.42, 0.61, 0.58], "is_background_support": False},
        "dining_fork": {"bbox_norm": [0.16, 0.58, 0.23, 0.90], "is_background_support": False},
        "bowl_1": {"bbox_norm": [0.14, 0.12, 0.39, 0.56], "is_background_support": False},
        "bowl_2": {"bbox_norm": [0.55, 0.13, 0.85, 0.79], "is_background_support": False},
        "sauce_ramekin": {"bbox_norm": [0.34, 0.69, 0.49, 0.82], "is_background_support": False},
        "tomato_sauce": {"bbox_norm": [0.35, 0.70, 0.48, 0.81], "is_background_support": False},
    }
    body_meta = {
        "bun_bottom": {"asset_id": "shape:ellipsoid:0.12x0.08x0.03", "category": "", "is_proxy": True},
        "top_bread": {"asset_id": "shape:ellipsoid:0.12x0.08x0.03", "category": "", "is_proxy": True},
        "paper_napkin": {"asset_id": "shape:box:0.18x0.14x0.006", "category": "", "is_proxy": True},
        "dining_fork": {"asset_id": "shape:box:0.025x0.18x0.015", "category": "", "is_proxy": True},
        "bowl_1": {"asset_id": "bowl_001", "category": "bowl", "is_proxy": False},
        "bowl_2": {"asset_id": "bowl_001", "category": "bowl", "is_proxy": False},
        "sauce_ramekin": {"asset_id": "bowl_001", "category": "bowl", "is_proxy": False},
        "tomato_sauce": {"asset_id": "shape:cylinder:0.07x0.07x0.014", "category": "", "is_proxy": True},
    }
    matched, extras = _match_objects(spec_objs, proj_boxes, body_meta, aspect=1.5)
    assert matched["bread_base"] == "bun_bottom"
    assert matched["bun"] == "top_bread"
    assert "bacon" not in matched  # paper_napkin must not steal food
    assert matched["fork"] == "dining_fork"
    assert "knife" not in matched  # dining_fork must not steal knife
    assert matched["bowl_0"] == "bowl_1"  # 1-based left bowl maps to left spec bowl_0
    assert matched["bowl_1"] == "bowl_2"  # 1-based right bowl maps to right spec bowl_1
    assert matched["sauce2"] == "sauce_ramekin"  # tomato_sauce filling must not steal bowl role
    assert "paper_napkin" in extras

    # 3. End-to-end MuJoCo transitive support check (`sandwich -> paper_napkin -> floral_plate`)
    if not is_mujoco_available():
        return
    img_path = tmp_path / "pad_scene.png"
    img_path.write_bytes(encode_rgb_png(64, 48, bytes([185, 155, 120] * (64 * 48))))
    scene_dir = tmp_path / "pad_bundle"
    layout = {
        "items": [
            {"asset_id": "plate_001", "name": "floral_plate", "support": "floor"},
            {
                "asset_id": "shape:box:0.13x0.13x0.008",
                "name": "paper_napkin",
                "support": "floral_plate",
                "relation": "inside",
            },
            {
                "asset_id": "shape:ellipsoid:0.08x0.06x0.035",
                "name": "sandwich",
                "support": "paper_napkin",
                "relation": "on",
            },
        ],
        "camera": {"anchor": "floral_plate", "bbox_norm": [0.22, 0.20, 0.78, 0.82]},
    }
    assemble_photo(img_path, layout, scene_dir, render=False)
    spec = {
        "case_id": "transitive_pad",
        "title": "Transitive Napkin-on-Plate Support Check",
        "image_size": [64, 48],
        "anchor": {
            "role_id": "plate",
            "bbox_norm": [0.22, 0.20, 0.78, 0.82],
            "target_width_ratio": 0.56,
            "max_width_error": 0.15,
        },
        "objects": [
            {
                "role_id": "plate",
                "category": "plate",
                "aliases": ["plate", "floral_plate"],
                "bbox_norm": [0.22, 0.20, 0.78, 0.82],
                "key_instance": True,
                "required_movable": True,
                "is_main_vessel_or_utensil": True,
            },
            {
                "role_id": "bread_base",
                "category": "food",
                "aliases": ["bread_base", "sandwich"],
                "bbox_norm": [0.38, 0.36, 0.62, 0.64],
                "key_instance": True,
                "required_movable": True,
                "is_main_vessel_or_utensil": False,
            },
        ],
        "confirmed_relations": [
            {"subject": "plate", "relation": "on", "target": "table_or_floor"},
            {"subject": "bread_base", "relation": "inside", "target": "plate"},
            {"subject": "bread_base", "relation": "on", "target": "plate"},
        ],
        "lift_checks": [],
    }
    card = evaluate_photo_reconstruction(scene_dir, spec, image_path=img_path)
    assert card["relations"]["passed"] is True
    assert card["relations"]["relation_accuracy"] == 1.0
    inside_rel = card["relations"]["details"][1]
    assert inside_rel["direct_support"] is False
    assert inside_rel["transitive_support"] is True
    assert inside_rel["support_chain"] == ["sandwich", "paper_napkin", "floral_plate"]

