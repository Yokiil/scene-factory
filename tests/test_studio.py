"""Tests for SceneFactory v2 Precision 3D Studio backend and HTTP server."""

from __future__ import annotations

import base64
import json
import struct
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from scene_factory.studio.server import StudioBackend, create_studio_server, extract_render_geoms


def _get_json(url: str) -> dict:
    with urlopen(url, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post_json(url: str, payload: dict) -> dict:
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_studio_backend_presets_and_cordis_toggle(tmp_path: Path) -> None:
    backend = StudioBackend(work_dir=tmp_path)
    status = backend.status()
    has_mujoco = bool(status["mujoco_available"])
    assert status["asset_count"] >= 48
    assert status["detailed_asset_count"] >= 10
    assert len(status["presets"]) == 4

    # Level 2 nested collision preset must detect analytical collision and compile when MuJoCo is installed.
    col_scene = backend.build_preset("level2_nested_collision")
    if has_mujoco:
        assert col_scene["verification"]["compiled"] is True
    else:
        assert col_scene["verification"]["compiled"] is False
        assert "MuJoCo runtime unavailable" in (col_scene["verification"]["error"] or "")
    assert col_scene["analysis"]["assembly_valid"] is False
    assert len(col_scene["analysis"]["colliding_pairs"]) >= 1
    assert len(col_scene["scene_3d"]["bodies"]) >= 4

    # Three-tier dessert display preset must have zero analytical collisions/floating and compile when MuJoCo is installed.
    dessert_scene = backend.build_preset("dessert_display")
    if has_mujoco:
        assert dessert_scene["verification"]["compiled"] is True
    else:
        assert dessert_scene["verification"]["compiled"] is False
        assert "MuJoCo runtime unavailable" in (dessert_scene["verification"]["error"] or "")
    assert dessert_scene["analysis"]["assembly_valid"] is True
    assert len(dessert_scene["analysis"]["colliding_pairs"]) == 0
    assert len(dessert_scene["analysis"]["floating_bodies"]) == 0

    # Toggle Cordis plugin cleanly without breaking backend state.
    updated = backend.toggle_cordis_plugin("xml_spatial_hint", True)
    by_name = {p["name"]: p["enabled"] for p in updated}
    assert by_name["xml_spatial_hint"] is True
    reverted = backend.toggle_cordis_plugin("xml_spatial_hint", False)
    assert {p["name"]: p["enabled"] for p in reverted}["xml_spatial_hint"] is False


def test_studio_http_server_routes(tmp_path: Path) -> None:
    backend = StudioBackend(work_dir=tmp_path)
    server = create_studio_server("127.0.0.1", 0, backend=backend)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urlopen(f"{base}/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
            assert "SceneFactory Studio" in html
            assert "/styles.css" in html

        with urlopen(f"{base}/vendor/three.module.js", timeout=10) as resp:
            assert resp.status == 200

        status = _get_json(f"{base}/api/status")
        assert status["version"] == "0.2.0"
        has_mujoco = bool(status["mujoco_available"])

        demo = _get_json(f"{base}/api/preset/kitchen_high_fidelity")
        assert demo["ok"] is True
        if has_mujoco:
            assert demo["verification"]["compiled"] is True
            assert demo["verification"]["score"] >= 0.8
            assert len(demo["variants"]) >= 1
        else:
            assert demo["verification"]["compiled"] is False
            assert "MuJoCo runtime unavailable" in (demo["verification"]["error"] or "")
            assert demo["variants"] == []
        assert demo["trace"] is not None
        assert len(demo["scene_3d"]["meshes"]) >= 5

        geoms = extract_render_geoms(demo["xml"])
        assert len(geoms["bodies"]) == 5

        toggled = _post_json(
            f"{base}/api/cordis/toggle", {"name": "xml_spatial_hint", "enabled": True}
        )
        assert toggled["ok"] is True
        assert any(
            p["name"] == "xml_spatial_hint" and p["enabled"] for p in toggled["cordis_plugins"]
        )
    finally:
        server.shutdown()
        server.server_close()


def test_extract_render_geoms_supports_defaults_materials_world_fixtures_and_empty() -> None:
    assert extract_render_geoms("") == {"bodies": [], "meshes": {}}

    rich_xml = """<mujoco>
      <asset>
        <material name="red_mat" rgba="0.85 0.15 0.12 1"/>
      </asset>
      <default>
        <default class="dish"><geom type="cylinder" size="0.09 0.003" material="red_mat"/></default>
      </default>
      <worldbody>
        <geom name="floor" type="plane" size="3 3 0.05"/>
        <geom name="pedestal" type="box" pos="0 0 0.35" size="0.4 0.3 0.35"/>
        <body name="plate" pos="0 0 0.703" childclass="dish">
          <freejoint/>
          <geom/>
        </body>
      </worldbody>
    </mujoco>"""
    parsed = extract_render_geoms(rich_xml)
    by_name = {b["name"]: b for b in parsed["bodies"]}
    assert "_world_static" in by_name
    assert by_name["_world_static"]["geoms"][0]["name"] == "pedestal"
    plate_geom = by_name["plate"]["geoms"][0]
    assert plate_geom["type"] == "cylinder"
    assert plate_geom["size"] == [0.09, 0.003]
    assert plate_geom["rgba"] == [0.85, 0.15, 0.12, 1.0]


def test_studio_isolated_cordis_snapshot_and_app_js_html_escaping(tmp_path: Path) -> None:
    backend = StudioBackend(work_dir=tmp_path)
    snap = backend._snapshot_cordis_context(no_plugins=False)
    before = set(snap.mounted_names())
    target_state = "xml_spatial_hint" not in before
    # Mutating backend's live Cordis state must not mutate an in-flight run's isolated snapshot.
    backend.toggle_cordis_plugin("xml_spatial_hint", target_state)
    assert set(snap.mounted_names()) == before
    assert ("xml_spatial_hint" in backend.cordis.mounted_names()) is target_state

    app_js = (
        Path(__file__).resolve().parents[1] / "scene_factory" / "studio" / "static" / "app.js"
    ).read_text(encoding="utf-8")
    assert "function escapeHtml(" in app_js
    assert "${bodyHtml ? escapeHtml(bodyHtml)" in app_js
    assert "${escapeHtml(b.name)}" in app_js


def test_studio_sft_gate_export_glb_and_renders_traversal_guard(tmp_path: Path) -> None:
    static_dir = Path(__file__).resolve().parents[1] / "scene_factory" / "studio" / "static"
    app_js = (static_dir / "app.js").read_text(encoding="utf-8")
    index_html = (static_dir / "index.html").read_text(encoding="utf-8")

    # Verify frontend SFT eligibility gate, GLB export wiring, badges, and new tool trace summaries
    assert "verification.training_eligible === true && verification.score >= 0.8" in app_js
    assert "/api/export-glb" in app_js
    assert "/api/export-sft" in app_js
    assert "parsed.inserted_count != null" in app_js
    assert "Array.isArray(parsed.affected)" in app_js
    assert "parsed.settled_count != null" in app_js
    assert "inspect_image_crop(" in app_js
    assert 'id="btn-export-glb"' in index_html
    assert 'id="opt-allow-static"' in index_html
    assert 'id="trace-eligibility"' in index_html

    backend = StudioBackend(work_dir=tmp_path)
    (backend.render_dir / "ok.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (tmp_path / "secret.txt").write_text("top-secret", encoding="utf-8")

    server = create_studio_server("127.0.0.1", 0, backend=backend)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. Valid render is served, while /renders/ path traversal is blocked with HTTP 403
        with urlopen(f"{base}/renders/ok.png", timeout=10) as resp:
            assert resp.status == 200
        for bad_rel in ("../secret.txt", "%2e%2e/secret.txt", "..%2f..%2fpyproject.toml"):
            with pytest.raises(HTTPError) as exc_info:
                urlopen(f"{base}/renders/{bad_rel}", timeout=10)
            assert exc_info.value.code == 403

        # 2. SFT export gate blocks static / low-score / unverified traces with HTTP 400
        ineligible_trace = {
            "schema_version": "scene_factory.agent_trace.v2",
            "trace_id": "bad_static_trace",
            "model": "mock",
            "verifier_score": 1.0,
            "final_xml_sha256": "abc",
            "cordis_plugins": [],
            "messages": [{"role": "user", "content": "static scene"}],
            "verification": {
                "physics_review_version": 2,
                "compiled": True,
                "settled_stable": True,
                "training_eligible": False,
                "xml_sha256": "abc",
                "score": 1.0,
                "free_body_count": 0,
                "settle_steps": 150,
            },
        }
        with pytest.raises(HTTPError) as sft_err:
            _post_json(f"{base}/api/export-sft", {"trace": ineligible_trace})
        assert sft_err.value.code == 400

        has_mujoco = bool(backend.status()["mujoco_available"])
        if has_mujoco:
            # Valid dynamic demo trace passes SFT export gate
            demo = _get_json(f"{base}/api/preset/kitchen_high_fidelity")
            assert demo["verification"]["training_eligible"] is True
            sft_ok = _post_json(f"{base}/api/export-sft", {"trace": demo["trace"]})
            assert sft_ok["ok"] is True
            assert sft_ok["record"]["reward"] >= 0.8
            assert sft_ok["jsonl"].endswith("\n")

            # allow_static=True marks static scene settled_stable=True but training_eligible=False
            static_xml = '<mujoco><worldbody><geom type="plane" size="2 2 0.05"/><body name="pedestal" pos="0 0 0.2"><geom type="box" size="0.2 0.2 0.2"/></body></worldbody></mujoco>'
            an_strict = _post_json(
                f"{base}/api/analyze",
                {"xml": static_xml, "allow_static": False, "render": False},
            )
            an_static = _post_json(
                f"{base}/api/analyze",
                {"xml": static_xml, "allow_static": True, "render": False},
            )
            assert an_strict["verification"]["settled_stable"] is False
            assert an_static["verification"]["settled_stable"] is True
            assert an_static["verification"]["training_eligible"] is False
            assert an_static["verification"]["allow_static"] is True

            # /api/export-glb exports valid binary glTF 2.0
            glb_res = _post_json(f"{base}/api/export-glb", {"xml": demo["xml"]})
            assert glb_res["ok"] is True
            raw_glb = base64.b64decode(glb_res["glb_base64"])
            magic, version, total_len = struct.unpack_from("<4sII", raw_glb, 0)
            assert magic == b"glTF" and version == 2 and total_len == len(raw_glb)
            assert glb_res["summary"]["nodes"] >= 5
    finally:
        server.shutdown()
        server.server_close()
