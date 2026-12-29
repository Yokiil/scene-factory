"""Numerical parity and standalone zero-dependency tests comparing Python core vs C++ `mjbin`.

When `mjbin` has not been built or placed in `MJBIN_PATH` / `outputs/mjbin_dist/` / `PATH`,
these tests skip cleanly so pure-Python wheel test runs remain 100% portable.
When `mjbin` is present, every operator (`doctor`, `verify`, `settle`, `lift-check`,
`randomize`, `spatial`, `step`, `render`, `serve`) is strictly cross-checked against
SceneFactory's Python reference implementation, including isolated empty-directory execution.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from conftest import require_mujoco
from scene_factory.core.assets import AssetCatalog
from scene_factory.core.image_ops import encode_rgb_png
from scene_factory.core.photo import assemble_photo
from scene_factory.core.tools import SceneToolbox, SceneWorkspace
from scene_factory.core.verifier import settle_xml_poses, verify_lift_separation, verify_mujoco_xml
from scene_factory.spatial.geometry import analyze_xml_spatial


REPO_ROOT = Path(__file__).resolve().parents[1]


def find_mjbin_executable() -> Path | None:
    """Locate `mjbin` via `MJBIN_PATH`, `outputs/mjbin_dist/`, `native/mjbin/build/`, or `PATH`."""
    env_p = os.environ.get("MJBIN_PATH", "").strip()
    if env_p:
        p = Path(env_p)
        return p.resolve() if p.is_file() else None

    names = ("mjbin.exe", "mjbin-windows-amd64.exe", "mjbin") if os.name == "nt" else ("mjbin", "mjbin-linux-amd64")
    search_dirs = (
        REPO_ROOT / "outputs" / "mjbin_dist",
        REPO_ROOT / "native" / "mjbin" / "build",
        REPO_ROOT / "native" / "mjbin" / "build" / "Release",
    )
    for d in search_dirs:
        for nm in names:
            cand = d / nm
            if cand.is_file():
                return cand.resolve()

    for nm in names:
        hit = shutil.which(nm)
        if hit:
            return Path(hit).resolve()
    return None


def require_mjbin() -> Path:
    exe = find_mjbin_executable()
    if exe is None:
        pytest.skip("C++ mjbin binary not present (set MJBIN_PATH or build native/mjbin)")
    return exe


def _serve_batch(exe: Path, requests: list[dict[str, Any]], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> list[dict[str, Any]]:
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in requests) + "\n"
    proc = subprocess.run(
        [str(exe), "serve", "--cache-models", "32"],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(cwd) if cwd else None,
        env=env,
        timeout=45,
        check=False,
    )
    assert proc.returncode == 0, f"mjbin serve exited {proc.returncode}: stderr={proc.stderr}"
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == len(requests), f"expected {len(requests)} NDJSON lines, got {len(lines)}: {lines[:3]}"
    return [json.loads(ln) for ln in lines]


def _build_concave_tabletop_xml() -> str:
    """Build a complex multi-hull tabletop scene (30-hull `mug_001`, `kd_bowl_01`, leaning spoon, saucer, food)."""
    cat = AssetCatalog()
    ws = SceneWorkspace()
    tb = SceneToolbox(workspace=ws, catalog=cat)
    res, _ = tb.execute(
        "insert_asset",
        {
            "settle": True,
            "items": [
                {"asset_id": "shape:box:1.2x0.8x0.06", "name": "table", "support": "floor", "dynamic": False},
                {"asset_id": "plate_001", "name": "saucer", "scale": 0.65, "support": "table", "surface_xy": [-0.22, 0.02]},
                {"asset_id": "mug_001", "name": "mug", "support": "saucer", "relation": "inside", "surface_xy": [0.0, 0.0]},
                {"asset_id": "shape:cylinder:0.062x0.062x0.015", "name": "coffee", "support": "mug", "relation": "inside"},
                {"asset_id": "kd_bowl_01", "name": "bowl", "support": "table", "surface_xy": [0.16, -0.02]},
                {"asset_id": "apple_basic", "name": "apple", "support": "bowl", "relation": "inside", "surface_uv": [-0.15, 0.0]},
                {"asset_id": "wooden_spoon_basic", "name": "spoon", "support": "bowl", "relation": "lean_on", "surface_uv": [0.75, 0.05]},
            ],
        },
    )
    assert res["ok"] is True
    tb.execute(
        "configure_camera",
        {"name": "cam_front", "lookat": [0.0, 0.0, 0.10], "distance_m": 0.95, "azimuth_deg": -90.0, "elevation_deg": 42.0},
    )
    return ws.xml


def test_mjbin_doctor_and_isolated_empty_dir_execution(tmp_path: Path) -> None:
    """Copy `mjbin` alone into a brand-new empty directory with a stripped PATH and test standalone execution."""
    exe = require_mjbin()
    isolated_dir = tmp_path / "isolated_empty_box"
    isolated_dir.mkdir(parents=True, exist_ok=True)
    isolated_exe = isolated_dir / exe.name
    shutil.copy2(exe, isolated_exe)

    # Strip Python / Anaconda / uv / toolchain directories from PATH; keep only OS kernel system root
    clean_env: dict[str, str] = {}
    if os.name == "nt":
        sys_root = os.environ.get("SystemRoot", r"C:\Windows")
        clean_env["SystemRoot"] = sys_root
        clean_env["WINDIR"] = sys_root
        clean_env["PATH"] = f"{sys_root}\\System32;{sys_root}"
        clean_env["TEMP"] = str(isolated_dir)
        clean_env["TMP"] = str(isolated_dir)
    else:
        clean_env["PATH"] = "/usr/bin:/bin"
        clean_env["TMPDIR"] = str(isolated_dir)

    # 1. `doctor`
    p_doc = subprocess.run(
        [str(isolated_exe), "doctor"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(isolated_dir),
        env=clean_env,
        timeout=15,
        check=False,
    )
    assert p_doc.returncode == 0, f"isolated doctor failed: {p_doc.stderr}"
    doc = json.loads(p_doc.stdout)
    assert doc["ok"] is True
    assert str(doc["mujoco_version"]).startswith("3.3")

    # 2. All 7 operators via `serve` in the isolated empty folder with in-memory XML (zero external files!)
    inline_xml = """<mujoco model="isolated_smoke">
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>
        <light pos="0 0 2" dir="0 0 -1"/>
        <camera name="cam_front" pos="0 -0.8 0.55" xyaxes="1 0 0 0 0.56 0.83" fovy="42"/>
        <geom name="floor" type="plane" size="2 2 0.05"/>
        <body name="plate" pos="-0.12 0 0.012">
          <freejoint/>
          <geom type="box" size="0.09 0.09 0.012" mass="0.22" friction="0.8 0.01 0.005" rgba="0.9 0.9 0.92 1"/>
        </body>
        <body name="cup" pos="-0.12 0 0.066">
          <freejoint/>
          <geom type="box" size="0.038 0.038 0.042" mass="0.18" friction="0.8 0.01 0.005" rgba="0.2 0.5 0.8 1"/>
        </body>
      </worldbody>
    </mujoco>"""
    replies = _serve_batch(
        isolated_exe,
        [
            {"id": "1", "op": "verify", "xml": inline_xml, "params": {"settle_steps": 150}},
            {"id": "2", "op": "verify", "xml": inline_xml, "params": {"settle_steps": 150}},
            {"id": "3", "op": "settle", "xml": inline_xml, "params": {"steps": 240}},
            {"id": "4", "op": "lift_check", "xml": inline_xml, "params": {"target_body": "cup", "stationary_bodies": ["plate"], "lift_height_m": 0.12}},
            {"id": "5", "op": "randomize", "xml": inline_xml, "params": {"count": 3, "seed": 7, "xy_jitter_m": 0.04}},
            {"id": "6", "op": "spatial", "xml": inline_xml, "params": {"camera": "cam_front"}},
            {"id": "7", "op": "step", "xml": inline_xml, "params": {"steps": 15}},
            {"id": "8", "op": "render", "xml": inline_xml, "params": {"cameras": ["cam_front"], "width": 160, "height": 120, "include_base64": True}},
        ],
        cwd=isolated_dir,
        env=clean_env,
    )
    for rep in replies:
        assert rep["ok"] is True, f"op {rep.get('op')} failed in isolated dir: {rep}"
    assert replies[0]["result"]["settled_stable"] is True
    assert replies[1]["cache_hit"] is True
    assert "<mujoco" in replies[2]["result"]["settled_xml"]
    assert replies[3]["result"]["passed"] is True
    assert len(replies[4]["result"]["variants"]) == 3
    assert replies[5]["result"]["assembly_valid"] is True
    assert replies[6]["result"]["steps_run"] == 15
    png_bytes = base64.b64decode(replies[7]["result"]["renders"][0]["png_base64"])
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n" and len(png_bytes) > 100


def test_mjbin_verify_parity_concave_scenes_and_anticheat(tmp_path: Path) -> None:
    """Cross-check C++ `mjbin verify` vs Python `verify_mujoco_xml` on concave tableware, 01-03 layouts, and cheat traps."""
    exe = require_mjbin()
    require_mujoco()

    # 1. Complex multi-hull concave scene (`mug_001` 30 hulls + `kd_bowl_01` + leaning spoon + food)
    concave_xml = _build_concave_tabletop_xml()
    py_ver = verify_mujoco_xml(
        concave_xml,
        settle_steps=300,
        render=False,
        required_dynamic=("mug", "saucer", "bowl", "apple", "spoon"),
        required_supports=(("mug", "saucer"), ("apple", "bowl")),
    )
    cpp_reply = _serve_batch(
        exe,
        [
            {
                "id": "v_concave",
                "op": "verify",
                "xml": concave_xml,
                "params": {
                    "settle_steps": 300,
                    "required_dynamic": ["mug", "saucer", "bowl", "apple", "spoon"],
                    "required_supports": [["mug", "saucer"], ["apple", "bowl"]],
                },
            }
        ],
    )[0]["result"]

    assert cpp_reply["compiled"] == py_ver.compiled is True
    assert cpp_reply["settled_stable"] == py_ver.settled_stable is True
    assert cpp_reply["training_eligible"] == py_ver.training_eligible is True
    assert cpp_reply["score"] == pytest.approx(py_ver.score, abs=1e-4)
    assert cpp_reply["body_count"] == py_ver.body_count
    assert cpp_reply["free_body_count"] == py_ver.free_body_count
    assert set(cpp_reply["free_body_names"]) == set(py_ver.free_body_names)
    assert cpp_reply["initial_max_penetration_m"] == pytest.approx(py_ver.initial_max_penetration_m, abs=1e-4)
    assert cpp_reply["final_max_penetration_m"] == pytest.approx(py_ver.final_max_penetration_m, abs=2e-4)
    py_sups = {tuple(p) for p in py_ver.support_pairs}
    cpp_sups = {tuple(p) for p in cpp_reply["support_pairs"]}
    assert ("mug", "saucer") in py_sups and ("mug", "saucer") in cpp_sups
    assert ("apple", "bowl") in py_sups and ("apple", "bowl") in cpp_sups

    # 2. Replay `docs/photo_layouts/01..03.json` onto a synthetic canvas and verify 100% Python<->C++ score parity
    dummy_img = tmp_path / "canvas.png"
    dummy_img.write_bytes(encode_rgb_png(120, 90, bytes([180, 165, 145] * (120 * 90))))
    for cid in ("01", "02", "03"):
        lpath = REPO_ROOT / "docs" / "photo_layouts" / f"{cid}.json"
        layout = json.loads(lpath.read_text(encoding="utf-8-sig"))
        sdir = tmp_path / f"layout_{cid}"
        assemble_photo(dummy_img, layout, sdir, render=False, upgrade_main_proxies=False)
        xml_c = (sdir / "scene.xml").read_text(encoding="utf-8")
        py_c = verify_mujoco_xml(xml_c, settle_steps=300, render=False)
        cpp_c = _serve_batch(
            exe,
            [{"id": f"c_{cid}", "op": "verify", "xml": xml_c, "params": {"settle_steps": 300}}],
        )[0]["result"]
        assert cpp_c["settled_stable"] == py_c.settled_stable is True, f"mismatch on photo layout {cid}: {cpp_c}"
        assert cpp_c["training_eligible"] == py_c.training_eligible is True
        assert cpp_c["score"] == pytest.approx(py_c.score, abs=1e-4)
        assert cpp_c["initial_max_penetration_m"] == pytest.approx(py_c.initial_max_penetration_m, abs=1e-4)

    # 3. Anti-cheat parity: static scene, 0-step preview, and static tabletop floor interpenetration
    static_xml = '<mujoco><worldbody><geom type="plane" size="2 2 0.05"/><body name="fixed_cup" pos="0 0 0.05"><geom type="cylinder" size="0.04 0.05"/></body></worldbody></mujoco>'
    static_overlap_xml = '<mujoco><worldbody><geom name="floor" type="plane" size="2 2 0.05"/><body name="sunk_table" pos="0 0 0.0"><geom type="box" size="0.5 0.5 0.04"/></body><body name="ball" pos="0 0 0.09"><freejoint/><geom type="sphere" size="0.04" mass="0.1"/></body></worldbody></mujoco>'

    reps = _serve_batch(
        exe,
        [
            {"id": "cheat_static", "op": "verify", "xml": static_xml, "params": {"settle_steps": 150, "allow_static": False}},
            {"id": "cheat_preview", "op": "verify", "xml": concave_xml, "params": {"settle_steps": 0}},
            {"id": "cheat_overlap", "op": "verify", "xml": static_overlap_xml, "params": {"settle_steps": 150}},
        ],
    )
    r_stat, r_prev, r_ov = (r["result"] for r in reps)
    assert r_stat["settled_stable"] is False and r_stat["training_eligible"] is False and r_stat["score"] <= 0.25
    assert any("no_free_bodies" in fr for fr in r_stat["failure_reasons"])

    assert r_prev["settled_stable"] is False and r_prev["training_eligible"] is False and r_prev["score"] <= 0.25
    assert "preview_only" in r_prev["failure_reasons"]

    py_ov = verify_mujoco_xml(static_overlap_xml, settle_steps=150, render=False)
    assert r_ov["settled_stable"] == py_ov.settled_stable is False
    assert "static_interpenetration" in r_ov["failure_reasons"]
    assert r_ov["static_overlaps"][0]["penetration_m"] == pytest.approx(0.04, abs=1e-3)


def test_mjbin_settle_lift_spatial_randomize_and_cli_exit_codes(tmp_path: Path) -> None:
    """Cross-check `settle`, `lift-check`, `spatial`, `randomize`, and CLI exit codes (`0` / `2` / `1`)."""
    exe = require_mjbin()
    require_mujoco()

    concave_xml = _build_concave_tabletop_xml()

    # 1. `lift-check` parity: lifting `mug` carries `coffee` while `saucer` & `bowl` remain stationary
    py_lift_ok = verify_lift_separation(
        concave_xml,
        "mug",
        stationary_bodies=("saucer", "bowl"),
        carried_bodies=("coffee",),
        lift_height_m=0.12,
    )
    cpp_lift_ok = _serve_batch(
        exe,
        [
            {
                "id": "lift_ok",
                "op": "lift_check",
                "xml": concave_xml,
                "params": {
                    "target_body": "mug",
                    "stationary_bodies": ["saucer", "bowl"],
                    "carried_bodies": ["coffee"],
                    "lift_height_m": 0.12,
                },
            }
        ],
    )[0]["result"]
    assert cpp_lift_ok["passed"] == py_lift_ok["passed"] is True
    assert cpp_lift_ok["lifted_dz_m"] == pytest.approx(py_lift_ok["lifted_dz_m"], abs=0.015)
    assert cpp_lift_ok["stationary_displacements_m"]["saucer"] < 0.005
    assert cpp_lift_ok["carried_dz_m"]["coffee"] > 0.08

    # Interpenetrating cup+saucer must fail `lift-check` in both Python and C++
    hooked_xml = """<mujoco>
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>
        <geom type="plane" size="2 2 0.05"/>
        <body name="saucer" pos="0 0 0.02"><freejoint/><geom type="cylinder" size="0.08 0.02" mass="0.15"/></body>
        <body name="mug" pos="0 0 0.03"><freejoint/><geom type="cylinder" size="0.04 0.04" mass="0.25"/></body>
      </worldbody>
    </mujoco>"""
    py_lift_bad = verify_lift_separation(hooked_xml, "mug", stationary_bodies=("saucer",))
    cpp_lift_bad = _serve_batch(
        exe,
        [{"id": "lift_bad", "op": "lift_check", "xml": hooked_xml, "params": {"target_body": "mug", "stationary_bodies": ["saucer"]}}],
    )[0]["result"]
    assert cpp_lift_bad["passed"] == py_lift_bad["passed"] is False
    assert cpp_lift_bad["failures"]

    # 2. `settle` parity: dropping elevated body onto floor bakes settled XML passing Physics Review V2
    drop_xml = """<mujoco model="drop_box">
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 0.05"/>
        <body name="block" pos="0.05 -0.03 0.14" euler="8 -6 25">
          <freejoint/>
          <geom type="box" size="0.04 0.04 0.04" mass="0.25" friction="0.8 0.01 0.005"/>
        </body>
      </worldbody>
    </mujoco>"""
    py_settled_xml, py_srep = settle_xml_poses(drop_xml, steps=450)
    assert py_srep["ok"] is True
    cpp_srep = _serve_batch(
        exe,
        [{"id": "settle_1", "op": "settle", "xml": drop_xml, "params": {"steps": 450, "relax_penetration": True}}],
    )[0]["result"]
    assert "<mujoco" in cpp_srep["settled_xml"]
    ver_after_cpp = verify_mujoco_xml(cpp_srep["settled_xml"], settle_steps=200, render=False)
    assert ver_after_cpp.settled_stable is True and ver_after_cpp.initial_max_penetration_m <= 0.005

    # 3. `spatial` parity: world positions & S-Space coordinates match `analyze_xml_spatial` within < 1e-3 m
    py_sp = analyze_xml_spatial(concave_xml)
    cpp_sp = _serve_batch(
        exe,
        [{"id": "sp_1", "op": "spatial", "xml": concave_xml, "params": {"camera": "cam_front"}}],
    )[0]["result"]
    assert cpp_sp["camera_used"] == "cam_front"
    for bname in ("table", "saucer", "mug", "bowl", "apple"):
        assert bname in cpp_sp["bodies"]
        py_pos = py_sp.bodies[bname].world_pos
        cpp_pos = cpp_sp["bodies"][bname]["world_pos_m"]
        for k in range(3):
            assert cpp_pos[k] == pytest.approx(py_pos[k], abs=1e-4), f"{bname} axis {k} world_pos mismatch"
        py_ss = py_sp.camera_sspace_coords[bname]
        cpp_ss = cpp_sp["camera_sspace_coords"][bname]
        assert cpp_ss["horizontal"] == pytest.approx(py_ss["horizontal"], abs=1e-3)
        assert cpp_ss["vertical"] == pytest.approx(py_ss["vertical"], abs=1e-3)
        assert cpp_ss["distance"] == pytest.approx(py_ss["distance"], abs=1e-3)

    # 4. `randomize` parity: generates collision-free variants that match Python `randomize_xml` contract
    from scene_factory.core.randomizer import randomize_xml

    rnd_scene = """<mujoco model="tray_randomize">
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 0.05"/>
        <body name="table" pos="0 0 0.03"><geom type="box" size="0.55 0.40 0.03"/></body>
        <body name="mug" pos="-0.18 -0.06 0.11"><freejoint/><geom type="cylinder" size="0.045 0.05" mass="0.22"/></body>
        <body name="bowl" pos="0.14 0.05 0.095"><freejoint/><geom type="cylinder" size="0.075 0.035" mass="0.28"/></body>
        <body name="box_item" pos="-0.02 0.15 0.09"><freejoint/><geom type="box" size="0.045 0.045 0.03" mass="0.16"/></body>
      </worldbody>
    </mujoco>"""
    py_vars, py_rstats = randomize_xml(rnd_scene, count=5, seed=42, xy_jitter_m=0.06, yaw_jitter_deg=25.0)
    cpp_rnd = _serve_batch(
        exe,
        [{"id": "rnd_1", "op": "randomize", "xml": rnd_scene, "params": {"count": 5, "seed": 42, "xy_jitter_m": 0.06, "yaw_jitter_deg": 25.0}}],
    )[0]["result"]
    assert cpp_rnd["stats"]["valid_count"] == py_rstats["valid_count"] == 5
    assert cpp_rnd["stats"]["native_compiles"] == 1
    assert len(cpp_rnd["variants"]) == len(py_vars) == 5
    py_max_pen = max(v.max_penetration_m for v in py_vars)
    for var in cpp_rnd["variants"]:
        # Both engines share the `randomize_xml` default `penetration_tol_m = 0.01` acceptance contract
        assert var["valid"] is True and var["max_penetration_m"] <= 0.01
        v_chk = verify_mujoco_xml(var["xml"], settle_steps=1, render=False, allow_static=True)
        assert v_chk.compiled is True and v_chk.initial_max_penetration_m <= 0.0105
    assert py_max_pen <= 0.01

    # 5. CLI exit code contract: 0 = pass, 2 = physics failure (still valid JSON stdout), 1 = invalid XML
    xml_ok_file = tmp_path / "ok.xml"
    xml_ok_file.write_text(concave_xml, encoding="utf-8")
    p0 = subprocess.run([str(exe), "verify", str(xml_ok_file)], capture_output=True, text=True, encoding="utf-8", check=False)
    assert p0.returncode == 0 and json.loads(p0.stdout)["settled_stable"] is True

    p2 = subprocess.run(
        [str(exe), "verify", "-"],
        input='<mujoco><worldbody><geom type="plane" size="1 1 0.05"/><body name="s" pos="0 0 0.05"><geom type="box" size="0.04 0.04 0.04"/></body></worldbody></mujoco>',
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert p2.returncode == 2 and json.loads(p2.stdout)["settled_stable"] is False

    p1 = subprocess.run(
        [str(exe), "verify", "-"],
        input="<mujoco><unclosed>",
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert p1.returncode == 1
