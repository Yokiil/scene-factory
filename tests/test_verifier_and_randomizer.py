"""Integration tests for real MuJoCo verification, offscreen PNG rendering, and XML randomization."""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import require_mujoco
from scene_factory.core import (
    AssetCatalog,
    FragmentCache,
    create_base_xml,
    merge_fragment,
    randomize_xml,
    verify_mujoco_xml,
)


def _table_and_mug_xml() -> str:
    catalog = AssetCatalog()
    cache = FragmentCache(catalog)
    xml = create_base_xml("table_mug")

    table_entry = catalog.get("kd_table_01")
    table_h = table_entry.bbox_m[2]
    a_t, b_t, d_t, _ = cache.get_or_build(
        "kd_table_01", name="dining_table", pos=(0.0, 0.0, table_h / 2.0), dynamic=False
    )
    xml = merge_fragment(xml, a_t, b_t, enable_multiccd=d_t)

    mug_entry = catalog.get("kd_mug_01")
    mug_h = mug_entry.bbox_m[2]
    a_m, b_m, d_m, _ = cache.get_or_build(
        "kd_mug_01", name="mug_1", pos=(0.0, 0.0, table_h + mug_h / 2.0 + 0.002), dynamic=True
    )
    xml = merge_fragment(xml, a_m, b_m, enable_multiccd=d_m)
    return xml


def test_verify_rejects_malformed_xml_without_mujoco() -> None:
    report = verify_mujoco_xml("<mujoco><unclosed>", render=False)
    assert report.compiled is False
    assert report.error and "XML parse error" in report.error
    assert report.score == 0.0


def test_verify_real_mujoco_settle_and_png_render(tmp_path: Path) -> None:
    require_mujoco()
    xml = _table_and_mug_xml()
    render_dir = tmp_path / "renders"
    report = verify_mujoco_xml(xml, settle_steps=120, render=True, render_dir=render_dir)
    assert report.compiled is True
    assert report.finite_state is True
    assert report.settled_stable is True
    assert report.fallen_bodies == []
    assert report.score == 1.0

    # Verify real PNG bytes were written when offscreen GL is available.
    if report.render_error is None:
        assert len(report.renders) >= 2
        for item in report.renders:
            p = Path(item["path"])
            assert p.is_file()
            assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_verify_degrades_cleanly_when_gl_window_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    mujoco = require_mujoco()
    from scene_factory.core import verifier as verifier_mod

    class _NullHeadlessGLContext:
        def __init__(self, width: int, height: int) -> None:
            self._context = None

        def make_current(self) -> None:
            pass

        def free(self) -> None:
            pass

    monkeypatch.setattr(mujoco.gl_context, "GLContext", _NullHeadlessGLContext, raising=False)
    verifier_mod._GL_PROBE_CACHE.clear()

    xml = _table_and_mug_xml()
    report = verify_mujoco_xml(xml, settle_steps=60, render=True)
    assert report.compiled is True
    assert report.settled_stable is True
    assert report.score == 1.0
    assert report.renders == []
    assert report.render_error is not None and "offscreen window" in report.render_error


def test_randomize_xml_uses_single_compile_and_is_deterministic() -> None:
    require_mujoco()
    xml = _table_and_mug_xml()
    v1, stats1 = randomize_xml(
        xml,
        count=4,
        seed=123,
        xy_jitter_m=0.12,
        yaw_jitter_deg=45.0,
        mass_scale_range=(0.8, 1.2),
        friction_scale_range=(0.7, 1.3),
    )
    v2, _ = randomize_xml(
        xml,
        count=4,
        seed=123,
        xy_jitter_m=0.12,
        yaw_jitter_deg=45.0,
        mass_scale_range=(0.8, 1.2),
        friction_scale_range=(0.7, 1.3),
    )
    assert len(v1) == 4
    assert stats1["native_compiles"] == 1
    assert stats1["patched_checks"] >= 4
    assert stats1["randomized_bodies"] == ["mug_1"]
    assert [v.xml_sha256 for v in v1] == [v.xml_sha256 for v in v2]
    assert len({v.xml_sha256 for v in v1}) == 4
    assert all(v.max_penetration_m <= 0.01 for v in v1)


def test_randomize_xml_strips_conflicting_euler_and_keeps_tabletop_bounds() -> None:
    euler_table_xml = """<mujoco model="euler_rand">
      <compiler angle="degree"/>
      <worldbody>
        <geom type="plane" pos="0 0 0" size="3 3 0.05"/>
        <body name="small_table" pos="0 0 0.375" euler="0 0 35">
          <geom type="box" size="0.18 0.14 0.375"/>
        </body>
        <body name="edge_cup" pos="0.08 0.05 0.802" euler="0 0 35">
          <freejoint/>
          <geom type="cylinder" size="0.035 0.05" mass="0.25"/>
        </body>
      </worldbody>
    </mujoco>"""
    variants, _ = randomize_xml(
        euler_table_xml,
        count=6,
        seed=7,
        xy_jitter_m=0.18,  # Larger than table half-width so unconstrained jitter would fall off!
        yaw_jitter_deg=30.0,
        max_attempts=64,
    )
    assert len(variants) == 6
    for v in variants:
        # Must not contain both euler= and quat= on edge_cup
        assert 'name="edge_cup"' in v.xml
        cup_line = next(line for line in v.xml.splitlines() if 'name="edge_cup"' in line)
        assert "euler=" not in cup_line and "quat=" in cup_line
        rep = verify_mujoco_xml(v.xml, settle_steps=80, render=False)
        if rep.error is None:  # When MuJoCo is installed in the test environment
            assert rep.compiled is True
            assert rep.settled_stable is True
            assert rep.fallen_bodies == []


def test_randomize_xml_crowded_12_items_gibbs_and_eccentric_offset() -> None:
    from scene_factory.spatial import analyze_xml_spatial
    from scene_factory.spatial.geometry import geom_contains_xy

    # 0.42m x 0.30m walled tray with 12 packed items + an eccentric-offset cup on a rotated side table.
    items_xml = []
    grid_pts = [
        (-0.15, -0.095, "cylinder", "0.042 0.04"),
        (-0.05, -0.095, "cylinder", "0.036 0.045"),
        (0.05, -0.095, "box", "0.034 0.032 0.035"),
        (0.15, -0.095, "cylinder", "0.032 0.05"),
        (-0.15, 0.0, "cylinder", "0.030 0.04"),
        (-0.05, 0.0, "box", "0.034 0.032 0.035"),
        (0.05, 0.0, "cylinder", "0.030 0.04"),
        (0.15, 0.0, "box", "0.034 0.032 0.035"),
        (-0.15, 0.095, "cylinder", "0.042 0.04"),
        (-0.05, 0.095, "cylinder", "0.036 0.045"),
        (0.05, 0.095, "cylinder", "0.030 0.04"),
        (0.15, 0.095, "cylinder", "0.032 0.05"),
    ]
    for idx, (x, y, gtype, gsize) in enumerate(grid_pts):
        hz = float(gsize.split()[-1])
        items_xml.append(
            f'<body name="item_{idx:02d}" pos="{x:.4f} {y:.4f} {0.76 + hz + 0.001:.4f}">'
            f'<freejoint/><geom type="{gtype}" size="{gsize}" mass="0.2"/></body>'
        )
    crowded_xml = f"""<mujoco model="crowded_tray_12">
      <compiler angle="degree"/>
      <worldbody>
        <geom type="plane" pos="0 0 0" size="3 3 0.05"/>
        <body name="tray_table" pos="0 0 0.375">
          <geom name="table_top" type="box" size="0.35 0.28 0.375"/>
          <geom name="tray_base" type="box" pos="0 0 0.380" size="0.22 0.16 0.005"/>
          <geom name="wall_n" type="box" pos="0 0.155 0.405" size="0.22 0.005 0.025"/>
          <geom name="wall_s" type="box" pos="0 -0.155 0.405" size="0.22 0.005 0.025"/>
          <geom name="wall_e" type="box" pos="0.215 0 0.405" size="0.005 0.15 0.025"/>
          <geom name="wall_w" type="box" pos="-0.215 0 0.405" size="0.005 0.15 0.025"/>
        </body>
        <body name="side_rot_table" pos="0.85 0 0.375" euler="0 0 32">
          <geom name="side_top" type="box" size="0.16 0.12 0.375"/>
        </body>
        <body name="eccentric_cup" pos="0.85 0 0.75" euler="0 0 32">
          <freejoint/>
          <geom type="cylinder" pos="0.10 0.05 0.041" size="0.03 0.04" mass="0.2"/>
        </body>
        {"".join(items_xml)}
      </worldbody>
    </mujoco>"""

    variants, stats = randomize_xml(
        crowded_xml,
        count=5,
        seed=42,
        xy_jitter_m=0.05,
        yaw_jitter_deg=40.0,
        penetration_tol_m=0.002,
        max_attempts=24,
    )
    assert len(variants) == 5
    assert stats["valid_count"] == 5
    assert len({v.xml_sha256 for v in variants}) == 5
    for v in variants:
        assert v.valid is True
        assert v.max_penetration_m <= 0.002
        sp = analyze_xml_spatial(v.xml, collision_tol_m=0.005)
        assert sp.colliding_pairs == []
        assert sp.floating_bodies == []
        side_og = sp.bodies["side_rot_table"].geoms[0]
        cup_c = sp.bodies["eccentric_cup"].world_center
        inside, _ = geom_contains_xy(side_og, cup_c[0], cup_c[1], pad_m=0.001)
        assert inside is True


def test_mujoco_version_guard_and_unified_spatial_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    from scene_factory.core import verifier as verifier_mod
    from scene_factory.spatial import analyze_xml_spatial

    sample_xml = """<mujoco><worldbody>
      <geom type="plane" pos="0 0 0" size="2 2 0.05"/>
      <body name="b1" pos="0 0 0.05"><freejoint/><geom type="box" size="0.04 0.04 0.05"/></body>
      <body name="b2" pos="0.2 0 0.05"><freejoint/><geom type="box" size="0.04 0.04 0.05"/></body>
    </worldbody></mujoco>"""

    assert verifier_mod._mujoco_version_tuple("3.3.7") == (3, 3)
    assert verifier_mod._mujoco_version_tuple("3.3.0rc1") == (3, 3)
    assert verifier_mod._mujoco_version_tuple("3.2.7") == (3, 2)
    assert verifier_mod._mujoco_version_tuple("invalid") is None

    # 1) Old mujoco (<3.3) is rejected cleanly by is_mujoco_available() and skipped by spatial crosscheck
    old_mj = types.SimpleNamespace(__version__="3.2.7")
    real_import = verifier_mod.importlib.import_module
    mj_calls = 0

    def _fake_old_import(name: str, package: str | None = None):
        nonlocal mj_calls
        if name == "mujoco":
            mj_calls += 1
            return old_mj
        if name == "numpy":
            return types.SimpleNamespace()
        return real_import(name, package)

    monkeypatch.setattr(verifier_mod, "_MUJOCO_AVAILABLE_CACHE", None)
    monkeypatch.setattr(verifier_mod, "_MUJOCO_IMPORT_ERROR", "")
    monkeypatch.setattr(verifier_mod.importlib, "import_module", _fake_old_import)

    assert verifier_mod.is_mujoco_available() is False
    assert "mujoco>=3.3" in verifier_mod._MUJOCO_IMPORT_ERROR
    assert "3.2.7" in verifier_mod._MUJOCO_IMPORT_ERROR
    assert mj_calls == 1

    rep = verify_mujoco_xml(sample_xml, render=False)
    assert rep.compiled is False
    assert rep.error and "mujoco>=3.3" in rep.error

    sp = analyze_xml_spatial(sample_xml, crosscheck_mujoco=True)
    assert sp.mujoco_crosschecked is False
    # Cached False must prevent any secondary mujoco import attempts in spatial/geometry.py
    assert mj_calls == 1

    # 2) Native DLL load error (e.g. WinError 1114) probes only once across both verifier & spatial
    dll_calls = 0

    def _fake_dll_crash(name: str, package: str | None = None):
        nonlocal dll_calls
        if name == "mujoco":
            dll_calls += 1
            raise OSError("WinError 1114: DLL initialization routine failed")
        return real_import(name, package)

    monkeypatch.setattr(verifier_mod, "_MUJOCO_AVAILABLE_CACHE", None)
    monkeypatch.setattr(verifier_mod, "_MUJOCO_IMPORT_ERROR", "")
    monkeypatch.setattr(verifier_mod.importlib, "import_module", _fake_dll_crash)

    assert verifier_mod.is_mujoco_available() is False
    assert dll_calls == 1
    analyze_xml_spatial(sample_xml, crosscheck_mujoco=True)
    assert dll_calls == 1


def test_roadmap_physics_boundary_regressions() -> None:
    require_mujoco()
    from scene_factory.core.tools import SceneToolbox

    # 1) Mid-air sphere with 0-step preview must be rejected
    air_sphere_xml = """<mujoco><worldbody>
      <geom type="plane" size="2 2 0.05"/>
      <body name="ball" pos="0 0 0.35"><freejoint/><geom type="sphere" size="0.04" mass="0.1"/></body>
    </worldbody></mujoco>"""
    r_zero = verify_mujoco_xml(air_sphere_xml, settle_steps=0, render=False)
    assert r_zero.compiled is True
    assert r_zero.settled_stable is False
    assert r_zero.training_eligible is False
    assert "preview_only" in r_zero.failure_reasons
    assert r_zero.score < 0.8

    # 2) All-static cup & saucer (0 free bodies) must be rejected by default
    static_cup_saucer_xml = """<mujoco><worldbody>
      <geom type="plane" size="2 2 0.05"/>
      <body name="table" pos="0 0 0.35"><geom type="box" size="0.4 0.4 0.35"/></body>
      <body name="saucer" pos="0 0 0.71"><geom type="cylinder" size="0.08 0.01"/></body>
      <body name="cup" pos="0 0 0.77"><geom type="cylinder" size="0.04 0.05"/></body>
    </worldbody></mujoco>"""
    r_static = verify_mujoco_xml(static_cup_saucer_xml, settle_steps=150, render=False)
    assert r_static.compiled is True
    assert r_static.settled_stable is False
    assert r_static.training_eligible is False
    assert any("no_free_bodies" in f for f in r_static.failure_reasons)
    assert r_static.score < 0.8

    # 3) Single unrelated movable decoy while required cup/saucer are frozen must be rejected
    decoy_xml = static_cup_saucer_xml.replace(
        "</worldbody>",
        '<body name="decoy_marble" pos="0.25 0.25 0.721"><freejoint/><geom type="sphere" size="0.02" mass="0.03"/></body></worldbody>',
    )
    r_decoy = verify_mujoco_xml(
        decoy_xml,
        settle_steps=150,
        render=False,
        required_dynamic=("cup", "saucer"),
    )
    assert r_decoy.compiled is True
    assert r_decoy.settled_stable is False
    assert r_decoy.training_eligible is False
    assert "missing_free_body: cup" in r_decoy.failure_reasons
    assert "missing_free_body: saucer" in r_decoy.failure_reasons
    assert r_decoy.score < 0.8

    # 4) Deep concave bowl with contained food settles cleanly with full score 1.0
    tb = SceneToolbox()
    ins, _ = tb.execute(
        "insert_asset",
        {
            "settle": True,
            "items": [
                {"asset_id": "shape:box:0.8x0.8x0.05", "name": "table", "pos": [0, 0, 0.4], "dynamic": False},
                {"asset_id": "kd_bowl_01", "name": "bowl", "support": "table"},
                {
                    "asset_id": "shape:ellipsoid:0.08x0.075x0.055",
                    "name": "dessert",
                    "support": "bowl",
                    "relation": "inside",
                },
            ],
        },
    )
    assert ins["ok"] is True
    r_bowl = verify_mujoco_xml(
        tb.workspace.xml,
        settle_steps=180,
        render=False,
        **tb.workspace.physics_contract(),
    )
    assert r_bowl.compiled is True
    assert r_bowl.settled_stable is True
    assert r_bowl.training_eligible is True
    assert r_bowl.score == 1.0
    assert ("dessert", "bowl") in r_bowl.support_pairs

    # 5) Explicit static task (allow_static=True) passes stability but is never training_eligible
    r_allow_static = verify_mujoco_xml(
        static_cup_saucer_xml,
        settle_steps=150,
        render=False,
        allow_static=True,
    )
    assert r_allow_static.compiled is True
    assert r_allow_static.settled_stable is True
    assert r_allow_static.failure_reasons == []
    assert r_allow_static.training_eligible is False


def test_verify_lift_separation_cup_saucer_and_dual_bowls() -> None:
    require_mujoco()
    from scene_factory.core.tools import SceneToolbox
    from scene_factory.core.verifier import verify_lift_separation

    # A) Valid cup + coffee inside saucer: lifting mug leaves saucer in place and carries coffee
    tb_cup = SceneToolbox()
    res_cup, _ = tb_cup.execute(
        "insert_asset",
        {
            "settle": True,
            "items": [
                {"asset_id": "shape:box:1.0x1.0x0.06", "name": "table", "pos": [0, 0, 0.7], "dynamic": False},
                {"asset_id": "kd_plate_01", "name": "saucer", "scale": 0.66, "support": "table"},
                {"asset_id": "kd_mug_01", "name": "mug", "relation": "inside", "support": "saucer"},
                {
                    "asset_id": "shape:cylinder:0.065x0.065x0.08",
                    "name": "coffee",
                    "relation": "inside",
                    "mass_kg": 0.14,
                    "support": "mug",
                },
            ],
        },
    )
    assert res_cup["ok"] is True
    lift_ok = verify_lift_separation(
        tb_cup.workspace.xml,
        "mug",
        stationary_bodies=("saucer",),
        carried_bodies=("coffee",),
        lift_height_m=0.12,
        steps=120,
    )
    assert lift_ok["passed"] is True, lift_ok
    assert lift_ok["lifted_dz_m"] >= 0.7 * 0.12
    assert lift_ok["stationary_displacements_m"]["saucer"] < 0.02
    assert lift_ok["carried_dz_m"]["coffee"] >= 0.5 * 0.12
    assert lift_ok["failures"] == []

    # B) Hooked / interpenetrating cup & saucer must fail separation check
    hooked_xml = """<mujoco><worldbody>
      <geom type="plane" size="2 2 0.05"/>
      <body name="saucer" pos="0 0 0.03">
        <freejoint/>
        <geom name="saucer_base" type="cylinder" pos="0 0 -0.015" size="0.09 0.008" mass="0.12"/>
        <geom name="saucer_lip_n" type="box" pos="0 0.055 0.025" size="0.04 0.015 0.006" mass="0.03"/>
        <geom name="saucer_lip_s" type="box" pos="0 -0.055 0.025" size="0.04 0.015 0.006" mass="0.03"/>
      </body>
      <body name="mug" pos="0 0 0.045">
        <freejoint/>
        <geom name="mug_body" type="cylinder" pos="0 0 0.03" size="0.035 0.04" mass="0.22"/>
        <geom name="mug_flange" type="box" pos="0 0 -0.005" size="0.03 0.065 0.006" mass="0.04"/>
      </body>
    </worldbody></mujoco>"""
    lift_hooked = verify_lift_separation(
        hooked_xml,
        "mug",
        stationary_bodies=("saucer",),
        lift_height_m=0.12,
        steps=120,
    )
    assert lift_hooked["passed"] is False
    assert lift_hooked["failures"]

    # C) Dual bowls on tray: lifting bowl_0 carries icecream while bowl_1 & tray stay stationary
    tb_bowls = SceneToolbox()
    res_bowls, _ = tb_bowls.execute(
        "insert_asset",
        {
            "settle": True,
            "items": [
                {"asset_id": "shape:box:1.2x1.0x0.06", "name": "table", "pos": [0, 0, 0.7], "dynamic": False},
                {"asset_id": "shape:box:0.58x0.295x0.016", "name": "tray", "mass_kg": 0.75, "support": "table"},
                {
                    "asset_id": "kd_bowl_01",
                    "name": "bowl_0",
                    "scale": 0.90,
                    "support": "tray",
                    "surface_xy": [-0.14, 0.0],
                },
                {
                    "asset_id": "kd_bowl_01",
                    "name": "bowl_1",
                    "scale": 1.02,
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
            ],
        },
    )
    assert res_bowls["ok"] is True
    lift_bowl = verify_lift_separation(
        tb_bowls.workspace.xml,
        "bowl_0",
        stationary_bodies=("bowl_1", "tray"),
        carried_bodies=("icecream",),
        lift_height_m=0.12,
        steps=120,
    )
    assert lift_bowl["passed"] is True, lift_bowl
    assert lift_bowl["lifted_dz_m"] >= 0.7 * 0.12
    assert lift_bowl["carried_dz_m"]["icecream"] >= 0.5 * 0.12
    assert lift_bowl["stationary_displacements_m"]["bowl_1"] < 0.02
    assert lift_bowl["stationary_displacements_m"]["tray"] < 0.02

