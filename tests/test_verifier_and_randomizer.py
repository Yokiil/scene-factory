"""Integration tests for real MuJoCo verification, offscreen PNG rendering, and XML randomization."""

from __future__ import annotations

from pathlib import Path

import pytest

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
    pytest.importorskip("mujoco")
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
    mujoco = pytest.importorskip("mujoco")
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
    pytest.importorskip("mujoco")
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
