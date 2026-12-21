"""Tests for pure-XML SE(3)+OBB collision analysis, 4-level S-Space benchmark v2, and readout math."""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path

import pytest

from conftest import require_mujoco
from scene_factory.cli import main as cli_main
from scene_factory.cordis import CordisContext, PluginMeta
from scene_factory.cordis.plugins.spatial_check import plugin as spatial_check_plugin
from scene_factory.spatial import (
    ALL_BENCHMARK_LEVELS,
    BENCHMARK_SCHEMA_VERSION,
    analyze_xml_spatial,
    build_compact_xml,
    cross_modal_subspace_alignment,
    evaluate_collision_methods,
    fit_spatial_box_probe,
    generate_xml_spatial_benchmark,
    predict_box_collision,
    steering_delta_for_separation,
)


def test_nested_se3_transforms_and_rotated_obb_collision() -> None:
    # Parent rotated 90 deg around Z at (1, 0, 0); child local pos=(0, 0.5, 0.2) -> world (0.5, 0, 0.2).
    xml = """<mujoco model="nested_rot">
      <compiler angle="degree"/>
      <worldbody>
        <geom type="plane" pos="0 0 0" size="3 3 0.05"/>
        <body name="parent_frame" pos="1 0 0" euler="0 0 90">
          <body name="child_box" pos="0 0.5 0.2">
            <joint name="child_slide_z" type="slide" axis="0 0 1"/>
            <geom type="box" size="0.1 0.1 0.1" mass="0.5"/>
          </body>
        </body>
        <body name="sibling_box" pos="0.62 0 0.2">
          <freejoint/>
          <geom type="box" size="0.1 0.1 0.1" mass="0.5"/>
        </body>
      </worldbody>
    </mujoco>"""
    analysis = analyze_xml_spatial(xml, crosscheck_mujoco=True)
    child = analysis.bodies["child_box"]
    assert child.depth == 1 and child.parent == "parent_frame"
    assert child.world_pos == pytest.approx((0.5, 0.0, 0.2), abs=1e-5)

    # Distance between centers is 0.12m, sum of half-extents is 0.20m -> 0.08m SAT penetration
    # (MuJoCo's symmetric box-box cleavage contact reports half-depth -0.04m per contact point).
    assert len(analysis.colliding_pairs) == 1
    pair = analysis.colliding_pairs[0]
    assert {pair.body_a, pair.body_b} == {"child_box", "sibling_box"}
    assert pair.penetration_m == pytest.approx(0.08, abs=1e-4)
    if analysis.mujoco_crosschecked and pair.mujoco_signed_distance_m is not None:
        assert pair.mujoco_signed_distance_m == pytest.approx(-0.04, abs=2e-3)


def test_generate_three_level_benchmark_with_exact_spans(tmp_path: Path) -> None:
    require_mujoco()
    out_dir = tmp_path / "xml_spatial_bench"
    manifest = generate_xml_spatial_benchmark(
        out_dir,
        per_level=3,
        seed=101,
        render_images=False,
        crosscheck_mujoco=True,
    )
    assert (
        manifest["schema_version"]
        == BENCHMARK_SCHEMA_VERSION
        == "scene_factory.xml_spatial_benchmark.v2"
    )
    assert manifest["total_samples"] == 3 * 3 * 3  # default 3 levels x 3 groups x 3 variants
    rows = [
        json.loads(line)
        for line in (out_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 27

    pair_prompt_keys = (
        "horizontal",
        "vertical",
        "vertical_world",
        "vertical_cam",
        "distance",
        "collision",
        "world_coords",
        "sspace_coords",
        "signed_distance",
    )
    for row in rows:
        # Verify S-Space token alignment spans match exact substrings inside prompts & XML!
        q, r = row["query_object"], row["reference_object"]
        for key in pair_prompt_keys:
            p = row["prompts"][key]
            qs, qe = p["query_span"]
            rs, re = p["reference_span"]
            assert p["text"][qs:qe] == q
            assert p["text"][rs:re] == r
        sup = row["prompts"]["support"]
        assert sup["text"][sup["query_span"][0] : sup["query_span"][1]] == q
        for name in (q, r):
            s, e = row["xml_name_spans"][name]
            assert row["xml"][s:e] == name
            cs, ce = row["compact_xml_name_spans"][name]
            assert row["compact_xml"][cs:ce] == name

        # Minimal-pair labels match constructed physical intent!
        if row["variant_kind"] == "colliding":
            assert row["ground_truth"]["collision_label"] == "colliding"
            assert row["ground_truth"]["pair"]["penetration_m"] > 0.005
        elif row["variant_kind"] == "floating":
            assert row["ground_truth"]["support_label"] == "floating"
        elif row["variant_kind"] == "valid":
            assert row["ground_truth"]["collision_label"] == "separated"
            assert row["ground_truth"]["support_label"] == "supported"
            assert row["ground_truth"]["assembly_valid"] is True

        # Level 2 nested_peg must actually live at nesting depth >= 2!
        if row["level"] == "level2_nested":
            assert row["ground_truth"]["query_body"]["depth"] >= 2


def test_benchmark_v2_compact_xml_vertical_disambiguation_and_near_tie_masks(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "bench_v2_no_mj"
    manifest = generate_xml_spatial_benchmark(
        out_dir,
        per_level=6,
        seed=42,
        near_tie_tol_m=0.02,
        include_compact_xml=True,
        render_images=False,
        crosscheck_mujoco=False,
    )
    assert manifest["near_tie_tol_m"] == pytest.approx(0.02)
    assert manifest["include_compact_xml"] is True
    summary = manifest["axis_label_summary"]["overall"]
    assert summary["total"] == 54
    assert summary["vertical_frame_flipped_count"] >= 1
    for ax in ("horizontal", "vertical", "vertical_cam", "vertical_world", "distance"):
        raw_sum = sum(summary["raw_axis_counts"][ax].values())
        den_sum = sum(summary["denoised_axis_counts"][ax].values())
        assert raw_sum == 54
        assert den_sum <= raw_sum

    rows = [
        json.loads(line)
        for line in (out_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    saw_vertical_flip = False
    saw_near_tie_masked = False
    for row in rows:
        gt = row["ground_truth"]
        q, r = row["query_object"], row["reference_object"]
        ax_lbl = gt["axis_labels"]
        assert ax_lbl["vertical"] == ax_lbl["vertical_cam"]
        assert gt["vertical_frame_flipped"] is (ax_lbl["vertical_world"] != ax_lbl["vertical_cam"])
        if gt["vertical_frame_flipped"]:
            saw_vertical_flip = True

        deltas = gt["axis_deltas_m"]
        nt = gt["non_trivial_axes"]
        for ax in ("horizontal", "vertical", "vertical_cam", "vertical_world", "distance"):
            assert nt[ax] is (abs(deltas[ax]) >= 0.02 - 1e-9)
            if not nt[ax]:
                saw_near_tie_masked = True

        ct = gt["continuous_targets"]
        assert ct["query_world_center_m"] == gt["query_body"]["world_center_m"]
        assert ct["reference_world_center_m"] == gt["reference_body"]["world_center_m"]
        assert ct["signed_distance_m"] == gt["pair"]["signed_distance_m"]

        # Verify Level 3 compact_xml shrinks >80KB raw XML below 4500 chars with exact analytical parity!
        cxml = row["compact_xml"]
        assert isinstance(cxml, str) and cxml == build_compact_xml(row["xml"])
        if row["level"] == "level3_rotated_multipart":
            assert len(row["xml"]) > 50_000
            assert len(cxml) < 4_500

        ana_orig = analyze_xml_spatial(row["xml"], crosscheck_mujoco=False)
        ana_comp = analyze_xml_spatial(cxml, crosscheck_mujoco=False)
        assert ana_comp.assembly_valid is ana_orig.assembly_valid
        assert len(ana_comp.floating_bodies) == len(ana_orig.floating_bodies)
        for bname in (q, r):
            assert ana_comp.bodies[bname].world_pos == pytest.approx(
                ana_orig.bodies[bname].world_pos, abs=1e-4
            )
            assert ana_comp.bodies[bname].world_center == pytest.approx(
                ana_orig.bodies[bname].world_center, abs=2e-4
            )
        p_orig = next(p for p in ana_orig.pairs if {p.body_a, p.body_b} == {q, r})
        p_comp = next(p for p in ana_comp.pairs if {p.body_a, p.body_b} == {q, r})
        assert p_comp.status == p_orig.status
        assert p_comp.signed_distance_m == pytest.approx(p_orig.signed_distance_m, abs=5e-4)

    assert saw_vertical_flip, (
        "expected at least one sample where world +Z and cam_front vertical flip"
    )
    assert saw_near_tie_masked, "expected <2cm near-tie samples to be flagged in non_trivial_axes"

    # Also verify disabling include_compact_xml omits compact payload cleanly
    out_no_comp = tmp_path / "bench_no_comp"
    m_nc = generate_xml_spatial_benchmark(
        out_no_comp, per_level=1, include_compact_xml=False, crosscheck_mujoco=False
    )
    assert m_nc["include_compact_xml"] is False
    row_nc = json.loads((out_no_comp / "samples.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row_nc["compact_xml"] is None and row_nc["compact_xml_name_spans"] == {}


def test_level4_multiscale_concave_generation_and_mujoco_crosscheck(tmp_path: Path) -> None:
    require_mujoco()
    mujoco = importlib.import_module("mujoco")
    out_dir = tmp_path / "bench_all_4_levels"
    manifest = generate_xml_spatial_benchmark(
        out_dir,
        per_level=6,
        seed=77,
        levels=ALL_BENCHMARK_LEVELS,
        near_tie_tol_m=0.02,
        include_compact_xml=True,
        crosscheck_mujoco=True,
    )
    assert tuple(manifest["levels"]) == ALL_BENCHMARK_LEVELS
    assert manifest["total_samples"] == 4 * 6 * 3  # 72 samples across all 4 levels
    l4_summary = manifest["summary_by_level"]["level4_multiscale_concave"]
    assert l4_summary == {"total": 18, "colliding": 6, "floating": 6, "valid": 6}

    rows = [
        json.loads(line)
        for line in (out_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    l4_rows = [r for r in rows if r["level"] == "level4_multiscale_concave"]
    assert len(l4_rows) == 18

    seen_regimes: set[str] = set()
    for row in l4_rows:
        gt = row["ground_truth"]
        seen_regimes.add(gt["sub_regime"])
        assert gt["mujoco_crosschecked"] is True
        assert len(row["compact_xml"]) < 4_500

        # Compile both full XML and compact_xml in MuJoCo 3.3+ and verify exact geom distance sign!
        model = mujoco.MjModel.from_xml_string(row["xml"])
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        mujoco.MjModel.from_xml_string(row["compact_xml"])

        bid_q = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, row["query_object"])
        bid_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, row["reference_object"])
        geoms_q = [
            g
            for g in range(int(model.ngeom))
            if int(model.geom_bodyid[g]) == bid_q
            and (int(model.geom_contype[g]) | int(model.geom_conaffinity[g]))
        ]
        geoms_r = [
            g
            for g in range(int(model.ngeom))
            if int(model.geom_bodyid[g]) == bid_r
            and (int(model.geom_contype[g]) | int(model.geom_conaffinity[g]))
        ]
        min_gd = min(
            float(mujoco.mj_geomDistance(model, data, gq, gr, 5.0, None))
            for gq in geoms_q
            for gr in geoms_r
        )
        if row["variant_kind"] == "colliding":
            assert gt["collision_label"] == "colliding"
            assert min_gd < -0.003
        elif row["variant_kind"] == "valid":
            assert gt["collision_label"] == "separated"
            assert gt["support_label"] == "supported"
            assert gt["assembly_valid"] is True
            assert min_gd >= -0.003
        elif row["variant_kind"] == "floating":
            assert gt["collision_label"] == "separated"
            assert gt["support_label"] == "floating"
            assert min_gd >= -0.003

    assert {
        "multiscale_boxes",
        "rotated_capsules",
        "concave_vessel:kd_bowl_01",
        "concave_vessel:mug_001",
    }.issubset(seen_regimes)


def test_sspace_inner_programming_box_collision_and_steering() -> None:
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(7)
    d_model = 64
    # Construct synthetic linear 6D workspace inside a 64-D activation space (like S-Space).
    q_mat, _ = np.linalg.qr(rng.normal(size=(d_model, 6)))  # [64, 6] orthonormal
    axes_3d = q_mat[:, :3].T  # [3, 64]

    def sample_pairs(n: int):
        ca = rng.uniform(-1.0, 1.0, size=(n, 3))
        ea = rng.uniform(0.05, 0.20, size=(n, 3))
        eb = rng.uniform(0.05, 0.20, size=(n, 3))
        # Half colliding, half separated with varied sizes (so center-distance alone cannot classify!).
        colliding = np.arange(n) % 2 == 0
        cb = np.empty_like(ca)
        for i in range(n):
            if colliding[i]:
                cb[i] = ca[i] + rng.uniform(-0.7, 0.7, size=3) * (ea[i] + eb[i])
            else:
                cb[i] = ca[i] + np.array([ea[i, 0] + eb[i, 0] + rng.uniform(0.05, 0.35), 0.0, 0.0])
        noise_a = rng.normal(scale=0.005, size=(n, d_model))
        noise_b = rng.normal(scale=0.005, size=(n, d_model))
        ha = np.concatenate([ca, ea], axis=-1) @ q_mat.T + noise_a
        hb = np.concatenate([cb, eb], axis=-1) @ q_mat.T + noise_b
        return ha, hb, ca, ea, cb, eb, colliding

    tr = sample_pairs(300)
    ev = sample_pairs(120)
    metrics = evaluate_collision_methods(*tr, *ev, ridge_lambda=1e-4)
    # Explicit 6D S-Space box inner-programming recovers exact box collision even across varied sizes!
    assert metrics["explicit_6d_box_accuracy"] >= 0.98
    assert metrics["center_mae_m"] < 0.01
    assert metrics["extent_mae_m"] < 0.01

    # Verify cross-modal Procrustes alignment detects rotated identical 3D subspace!
    rot3 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    rotated_xml_axes = rot3 @ axes_3d
    align = cross_modal_subspace_alignment(axes_3d, rotated_xml_axes)
    assert align["subspace_overlap_r2"] == pytest.approx(1.0, abs=1e-5)
    assert all(angle < 0.1 for angle in align["principal_angles_deg"])

    # Verify right-inverse steering moves predicted 3D coordinate by exact Delta_p!
    probe = fit_spatial_box_probe(
        np.concatenate([tr[0], tr[1]]),
        np.concatenate([tr[2], tr[4]]),
        np.concatenate([tr[3], tr[5]]),
        ridge_lambda=1e-4,
    )
    h0 = tr[0][0]
    delta_p = np.array([0.15, -0.05, 0.08])
    dh = steering_delta_for_separation(axes_3d, delta_p)
    assert axes_3d @ dh == pytest.approx(delta_p, abs=1e-6)
    pred0, _ = probe.predict(h0)
    pred1, _ = probe.predict(h0 + dh)
    assert math.dist((pred1 - pred0).tolist(), delta_p.tolist()) < 0.02
    assert predict_box_collision(h0, tr[1][0], probe)["signed_distance_m"].ndim == 0


def test_cordis_spatial_hint_plugin_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    colliding_xml = """<mujoco><worldbody>
      <geom type="plane" pos="0 0 0" size="2 2 0.05"/>
      <body name="a" pos="0 0 0.1"><freejoint/><geom type="box" size="0.1 0.1 0.1"/></body>
      <body name="b" pos="0.12 0 0.1"><freejoint/><geom type="box" size="0.1 0.1 0.1"/></body>
    </worldbody></mujoco>"""

    ctx = CordisContext()
    ctx.mount(
        spatial_check_plugin,
        PluginMeta(name="xml_spatial_hint", kind="tool_hook", purpose="test"),
        {"collision_tol_m": 0.004},
    )
    out = ctx.run_after_tool("write_xml", {"xml": colliding_xml}, {"ok": True}, {})
    assert any("analytical collision: a <-> b" in h for h in out.get("advisory_hints", []))
    ctx.unmount("xml_spatial_hint")
    assert ctx.run_after_tool("write_xml", {"xml": colliding_xml}, {"ok": True}, {}) == {"ok": True}

    xml_path = tmp_path / "collide.xml"
    xml_path.write_text(colliding_xml, encoding="utf-8")
    assert cli_main(["spatial-check", str(xml_path)]) == 2
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["assembly_valid"] is False and len(parsed["colliding_pairs"]) == 1


def test_oriented_fromto_exact_cylinder_sphere_and_camera_euler() -> None:
    # 1) Diagonal fromto strut + two diagonally placed cylinders + sphere pair + custom euler camera at +Y
    xml = """<mujoco model="precision_geom">
      <compiler angle="degree"/>
      <worldbody>
        <geom name="floor" type="plane" pos="0 0 0" size="3 3 0.05"/>
        <camera name="cam_front" pos="0 2.6 1.4" euler="-65 0 180"/>
        <body name="diagonal_strut">
          <geom name="rod" type="capsule" fromto="0 0 0.05 0.45 0.45 0.65" size="0.015"/>
        </body>
        <body name="under_strut_box" pos="0.34 0.06 0.061">
          <freejoint/>
          <geom type="box" size="0.05 0.05 0.06" mass="0.2"/>
        </body>
        <body name="cyl_a" pos="-0.30 0.00 0.051">
          <freejoint/>
          <geom type="cylinder" size="0.055 0.05" mass="0.2"/>
        </body>
        <body name="cyl_b" pos="-0.215 0.085 0.051">
          <freejoint/>
          <geom type="cylinder" size="0.055 0.05" mass="0.2"/>
        </body>
        <body name="sph_a" pos="-0.30 -0.30 0.061">
          <freejoint/>
          <geom type="sphere" size="0.06" mass="0.15"/>
        </body>
        <body name="sph_b" pos="-0.21 -0.21 0.061">
          <freejoint/>
          <geom type="sphere" size="0.06" mass="0.15"/>
        </body>
      </worldbody>
    </mujoco>"""
    analysis = analyze_xml_spatial(xml)
    assert analysis.colliding_pairs == []
    assert analysis.floating_bodies == []
    assert analysis.assembly_valid is True

    # Camera is at +Y looking toward -Y (euler="-65 0 180"):
    # +X in world is LEFT of this camera (negative horizontal), and larger +Y is CLOSER (larger distance).
    coords = analysis.camera_sspace_coords
    assert coords["under_strut_box"]["horizontal"] < coords["cyl_a"]["horizontal"]
    assert coords["cyl_b"]["distance"] > coords["sph_a"]["distance"]
