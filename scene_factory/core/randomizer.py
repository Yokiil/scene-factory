"""Fast deterministic layout and physics randomization directly over MuJoCo XML.

Compiles the base MjModel once and validates randomized candidates via in-place
pose/mass/friction patching (mj_setConst + mj_resetData + mj_forward) before
emitting standalone MuJoCo XML variants.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import math
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..spatial.geometry import (
    GeomOBB,
    Mat3,
    Vec3,
    _add,
    _element_rotation,
    _mat_mul,
    _mat_vec,
    _sub,
    analyze_xml_spatial,
    geom_contains_xy,
    geom_signed_distance,
    mat3_to_quat_wxyz,
)
from .mjcf import format_xml
from .verifier import is_mujoco_available


@dataclass(frozen=True)
class RandomizedVariant:
    index: int
    seed: int
    xml: str
    xml_sha256: str
    perturbations: dict[str, dict[str, Any]]
    max_penetration_m: float
    attempts_used: int
    valid: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


def _parse_floats(text: str, expected: int, default: tuple[float, ...]) -> list[float]:
    if not text:
        return list(default)
    values = [float(v) for v in text.split()]
    if len(values) != expected:
        raise ValueError(f"expected {expected} floats, got {len(values)}")
    return values


def _quat_mul_wxyz(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _fmt(values: Sequence[float]) -> str:
    return " ".join(f"{float(v):.9g}" for v in values)


def _yaw_rot_mat3(yaw_deg: float) -> Mat3:
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def _root_ancestor_name(name: str, parents: dict[str, str | None]) -> str:
    cur = name
    seen: set[str] = set()
    while cur in parents and parents[cur] is not None and cur not in seen:
        seen.add(cur)
        p = parents[cur]
        if p is None:
            break
        cur = p
    return cur


def randomize_xml(
    xml: str,
    *,
    count: int = 5,
    seed: int = 42,
    xy_jitter_m: float = 0.08,
    yaw_jitter_deg: float = 25.0,
    mass_scale_range: tuple[float, float] = (1.0, 1.0),
    friction_scale_range: tuple[float, float] = (1.0, 1.0),
    include_bodies: Sequence[str] | None = None,
    exclude_bodies: Sequence[str] | None = None,
    penetration_tol_m: float = 0.01,
    max_attempts: int = 32,
) -> tuple[list[RandomizedVariant], dict[str, Any]]:
    """Produce deterministic, collision-checked MuJoCo XML layout/physics variants.

    Uses a two-stage sampler:
    1. Fast joint perturbation path for sparse scenes (1 check per variant when accepted).
    2. Coordinate-wise annealed Gibbs fallback for high-density scenes (e.g. 10-15 items in a
       tight tray or divided organizer), avoiding the exponential rejection curse of simultaneous
       N-body uniform sampling and safely reverting any locked body rather than emitting collisions.
    """
    if count < 1 or count > 500:
        raise ValueError("count must be in [1, 500]")
    if xy_jitter_m < 0 or yaw_jitter_deg < 0:
        raise ValueError("jitter bounds must be non-negative")
    if mass_scale_range[0] <= 0 or mass_scale_range[0] > mass_scale_range[1]:
        raise ValueError("invalid mass_scale_range")
    if friction_scale_range[0] <= 0 or friction_scale_range[0] > friction_scale_range[1]:
        raise ValueError("invalid friction_scale_range")

    base_root = ET.fromstring(xml)
    compiler = base_root.find("compiler")
    angle_degrees = not (
        compiler is not None and compiler.attrib.get("angle", "degree").lower() == "radian"
    )
    eulerseq = compiler.attrib.get("eulerseq", "xyz") if compiler is not None else "xyz"
    world = base_root.find("worldbody")
    if world is None:
        raise ValueError("MuJoCo XML has no <worldbody>")

    floor_z = 0.0
    for g in world.findall("geom"):
        if g.attrib.get("type", "").lower() == "plane":
            floor_z = _parse_floats(g.attrib.get("pos", ""), 3, (0.0, 0.0, 0.0))[2]
            break

    base_spatial = analyze_xml_spatial(xml, collision_tol_m=penetration_tol_m)
    include_set = set(include_bodies) if include_bodies else None
    exclude_set = set(exclude_bodies) if exclude_bodies else set()

    targets: list[tuple[str, list[float], tuple[float, float, float, float]]] = []
    target_pos_map: dict[str, Vec3] = {}
    # For elevated objects resting on tables/shelves/trays: `(supporter_geom, center_offset_xy, pad_m)`
    support_constraints: dict[str, tuple[GeomOBB, tuple[float, float], float]] = {}

    for body in world.findall("body"):
        name = body.attrib.get("name", "")
        if not name or body.find("freejoint") is None:
            continue
        if include_set is not None and name not in include_set:
            continue
        if name in exclude_set:
            continue
        pos = _parse_floats(body.attrib.get("pos", ""), 3, (0.0, 0.0, 0.0))
        if "quat" in body.attrib:
            q_raw = _parse_floats(body.attrib.get("quat", ""), 4, (1.0, 0.0, 0.0, 0.0))
            norm = math.sqrt(sum(v * v for v in q_raw)) or 1.0
            quat = (q_raw[0] / norm, q_raw[1] / norm, q_raw[2] / norm, q_raw[3] / norm)
        else:
            quat = mat3_to_quat_wxyz(
                _element_rotation(body, angle_degrees=angle_degrees, eulerseq=eulerseq)
            )
        targets.append((name, pos, quat))
        target_pos_map[name] = (pos[0], pos[1], pos[2])

        bgeom = base_spatial.bodies.get(name)
        if bgeom is not None and bgeom.geoms and bgeom.aabb_min[2] > floor_z + 0.05:
            cx0, cy0, _ = bgeom.world_center
            bottom_z = bgeom.aabb_min[2]
            best_og: GeomOBB | None = None
            best_gap = 1e18
            for oname, obody in base_spatial.bodies.items():
                if oname == name or not obody.geoms:
                    continue
                for og in obody.geoms:
                    inside, top_z = geom_contains_xy(og, cx0, cy0, pad_m=0.015)
                    gap = bottom_z - top_z
                    if inside and -0.015 <= gap <= 0.04 and gap < best_gap:
                        best_gap = gap
                        best_og = og
            if best_og is not None:
                strict_inside, _ = geom_contains_xy(best_og, cx0, cy0, pad_m=-0.01)
                pad = -0.01 if strict_inside else 0.0
                support_constraints[name] = (best_og, (cx0 - pos[0], cy0 - pos[1]), pad)

    def _body_within_support(bname: str, new_pos: Sequence[float], dyaw_deg: float) -> bool:
        constraint = support_constraints.get(bname)
        if constraint is None:
            return True
        sup_og, (ox0, oy0), pad = constraint
        rad = math.radians(dyaw_deg)
        c_yaw, s_yaw = math.cos(rad), math.sin(rad)
        ox = c_yaw * ox0 - s_yaw * oy0
        oy = s_yaw * ox0 + c_yaw * oy0
        inside, _ = geom_contains_xy(sup_og, new_pos[0] + ox, new_pos[1] + oy, pad_m=pad)
        return inside

    mujoco = None
    model = None
    data = None
    base_arrays: dict[str, Any] = {}
    body_map: dict[str, tuple[int, int]] = {}
    if is_mujoco_available():
        try:
            mujoco = importlib.import_module("mujoco")
            model = mujoco.MjModel.from_xml_string(xml)
            data = mujoco.MjData(model)
            for arr in ("body_pos", "body_quat", "qpos0", "body_mass", "body_inertia", "geom_friction"):
                base_arrays[arr] = getattr(model, arr).copy()
            for name, _, _ in targets:
                bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))
                if bid >= 1:
                    jid = int(model.body_jntadr[bid])
                    qadr = int(model.jnt_qposadr[jid])
                    body_map[name] = (bid, qadr)
        except Exception:
            mujoco = None
            model = None

    # Precompute pure-Python analytical body hierarchy & active collision pairs for fast fallback.
    parent_map = {bname: b.parent for bname, b in base_spatial.bodies.items()}
    root_of_body = {
        bname: _root_ancestor_name(bname, parent_map) for bname in base_spatial.bodies
    }
    target_names = set(target_pos_map)
    non_empty_bodies = [bname for bname, b in base_spatial.bodies.items() if b.geoms]
    active_analytical_pairs: list[tuple[str, str]] = []
    for i, na in enumerate(non_empty_bodies):
        ra = root_of_body[na]
        for nb in non_empty_bodies[i + 1 :]:
            rb = root_of_body[nb]
            if ra == rb and not base_spatial.bodies[na].dynamic and not base_spatial.bodies[nb].dynamic:
                continue
            if ra in target_names or rb in target_names:
                active_analytical_pairs.append((na, nb))

    patched_checks = 0

    def _eval_penetration(pert: dict[str, dict[str, Any]]) -> float:
        nonlocal patched_checks
        patched_checks += 1
        if mujoco is not None and model is not None and data is not None:
            for arr, backup in base_arrays.items():
                getattr(model, arr)[:] = backup
            for name, info in pert.items():
                if name not in body_map:
                    continue
                bid, qadr = body_map[name]
                model.body_pos[bid] = info["pos"]
                model.body_quat[bid] = info["quat"]
                model.qpos0[qadr : qadr + 7] = [*info["pos"], *info["quat"]]
                model.body_mass[bid] = base_arrays["body_mass"][bid] * info["mass_scale"]
                model.body_inertia[bid] = base_arrays["body_inertia"][bid] * info["mass_scale"]
                gstart = int(model.body_geomadr[bid])
                gnum = int(model.body_geomnum[bid])
                for gid in range(gstart, gstart + gnum):
                    model.geom_friction[gid] = (
                        base_arrays["geom_friction"][gid] * info["friction_scale"]
                    )
            mujoco.mj_setConst(model, data)
            mujoco.mj_resetData(model, data)
            mujoco.mj_forward(model, data)
            worst = 0.0
            for ci in range(int(data.ncon)):
                d = float(data.contact[ci].dist)
                if d < 0.0 and -d > worst:
                    worst = -d
            return worst

        # Fast in-memory rigid-body transform of GeomOBBs (zero XML re-parsing per check).
        transformed_geoms: dict[str, tuple[GeomOBB, ...]] = {}
        root_rot_cache: dict[str, Mat3] = {}
        for bname in non_empty_bodies:
            rname = root_of_body[bname]
            base_geoms = base_spatial.bodies[bname].geoms
            if rname not in pert:
                transformed_geoms[bname] = base_geoms
                continue
            info = pert[rname]
            dyaw = float(info["delta_yaw_deg"])
            npos = (float(info["pos"][0]), float(info["pos"][1]), float(info["pos"][2]))
            pos0 = target_pos_map[rname]
            if dyaw == 0.0 and npos == pos0:
                transformed_geoms[bname] = base_geoms
                continue
            rz = root_rot_cache.get(rname)
            if rz is None:
                rz = _yaw_rot_mat3(dyaw)
                root_rot_cache[rname] = rz
            moved: list[GeomOBB] = []
            for g in base_geoms:
                rel = _sub(g.center, pos0)
                nc = _add(npos, _mat_vec(rz, rel))
                nr = _mat_mul(rz, g.rotation)
                moved.append(
                    GeomOBB(
                        name=g.name,
                        body_name=g.body_name,
                        geom_type=g.geom_type,
                        center=nc,
                        rotation=nr,
                        half_extents=g.half_extents,
                    )
                )
            transformed_geoms[bname] = tuple(moved)

        worst = 0.0
        for na, nb in active_analytical_pairs:
            for ga in transformed_geoms[na]:
                for gb in transformed_geoms[nb]:
                    sd, _ = geom_signed_distance(ga, gb)
                    if sd < 0.0 and -sd > worst:
                        worst = -sd
        return worst

    def _make_pert_entry(
        pos: Sequence[float],
        quat: tuple[float, float, float, float],
        dx: float,
        dy: float,
        dyaw: float,
        m_scale: float,
        f_scale: float,
    ) -> dict[str, Any]:
        half = math.radians(dyaw) / 2.0
        qz = (math.cos(half), 0.0, 0.0, math.sin(half))
        new_quat = _quat_mul_wxyz(qz, quat)
        qnorm = math.sqrt(sum(v * v for v in new_quat)) or 1.0
        new_quat = tuple(v / qnorm for v in new_quat)
        return {
            "pos": [pos[0] + dx, pos[1] + dy, pos[2]],
            "quat": list(new_quat),
            "delta_xy_m": [round(dx, 5), round(dy, 5)],
            "delta_yaw_deg": round(dyaw, 3),
            "mass_scale": round(m_scale, 4),
            "friction_scale": round(f_scale, 4),
        }

    identity_pert = {
        name: _make_pert_entry(pos, quat, 0.0, 0.0, 0.0, 1.0, 1.0)
        for name, pos, quat in targets
    }
    base_pen = _eval_penetration(identity_pert) if targets else 0.0
    patched_checks = 0  # Count only candidate checks in stats
    eff_tol = max(penetration_tol_m, base_pen + 1e-6) if base_pen > penetration_tol_m else penetration_tol_m

    joint_budget = min(max_attempts, 6 if len(targets) > 4 else max(1, min(max_attempts, 16)))
    gibbs_per_body = max(8, min(max_attempts, 24))

    variants: list[RandomizedVariant] = []
    valid_count = 0
    for idx in range(count):
        v_seed = int(seed) + idx
        rng = random.Random(v_seed)
        chosen_pert: dict[str, dict[str, Any]] | None = None
        chosen_pen = 0.0
        used_attempts = 0
        chosen_valid = False

        # Stage 1: Fast joint all-body sampling (succeeds in 1 check for sparse scenes).
        for attempt in range(1, joint_budget + 1):
            used_attempts += 1
            pert: dict[str, dict[str, Any]] = {}
            support_ok = True
            for name, pos, quat in targets:
                dx = rng.uniform(-xy_jitter_m, xy_jitter_m)
                dy = rng.uniform(-xy_jitter_m, xy_jitter_m)
                dyaw = rng.uniform(-yaw_jitter_deg, yaw_jitter_deg)
                m_scale = rng.uniform(*mass_scale_range)
                f_scale = rng.uniform(*friction_scale_range)
                entry = _make_pert_entry(pos, quat, dx, dy, dyaw, m_scale, f_scale)
                pert[name] = entry
                if support_ok and not _body_within_support(name, entry["pos"], dyaw):
                    support_ok = False
            if not support_ok:
                continue
            worst_pen = _eval_penetration(pert)
            if worst_pen <= eff_tol:
                chosen_pert = pert
                chosen_pen = worst_pen
                chosen_valid = worst_pen <= penetration_tol_m
                break

        # Stage 2: Coordinate-wise annealed Gibbs fallback for crowded / constrained scenes.
        if chosen_pert is None:
            curr_pert: dict[str, dict[str, Any]] = {}
            for name, pos, quat in targets:
                m_scale = rng.uniform(*mass_scale_range)
                f_scale = rng.uniform(*friction_scale_range)
                curr_pert[name] = _make_pert_entry(pos, quat, 0.0, 0.0, 0.0, m_scale, f_scale)

            order = list(targets)
            rng.shuffle(order)
            for name, pos, quat in order:
                prev_entry = curr_pert[name]
                m_scale = prev_entry["mass_scale"]
                f_scale = prev_entry["friction_scale"]
                accepted_body = False
                for b_att in range(1, gibbs_per_body + 1):
                    if b_att <= gibbs_per_body // 2:
                        j_scale = 1.0
                    elif b_att <= (3 * gibbs_per_body) // 4:
                        j_scale = 0.5
                    else:
                        j_scale = 0.2
                    dx = rng.uniform(-xy_jitter_m * j_scale, xy_jitter_m * j_scale)
                    dy = rng.uniform(-xy_jitter_m * j_scale, xy_jitter_m * j_scale)
                    dyaw = rng.uniform(-yaw_jitter_deg * j_scale, yaw_jitter_deg * j_scale)
                    cand_entry = _make_pert_entry(pos, quat, dx, dy, dyaw, m_scale, f_scale)
                    used_attempts += 1
                    if not _body_within_support(name, cand_entry["pos"], dyaw):
                        continue
                    curr_pert[name] = cand_entry
                    if _eval_penetration(curr_pert) <= eff_tol:
                        accepted_body = True
                        break
                if not accepted_body:
                    curr_pert[name] = prev_entry

            chosen_pert = curr_pert
            chosen_pen = _eval_penetration(chosen_pert) if targets else 0.0
            all_sup_ok = all(
                _body_within_support(n, info["pos"], info["delta_yaw_deg"])
                for n, info in chosen_pert.items()
            )
            chosen_valid = all_sup_ok and (chosen_pen <= penetration_tol_m)

        if chosen_valid:
            valid_count += 1
        assert chosen_pert is not None
        out_root = copy.deepcopy(base_root)
        out_world = out_root.find("worldbody")
        assert out_world is not None
        for body in out_world.findall("body"):
            name = body.attrib.get("name", "")
            if name not in chosen_pert:
                continue
            info = chosen_pert[name]
            for orient_attr in ("euler", "axisangle", "xyaxes", "zaxis"):
                body.attrib.pop(orient_attr, None)
            body.set("pos", _fmt(info["pos"]))
            body.set("quat", _fmt(info["quat"]))
            m_scale = info["mass_scale"]
            f_scale = info["friction_scale"]
            if m_scale != 1.0:
                inertial = body.find("inertial")
                if inertial is not None:
                    if "mass" in inertial.attrib:
                        inertial.set("mass", _fmt([float(inertial.attrib["mass"]) * m_scale]))
                    if "diaginertia" in inertial.attrib:
                        diag = [float(v) * m_scale for v in inertial.attrib["diaginertia"].split()]
                        inertial.set("diaginertia", _fmt(diag))
                for geom in body.findall("geom"):
                    if "mass" in geom.attrib and float(geom.attrib["mass"]) > 0:
                        geom.set("mass", _fmt([float(geom.attrib["mass"]) * m_scale]))
            if f_scale != 1.0:
                for geom in body.findall("geom"):
                    if "friction" in geom.attrib:
                        fr = [float(v) * f_scale for v in geom.attrib["friction"].split()]
                        geom.set("friction", _fmt(fr))

        variant_xml = format_xml(out_root)
        variants.append(
            RandomizedVariant(
                index=idx,
                seed=v_seed,
                xml=variant_xml,
                xml_sha256=hashlib.sha256(variant_xml.encode("utf-8")).hexdigest(),
                perturbations=chosen_pert,
                max_penetration_m=round(chosen_pen, 6),
                attempts_used=used_attempts,
                valid=chosen_valid,
            )
        )

    stats = {
        "requested_count": count,
        "generated_count": len(variants),
        "valid_count": valid_count,
        "randomized_bodies": [name for name, _, _ in targets],
        "native_compiles": 1 if model is not None else 0,
        "patched_checks": patched_checks,
        "mujoco_checked": model is not None,
    }
    return variants, stats
