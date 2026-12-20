"""Objective MuJoCo physics verifier and multi-view offscreen PNG renderer.

Acts strictly as a factual referee: compiles the XML, simulates settling,
measures penetration/drift/falls/warnings, and renders RGB images so VLM/LLM
agents can visually self-critique and self-correct. Never mutates or silently
"fixes" the caller's XML.
"""

from __future__ import annotations

import base64
import ctypes.util
import hashlib
import importlib
import math
import os
import struct
import sys
import threading
import xml.etree.ElementTree as ET
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_GL_PROBE_CACHE: dict[tuple[int, str, str, str], str | None] = {}
_GL_RENDER_LOCK = threading.Lock()
_MUJOCO_AVAILABLE_CACHE: bool | None = None
_MUJOCO_IMPORT_ERROR: str = ""


_MUJOCO_MIN_VERSION: tuple[int, int] = (3, 3)


def _mujoco_version_tuple(version_str: str) -> tuple[int, int] | None:
    parts = version_str.strip().split(".")
    if len(parts) < 2:
        return None
    nums: list[int] = []
    for part in parts[:2]:
        digits = "".join(ch for idx, ch in enumerate(part) if ch.isdigit() and part[: idx + 1].isdigit())
        if not digits:
            return None
        nums.append(int(digits))
    return nums[0], nums[1]


def is_mujoco_available() -> bool:
    """Return True iff `mujoco>=3.3` and `numpy` can both be imported and initialized cleanly."""
    global _MUJOCO_AVAILABLE_CACHE, _MUJOCO_IMPORT_ERROR
    if _MUJOCO_AVAILABLE_CACHE is not None:
        return _MUJOCO_AVAILABLE_CACHE
    try:
        _configure_headless_gl_env()
        mj = importlib.import_module("mujoco")
        ver_raw = str(getattr(mj, "__version__", ""))
        ver = _mujoco_version_tuple(ver_raw)
        if ver is None or ver < _MUJOCO_MIN_VERSION:
            raise RuntimeError(
                f"mujoco>={_MUJOCO_MIN_VERSION[0]}.{_MUJOCO_MIN_VERSION[1]} is required, "
                f"found {ver_raw!r}"
            )
        importlib.import_module("numpy")
        _MUJOCO_AVAILABLE_CACHE = True
        _MUJOCO_IMPORT_ERROR = ""
    except Exception as exc:
        _MUJOCO_AVAILABLE_CACHE = False
        _MUJOCO_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    return _MUJOCO_AVAILABLE_CACHE


def _configure_headless_gl_env() -> None:
    """Select an offscreen backend before MuJoCo's first import on headless Linux."""
    if "mujoco" in sys.modules or not sys.platform.startswith("linux"):
        return
    if os.environ.get("MUJOCO_GL") or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return
    if ctypes.util.find_library("OSMesa"):
        os.environ["MUJOCO_GL"] = "osmesa"
    elif ctypes.util.find_library("EGL"):
        os.environ["MUJOCO_GL"] = "egl"


def _ensure_offscreen_gl_context(mujoco: Any) -> None:
    """Verify a real OpenGL context can be made current before calling C++ MjrContext.

    Upstream ``mujoco.glfw.GLContext`` does not raise when ``glfw.init()`` or
    ``glfw.create_window()`` fails on headless Linux, leaving ``_context=None``
    and causing ``MjrContext`` to abort the Python process with SIGABRT (134).
    """
    gl_context_mod = getattr(mujoco, "gl_context", None)
    ctx_cls = getattr(gl_context_mod, "GLContext", None) if gl_context_mod is not None else None
    if ctx_cls is None:
        raise RuntimeError("MuJoCo OpenGL context is disabled (MUJOCO_GL=disable)")

    cache_key = (
        id(ctx_cls),
        os.environ.get("MUJOCO_GL", ""),
        os.environ.get("DISPLAY", ""),
        os.environ.get("WAYLAND_DISPLAY", ""),
    )
    if cache_key in _GL_PROBE_CACHE:
        cached_err = _GL_PROBE_CACHE[cache_key]
        if cached_err is not None:
            raise RuntimeError(cached_err)
        return

    probe = None
    try:
        probe = ctx_cls(64, 64)
        raw_ctx = getattr(probe, "_context", True)
        if not raw_ctx:
            raise RuntimeError(
                "MuJoCo GLContext failed to create an offscreen window "
                "(headless environment without X11/Wayland/Xvfb/OSMesa/EGL)"
            )
        probe.make_current()
        if getattr(ctx_cls, "__module__", "").endswith(".glfw"):
            glfw = importlib.import_module("glfw")
            if not glfw.get_current_context():
                raise RuntimeError("GLFW failed to make OpenGL context current")
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        _GL_PROBE_CACHE[cache_key] = msg
        raise
    else:
        _GL_PROBE_CACHE[cache_key] = None
    finally:
        if probe is not None:
            free = getattr(probe, "free", None)
            if callable(free):
                try:
                    free()
                except Exception:
                    pass


def encode_png(rgb: Any) -> bytes:
    """Encode an HxWx3 uint8 array into PNG bytes using Python stdlib only."""
    height, width, channels = rgb.shape
    if channels != 3:
        raise ValueError(f"expected HxWx3 RGB array, got shape {rgb.shape}")
    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(height))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )


@dataclass
class VerificationReport:
    """Factual compilation, settling physics, and rendering diagnostics."""

    compiled: bool
    xml_sha256: str
    error: str | None = None
    body_count: int = 0
    free_body_count: int = 0
    settle_steps: int = 0
    sim_time_s: float = 0.0
    finite_state: bool = False
    solver_warnings: list[str] = field(default_factory=list)
    contact_pairs: list[tuple[str, str]] = field(default_factory=list)
    support_pairs: list[tuple[str, str]] = field(default_factory=list)
    static_overlaps: list[dict[str, Any]] = field(default_factory=list)
    physics_review_version: int = 2
    initial_contact_count: int = 0
    initial_max_penetration_m: float = 0.0
    final_max_penetration_m: float = 0.0
    max_displacement_m: float = 0.0
    max_linear_speed_mps: float = 0.0
    fallen_bodies: list[str] = field(default_factory=list)
    moved_bodies: list[dict[str, Any]] = field(default_factory=list)
    renders: list[dict[str, Any]] = field(default_factory=list)
    render_error: str | None = None
    settled_stable: bool = False
    failure_reasons: list[str] = field(default_factory=list)
    free_body_names: list[str] = field(default_factory=list)
    training_eligible: bool = False
    score: float = 0.0

    def to_dict(self, *, include_base64: bool = False) -> dict[str, Any]:
        payload = asdict(self)
        if not include_base64:
            payload["renders"] = [
                {k: v for k, v in item.items() if k != "png_base64"}
                for item in self.renders
            ]
        return payload


def _inject_render_cameras(xml: str, width: int, height: int) -> tuple[str, list[str]]:
    """Return a temporary render copy guaranteed to have offscreen buffer and framed cameras."""
    from ..spatial.geometry import analyze_xml_spatial
    from .mjcf import compute_camera_pose

    root = ET.fromstring(xml)
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", str(max(int(glob.attrib.get("offwidth", 0)), width)))
    glob.set("offheight", str(max(int(glob.attrib.get("offheight", 0)), height)))

    world = root.find("worldbody")
    if world is None:
        world = ET.SubElement(root, "worldbody")

    # Auto-frame scene object bounds so tabletop / compact layouts also get a crisp high-angle view.
    lookat = (0.0, 0.0, 0.45)
    dist = 2.0
    has_objects = False
    try:
        sp = analyze_xml_spatial(xml)
        pts_lo = [
            b.aabb_min
            for bname, b in sp.bodies.items()
            if b.geoms and not (bname == "_world_static" and len(sp.bodies) > 1)
        ]
        pts_hi = [
            b.aabb_max
            for bname, b in sp.bodies.items()
            if b.geoms and not (bname == "_world_static" and len(sp.bodies) > 1)
        ]
        if pts_lo:
            has_objects = True
            lo = (min(p[0] for p in pts_lo), min(p[1] for p in pts_lo), min(p[2] for p in pts_lo))
            hi = (max(p[0] for p in pts_hi), max(p[1] for p in pts_hi), max(p[2] for p in pts_hi))
            lookat = ((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0)
            radius = 0.5 * math.sqrt((hi[0] - lo[0]) ** 2 + (hi[1] - lo[1]) ** 2 + (hi[2] - lo[2]) ** 2)
            dist = max(0.85, min(5.0, radius * 2.15))
    except Exception:
        pass

    existing = [c.attrib.get("name", "") for c in world.findall("camera") if c.attrib.get("name")]
    if existing:
        chosen = list(existing[:3])
        if has_objects and len(chosen) < 3 and "_verify_top_front" not in chosen:
            tpos, txy = compute_camera_pose(
                lookat=lookat, distance_m=dist, azimuth_deg=-90.0, elevation_deg=62.0
            )
            ET.SubElement(
                world,
                "camera",
                {
                    "name": "_verify_top_front",
                    "pos": " ".join(f"{v:.5f}" for v in tpos),
                    "xyaxes": " ".join(f"{v:.5f}" for v in txy),
                },
            )
            chosen.append("_verify_top_front")
        return ET.tostring(root, encoding="unicode"), chosen

    opos, oxy = compute_camera_pose(lookat=lookat, distance_m=dist * 1.15, azimuth_deg=-45.0, elevation_deg=30.0)
    fpos, fxy = compute_camera_pose(lookat=lookat, distance_m=dist * 1.10, azimuth_deg=-90.0, elevation_deg=58.0)
    ET.SubElement(
        world,
        "camera",
        {
            "name": "_verify_overview",
            "pos": " ".join(f"{v:.5f}" for v in opos),
            "xyaxes": " ".join(f"{v:.5f}" for v in oxy),
        },
    )
    ET.SubElement(
        world,
        "camera",
        {
            "name": "_verify_front",
            "pos": " ".join(f"{v:.5f}" for v in fpos),
            "xyaxes": " ".join(f"{v:.5f}" for v in fxy),
        },
    )
    return ET.tostring(root, encoding="unicode"), ["_verify_overview", "_verify_front"]


def _max_penetration(data: Any) -> float:
    worst = 0.0
    for i in range(int(data.ncon)):
        dist = float(data.contact[i].dist)
        if dist < 0.0 and -dist > worst:
            worst = -dist
    return worst


def _fixture_overlaps(mj, model, data, np, tolerance):
    """Check independent welded fixtures, not a fixture's own legs or visual shells."""
    bodies = model.geom_bodyid
    active = (model.geom_contype | model.geom_conaffinity) != 0
    ids = np.flatnonzero(active & (model.body_weldid[bodies] == 0))
    roots = model.body_rootid[bodies[ids]]
    if len(set(roots)) < 2:
        return []
    overlaps = {}
    for i, g in enumerate(ids):
        others = ids[i+1:][roots[i+1:] != roots[i]]
        if not len(others):
            continue
        # Bounding spheres are conservative; only a signed geom distance is evidence.
        delta = data.geom_xpos[others] - data.geom_xpos[g]
        radii = model.geom_rbound[others] + model.geom_rbound[g]
        nearby = (np.sum(delta*delta, axis=1) <= radii*radii) | (model.geom_rbound[others] == 0)
        if model.geom_rbound[g] != 0:
            others = others[nearby]
        for h in others:
            if not ((model.geom_contype[g] & model.geom_conaffinity[h]) or
                    (model.geom_contype[h] & model.geom_conaffinity[g])):
                continue
            depth = -float(mj.mj_geomDistance(model, data, g, h, 0.01, None))
            if depth > tolerance:
                pair = tuple(sorted(model.body(bodies[k]).name or f'body_{bodies[k]}' for k in (g,h)))
                overlaps[pair] = max(depth, overlaps.get(pair, 0.0))
    return [dict(bodies=list(pair), penetration_m=round(depth, 6))
            for pair,depth in sorted(overlaps.items(),key=lambda x:-x[1])]


def _loaded_contacts(mj, model, data, np):
    """Return active pairs and directed (load, support) contacts for one solver sample."""
    contacts, supports = set(), set()
    force = np.zeros(6)
    for index,c in enumerate(data.contact):
        if c.efc_address < 0 or min(c.geom) < 0:
            continue
        mj.mj_contactForce(model, data, index, force)
        if force[0] <= 1e-7:
            continue
        a,b = (model.body(i).name or f'body_{i}' for i in model.geom_bodyid[c.geom])
        contacts.add(tuple(sorted((a,b))))
        # Contact frame normal points from the first geom toward the second.
        if abs(c.frame[2]) > 0.15:
            supports.add((b,a) if c.frame[2] > 0 else (a,b))
    return contacts, supports


def verify_mujoco_xml(
    xml: str,
    *,
    allow_static: bool = False,
    required_dynamic: tuple[str, ...] = (),
    required_supports: tuple[tuple[str, str], ...] = (),
    settle_steps: int = 150,
    render: bool = True,
    render_dir: str | Path | None = None,
    width: int = 512,
    height: int = 384,
    penetration_tol_m: float = 0.005,
    displacement_tol_m: float = 0.08,
    speed_tol_mps: float = 0.05,
) -> VerificationReport:
    """Compile and evaluate a MuJoCo XML factually without modifying it."""
    xml_sha = hashlib.sha256(xml.encode("utf-8")).hexdigest()
    try:
        ET.fromstring(xml)
    except ET.ParseError as exc:
        return VerificationReport(compiled=False, xml_sha256=xml_sha, error=f"XML parse error: {exc}")

    if not is_mujoco_available():
        return VerificationReport(
            compiled=False,
            xml_sha256=xml_sha,
            error=f"MuJoCo runtime unavailable: {_MUJOCO_IMPORT_ERROR}",
        )
    mujoco = importlib.import_module("mujoco")
    np = importlib.import_module("numpy")

    try:
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
    except Exception as exc:
        return VerificationReport(
            compiled=False,
            xml_sha256=xml_sha,
            error=f"MuJoCo compile error: {exc}",
        )

    free_bodies: list[tuple[int, str]] = []
    for body_id in range(1, int(model.nbody)):
        jnt_num = int(model.body_jntnum[body_id])
        if jnt_num <= 0:
            continue
        jnt_adr = int(model.body_jntadr[body_id])
        if int(model.jnt_type[jnt_adr]) == int(mujoco.mjtJoint.mjJNT_FREE):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
            free_bodies.append((body_id, name))

    init_pos = {body_id: data.xpos[body_id].copy() for body_id, _ in free_bodies}
    init_contacts = int(data.ncon)
    init_penetration = _max_penetration(data)

    static_overlaps = _fixture_overlaps(mujoco, model, data, np, penetration_tol_m)
    from collections import Counter
    touched, supported = Counter(), Counter()
    steps = max(0, int(settle_steps))
    window = min(8, steps)
    for i in range(steps):
        mujoco.mj_step(model, data)
        if i >= steps - window:
            contact_set, support_set = _loaded_contacts(mujoco, model, data, np)
            touched.update(contact_set)
            supported.update(support_set)
    mujoco.mj_forward(model, data)
    min_samples = max(1, math.ceil(window / 2))
    contacts = sorted(pair for pair,count in touched.items() if count >= min_samples)
    supports = sorted(pair for pair,count in supported.items() if count >= min_samples)

    finite = bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
    warnings = [
        f"warning_{idx}(count={int(w.number)})"
        for idx, w in enumerate(data.warning)
        if int(w.number) > 0
    ]
    final_penetration = _max_penetration(data)

    max_disp = 0.0
    max_speed = 0.0
    fallen: list[str] = []
    moved: list[dict[str, Any]] = []
    for body_id, name in free_bodies:
        pos0 = init_pos[body_id]
        pos1 = data.xpos[body_id]
        disp = float(math.dist(pos0.tolist(), pos1.tolist()))
        jnt_adr = int(model.body_jntadr[body_id])
        dof_adr = int(model.jnt_dofadr[jnt_adr])
        vel = data.qvel[dof_adr : dof_adr + 3]
        speed = float(math.sqrt(sum(float(v) ** 2 for v in vel)))
        max_disp = max(max_disp, disp)
        max_speed = max(max_speed, speed)
        if float(pos1[2]) < -0.05:
            fallen.append(name)
        if disp > 0.01 or speed > 0.02 or float(pos1[2]) < -0.05:
            moved.append(
                {
                    "body": name,
                    "initial_pos": [round(float(v), 4) for v in pos0],
                    "final_pos": [round(float(v), 4) for v in pos1],
                    "displacement_m": round(disp, 4),
                    "final_speed_mps": round(speed, 4),
                }
            )

    renders: list[dict[str, Any]] = []
    render_error: str | None = None
    if render and finite:
        with _GL_RENDER_LOCK:
            try:
                _ensure_offscreen_gl_context(mujoco)
                render_xml, cam_names = _inject_render_cameras(xml, width, height)
                rmodel = mujoco.MjModel.from_xml_string(render_xml)
                rdata = mujoco.MjData(rmodel)
                rdata.qpos[:] = data.qpos
                rdata.qvel[:] = data.qvel
                mujoco.mj_forward(rmodel, rdata)
                renderer = mujoco.Renderer(rmodel, height=height, width=width)
                try:
                    out_dir = Path(render_dir) if render_dir else None
                    if out_dir:
                        out_dir.mkdir(parents=True, exist_ok=True)
                    for cam_name in cam_names:
                        renderer.update_scene(rdata, camera=cam_name)
                        rgb = renderer.render()
                        png_bytes = encode_png(rgb)
                        item: dict[str, Any] = {
                            "camera": cam_name,
                            "width": width,
                            "height": height,
                            "sha256": hashlib.sha256(png_bytes).hexdigest(),
                            "png_base64": base64.b64encode(png_bytes).decode("ascii"),
                        }
                        if out_dir:
                            img_path = out_dir / f"{cam_name}.png"
                            img_path.write_bytes(png_bytes)
                            item["path"] = str(img_path.resolve())
                        renders.append(item)
                finally:
                    renderer.close()
            except Exception as exc:
                render_error = f"{type(exc).__name__}: {exc}"

    pen_ok = init_penetration <= penetration_tol_m and final_penetration <= penetration_tol_m
    names = [name for _, name in free_bodies]
    failures = []
    if static_overlaps:
        failures.append('static_interpenetration')
    for child, parent in required_supports:
        if (child, parent) not in supports:
            failures.append(f'unconfirmed_support: {child} -> {parent}')
    if not names and not allow_static:
        failures.append('no_free_bodies: restore <freejoint/> on movable objects')
    for name in sorted(set(required_dynamic) - set(names)):
        failures.append(f'missing_free_body: {name}')
    if settle_steps <= 0:
        failures.append("preview_only")
    elif names and data.time < 0.1:
        failures.append("simulation_too_short")
    if names:
        flags = int(model.opt.disableflags)
        bits = mujoco.mjtDisableBit
        if model.opt.gravity[2] >= 0 or flags & int(bits.mjDSBL_GRAVITY):
            failures.append('gravity_disabled')
        if flags & (int(bits.mjDSBL_CONTACT) | int(bits.mjDSBL_CONSTRAINT)):
            failures.append('contacts_disabled')
        active = (model.geom_contype | model.geom_conaffinity) != 0
        collidable = set(model.body_weldid[model.geom_bodyid[active]])
        for bid, name in free_bodies:
            if bid not in collidable:
                failures.append(f'no_collision_geometry: {name}')
            if model.body_gravcomp[bid] >= 1:
                failures.append(f'gravity_compensated: {name}')
    if not finite or warnings:
        failures.append('invalid_simulation')
    if fallen:
        failures.append('fallen')
    if not pen_ok:
        failures.append('penetration')
    if max_disp > displacement_tol_m or max_speed > speed_tol_mps:
        failures.append('unstable_motion')
    stable = not failures

    # Objective, transparent verifiable score in [0.0, 1.0] for RL / SFT trace filtering.
    score = 0.25  # compiled
    if finite and not warnings:
        score += 0.20
    if not fallen:
        score += 0.15
    if pen_ok:
        score += 0.20
    if max_disp <= displacement_tol_m and max_speed <= speed_tol_mps:
        score += 0.20

    if not names or settle_steps <= 0:
        score = min(score, 0.25)
    elif not stable:
        score = min(score, 0.75)
    return VerificationReport(
        compiled=True,
        xml_sha256=xml_sha,
        body_count=max(0, int(model.nbody) - 1),
        free_body_count=len(free_bodies),
        settle_steps=int(settle_steps),
        sim_time_s=round(float(data.time), 6),
        finite_state=finite,
        solver_warnings=warnings,
        contact_pairs=contacts,
        support_pairs=supports,
        static_overlaps=static_overlaps,
        initial_contact_count=init_contacts,
        initial_max_penetration_m=round(init_penetration, 6),
        final_max_penetration_m=round(final_penetration, 6),
        max_displacement_m=round(max_disp, 6),
        max_linear_speed_mps=round(max_speed, 6),
        fallen_bodies=fallen,
        moved_bodies=moved,
        renders=renders,
        render_error=render_error,
        settled_stable=stable,
        failure_reasons=failures,
        free_body_names=names,
        training_eligible=stable and bool(names) and settle_steps >= 150 and data.time >= 0.1,
        score=round(score, 4),
    )


def settle_xml_poses(
    xml: str,
    *,
    steps: int = 550,
    target_bodies: list[str] | tuple[str, ...] | None = None,
    max_drop_m: float = 0.22,
) -> tuple[str, dict[str, Any]]:
    """Quasi-static 3-stage MuJoCo Drop-and-Settle that bakes equilibrium 6-DoF poses into XML.

    Stage 1 applies moderate shock damping + velocity caps to prevent elastic pop-out from concave
    plates/bowls; Stage 2 lightly damps rocking/rolling; Stage 3 runs pure undamped (`damp=1.0`)
    MuJoCo steps to reach true static gravity-contact equilibrium before writing `(pos, quat)`.
    """
    from .mjcf import format_xml

    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        return xml, {"ok": False, "error": f"XML parse error: {exc}"}

    if not is_mujoco_available():
        return xml, {
            "ok": False,
            "skipped": True,
            "reason": f"MuJoCo runtime unavailable: {_MUJOCO_IMPORT_ERROR}",
        }

    mujoco = importlib.import_module("mujoco")
    np = importlib.import_module("numpy")

    try:
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
    except Exception as exc:
        return xml, {"ok": False, "error": f"MuJoCo compile error: {exc}"}

    world = root.find("worldbody")
    if world is None:
        return xml, {"ok": False, "error": "MuJoCo XML has no <worldbody>"}

    top_body_elems: dict[str, ET.Element] = {
        b.attrib["name"]: b for b in world.findall("body") if b.attrib.get("name")
    }
    target_set = {str(n) for n in target_bodies} if target_bodies else None

    free_info: list[tuple[int, str, int, int]] = []
    for body_id in range(1, int(model.nbody)):
        if int(model.body_jntnum[body_id]) <= 0:
            continue
        jnt_adr = int(model.body_jntadr[body_id])
        if int(model.jnt_type[jnt_adr]) == int(mujoco.mjtJoint.mjJNT_FREE):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
            if bname in top_body_elems:
                q_adr = int(model.jnt_qposadr[jnt_adr])
                d_adr = int(model.jnt_dofadr[jnt_adr])
                free_info.append((body_id, bname, q_adr, d_adr))

    if not free_info:
        return xml, {"ok": True, "settled_count": 0, "steps_run": 0, "max_displacement_m": 0.0}

    qpos_init = {bname: data.qpos[q_adr : q_adr + 7].copy() for _, bname, q_adr, _ in free_info}
    total_steps = max(40, int(steps))
    stage1_cutoff = int(total_steps * 0.25)
    stage2_cutoff = int(total_steps * 0.55)
    steps_run = 0

    for step_i in range(total_steps):
        mujoco.mj_step(model, data)
        steps_run = step_i + 1
        if step_i < stage1_cutoff:
            damp = 0.96
        elif step_i < stage2_cutoff:
            damp = 0.99
        else:
            damp = 1.0
        max_lin = 0.0
        max_ang = 0.0
        for _, bname, q_adr, d_adr in free_info:
            if target_set is not None and bname not in target_set:
                data.qpos[q_adr : q_adr + 7] = qpos_init[bname]
                data.qvel[d_adr : d_adr + 6] = 0.0
                continue
            v_slice = data.qvel[d_adr : d_adr + 6]
            if damp < 1.0:
                v_slice *= damp
                lin_sp = float(np.linalg.norm(v_slice[:3]))
                if lin_sp > 0.65:
                    v_slice[:3] *= 0.65 / lin_sp
                ang_sp = float(np.linalg.norm(v_slice[3:6]))
                if ang_sp > 3.0:
                    v_slice[3:6] *= 3.0 / ang_sp
            max_lin = max(max_lin, float(np.linalg.norm(v_slice[:3])))
            max_ang = max(max_ang, float(np.linalg.norm(v_slice[3:6])))
        if step_i >= stage2_cutoff + 40 and max_lin < 0.002 and max_ang < 0.015:
            break

    mujoco.mj_forward(model, data)
    if not bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
        return xml, {"ok": False, "error": "Non-finite state during Drop-and-Settle"}

    baked_bodies: list[dict[str, Any]] = []
    rolled_back: list[str] = []
    max_disp = 0.0

    for _, bname, q_adr, _ in free_info:
        if target_set is not None and bname not in target_set:
            continue
        q0 = qpos_init[bname]
        q1 = data.qpos[q_adr : q_adr + 7].copy()
        dz = float(q1[2] - q0[2])
        if dz < -abs(float(max_drop_m)) or float(q1[2]) < -0.04:
            rolled_back.append(bname)
            continue
        qn = float(np.linalg.norm(q1[3:7]))
        if qn <= 1e-9:
            continue
        q1[3:7] /= qn
        disp = float(np.linalg.norm(q1[:3] - q0[:3]))
        max_disp = max(max_disp, disp)

        elem = top_body_elems[bname]
        elem.set("pos", f"{float(q1[0]):.7g} {float(q1[1]):.7g} {float(q1[2]):.7g}")
        elem.set("quat", f"{float(q1[3]):.7g} {float(q1[4]):.7g} {float(q1[5]):.7g} {float(q1[6]):.7g}")
        for rot_attr in ("euler", "axisangle", "xyaxes", "zaxis"):
            elem.attrib.pop(rot_attr, None)
        baked_bodies.append(
            {
                "body": bname,
                "pos_m": [round(float(q1[0]), 5), round(float(q1[1]), 5), round(float(q1[2]), 5)],
                "quat_wxyz": [round(float(q1[3]), 5), round(float(q1[4]), 5), round(float(q1[5]), 5), round(float(q1[6]), 5)],
                "shift_m": round(disp, 5),
            }
        )

    baked_xml = format_xml(root)
    return baked_xml, {
        "ok": True,
        "settled_count": len(baked_bodies),
        "steps_run": steps_run,
        "max_displacement_m": round(max_disp, 5),
        "final_max_penetration_m": round(_max_penetration(data), 5),
        "rolled_back_falls": rolled_back,
        "bodies": baked_bodies,
    }
