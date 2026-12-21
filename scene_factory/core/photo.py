"""Reference-image framing, multi-view packaging, and reprojection diagnostics for tabletop scenes."""

from __future__ import annotations

import base64
import inspect
import json
import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..spatial.geometry import (
    _EYE,
    _add,
    _element_rotation,
    _mat_mul,
    _mat_vec,
    _norm,
    _parse_geom_defaults,
    _rotation_from_attrib,
    _sub,
    _vec3,
    analyze_xml_spatial,
    z_align_rot,
)
from .image_ops import decode_image_rgb, encode_rgb_png

_MAIN_VESSEL_UTENSIL_TOKENS = (
    "plate",
    "saucer",
    "dish",
    "bowl",
    "ramekin",
    "mug",
    "cup",
    "spoon",
    "knife",
    "pot",
    "pan",
    "kettle",
    "bottle",
    "teapot",
    "goblet",
)


def reference_size(images: Sequence[Path], limit: int = 720) -> dict[str, int]:
    if not images:
        return {}
    try:
        with images[0].open("rb") as stream:
            header = stream.read(24)
        if header.startswith(b"\x89PNG\r\n\x1a\n"):
            w, h = struct.unpack(">II", header[16:24])
        else:
            w, h, _ = decode_image_rgb(images[0])
        if min(w, h) > 0:
            ratio = limit / max(w, h)
            return {"width": max(1, round(w * ratio)), "height": max(1, round(h * ratio))}
    except (OSError, ValueError, struct.error):
        pass
    return {}


def fit_camera(xml: str, options: dict[str, Any], size: dict[str, int]) -> dict[str, Any]:
    """Estimate elevation from a round rim. Fit width and intersect the centre ray with its plane."""
    left, top, right, bottom = map(float, options["bbox_norm"])
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("bbox_norm must be [left, top, right, bottom] in 0..1")
    body = analyze_xml_spatial(xml).bodies[options["anchor"]]
    aspect = size.get("width", 512) / size.get("height", 384)
    ratio = (bottom - top) / ((right - left) * aspect)
    angle = float(options.get("elevation_deg", math.degrees(math.asin(min(0.995, ratio)))))
    fovy = float(options.get("fovy", 36))
    if not 5 <= angle <= 88 or not 10 <= fovy <= 120:
        raise ValueError("Use elevation_deg 5..88 and fovy 10..120 for a tabletop anchor")
    x, y, z = [(a + b) / 2 for a, b in zip(body.aabb_min, body.aabb_max)]
    azimuth = float(options.get("azimuth_deg", -90))
    if not math.isfinite(azimuth):
        raise ValueError("Invalid azimuth_deg")
    a = math.radians(azimuth)
    rx, ry = -math.sin(a), math.cos(a)
    sx, sy = [body.aabb_max[k] - body.aabb_min[k] for k in (0, 1)]
    # Round anchors retain their diameter at oblique azimuths.
    span = sx if math.isclose(sx, sy, rel_tol=0.05) else abs(rx) * sx + abs(ry) * sy
    width = span / (right - left)
    depth = width / (2 * aspect * math.tan(math.radians(fovy / 2)))
    dy = (1 - top - bottom) * width / (2 * aspect * math.sin(math.radians(angle)))
    distance = depth - dy * math.cos(math.radians(angle))
    if distance < 0.15:
        raise ValueError("Camera too close, use a smaller fovy")
    dx = (left + right - 1) * width / 2
    return dict(
        name=options.get("name", "cam_overview"),
        azimuth_deg=azimuth,
        lookat=[x - dx * rx + dy * ry, y - dx * ry - dy * rx, z],
        distance_m=distance,
        elevation_deg=angle,
        fovy=fovy,
    )


def photo_base() -> str:
    """Use a softer key on light surfaces so the reference preview preserves color detail."""
    from .mjcf import create_base_xml, format_xml

    root = ET.fromstring(create_base_xml())
    root.find("visual/headlight").attrib.update(
        ambient=".37 .37 .39", diffuse=".27 .27 .27", specular=".08 .08 .08"
    )
    root.find("worldbody/light").attrib.update(
        dir="0 0 -1", diffuse=".45 .44 .43", specular=".16 .16 .16"
    )
    return format_xml(root)


def bbox_iou_and_center_error(
    pred_box: Sequence[float],
    ref_box: Sequence[float],
    *,
    aspect: float = 1.0,
) -> tuple[float, float]:
    """Return `(iou, center_error_diag_ratio)` for two normalized `[x0, y0, x1, y1]` boxes."""
    px0, py0, px1, py1 = (
        max(0.0, min(1.0, float(pred_box[0]))),
        max(0.0, min(1.0, float(pred_box[1]))),
        max(0.0, min(1.0, float(pred_box[2]))),
        max(0.0, min(1.0, float(pred_box[3]))),
    )
    rx0, ry0, rx1, ry1 = (
        max(0.0, min(1.0, float(ref_box[0]))),
        max(0.0, min(1.0, float(ref_box[1]))),
        max(0.0, min(1.0, float(ref_box[2]))),
        max(0.0, min(1.0, float(ref_box[3]))),
    )
    ix0, iy0 = max(px0, rx0), max(py0, ry0)
    ix1, iy1 = min(px1, rx1), min(py1, ry1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_p = max(0.0, px1 - px0) * max(0.0, py1 - py0)
    area_r = max(0.0, rx1 - rx0) * max(0.0, ry1 - ry0)
    union = area_p + area_r - inter
    iou = inter / union if union > 1e-9 else 0.0

    pcx, pcy = 0.5 * (px0 + px1), 0.5 * (py0 + py1)
    rcx, rcy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
    asp = max(0.1, float(aspect))
    center_diag = math.hypot((pcx - rcx) * asp, pcy - rcy) / math.hypot(asp, 1.0)
    return round(iou, 4), round(center_diag, 4)


def _sample_body_world_points(xml: str) -> dict[str, list[tuple[float, float, float]]]:
    """Extract representative 3D silhouette points per body in world coordinates (pure stdlib)."""
    root = ET.fromstring(xml)
    compiler = root.find("compiler")
    angle_degrees = not (
        compiler is not None and compiler.attrib.get("angle", "degree").lower() == "radian"
    )
    eulerseq = compiler.attrib.get("eulerseq", "xyz") if compiler is not None else "xyz"
    geom_defaults = _parse_geom_defaults(root)

    meshes: dict[str, list[tuple[float, float, float]]] = {}
    asset = root.find("asset")
    if asset is not None:
        for mesh in asset.findall("mesh"):
            mname = mesh.attrib.get("name", "")
            raw_v = mesh.attrib.get("vertex", "")
            if not mname or not raw_v:
                continue
            vals = [float(v) for v in raw_v.split()]
            pts = [(vals[i], vals[i + 1], vals[i + 2]) for i in range(0, len(vals) - 2, 3)]
            stride = max(1, len(pts) // 160)
            meshes[mname] = pts[::stride]

    world = root.find("worldbody")
    if world is None:
        return {}

    out: dict[str, list[tuple[float, float, float]]] = {}

    def _geom_local_points(
        gtype: str, size_vals: list[float], mesh_name: str | None
    ) -> list[tuple[float, float, float]]:
        if gtype == "mesh" and mesh_name and mesh_name in meshes:
            return meshes[mesh_name]
        if gtype == "box" and len(size_vals) >= 3:
            hx, hy, hz = size_vals[0], size_vals[1], size_vals[2]
            return [
                (sx * hx, sy * hy, sz * hz)
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ]
        if gtype in {"cylinder", "capsule"} and len(size_vals) >= 2:
            r, hz = size_vals[0], size_vals[1] + (size_vals[0] if gtype == "capsule" else 0.0)
            pts: list[tuple[float, float, float]] = []
            for k in range(24):
                ang = k * math.tau / 24.0
                ca, sa = math.cos(ang), math.sin(ang)
                pts.append((r * ca, r * sa, -hz))
                pts.append((r * ca, r * sa, hz))
            return pts
        if gtype in {"sphere", "ellipsoid"} and size_vals:
            rx = size_vals[0]
            ry = size_vals[1] if gtype == "ellipsoid" and len(size_vals) >= 3 else rx
            rz = size_vals[2] if gtype == "ellipsoid" and len(size_vals) >= 3 else rx
            pts = [(0.0, 0.0, -rz), (0.0, 0.0, rz)]
            for lat_deg in (-60, -30, 0, 30, 60):
                cp = math.cos(math.radians(lat_deg))
                sp = math.sin(math.radians(lat_deg))
                for k in range(16):
                    ang = k * math.tau / 16.0
                    pts.append((rx * cp * math.cos(ang), ry * cp * math.sin(ang), rz * sp))
            return pts
        return []

    def _walk(
        node: ET.Element,
        parent_pos: tuple[float, float, float],
        parent_rot: Any,
        active_class: str,
    ) -> None:
        for child in node.findall("body"):
            bname = child.attrib.get("name", "")
            body_class = child.attrib.get("childclass") or active_class
            lpos = _vec3(child.attrib.get("pos"))
            lrot = _element_rotation(child, angle_degrees=angle_degrees, eulerseq=eulerseq)
            wpos = _add(parent_pos, _mat_vec(parent_rot, lpos))
            wrot = _mat_mul(parent_rot, lrot)
            if bname:
                bpts = out.setdefault(bname, [])
                for geom in child.findall("geom"):
                    gclass = geom.attrib.get("class") or body_class
                    eff = {
                        **geom_defaults.get("main", {}),
                        **geom_defaults.get(gclass, {}),
                        **geom.attrib,
                    }
                    if eff.get("group") in {"3", "4", "5"}:
                        continue
                    rgba_raw = eff.get("rgba", "")
                    if rgba_raw:
                        rgba_vals = [float(v) for v in rgba_raw.split()]
                        if len(rgba_vals) >= 4 and rgba_vals[3] <= 0.001:
                            continue
                    gtype = eff.get(
                        "type",
                        "sphere" if "size" in eff and len(eff["size"].split()) == 1 else "box",
                    ).lower()
                    if gtype == "plane":
                        continue
                    size_vals = [float(v) for v in eff.get("size", "").split()]
                    if "fromto" in eff:
                        ft = [float(v) for v in eff["fromto"].split()]
                        if len(ft) == 6:
                            p1, p2 = (ft[0], ft[1], ft[2]), (ft[3], ft[4], ft[5])
                            gpos_l = (
                                (p1[0] + p2[0]) / 2.0,
                                (p1[1] + p2[1]) / 2.0,
                                (p1[2] + p2[2]) / 2.0,
                            )
                            delta = _sub(p2, p1)
                            grot_l = z_align_rot(delta)
                            r = size_vals[0] if size_vals else 0.02
                            size_vals = [r, _norm(delta) / 2.0]
                        else:
                            gpos_l = _vec3(eff.get("pos"))
                            grot_l = _rotation_from_attrib(
                                eff, angle_degrees=angle_degrees, eulerseq=eulerseq
                            )
                    else:
                        gpos_l = _vec3(eff.get("pos"))
                        grot_l = _rotation_from_attrib(
                            eff, angle_degrees=angle_degrees, eulerseq=eulerseq
                        )
                    gpos_w = _add(wpos, _mat_vec(wrot, gpos_l))
                    grot_w = _mat_mul(wrot, grot_l)
                    for lp in _geom_local_points(gtype, size_vals, eff.get("mesh")):
                        bpts.append(_add(gpos_w, _mat_vec(grot_w, lp)))
            _walk(child, wpos, wrot, body_class)

    _walk(world, (0.0, 0.0, 0.0), _EYE, "main")
    return out


def extract_camera_parameters(
    xml: str,
    *,
    camera_name: str = "cam_overview",
    width: int = 512,
    height: int = 384,
) -> dict[str, Any]:
    """Extract camera intrinsics and extrinsics from `<worldbody><camera/>`."""
    from .mjcf import compute_camera_pose

    root = ET.fromstring(xml)
    compiler = root.find("compiler")
    angle_degrees = not (
        compiler is not None and compiler.attrib.get("angle", "degree").lower() == "radian"
    )
    eulerseq = compiler.attrib.get("eulerseq", "xyz") if compiler is not None else "xyz"
    world = root.find("worldbody")
    cam = None
    if world is not None:
        cam = world.find(f"camera[@name='{camera_name}']")
        if cam is None:
            cams = world.findall("camera")
            cam = cams[0] if cams else None
    if cam is not None and cam.get("pos"):
        pos = tuple(float(v) for v in cam.get("pos", "0 -2.2 1.4").split())
        rot = _element_rotation(cam, angle_degrees=angle_degrees, eulerseq=eulerseq)
        right = (rot[0][0], rot[1][0], rot[2][0])
        up = (rot[0][1], rot[1][1], rot[2][1])
        back = (rot[0][2], rot[1][2], rot[2][2])
        fovy = float(cam.get("fovy", "45"))
        cname = cam.get("name", camera_name)
    else:
        pos, xy = compute_camera_pose(
            lookat=(0.0, 0.0, 0.45), distance_m=2.2, azimuth_deg=-90.0, elevation_deg=35.0
        )
        right, up = xy[:3], xy[3:]
        back = (
            right[1] * up[2] - right[2] * up[1],
            right[2] * up[0] - right[0] * up[2],
            right[0] * up[1] - right[1] * up[0],
        )
        fovy = 45.0
        cname = camera_name

    fy = 0.5 * height / math.tan(math.radians(fovy * 0.5))
    return {
        "name": cname,
        "pos_m": [round(v, 5) for v in pos],
        "right": [round(v, 5) for v in right],
        "up": [round(v, 5) for v in up],
        "back": [round(v, 5) for v in back],
        "fovy_deg": round(fovy, 3),
        "width": int(width),
        "height": int(height),
        "fx_px": round(fy, 3),
        "fy_px": round(fy, 3),
        "cx_px": round(width * 0.5, 2),
        "cy_px": round(height * 0.5, 2),
    }


def project_scene_boxes_2d(
    xml: str,
    width: int = 512,
    height: int = 384,
    *,
    camera_name: str = "cam_overview",
) -> dict[str, dict[str, Any]]:
    """Project all visible MJCF bodies into normalized `[x0, y0, x1, y1]` image boxes."""
    cam_info = extract_camera_parameters(xml, camera_name=camera_name, width=width, height=height)
    pos = tuple(cam_info["pos_m"])
    right = tuple(cam_info["right"])
    up = tuple(cam_info["up"])
    back = tuple(cam_info["back"])
    span = 2.0 * math.tan(math.radians(float(cam_info["fovy_deg"]) * 0.5))
    aspect = max(1, int(width)) / max(1, int(height))

    sp = analyze_xml_spatial(xml)
    body_pts = _sample_body_world_points(xml)
    projected: dict[str, dict[str, Any]] = {}
    for bname, binfo in sp.bodies.items():
        if bname == "_world_static":
            continue
        pts = body_pts.get(bname) or [
            (x, y, z)
            for x in (binfo.aabb_min[0], binfo.aabb_max[0])
            for y in (binfo.aabb_min[1], binfo.aabb_max[1])
            for z in (binfo.aabb_min[2], binfo.aabb_max[2])
        ]
        us: list[float] = []
        vs: list[float] = []
        for p in pts:
            delta = (p[0] - pos[0], p[1] - pos[1], p[2] - pos[2])
            depth = -(delta[0] * back[0] + delta[1] * back[1] + delta[2] * back[2])
            if depth <= 1e-4:
                continue
            u = 0.5 + (delta[0] * right[0] + delta[1] * right[1] + delta[2] * right[2]) / (
                depth * span * aspect
            )
            v = 0.5 - (delta[0] * up[0] + delta[1] * up[1] + delta[2] * up[2]) / (depth * span)
            us.append(u)
            vs.append(v)
        if not us:
            continue
        raw_box = [min(us), min(vs), max(us), max(vs)]
        clamped = [
            max(0.0, min(1.0, raw_box[0])),
            max(0.0, min(1.0, raw_box[1])),
            max(0.0, min(1.0, raw_box[2])),
            max(0.0, min(1.0, raw_box[3])),
        ]
        bl = bname.lower()
        is_bg_support = not binfo.dynamic and any(
            tok in bl
            for tok in ("table", "desk", "counter", "floor", "ground", "surface", "deck", "bench")
        )
        clipped = (not is_bg_support) and (
            raw_box[0] < -0.01 or raw_box[1] < -0.01 or raw_box[2] > 1.01 or raw_box[3] > 1.01
        )
        projected[bname] = {
            "bbox_norm": [round(v, 4) for v in clamped],
            "raw_bbox_norm": [round(v, 4) for v in raw_box],
            "width_ratio": round(max(0.0, clamped[2] - clamped[0]), 4),
            "height_ratio": round(max(0.0, clamped[3] - clamped[1]), 4),
            "clipped": clipped,
            "is_background_support": is_bg_support,
        }
    return projected


def _draw_overlay_png(
    image_source: str | Path | bytes,
    boxes: Sequence[dict[str, Any]],
    *,
    target_long_side: int = 720,
) -> bytes:
    """Delegate to `image_ops.draw_bbox_comparison_overlay` with a pure-stdlib fallback."""
    from . import image_ops as img_mod

    draw_fn = getattr(img_mod, "draw_bbox_comparison_overlay", None)
    if callable(draw_fn):
        return draw_fn(image_source, boxes, target_long_side=target_long_side)

    w, h, raw = decode_image_rgb(image_source)
    scale = target_long_side / max(w, h) if max(w, h) > 0 else 1.0
    ow, oh = max(1, round(w * scale)), max(1, round(h * scale))
    buf = bytearray(ow * oh * 3)
    for y in range(oh):
        sy = min(h - 1, (y * h) // oh)
        for x in range(ow):
            sx = min(w - 1, (x * w) // ow)
            so = (sy * w + sx) * 3
            do = (y * ow + x) * 3
            buf[do : do + 3] = raw[so : so + 3]

    for item in boxes:
        bx = item.get("bbox_norm") or [0, 0, 0, 0]
        x0 = max(0, min(ow - 1, int(round(float(bx[0]) * (ow - 1)))))
        y0 = max(0, min(oh - 1, int(round(float(bx[1]) * (oh - 1)))))
        x1 = max(0, min(ow - 1, int(round(float(bx[2]) * (ow - 1)))))
        y1 = max(0, min(oh - 1, int(round(float(bx[3]) * (oh - 1)))))
        rgb = tuple(int(c) for c in item.get("rgb", (40, 215, 150)))
        dashed = bool(item.get("dashed", False))
        for t in range(2):
            for x in range(x0, x1 + 1):
                if dashed and ((x // 5) % 2 == 1):
                    continue
                for yy in (min(oh - 1, y0 + t), max(0, y1 - t)):
                    off = (yy * ow + x) * 3
                    buf[off : off + 3] = bytes(rgb)
            for y in range(y0, y1 + 1):
                if dashed and ((y // 5) % 2 == 1):
                    continue
                for xx in (min(ow - 1, x0 + t), max(0, x1 - t)):
                    off = (y * ow + xx) * 3
                    buf[off : off + 3] = bytes(rgb)
    return encode_rgb_png(ow, oh, bytes(buf))


def _render_diagnostic_views(
    xml: str,
    views_dir: Path,
    *,
    width: int,
    height: int,
    main_png_base64: str | None,
) -> dict[str, dict[str, Any]]:
    """Render `main.png`, `left_30.png`, `right_30.png`, and `topdown.png` into `views_dir`."""
    from . import verifier as verifier_mod
    from .mjcf import compute_camera_pose, format_xml

    views_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, dict[str, Any]] = {}
    if main_png_base64:
        main_bytes = base64.b64decode(main_png_base64)
        main_path = views_dir / "main.png"
        main_path.write_bytes(main_bytes)
        saved["main"] = {"path": str(main_path.resolve()), "width": width, "height": height}

    if not verifier_mod.is_mujoco_available():
        return saved

    try:
        import mujoco

        cam_info = extract_camera_parameters(
            xml, camera_name="cam_overview", width=width, height=height
        )
        cpos = cam_info["pos_m"]
        back = cam_info["back"]
        fovy = float(cam_info["fovy_deg"])

        sp = analyze_xml_spatial(xml)
        non_bg = [
            b
            for k, b in sp.bodies.items()
            if k != "_world_static"
            and not (not b.dynamic and k.lower() in {"table", "desk", "counter", "floor"})
        ]
        if non_bg:
            lx = sum(b.world_center[0] for b in non_bg) / len(non_bg)
            ly = sum(b.world_center[1] for b in non_bg) / len(non_bg)
            lz = sum(b.world_center[2] for b in non_bg) / len(non_bg)
        else:
            lx, ly, lz = cpos[0] - back[0] * 1.0, cpos[1] - back[1] * 1.0, cpos[2] - back[2] * 1.0

        dx, dy, dz = cpos[0] - lx, cpos[1] - ly, cpos[2] - lz
        dist = max(0.25, math.sqrt(dx * dx + dy * dy + dz * dz))
        base_az = math.degrees(math.atan2(dy, dx))
        base_el = max(8.0, min(85.0, math.degrees(math.asin(max(-1.0, min(1.0, dz / dist))))))
        lookat = (lx, ly, lz)

        root = ET.fromstring(xml)
        visual = root.find("visual")
        if visual is None:
            visual = ET.SubElement(root, "visual")
        glob = visual.find("global")
        if glob is None:
            glob = ET.SubElement(visual, "global")
        glob.set("offwidth", str(max(int(glob.get("offwidth", "640")), width)))
        glob.set("offheight", str(max(int(glob.get("offheight", "480")), height)))

        world = root.find("worldbody")
        if world is None:
            return saved

        extra_specs = {
            "left_30": (base_az - 30.0, base_el, dist, fovy),
            "right_30": (base_az + 30.0, base_el, dist, fovy),
            "topdown": (base_az, 88.0, max(0.55, dist * 0.95), max(32.0, fovy)),
        }
        if "main" not in saved:
            extra_specs["main"] = (base_az, base_el, dist, fovy)

        for key, (az_d, el_d, d_m, fv) in extra_specs.items():
            p_xyz, xy = compute_camera_pose(
                lookat=lookat, distance_m=d_m, azimuth_deg=az_d, elevation_deg=el_d
            )
            ET.SubElement(
                world,
                "camera",
                {
                    "name": f"_photo_{key}",
                    "pos": " ".join(f"{v:.5f}" for v in p_xyz),
                    "xyaxes": " ".join(f"{v:.5f}" for v in xy),
                    "fovy": f"{fv:.2f}",
                },
            )

        diag_xml = format_xml(root)
        with verifier_mod._GL_RENDER_LOCK:
            verifier_mod._ensure_offscreen_gl_context(mujoco)
            model = mujoco.MjModel.from_xml_string(diag_xml)
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            renderer = mujoco.Renderer(model, height=height, width=width)
            try:
                for key in extra_specs:
                    renderer.update_scene(data, camera=f"_photo_{key}")
                    rgb = renderer.render()
                    png_bytes = verifier_mod.encode_png(rgb)
                    dest = views_dir / f"{key}.png"
                    dest.write_bytes(png_bytes)
                    saved[key] = {"path": str(dest.resolve()), "width": width, "height": height}
            finally:
                close_fn = getattr(renderer, "close", None)
                if callable(close_fn):
                    close_fn()
    except Exception:
        return saved
    return saved


def _fallback_glb_roundtrip(glb_path: Path, xml: str, *, tol_m: float = 0.02) -> dict[str, Any]:
    """Validate binary glTF 2.0 header, node names, and Z-up <-> Y-up world centers."""
    raw = glb_path.read_bytes()
    magic, version, total_len, json_len = struct.unpack_from("<4sIII", raw, 0)
    if magic != b"glTF" or version != 2 or total_len != len(raw):
        return {
            "consistent": False,
            "matched_bodies": [],
            "missing_bodies": [],
            "max_center_drift_m": float("inf"),
            "has_textures": False,
            "node_count": 0,
        }
    doc = json.loads(raw[20 : 20 + json_len])
    sp = analyze_xml_spatial(xml)
    expected = {k: b for k, b in sp.bodies.items() if k != "_world_static" and b.geoms}
    nodes_by_name = {str(n.get("name", "")): n for n in doc.get("nodes", [])}
    matched = sorted(k for k in expected if k in nodes_by_name)
    missing = sorted(k for k in expected if k not in nodes_by_name)
    max_drift = 0.0
    if not missing and verifier_is_ready():
        import mujoco

        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        for bname in matched:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid <= 0:
                continue
            tr = nodes_by_name[bname].get("translation", [0.0, 0.0, 0.0])
            # Y-up glTF translation [x, z, -y] -> Z-up MJCF [x, -z_gltf, y_gltf]
            zup_from_glb = (float(tr[0]), -float(tr[2]), float(tr[1]))
            mj_pos = tuple(float(v) for v in d.xpos[bid])
            drift = math.dist(zup_from_glb, mj_pos)
            max_drift = max(max_drift, drift)
    return {
        "consistent": (len(missing) == 0) and (max_drift <= tol_m),
        "matched_bodies": matched,
        "missing_bodies": missing,
        "max_center_drift_m": round(max_drift, 6),
        "has_textures": bool(doc.get("images") or doc.get("textures")),
        "node_count": len(doc.get("nodes", [])),
    }


def verifier_is_ready() -> bool:
    from .verifier import is_mujoco_available

    return is_mujoco_available()


def _is_main_proxy_object(name: str, asset_id: str, dynamic: bool) -> bool:
    if not asset_id.startswith("shape:"):
        return False
    low = name.lower()
    if not dynamic and low in {"table", "desk", "counter", "floor", "ground", "wall"}:
        return False
    return any(tok in low for tok in _MAIN_VESSEL_UTENSIL_TOKENS)


def photo_package(
    workspace,
    report,
    output: Path,
    *,
    catalog=None,
    layout: Mapping[str, Any] | None = None,
    render_views: bool = True,
) -> dict[str, Any]:
    """Write a complete 5-artifact review bundle (`scene.xml`, `scene.glb`, `scene_graph.json`, `comparison.png`/`views/`, `quality.json`)."""
    from . import preview_glb as preview_glb_mod
    from .assets import sanitize_mjcf_name

    output.mkdir(parents=True, exist_ok=True)
    quality = report.to_dict()
    proxies = [name for name, (aid, _) in workspace.body_assets.items() if aid.startswith("shape:")]
    sp_analysis = analyze_xml_spatial(workspace.xml) if report.compiled else None
    bodies_map = sp_analysis.bodies if sp_analysis is not None else {}

    proxy_main = [
        name
        for name in proxies
        if _is_main_proxy_object(
            name,
            workspace.body_assets[name][0],
            bodies_map[name].dynamic if name in bodies_map else True,
        )
    ]
    quality["proxies"] = proxies
    quality["proxy_objects"] = proxies
    quality["proxy_main_objects"] = proxy_main
    quality["visual_review"] = "unrated"
    quality["max_visual_grade"] = "medium" if proxy_main else "high"
    quality["visual_grade"] = "capped_by_main_proxy" if proxy_main else "unrated"

    supports = set(report.support_pairs)
    quality["unconfirmed_supports"] = [
        [name, support]
        for name, support in workspace.body_supports.items()
        if (name, support) not in supports
    ]

    ref_sz = reference_size(workspace.reference_images) or {"width": 512, "height": 384}
    rw_target, rh_target = int(ref_sz["width"]), int(ref_sz["height"])

    layout_boxes: dict[str, list[float]] = {}
    anchor_name: str | None = None
    anchor_ref_box: list[float] | None = None
    if isinstance(layout, Mapping):
        cam_cfg = layout.get("camera")
        if isinstance(cam_cfg, Mapping):
            if cam_cfg.get("anchor"):
                anchor_name = sanitize_mjcf_name(str(cam_cfg["anchor"]))
            if (
                isinstance(cam_cfg.get("bbox_norm"), (list, tuple))
                and len(cam_cfg["bbox_norm"]) == 4
            ):
                anchor_ref_box = [float(v) for v in cam_cfg["bbox_norm"]]
                if anchor_name:
                    layout_boxes[anchor_name] = anchor_ref_box
        for it in layout.get("items") or ():
            if (
                isinstance(it, Mapping)
                and it.get("name")
                and isinstance(it.get("bbox_norm"), (list, tuple))
            ):
                if len(it["bbox_norm"]) == 4:
                    layout_boxes[sanitize_mjcf_name(str(it["name"]))] = [
                        float(v) for v in it["bbox_norm"]
                    ]

    if report.compiled:
        try:
            patches: dict[str, bytes] = {}
            if workspace.material_crops and workspace.reference_images:
                import numpy as np

                width, height, raw = decode_image_rgb(workspace.reference_images[0])
                image = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
                for name, (left, top, right, bottom) in workspace.material_crops.items():
                    patch = image[
                        int(top * height) : math.ceil(bottom * height),
                        int(left * width) : math.ceil(right * width),
                    ]
                    if min(patch.shape[:2]) >= 12:
                        lum = patch.mean(axis=2)
                        baseline = max(1.0, lum.mean())
                        light = (lum.mean(0)[None, :] + lum.mean(1)[:, None]) * 0.5
                        gain = np.clip(baseline / np.maximum(light, 1.0), 0.82, 1.18)
                        patch = np.clip(patch * gain[:, :, None], 0, 255).astype(np.uint8)
                    patches[name] = encode_rgb_png(patch.shape[1], patch.shape[0], patch.tobytes())

            export_fn = preview_glb_mod.export_glb
            export_sig = inspect.signature(export_fn)
            export_kwargs: dict[str, Any] = {}
            if "body_assets" in export_sig.parameters:
                export_kwargs["body_assets"] = dict(workspace.body_assets)
            if "catalog" in export_sig.parameters and catalog is not None:
                export_kwargs["catalog"] = catalog
            glb_summary = export_fn(workspace.xml, output / "scene.glb", patches, **export_kwargs)
            if "textured_objects" not in glb_summary:
                glb_summary["textured_objects"] = list(
                    glb_summary.get("proxy_patch_bodies", list(patches))
                )
            quality["glb"] = glb_summary

            roundtrip_fn = getattr(preview_glb_mod, "verify_glb_roundtrip", None)
            if callable(roundtrip_fn):
                quality["glb_roundtrip"] = roundtrip_fn(
                    output / "scene.glb", workspace.xml, tol_m=0.02
                )
            else:
                quality["glb_roundtrip"] = _fallback_glb_roundtrip(
                    output / "scene.glb", workspace.xml, tol_m=0.02
                )
        except (ValueError, RuntimeError, ImportError, OSError) as exc:
            quality["glb_error"] = str(exc)

        try:
            cam_params = extract_camera_parameters(
                workspace.xml, camera_name="cam_overview", width=rw_target, height=rh_target
            )
            quality["camera_params"] = cam_params
            proj_boxes = project_scene_boxes_2d(
                workspace.xml, rw_target, rh_target, camera_name="cam_overview"
            )
            clipped_bodies = sorted(k for k, v in proj_boxes.items() if v.get("clipped"))
            aspect = rw_target / max(1, rh_target)
            comparisons: dict[str, dict[str, float]] = {}
            ious: list[float] = []
            c_errs: list[float] = []
            for bname, ref_b in layout_boxes.items():
                if bname in proj_boxes:
                    iou_val, cerr_val = bbox_iou_and_center_error(
                        proj_boxes[bname]["bbox_norm"], ref_b, aspect=aspect
                    )
                    comparisons[bname] = {"iou": iou_val, "center_error_diag_ratio": cerr_val}
                    ious.append(iou_val)
                    c_errs.append(cerr_val)
                else:
                    comparisons[bname] = {"iou": 0.0, "center_error_diag_ratio": 1.0}
                    ious.append(0.0)
                    c_errs.append(1.0)

            ious_s = sorted(ious)
            c_errs_s = sorted(c_errs)
            anchor_proj_w = (
                proj_boxes[anchor_name]["width_ratio"]
                if anchor_name and anchor_name in proj_boxes
                else None
            )
            anchor_ref_w = (
                round(anchor_ref_box[2] - anchor_ref_box[0], 4) if anchor_ref_box else None
            )
            quality["reprojection"] = {
                "projected_boxes": proj_boxes,
                "clipped_bodies": clipped_bodies,
                "anchor": anchor_name,
                "anchor_projected_width_ratio": anchor_proj_w,
                "anchor_reference_width_ratio": anchor_ref_w,
                "anchor_width_ratio_error": (
                    round(abs(anchor_proj_w - anchor_ref_w), 4)
                    if anchor_proj_w is not None and anchor_ref_w is not None
                    else None
                ),
                "box_comparisons": comparisons,
                "median_iou": ious_s[len(ious_s) // 2] if ious_s else None,
                "median_center_error_diag_ratio": c_errs_s[len(c_errs_s) // 2]
                if c_errs_s
                else None,
            }

            graph = []
            for k, b in bodies_map.items():
                if k == "_world_static":
                    continue
                asset_pair = workspace.body_assets.get(k)
                aid = asset_pair[0] if asset_pair else None
                sc = asset_pair[1] if asset_pair else 1.0
                sup = workspace.body_supports.get(k)
                is_proxy = bool(aid and aid.startswith("shape:"))
                pbox = proj_boxes.get(k, {}).get("bbox_norm")
                unresolved: list[str] = []
                if is_proxy:
                    unresolved.append("approximated_with_parametric_shape_proxy")
                if sup and (k, sup) not in supports:
                    unresolved.append(f"unconfirmed_support:{sup}")
                if k in clipped_bodies:
                    unresolved.append("partially_outside_camera_viewport")
                graph.append(
                    {
                        "name": k,
                        "asset": asset_pair,
                        "asset_id": aid,
                        "scale": sc,
                        "source_kind": (
                            "shape_proxy"
                            if is_proxy
                            else ("library_mesh" if aid else "custom_mjcf")
                        ),
                        "is_proxy": is_proxy,
                        "is_main_proxy": k in proxy_main,
                        "bbox_2d_evidence": {
                            "reference_bbox_norm": layout_boxes.get(k),
                            "projected_bbox_norm": pbox,
                        },
                        "scale_basis": (
                            "annotated_metric_proxy" if is_proxy else "catalog_verified_mesh_scale"
                        ),
                        "support": sup,
                        "support_confirmed": (sup is None) or ((k, sup) in supports),
                        "pos_m": b.world_pos,
                        "rotation": b.world_rotation,
                        "dynamic": b.dynamic,
                        "confidence": 0.72 if is_proxy else 0.92,
                        "unresolved": unresolved,
                    }
                )
            (output / "scene_graph.json").write_text(
                json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf8"
            )
        except (ValueError, KeyError, IndexError) as exc:
            quality["graph_error"] = str(exc)

    views_meta: dict[str, Any] = {}
    if render_views and report.compiled:
        main_view = next(
            (v for v in report.renders if v["camera"] == "cam_overview"),
            report.renders[0] if report.renders else None,
        )
        main_b64 = main_view.get("png_base64") if main_view else None
        if report.renders:
            views_meta.update(
                _render_diagnostic_views(
                    workspace.xml,
                    output / "views",
                    width=rw_target,
                    height=rh_target,
                    main_png_base64=main_b64,
                )
            )
        if workspace.reference_images and "reprojection" in quality:
            try:
                overlay_boxes: list[dict[str, Any]] = []
                for bname, pinfo in quality["reprojection"]["projected_boxes"].items():
                    if pinfo.get("is_background_support"):
                        continue
                    overlay_boxes.append(
                        {
                            "bbox_norm": pinfo["bbox_norm"],
                            "label": f"3D:{bname}",
                            "rgb": (36, 214, 148),
                            "dashed": False,
                        }
                    )
                for bname, rbox in layout_boxes.items():
                    overlay_boxes.append(
                        {
                            "bbox_norm": rbox,
                            "label": f"REF:{bname}",
                            "rgb": (255, 188, 42),
                            "dashed": True,
                        }
                    )
                ov_dir = output / "views"
                ov_dir.mkdir(parents=True, exist_ok=True)
                ov_path = ov_dir / "reprojection_overlay.png"
                ov_bytes = _draw_overlay_png(
                    workspace.reference_images[0],
                    overlay_boxes,
                    target_long_side=max(rw_target, rh_target),
                )
                ov_path.write_bytes(ov_bytes)
                views_meta["reprojection_overlay"] = {"path": str(ov_path.resolve())}
            except (OSError, ValueError) as exc:
                quality["overlay_error"] = str(exc)
    if views_meta:
        quality["views"] = views_meta

    if report.renders and workspace.reference_images:
        try:
            import numpy as np

            w, h, rgb = decode_image_rgb(workspace.reference_images[0])
            view = next(
                (v for v in report.renders if v["camera"] == "cam_overview"), report.renders[0]
            )
            rw, rh, render_bytes = decode_image_rgb(base64.b64decode(view["png_base64"]))
            ref = np.frombuffer(rgb, np.uint8).reshape(h, w, 3)
            ref = ref[np.arange(rh)[:, None] * h // rh, np.arange(rw) * w // rw]
            pair = np.concatenate(
                [
                    ref,
                    np.full((rh, 6, 3), 30, dtype=np.uint8),
                    np.frombuffer(render_bytes, np.uint8).reshape(rh, rw, 3),
                ],
                1,
            )
            (output / "comparison.png").write_bytes(
                encode_rgb_png(pair.shape[1], rh, pair.tobytes())
            )
        except (ImportError, ValueError, OSError) as exc:
            quality["comparison_error"] = str(exc)

    quality_disk = dict(quality)
    if "renders" in quality_disk:
        quality_disk["renders"] = [
            {k: v for k, v in item.items() if k != "png_base64"}
            for item in quality.get("renders", [])
        ]
    (output / "quality.json").write_text(
        json.dumps(quality_disk, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return quality


def _center(box):
    left, top, right, bottom = map(float, box)
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("Expected normalized [left,top,right,bottom]")
    return (left + right) / 2, (top + bottom) / 2


def _project_items(items, camera, size, catalog):
    """Convert image annotations into support coordinates; preserve manual metric layouts."""
    by_name = {item["name"]: item for item in items}
    anchor = by_name[camera["anchor"]]
    boxes = {i["name"]: i["bbox_norm"] for i in items if i.get("bbox_norm")}
    boxes[camera["anchor"]] = camera["bbox_norm"]
    for box in boxes.values():
        _center(box)
    left, top, right, bottom = camera["bbox_norm"]
    aspect = size.get("width", 512) / size.get("height", 384)
    ratio = (bottom - top) / ((right - left) * aspect)
    angle = math.radians(camera.get("elevation_deg", math.degrees(math.asin(min(0.995, ratio)))))
    if not 5 <= math.degrees(angle) <= 88 or not 10 <= camera.get("fovy", 36) <= 120:
        raise ValueError("Invalid tabletop elevation_deg or fovy")
    tan_half = math.tan(math.radians(camera.get("fovy", 36) / 2))
    az = math.radians(camera.get("azimuth_deg", -90))
    rx, ry = -math.sin(az), math.cos(az)
    entry = catalog.get(anchor["asset_id"])
    sx, sy = entry.bbox_m[:2]
    span = sx if math.isclose(sx, sy, rel_tol=0.05) else abs(rx) * sx + abs(ry) * sy
    depth = span * anchor.get("scale", 1) / (right - left) / (2 * aspect * tan_half)
    ref_height = depth * (math.sin(angle) - (1 - top - bottom) * tan_half * math.cos(angle))

    def plane_point(box, dz):
        u, v = _center(box)
        tilt = (1 - 2 * v) * tan_half
        divisor = math.sin(angle) - tilt * math.cos(angle)
        if divisor <= 1e-4 or dz >= ref_height:
            raise ValueError("Object above horizon: provide surface_uv or correct camera elevation")
        d = (ref_height - dz) / divisor
        return (2 * u - 1) * aspect * tan_half * d, (math.cos(angle) + tilt * math.sin(angle)) * d

    def half_height(item):
        return catalog.get(item["asset_id"]).bbox_m[2] * item.get("scale", 1) / 2

    # An unobserved table centre cannot be deduced from a crop. Use the anchor as its origin.
    for item in items:
        name = item["name"]
        support = item.get("support")
        if (
            not support
            or name not in boxes
            or any(item.get(k) is not None for k in ("pos", "surface_uv", "surface_xy"))
        ):
            continue
        parent = by_name.get(support)
        if parent and (
            catalog.get(parent["asset_id"]).cavity
            or item.get("relation") in ("lean_on", "inside", "pack_inside")
        ):
            if support in boxes:
                x, y = _center(boxes[name])
                px, py = _center(boxes[support])
                xmin, ymin, xmax, ymax = boxes[support]
                item["surface_uv"] = [
                    max(-1, min(1, 2 * (x - px) / (xmax - xmin))),
                    max(-1, min(1, 2 * (py - y) / (ymax - ymin))),
                ]
            continue
        if support == anchor.get("support"):
            origin = boxes[camera["anchor"]]
            dz = half_height(item) - half_height(anchor)
        elif support in boxes:
            origin = boxes[support]
            dz = half_height(item) + half_height(parent)
        else:
            continue
        x0, y0 = plane_point(origin, 0)
        x, y = plane_point(boxes[name], dz)
        theta = math.radians(parent.get("yaw_deg", 0) if parent else 0)
        dx, dy = (x - x0) * rx - (y - y0) * ry, (x - x0) * ry + (y - y0) * rx
        item["surface_xy"] = [
            dx * math.cos(theta) + dy * math.sin(theta),
            dy * math.cos(theta) - dx * math.sin(theta),
        ]


def _build_photo(
    image: Path,
    layout: dict,
    output: Path,
    catalog=None,
    required_dynamic=(),
    *,
    render: bool = True,
):
    """Run an annotated photo layout through the same agent tools, without an LLM call."""
    from .assets import sanitize_mjcf_name
    from .tools import SceneToolbox, SceneWorkspace

    items = [dict(item) for item in layout["items"]]
    if any("items" in item or "asset_id" not in item or "name" not in item for item in items):
        raise ValueError("Expected a flat list of named assets")
    names = [sanitize_mjcf_name(item["name"]) for item in items]
    if not names or len(names) != len(set(names)):
        raise ValueError("Each annotated item needs a unique name")
    if layout["camera"].get("anchor") not in names:
        raise ValueError("Camera anchor must name an item")
    if any(not isinstance(i.get("support", "floor"), str) for i in items):
        raise ValueError("Support names must be strings")
    if not image.is_file():
        raise FileNotFoundError(image)
    ws = SceneWorkspace(
        xml=photo_base(),
        reference_images=(image,),
        render_root=output / "views_verify",
        required_dynamic=tuple(
            set(required_dynamic) | {n for n, i in zip(names, items) if i.get("dynamic", True)}
        ),
    )
    tools = SceneToolbox(workspace=ws, catalog=catalog)
    cam = layout["camera"]
    if any(i.get("bbox_norm") for i in items):
        _project_items(items, cam, reference_size([image]), tools.catalog)
    for name, params in [
        (
            "configure_camera",
            {
                "azimuth_deg": cam.get("azimuth_deg", -90),
                "elevation_deg": cam.get("elevation_deg", 40),
            },
        ),
        ("insert_asset", {"items": items, "settle": True}),
        ("configure_camera", layout["camera"]),
        ("verify_xml", {"render": bool(render), "settle_steps": 300}),
    ]:
        result, _ = tools.execute(name, params)
        if not result.get("ok"):
            raise ValueError(f"{name}: {result}")
    return ws, tools.catalog


def assemble_photo(
    image: Path,
    layout: dict,
    output: Path,
    catalog=None,
    required_dynamic=(),
    *,
    render: bool = True,
) -> dict:
    from .mjcf import write_xml_atomic

    ws, resolved_cat = _build_photo(image, layout, output, catalog, required_dynamic, render=render)
    write_xml_atomic(output / "scene.xml", ws.xml)
    return photo_package(
        ws,
        ws.last_verification,
        output,
        catalog=resolved_cat,
        layout=layout,
        render_views=bool(render),
    )


def infer_layout(image: Path, client, catalog, *, review=None) -> dict:
    """One multimodal turn, then reuse the deterministic layout path."""
    from copy import deepcopy

    from .image_ops import crop_and_annotate_image
    from .llm import bytes_to_data_url, image_to_data_url
    from .tools import TOOL_SCHEMAS

    url, _ = image_to_data_url(image)
    schemas = {
        s["function"]["name"]: s["function"]["parameters"]["properties"] for s in TOOL_SCHEMAS
    }
    items = deepcopy(schemas["insert_asset"]["items"])
    fields = items["items"]["properties"]
    fields.pop("surface_xy", None)
    fields.pop("dynamic", None)
    items["items"]["required"] = ["asset_id", "name", "role", "bbox_norm"]
    fields["bbox_norm"] = schemas["configure_camera"]["bbox_norm"]
    fields["role"] = {"type": "string", "enum": ["fixture", "movable"]}
    tool = {
        "type": "function",
        "function": {
            "name": "plan_photo",
            "description": "Describe the entire photo in one layout.",
            "parameters": {
                "type": "object",
                "required": ["items", "camera"],
                "properties": {
                    "items": items,
                    "camera": {
                        "type": "object",
                        "required": ["anchor", "bbox_norm"],
                        "properties": {
                            k: schemas["configure_camera"][k]
                            for k in ("anchor", "bbox_norm", "elevation_deg", "azimuth_deg", "fovy")
                        },
                    },
                },
            },
        },
    }
    inventory = [
        {"asset_id": a.asset_id, "size_m": a.bbox_m, **({"cavity": a.cavity} if a.cavity else {})}
        for a in catalog.list_all()
        if a.has_mesh_geometry
    ]
    prompt = """Call plan_photo once. Identify the actual supports, furniture and objects in the photo.
    Do not invent a table. Order items by support, parents first. Use persistent unique ASCII names.
    Give each item bbox_norm=[left,top,right,bottom] in normalized full-image coordinates, and
    role=fixture for fixed structure or movable for loose objects. Use support=floor or an earlier name.
    Give the main horizontal anchor's box, elevation_deg and azimuth_deg (-90 front, -45 front right).
    Use a dominant plate or a horizontal support as anchor. Use a single root support when appropriate.
    For contents use relation=pack_inside/inside, for leaning utensils lean_on. Use bbox_norm or
    surface_uv=[u,v] relative to the parent (-1 left/near, +1 right/far); do not guess metric offsets.
    Use pos only for a free-standing root. Prefer library meshes for containers. For missing objects use
    shape:box:WxDxH, shape:ellipsoid:WxDxH, shape:cylinder:DxDxH (numeric full extents in meters).
    Use rgba in 0..1. material_crop is a small clean swatch, not the entire object. Mesh sizes and wells: """
    content = [
        {"type": "text", "text": prompt + json.dumps(inventory)},
        {"type": "image_url", "image_url": {"url": url}},
    ]
    if review:
        layout, feedback, render = review
        content.append(
            {
                "type": "text",
                "text": "Review the previous layout against the original. "
                + "Return only changed or missing complete items by name and the camera. Empty items accepts the scene. "
                + "Never freeze a movable object or change its identity. If previous layout is null, return a full plan. "
                + json.dumps({"layout": layout, "verification": feedback}, ensure_ascii=False),
            }
        )
        if render:
            content.extend(
                [
                    {"type": "text", "text": "Current simulated view:"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + render}},
                ]
            )
        if layout and (box := layout.get("camera", {}).get("bbox_norm")):
            try:
                _center(box)
                crop = crop_and_annotate_image(image, box, target_long_side=448)
                content.extend(
                    [
                        {
                            "type": "text",
                            "text": "Original anchor detail with normalized UV ruler:",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": bytes_to_data_url(crop["png_bytes"])},
                        },
                    ]
                )
            except (ValueError, TypeError, IndexError):
                pass
    response = client.chat([{"role": "user", "content": content}], tools=[tool])
    if len(response.tool_calls) != 1 or response.tool_calls[0].name != "plan_photo":
        raise ValueError("Expected one plan_photo tool call")
    return response.tool_calls[0].arguments


def _merge_review(previous, patch):
    """Keep untouched IDs and lock mobility before proposals are simulated."""
    if not isinstance(patch, dict) or not isinstance(patch.get("items"), list):
        raise ValueError("plan_photo requires an items array")
    items = {i["name"]: i for i in previous["items"]} if previous else {}
    changed = set()
    for raw in patch["items"]:
        item = dict(raw)
        name = item["name"]
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(item.get("asset_id"), str)
        ):
            raise ValueError("Expected named items with string asset_id")
        if name in changed:
            raise ValueError(f"Duplicate object: {name}")
        changed.add(name)
        old = items.get(name, {})
        if (
            old.get("dynamic")
            or item.get("role") == "movable"
            or item.get("support") not in (None, "floor")
        ):
            item["dynamic"] = True
        else:
            item["dynamic"] = item.get("role") != "fixture"
        item.pop("surface_xy", None)
        if item.get("support"):
            item.pop("pos", None)
        items[name] = item
    # A repair can introduce a new parent of an existing body. Keep stable order within each level.
    ordered = []
    while items:
        ready = [n for n, i in items.items() if i.get("support") not in items]
        if not ready:
            raise ValueError("Cyclic support chain")
        ordered.extend(items.pop(n) for n in ready)
    camera = patch.get("camera") or (previous or {}).get("camera")
    if not ordered or not isinstance(camera, dict) or not camera.get("anchor"):
        raise ValueError("A named anchor and a non-empty object list are required")
    return {"items": ordered, "camera": camera}


def _projection_feedback(xml, layout, size):
    """Approximate projected body centres in the same camera as the first review image."""
    from .assets import sanitize_mjcf_name

    cam = ET.fromstring(xml).find("worldbody/camera[@name='cam_overview']")
    pos = list(map(float, cam.get("pos").split()))
    axes = list(map(float, cam.get("xyaxes").split()))
    right, up = axes[:3], axes[3:]
    back = [
        right[(i + 1) % 3] * up[(i + 2) % 3] - right[(i + 2) % 3] * up[(i + 1) % 3]
        for i in range(3)
    ]
    span = 2 * math.tan(math.radians(float(cam.get("fovy", "45")) / 2))
    aspect = size.get("width", 512) / size.get("height", 384)
    bodies = analyze_xml_spatial(xml).bodies
    offsets = {}
    for item in layout["items"]:
        if not item.get("bbox_norm") or not item.get("dynamic", True):
            continue
        body = bodies[sanitize_mjcf_name(item["name"])]
        delta = [p - c for p, c in zip(body.world_center, pos)]
        depth = -sum(a * b for a, b in zip(delta, back))
        if depth <= 0:
            offsets[item["name"]] = [1.0, 1.0]
            continue
        x, y = _center(item["bbox_norm"])
        dx = 0.5 + sum(a * b for a, b in zip(delta, right)) / (depth * span * aspect) - x
        dy = 0.5 - sum(a * b for a, b in zip(delta, up)) / (depth * span) - y
        offsets[item["name"]] = [round(dx, 4), round(dy, 4)]
    return offsets


def reconstruct_photo(
    image: Path,
    client,
    catalog,
    output: Path,
    *,
    max_turns=2,
    required_dynamic=(),
    render: bool = True,
):
    """One plan, a visual review and at most one optional repair. No model-selected output paths."""
    from .mjcf import write_xml_atomic

    if not 1 <= max_turns <= 3:
        raise ValueError("Expected 1..3 photo turns")
    output.mkdir(parents=True, exist_ok=True)
    previous = review = best = None
    history = []
    for turn in range(1, max_turns + 1):
        record = {"turn": turn}
        history.append(record)
        try:
            patch = infer_layout(image, client, catalog, review=review)
            proposal = _merge_review(previous, patch)
            if previous == proposal and best is not None:
                record["unchanged"] = True
                break
            previous = proposal
            record["layout"] = proposal
            ws, _ = _build_photo(
                image,
                proposal,
                output / f"attempt_{turn}",
                catalog,
                required_dynamic,
                render=render,
            )
            result = ws.last_verification
            feedback = {
                k: v for k, v in result.to_dict().items() if k not in ("renders", "xml_sha256")
            }
            offsets = (
                _projection_feedback(ws.xml, proposal, reference_size([image]))
                if result.compiled
                else {}
            )
            feedback["center_offsets_right_down"] = offsets
            record["verification"] = feedback
            rendered = result.renders[0]["png_base64"] if result.renders else None
            review = (proposal, feedback, rendered)
            rank = (
                result.settled_stable,
                result.compiled,
                bool(rendered),
                -len(result.failure_reasons),
                result.score,
                len(offsets),
                -sum(math.hypot(*offset) for offset in offsets.values()),
            )
            if best is None or rank >= best[0]:
                best = (rank, ws, proposal, turn)
            if (
                turn >= 2
                and result.settled_stable
                and (rendered or not render or result.render_error)
            ):
                break
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            record["error"] = str(exc)[:1800]
            review = (previous, {"error": record["error"]}, None)
        except (RuntimeError, OSError) as exc:
            if not best:
                raise
            record["error"] = type(exc).__name__
            break
    (output / "attempts.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf8"
    )
    if not best:
        return {
            "settled_stable": False,
            "turns": len(history),
            "error": history[-1].get("error", "No valid layout"),
        }
    _, ws, layout, turn = best
    (output / "layout.json").write_text(
        json.dumps(layout, indent=2, ensure_ascii=False), encoding="utf8"
    )
    write_xml_atomic(output / "scene.xml", ws.xml)
    report = photo_package(
        ws,
        ws.last_verification,
        output,
        catalog=catalog,
        layout=layout,
        render_views=bool(render),
    )

    first_rec = history[0]
    first_ver = first_rec.get("verification") or {}
    sel_ver = history[turn - 1].get("verification") or {}
    first_offsets = first_ver.get("center_offsets_right_down") or {}
    sel_offsets = sel_ver.get("center_offsets_right_down") or {}
    report["turn_progression"] = {
        "first_turn": {
            "compiled": first_ver.get("compiled", False),
            "settled_stable": first_ver.get("settled_stable", False),
            "score": first_ver.get("score", 0.0),
            "free_body_count": first_ver.get("free_body_count", 0),
            "mean_center_offset": (
                round(sum(math.hypot(*v) for v in first_offsets.values()) / len(first_offsets), 4)
                if first_offsets
                else None
            ),
            "error": first_rec.get("error"),
        },
        "selected_turn": {
            "turn": turn,
            "compiled": sel_ver.get("compiled", False),
            "settled_stable": sel_ver.get("settled_stable", False),
            "score": sel_ver.get("score", 0.0),
            "free_body_count": sel_ver.get("free_body_count", 0),
            "mean_center_offset": (
                round(sum(math.hypot(*v) for v in sel_offsets.values()) / len(sel_offsets), 4)
                if sel_offsets
                else None
            ),
        },
    }
    report.update(
        selected_turn=turn,
        turns=len(history),
        center_offsets_right_down=sel_offsets,
    )
    (output / "quality.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return report
