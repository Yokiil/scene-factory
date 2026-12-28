"""Reference-image framing, multi-view packaging, and reprojection diagnostics for tabletop scenes."""

from __future__ import annotations

import base64
import inspect
import json
import math
import re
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

_TRAILING_NAME_MODIFIERS = frozenset(
    {
        "left",
        "right",
        "front",
        "rear",
        "back",
        "center",
        "middle",
        "top",
        "bottom",
        "upper",
        "lower",
        "small",
        "mini",
        "big",
        "large",
        "main",
        "primary",
        "secondary",
        "white",
        "black",
        "blue",
        "red",
        "green",
        "yellow",
        "cream",
        "brown",
        "beige",
        "tan",
        "gold",
        "silver",
        "pink",
        "orange",
        "purple",
        "gray",
        "grey",
        "teal",
        "floral",
        "ceramic",
        "porcelain",
        "wood",
        "wooden",
        "metal",
        "steel",
        "glass",
        "clean",
        "open",
        "filled",
        "empty",
    }
)

_NON_VESSEL_HEAD_NOUNS = frozenset(
    {
        "coffee",
        "latte",
        "espresso",
        "cappuccino",
        "americano",
        "tea",
        "milk",
        "water",
        "juice",
        "foam",
        "crema",
        "liquid",
        "drink",
        "beverage",
        "sauce",
        "dip",
        "jam",
        "butter",
        "ketchup",
        "mayo",
        "filling",
        "fill",
        "food",
        "meal",
        "bread",
        "bun",
        "toast",
        "roll",
        "baguette",
        "croissant",
        "brioche",
        "sourdough",
        "egg",
        "yolk",
        "omelet",
        "omelette",
        "bacon",
        "meat",
        "ham",
        "sausage",
        "hashbrown",
        "potato",
        "patty",
        "fritter",
        "rosti",
        "tomato",
        "sandwich",
        "pastry",
        "cake",
        "tart",
        "crumble",
        "cobbler",
        "icecream",
        "scoop",
        "gelato",
        "berry",
        "fruit",
        "cherry",
        "physalis",
        "leaf",
        "garnish",
        "herb",
        "mint",
        "pancake",
        "waffle",
        "napkin",
        "cloth",
        "tissue",
        "towel",
        "mat",
        "placemat",
        "coaster",
        "fork",
        "tray",
        "board",
        "holder",
        "stand",
        "rack",
        "menu",
        "magazine",
        "card",
        "book",
        "brochure",
        "sign",
        "handle",
        "rim",
        "lid",
        "edge",
        "base",
        "table",
        "tabletop",
        "desk",
        "counter",
        "floor",
        "ground",
        "surface",
        "deck",
        "bench",
        "wall",
        "chair",
    }
)

_BG_SUPPORT_TOKENS = ("table", "desk", "counter", "floor", "ground", "surface", "deck", "bench")


def _parse_vessel_utensil_semantics(name: str) -> tuple[str | None, bool]:
    """Return `(catalog_category_hint, require_cavity)` if `name` denotes a rigid vessel/utensil."""
    toks = re.findall(r"[a-z]+", name.lower())
    if not toks:
        return None, False
    for prep in ("in", "inside", "on", "within"):
        if prep in toks:
            idx = toks.index(prep)
            if idx > 0:
                toks = toks[:idx]
                break
    tok_set = set(toks)
    head_idx = len(toks) - 1
    while head_idx > 0 and toks[head_idx] in _TRAILING_NAME_MODIFIERS:
        head_idx -= 1
    head = toks[head_idx]
    if head in _NON_VESSEL_HEAD_NOUNS:
        return None, False
    if head in {"plate", "saucer", "dish", "platter"}:
        if tok_set & {"bowl", "ramekin"}:
            return "bowl", True
        return "plate", True
    if head in {"bowl", "ramekin"}:
        return "bowl", True
    if head in {"mug", "cup", "teacup", "goblet"}:
        if tok_set & {"sauce", "dip", "condiment", "ramekin", "butter", "jam"}:
            return "bowl", True
        return "mug", True
    if head in {"spoon", "teaspoon", "tablespoon", "ladle"}:
        return "wooden_spoon", False
    if head == "knife":
        return "kitchen_knife", False
    if head in {"pan", "skillet"}:
        return "frying_pan", False
    if head == "pot":
        return "pot", False
    if head in {"kettle", "teapot"}:
        return "electric_kettle", False
    if head == "bottle":
        return "bottle", False
    return None, False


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
    """Estimate elevation from a round rim, then refine distance & lookat via 3D pinhole reprojection."""
    from .mjcf import compute_camera_pose

    left, top, right, bottom = map(float, options["bbox_norm"])
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("bbox_norm must be [left, top, right, bottom] in 0..1")
    sp = analyze_xml_spatial(xml)
    anchor_name = options["anchor"]
    body = sp.bodies[anchor_name]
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
    lx, ly, lz = x - dx * rx + dy * ry, y - dx * ry - dy * rx, z

    # Closed-loop 3D silhouette pinhole calibration so wide/deep anchors match target width & center
    pts = _sample_body_world_points(xml).get(anchor_name) or [
        (px, py, pz)
        for px in (body.aabb_min[0], body.aabb_max[0])
        for py in (body.aabb_min[1], body.aabb_max[1])
        for pz in (body.aabb_min[2], body.aabb_max[2])
    ]
    if pts:
        target_w = right - left
        target_cx = 0.5 * (left + right)
        target_cy = 0.5 * (top + bottom)
        span_y = 2.0 * math.tan(math.radians(fovy * 0.5))
        u0 = v0 = 0.0
        u1 = v1 = 1.0
        cr = (rx, ry, 0.0)
        cu = (0.0, 0.0, 1.0)
        d_ref = depth
        for _ in range(15):
            cpos, xyaxes = compute_camera_pose(
                lookat=(lx, ly, lz),
                distance_m=distance,
                azimuth_deg=azimuth,
                elevation_deg=angle,
            )
            cr = xyaxes[:3]
            cu = xyaxes[3:]
            cb = (
                cr[1] * cu[2] - cr[2] * cu[1],
                cr[2] * cu[0] - cr[0] * cu[2],
                cr[0] * cu[1] - cr[1] * cu[0],
            )
            us: list[float] = []
            vs: list[float] = []
            depths: list[float] = []
            for p in pts:
                dx_p, dy_p, dz_p = p[0] - cpos[0], p[1] - cpos[1], p[2] - cpos[2]
                dp = -(dx_p * cb[0] + dy_p * cb[1] + dz_p * cb[2])
                if dp <= 1e-4:
                    continue
                depths.append(dp)
                us.append(
                    0.5 + (dx_p * cr[0] + dy_p * cr[1] + dz_p * cr[2]) / (dp * span_y * aspect)
                )
                vs.append(0.5 - (dx_p * cu[0] + dy_p * cu[1] + dz_p * cu[2]) / (dp * span_y))
            if not us:
                break
            u0, u1 = min(us), max(us)
            v0, v1 = min(vs), max(vs)
            pw = max(1e-4, u1 - u0)
            pcx = 0.5 * (u0 + u1)
            pcy = 0.5 * (v0 + v1)
            d_ref = sum(depths) / len(depths)
            if abs(pw - target_w) < 7e-4 and math.hypot(pcx - target_cx, pcy - target_cy) < 7e-4:
                break
            step_r = (pcx - target_cx) * d_ref * span_y * aspect
            step_u = -(pcy - target_cy) * d_ref * span_y
            lx += 0.9 * (cr[0] * step_r + cu[0] * step_u)
            ly += 0.9 * (cr[1] * step_r + cu[1] * step_u)
            lz += 0.9 * (cr[2] * step_r + cu[2] * step_u)
            distance = max(0.15, distance * ((pw / target_w) ** 0.88))

        # Keep unclipped foreground anchors strictly within viewport margins
        if left > 0.015 and right < 0.985 and top > 0.015 and bottom < 0.985:
            dv_fix = 0.0
            if v1 - v0 <= 0.97:
                if v0 < 0.005:
                    dv_fix = 0.008 - v0
                elif v1 > 0.995:
                    dv_fix = 0.992 - v1
            if abs(dv_fix) > 1e-5:
                step_u = dv_fix * d_ref * span_y
                lx += cu[0] * step_u
                ly += cu[1] * step_u
                lz += cu[2] * step_u
            elif v0 < -0.004 or v1 > 1.004:
                distance = max(0.15, distance * min(1.06, max(1.0, (v1 - v0) / 0.975)))

    return dict(
        name=options.get("name", "cam_overview"),
        azimuth_deg=azimuth,
        lookat=[lx, ly, lz],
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
        is_bg_support = (not binfo.dynamic) and (_parse_vessel_utensil_semantics(bname)[0] is None)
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
    if not dynamic and any(
        tok in low
        for tok in (
            "table",
            "desk",
            "counter",
            "floor",
            "ground",
            "wall",
            "surface",
            "deck",
            "bench",
        )
    ):
        return False
    cat_hint, _ = _parse_vessel_utensil_semantics(name)
    return cat_hint is not None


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


def _upgrade_main_vessel_proxies(items: list[dict[str, Any]], catalog: Any) -> None:
    """Upgrade `shape:*` main vessels/utensils to verified library meshes via `rank_candidates`."""
    for item in items:
        aid = str(item.get("asset_id", ""))
        dyn = bool(item.get("dynamic", item.get("role") != "fixture"))
        # Stabilize razor-thin upright dynamic `shape:box:WxDxH` proxies (e.g. tent-card menus/books)
        if dyn and aid.startswith("shape:box:"):
            try:
                bx, by, bz = catalog.get(aid).bbox_m
                h_min = min(bx, by)
                h_max = max(bx, by)
                if bz > 2.6 * h_min and h_min < 0.05:
                    stable_min = min(h_max, max(0.045, 0.34 * bz))
                    if bx <= by:
                        bx = max(bx, stable_min)
                    else:
                        by = max(by, stable_min)
                    item["asset_id"] = f"shape:box:{bx:.3f}x{by:.3f}x{bz:.3f}"
                    aid = item["asset_id"]
            except (KeyError, ValueError):
                pass
        name = str(item.get("name", ""))
        if not _is_main_proxy_object(name, aid, dyn):
            continue
        cat_hint, req_cavity = _parse_vessel_utensil_semantics(name)
        if not cat_hint:
            continue
        try:
            target_bbox = catalog.get(aid).bbox_m
        except (KeyError, ValueError):
            continue
        ranked = catalog.rank_candidates(
            f"{name} {cat_hint}",
            category=cat_hint,
            target_bbox_m=target_bbox,
            require_cavity=req_cavity,
            top_k=3,
        )
        if not ranked:
            ranked = catalog.rank_candidates(
                f"{name} {cat_hint}",
                category=None,
                target_bbox_m=target_bbox,
                require_cavity=req_cavity,
                top_k=3,
            )
        if not ranked:
            continue
        cand = ranked[0]
        mbx, mby, mbz = cand["bbox_m"]
        wx, wy, wz = target_bbox
        cur_sc = float(item.get("scale", 1.0))
        if cat_hint in {"plate", "bowl", "mug"}:
            raw_sc = (0.5 * (wx + wy)) / max(1e-4, 0.5 * (mbx + mby))
        else:
            raw_sc = max(wx, wy, wz) / max(1e-4, max(mbx, mby, mbz))
        item["asset_id"] = cand["asset_id"]
        item["scale"] = round(max(0.24, min(1.75, raw_sc * cur_sc)), 4)
        item["_auto_upgraded"] = True


def _normalize_cup_saucer_topology(items: list[dict[str, Any]]) -> None:
    """Pair co-located movable mugs/cups onto saucers/coasters, prevent spoon crowding, and toposort."""
    from .assets import sanitize_mjcf_name

    if not any(i.get("bbox_norm") for i in items):
        return

    by_clean = {sanitize_mjcf_name(str(i["name"])): i for i in items}
    plate_widths: list[float] = []
    for cname, it in by_clean.items():
        dyn = bool(it.get("dynamic", it.get("role") != "fixture"))
        ib = it.get("bbox_norm")
        if dyn and isinstance(ib, (list, tuple)) and len(ib) == 4:
            cat_h, _ = _parse_vessel_utensil_semantics(cname)
            if cat_h == "plate":
                plate_widths.append(float(ib[2]) - float(ib[0]))
    max_plate_w = max(plate_widths, default=0.0)

    saucers: list[tuple[str, dict[str, Any], list[float]]] = []
    for cname, it in by_clean.items():
        dyn = bool(it.get("dynamic", it.get("role") != "fixture"))
        ib = it.get("bbox_norm")
        if not dyn or not (isinstance(ib, (list, tuple)) and len(ib) == 4):
            continue
        bx = [float(v) for v in ib]
        bw = bx[2] - bx[0]
        if bw <= 0.02:
            continue
        toks = set(re.findall(r"[a-z]+", cname.lower()))
        cat_h, _ = _parse_vessel_utensil_semantics(cname)
        is_saucer = bool(toks & {"saucer", "coaster", "underplate"}) or (
            cat_h == "plate" and max_plate_w > 0.0 and bw <= 0.78 * max_plate_w
        )
        if is_saucer:
            saucers.append((cname, it, bx))

    occupied_saucers: set[str] = set()
    if saucers:
        saucer_set = {sc for sc, _, _ in saucers}
        for cname, it in by_clean.items():
            dyn = bool(it.get("dynamic", it.get("role") != "fixture"))
            ib = it.get("bbox_norm")
            if not dyn or not (isinstance(ib, (list, tuple)) and len(ib) == 4):
                continue
            cat_h, _ = _parse_vessel_utensil_semantics(cname)
            if cat_h != "mug":
                continue
            cur_sup = sanitize_mjcf_name(str(it.get("support") or ""))
            if cur_sup in saucer_set:
                occupied_saucers.add(cur_sup)
                continue
            if it.get("surface_xy") is not None:
                continue
            mx0, my0, mx1, my1 = map(float, ib)
            mw = max(1e-4, mx1 - mx0)
            mcx = 0.5 * (mx0 + mx1)
            best_s: tuple[float, str, dict[str, Any]] | None = None
            for sc_name, s_it, (sx0, sy0, sx1, sy1) in saucers:
                if sc_name == cname:
                    continue
                # Avoid cycles if saucer somehow claimed mug as support
                if sanitize_mjcf_name(str(s_it.get("support") or "")) == cname:
                    continue
                sw = sx1 - sx0
                ov_x = min(mx1, sx1) - max(mx0, sx0)
                if ov_x < 0.52 * mw or sw < 0.68 * mw or sw > 2.6 * mw:
                    continue
                if not (sy0 - 0.04 <= my1 <= sy1 + 0.06 and my0 <= sy1 + 0.02):
                    continue
                dist_x = abs(mcx - 0.5 * (sx0 + sx1))
                if best_s is None or dist_x < best_s[0]:
                    best_s = (dist_x, sc_name, s_it)
            if best_s is not None:
                _, sc_name, s_it = best_s
                it["support"] = s_it["name"]
                it["relation"] = "inside"
                it.pop("surface_uv", None)
                it.pop("pos", None)
                occupied_saucers.add(sc_name)

    # Keep elongated utensils off occupied small saucers so mug sits centered & lifts cleanly
    if occupied_saucers:
        for cname, it in by_clean.items():
            if it.get("surface_xy") is not None:
                continue
            cur_sup = sanitize_mjcf_name(str(it.get("support") or ""))
            if cur_sup not in occupied_saucers:
                continue
            cat_h, _ = _parse_vessel_utensil_semantics(cname)
            toks = set(re.findall(r"[a-z]+", cname.lower()))
            if cat_h in {"wooden_spoon", "kitchen_knife"} or "fork" in toks:
                s_it = by_clean[cur_sup]
                s_parent = s_it.get("support") or "floor"
                it["support"] = s_parent
                it["relation"] = "on"
                it.pop("surface_uv", None)

    # Ensure parents always precede children after support normalization
    pending = {sanitize_mjcf_name(str(i["name"])): i for i in items}
    ordered: list[dict[str, Any]] = []
    while pending:
        ready = [
            k
            for k, it in pending.items()
            if not it.get("support")
            or str(it.get("support")).strip().lower() == "floor"
            or sanitize_mjcf_name(str(it["support"])) not in pending
        ]
        if not ready:
            ordered.extend(pending.values())
            break
        for k in ready:
            ordered.append(pending.pop(k))
    items[:] = ordered


def _select_calibration_anchor(
    items: list[dict[str, Any]],
    camera: dict[str, Any],
    catalog: Any,
) -> dict[str, Any]:
    """Ensure `camera['anchor']` points to an unclipped foreground rigid vessel/tray when available."""
    from .assets import sanitize_mjcf_name

    cam = dict(camera)
    by_clean = {sanitize_mjcf_name(str(i["name"])): i for i in items}
    raw_anc = sanitize_mjcf_name(str(cam.get("anchor", ""))) if cam.get("anchor") else ""
    if raw_anc and raw_anc in by_clean:
        cam["anchor"] = raw_anc
    elif raw_anc and isinstance(cam.get("bbox_norm"), (list, tuple)) and len(cam["bbox_norm"]) == 4:
        # Recover minor naming drift (e.g. 'wooden tabletop' vs 'wood_tabletop') only on high-IoU box match
        best_match: tuple[float, str] | None = None
        for cname, cit in by_clean.items():
            ib = cit.get("bbox_norm")
            if isinstance(ib, (list, tuple)) and len(ib) == 4:
                iou_v, _ = bbox_iou_and_center_error(cam["bbox_norm"], ib)
                if iou_v >= 0.88 and (best_match is None or iou_v > best_match[0]):
                    best_match = (iou_v, cname)
        if best_match is not None:
            cam["anchor"] = best_match[1]

    anc_key = str(cam.get("anchor", ""))
    anc_item = by_clean.get(anc_key)
    if anc_item is None:
        return cam

    anc_dyn = bool(anc_item.get("dynamic", anc_item.get("role") != "fixture"))
    anc_low = anc_key.lower()
    is_bg = (
        (not anc_dyn)
        or anc_item.get("role") == "fixture"
        or any(tok in anc_low for tok in _BG_SUPPORT_TOKENS)
    )
    cbox = cam.get("bbox_norm") or anc_item.get("bbox_norm")
    is_clipped = (
        isinstance(cbox, (list, tuple))
        and len(cbox) == 4
        and (
            float(cbox[0]) <= 0.02
            or float(cbox[1]) <= 0.02
            or float(cbox[2]) >= 0.98
            or float(cbox[3]) >= 0.98
        )
    )

    if is_bg and is_clipped:
        fg_candidates: list[tuple[tuple[int, int, float], str, list[float]]] = []
        for cname, cit in by_clean.items():
            ib = cit.get("bbox_norm")
            if not (isinstance(ib, (list, tuple)) and len(ib) == 4):
                continue
            x0, y0, x1, y1 = map(float, ib)
            if not (0.02 < x0 < x1 < 0.98 and 0.02 < y0 < y1 < 0.98):
                continue
            bw, bh = x1 - x0, y1 - y0
            if bw < 0.10 or bh < 0.05:
                continue
            cdyn = bool(cit.get("dynamic", cit.get("role") != "fixture"))
            clow = cname.lower()
            if (
                not cdyn
                or cit.get("role") == "fixture"
                or any(t in clow for t in _BG_SUPPORT_TOKENS)
            ):
                continue
            aid = str(cit.get("asset_id", ""))
            has_mesh = int(not aid.startswith("shape:"))
            cat_h, _ = _parse_vessel_utensil_semantics(cname)
            toks = set(re.findall(r"[a-z]+", clow))
            is_horiz_vessel = int(
                cat_h in {"plate", "bowl"} or bool(toks & {"tray", "platter", "board"})
            )
            fg_candidates.append(((is_horiz_vessel, has_mesh, bw * bh), cname, [x0, y0, x1, y1]))
        if fg_candidates:
            fg_candidates.sort(key=lambda t: t[0], reverse=True)
            _, best_cname, best_box = fg_candidates[0]
            cam["anchor"] = best_cname
            cam["bbox_norm"] = best_box
            anc_key = best_cname
            anc_item = by_clean[anc_key]

    # Calibrate unscaled `shape:*` anchor (e.g. guessed 1.35m tray) against unclipped catalog-mesh vessels
    anc_aid = str(anc_item.get("asset_id", ""))
    anc_box = cam.get("bbox_norm") or anc_item.get("bbox_norm")
    if (
        anc_aid.startswith("shape:")
        and abs(float(anc_item.get("scale", 1.0)) - 1.0) < 1e-3
        and isinstance(anc_box, (list, tuple))
        and len(anc_box) == 4
    ):
        anc_bw = float(anc_box[2]) - float(anc_box[0])
        if anc_bw > 0.12:
            az = math.radians(float(cam.get("azimuth_deg", -90)))
            rx_a, ry_a = -math.sin(az), math.cos(az)
            asx, asy = catalog.get(anc_aid).bbox_m[:2]
            cur_anc_span = (
                asx if math.isclose(asx, asy, rel_tol=0.05) else abs(rx_a) * asx + abs(ry_a) * asy
            )
            implied_spans: list[float] = []
            for cname, cit in by_clean.items():
                if cname == anc_key:
                    continue
                caid = str(cit.get("asset_id", ""))
                if caid.startswith("shape:") or cit.get("_auto_upgraded"):
                    continue
                if abs(float(cit.get("scale", 1.0)) - 1.0) > 1e-3:
                    continue
                cb = cit.get("bbox_norm")
                if not (isinstance(cb, (list, tuple)) and len(cb) == 4):
                    continue
                cx0, cy0, cx1, cy1 = map(float, cb)
                if not (0.015 < cx0 < cx1 < 0.985 and 0.015 < cy0 < cy1 < 0.985):
                    continue
                cbw = cx1 - cx0
                if cbw < 0.08:
                    continue
                cent = catalog.get(caid)
                if cent.category in {"plate", "bowl", "mug"}:
                    mw = 0.5 * (cent.bbox_m[0] + cent.bbox_m[1])
                    implied_spans.append(mw * (anc_bw / cbw))
            if implied_spans and cur_anc_span > 1e-4:
                implied_spans.sort()
                med_span = implied_spans[len(implied_spans) // 2]
                ratio_s = med_span / cur_anc_span
                if ratio_s < 0.75 or ratio_s > 1.30:
                    anc_item["scale"] = round(max(0.25, min(1.80, ratio_s)), 4)

    return cam


def _project_items(
    items,
    camera,
    size,
    catalog,
    *,
    strip_conflicting_uv: bool = False,
    calibrate_scales: bool = False,
):
    """Convert image annotations into support coordinates; preserve manual metric layouts."""
    from .assets import sanitize_mjcf_name

    by_name: dict[str, dict[str, Any]] = {}
    for item in items:
        by_name[item["name"]] = item
        by_name[sanitize_mjcf_name(item["name"])] = item
    anchor_key = camera["anchor"]
    anchor = by_name[anchor_key]

    if strip_conflicting_uv:
        for item in items:
            if (
                item.get("bbox_norm") is not None
                and item.get("surface_xy") is None
                and item.get("support")
            ):
                item.pop("surface_uv", None)

    boxes: dict[str, Any] = {}
    for i in items:
        if i.get("bbox_norm"):
            boxes[i["name"]] = i["bbox_norm"]
            boxes[sanitize_mjcf_name(i["name"])] = i["bbox_norm"]
    boxes[anchor_key] = camera["bbox_norm"]
    boxes[anchor["name"]] = camera["bbox_norm"]
    for box in boxes.values():
        _center(box)

    left, top, right, bottom = map(float, camera["bbox_norm"])
    aspect = size.get("width", 512) / size.get("height", 384)
    ratio = (bottom - top) / ((right - left) * aspect)
    angle = math.radians(camera.get("elevation_deg", math.degrees(math.asin(min(0.995, ratio)))))
    if not 5 <= math.degrees(angle) <= 88 or not 10 <= camera.get("fovy", 36) <= 120:
        raise ValueError("Invalid tabletop elevation_deg or fovy")
    tan_half = math.tan(math.radians(camera.get("fovy", 36) / 2))
    az_deg = float(camera.get("azimuth_deg", -90))
    az = math.radians(az_deg)
    rx, ry = -math.sin(az), math.cos(az)
    entry = catalog.get(anchor["asset_id"])
    sx, sy = entry.bbox_m[:2]
    span = sx if math.isclose(sx, sy, rel_tol=0.05) else abs(rx) * sx + abs(ry) * sy
    depth = span * anchor.get("scale", 1) / (right - left) / (2 * aspect * tan_half)
    ref_height = depth * (math.sin(angle) - (1 - top - bottom) * tan_half * math.cos(angle))

    def half_height(item):
        return catalog.get(item["asset_id"]).bbox_m[2] * item.get("scale", 1) / 2

    def _compute_elevations() -> dict[str, float]:
        center_z_map: dict[str, float] = {}
        top_z_map: dict[str, float] = {}

        def _resolve_z(it: dict[str, Any], seen: set[str]) -> tuple[float, float]:
            nm = sanitize_mjcf_name(it["name"])
            if nm in center_z_map:
                return center_z_map[nm], top_z_map[nm]
            hh = half_height(it)
            sup = it.get("support")
            if not sup or str(sup).strip().lower() == "floor" or nm in seen:
                pos_v = it.get("pos")
                if isinstance(pos_v, (list, tuple)) and len(pos_v) == 3:
                    cz = max(hh, float(pos_v[2]))
                else:
                    cz = hh
                tz = cz + hh
            else:
                sup_c = sanitize_mjcf_name(str(sup))
                p_it = by_name.get(str(sup)) or by_name.get(sup_c)
                if p_it is None:
                    cz, tz = hh, 2.0 * hh
                else:
                    p_cz, p_tz = _resolve_z(p_it, seen | {nm})
                    p_ent = catalog.get(p_it["asset_id"])
                    p_sc = float(p_it.get("scale", 1.0))
                    if p_ent.cavity and (
                        it.get("relation") in ("inside", "pack_inside")
                        or max(
                            catalog.get(it["asset_id"]).bbox_m[0],
                            catalog.get(it["asset_id"]).bbox_m[1],
                        )
                        * float(it.get("scale", 1.0))
                        <= 2.0 * float(p_ent.cavity["opening_radius_m"]) * p_sc * 0.96
                    ):
                        plane_z = p_cz + float(p_ent.cavity["well_bottom_z"]) * p_sc
                    else:
                        plane_z = p_tz
                    cz = plane_z + hh
                    tz = plane_z + 2.0 * hh
            center_z_map[nm] = cz
            center_z_map[it["name"]] = cz
            top_z_map[nm] = tz
            top_z_map[it["name"]] = tz
            return cz, tz

        for it in items:
            _resolve_z(it, set())
        return center_z_map

    center_z = _compute_elevations()
    anchor_cz = center_z[anchor["name"]]

    def _ray_depth(box, dz: float) -> float:
        _, v = _center(box)
        tilt = (1 - 2 * v) * tan_half
        divisor = math.sin(angle) - tilt * math.cos(angle)
        if divisor <= 0.06 or dz >= ref_height * 0.92:
            return depth
        return max(0.12, (ref_height - dz) / divisor)

    if calibrate_scales:
        cam_right_yaw = math.degrees(math.atan2(ry, rx))
        cam_fwd_yaw = math.degrees(math.atan2(rx, -ry))
        for item in items:
            nm = item["name"]
            if sanitize_mjcf_name(nm) == sanitize_mjcf_name(anchor_key):
                continue
            if item.get("surface_xy") is not None or nm not in boxes:
                continue
            dyn = bool(item.get("dynamic", item.get("role") != "fixture"))
            if not dyn or item.get("role") == "fixture":
                continue
            bx0, by0, bx1, by1 = map(float, boxes[nm])
            if not (
                0.0 <= bx0 < bx1 <= 1.0
                and 0.0 <= by0 < by1 <= 1.0
                and (bx1 - bx0) < 0.96
                and (by1 - by0) < 0.96
            ):
                continue
            touches_border = bx0 <= 0.002 or by0 <= 0.002 or bx1 >= 0.998 or by1 >= 0.998
            aid = str(item["asset_id"])
            ent = catalog.get(aid)
            isx, isy, isz = ent.bbox_m
            cur_sc = float(item.get("scale", 1.0))
            auto_up = bool(item.get("_auto_upgraded", False))
            dz_est = center_z[nm] - anchor_cz
            d_i = _ray_depth(boxes[nm], dz_est)
            span_r_m = (bx1 - bx0) * 2.0 * aspect * tan_half * d_i
            span_v_m = (by1 - by0) * 2.0 * tan_half * d_i
            span_f_m = max(
                0.01,
                (span_v_m - isz * cur_sc * math.cos(angle)) / max(0.28, math.sin(angle)),
            )

            # Align default-yaw elongated horizontal items (knives, forks, spoons, folded napkins)
            horiz_max = max(isx, isy)
            horiz_min = max(1e-4, min(isx, isy))
            if (
                horiz_max >= 1.75 * horiz_min
                and isz <= 0.65 * horiz_max
                and item.get("yaw_deg") in (None, 0, 0.0)
                and item.get("relation") != "lean_on"
            ):
                long_is_x = isx >= isy
                if span_f_m > 1.28 * span_r_m:
                    item["yaw_deg"] = round(cam_fwd_yaw if long_is_x else cam_right_yaw, 2)
                elif span_r_m > 1.28 * span_f_m:
                    item["yaw_deg"] = round(cam_right_yaw if long_is_x else cam_fwd_yaw, 2)

            if not auto_up and abs(cur_sc - 1.0) > 1e-3:
                continue

            eff_yaw_r = math.radians(float(item.get("yaw_deg") or 0.0))
            ux_w, uy_w = math.cos(eff_yaw_r), math.sin(eff_yaw_r)
            vx_w, vy_w = -math.sin(eff_yaw_r), math.cos(eff_yaw_r)
            w_cam_r = max(1e-4, abs(ux_w * rx + uy_w * ry) * isx + abs(vx_w * rx + vy_w * ry) * isy)
            w_cam_f = abs(-ux_w * ry + uy_w * rx) * isx + abs(-vx_w * ry + vy_w * rx) * isy
            v_cam_u = max(1e-4, isz * math.cos(angle) + w_cam_f * math.sin(angle))

            if not aid.startswith("shape:"):
                if horiz_max >= 1.65 * horiz_min:
                    app_len = max(span_r_m, span_f_m)
                    raw_sc = app_len / horiz_max
                    clamped_sc = max(0.45, min(1.35, raw_sc))
                elif ent.category == "mug":
                    raw_sc = span_r_m / max(isx, isy)
                    clamped_sc = max(0.45, min(1.45, raw_sc))
                elif isz >= 0.60 * horiz_max and ent.category not in {"plate", "bowl"}:
                    raw_sc = 0.90 * min(span_r_m / w_cam_r, span_v_m / v_cam_u)
                    clamped_sc = max(0.28, min(1.45, raw_sc))
                else:
                    raw_sc = span_r_m / (0.5 * (isx + isy))
                    clamped_sc = max(0.24, min(1.65, raw_sc))
                if touches_border and clamped_sc > cur_sc:
                    pass
                elif auto_up or abs(clamped_sc - cur_sc) > 0.15:
                    item["scale"] = round(clamped_sc, 4)
            else:
                if isz >= 0.55 * horiz_max:
                    ratio_p = 0.88 * min(span_r_m / w_cam_r, span_v_m / v_cam_u)
                    lo_p = 0.22
                else:
                    app_h = max(span_r_m, min(span_f_m, span_r_m * 2.4))
                    if horiz_max >= 1.65 * horiz_min:
                        app_h = max(span_r_m, span_f_m)
                    ratio_p = app_h / max(1e-4, horiz_max)
                    lo_p = 0.30
                if touches_border and ratio_p > 0.92:
                    pass
                elif ratio_p < 0.82 or ratio_p > 1.28:
                    item["scale"] = round(max(lo_p, min(1.45, ratio_p)), 4)

            # Ensure `shape:*` contents supported by a deep hollow vessel/box fit inside its opening
            sup_ref = item.get("support")
            p_ref = (
                (by_name.get(str(sup_ref)) or by_name.get(sanitize_mjcf_name(str(sup_ref))))
                if sup_ref
                else None
            )
            if p_ref is not None and str(item["asset_id"]).startswith("shape:"):
                p_ent_c = catalog.get(p_ref["asset_id"])
                p_cav = p_ent_c.cavity
                p_sc_c = float(p_ref.get("scale", 1.0))
                if p_cav is not None:
                    cav_depth = (float(p_cav["rim_z"]) - float(p_cav["well_bottom_z"])) * p_sc_c
                    if cav_depth >= 0.035:
                        max_in_x = float(p_cav["well_size_xy"][0]) * p_sc_c * 0.88
                        max_in_y = float(p_cav["well_size_xy"][1]) * p_sc_c * 0.88
                        eff_sc = float(item.get("scale", 1.0))
                        cur_x, cur_y, cur_z = (
                            d * eff_sc for d in catalog.get(item["asset_id"]).bbox_m
                        )
                        if max(cur_x, cur_y) > max(max_in_x, max_in_y) or min(cur_x, cur_y) > min(
                            max_in_x, max_in_y
                        ):
                            kind_s = str(item["asset_id"]).split(":")[1]
                            lim_hi = max(0.02, max(max_in_x, max_in_y))
                            lim_lo = max(0.02, min(max_in_x, max_in_y))
                            if kind_s == "cylinder":
                                d_new = min(cur_x, lim_lo)
                                item["asset_id"] = (
                                    f"shape:cylinder:{d_new:.3f}x{d_new:.3f}x{cur_z:.3f}"
                                )
                            else:
                                if cur_x >= cur_y:
                                    nx_s, ny_s = min(cur_x, lim_hi), min(cur_y, lim_lo)
                                else:
                                    nx_s, ny_s = min(cur_x, lim_lo), min(cur_y, lim_hi)
                                item["asset_id"] = (
                                    f"shape:{kind_s}:{nx_s:.3f}x{ny_s:.3f}x{cur_z:.3f}"
                                )
                            item.pop("scale", None)

        # Ensure saucers supporting a mug have sufficient well diameter for flat seating
        for item in items:
            aid_m = str(item["asset_id"])
            if aid_m.startswith("shape:"):
                continue
            ent_m = catalog.get(aid_m)
            if ent_m.category != "mug":
                continue
            sup_m = item.get("support")
            p_m = (
                (by_name.get(str(sup_m)) or by_name.get(sanitize_mjcf_name(str(sup_m))))
                if sup_m
                else None
            )
            if p_m is None or p_m.get("surface_xy") is not None:
                continue
            ent_p = catalog.get(str(p_m["asset_id"]))
            if ent_p.category == "plate":
                mug_base_d = min(ent_m.bbox_m[0], ent_m.bbox_m[1]) * float(item.get("scale", 1.0))
                p_base_d = 0.5 * (ent_p.bbox_m[0] + ent_p.bbox_m[1])
                p_sc_cur = float(p_m.get("scale", 1.0))
                if p_base_d * p_sc_cur < 1.38 * mug_base_d:
                    req_psc = min(1.15, (1.38 * mug_base_d) / max(1e-4, p_base_d))
                    if req_psc > p_sc_cur:
                        p_m["scale"] = round(req_psc, 4)

        center_z = _compute_elevations()
        anchor_cz = center_z[anchor["name"]]

    def plane_point(box, dz):
        u, v = _center(box)
        tilt = (1 - 2 * v) * tan_half
        divisor = math.sin(angle) - tilt * math.cos(angle)
        if divisor <= 1e-4 or dz >= ref_height:
            raise ValueError("Object above horizon: provide surface_uv or correct camera elevation")
        d = (ref_height - dz) / divisor
        return (2 * u - 1) * aspect * tan_half * d, (math.cos(angle) + tilt * math.sin(angle)) * d

    x_anc, y_anc = plane_point(boxes[anchor_key], 0.0)
    # Track placed centers `(cam_right_m, cam_fwd_m)` relative to anchor center `(0, 0)`
    placed_cam_xy: dict[str, tuple[float, float]] = {
        anchor["name"]: (0.0, 0.0),
        sanitize_mjcf_name(anchor["name"]): (0.0, 0.0),
    }
    cur_sup = anchor.get("support")
    seen_anc: set[str] = set()
    while cur_sup and str(cur_sup).strip().lower() != "floor":
        sc_key = sanitize_mjcf_name(str(cur_sup))
        if sc_key in seen_anc:
            break
        seen_anc.add(sc_key)
        placed_cam_xy[str(cur_sup)] = (0.0, 0.0)
        placed_cam_xy[sc_key] = (0.0, 0.0)
        p_anc = by_name.get(str(cur_sup)) or by_name.get(sc_key)
        cur_sup = p_anc.get("support") if p_anc else None

    bg_required_half_xy: dict[str, list[float]] = {}

    # An unobserved table centre cannot be deduced from a crop. Use the anchor as its origin.
    for item in items:
        name = item["name"]
        clean_n = sanitize_mjcf_name(name)
        if clean_n in seen_anc:
            if item.get("surface_xy") is None:
                item.pop("surface_uv", None)
                if item.get("support") and item.get("pos") is None:
                    item["surface_xy"] = [0.0, 0.0]
            placed_cam_xy[name] = (0.0, 0.0)
            placed_cam_xy[clean_n] = (0.0, 0.0)
            continue
        support = item.get("support")
        if (
            not support
            or name not in boxes
            or any(item.get(k) is not None for k in ("pos", "surface_uv", "surface_xy"))
        ):
            continue
        sup_clean = sanitize_mjcf_name(str(support))
        parent = by_name.get(str(support)) or by_name.get(sup_clean)
        if parent and (
            catalog.get(parent["asset_id"]).cavity
            or item.get("relation") in ("lean_on", "inside", "pack_inside")
        ):
            if support in boxes or sup_clean in boxes:
                p_box = boxes.get(support, boxes.get(sup_clean))
                p_ent = catalog.get(parent["asset_id"])
                p_sc = float(parent.get("scale", 1.0))
                dz_child = center_z[name] - anchor_cz
                dz_parent = center_z[parent["name"]] - anchor_cz
                if dz_child < ref_height * 0.95 and dz_parent < ref_height * 0.95:
                    try:
                        xc, yc = plane_point(boxes[name], dz_child)
                        xp, yp = plane_point(p_box, dz_parent)
                        du_m = xc - xp
                        dv_m = yc - yp
                        it_ent = catalog.get(item["asset_id"])
                        it_r = (
                            0.5
                            * max(it_ent.bbox_m[0], it_ent.bbox_m[1])
                            * float(item.get("scale", 1.0))
                        )
                        if p_ent.cavity:
                            usable_r = max(
                                0.015,
                                float(p_ent.cavity["opening_radius_m"]) * p_sc * 0.86 - 0.35 * it_r,
                            )
                        else:
                            usable_r = max(
                                0.015, 0.45 * max(p_ent.bbox_m[0], p_ent.bbox_m[1]) * p_sc
                            )
                        uv_cap = (
                            0.22
                            if (
                                it_ent.category == "mug"
                                and p_ent.category == "plate"
                                and 0.5 * (p_ent.bbox_m[0] + p_ent.bbox_m[1]) * p_sc <= 0.22
                            )
                            else 1.0
                        )
                        item["surface_uv"] = [
                            max(-uv_cap, min(uv_cap, du_m / usable_r)),
                            max(-uv_cap, min(uv_cap, dv_m / usable_r)),
                        ]
                        placed_cam_xy[name] = (xc - x_anc, yc - y_anc)
                        placed_cam_xy[clean_n] = (xc - x_anc, yc - y_anc)
                        continue
                    except ValueError:
                        pass
                x, y = _center(boxes[name])
                px, py = _center(p_box)
                xmin, ymin, xmax, ymax = p_box
                item["surface_uv"] = [
                    max(-1, min(1, 2 * (x - px) / (xmax - xmin))),
                    max(-1, min(1, 2 * (py - y) / (ymax - ymin))),
                ]
            continue

        dz = center_z[name] - anchor_cz
        if clean_n == sanitize_mjcf_name(anchor_key):
            dc_r, dc_f = 0.0, 0.0
            placed_cam_xy[name] = (0.0, 0.0)
            placed_cam_xy[clean_n] = (0.0, 0.0)
        else:
            eff_dz = min(dz, ref_height * 0.72) if dz > 0 else dz
            x, y = plane_point(boxes[name], eff_dz)
            rel_r, rel_f = x - x_anc, y - y_anc
            if str(support).strip().lower() == "floor":
                px_c, py_c = (0.0, 0.0)
            elif sup_clean in placed_cam_xy:
                px_c, py_c = placed_cam_xy[sup_clean]
            elif support in boxes or sup_clean in boxes:
                p_box = boxes.get(support, boxes.get(sup_clean))
                p_dz = (
                    min(center_z[parent["name"]] - anchor_cz, ref_height * 0.72) if parent else 0.0
                )
                xp, yp = plane_point(p_box, p_dz)
                px_c, py_c = xp - x_anc, yp - y_anc
            else:
                continue
            dc_r, dc_f = rel_r - px_c, rel_f - py_c
            placed_cam_xy[name] = (rel_r, rel_f)
            placed_cam_xy[clean_n] = (rel_r, rel_f)

        theta = math.radians(parent.get("yaw_deg", 0) if parent else 0)
        dx = dc_r * rx - dc_f * ry
        dy = dc_r * ry + dc_f * rx
        lx = dx * math.cos(theta) + dy * math.sin(theta)
        ly = dy * math.cos(theta) - dx * math.sin(theta)
        item["surface_xy"] = [lx, ly]

        if parent is not None:
            p_aid = str(parent.get("asset_id", ""))
            p_dyn = bool(parent.get("dynamic", parent.get("role") != "fixture"))
            p_clean = sanitize_mjcf_name(parent["name"])
            if (
                not p_dyn
                and p_aid.startswith("shape:box:")
                and any(t in p_clean.lower() for t in _BG_SUPPORT_TOKENS)
            ):
                it_ent = catalog.get(item["asset_id"])
                it_r = 0.5 * max(it_ent.bbox_m[0], it_ent.bbox_m[1]) * float(item.get("scale", 1.0))
                req_hw = bg_required_half_xy.setdefault(p_clean, [0.0, 0.0])
                req_hw[0] = max(req_hw[0], abs(lx) + it_r + 0.12)
                req_hw[1] = max(req_hw[1], abs(ly) + it_r + 0.12)

    # Ensure cropped static `shape:box` background tables span all ray-projected foreground items
    for p_clean, (req_hx, req_hy) in bg_required_half_xy.items():
        p_it = by_name.get(p_clean)
        if not p_it:
            continue
        p_ent = catalog.get(p_it["asset_id"])
        psx, psy, psz = p_ent.bbox_m
        psc = float(p_it.get("scale", 1.0))
        new_sx = max(psx * psc, 2.0 * req_hx)
        new_sy = max(psy * psc, 2.0 * req_hy)
        if new_sx > psx * psc + 1e-3 or new_sy > psy * psc + 1e-3:
            p_it["asset_id"] = f"shape:box:{new_sx:.3f}x{new_sy:.3f}x{psz * psc:.3f}"
            p_it.pop("scale", None)


def _viewport_anti_clip_guard(
    tools: Any,
    items: list[dict[str, Any]],
    cam: dict[str, Any],
    img_size: dict[str, int],
) -> None:
    """Gently pull unclipped-reference foreground items inside viewport if settle nudged them out."""
    from .assets import sanitize_mjcf_name

    ws = tools.workspace
    w = int(img_size.get("width", 512))
    h = int(img_size.get("height", 384))
    proj = project_scene_boxes_2d(ws.xml, w, h, camera_name="cam_overview")
    anchor_clean = sanitize_mjcf_name(str(cam["anchor"]))

    ref_boxes: dict[str, list[float]] = {}
    item_by_clean: dict[str, dict[str, Any]] = {}
    for it in items:
        cn = sanitize_mjcf_name(str(it["name"]))
        item_by_clean[cn] = it
        if isinstance(it.get("bbox_norm"), (list, tuple)) and len(it["bbox_norm"]) == 4:
            ref_boxes[cn] = [float(v) for v in it["bbox_norm"]]

    cam_info = extract_camera_parameters(ws.xml, camera_name="cam_overview", width=w, height=h)
    cpos = cam_info["pos_m"]
    cright = cam_info["right"]
    cup = cam_info["up"]
    cback = cam_info["back"]
    span_y = 2.0 * math.tan(math.radians(float(cam_info["fovy_deg"]) * 0.5))
    aspect = max(1, w) / max(1, h)
    rn = math.hypot(cright[0], cright[1]) or 1.0
    cam_rx, cam_ry = cright[0] / rn, cright[1] / rn
    cam_fx, cam_fy = -cam_ry, cam_rx
    dy_df = cam_fx * cup[0] + cam_fy * cup[1]
    ddp_df = -(cam_fx * cback[0] + cam_fy * cback[1])
    from .mjcf import set_xml_camera

    # Step 0: Closed-loop scale-back for clipped foreground bodies whose 3D projection exceeds ref box
    proj0 = project_scene_boxes_2d(ws.xml, w, h, camera_name="cam_overview")
    rescaled_any = False
    for it in items:
        cn = sanitize_mjcf_name(str(it["name"]))
        if cn == anchor_clean or cn not in proj0 or cn not in ref_boxes or cn not in ws.body_assets:
            continue
        p0 = proj0[cn]
        if not p0.get("clipped") or p0.get("is_background_support"):
            continue
        rx0, ry0, rx1, ry1 = ref_boxes[cn]
        tw_r, th_r = rx1 - rx0, ry1 - ry0
        if tw_r >= 0.92 or th_r >= 0.92 or tw_r < 0.015 or th_r < 0.015:
            continue
        ux0, uy0, ux1, uy1 = p0["raw_bbox_norm"]
        pw_r, ph_r = max(1e-3, ux1 - ux0), max(1e-3, uy1 - uy0)
        if pw_r > 1.12 * tw_r or ph_r > 1.12 * th_r:
            shrink = max(0.28, min(0.90, 0.88 * min(tw_r / pw_r, th_r / ph_r)))
            cur_aid, cur_sc = ws.body_assets[cn]
            rep_args: dict[str, Any] = {
                "action": "replace",
                "name": cn,
                "asset_id": cur_aid,
                "scale": round(max(0.20, cur_sc * shrink), 4),
                "settle": True,
            }
            if it.get("rgba") is not None:
                rep_args["rgba"] = it["rgba"]
            if cn in ws.material_crops:
                rep_args["material_crop"] = list(ws.material_crops[cn])
            r_res, _ = tools.execute("edit_object", rep_args)
            if r_res.get("ok"):
                rescaled_any = True
    if rescaled_any:
        tools.execute("configure_camera", cam)

    for _pass in range(2):
        proj = project_scene_boxes_2d(ws.xml, w, h, camera_name="cam_overview")
        sp = analyze_xml_spatial(ws.xml)
        moved_pass = False
        already_shifted: set[str] = set()
        for it in items:
            cn = sanitize_mjcf_name(str(it["name"]))
            if cn == anchor_clean or cn in already_shifted or cn not in proj:
                continue
            pinfo = proj[cn]
            if not pinfo.get("clipped") or pinfo.get("is_background_support"):
                continue
            cur_m = cn
            seen_m = {cn}
            while True:
                sup_m = ws.body_supports.get(cur_m)
                if not sup_m or sup_m == "floor" or sup_m in seen_m:
                    break
                if proj.get(sup_m, {}).get("is_background_support", False):
                    break
                if sup_m == anchor_clean:
                    break
                seen_m.add(sup_m)
                cur_m = sup_m

            if cur_m in already_shifted:
                continue
            direct_sup = ws.body_supports.get(cur_m)
            if direct_sup == anchor_clean:
                ux0_c, _, ux1_c, _ = pinfo["raw_bbox_norm"]
                anc_w = proj.get(anchor_clean, {}).get("width_ratio", 0.5)
                sup_aid_a = ws.body_assets.get(anchor_clean, ("", 1.0))[0]
                if (
                    tools.catalog.get(sup_aid_a).cavity is not None
                    and (ux1_c - ux0_c) < 0.70 * anc_w
                ):
                    continue
            target_move = cur_m

            ux0, uy0, ux1, uy1 = pinfo["raw_bbox_norm"]
            if cn in ref_boxes:
                rx0_c, ry0_c, rx1_c, ry1_c = ref_boxes[cn]
                if (rx1_c - rx0_c) >= 0.92 or (ry1_c - ry0_c) >= 0.92:
                    continue
            elif (ux1 - ux0) >= 0.90 or (uy1 - uy0) >= 0.90:
                continue
            du_fix = 0.0
            dv_fix = 0.0
            if ux0 < -0.005:
                du_fix = 0.008 - ux0
            elif ux1 > 1.005:
                du_fix = 0.992 - ux1
            if uy0 < -0.005:
                dv_fix = 0.008 - uy0
            elif uy1 > 1.005:
                dv_fix = 0.992 - uy1
            if abs(du_fix) < 1e-4 and abs(dv_fix) < 1e-4:
                continue
            binfo = sp.bodies.get(cn)
            if binfo is None:
                continue
            delta_c = (
                binfo.world_center[0] - cpos[0],
                binfo.world_center[1] - cpos[1],
                binfo.world_center[2] - cpos[2],
            )
            dp = -(delta_c[0] * cback[0] + delta_c[1] * cback[1] + delta_c[2] * cback[2])
            if dp <= 0.12:
                continue
            dr_m = max(-0.22, min(0.22, du_fix * dp * span_y * aspect))
            v_edge = uy0 if dv_fix > 0 else uy1
            dv_df = (-dy_df + (0.5 - v_edge) * span_y * ddp_df) / (dp * span_y)
            df_m = max(-0.22, min(0.22, dv_fix / dv_df)) if abs(dv_df) > 0.14 else 0.0
            dwx = dr_m * cam_rx + df_m * cam_fx
            dwy = dr_m * cam_ry + df_m * cam_fy
            if math.hypot(dwx, dwy) < 1e-4:
                continue

            # Verify horizontal AABB clearance against all non-supporter siblings before nudging
            grp = {target_move}
            while kids := {k for k, v in ws.body_supports.items() if v in grp} - grp:
                grp.update(kids)
            sup_of_root = ws.body_supports.get(target_move)
            chosen_delta: tuple[float, float] | None = None
            cand_vecs = [
                (dwx, dwy),
                (dr_m * cam_rx, dr_m * cam_ry),
                (df_m * cam_fx, df_m * cam_fy),
                (
                    dr_m * cam_rx + 0.45 * abs(dr_m) * cam_fx,
                    dr_m * cam_ry + 0.45 * abs(dr_m) * cam_fy,
                ),
                (
                    dr_m * cam_rx - 0.45 * abs(dr_m) * cam_fx,
                    dr_m * cam_ry - 0.45 * abs(dr_m) * cam_fy,
                ),
                (
                    df_m * cam_fx + 0.45 * abs(df_m) * cam_rx,
                    df_m * cam_fy + 0.45 * abs(df_m) * cam_ry,
                ),
                (
                    df_m * cam_fx - 0.45 * abs(df_m) * cam_rx,
                    df_m * cam_fy - 0.45 * abs(df_m) * cam_ry,
                ),
            ]
            for vx, vy in cand_vecs:
                if math.hypot(vx, vy) < 1e-4:
                    continue
                for sc_try in (1.0, 0.75, 0.5, 0.3):
                    tx, ty = vx * sc_try, vy * sc_try
                    overlap = False
                    for gname in grp:
                        gb = sp.bodies.get(gname)
                        if gb is None:
                            continue
                        gmin = (gb.aabb_min[0] + tx, gb.aabb_min[1] + ty, gb.aabb_min[2] + 0.003)
                        gmax = (gb.aabb_max[0] + tx, gb.aabb_max[1] + ty, gb.aabb_max[2] - 0.003)
                        for oname, ob in sp.bodies.items():
                            if (
                                oname in grp
                                or oname == "_world_static"
                                or oname == sup_of_root
                                or proj.get(oname, {}).get("is_background_support", False)
                            ):
                                continue
                            if (
                                gmax[0] + 0.004 >= ob.aabb_min[0]
                                and ob.aabb_max[0] + 0.004 >= gmin[0]
                                and gmax[1] + 0.004 >= ob.aabb_min[1]
                                and ob.aabb_max[1] + 0.004 >= gmin[1]
                                and gmax[2] >= ob.aabb_min[2]
                                and ob.aabb_max[2] >= gmin[2]
                            ):
                                overlap = True
                                break
                        if overlap:
                            break
                    if not overlap:
                        chosen_delta = (tx, ty)
                        break
                if chosen_delta is not None:
                    break
            if chosen_delta is None:
                continue
            res, _ = tools.execute(
                "edit_object",
                {
                    "action": "move",
                    "name": target_move,
                    "delta_m": [round(chosen_delta[0], 5), round(chosen_delta[1], 5), 0.0],
                },
            )
            if res.get("ok"):
                moved_pass = True
                already_shifted.update(res.get("affected", [target_move]))

        if not moved_pass:
            break
        tools.execute("settle_scene", {"steps": 180})
        tools.execute("configure_camera", cam)

    # Bounded camera frustum breather (preserves anchor width within <= 0.045 of reference)
    proj2 = project_scene_boxes_2d(ws.xml, w, h, camera_name="cam_overview")
    fg_boxes = [
        v["raw_bbox_norm"] for v in proj2.values() if not v.get("is_background_support", False)
    ]
    still_clipped = [
        v["raw_bbox_norm"]
        for k, v in proj2.items()
        if v.get("clipped") and not v.get("is_background_support", False)
    ]
    if still_clipped and anchor_clean in proj2:
        fit_cur = fit_camera(ws.xml, cam, img_size)
        anc_ref_w = float(cam["bbox_norm"][2]) - float(cam["bbox_norm"][0])
        max_zoom = min(1.085, anc_ref_w / max(0.08, anc_ref_w - 0.038))
        u_lo = min(b[0] for b in still_clipped)
        v_lo = min(b[1] for b in still_clipped)
        u_hi = max(b[2] for b in still_clipped)
        v_hi = max(b[3] for b in still_clipped)
        fg_u_lo = min(b[0] for b in fg_boxes)
        fg_v_lo = min(b[1] for b in fg_boxes)
        fg_u_hi = max(b[2] for b in fg_boxes)
        fg_v_hi = max(b[3] for b in fg_boxes)
        over = max(0.0, 0.006 - u_lo, 0.006 - v_lo, u_hi - 0.994, v_hi - 0.994)
        if 0.0 < over <= 0.28 and max_zoom > 1.005:
            zoom = min(max_zoom, 1.0 + 2.35 * over)
            new_dist = float(fit_cur["distance_m"]) * zoom
            lx_c, ly_c, lz_c = fit_cur["lookat"]
            du_c = 0.0
            dv_c = 0.0
            if u_lo < -0.004 and fg_u_hi < 0.988:
                du_c = max(-0.048, u_lo - 0.006, -(0.992 - fg_u_hi))
            elif u_hi > 1.004 and fg_u_lo > 0.012:
                du_c = min(0.048, u_hi - 0.994, fg_u_lo - 0.008)
            if v_lo < -0.004 and fg_v_hi < 0.988:
                dv_c = max(-0.048, v_lo - 0.006, -(0.992 - fg_v_hi))
            elif v_hi > 1.004 and fg_v_lo > 0.012:
                dv_c = min(0.048, v_hi - 0.994, fg_v_lo - 0.008)
            lx_c += cright[0] * (du_c * new_dist * span_y * aspect) - cup[0] * (
                dv_c * new_dist * span_y
            )
            ly_c += cright[1] * (du_c * new_dist * span_y * aspect) - cup[1] * (
                dv_c * new_dist * span_y
            )
            lz_c += cright[2] * (du_c * new_dist * span_y * aspect) - cup[2] * (
                dv_c * new_dist * span_y
            )
            updated_xml, _ = set_xml_camera(
                ws.xml,
                name=str(fit_cur.get("name", "cam_overview")),
                azimuth_deg=fit_cur["azimuth_deg"],
                elevation_deg=fit_cur["elevation_deg"],
                distance_m=new_dist,
                lookat=[lx_c, ly_c, lz_c],
                fovy=fit_cur["fovy"],
            )
            ws.xml = updated_xml


def _build_photo(
    image: Path,
    layout: dict,
    output: Path,
    catalog=None,
    required_dynamic=(),
    *,
    render: bool = True,
    upgrade_main_proxies: bool = True,
):
    """Run an annotated photo layout through the same agent tools, without an LLM call."""
    from .assets import AssetCatalog, sanitize_mjcf_name
    from .tools import SceneToolbox, SceneWorkspace

    items = [dict(item) for item in layout["items"]]
    if any("items" in item or "asset_id" not in item or "name" not in item for item in items):
        raise ValueError("Expected a flat list of named assets")
    names = [sanitize_mjcf_name(item["name"]) for item in items]
    if not names or len(names) != len(set(names)):
        raise ValueError("Each annotated item needs a unique name")
    if any(not isinstance(i.get("support", "floor"), str) for i in items):
        raise ValueError("Support names must be strings")
    if not image.is_file():
        raise FileNotFoundError(image)

    eff_cat = catalog or AssetCatalog()
    if upgrade_main_proxies:
        _upgrade_main_vessel_proxies(items, eff_cat)
    _normalize_cup_saucer_topology(items)
    names = [sanitize_mjcf_name(item["name"]) for item in items]
    cam = _select_calibration_anchor(items, layout["camera"], eff_cat)
    if cam.get("anchor") not in names:
        raise ValueError("Camera anchor must name an item")

    for it in items:
        if not it.get("support") and it.get("pos") is None:
            it["support"] = "floor"

    ws = SceneWorkspace(
        xml=photo_base(),
        reference_images=(image,),
        render_root=output / "views_verify",
        required_dynamic=tuple(
            set(required_dynamic) | {n for n, i in zip(names, items) if i.get("dynamic", True)}
        ),
    )
    tools = SceneToolbox(workspace=ws, catalog=eff_cat)
    img_size = reference_size([image])
    has_item_boxes = any(i.get("bbox_norm") for i in items)
    if has_item_boxes:
        _project_items(
            items,
            cam,
            img_size,
            tools.catalog,
            strip_conflicting_uv=True,
            calibrate_scales=True,
        )
    for it in items:
        it.pop("_auto_upgraded", None)

    for name, params in [
        (
            "configure_camera",
            {
                "azimuth_deg": cam.get("azimuth_deg", -90),
                "elevation_deg": cam.get("elevation_deg", 40),
            },
        ),
        ("insert_asset", {"items": items, "settle": True}),
        ("configure_camera", cam),
    ]:
        result, _ = tools.execute(name, params)
        if not result.get("ok"):
            raise ValueError(f"{name}: {result}")

    if has_item_boxes:
        _viewport_anti_clip_guard(tools, items, cam, img_size)

    v_res, _ = tools.execute("verify_xml", {"render": bool(render), "settle_steps": 300})
    if not v_res.get("ok"):
        raise ValueError(f"verify_xml: {v_res}")
    ws._effective_camera = cam  # type: ignore[attr-defined]
    return ws, tools.catalog


def assemble_photo(
    image: Path,
    layout: dict,
    output: Path,
    catalog=None,
    required_dynamic=(),
    *,
    render: bool = True,
    upgrade_main_proxies: bool = True,
) -> dict:
    from .mjcf import write_xml_atomic

    ws, resolved_cat = _build_photo(
        image,
        layout,
        output,
        catalog,
        required_dynamic,
        render=render,
        upgrade_main_proxies=upgrade_main_proxies,
    )
    eff_layout = dict(layout)
    if hasattr(ws, "_effective_camera"):
        eff_layout["camera"] = getattr(ws, "_effective_camera")
    write_xml_atomic(output / "scene.xml", ws.xml)
    return photo_package(
        ws,
        ws.last_verification,
        output,
        catalog=resolved_cat,
        layout=eff_layout,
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
            "description": (
                "Describe every visible support, tableware vessel, utensil, beverage, and distinct "
                "plated food component in the photo with accurate normalized 2D bounding boxes."
            ),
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
    prompt = """Call plan_photo once. Identify the actual supports, furniture, tableware, utensils, drinks, and distinct food items visible in the photo.
    Do not invent an unseen table. Order items by support, parents first. Use persistent unique ASCII snake_case names.
    Give EVERY item an accurate bbox_norm=[left,top,right,bottom] in normalized [0,1] full-image coordinates, and
    role=fixture for fixed background structure (tables/counters/decks, support=floor) or role=movable for loose objects.
    Choose the largest UNCLIPPED foreground horizontal vessel, plate, or serving tray (strictly inside 0.02..0.98) as camera.anchor, with its bbox_norm, elevation_deg, and azimuth_deg (-90 front, -45 front-right); never use a cropped full-bleed background table as camera.anchor.
    Omit surface_uv whenever bbox_norm is given (3D positions and scales are ray-projected automatically from bbox_norm).
    Always use library meshes for rigid tableware and utensils: plate_001/kd_plate_01 for plates and saucers (scale ~0.55..0.70 for saucers), bowl_001/kd_bowl_01 for bowls and small sauce/condiment ramekins (scale ~0.30..0.55 for small ramekins), mug_001/kd_mug_01/mug_blue/mug_cream for mugs and cups, knife_001 for knives, wooden_spoon_basic for spoons.
    Never split a single rigid tray, bowl, or mug into separate rim or handle parts. Use shape:box:WxDxH, shape:ellipsoid:WxDxH, or shape:cylinder:DxDxH (full extents in meters) only for categories without a mesh (food, drinks/liquids, napkins/cloths, forks, flat trays, menu holders/cards).
    Granular completeness rule: list every distinct visible utensil (including knives and forks resting on or partially wrapped in napkins) AND decompose plated meals or layered sandwiches into separate movable items (e.g. bread_base + bacon/filling + top bun for a sandwich; separate egg, toast, hashbrown, bacon, tomato, pastry, scoop, crumble, berry on a plate/bowl — NEVER lump multiple distinct foods into one generic breakfast_food or meal blob). When coffee/latte/tea liquid is visible inside an open mug or cup, include a thin shape:cylinder item (e.g. coffee, relation=inside, support=<mug_name>). Do not hallucinate invisible objects.
    For contents inside plates/bowls/mugs use relation=inside or pack_inside; when a mug or cup sits on a saucer/coaster, list the saucer first and set mug support=<saucer_name> relation=inside; for leaning utensils use lean_on. Use rgba in 0..1; material_crop is a small clean interior swatch. Mesh sizes and wells: """
    content = [
        {"type": "text", "text": prompt + json.dumps(inventory)},
        {"type": "image_url", "image_url": {"url": url}},
    ]
    if review:
        layout, feedback, render = review
        content.append(
            {
                "type": "text",
                "text": "Review the previous layout against the original photo. "
                + "Return only changed or missing complete items by exact existing name (to update) or new name (to add genuinely missing visible utensils, food layers/items, or cup beverages) and the camera. "
                + "Empty items accepts the scene immediately if all visible objects and boxes already match. "
                + "Never freeze a movable object, never rename an existing object, and never split a tray or bowl into separate rim/handle geoms. "
                + "If previous layout is null, return a full plan. "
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
    """Keep untouched IDs, deduplicate Turn-2 renames, and lock mobility before simulation."""
    from .assets import sanitize_mjcf_name

    if not isinstance(patch, dict) or not isinstance(patch.get("items"), list):
        raise ValueError("plan_photo requires an items array")
    items = (
        {
            sanitize_mjcf_name(i["name"]): dict(i, name=sanitize_mjcf_name(i["name"]))
            for i in previous["items"]
        }
        if previous
        else {}
    )
    changed: set[str] = set()
    patch_names = {
        sanitize_mjcf_name(r["name"])
        for r in patch["items"]
        if isinstance(r, dict) and isinstance(r.get("name"), str) and r["name"].strip()
    }
    rename_map: dict[str, str] = {}

    for raw in patch["items"]:
        item = dict(raw)
        raw_name = item.get("name")
        if (
            not isinstance(raw_name, str)
            or not raw_name.strip()
            or not isinstance(item.get("asset_id"), str)
        ):
            raise ValueError("Expected named items with string asset_id")
        name = sanitize_mjcf_name(raw_name)
        item["name"] = name
        if name in changed:
            raise ValueError(f"Duplicate object: {name}")
        changed.add(name)

        # Deduplicate when a review turn renames an existing object (or echoes both old & new names) on the same 2D box
        old = items.get(name, {})
        if (
            not old
            and isinstance(item.get("bbox_norm"), (list, tuple))
            and len(item["bbox_norm"]) == 4
        ):
            new_toks = set(re.findall(r"[a-z]+", name.lower())) - _TRAILING_NAME_MODIFIERS
            new_cat, _ = _parse_vessel_utensil_semantics(name)
            for ok, oit in list(items.items()):
                if ok == name:
                    continue
                if ok in patch_names and ok not in changed:
                    continue
                ob = oit.get("bbox_norm")
                if not (isinstance(ob, (list, tuple)) and len(ob) == 4):
                    continue
                iou_v, _ = bbox_iou_and_center_error(item["bbox_norm"], ob)
                if iou_v < 0.82:
                    continue
                old_toks = set(re.findall(r"[a-z]+", ok.lower())) - _TRAILING_NAME_MODIFIERS
                old_cat, _ = _parse_vessel_utensil_semantics(ok)
                if (new_cat and new_cat == old_cat) or bool(new_toks & old_toks):
                    # Prefer real mesh over shape:* proxy when deduplicating intra-patch clones
                    old_is_mesh = not str(oit.get("asset_id", "")).startswith("shape:")
                    new_is_mesh = not str(item.get("asset_id", "")).startswith("shape:")
                    if old_is_mesh and not new_is_mesh:
                        item = dict(oit)
                        name = ok
                    else:
                        old = items.pop(ok)
                        rename_map[ok] = name
                    break

        if isinstance(item.get("support"), str) and item["support"].strip():
            sup_s = item["support"].strip()
            item["support"] = "floor" if sup_s.lower() == "floor" else sanitize_mjcf_name(sup_s)
        if (
            old.get("dynamic")
            or item.get("role") == "movable"
            or item.get("support") not in (None, "", "floor")
        ):
            item["dynamic"] = True
        else:
            item["dynamic"] = item.get("role") != "fixture"
        item.pop("surface_xy", None)
        if item.get("bbox_norm") is not None and item.get("support"):
            item.pop("surface_uv", None)
        if item.get("support"):
            item.pop("pos", None)
        elif item.get("pos") is None:
            item["support"] = "floor"
        items[name] = item

    if rename_map:
        for it in items.values():
            sup_v = it.get("support")
            if sup_v in rename_map:
                it["support"] = rename_map[sup_v]

    # A repair can introduce a new parent of an existing body. Keep stable order within each level.
    ordered = []
    while items:
        ready = [n for n, i in items.items() if i.get("support") not in items]
        if not ready:
            raise ValueError("Cyclic support chain")
        ordered.extend(items.pop(n) for n in ready)
    raw_cam = patch.get("camera") or (previous or {}).get("camera")
    if not ordered or not isinstance(raw_cam, dict) or not raw_cam.get("anchor"):
        raise ValueError("A named anchor and a non-empty object list are required")
    camera = dict(raw_cam)
    anc_s = sanitize_mjcf_name(str(camera["anchor"]))
    if anc_s in rename_map:
        anc_s = rename_map[anc_s]
    if anc_s in {i["name"] for i in ordered}:
        camera["anchor"] = anc_s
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
        bkey = sanitize_mjcf_name(item["name"])
        if bkey not in bodies:
            continue
        body = bodies[bkey]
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
    upgrade_main_proxies: bool = True,
):
    """One plan, a visual review and at most one optional repair. No model-selected output paths."""
    from .assets import sanitize_mjcf_name
    from .mjcf import write_xml_atomic

    if not 1 <= max_turns <= 3:
        raise ValueError("Expected 1..3 photo turns")
    output.mkdir(parents=True, exist_ok=True)
    previous = review = best = None
    history = []
    img_sz = reference_size([image]) or {"width": 512, "height": 384}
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
            ws, resolved_cat = _build_photo(
                image,
                proposal,
                output / f"attempt_{turn}",
                catalog,
                required_dynamic,
                render=render,
                upgrade_main_proxies=upgrade_main_proxies,
            )
            eff_cam = getattr(ws, "_effective_camera", proposal["camera"])
            eff_proposal = {"items": proposal["items"], "camera": eff_cam}
            record["layout"] = eff_proposal
            result = ws.last_verification
            feedback = {
                k: v for k, v in result.to_dict().items() if k not in ("renders", "xml_sha256")
            }
            offsets = _projection_feedback(ws.xml, eff_proposal, img_sz) if result.compiled else {}
            clipped_fg: list[str] = []
            proxy_main: list[str] = []
            anchor_w_err = 0.0
            if result.compiled:
                proj_b = project_scene_boxes_2d(
                    ws.xml,
                    int(img_sz["width"]),
                    int(img_sz["height"]),
                    camera_name="cam_overview",
                )
                clipped_fg = sorted(k for k, v in proj_b.items() if v.get("clipped"))
                proxy_main = [
                    nm
                    for nm, (aid, _) in ws.body_assets.items()
                    if _is_main_proxy_object(nm, aid, True)
                ]
                anc_k = sanitize_mjcf_name(str(eff_cam.get("anchor", "")))
                anc_b = eff_cam.get("bbox_norm")
                if anc_k in proj_b and isinstance(anc_b, (list, tuple)) and len(anc_b) == 4:
                    anchor_w_err = round(
                        abs(proj_b[anc_k]["width_ratio"] - (float(anc_b[2]) - float(anc_b[0]))),
                        4,
                    )
            feedback["center_offsets_right_down"] = offsets
            feedback["clipped_bodies"] = clipped_fg
            feedback["proxy_main_objects"] = proxy_main
            feedback["anchor_width_ratio_error"] = anchor_w_err
            record["verification"] = feedback
            rendered = result.renders[0]["png_base64"] if result.renders else None
            review = (eff_proposal, feedback, rendered)
            rank = (
                result.settled_stable,
                result.compiled,
                len(proxy_main) == 0,
                len(clipped_fg) == 0,
                anchor_w_err <= 0.08,
                bool(rendered),
                -len(result.failure_reasons),
                result.score,
                len(offsets),
                -sum(math.hypot(*offset) for offset in offsets.values()),
            )
            if best is None or rank >= best[0]:
                best = (rank, ws, eff_proposal, turn, resolved_cat)
            if (
                turn >= 2
                and result.settled_stable
                and not clipped_fg
                and not proxy_main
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
    _, ws, layout, turn, resolved_cat = best
    (output / "layout.json").write_text(
        json.dumps(layout, indent=2, ensure_ascii=False), encoding="utf8"
    )
    write_xml_atomic(output / "scene.xml", ws.xml)
    report = photo_package(
        ws,
        ws.last_verification,
        output,
        catalog=resolved_cat,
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
