"""Minimal, orthogonal atomic toolset exposed to VLM/LLM scene agents and MCP clients."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import xml.etree.ElementTree as ET
import math
from pathlib import Path
from typing import Any, Sequence

from ..spatial.geometry import (
    GeomOBB,
    _add,
    _camera_frame,
    _mat_cols,
    _mat_vec,
    analyze_xml_spatial,
    geom_contains_xy,
    geom_signed_distance,
)
from .assets import AssetCatalog, sanitize_mjcf_name
from .image_ops import crop_and_annotate_image
from .photo import fit_camera, reference_size
from .mjcf import (
    FragmentCache,
    create_base_xml,
    inspect_xml_summary,
    merge_fragment,
    format_xml,
    patch_xml,
    set_xml_camera,
)
from .randomizer import RandomizedVariant, randomize_xml
from .verifier import VerificationReport, is_mujoco_available, settle_xml_poses, verify_mujoco_xml


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "edit_object",
            "description": (
                "Move a top-level object and its supported children by delta_m, remove an unused leaf, "
                "or replace an object in-place (`action='replace'`) with a new `asset_id` while preserving "
                "its parent support, bottom anchor, and any contained/supported child items."
            ),
            "parameters": {
                "type": "object",
                "required": ["name", "action"],
                "properties": {
                    "name": {"type": "string"},
                    "action": {"type": "string", "enum": ["move", "remove", "replace"]},
                    "delta_m": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                    },
                    "asset_id": {
                        "type": "string",
                        "description": "Replacement library asset_id or `shape:...` spec when `action='replace'`.",
                    },
                    "yaw_deg": {"type": "number"},
                    "scale": {"type": "number"},
                    "dynamic": {"type": "boolean"},
                    "settle": {"type": "boolean", "default": True},
                    "rgba": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "material_crop": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_assets",
            "description": (
                "Search the local high-fidelity 3D asset catalog by keywords (English or Chinese) "
                "or category. Returns asset_id, dimensions (bbox_m), mass, friction, support "
                "surfaces, and whether a multi-part convex mesh is available."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords, e.g. 'mug', 'table', '茶几 沙发'.",
                    },
                    "category": {
                        "type": "string",
                        "description": "Optional exact category filter.",
                    },
                    "detailed_only": {
                        "type": "boolean",
                        "description": "Only return multi-part mesh assets.",
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 12},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "insert_asset",
            "description": (
                "Insert (or replace by name) one or multiple local 3D library assets into the current "
                "MuJoCo XML with full 3D mesh & multi-part collision geometry. For multi-object scenes, "
                "pass `items: [{asset_id, name, support, surface_uv, ...}, ...]` to insert an entire "
                "support hierarchy sequentially in ONE turn (put supporters before supported items). "
                "Supports explicit world `pos: [x, y, z]` OR relative surface placement via `support` "
                "('floor' or supporter body name) + `surface_uv: [u, v]` in [-1, 1] (u: -1 left to +1 "
                "right; v: -1 front/near-camera/lower-in-image to +1 back/far-from-camera/higher-in-image) "
                "with automatic resting Z height and collision avoidance. For missing objects ONLY use "
                "asset_id='shape:ellipsoid:0.08x0.04x0.02' (box, cylinder or ellipsoid, full X/Y/Z in meters), "
                "rgba=[r,g,b,1] and mass_kg. Mix freely with real meshes in the same batch. Batch failure rolls back."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "description": (
                            "Optional batch list of assets to insert sequentially in one call "
                            "(recommended whenever placing 2+ objects). Each element accepts the same "
                            "fields (`asset_id`, `name`, `support`, `support_surface`, `surface_uv`, "
                            "`surface_xy`, `pos`, `yaw_deg`, `dynamic`, `scale`, etc.)."
                        ),
                        "items": {
                            "type": "object",
                            "required": ["asset_id", "name"],
                            "properties": {
                                "asset_id": {"type": "string"},
                                "material_crop": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 4,
                                    "maxItems": 4,
                                    "description": "Small clean material swatch [left,top,right,bottom], 0..1, top-left origin. Used on GLB proxy shapes.",
                                },
                                "name": {"type": "string"},
                                "pos": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 3,
                                    "maxItems": 3,
                                },
                                "support": {"type": "string"},
                                "support_surface": {"type": "string"},
                                "relation": {
                                    "type": "string",
                                    "enum": ["on", "inside", "pack_inside", "stack_on", "lean_on"],
                                    "description": (
                                        "Contact relation with `support`: 'on' (default tabletop/floor), "
                                        "'inside'/'pack_inside' (place/pack inside concave plate/bowl inner well "
                                        "avoiding sloped rim), 'stack_on' (CoM-stabilized vertical stack on another "
                                        "item), or 'lean_on' (3D tilted utensil/food leaning against rim/edge)."
                                    ),
                                },
                                "tilt_deg": {
                                    "type": "number",
                                    "description": "Optional 3D pitch angle in degrees (12..45) when `relation='lean_on'`.",
                                },
                                "surface_uv": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 2,
                                    "maxItems": 2,
                                },
                                "surface_xy": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 2,
                                    "maxItems": 2,
                                },
                                "yaw_deg": {"type": "number", "default": 0.0},
                                "dynamic": {"type": "boolean", "default": True},
                                "scale": {"type": "number", "default": 1.0},
                                "clearance_m": {"type": "number", "default": 0.002},
                                "avoid_collisions": {"type": "boolean", "default": True},
                                "mass_kg": {"type": "number"},
                                "friction": {"type": "number"},
                                "rgba": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 4,
                                    "maxItems": 4,
                                },
                            },
                        },
                    },
                    "asset_id": {"type": "string"},
                    "material_crop": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": (
                            "Small clean material swatch [left,top,right,bottom], 0..1, "
                            "top-left origin. Used on GLB proxy shapes."
                        ),
                    },
                    "name": {
                        "type": "string",
                        "description": "Unique MuJoCo body name in the scene.",
                    },
                    "pos": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "[x, y, z] body origin in meters (optional when `support` is set).",
                    },
                    "support": {
                        "type": "string",
                        "description": "'floor' or existing supporter body name (e.g. 'coffee_table', 'cutting_board').",
                    },
                    "support_surface": {
                        "type": "string",
                        "description": "Optional surface name on multi-tier furniture (e.g. 'top', 'seat', 'lower', 'middle', 'upper').",
                    },
                    "relation": {
                        "type": "string",
                        "enum": ["on", "inside", "pack_inside", "stack_on", "lean_on"],
                        "default": "on",
                        "description": (
                            "Contact relation with `support`: 'on' (default), 'inside'/'pack_inside' "
                            "(pack inside concave plate/bowl inner well without riding the rim), "
                            "'stack_on' (CoM-stabilized stack), or 'lean_on' (3D angled leaning pose)."
                        ),
                    },
                    "tilt_deg": {
                        "type": "number",
                        "description": "Optional 3D pitch angle in degrees (12..45) for `relation='lean_on'`.",
                    },
                    "settle": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "If true, run quasi-static MuJoCo Drop-and-Settle right after insertion "
                            "and bake settled 6-DoF equilibrium poses (pos + quat) into the XML."
                        ),
                    },
                    "surface_uv": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "[u, v] normalized in [-1, 1] on supporter: u=-1 left..+1 right; v=-1 front(near)..+1 back(far).",
                    },
                    "surface_xy": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "[dx, dy] offset in meters from supporter surface center.",
                    },
                    "yaw_deg": {"type": "number", "default": 0.0},
                    "dynamic": {"type": "boolean", "default": True},
                    "scale": {"type": "number", "default": 1.0},
                    "clearance_m": {"type": "number", "default": 0.002},
                    "avoid_collisions": {"type": "boolean", "default": True},
                    "mass_kg": {"type": "number"},
                    "friction": {"type": "number"},
                    "rgba": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "configure_camera",
            "description": (
                "Align a scene camera viewpoint (e.g. to match a reference image's viewing angle "
                "and framing) using intuitive spherical angles or presets ('front', 'front_right', "
                "'front_left', 'top') without hand-computing orthonormal xyaxes vectors."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "default": "cam_overview"},
                    "preset": {
                        "type": "string",
                        "enum": ["front", "front_right", "front_left", "top", "back"],
                    },
                    "azimuth_deg": {
                        "type": "number",
                        "description": "-90 = front (-Y looking +Y), -45 = front-right oblique, -135 = front-left.",
                    },
                    "elevation_deg": {
                        "type": "number",
                        "description": "Camera elevation angle in degrees (e.g. 25..45).",
                    },
                    "distance_m": {
                        "type": "number",
                        "description": "Distance from lookat target in meters (auto-framed if omitted).",
                    },
                    "lookat": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                    },
                    "fovy": {"type": "number"},
                    "anchor": {
                        "type": "string",
                        "description": "Existing main body, ideally a round plate. Fits target and distance from bbox_norm. Use azimuth_deg for oblique views.",
                    },
                    "bbox_norm": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Reference anchor box [left,top,right,bottom] in 0..1. Provide elevation_deg for non-round objects.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_xml",
            "description": (
                "Write or completely replace the current MuJoCo MJCF XML string. Use freely for "
                "custom geometry, lighting, walls, cameras, joints, or full hand-authored scenes."
            ),
            "parameters": {
                "type": "object",
                "required": ["xml"],
                "properties": {
                    "xml": {
                        "type": "string",
                        "description": "Complete MuJoCo <mujoco>...</mujoco> XML.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_xml",
            "description": (
                "Apply a targeted substring replacement to the current MuJoCo XML (low token cost "
                "for adjusting poses, sizes, colors, lights, cameras, or physical parameters)."
            ),
            "parameters": {
                "type": "object",
                "required": ["old_text", "new_text"],
                "properties": {
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_xml",
            "description": (
                "Compile the current MuJoCo XML, run settling physics, and render multi-view RGB "
                "images. Returns objective compilation errors, penetration depth, drift/falls, "
                "and rendered views for visual self-critique."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "settle_steps": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 1000,
                        "default": 150,
                    },
                    "render": {"type": "boolean", "default": True},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "randomize_xml",
            "description": (
                "Generate deterministic collision-checked layout/physics randomizations directly "
                "from the current MuJoCo XML using fast in-place MjModel parameter patching."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "count": {"type": "integer", "minimum": 1, "maximum": 100, "default": 5},
                    "seed": {"type": "integer", "default": 42},
                    "xy_jitter_m": {"type": "number", "default": 0.08},
                    "yaw_jitter_deg": {"type": "number", "default": 25.0},
                    "mass_scale_min": {"type": "number", "default": 1.0},
                    "mass_scale_max": {"type": "number", "default": 1.0},
                    "friction_scale_min": {"type": "number", "default": 1.0},
                    "friction_scale_max": {"type": "number", "default": 1.0},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "settle_scene",
            "description": (
                "Run quasi-static overdamped MuJoCo physics settling ('Drop-and-Settle') and bake the "
                "resulting equilibrium 6-DoF poses (`pos` + `quat`) back into the current XML. Highly "
                "recommended after placing food inside concave plates/bowls, multi-item stacking, or "
                "`relation='lean_on'` utensils so objects nestle naturally with near-zero drift."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {"type": "integer", "minimum": 30, "maximum": 600, "default": 220},
                    "target_bodies": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional subset of dynamic body names to settle (freezes other bodies).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_image_crop",
            "description": (
                "Crop and magnify a region `[x_min, y_min, x_max, y_max]` (normalized 0..1, top-left=(0,0), "
                "bottom-right=(1,1)) of the reference image, overlaying a `surface_uv` coordinate ruler "
                "(`U=-1..+1` left-to-right, `V=+1 FAR` at top to `V=-1 NEAR` at bottom). Use this to zoom "
                "into plates, bowls, trays, or cluttered clusters to see exact food stacking & relative UVs."
            ),
            "parameters": {
                "type": "object",
                "required": ["bbox_norm"],
                "properties": {
                    "bbox_norm": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "[x_min, y_min, x_max, y_max] in normalized [0, 1] image coordinates.",
                    },
                    "label": {
                        "type": "string",
                        "description": "Short label, e.g. 'plate_closeup'.",
                    },
                    "image_index": {"type": "integer", "minimum": 0, "default": 0},
                    "draw_uv_grid": {"type": "boolean", "default": True},
                },
            },
        },
    },
]


NAKED_EDIT_TOOLS: tuple[str, ...] = ("write_xml", "edit_xml")


@dataclass
class SceneWorkspace:
    """Mutable working XML and latest verification/randomization artifacts for one run."""

    xml: str = field(default_factory=create_base_xml)
    modified: bool = False
    render_root: Path | None = None
    reference_images: tuple[Path, ...] = ()
    allow_static: bool = False
    required_dynamic: tuple[str, ...] = ()
    verify_count: int = 0
    crop_count: int = 0
    last_verification: VerificationReport | None = None
    variants: list[RandomizedVariant] = field(default_factory=list)
    body_assets: dict[str, tuple[str, float]] = field(default_factory=dict)
    material_crops: dict[str, tuple[float, ...]] = field(default_factory=dict)
    body_supports: dict[str, str] = field(default_factory=dict)
    declared_movable: set[str] = field(default_factory=set)

    def physics_contract(self) -> dict:
        movable = self.declared_movable | set(self.required_dynamic)
        return {
            "required_dynamic": tuple(sorted(movable)),
            "required_supports": tuple(
                (k, v) for k, v in self.body_supports.items() if k in movable
            ),
            "allow_static": self.allow_static,
        }


def _translate_bodies_in_xml(
    scene_xml: str,
    body_names: Sequence[str],
    delta: tuple[float, float, float],
) -> tuple[str, list[str]]:
    """Translate top-level `<worldbody><body name=.../>` entries by `delta`."""
    import xml.etree.ElementTree as ET
    from .mjcf import format_xml

    targets = set(body_names)
    if not targets or (abs(delta[0]) < 1e-7 and abs(delta[1]) < 1e-7 and abs(delta[2]) < 1e-7):
        return scene_xml, []
    root = ET.fromstring(scene_xml)
    world = root.find("worldbody")
    if world is None:
        return scene_xml, []
    moved: list[str] = []
    for body in world.findall("body"):
        bn = body.attrib.get("name", "")
        if bn in targets:
            parts = [float(v) for v in body.attrib.get("pos", "0 0 0").split()]
            while len(parts) < 3:
                parts.append(0.0)
            nx, ny, nz = parts[0] + delta[0], parts[1] + delta[1], parts[2] + delta[2]
            body.set("pos", f"{nx:.6g} {ny:.6g} {nz:.6g}")
            moved.append(bn)
    return (format_xml(root) if moved else scene_xml), moved


_SURFACE_ALIASES: dict[str, tuple[str, ...]] = {
    "bottom": ("lower", "shelf_0", "bottom"),
    "bottom_tier": ("lower", "shelf_0", "bottom"),
    "lower": ("lower", "shelf_0"),
    "mid": ("middle", "shelf_1"),
    "middle": ("middle", "shelf_1"),
    "middle_tier": ("middle", "shelf_1"),
    "upper": ("upper", "top", "shelf_2"),
    "top_tier": ("upper", "top"),
    "top": ("top", "upper", "cooktop", "seat"),
    "seat": ("seat", "top"),
}


def _lean_quat_wxyz(
    azimuth_rad: float,
    tilt_deg: float,
    pre_yaw_deg: float = 0.0,
) -> tuple[float, float, float, float]:
    """Compute quaternion `Rz(azimuth) * Ry(-tilt) * Rz(pre_yaw)` so lower end dips inward & upper end rises outward."""

    def _qmul(
        a: tuple[float, float, float, float],
        b: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        aw, ax_q, ay_q, az_q = a
        bw, bx_q, by_q, bz_q = b
        return (
            aw * bw - ax_q * bx_q - ay_q * by_q - az_q * bz_q,
            aw * bx_q + ax_q * bw + ay_q * bz_q - az_q * by_q,
            aw * by_q - ax_q * bz_q + ay_q * bw + az_q * bx_q,
            aw * bz_q + ax_q * by_q - ay_q * bx_q + az_q * bw,
        )

    qz_az = (math.cos(azimuth_rad / 2.0), 0.0, 0.0, math.sin(azimuth_rad / 2.0))
    t_rad = -math.radians(float(tilt_deg))
    qy_t = (math.cos(t_rad / 2.0), 0.0, math.sin(t_rad / 2.0), 0.0)
    p_rad = math.radians(float(pre_yaw_deg))
    qz_pre = (math.cos(p_rad / 2.0), 0.0, 0.0, math.sin(p_rad / 2.0))
    q = _qmul(_qmul(qz_az, qy_t), qz_pre)
    n = math.sqrt(sum(v * v for v in q)) or 1.0
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def _camera_horizontal_axes(
    scene_xml: str, sp: Any
) -> tuple[tuple[float, float], tuple[float, float]]:
    import xml.etree.ElementTree as ET

    try:
        root_el = ET.fromstring(scene_xml)
        compiler = root_el.find("compiler")
        ang_deg = compiler is None or compiler.attrib.get("angle", "degree").lower() != "radian"
        eseq = compiler.attrib.get("eulerseq", "xyz") if compiler is not None else "xyz"
        _, cam_right, _, cam_fwd = _camera_frame(
            root_el, sp.bodies, angle_degrees=ang_deg, eulerseq=eseq
        )
        rn = math.hypot(cam_right[0], cam_right[1])
        cam_rx, cam_ry = (cam_right[0] / rn, cam_right[1] / rn) if rn > 1e-6 else (1.0, 0.0)
        fn = math.hypot(cam_fwd[0], cam_fwd[1])
        cam_fx, cam_fy = (cam_fwd[0] / fn, cam_fwd[1] / fn) if fn > 1e-6 else (-cam_ry, cam_rx)
        return (cam_rx, cam_ry), (cam_fx, cam_fy)
    except Exception:
        return (1.0, 0.0), (0.0, 1.0)


def _uv_to_supporter_local_xy(
    u: float,
    v: float,
    ax: tuple[float, float, float],
    ay: tuple[float, float, float],
    hx_lim: float,
    hy_lim: float,
    cam_r: tuple[float, float],
    cam_f: tuple[float, float],
) -> tuple[float, float]:
    # Project actual camera axes into the support frame, not the nearest cardinal direction.
    right = (ax[0] * cam_r[0] + ax[1] * cam_r[1], ay[0] * cam_r[0] + ay[1] * cam_r[1])
    forward = (ax[0] * cam_f[0] + ax[1] * cam_f[1], ay[0] * cam_f[0] + ay[1] * cam_f[1])
    return (
        hx_lim * max(-1, min(1, u * right[0] + v * forward[0])),
        hy_lim * max(-1, min(1, u * right[1] + v * forward[1])),
    )


def _apply_curved_rolling_friction(body_elem: ET.Element, dynamic: bool) -> ET.Element:
    """Add realistic torsional/rolling friction (`condim=6`) to dynamic curved geoms to damp rocking."""
    if not dynamic:
        return body_elem
    from copy import deepcopy

    cloned: ET.Element | None = None
    for idx, geom in enumerate(body_elem.findall("geom")):
        if geom.get("contype") == "0" or geom.get("conaffinity") == "0" or geom.get("group") == "1":
            continue
        gtype = (geom.get("type") or "").strip().lower()
        if gtype not in {"ellipsoid", "sphere", "capsule", "cylinder"}:
            continue
        if cloned is None:
            cloned = deepcopy(body_elem)
        target_g = cloned.findall("geom")[idx]
        if not target_g.get("condim"):
            target_g.set("condim", "6")
        raw_f = (target_g.get("friction") or "").split()
        vals = [float(v) for v in raw_f] if raw_f else [0.6]
        slide = max(0.35, vals[0])
        torsion = max(0.012, vals[1] if len(vals) > 1 else 0.0)
        roll = max(0.008, vals[2] if len(vals) > 2 else 0.0)
        target_g.set("friction", f"{slide:.4g} {torsion:.4g} {roll:.4g}")
    return cloned if cloned is not None else body_elem


def _pack_cavity_items_2d(
    radii: Sequence[float],
    anchors_uv: Sequence[tuple[float, float]],
    well_radius_m: float,
    opening_radius_m: float,
    *,
    shallow_plate: bool = False,
) -> list[tuple[float, float]]:
    """Jointly pack `M >= 2` items inside a circular/elliptical concave container inner well.

    Minimizes pairwise soft-sphere overlap + rim boundary violation while preserving relative
    camera-aligned `surface_uv` ordering (`u` left->right, `v` near->far).
    """
    m = len(radii)
    if m == 0:
        return []
    open_frac = 0.93 if shallow_plate else 0.89
    area_need = math.sqrt(sum(r * r for r in radii))
    max_anc = max((math.hypot(u, v) for u, v in anchors_uv), default=0.0)
    anc_r = well_radius_m + (opening_radius_m * open_frac - well_radius_m) * min(
        1.0, max(0.0, (max_anc - 0.30) / 0.70)
    )
    r_bound = max(well_radius_m, anc_r, min(opening_radius_m * open_frac, 1.16 * area_need))

    pts: list[list[float]] = []
    targets: list[tuple[float, float]] = []
    edge_pad = 0.58 if shallow_plate else 0.72
    for idx, (r_i, (u_i, v_i)) in enumerate(zip(radii, anchors_uv)):
        lim_i = max(0.005, r_bound - r_i * edge_pad)
        if abs(u_i) < 1e-3 and abs(v_i) < 1e-3 and m > 1:
            ang = idx * (2.0 * math.pi / m)
            tx, ty = 0.45 * lim_i * math.cos(ang), 0.45 * lim_i * math.sin(ang)
        else:
            tx, ty = u_i * lim_i, v_i * lim_i
            d_t = math.hypot(tx, ty)
            if d_t > lim_i and d_t > 1e-6:
                tx, ty = tx * (lim_i / d_t), ty * (lim_i / d_t)
        pts.append([tx, ty])
        targets.append((tx, ty))

    spring_k = 0.14 if shallow_plate else 0.06
    sep_push = 0.44 if (shallow_plate and m >= 4) else 0.52
    for _ in range(90):
        # 1) Pairwise separation
        for i in range(m):
            for j in range(i + 1, m):
                dx = pts[j][0] - pts[i][0]
                dy = pts[j][1] - pts[i][1]
                d = math.hypot(dx, dy)
                min_d = radii[i] + radii[j] + (0.002 if shallow_plate else 0.0035)
                if d < min_d:
                    if d < 1e-6:
                        ang = (i + j + 1) * 1.1
                        ux, uy = math.cos(ang), math.sin(ang)
                    else:
                        ux, uy = dx / d, dy / d
                    push = sep_push * (min_d - d)
                    pts[i][0] -= ux * push
                    pts[i][1] -= uy * push
                    pts[j][0] += ux * push
                    pts[j][1] += uy * push
        # 2) Anchor spring + circular cavity well clamping
        for i in range(m):
            pts[i][0] += spring_k * (targets[i][0] - pts[i][0])
            pts[i][1] += spring_k * (targets[i][1] - pts[i][1])
            lim_i = max(0.004, r_bound - radii[i] * edge_pad)
            d_c = math.hypot(pts[i][0], pts[i][1])
            if d_c > lim_i and d_c > 1e-6:
                scale_c = lim_i / d_c
                pts[i][0] *= scale_c
                pts[i][1] *= scale_c

    return [(p[0], p[1]) for p in pts]


def resolve_lean_placement(
    scene_xml: str,
    catalog: AssetCatalog,
    fragments: FragmentCache,
    *,
    asset_id: str,
    body_name: str,
    support: str,
    surface_uv: Sequence[float] | None = None,
    yaw_deg: float | None = None,
    tilt_deg: float | None = None,
    dynamic: bool = True,
    scale: float = 1.0,
    clearance_m: float = 0.0015,
    body_assets: dict[str, tuple[str, float]] | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float], list[float]]:
    """Resolve a 3D pitched `relation='lean_on'` pose `(pos, quat_wxyz, nudge_xy)` on a rim or edge."""
    entry = catalog.get(asset_id)
    sp = analyze_xml_spatial(scene_xml)
    obj_sx, obj_sy, obj_sz = (d * scale for d in entry.bbox_m)
    clean_bname = sanitize_mjcf_name(body_name)

    sup_clean = support.strip()
    sup_key = sup_clean if sup_clean in sp.bodies else sanitize_mjcf_name(sup_clean)
    if sup_key not in sp.bodies:
        raise KeyError(
            f"support body {support!r} not found in current XML (existing bodies: {sorted(k for k in sp.bodies if k != '_world_static')})"
        )
    sup_body = sp.bodies[sup_key]
    ax, ay, _ = _mat_cols(sup_body.world_rotation)

    sup_scale = 1.0
    sup_cavity: dict[str, Any] | None = None
    if body_assets and sup_key in body_assets:
        sup_aid, sup_scale = body_assets[sup_key]
        sup_cavity = catalog.get(sup_aid).cavity

    if sup_cavity is not None:
        cc = (
            float(sup_cavity["center_xy"][0]) * sup_scale,
            float(sup_cavity["center_xy"][1]) * sup_scale,
            float(sup_cavity["well_bottom_z"]) * sup_scale,
        )
        anchor_w = _add(sup_body.world_pos, _mat_vec(sup_body.world_rotation, cc))
        r_well = float(sup_cavity["well_radius_m"]) * sup_scale
        r_open = float(sup_cavity["opening_radius_m"]) * sup_scale
        z_floor_w = anchor_w[2]
        z_rim_w = sup_body.world_pos[2] + float(sup_cavity["rim_z"]) * sup_scale
    else:
        anchor_w = (sup_body.world_center[0], sup_body.world_center[1], sup_body.aabb_max[2])
        r_well = 0.6 * min(sup_body.aabb_half_extents[0], sup_body.aabb_half_extents[1])
        r_open = 0.88 * min(sup_body.aabb_half_extents[0], sup_body.aabb_half_extents[1])
        z_floor_w = sup_body.aabb_min[2]
        z_rim_w = sup_body.aabb_max[2]

    cam_r, cam_f = _camera_horizontal_axes(scene_xml, sp)
    if (
        surface_uv is not None
        and len(surface_uv) == 2
        and (abs(float(surface_uv[0])) > 1e-3 or abs(float(surface_uv[1])) > 1e-3)
    ):
        u = max(-1.0, min(1.0, float(surface_uv[0])))
        v = max(-1.0, min(1.0, float(surface_uv[1])))
        dir_wx = cam_r[0] * u + cam_f[0] * v
        dir_wy = cam_r[1] * u + cam_f[1] * v
        base_az = math.atan2(dir_wy, dir_wx)
    elif yaw_deg is not None and abs(float(yaw_deg)) > 1e-3:
        base_az = math.radians(float(yaw_deg))
    else:
        base_az = math.atan2(cam_r[1] * 0.8 + cam_f[1] * 0.35, cam_r[0] * 0.8 + cam_f[0] * 0.35)

    long_is_y = obj_sy > obj_sx * 1.15
    pre_yaw = 90.0 if long_is_y else 0.0
    # Orient wider scoop/head end downward into the vessel (`-r, -z`) and narrower handle upward over the rim
    parts_meta = catalog.load_mesh_parts(asset_id)
    if parts_meta:
        axis_idx = 1 if long_is_y else 0
        cross_idx = 0 if long_is_y else 1
        half_span = 0.25 * (obj_sy if long_is_y else obj_sx)
        pos_w = 0.0
        neg_w = 0.0
        for pm in parts_meta:
            if pm.get("role") != "visual":
                continue
            for vx in pm.get("vertices", ()):
                if vx[axis_idx] > half_span:
                    pos_w = max(pos_w, abs(float(vx[cross_idx])))
                elif vx[axis_idx] < -half_span:
                    neg_w = max(neg_w, abs(float(vx[cross_idx])))
        if (not long_is_y and pos_w > neg_w * 1.25) or (long_is_y and neg_w > pos_w * 1.25):
            pre_yaw += 180.0
    long_len = max(obj_sx, obj_sy)
    short_w = min(obj_sx, obj_sy)
    cavity_occupied = False
    if sup_cavity is not None:
        for oname, obody in sp.bodies.items():
            if oname in {clean_bname, sup_key} or not obody.dynamic:
                continue
            if (
                math.hypot(obody.world_center[0] - anchor_w[0], obody.world_center[1] - anchor_w[1])
                < r_open
                and obody.aabb_min[2] < z_rim_w + 0.01
                and obody.aabb_max[2] > z_floor_w
            ):
                cavity_occupied = True
                break

    if tilt_deg is not None:
        eff_tilt = max(8.0, min(68.0, float(tilt_deg)))
    elif sup_cavity is not None:
        nat_tilt = math.degrees(
            math.atan2(max(0.012, z_rim_w - z_floor_w), max(0.03, r_open + 0.75 * r_well))
        )
        # Ensure long utensils (`L > 1.5 * r_open`) tilt steeply enough that their CoM stays strictly
        # inside the vessel rim fulcrum (`<= 0.66 * r_open`) when the lower tip rests inside the well.
        r_tip_est = (-0.18 if cavity_occupied else -0.60) * r_well
        cos_max = min(0.92, max(0.38, (0.66 * r_open - r_tip_est) / max(0.02, 0.5 * long_len)))
        min_stable_tilt = math.degrees(math.acos(cos_max))
        eff_tilt = max(14.0, min(66.0, max(nat_tilt, min_stable_tilt)))
    else:
        eff_tilt = 18.0
    cos_t = math.cos(math.radians(eff_tilt))
    sin_t = math.sin(math.radians(eff_tilt))

    if sup_cavity is not None:
        r_tip_target = (-0.22 if cavity_occupied else -0.62) * r_well
        r_center = max(0.0, min(r_open * 0.64, r_tip_target + 0.48 * long_len * cos_t))
    else:
        r_center = max(0.01, r_open * 0.72)

    other_geoms_map: dict[
        str,
        tuple[
            tuple[tuple[float, float, float], tuple[float, float, float]],
            list[tuple[GeomOBB, tuple[tuple[float, float, float], tuple[float, float, float]]]],
        ],
    ] = {}
    for oname, obody in sp.bodies.items():
        if oname == clean_bname or not obody.geoms:
            continue
        other_geoms_map[oname] = (
            (obody.aabb_min, obody.aabb_max),
            [(og, og.aabb()) for og in obody.geoms],
        )

    def _cavity_surface_z(px: float, py: float) -> float | None:
        if sup_cavity is None:
            return None
        rad = math.hypot(px - anchor_w[0], py - anchor_w[1])
        if rad <= r_well:
            return z_floor_w
        if rad <= r_open + 0.014:
            t_wall = min(1.0, (rad - r_well) / max(0.004, r_open - r_well))
            return z_floor_w + t_wall * (z_rim_w - z_floor_w)
        return None

    req_wx = anchor_w[0] + r_center * math.cos(base_az)
    req_wy = anchor_w[1] + r_center * math.sin(base_az)
    best_pose: tuple[tuple[float, float, float], tuple[float, float, float, float]] | None = None
    best_score = 1e18

    for az_off_deg in (
        0.0,
        20.0,
        -20.0,
        40.0,
        -40.0,
        65.0,
        -65.0,
        95.0,
        -95.0,
        135.0,
        -135.0,
        180.0,
    ):
        az = base_az + math.radians(az_off_deg)
        quat = _lean_quat_wxyz(az, eff_tilt, pre_yaw)
        a0, b0, det0, _ = fragments.get_or_build(
            asset_id,
            name=clean_bname,
            pos=(0.0, 0.0, 0.0),
            quat_wxyz=quat,
            dynamic=dynamic,
            scale=scale,
        )
        cand_xml0 = merge_fragment(
            create_base_xml(), a0, b0, enable_multiccd=det0, replace_existing=True
        )
        cand_b0 = analyze_xml_spatial(cand_xml0).bodies.get(clean_bname)
        if cand_b0 is None or not cand_b0.geoms:
            continue
        c_aabb0 = (cand_b0.aabb_min, cand_b0.aabb_max)
        c_geoms0 = [(g, g.aabb()) for g in cand_b0.geoms]
        cx_w = anchor_w[0] + r_center * math.cos(az)
        cy_w = anchor_w[1] + r_center * math.sin(az)
        ca, sa = math.cos(az), math.sin(az)

        def _lean_collides(cz_w: float) -> bool:
            if sup_cavity is not None:
                # Exact analytical frustum check against the concave vessel's floor, sloped inner wall & rim
                half_l = 0.5 * long_len
                half_w = 0.42 * short_w
                half_t = 0.5 * obj_sz
                for s_frac in (-0.98, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 0.98):
                    s_d = s_frac * half_l
                    p_r = s_d * cos_t + half_t * sin_t
                    p_z = cz_w + s_d * sin_t - half_t * cos_t
                    for w_frac in (-1.0, 0.0, 1.0):
                        w_d = w_frac * half_w
                        px = cx_w + p_r * ca - w_d * sa
                        py = cy_w + p_r * sa + w_d * ca
                        z_surf = _cavity_surface_z(px, py)
                        if z_surf is not None and p_z < z_surf - 0.0005:
                            return True
            for oname, ((o_min, o_max), o_geoms) in other_geoms_map.items():
                if sup_cavity is not None and oname == sup_key:
                    continue
                tol = 0.0018 if oname == sup_key else -0.001
                pad = max(0.0, -tol)
                if (
                    c_aabb0[1][0] + cx_w + pad < o_min[0]
                    or o_max[0] + pad < c_aabb0[0][0] + cx_w
                    or c_aabb0[1][1] + cy_w + pad < o_min[1]
                    or o_max[1] + pad < c_aabb0[0][1] + cy_w
                    or c_aabb0[1][2] + cz_w + pad < o_min[2]
                    or o_max[2] + pad < c_aabb0[0][2] + cz_w
                ):
                    continue
                for g0, (g0_min, g0_max) in c_geoms0:
                    g_sh = GeomOBB(
                        name=g0.name,
                        body_name=g0.body_name,
                        geom_type=g0.geom_type,
                        center=(g0.center[0] + cx_w, g0.center[1] + cy_w, g0.center[2] + cz_w),
                        rotation=g0.rotation,
                        half_extents=g0.half_extents,
                    )
                    for og, (og_min, og_max) in o_geoms:
                        if (
                            g0_max[0] + cx_w + pad < og_min[0]
                            or og_max[0] + pad < g0_min[0] + cx_w
                            or g0_max[1] + cy_w + pad < og_min[1]
                            or og_max[1] + pad < g0_min[1] + cy_w
                            or g0_max[2] + cz_w + pad < og_min[2]
                            or og_max[2] + pad < g0_min[2] + cz_w
                        ):
                            continue
                        sd, _ = geom_signed_distance(g_sh, og)
                        if sd < -tol:
                            return True
            return False

        z_lo = z_floor_w - c_aabb0[0][2] + float(clearance_m)
        z_hi = z_rim_w - c_aabb0[0][2] + 0.45 * long_len + 0.03
        if not _lean_collides(z_hi):
            lo, hi = z_lo, z_hi
            for _ in range(11):
                mid = 0.5 * (lo + hi)
                if _lean_collides(mid):
                    lo = mid
                else:
                    hi = mid
            tip_world_z = hi + c_aabb0[0][2]
            score = tip_world_z + 0.008 * abs(math.radians(az_off_deg))
            if score < best_score:
                best_score = score
                best_pose = ((cx_w, cy_w, hi + float(clearance_m)), quat)
            if az_off_deg == 0.0 and tip_world_z <= z_floor_w + 0.35 * max(
                0.02, z_rim_w - z_floor_w
            ):
                break

    if best_pose is None:
        quat = _lean_quat_wxyz(base_az, eff_tilt, pre_yaw)
        best_pose = ((req_wx, req_wy, z_rim_w + 0.5 * obj_sz + 0.01), quat)

    pos_out, quat_out = best_pose
    return pos_out, quat_out, [round(pos_out[0] - req_wx, 5), round(pos_out[1] - req_wy, 5)]


def resolve_support_placement(
    scene_xml: str,
    catalog: AssetCatalog,
    fragments: FragmentCache,
    *,
    asset_id: str,
    body_name: str,
    support: str,
    support_surface: str | None = None,
    relation: str = "on",
    surface_uv: Sequence[float] | None = None,
    surface_xy: Sequence[float] | None = None,
    pos_hint: Sequence[float] | None = None,
    yaw_deg: float = 0.0,
    dynamic: bool = True,
    scale: float = 1.0,
    clearance_m: float = 0.002,
    avoid_collisions: bool = True,
    body_assets: dict[str, tuple[str, float]] | None = None,
) -> tuple[tuple[float, float, float], list[float]]:
    """Resolve exact 3D resting `[x, y, z]` on a support surface with optional collision nudge."""
    entry = catalog.get(asset_id)
    sp = analyze_xml_spatial(scene_xml)
    obj_sx, obj_sy, obj_sz = (d * scale for d in entry.bbox_m)
    clean_bname = sanitize_mjcf_name(body_name)

    # Pre-analyze candidate's exact collision OBBs once at origin `(0, 0, 0)` so resting-Z and
    # spiral collision checks execute in microseconds via AABB-culled OBB math without XML reparsing.
    a0, b0, det0, _ = fragments.get_or_build(
        asset_id,
        name=clean_bname,
        pos=(0.0, 0.0, 0.0),
        yaw_deg=yaw_deg,
        dynamic=dynamic,
        scale=scale,
    )
    cand_xml0 = merge_fragment(
        create_base_xml(), a0, b0, enable_multiccd=det0, replace_existing=True
    )
    cand_body0 = analyze_xml_spatial(cand_xml0).bodies.get(clean_bname)
    if cand_body0 is not None and cand_body0.geoms:
        cand_z_min_rel = cand_body0.aabb_min[2]
        cand_center_xy_rel = (cand_body0.world_center[0], cand_body0.world_center[1])
        cand_aabb0 = (cand_body0.aabb_min, cand_body0.aabb_max)
        cand_geoms0 = [(g, g.aabb()) for g in cand_body0.geoms]
    else:
        cand_z_min_rel = -0.5 * obj_sz
        cand_center_xy_rel = (0.0, 0.0)
        cand_aabb0 = (
            (-0.5 * obj_sx, -0.5 * obj_sy, -0.5 * obj_sz),
            (0.5 * obj_sx, 0.5 * obj_sy, 0.5 * obj_sz),
        )
        cand_geoms0 = []

    sup_clean = support.strip()
    matched_surf: dict[str, Any] | None = None
    sup_key: str | None = None
    if sup_clean.lower() == "floor":
        surf_center = (0.0, 0.0, 0.0)
        ax, ay = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
        surf_sx, surf_sy = 3.6, 3.6
        is_floor = True
    else:
        sup_key = sup_clean if sup_clean in sp.bodies else sanitize_mjcf_name(sup_clean)
        if sup_key not in sp.bodies:
            raise KeyError(
                f"support body {support!r} not found in current XML (existing bodies: {sorted(k for k in sp.bodies if k != '_world_static')})"
            )
        sup_body = sp.bodies[sup_key]
        ax, ay, _ = _mat_cols(sup_body.world_rotation)
        is_floor = False

        # Match catalog support_surfaces or concave `cavity` (`inner_well`) metadata.
        sup_scale = 1.0
        sup_cavity: dict[str, Any] | None = None
        if body_assets and sup_key in body_assets:
            sup_aid, sup_scale = body_assets[sup_key]
            sup_entry = catalog.get(sup_aid)
            sup_cavity = sup_entry.cavity
            surfs = list(sup_entry.support_surfaces)
            if surfs and relation.lower() not in {"inside", "pack_inside"}:
                req = (support_surface or "top").strip().lower()
                candidates = (req, *_SURFACE_ALIASES.get(req, ()))
                for cand in candidates:
                    matched_surf = next(
                        (s for s in surfs if str(s.get("name", "")).lower() == cand),
                        None,
                    )
                    if matched_surf is not None:
                        break
                if matched_surf is None:
                    matched_surf = surfs[-1]

        rel_mode = relation.strip().lower()
        if matched_surf is not None and matched_surf.get("center") and matched_surf.get("size"):
            lc = tuple(float(v) * sup_scale for v in matched_surf["center"])
            surf_center = _add(sup_body.world_pos, _mat_vec(sup_body.world_rotation, lc))  # type: ignore[arg-type]
            surf_sx = float(matched_surf["size"][0]) * sup_scale
            surf_sy = float(matched_surf["size"][1]) * sup_scale
        elif sup_cavity is not None and (
            rel_mode in {"inside", "pack_inside"}
            or max(obj_sx, obj_sy) <= 2.0 * float(sup_cavity["opening_radius_m"]) * sup_scale * 0.96
        ):
            # Confine placement to the container's flat inner well (`inner_well`), expanding toward
            # `opening_radius_m` only if the placed food/object exceeds the flat floor diameter.
            cc_local = (
                float(sup_cavity["center_xy"][0]) * sup_scale,
                float(sup_cavity["center_xy"][1]) * sup_scale,
                float(sup_cavity["well_bottom_z"]) * sup_scale,
            )
            surf_center = _add(sup_body.world_pos, _mat_vec(sup_body.world_rotation, cc_local))
            well_sx = float(sup_cavity["well_size_xy"][0]) * sup_scale
            well_sy = float(sup_cavity["well_size_xy"][1]) * sup_scale
            cav_depth = (
                float(sup_cavity["rim_z"]) - float(sup_cavity["well_bottom_z"])
            ) * sup_scale
            open_frac = 0.93 if cav_depth < 0.028 else 0.90
            open_d = 2.0 * float(sup_cavity["opening_radius_m"]) * sup_scale * open_frac
            req_span = (
                2.0 * max(abs(float(surface_xy[0])), abs(float(surface_xy[1])))
                + max(obj_sx, obj_sy)
                + 0.015
                if surface_xy is not None and len(surface_xy) == 2
                else 0.0
            )
            surf_sx = max(well_sx, min(open_d, max(max(obj_sx, obj_sy) + 0.02, req_span)))
            surf_sy = max(well_sy, min(open_d, max(max(obj_sx, obj_sy) + 0.02, req_span)))
        else:
            top_z = sup_body.aabb_max[2]
            if sup_body.geoms:
                min_lx, max_lx = 1e18, -1e18
                min_ly, max_ly = 1e18, -1e18
                for g in sup_body.geoms:
                    gx_cols = _mat_cols(g.rotation)
                    rel_x = g.center[0] - sup_body.world_pos[0]
                    rel_y = g.center[1] - sup_body.world_pos[1]
                    cx_l = rel_x * ax[0] + rel_y * ax[1]
                    cy_l = rel_x * ay[0] + rel_y * ay[1]
                    rx_l = sum(
                        abs(gx_cols[i][0] * ax[0] + gx_cols[i][1] * ax[1]) * g.half_extents[i]
                        for i in range(3)
                    )
                    ry_l = sum(
                        abs(gx_cols[i][0] * ay[0] + gx_cols[i][1] * ay[1]) * g.half_extents[i]
                        for i in range(3)
                    )
                    min_lx = min(min_lx, cx_l - rx_l)
                    max_lx = max(max_lx, cx_l + rx_l)
                    min_ly = min(min_ly, cy_l - ry_l)
                    max_ly = max(max_ly, cy_l + ry_l)
                mid_lx = 0.5 * (min_lx + max_lx)
                mid_ly = 0.5 * (min_ly + max_ly)
                surf_center = (
                    sup_body.world_pos[0] + ax[0] * mid_lx + ay[0] * mid_ly,
                    sup_body.world_pos[1] + ax[1] * mid_lx + ay[1] * mid_ly,
                    top_z,
                )
                surf_sx = max(max_lx - min_lx, 1e-4)
                surf_sy = max(max_ly - min_ly, 1e-4)
            else:
                surf_center = (sup_body.world_center[0], sup_body.world_center[1], top_z)
                surf_sx = 2.0 * sup_body.aabb_half_extents[0]
                surf_sy = 2.0 * sup_body.aabb_half_extents[1]

    sup_yaw_rad = math.atan2(ax[1], ax[0])
    rel_rad = math.radians(yaw_deg) - sup_yaw_rad
    c_y, s_y = abs(math.cos(rel_rad)), abs(math.sin(rel_rad))
    eff_hx = 0.5 * (c_y * obj_sx + s_y * obj_sy)
    eff_hy = 0.5 * (s_y * obj_sx + c_y * obj_sy)

    margin_m = 0.002 if relation.strip().lower() in {"inside", "pack_inside"} else 0.005
    hx_lim = max(
        0.0,
        surf_sx / 2.0
        - eff_hx * (0.82 if relation.strip().lower() in {"inside", "pack_inside"} else 1.0)
        - margin_m,
    )
    hy_lim = max(
        0.0,
        surf_sy / 2.0
        - eff_hy * (0.82 if relation.strip().lower() in {"inside", "pack_inside"} else 1.0)
        - margin_m,
    )
    if relation.strip().lower() == "stack_on":
        # Clamp stacked item CoM within the core 55% of the lower item's top support footprint
        hx_lim *= 0.55
        hy_lim *= 0.55

    if surface_uv is not None:
        if len(surface_uv) != 2:
            raise ValueError("surface_uv must be a 2-element [u, v] list in [-1, 1]")
        u = max(-1.0, min(1.0, float(surface_uv[0])))
        v = max(-1.0, min(1.0, float(surface_uv[1])))
        cam_r, cam_f = _camera_horizontal_axes(scene_xml, sp)
        dx_l, dy_l = _uv_to_supporter_local_xy(u, v, ax, ay, hx_lim, hy_lim, cam_r, cam_f)
        wx = surf_center[0] + ax[0] * dx_l + ay[0] * dy_l
        wy = surf_center[1] + ax[1] * dx_l + ay[1] * dy_l
    elif surface_xy is not None:
        if len(surface_xy) != 2:
            raise ValueError("surface_xy must be a 2-element [dx, dy] list in meters")
        dx_l = float(surface_xy[0]) if is_floor else max(-hx_lim, min(hx_lim, float(surface_xy[0])))
        dy_l = float(surface_xy[1]) if is_floor else max(-hy_lim, min(hy_lim, float(surface_xy[1])))
        wx = surf_center[0] + ax[0] * dx_l + ay[0] * dy_l
        wy = surf_center[1] + ax[1] * dx_l + ay[1] * dy_l
    elif pos_hint is not None and len(pos_hint) == 3:
        wx, wy = float(pos_hint[0]), float(pos_hint[1])
        rel_x, rel_y = wx - surf_center[0], wy - surf_center[1]
        dx_l = rel_x * ax[0] + rel_y * ax[1]
        dy_l = rel_x * ay[0] + rel_y * ay[1]
    else:
        dx_l, dy_l = 0.0, 0.0
        wx, wy = surf_center[0], surf_center[1]

    req_wx, req_wy = wx, wy
    other_geoms_map: dict[
        str,
        tuple[
            tuple[tuple[float, float, float], tuple[float, float, float]],
            list[tuple[GeomOBB, tuple[tuple[float, float, float], tuple[float, float, float]]]],
        ],
    ] = {}
    for oname, obody in sp.bodies.items():
        if oname == clean_bname or not obody.geoms:
            continue
        other_geoms_map[oname] = (
            (obody.aabb_min, obody.aabb_max),
            [(og, og.aabb()) for og in obody.geoms],
        )

    def _collides_with_entry(
        entry_val: tuple[
            tuple[tuple[float, float, float], tuple[float, float, float]],
            list[tuple[GeomOBB, tuple[tuple[float, float, float], tuple[float, float, float]]]],
        ],
        cx_w: float,
        cy_w: float,
        cz_w: float,
        tol_m: float,
    ) -> bool:
        if not cand_geoms0:
            return False
        (o_min, o_max), o_geoms = entry_val
        c_min0, c_max0 = cand_aabb0
        pad = max(0.0, -tol_m)
        if (
            c_max0[0] + cx_w + pad < o_min[0]
            or o_max[0] + pad < c_min0[0] + cx_w
            or c_max0[1] + cy_w + pad < o_min[1]
            or o_max[1] + pad < c_min0[1] + cy_w
            or c_max0[2] + cz_w + pad < o_min[2]
            or o_max[2] + pad < c_min0[2] + cz_w
        ):
            return False
        for g0, (g0_min, g0_max) in cand_geoms0:
            gx_min, gy_min, gz_min = g0_min[0] + cx_w, g0_min[1] + cy_w, g0_min[2] + cz_w
            gx_max, gy_max, gz_max = g0_max[0] + cx_w, g0_max[1] + cy_w, g0_max[2] + cz_w
            g_shifted: GeomOBB | None = None
            for og, (og_min, og_max) in o_geoms:
                if (
                    gx_max + pad < og_min[0]
                    or og_max[0] + pad < gx_min
                    or gy_max + pad < og_min[1]
                    or og_max[1] + pad < gy_min
                    or gz_max + pad < og_min[2]
                    or og_max[2] + pad < gz_min
                ):
                    continue
                if g_shifted is None:
                    g_shifted = GeomOBB(
                        name=g0.name,
                        body_name=g0.body_name,
                        geom_type=g0.geom_type,
                        center=(g0.center[0] + cx_w, g0.center[1] + cy_w, g0.center[2] + cz_w),
                        rotation=g0.rotation,
                        half_extents=g0.half_extents,
                    )
                sd, _ = geom_signed_distance(g_shifted, og)
                if sd < -tol_m:
                    return True
        return False

    clr = float(clearance_m)

    def _resting_z_at(cx_w: float, cy_w: float) -> float:
        if is_floor or sup_key is None:
            return surf_center[2] - cand_z_min_rel + clr
        sup_entry_val = other_geoms_map.get(sup_key)
        if matched_surf is not None:
            z_nom = surf_center[2] - cand_z_min_rel + clr
            if sup_entry_val is None or not _collides_with_entry(
                sup_entry_val, cx_w, cy_w, z_nom, 0.003
            ):
                return z_nom
            # If a custom/curved surface has local contour slightly above nominal `surf_center[2]`
            # without an obstacle above (bounded to +12cm so multi-tier shelves stay on the same tier):
            z_cap = z_nom + 0.12
            if not _collides_with_entry(sup_entry_val, cx_w, cy_w, z_cap, 0.003):
                lo, hi = z_nom, z_cap
                for _ in range(7):
                    mid = 0.5 * (lo + hi)
                    if _collides_with_entry(sup_entry_val, cx_w, cy_w, mid, 0.003):
                        lo = mid
                    else:
                        hi = mid
                return hi
            return z_nom
        if sup_entry_val is None:
            return surf_center[2] - cand_z_min_rel + clr
        (_, sup_max), sup_geoms = sup_entry_val
        probe_x = cx_w + cand_center_xy_rel[0]
        probe_y = cy_w + cand_center_xy_rel[1]
        under_z: float | None = None
        for og, _ in sup_geoms:
            inside_xy, top_z = geom_contains_xy(og, probe_x, probe_y, pad_m=0.002)
            if inside_xy and (under_z is None or top_z > under_z):
                under_z = top_z
        z_low = (under_z if under_z is not None else sup_max[2]) - cand_z_min_rel + clr
        z_high = sup_max[2] - cand_z_min_rel + clr
        if z_low >= z_high - 1e-4 or not _collides_with_entry(
            sup_entry_val, cx_w, cy_w, z_low, 0.0025
        ):
            return z_low
        lo, hi = z_low, z_high
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            if _collides_with_entry(sup_entry_val, cx_w, cy_w, mid, 0.0025):
                lo = mid
            else:
                hi = mid
        return hi

    def _has_collision_at(
        cx_w: float, cy_w: float, cz_w: float, sibling_tol: float = -0.0015
    ) -> bool:
        for oname, oentry in other_geoms_map.items():
            tol = 0.005 if (sup_key is not None and oname == sup_key) else sibling_tol
            if _collides_with_entry(oentry, cx_w, cy_w, cz_w, tol):
                return True
        return False

    wz = _resting_z_at(wx, wy)
    if avoid_collisions and _has_collision_at(wx, wy, wz, sibling_tol=-0.0015):
        max_r = (2.0 * math.hypot(hx_lim, hy_lim) + 0.04) if not is_floor else 1.20
        step_r = 0.018
        found = False
        for sib_tol in (-0.0015, 0.0024):
            r = step_r
            while r <= max_r + 1e-6 and not found:
                n_ang = max(16, min(64, int(math.ceil(2.0 * math.pi * r / 0.022))))
                for k in range(n_ang):
                    ang = k * (2.0 * math.pi / n_ang)
                    cdx = dx_l + r * math.cos(ang)
                    cdy = dy_l + r * math.sin(ang)
                    if not is_floor:
                        if abs(cdx) > hx_lim + 1e-4 or abs(cdy) > hy_lim + 1e-4:
                            continue
                    cwx = surf_center[0] + ax[0] * cdx + ay[0] * cdy
                    cwy = surf_center[1] + ax[1] * cdx + ay[1] * cdy
                    cwz = _resting_z_at(cwx, cwy)
                    if not _has_collision_at(cwx, cwy, cwz, sibling_tol=sib_tol):
                        wx, wy, wz = cwx, cwy, cwz
                        found = True
                        break
                r += step_r
            if not found and not is_floor:
                for cdx, cdy in (
                    (hx_lim, hy_lim),
                    (hx_lim, -hy_lim),
                    (-hx_lim, hy_lim),
                    (-hx_lim, -hy_lim),
                    (hx_lim, 0.0),
                    (-hx_lim, 0.0),
                    (0.0, hy_lim),
                    (0.0, -hy_lim),
                ):
                    cwx = surf_center[0] + ax[0] * cdx + ay[0] * cdy
                    cwy = surf_center[1] + ax[1] * cdx + ay[1] * cdy
                    cwz = _resting_z_at(cwx, cwy)
                    if not _has_collision_at(cwx, cwy, cwz, sibling_tol=sib_tol):
                        wx, wy, wz = cwx, cwy, cwz
                        found = True
                        break
            if found:
                break

    return (wx, wy, wz), [round(wx - req_wx, 5), round(wy - req_wy, 5)]


class SceneToolbox:
    """Executes atomic Scene-to-MJCF tools without hardcoded semantic workflow gates."""

    def __init__(
        self,
        catalog: AssetCatalog | None = None,
        workspace: SceneWorkspace | None = None,
        *,
        allowed_tools: Sequence[str] | None = None,
    ) -> None:
        self.catalog = catalog or AssetCatalog()
        self.fragments = FragmentCache(self.catalog)
        self.workspace = workspace or SceneWorkspace()
        all_names = {s["function"]["name"] for s in TOOL_SCHEMAS}
        if allowed_tools is not None:
            unknown = set(allowed_tools) - all_names
            if unknown:
                raise ValueError(f"unknown allowed_tools: {sorted(unknown)}")
            self._allowed = tuple(allowed_tools)
        else:
            self._allowed = tuple(s["function"]["name"] for s in TOOL_SCHEMAS)

    @property
    def schemas(self) -> list[dict[str, Any]]:
        allowed_set = set(self._allowed)
        has_refs = bool(self.workspace.reference_images)
        out: list[dict[str, Any]] = []
        for s in TOOL_SCHEMAS:
            fname = s["function"]["name"]
            if fname not in allowed_set:
                continue
            if fname == "inspect_image_crop" and not has_refs:
                continue
            out.append(s)
        return out

    def _post_settle_relax_and_reconcile(self) -> None:
        """Relieve residual >4.2mm contact wedging at t=0 and reconcile intra-container sibling stacking."""
        if not is_mujoco_available():
            return
        import importlib

        mujoco = importlib.import_module("mujoco")
        np = importlib.import_module("numpy")

        def _eval_contacts(
            xml_str: str, step_count: int = 0
        ) -> tuple[float, set[tuple[str, str]], Any, Any]:
            model = mujoco.MjModel.from_xml_string(xml_str)
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            init_pen = max(
                (-float(c.dist) for c in data.contact if min(c.geom) >= 0),
                default=0.0,
            )
            supports: set[tuple[str, str]] = set()
            if step_count > 0:
                from collections import Counter

                sup_counts: Counter[tuple[str, str]] = Counter()
                win = min(8, step_count)
                force = np.zeros(6)
                for si in range(step_count):
                    mujoco.mj_step(model, data)
                    if si >= step_count - win:
                        for c_idx, c in enumerate(data.contact):
                            if c.efc_address < 0 or min(c.geom) < 0:
                                continue
                            mujoco.mj_contactForce(model, data, c_idx, force)
                            if force[0] <= 1e-7:
                                continue
                            a, b = (
                                model.body(int(i)).name or f"body_{int(i)}"
                                for i in model.geom_bodyid[c.geom]
                            )
                            if abs(float(c.frame[2])) > 0.15:
                                sup_counts[(b, a) if float(c.frame[2]) > 0 else (a, b)] += 1
                min_s = max(1, math.ceil(win / 2))
                supports = {pair for pair, cnt in sup_counts.items() if cnt >= min_s}
            return init_pen, supports, model, data

        try:
            cur_xml = self.workspace.xml
            init_pen, _, model, data = _eval_contacts(cur_xml, step_count=0)
            if init_pen > 0.0042:
                free_names: set[str] = set()
                for bid in range(1, int(model.nbody)):
                    if int(model.body_jntnum[bid]) > 0:
                        jadr = int(model.body_jntadr[bid])
                        if int(model.jnt_type[jadr]) == int(mujoco.mjtJoint.mjJNT_FREE):
                            bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
                            if bn:
                                free_names.add(bn)
                for r_idx in range(3):
                    shifts: dict[str, list[float]] = {}
                    for c in data.contact:
                        if min(c.geom) < 0:
                            continue
                        pen = -float(c.dist)
                        if pen <= 0.0034:
                            continue
                        excess = pen - 0.0016
                        b1 = model.body(int(model.geom_bodyid[int(c.geom[0])])).name or ""
                        b2 = model.body(int(model.geom_bodyid[int(c.geom[1])])).name or ""
                        nx, ny, nz = float(c.frame[0]), float(c.frame[1]), float(c.frame[2])
                        if b1 in free_names and b2 in free_names and b1 != b2:
                            s1 = shifts.setdefault(b1, [0.0, 0.0, 0.0])
                            s2 = shifts.setdefault(b2, [0.0, 0.0, 0.0])
                            s1[0] -= 0.55 * excess * nx
                            s1[1] -= 0.55 * excess * ny
                            s1[2] += max(-0.0004, -0.55 * excess * nz)
                            s2[0] += 0.55 * excess * nx
                            s2[1] += 0.55 * excess * ny
                            s2[2] += max(-0.0004, 0.55 * excess * nz)
                        elif b1 in free_names:
                            s1 = shifts.setdefault(b1, [0.0, 0.0, 0.0])
                            s1[0] -= 0.92 * excess * nx
                            s1[1] -= 0.92 * excess * ny
                            s1[2] += max(0.0, -0.92 * excess * nz)
                        elif b2 in free_names:
                            s2 = shifts.setdefault(b2, [0.0, 0.0, 0.0])
                            s2[0] += 0.92 * excess * nx
                            s2[1] += 0.92 * excess * ny
                            s2[2] += max(0.0, 0.92 * excess * nz)
                    if not shifts:
                        break
                    cand_xml = cur_xml
                    for bname, dvec in shifts.items():
                        mag = math.sqrt(dvec[0] ** 2 + dvec[1] ** 2 + dvec[2] ** 2)
                        if mag > 0.015:
                            scale_d = 0.015 / mag
                            dvec = [v * scale_d for v in dvec]
                        cand_xml, _ = _translate_bodies_in_xml(
                            cand_xml, [bname], (dvec[0], dvec[1], dvec[2])
                        )
                    if r_idx < 2:
                        settled_cand, srep = settle_xml_poses(cand_xml, steps=180)
                        if srep.get("ok") and not srep.get("rolled_back_falls"):
                            cand_xml = settled_cand
                    new_pen, _, model, data = _eval_contacts(cand_xml, step_count=0)
                    if new_pen < init_pen:
                        vcheck = verify_mujoco_xml(cand_xml, settle_steps=150, render=False)
                        if (
                            vcheck.compiled
                            and not vcheck.fallen_bodies
                            and vcheck.max_displacement_m <= 0.06
                            and max(
                                vcheck.initial_max_penetration_m, vcheck.final_max_penetration_m
                            )
                            < init_pen
                        ):
                            cur_xml = cand_xml
                            init_pen = max(
                                vcheck.initial_max_penetration_m, vcheck.final_max_penetration_m
                            )
                            self.workspace.xml = cur_xml
                    if init_pen <= 0.0042:
                        break

            # Undamped true-equilibrium check: if any free body still rocks >0.018 m/s at t=300 steps,
            # run kinetic bleed + 220 pure undamped mj_steps and bake settled 6-DoF qpos into XML.
            v_pre = verify_mujoco_xml(self.workspace.xml, settle_steps=300, render=False)
            if v_pre.compiled and (
                v_pre.max_linear_speed_mps > 0.018 or v_pre.max_displacement_m > 0.025
            ):
                root_eq = ET.fromstring(self.workspace.xml)
                world_eq = root_eq.find("worldbody")
                if world_eq is not None:
                    m_eq = mujoco.MjModel.from_xml_string(self.workspace.xml)
                    d_eq = mujoco.MjData(m_eq)
                    mujoco.mj_forward(m_eq, d_eq)
                    body_elems = {
                        b.attrib["name"]: b
                        for b in world_eq.findall("body")
                        if b.attrib.get("name")
                    }
                    f_list: list[tuple[int, str, int, int]] = []
                    for bid in range(1, int(m_eq.nbody)):
                        if int(m_eq.body_jntnum[bid]) > 0:
                            jadr = int(m_eq.body_jntadr[bid])
                            if int(m_eq.jnt_type[jadr]) == int(mujoco.mjtJoint.mjJNT_FREE):
                                bn = mujoco.mj_id2name(m_eq, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
                                if bn in body_elems:
                                    f_list.append(
                                        (
                                            bid,
                                            bn,
                                            int(m_eq.jnt_qposadr[jadr]),
                                            int(m_eq.jnt_dofadr[jadr]),
                                        )
                                    )
                    q_start = {bn: d_eq.qpos[qa : qa + 7].copy() for _, bn, qa, _ in f_list}
                    for si in range(420):
                        mujoco.mj_step(m_eq, d_eq)
                        if si < 180:
                            for _, _, _, da in f_list:
                                d_eq.qvel[da : da + 6] *= 0.94
                    mujoco.mj_forward(m_eq, d_eq)
                    if bool(np.isfinite(d_eq.qpos).all()):
                        for _, bn, qa, _ in f_list:
                            q_now = d_eq.qpos[qa : qa + 7]
                            q0 = q_start[bn]
                            disp_b = float(math.dist(q0[:3].tolist(), q_now[:3].tolist()))
                            if float(q_now[2]) < -0.04 or disp_b > 0.25:
                                q_now = q0
                            bel = body_elems[bn]
                            bel.set(
                                "pos",
                                f"{float(q_now[0]):.6g} {float(q_now[1]):.6g} {float(q_now[2]):.6g}",
                            )
                            bel.set(
                                "quat",
                                f"{float(q_now[3]):.6g} {float(q_now[4]):.6g} {float(q_now[5]):.6g} {float(q_now[6]):.6g}",
                            )
                            for att in ("euler", "axisangle", "xyaxes", "zaxis"):
                                bel.attrib.pop(att, None)
                        eq_xml = format_xml(root_eq)
                        v_post = verify_mujoco_xml(eq_xml, settle_steps=300, render=False)
                        if (
                            v_post.compiled
                            and not v_post.fallen_bodies
                            and max(
                                v_post.initial_max_penetration_m, v_post.final_max_penetration_m
                            )
                            <= 0.0048
                            and v_post.max_linear_speed_mps < v_pre.max_linear_speed_mps
                        ):
                            self.workspace.xml = eq_xml

            if self.workspace.body_supports:
                _, supports, _, _ = _eval_contacts(self.workspace.xml, step_count=16)
                orig_supports = dict(self.workspace.body_supports)
                for child, declared_sup in list(orig_supports.items()):
                    if (child, declared_sup) in supports:
                        continue
                    for c_load, mid_sup in sorted(supports):
                        if c_load != child or mid_sup == child:
                            continue
                        cur = mid_sup
                        hops = 0
                        ok_chain = False
                        seen_chain = {child, mid_sup}
                        while cur in orig_supports and hops < 3:
                            nxt = orig_supports[cur]
                            hops += 1
                            if nxt == declared_sup:
                                ok_chain = True
                                break
                            if nxt in seen_chain:
                                break
                            seen_chain.add(nxt)
                            cur = nxt
                        if ok_chain:
                            self.workspace.body_supports[child] = mid_sup
                            break
        except Exception:
            return

    def _pack_batch_group_if_cavity(
        self,
        items_copy: list[dict[str, Any]],
        group_indices: list[int],
        sup_norm: str,
    ) -> None:
        if len(group_indices) < 2 or sup_norm not in self.workspace.body_assets:
            return
        sup_aid, sup_scale = self.workspace.body_assets[sup_norm]
        sup_entry = self.catalog.get(sup_aid)
        cav = sup_entry.cavity
        if cav is None:
            return
        sp = analyze_xml_spatial(self.workspace.xml)
        if sup_norm not in sp.bodies:
            return
        sup_body = sp.bodies[sup_norm]
        ax, ay, _ = _mat_cols(sup_body.world_rotation)
        cam_r, cam_f = _camera_horizontal_axes(self.workspace.xml, sp)

        cav_depth = (float(cav["rim_z"]) - float(cav["well_bottom_z"])) * sup_scale
        shallow_plate = cav_depth < 0.028
        rad_factor = 0.38 if (shallow_plate and len(group_indices) >= 4) else 0.46

        radii: list[float] = []
        anchors: list[tuple[float, float]] = []
        for gi in group_indices:
            it = items_copy[gi]
            e_i = self.catalog.get(str(it["asset_id"]))
            sc_i = float(it.get("scale", 1.0))
            r_i = rad_factor * max(e_i.bbox_m[0], e_i.bbox_m[1]) * sc_i
            radii.append(r_i)
            uv_raw = it.get("surface_uv")
            if isinstance(uv_raw, (list, tuple)) and len(uv_raw) == 2:
                anchors.append(
                    (max(-1.0, min(1.0, float(uv_raw[0]))), max(-1.0, min(1.0, float(uv_raw[1]))))
                )
            else:
                anchors.append((0.0, 0.0))

        packed_cam_xy = _pack_cavity_items_2d(
            radii,
            anchors,
            well_radius_m=float(cav["well_radius_m"]) * sup_scale,
            opening_radius_m=float(cav["opening_radius_m"]) * sup_scale,
            shallow_plate=shallow_plate,
        )
        for gi, (um, vm) in zip(group_indices, packed_cam_xy):
            it = dict(items_copy[gi])
            if it.get("surface_xy") is None and it.get("pos") is None:
                dx_l, dy_l = _uv_to_supporter_local_xy(um, vm, ax, ay, 1, 1, cam_r, cam_f)
                it["surface_xy"] = [round(dx_l, 5), round(dy_l, 5)]
                it.pop("surface_uv", None)
                if not it.get("relation") or str(it.get("relation")).lower() == "on":
                    it["relation"] = "inside"
                items_copy[gi] = it

    def _edit_object(self, args: dict[str, Any]) -> dict[str, Any]:
        ws = self.workspace
        target = str(args["name"])
        action = args["action"]
        root = ET.fromstring(ws.xml)
        world = root.find("worldbody")
        body = (
            next((b for b in world.findall("body") if b.get("name") == target), None)
            if world is not None
            else None
        )
        if body is None:
            clean = sanitize_mjcf_name(target)
            stale_key: str | None = None
            for cand in (target, clean):
                if (
                    cand in ws.declared_movable
                    or cand in ws.body_assets
                    or cand in ws.material_crops
                    or cand in ws.body_supports
                    or cand in ws.body_supports.values()
                ):
                    stale_key = cand
                    break
            if action == "remove" and stale_key is not None:
                group = {stale_key}
                while children := {k for k, v in ws.body_supports.items() if v in group} - group:
                    group.update(children)
                if len(group) > 1:
                    raise ValueError("Move or remove supported children first")
                ws.declared_movable.discard(stale_key)
                ws.body_assets.pop(stale_key, None)
                ws.material_crops.pop(stale_key, None)
                ws.body_supports.pop(stale_key, None)
                ws.modified = True
                return {"ok": True, "affected": [stale_key]}
            raise ValueError(f"Unknown top-level body {target}")
        group = {target}
        while children := {k for k, v in ws.body_supports.items() if v in group} - group:
            group.update(children)
        if action == "remove":
            if len(group) > 1 or body.find("body") is not None:
                raise ValueError("Move or remove supported children first")
            assert world is not None
            world.remove(body)
            if any(
                target == e.get(k)
                for e in root.iter()
                for k in ("target", "body", "body1", "body2")
            ):
                raise ValueError("Body still referenced by camera or constraint")
            unused = {g.get("mesh") for g in body.iter("geom")} - {
                g.get("mesh") for g in world.iter("geom")
            }
            asset_el = root.find("asset")
            if asset_el is not None:
                for mesh in list(asset_el.findall("mesh")):
                    if mesh.get("name") in unused:
                        asset_el.remove(mesh)
            ws.xml = format_xml(root)
            ws.declared_movable.discard(target)
            ws.body_assets.pop(target, None)
            ws.material_crops.pop(target, None)
            ws.body_supports.pop(target, None)
        elif action == "move":
            delta = tuple(float(v) for v in args["delta_m"])
            if len(delta) != 3 or not all(map(math.isfinite, delta)):
                raise ValueError("Expected finite delta_m=[dx,dy,dz]")
            ws.xml, _ = _translate_bodies_in_xml(ws.xml, sorted(group), delta)
        elif action == "replace":
            return self._replace_object(target, body, args)
        else:
            raise ValueError("Unknown action")
        ws.modified = True
        return {"ok": True, "affected": sorted(group)}

    def _replace_object(
        self,
        target: str,
        old_body_elem: ET.Element,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        ws = self.workspace
        new_asset_id = str(args.get("asset_id") or "").strip()
        if not new_asset_id:
            raise ValueError("asset_id is required when action='replace'")
        new_entry = self.catalog.get(new_asset_id)

        crop = tuple(map(float, args.get("material_crop", [])))
        if crop and (
            len(crop) != 4 or not (0 <= crop[0] < crop[2] <= 1 and 0 <= crop[1] < crop[3] <= 1)
        ):
            raise ValueError("Expected material_crop=[left,top,right,bottom] in 0..1")
        rgba_raw = args.get("rgba")
        rgba = tuple(float(v) for v in rgba_raw) if rgba_raw is not None else None
        scale = float(args.get("scale", 1.0))

        prev_sp = analyze_xml_spatial(ws.xml)
        if target not in prev_sp.bodies:
            raise ValueError(f"Unknown top-level body {target}")
        old_b = prev_sp.bodies[target]
        old_dynamic = old_body_elem.find("freejoint") is not None
        eff_dynamic = bool(args["dynamic"]) if args.get("dynamic") is not None else old_dynamic

        if args.get("yaw_deg") is not None:
            eff_yaw = float(args["yaw_deg"])
        else:
            ax, _, _ = _mat_cols(old_b.world_rotation)
            eff_yaw = math.degrees(math.atan2(ax[1], ax[0]))

        # Infer full support graph (combining workspace records + spatial geometry analysis for cold XMLs)
        eff_supports: dict[str, str] = dict(ws.body_supports)
        for s_item in prev_sp.supported_bodies:
            bname = str(s_item["body"])
            sup_name = str(s_item["supporter"])
            if (
                bname not in eff_supports
                and sup_name in prev_sp.bodies
                and sup_name != "_world_static"
            ):
                eff_supports[bname] = sup_name
        # Also detect items resting inside `target`'s spatial footprint/cavity
        for bname, bgeom in prev_sp.bodies.items():
            if bname in {target, "_world_static"} or not bgeom.dynamic or bname in eff_supports:
                continue
            if (
                old_b.aabb_min[0] - 0.01 <= bgeom.world_center[0] <= old_b.aabb_max[0] + 0.01
                and old_b.aabb_min[1] - 0.01 <= bgeom.world_center[1] <= old_b.aabb_max[1] + 0.01
                and old_b.aabb_min[2] - 0.015 <= bgeom.aabb_min[2] <= old_b.aabb_max[2] + 0.03
            ):
                eff_supports[bname] = target

        # BFS topological descendants supported directly or indirectly by `target`
        descendants: list[str] = []
        frontier = [target]
        seen_desc = {target}
        while frontier:
            cur_p = frontier.pop(0)
            for ch, sup_p in sorted(eff_supports.items()):
                if sup_p == cur_p and ch not in seen_desc and ch in prev_sp.bodies:
                    seen_desc.add(ch)
                    descendants.append(ch)
                    frontier.append(ch)

        old_meshes = {g.get("mesh") for g in old_body_elem.iter("geom") if g.get("mesh")}

        # Compute new bottom-anchored Z so the replacement rests cleanly on the same parent support
        a0, b0, det0, _ = self.fragments.get_or_build(
            new_asset_id,
            name=target,
            pos=(0.0, 0.0, 0.0),
            yaw_deg=eff_yaw,
            dynamic=eff_dynamic,
            scale=scale,
        )
        cand_xml0 = merge_fragment(
            create_base_xml(), a0, b0, enable_multiccd=det0, replace_existing=True
        )
        cand_b0 = analyze_xml_spatial(cand_xml0).bodies.get(target)
        new_z_min_rel = (
            cand_b0.aabb_min[2]
            if (cand_b0 is not None and cand_b0.geoms)
            else -0.5 * new_entry.bbox_m[2] * scale
        )

        old_wx, old_wy = old_b.world_pos[0], old_b.world_pos[1]
        old_bottom_z = old_b.aabb_min[2]
        new_pz = old_bottom_z - new_z_min_rel + (0.001 if eff_dynamic else 0.0)
        new_pos = (old_wx, old_wy, new_pz)

        assets, new_body, detailed, hit = self.fragments.get_or_build(
            new_asset_id,
            name=target,
            pos=new_pos,
            yaw_deg=eff_yaw,
            dynamic=eff_dynamic,
            scale=scale,
            mass_kg=args.get("mass_kg"),
            friction=args.get("friction"),
            rgba=rgba,
        )
        new_body = _apply_curved_rolling_friction(new_body, eff_dynamic)
        merged_xml = merge_fragment(
            ws.xml,
            assets,
            new_body,
            enable_multiccd=detailed,
            replace_existing=True,
        )
        # Clean up any leftover orphan meshes from the previous body
        m_root = ET.fromstring(merged_xml)
        m_world = m_root.find("worldbody")
        m_asset = m_root.find("asset")
        if m_world is not None and m_asset is not None and old_meshes:
            still_used = {g.get("mesh") for g in m_world.iter("geom") if g.get("mesh")}
            dead_meshes = old_meshes - still_used
            for mesh_el in list(m_asset.findall("mesh")):
                if mesh_el.get("name") in dead_meshes:
                    m_asset.remove(mesh_el)
            merged_xml = format_xml(m_root)

        # Reposition direct & indirect supported/contained descendants cleanly onto/into the new body
        if descendants:
            cur_sp = analyze_xml_spatial(merged_xml)
            new_tb = cur_sp.bodies[target]
            new_cav = new_entry.cavity
            direct_children = [ch for ch in descendants if eff_supports.get(ch) == target]
            for dch in direct_children:
                if dch not in cur_sp.bodies:
                    continue
                ch_b = cur_sp.bodies[dch]
                # Collect sub-tree rooted at `dch` (e.g. fruit stacked on crumble inside bowl)
                sub_group = [dch]
                sub_q = [dch]
                while sub_q:
                    cp = sub_q.pop(0)
                    for k_ch, k_sup in sorted(eff_supports.items()):
                        if k_sup == cp and k_ch not in sub_group and k_ch in cur_sp.bodies:
                            sub_group.append(k_ch)
                            sub_q.append(k_ch)

                dx_rel = ch_b.world_center[0] - old_b.world_center[0]
                dy_rel = ch_b.world_center[1] - old_b.world_center[1]
                if new_cav is not None:
                    cc_local = (
                        float(new_cav["center_xy"][0]) * scale,
                        float(new_cav["center_xy"][1]) * scale,
                        float(new_cav["well_bottom_z"]) * scale,
                    )
                    cav_w = _add(new_tb.world_pos, _mat_vec(new_tb.world_rotation, cc_local))
                    r_well = float(new_cav["well_radius_m"]) * scale
                    r_open = float(new_cav["opening_radius_m"]) * scale
                    z_well_w = cav_w[2]
                    z_rim_w = new_tb.world_pos[2] + float(new_cav["rim_z"]) * scale
                    ch_rad = max(ch_b.aabb_half_extents[0], ch_b.aabb_half_extents[1])
                    max_r = max(0.0, r_open * 0.78 - 0.35 * ch_rad)
                    cur_r = math.hypot(dx_rel, dy_rel)
                    if cur_r > max_r and cur_r > 1e-6:
                        dx_rel *= max_r / cur_r
                        dy_rel *= max_r / cur_r
                        cur_r = max_r
                    if cur_r <= r_well:
                        surf_z = z_well_w
                    else:
                        t_w = min(1.0, (cur_r - r_well) / max(0.004, r_open - r_well))
                        surf_z = z_well_w + t_w * (z_rim_w - z_well_w)
                    target_cx = cav_w[0] + dx_rel
                    target_cy = cav_w[1] + dy_rel
                    target_bottom_z = surf_z + 0.0025
                else:
                    target_cx = new_tb.world_center[0] + dx_rel
                    target_cy = new_tb.world_center[1] + dy_rel
                    target_bottom_z = new_tb.aabb_max[2] + 0.002

                shift = (
                    target_cx - ch_b.world_center[0],
                    target_cy - ch_b.world_center[1],
                    target_bottom_z - ch_b.aabb_min[2],
                )
                merged_xml, _ = _translate_bodies_in_xml(merged_xml, sub_group, shift)

        ws.xml = merged_xml
        ws.modified = True
        if eff_dynamic:
            ws.declared_movable.add(target)
        else:
            ws.declared_movable.discard(target)
        ws.body_assets[target] = (new_asset_id, scale)
        ws.material_crops.pop(target, None)
        if crop and new_asset_id.startswith("shape:"):
            ws.material_crops[target] = crop
        for ch in descendants:
            if ch in eff_supports:
                ws.body_supports[ch] = eff_supports[ch]

        settle_rep: dict[str, Any] | None = None
        if bool(args.get("settle", True)):
            settle_targets = [target, *descendants] if eff_dynamic else list(descendants)
            if settle_targets:
                settled_xml, settle_rep = settle_xml_poses(
                    ws.xml, steps=300, target_bodies=settle_targets
                )
                if settle_rep.get("ok"):
                    ws.xml = settled_xml
                    self._post_settle_relax_and_reconcile()

        summary = inspect_xml_summary(ws.xml)
        payload: dict[str, Any] = {
            "ok": True,
            "replaced": target,
            "asset_id": new_asset_id,
            "detailed_mesh": detailed,
            "fragment_cache_hit": hit,
            "affected": sorted({target, *descendants}),
            "repositioned_children": descendants,
            "body_count": summary["body_count"],
            "xml_sha256": summary["xml_sha256"],
        }
        if settle_rep is not None:
            payload["settle_report"] = settle_rep
        return payload

    def execute(
        self, name: str, arguments: dict[str, Any]
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        ws = self.workspace
        is_transactional = name == "insert_asset" or (
            name == "edit_object" and arguments.get("action") == "replace"
        )
        if not is_transactional:
            return self._execute(name, arguments)
        snapshot = (
            ws.xml,
            ws.modified,
            ws.body_assets.copy(),
            ws.body_supports.copy(),
            ws.material_crops.copy(),
            ws.declared_movable.copy(),
        )
        result, images = self._execute(name, arguments)
        settle_rep = result.get("settle_report", {})
        settle_failed = not settle_rep.get("ok", True) and not (
            name == "edit_object" and settle_rep.get("skipped")
        )
        if not result.get("ok") or settle_failed or settle_rep.get("rolled_back_falls"):
            (
                ws.xml,
                ws.modified,
                ws.body_assets,
                ws.body_supports,
                ws.material_crops,
                ws.declared_movable,
            ) = snapshot
            result.update(ok=False, rolled_back=True)
            if "error" not in result:
                falls = settle_rep.get("rolled_back_falls")
                result["error"] = (
                    f"settle_xml_poses rolled back fallen bodies: {falls}"
                    if falls
                    else str(settle_rep.get("error") or settle_rep.get("reason") or "settle failed")
                )
            result.pop("completed", None)
        return result, images

    def _execute(
        self, name: str, arguments: dict[str, Any]
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Run one tool call. Returns `(json_result, rendered_images_for_vlm)`."""
        if name not in self._allowed:
            return {"ok": False, "error": f"tool {name!r} is not enabled in current mode"}, []
        try:
            if name == "edit_object":
                return self._edit_object(arguments), []
            if name == "search_assets":
                matches = self.catalog.search(
                    str(arguments.get("query", "")),
                    category=arguments.get("category"),
                    detailed_only=bool(arguments.get("detailed_only", False)),
                    limit=int(arguments.get("limit", 12)),
                )
                return {"ok": True, "count": len(matches), "assets": matches}, []

            if name == "insert_asset":
                batch_items = arguments.get("items")
                if isinstance(batch_items, list) and batch_items:
                    items_work: list[dict[str, Any]] = []
                    for idx, raw_it in enumerate(batch_items):
                        if not isinstance(raw_it, dict):
                            raise ValueError(f"items[{idx}] must be an object")
                        items_work.append(dict(raw_it))

                    # Group multi-item container placements by supporter for joint cavity packing
                    groups_by_sup: dict[str, list[int]] = {}
                    for idx, it in enumerate(items_work):
                        sup_s = str(it.get("support") or "").strip()
                        rel_s = str(it.get("relation") or "on").strip().lower()
                        if (
                            sup_s
                            and sup_s.lower() != "floor"
                            and rel_s in {"on", "inside", "pack_inside"}
                        ):
                            groups_by_sup.setdefault(sanitize_mjcf_name(sup_s), []).append(idx)
                    packed_sups: set[str] = set()

                    batch_results: list[dict[str, Any]] = []
                    for idx in range(len(items_work)):
                        sup_s = str(items_work[idx].get("support") or "").strip()
                        if sup_s and sup_s.lower() != "floor":
                            sn = sanitize_mjcf_name(sup_s)
                            if sn not in packed_sups and len(groups_by_sup.get(sn, ())) >= 2:
                                packed_sups.add(sn)
                                self._pack_batch_group_if_cavity(items_work, groups_by_sup[sn], sn)
                        single_res, _ = self._execute("insert_asset", items_work[idx])
                        if not single_res.get("ok"):
                            return {
                                "ok": False,
                                "failed_index": idx,
                                "error": single_res.get("error"),
                                "completed": batch_results,
                            }, []
                        batch_results.append(
                            {
                                k: single_res[k]
                                for k in (
                                    "inserted",
                                    "resolved_pos_m",
                                    "resolved_quat_wxyz",
                                    "relation",
                                    "detailed_mesh",
                                    "collision_nudge_xy_m",
                                    "moved_supported_children",
                                )
                                if k in single_res
                            }
                        )
                    settle_info: dict[str, Any] | None = None
                    if bool(arguments.get("settle", False)):
                        settled_xml, settle_info = settle_xml_poses(self.workspace.xml)
                        if settle_info.get("ok"):
                            self.workspace.xml = settled_xml
                            self._post_settle_relax_and_reconcile()
                    summary = inspect_xml_summary(self.workspace.xml)
                    payload_batch: dict[str, Any] = {
                        "ok": True,
                        "inserted_count": len(batch_results),
                        "items": batch_results,
                        "body_count": summary["body_count"],
                        "xml_sha256": summary["xml_sha256"],
                    }
                    if settle_info is not None:
                        payload_batch["settle_report"] = settle_info
                    return payload_batch, []

                if "asset_id" not in arguments or "name" not in arguments:
                    raise ValueError(
                        "provide either `asset_id` + `name` or non-empty `items: [...]`"
                    )
                asset_id = str(arguments["asset_id"])
                bname = str(arguments["name"])
                yaw_deg = float(arguments.get("yaw_deg", 0.0))
                dynamic = bool(arguments.get("dynamic", True))
                scale = float(arguments.get("scale", 1.0))
                pos_raw = arguments.get("pos")
                support = arguments.get("support")
                relation = str(arguments.get("relation") or "on").strip().lower()
                quat_override: tuple[float, float, float, float] | None = None
                nudged = [0.0, 0.0]

                if support:
                    if relation == "lean_on":
                        pos, quat_override, nudged = resolve_lean_placement(
                            self.workspace.xml,
                            self.catalog,
                            self.fragments,
                            asset_id=asset_id,
                            body_name=bname,
                            support=str(support),
                            surface_uv=arguments.get("surface_uv"),
                            yaw_deg=arguments.get("yaw_deg"),
                            tilt_deg=arguments.get("tilt_deg"),
                            dynamic=dynamic,
                            scale=scale,
                            clearance_m=float(arguments.get("clearance_m", 0.0015)),
                            body_assets=self.workspace.body_assets,
                        )
                    else:
                        pos, nudged = resolve_support_placement(
                            self.workspace.xml,
                            self.catalog,
                            self.fragments,
                            asset_id=asset_id,
                            body_name=bname,
                            support=str(support),
                            support_surface=arguments.get("support_surface"),
                            relation=relation,
                            surface_uv=arguments.get("surface_uv"),
                            surface_xy=arguments.get("surface_xy"),
                            pos_hint=pos_raw if isinstance(pos_raw, (list, tuple)) else None,
                            yaw_deg=yaw_deg,
                            dynamic=dynamic,
                            scale=scale,
                            clearance_m=float(arguments.get("clearance_m", 0.002)),
                            avoid_collisions=bool(arguments.get("avoid_collisions", True)),
                            body_assets=self.workspace.body_assets,
                        )
                else:
                    if not isinstance(pos_raw, (list, tuple)) or len(pos_raw) != 3:
                        raise ValueError(
                            "provide either `pos: [x, y, z]` or `support` (e.g. 'floor' or supporter body name)"
                        )
                    px, py, pz = float(pos_raw[0]), float(pos_raw[1]), float(pos_raw[2])
                    a0, b0, det0, _ = self.fragments.get_or_build(
                        asset_id,
                        name=bname,
                        pos=(0.0, 0.0, 0.0),
                        yaw_deg=yaw_deg,
                        dynamic=dynamic,
                        scale=scale,
                    )
                    cand_xml0 = merge_fragment(
                        create_base_xml(), a0, b0, enable_multiccd=det0, replace_existing=True
                    )
                    cand_b0 = analyze_xml_spatial(cand_xml0).bodies.get(sanitize_mjcf_name(bname))
                    if cand_b0 is not None and cand_b0.geoms:
                        z_min_rel = cand_b0.aabb_min[2]
                    else:
                        z_min_rel = -0.5 * self.catalog.get(asset_id).bbox_m[2] * scale
                    min_pz = -z_min_rel + (0.002 if dynamic else 0.0)
                    if pz < min_pz:
                        pz = min_pz
                    if not dynamic and cand_b0 is not None and cand_b0.geoms:
                        cur_sp_st = analyze_xml_spatial(self.workspace.xml)
                        cmin0, cmax0 = cand_b0.aabb_min, cand_b0.aabb_max
                        for ob_name, ob in cur_sp_st.bodies.items():
                            if (
                                ob_name in {"_world_static", sanitize_mjcf_name(bname)}
                                or ob.dynamic
                            ):
                                continue
                            if (
                                cmax0[0] + px > ob.aabb_min[0] + 0.002
                                and ob.aabb_max[0] > cmin0[0] + px + 0.002
                                and cmax0[1] + py > ob.aabb_min[1] + 0.002
                                and ob.aabb_max[1] > cmin0[1] + py + 0.002
                                and cmax0[2] + pz > ob.aabb_min[2] + 0.002
                                and ob.aabb_max[2] > cmin0[2] + pz + 0.002
                            ):
                                dx_s = px - ob.world_center[0]
                                dy_s = py - ob.world_center[1]
                                if abs(dx_s) < 1e-4 and abs(dy_s) < 1e-4:
                                    dx_s, dy_s = 0.0, 1.0
                                req_x = (
                                    ob.aabb_half_extents[0] + 0.5 * (cmax0[0] - cmin0[0]) + 0.015
                                )
                                req_y = (
                                    ob.aabb_half_extents[1] + 0.5 * (cmax0[1] - cmin0[1]) + 0.015
                                )
                                if req_x - abs(dx_s) <= req_y - abs(dy_s):
                                    px = ob.world_center[0] + math.copysign(req_x, dx_s)
                                else:
                                    py = ob.world_center[1] + math.copysign(req_y, dy_s)
                    pos = (px, py, pz)

                clean_target = sanitize_mjcf_name(bname)
                old_target_pos: tuple[float, float, float] | None = None
                try:
                    prev_sp = analyze_xml_spatial(self.workspace.xml)
                    if clean_target in prev_sp.bodies:
                        old_target_pos = prev_sp.bodies[clean_target].world_pos
                except Exception:
                    old_target_pos = None

                crop = tuple(map(float, arguments.get("material_crop", [])))
                if crop and (
                    len(crop) != 4
                    or not (0 <= crop[0] < crop[2] <= 1 and 0 <= crop[1] < crop[3] <= 1)
                ):
                    raise ValueError("Expected material_crop=[left,top,right,bottom] in 0..1")
                rgba_raw = arguments.get("rgba")
                rgba = tuple(float(v) for v in rgba_raw) if rgba_raw is not None else None
                assets, body, detailed, hit = self.fragments.get_or_build(
                    asset_id,
                    name=bname,
                    pos=pos,
                    quat_wxyz=quat_override,
                    yaw_deg=yaw_deg,
                    dynamic=dynamic,
                    scale=scale,
                    mass_kg=arguments.get("mass_kg"),
                    friction=arguments.get("friction"),
                    rgba=rgba,
                )
                body = _apply_curved_rolling_friction(body, dynamic)
                inserted_name = str(body.attrib.get("name") or clean_target)
                self.workspace.xml = merge_fragment(
                    self.workspace.xml,
                    assets,
                    body,
                    enable_multiccd=detailed,
                    replace_existing=True,
                )
                if dynamic:
                    self.workspace.declared_movable.add(inserted_name)
                else:
                    self.workspace.declared_movable.discard(inserted_name)
                self.workspace.body_assets[inserted_name] = (asset_id, scale)
                self.workspace.material_crops.pop(inserted_name, None)
                if crop and asset_id.startswith("shape:"):
                    self.workspace.material_crops[inserted_name] = crop
                if support and str(support).strip().lower() != "floor":
                    sup_norm = sanitize_mjcf_name(str(support).strip())
                    if sup_norm != inserted_name:
                        self.workspace.body_supports[inserted_name] = sup_norm
                else:
                    self.workspace.body_supports.pop(inserted_name, None)

                moved_children: list[str] = []
                if old_target_pos is not None and bool(
                    arguments.get("move_supported_children", True)
                ):
                    descendants: list[str] = []
                    frontier = [inserted_name]
                    seen_desc = {inserted_name}
                    while frontier:
                        cur_p = frontier.pop(0)
                        for ch, sup_p in self.workspace.body_supports.items():
                            if sup_p == cur_p and ch not in seen_desc:
                                seen_desc.add(ch)
                                descendants.append(ch)
                                frontier.append(ch)
                    if descendants:
                        delta = (
                            pos[0] - old_target_pos[0],
                            pos[1] - old_target_pos[1],
                            pos[2] - old_target_pos[2],
                        )
                        self.workspace.xml, moved_children = _translate_bodies_in_xml(
                            self.workspace.xml, descendants, delta
                        )

                self.workspace.modified = True
                settle_single: dict[str, Any] | None = None
                if bool(arguments.get("settle", False)):
                    settled_xml, settle_single = settle_xml_poses(self.workspace.xml)
                    if settle_single.get("ok"):
                        self.workspace.xml = settled_xml
                        self._post_settle_relax_and_reconcile()
                summary = inspect_xml_summary(self.workspace.xml)
                out_payload: dict[str, Any] = {
                    "ok": True,
                    "inserted": inserted_name,
                    "resolved_pos_m": [round(pos[0], 5), round(pos[1], 5), round(pos[2], 5)],
                    "detailed_mesh": detailed,
                    "fragment_cache_hit": hit,
                    "body_count": summary["body_count"],
                    "xml_sha256": summary["xml_sha256"],
                }
                if relation != "on":
                    out_payload["relation"] = relation
                if quat_override is not None:
                    out_payload["resolved_quat_wxyz"] = [round(v, 5) for v in quat_override]
                if nudged != [0.0, 0.0]:
                    out_payload["collision_nudge_xy_m"] = nudged
                if moved_children:
                    out_payload["moved_supported_children"] = moved_children
                if settle_single is not None:
                    out_payload["settle_report"] = settle_single
                return out_payload, []

            if name == "configure_camera":
                if "anchor" in arguments:
                    arguments = fit_camera(
                        self.workspace.xml,
                        arguments,
                        reference_size(self.workspace.reference_images),
                    )
                updated_xml, cam_info = set_xml_camera(
                    self.workspace.xml,
                    name=str(arguments.get("name", "cam_overview")),
                    preset=arguments.get("preset"),
                    azimuth_deg=arguments.get("azimuth_deg"),
                    elevation_deg=arguments.get("elevation_deg"),
                    distance_m=arguments.get("distance_m"),
                    lookat=arguments.get("lookat"),
                    fovy=arguments.get("fovy"),
                )
                self.workspace.xml = updated_xml
                self.workspace.modified = True
                return {"ok": True, **cam_info}, []

            if name == "write_xml":
                xml = str(arguments["xml"])
                summary = inspect_xml_summary(xml)
                self.workspace.xml = xml
                self.workspace.modified = True
                self.workspace.body_assets.clear()
                self.workspace.material_crops.clear()
                self.workspace.body_supports.clear()
                return {"ok": True, "summary": summary}, []

            if name == "edit_xml":
                updated = patch_xml(
                    self.workspace.xml,
                    str(arguments["old_text"]),
                    str(arguments["new_text"]),
                )
                summary = inspect_xml_summary(updated)
                names = {b["name"] for b in summary["bodies"]}
                ws = self.workspace
                ws.xml = updated
                ws.modified = True
                ws.body_assets = {k: v for k, v in ws.body_assets.items() if k in names}
                ws.material_crops = {k: v for k, v in ws.material_crops.items() if k in names}
                ws.body_supports = {
                    k: v for k, v in ws.body_supports.items() if k in names and v in names
                }
                return {"ok": True, "summary": summary}, []

            if name == "verify_xml":
                self.workspace.verify_count += 1
                rdir = (
                    self.workspace.render_root / f"verify_{self.workspace.verify_count:02d}"
                    if self.workspace.render_root
                    else None
                )
                report = verify_mujoco_xml(
                    self.workspace.xml,
                    **self.workspace.physics_contract(),
                    settle_steps=int(arguments.get("settle_steps", 150)),
                    render=bool(arguments.get("render", True)),
                    render_dir=rdir,
                    **reference_size(self.workspace.reference_images),
                )
                self.workspace.last_verification = report
                images = [
                    {
                        "camera": item["camera"],
                        "path": item.get("path"),
                        "sha256": item["sha256"],
                        "png_base64": item["png_base64"],
                    }
                    for item in report.renders
                    if "png_base64" in item
                ]
                return {"ok": True, "verification": report.to_dict(include_base64=False)}, images

            if name == "randomize_xml":
                variants, stats = randomize_xml(
                    self.workspace.xml,
                    count=int(arguments.get("count", 5)),
                    seed=int(arguments.get("seed", 42)),
                    xy_jitter_m=float(arguments.get("xy_jitter_m", 0.08)),
                    yaw_jitter_deg=float(arguments.get("yaw_jitter_deg", 25.0)),
                    mass_scale_range=(
                        float(arguments.get("mass_scale_min", 1.0)),
                        float(arguments.get("mass_scale_max", 1.0)),
                    ),
                    friction_scale_range=(
                        float(arguments.get("friction_scale_min", 1.0)),
                        float(arguments.get("friction_scale_max", 1.0)),
                    ),
                )
                self.workspace.variants = variants
                return {
                    "ok": True,
                    "stats": stats,
                    "variants": [
                        {
                            "index": v.index,
                            "seed": v.seed,
                            "xml_sha256": v.xml_sha256,
                            "max_penetration_m": v.max_penetration_m,
                            "attempts_used": v.attempts_used,
                            "valid": v.valid,
                        }
                        for v in variants
                    ],
                }, []

            if name == "settle_scene":
                settled_xml, rep = settle_xml_poses(
                    self.workspace.xml,
                    steps=int(arguments.get("steps", 550)),
                    target_bodies=arguments.get("target_bodies"),
                )
                if rep.get("ok"):
                    self.workspace.xml = settled_xml
                    self._post_settle_relax_and_reconcile()
                    self.workspace.modified = True
                return rep, []

            if name == "inspect_image_crop":
                if not self.workspace.reference_images:
                    return {"ok": False, "error": "no reference images available in workspace"}, []
                img_idx = int(arguments.get("image_index", 0))
                if not (0 <= img_idx < len(self.workspace.reference_images)):
                    raise ValueError(
                        f"image_index {img_idx} out of range (0..{len(self.workspace.reference_images) - 1})"
                    )
                bbox_norm = arguments["bbox_norm"]
                label = sanitize_mjcf_name(
                    str(arguments.get("label") or f"crop_{self.workspace.crop_count + 1:02d}")
                )
                crop_info = crop_and_annotate_image(
                    self.workspace.reference_images[img_idx],
                    bbox_norm,
                    target_long_side=560,
                    draw_uv_grid=bool(arguments.get("draw_uv_grid", True)),
                )
                self.workspace.crop_count += 1
                saved_path: str | None = None
                if self.workspace.render_root is not None:
                    crop_dir = self.workspace.render_root / "crops"
                    crop_dir.mkdir(parents=True, exist_ok=True)
                    out_file = crop_dir / f"{self.workspace.crop_count:02d}_{label}.png"
                    out_file.write_bytes(crop_info["png_bytes"])
                    saved_path = str(out_file.resolve())
                b64 = base64.b64encode(crop_info["png_bytes"]).decode("ascii")
                img_block = {
                    "camera": f"ref_crop_{label}",
                    "kind": "reference_crop",
                    "path": saved_path,
                    "sha256": crop_info["sha256"],
                    "png_base64": b64,
                }
                return {
                    "ok": True,
                    "label": label,
                    "image_index": img_idx,
                    "bbox_norm": crop_info["bbox_norm"],
                    "crop_px": crop_info["crop_px"],
                    "output_size": [crop_info["width"], crop_info["height"]],
                    "uv_polarity": "U: -1(left)..+1(right); V: +1(top/far)..-1(bottom/near)",
                }, [img_block]

            return {"ok": False, "error": f"unknown tool: {name!r}"}, []
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, []
