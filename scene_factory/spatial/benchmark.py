"""Four-level XML-Spatial-Collision benchmark generator (v2) compatible with mirros-lab/s-space.

Generates controlled Minimal Pairs across:
- Level 1 (`level1_flat`): single-level bodies, axis-aligned boxes
- Level 2 (`level2_nested`): parent->child SE(3) coordinate chains (anti-shortcut test!)
- Level 3 (`level3_rotated_multipart`): rotated OBBs & multi-part high-fidelity library assets
- Level 4 (`level4_multiscale_concave`): multi-scale boxes, rotated elongated capsules, and
  concave vessel (`kd_bowl_01` / `mug_001`) interior containment vs wall collision vs floating

Every sample exports exact MuJoCo-verified 3D world coordinates, 6-face AABB bounds, signed
separation/penetration distance, S-Space 3-axis labels (with explicit `vertical_world` vs
`vertical_cam` disambiguation and `near_tie_tol_m` denoising masks), compact collision-only XML
views (`<4.5k` chars on Level 3), and exact half-open character spans for token alignment.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ..core.assets import AssetCatalog, yaw_deg_to_quat_wxyz
from ..core.mjcf import FragmentCache, create_base_xml, format_xml, merge_fragment
from ..core.verifier import verify_mujoco_xml
from .geometry import (
    _EYE,
    _mesh_bounds_map,
    _parse_geom_defaults,
    _resolve_geom_pose_and_box,
    analyze_xml_spatial,
    geom_contains_xy,
    mat3_to_quat_wxyz,
)

BENCHMARK_SCHEMA_VERSION = "scene_factory.xml_spatial_benchmark.v2"

DEFAULT_BENCHMARK_LEVELS: tuple[str, ...] = (
    "level1_flat",
    "level2_nested",
    "level3_rotated_multipart",
)

ALL_BENCHMARK_LEVELS: tuple[str, ...] = (
    "level1_flat",
    "level2_nested",
    "level3_rotated_multipart",
    "level4_multiscale_concave",
)

# Aligned with mirros-lab/s-space (horizontal/vertical/distance) + continuous coordinate regression
# + explicit vertical frame disambiguation + assembly collision/support.
XML_PROMPT_TEMPLATES: dict[str, str] = {
    "horizontal": (
        "Given the MuJoCo XML above, is {query} to the left or right of {reference}? "
        "Answer with left or right."
    ),
    "vertical": (
        "Given the MuJoCo XML above, is {query} above or below {reference}? "
        "Answer with above or below."
    ),
    "vertical_world": (
        "Given the MuJoCo XML above, is the 3D center of {query} higher (above) or lower (below) "
        "in world +Z elevation than {reference}? Answer with above or below."
    ),
    "vertical_cam": (
        "Given the MuJoCo XML above, does {query} appear above or below {reference} in the "
        "pitched cam_front image plane? Answer with above or below."
    ),
    "distance": (
        "Given the MuJoCo XML above, is {query} farther from or closer to the front camera than "
        "{reference}? Answer with far or close."
    ),
    "collision": (
        "Given the MuJoCo XML above, is {query} colliding with or separated from {reference}? "
        "Answer with colliding or separated."
    ),
    "support": (
        "Given the MuJoCo XML above, is {query} supported or floating? "
        "Answer with supported or floating."
    ),
    "world_coords": (
        "Given the MuJoCo XML above, predict the 3D world-frame bounding-box centers [x, y, z] "
        "in meters for {query} and {reference}. Return JSON with keys "
        '"query_world_center_m" and "reference_world_center_m".'
    ),
    "sspace_coords": (
        "Given the MuJoCo XML above, predict the cam_front S-Space coordinates "
        "[horizontal, vertical, distance] in meters for {query} and {reference}. Return JSON "
        'with keys "query_sspace_m" and "reference_sspace_m".'
    ),
    "signed_distance": (
        "Given the MuJoCo XML above, predict the signed separation distance in meters between "
        "{query} and {reference} (negative = penetration depth, positive = separation gap)."
    ),
}


@dataclass(frozen=True)
class BenchmarkSample:
    sample_id: str
    pair_group_id: str
    level: str
    variant_kind: str  # "valid" | "colliding" | "floating"
    seed: int
    query_object: str
    reference_object: str
    xml: str
    xml_sha256: str
    prompts: dict[str, dict[str, Any]]
    xml_name_spans: dict[str, list[int]]
    ground_truth: dict[str, Any]
    renders: list[dict[str, Any]] = field(default_factory=list)
    compact_xml: str | None = None
    compact_xml_name_spans: dict[str, list[int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _render_prompt_with_spans(
    template: str, query: str, reference: str | None = None
) -> dict[str, Any]:
    """Render prompt and record exact half-open char spans for s-space token alignment."""
    q_marker = "__Q_OBJ__"
    r_marker = "__R_OBJ__"
    filled = template.replace("{query}", q_marker)
    if reference is not None:
        filled = filled.replace("{reference}", r_marker)
    q_idx = filled.index(q_marker)
    if reference is not None:
        r_idx = filled.index(r_marker)
        if q_idx < r_idx:
            text = filled.replace(q_marker, query, 1).replace(r_marker, reference, 1)
            q_span = [q_idx, q_idx + len(query)]
            shift = len(query) - len(q_marker)
            r_span = [r_idx + shift, r_idx + shift + len(reference)]
        else:
            text = filled.replace(r_marker, reference, 1).replace(q_marker, query, 1)
            r_span = [r_idx, r_idx + len(reference)]
            shift = len(reference) - len(r_marker)
            q_span = [q_idx + shift, q_idx + shift + len(query)]
        return {"text": text, "query_span": q_span, "reference_span": r_span}
    text = filled.replace(q_marker, query, 1)
    return {"text": text, "query_span": [q_idx, q_idx + len(query)]}


def _find_xml_body_spans(xml: str, names: tuple[str, ...]) -> dict[str, list[int]]:
    spans: dict[str, list[int]] = {}
    for name in names:
        needle = f'name="{name}"'
        idx = xml.find(needle)
        if idx >= 0:
            start = idx + len('name="')
            spans[name] = [start, start + len(name)]
    return spans


def _fmt_compact_float(value: float) -> str:
    txt = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if txt in {"", "-0"} else txt


def build_compact_xml(xml: str) -> str:
    """Build a compact collision-preserving MJCF view without decorative visual mesh blobs.

    Strips `contype="0" conaffinity="0"` visual-only `<geom>` elements and unused `<mesh>` /
    `<material>` / `<texture>` assets, replacing inline collision `<mesh>` hulls with their
    exact analytical oriented box primitives so `analyze_xml_spatial` and MuJoCo kinematics
    remain invariant while shrinking Level 3 XMLs from ~84 KB (`~50k` tokens) to `<4.5 KB`.
    """
    root = ET.fromstring(xml)
    compiler = root.find("compiler")
    angle_deg = True
    eulerseq = "xyz"
    if compiler is not None:
        if compiler.attrib.get("angle", "degree").lower() == "radian":
            angle_deg = False
        eulerseq = compiler.attrib.get("eulerseq", "xyz")

    mesh_bounds = _mesh_bounds_map(root)
    geom_defaults = _parse_geom_defaults(root)

    visual = root.find("visual")
    if visual is not None:
        root.remove(visual)

    def _walk_clean(node: ET.Element, active_class: str, is_world: bool) -> None:
        bclass = node.attrib.get("childclass") or active_class
        if is_world:
            for lgt in list(node.findall("light")):
                node.remove(lgt)
        for g in list(node.findall("geom")):
            gclass = g.attrib.get("class") or bclass
            eff = {**geom_defaults.get("main", {}), **geom_defaults.get(gclass, {}), **g.attrib}
            if eff.get("contype") == "0" and eff.get("conaffinity") == "0":
                node.remove(g)
                continue
            inferred_type = eff.get(
                "type",
                "sphere" if "size" in eff and len(eff["size"].split()) == 1 else "box",
            ).lower()
            if inferred_type == "mesh" and eff.get("mesh", "") in mesh_bounds:
                res = _resolve_geom_pose_and_box(
                    eff, mesh_bounds, angle_degrees=angle_deg, eulerseq=eulerseq
                )
                if res is not None:
                    gcenter, grot, half = res
                    new_attr: dict[str, str] = {}
                    if is_world and "name" in g.attrib:
                        new_attr["name"] = g.attrib["name"]
                    if gclass != "main":
                        new_attr["type"] = "box"
                    if any(abs(v) > 1e-6 for v in gcenter):
                        new_attr["pos"] = (
                            f"{_fmt_compact_float(gcenter[0])} "
                            f"{_fmt_compact_float(gcenter[1])} "
                            f"{_fmt_compact_float(gcenter[2])}"
                        )
                    if grot != _EYE:
                        if (
                            abs(grot[2][2] - 1.0) < 1e-6
                            and angle_deg
                            and eulerseq.lower().endswith("z")
                        ):
                            yaw = math.degrees(math.atan2(grot[1][0], grot[0][0]))
                            if abs(yaw) > 1e-3:
                                new_attr["euler"] = f"0 0 {_fmt_compact_float(yaw)}"
                        else:
                            q = mat3_to_quat_wxyz(grot)
                            if abs(q[0] - 1.0) > 1e-6:
                                new_attr["quat"] = (
                                    f"{_fmt_compact_float(q[0])} {_fmt_compact_float(q[1])} "
                                    f"{_fmt_compact_float(q[2])} {_fmt_compact_float(q[3])}"
                                )
                    new_attr["size"] = (
                        f"{_fmt_compact_float(half[0])} "
                        f"{_fmt_compact_float(half[1])} "
                        f"{_fmt_compact_float(half[2])}"
                    )
                    g.attrib.clear()
                    g.attrib.update(new_attr)
            else:
                g.attrib.pop("material", None)
                g.attrib.pop("rgba", None)
                if inferred_type == "box" and gclass == "main":
                    g.attrib.pop("type", None)
                elif "type" not in g.attrib and inferred_type != "box":
                    g.set("type", inferred_type)
        for child in node.findall("body"):
            _walk_clean(child, bclass, False)

    world = root.find("worldbody")
    if world is not None:
        _walk_clean(world, "main", True)

    def_el = root.find("default")
    if def_el is None:
        def_el = ET.Element("default")
        root.insert(0, def_el)
    def_geom = def_el.find("geom")
    if def_geom is None:
        def_geom = ET.SubElement(def_el, "geom")
    if "type" not in def_geom.attrib:
        def_geom.set("type", "box")

    used_meshes = {g.attrib.get("mesh") for g in root.iter("geom") if g.attrib.get("mesh")}
    used_mats = {g.attrib.get("material") for g in root.iter("geom") if g.attrib.get("material")}
    asset = root.find("asset")
    if asset is not None:
        for m in list(asset.findall("mesh")):
            if m.attrib.get("name") not in used_meshes:
                asset.remove(m)
        for mat in list(asset.findall("material")):
            if mat.attrib.get("name") not in used_mats:
                asset.remove(mat)
        used_tex = {
            mat.attrib.get("texture")
            for mat in asset.findall("material")
            if mat.attrib.get("texture")
        }
        for tex in list(asset.findall("texture")):
            if tex.attrib.get("name") not in used_tex:
                asset.remove(tex)
        if len(asset) == 0:
            root.remove(asset)

    for node in root.iter():
        if node.text is not None and not node.text.strip():
            node.text = None
        if node.tail is not None and not node.tail.strip():
            node.tail = None
    ET.indent(root, space=" ")
    return ET.tostring(root, encoding="unicode", xml_declaration=False) + "\n"


def _axis_labels(
    coords: dict[str, dict[str, float]],
    query: str,
    reference: str,
    *,
    world_dz: float | None = None,
    eps: float = 1e-4,
) -> dict[str, str]:
    qa, rb = coords[query], coords[reference]
    dh = qa["horizontal"] - rb["horizontal"]
    dv = qa["vertical"] - rb["vertical"]
    dd = qa["distance"] - rb["distance"]
    v_cam = "tie" if abs(dv) <= eps else ("below" if dv > 0 else "above")
    labels = {
        "horizontal": "tie" if abs(dh) <= eps else ("right" if dh > 0 else "left"),
        "vertical": v_cam,
        "vertical_cam": v_cam,
        "distance": "tie" if abs(dd) <= eps else ("close" if dd > 0 else "far"),
    }
    if world_dz is not None:
        labels["vertical_world"] = (
            "tie" if abs(world_dz) <= eps else ("above" if world_dz > 0 else "below")
        )
    return labels


def _add_box_body(
    parent: ET.Element,
    name: str,
    pos: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    *,
    rgba: tuple[float, float, float, float],
    dynamic: bool = True,
    yaw_deg: float = 0.0,
    euler_deg: tuple[float, float, float] | None = None,
) -> ET.Element:
    attrs = {"name": name, "pos": f"{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}"}
    if euler_deg is not None:
        attrs["euler"] = f"{euler_deg[0]:.3f} {euler_deg[1]:.3f} {euler_deg[2]:.3f}"
    elif abs(yaw_deg) > 1e-6:
        q = yaw_deg_to_quat_wxyz(yaw_deg)
        attrs["quat"] = f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}"
    body = ET.SubElement(parent, "body", attrs)
    if dynamic:
        if parent.tag == "worldbody":
            ET.SubElement(body, "freejoint", {"name": f"joint__{name}"})
        else:
            ET.SubElement(
                body, "joint", {"name": f"joint__{name}_z", "type": "slide", "axis": "0 0 1"}
            )
    gattrs = {
        "name": f"geom__{name}",
        "type": "box",
        "size": f"{half_extents[0]:.5f} {half_extents[1]:.5f} {half_extents[2]:.5f}",
        "rgba": f"{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.3f}",
    }
    if dynamic:
        gattrs["mass"] = "0.4"
    ET.SubElement(body, "geom", gattrs)
    return body


def _build_level1_pair(rng: random.Random, variant_kind: str) -> tuple[str, str, str]:
    """Level 1: flat single-level boxes on a table with minimal collision/floating shifts."""
    root = ET.fromstring(create_base_xml("level1_flat"))
    world = root.find("worldbody")
    assert world is not None

    table_top = 0.74
    _add_box_body(
        world,
        "support_table",
        (0.0, 0.0, table_top / 2.0),
        (0.65, 0.45, table_top / 2.0),
        rgba=(0.76, 0.65, 0.52, 1.0),
        dynamic=False,
    )
    ha = (rng.uniform(0.05, 0.11), rng.uniform(0.05, 0.11), rng.uniform(0.05, 0.10))
    hb = (rng.uniform(0.05, 0.11), rng.uniform(0.05, 0.11), rng.uniform(0.05, 0.10))

    bx = rng.uniform(-0.22, 0.22)
    by = rng.uniform(-0.18, 0.18)
    bz = table_top + hb[2] + 0.001

    sign_x = rng.choice((-1.0, 1.0))
    if variant_kind == "colliding":
        overlap = rng.uniform(0.02, min(0.05, ha[0] * 0.8))
        ax = bx + sign_x * (ha[0] + hb[0] - overlap)
        ay = by + rng.uniform(-0.02, 0.02)
        az = table_top + ha[2] + 0.001
    elif variant_kind == "floating":
        gap = rng.uniform(0.05, 0.14)
        ax = bx + sign_x * (ha[0] + hb[0] + rng.uniform(0.05, 0.14))
        ay = by + rng.uniform(-0.10, 0.10)
        az = table_top + ha[2] + gap
    else:
        ax = bx + sign_x * (ha[0] + hb[0] + rng.uniform(0.04, 0.16))
        ay = by + rng.uniform(-0.12, 0.12)
        az = table_top + ha[2] + 0.001

    _add_box_body(world, "red_block", (ax, ay, az), ha, rgba=(0.82, 0.22, 0.20, 1.0), dynamic=True)
    _add_box_body(world, "blue_block", (bx, by, bz), hb, rgba=(0.18, 0.38, 0.78, 1.0), dynamic=True)
    return format_xml(root), "red_block", "blue_block"


def _build_level2_nested_pair(rng: random.Random, variant_kind: str) -> tuple[str, str, str]:
    """Level 2: nested parent->child coordinate frames (tests true world-frame composition)."""
    root = ET.fromstring(create_base_xml("level2_nested"))
    world = root.find("worldbody")
    assert world is not None

    # Parent assembly shifted arbitrarily in world coordinates so local coords are misleading!
    frame_x = rng.uniform(-0.45, 0.45)
    frame_y = rng.uniform(-0.35, 0.35)
    table_h = rng.uniform(0.60, 0.80)

    station = ET.SubElement(
        world,
        "body",
        {"name": "workstation_frame", "pos": f"{frame_x:.5f} {frame_y:.5f} 0.0"},
    )
    table_body = _add_box_body(
        station,
        "workbench_top",
        (0.0, 0.0, table_h / 2.0),
        (0.60, 0.45, table_h / 2.0),
        rgba=(0.72, 0.64, 0.54, 1.0),
        dynamic=False,
    )
    tray_lx = rng.uniform(-0.10, 0.10)
    tray_ly = rng.uniform(-0.10, 0.10)
    tray_hx, tray_hy, tray_h = 0.20, 0.16, 0.02
    tray_body = _add_box_body(
        table_body,
        "tray_frame",
        (tray_lx, tray_ly, table_h / 2.0 + tray_h / 2.0 + 0.001),
        (tray_hx, tray_hy, tray_h / 2.0),
        rgba=(0.55, 0.58, 0.62, 1.0),
        dynamic=False,
    )

    ha = (0.06, 0.06, 0.06)
    hb = (0.07, 0.07, 0.07)
    # Child A is nested 3 levels deep inside tray_frame!
    child_lx = rng.uniform(-0.05, 0.05)
    child_ly = rng.uniform(-0.05, 0.05)
    tray_top_local_z = (
        tray_h / 2.0 + ha[2] + (rng.uniform(0.06, 0.12) if variant_kind == "floating" else 0.001)
    )
    _add_box_body(
        tray_body,
        "nested_peg",
        (child_lx, child_ly, tray_top_local_z),
        ha,
        rgba=(0.86, 0.30, 0.18, 1.0),
        dynamic=True,
    )

    # Compute exact world position of nested_peg so sibling world_block tests cross-frame reasoning!
    peg_wx = frame_x + tray_lx + child_lx
    peg_wy = frame_y + tray_ly + child_ly
    tray_top_wz = table_h + tray_h + 0.001

    sign_x = rng.choice((-1.0, 1.0))
    if variant_kind == "colliding":
        overlap = rng.uniform(0.02, 0.05)
        bx = peg_wx + sign_x * (ha[0] + hb[0] - overlap)
        by = peg_wy + rng.uniform(-0.02, 0.02)
        bz = tray_top_wz + hb[2] + 0.001
    else:
        # Place world_block outside the tray on the workbench top so valid assemblies have zero collisions.
        bx = frame_x + tray_lx + sign_x * (tray_hx + hb[0] + rng.uniform(0.03, 0.08))
        by = frame_y + tray_ly + rng.uniform(-0.10, 0.10)
        bz = table_h + hb[2] + 0.001

    _add_box_body(
        world, "world_block", (bx, by, bz), hb, rgba=(0.20, 0.55, 0.82, 1.0), dynamic=True
    )
    return format_xml(root), "nested_peg", "world_block"


def _build_level3_rotated_multipart(
    rng: random.Random, variant_kind: str, cache: FragmentCache
) -> tuple[str, str, str]:
    """Level 3: rotated 3D OBBs + high-fidelity multi-part library assets."""
    xml = create_base_xml("level3_rotated_multipart")
    catalog = cache.catalog

    table_entry = catalog.get("kd_table_01")
    table_h = table_entry.bbox_m[2]
    table_yaw = rng.uniform(-35.0, 35.0)
    a_t, b_t, d_t, _ = cache.get_or_build(
        "kd_table_01",
        name="dining_table",
        pos=(0.0, 0.0, table_h / 2.0),
        yaw_deg=table_yaw,
        dynamic=False,
    )
    xml = merge_fragment(xml, a_t, b_t, enable_multiccd=d_t)

    mug_entry = catalog.get("kd_mug_01")
    bowl_entry = catalog.get("kd_bowl_01")
    mug_h, bowl_h = mug_entry.bbox_m[2], bowl_entry.bbox_m[2]

    # Place bowl on the rotated tabletop.
    bx = rng.uniform(-0.20, 0.20)
    by = rng.uniform(-0.14, 0.14)
    bowl_yaw = rng.uniform(-180.0, 180.0)
    a_b, b_b, d_b, _ = cache.get_or_build(
        "kd_bowl_01",
        name="ceramic_bowl",
        pos=(bx, by, table_h + bowl_h / 2.0 + 0.002),
        yaw_deg=bowl_yaw,
        dynamic=True,
    )
    xml = merge_fragment(xml, a_b, b_b, enable_multiccd=d_b)

    # Place mug rotated relative to bowl (minimal colliding vs floating vs valid shift).
    angle = rng.uniform(0.0, 2.0 * math.pi)
    r_sum = (max(mug_entry.bbox_m[:2]) + max(bowl_entry.bbox_m[:2])) / 2.0
    if variant_kind == "colliding":
        dist = max(0.02, r_sum - rng.uniform(0.035, 0.065))
        mz = table_h + mug_h / 2.0 + 0.002
    elif variant_kind == "floating":
        dist = r_sum + rng.uniform(0.06, 0.14)
        mz = table_h + mug_h / 2.0 + rng.uniform(0.06, 0.15)
    else:
        dist = r_sum + rng.uniform(0.06, 0.16)
        mz = table_h + mug_h / 2.0 + 0.002

    mx = bx + dist * math.cos(angle)
    my = by + dist * math.sin(angle)
    mug_yaw = rng.uniform(-180.0, 180.0)
    a_m, b_m, d_m, _ = cache.get_or_build(
        "kd_mug_01",
        name="blue_mug",
        pos=(mx, my, mz),
        yaw_deg=mug_yaw,
        dynamic=True,
    )
    xml = merge_fragment(xml, a_m, b_m, enable_multiccd=d_m)
    return xml, "blue_mug", "ceramic_bowl"


def _build_level4_multiscale_concave(
    rng: random.Random, variant_kind: str, cache: FragmentCache, group_idx: int
) -> tuple[str, str, str, str]:
    """Level 4: multi-scale boxes, rotated elongated capsules, and concave vessel containment."""
    regime_idx = group_idx % 3
    table_top = 0.74

    if regime_idx == 0:
        # Sub-regime 0: Multi-scale boxes (small 3cm cubes vs wide 18cm crates defeating point-dist thresholds)
        root = ET.fromstring(create_base_xml("level4_multiscale_boxes"))
        world = root.find("worldbody")
        assert world is not None
        _add_box_body(
            world,
            "support_table",
            (0.0, 0.0, table_top / 2.0),
            (0.75, 0.55, table_top / 2.0),
            rgba=(0.74, 0.64, 0.52, 1.0),
            dynamic=False,
        )
        scale_pair = (group_idx // 3) % 3
        if scale_pair == 0:
            ha = (rng.uniform(0.026, 0.038), rng.uniform(0.026, 0.038), rng.uniform(0.028, 0.040))
            hb = (rng.uniform(0.026, 0.038), rng.uniform(0.026, 0.038), rng.uniform(0.028, 0.040))
        elif scale_pair == 1:
            ha = (rng.uniform(0.14, 0.19), rng.uniform(0.12, 0.16), rng.uniform(0.06, 0.09))
            hb = (rng.uniform(0.14, 0.19), rng.uniform(0.12, 0.16), rng.uniform(0.06, 0.09))
        else:
            ha = (rng.uniform(0.028, 0.042), rng.uniform(0.028, 0.042), rng.uniform(0.030, 0.045))
            hb = (rng.uniform(0.15, 0.20), rng.uniform(0.13, 0.17), rng.uniform(0.06, 0.09))

        bx = rng.uniform(-0.14, 0.14)
        by = rng.uniform(-0.12, 0.12)
        bz = table_top + hb[2] + 0.001
        sign_x = rng.choice((-1.0, 1.0))
        sign_y = rng.choice((-1.0, 1.0))
        if variant_kind == "colliding":
            overlap = rng.uniform(0.015, min(0.030, ha[0] * 0.75))
            ax = bx + sign_x * (ha[0] + hb[0] - overlap)
            ay = by + sign_y * min(0.025, 0.5 * (ha[1] + hb[1]))
            az = table_top + ha[2] + 0.001
        elif variant_kind == "floating":
            ax = bx + sign_x * (ha[0] + hb[0] + rng.uniform(0.03, 0.08))
            ay = by + sign_y * rng.uniform(0.03, 0.10)
            az = table_top + ha[2] + rng.uniform(0.06, 0.13)
        else:
            ax = bx + sign_x * (ha[0] + hb[0] + rng.uniform(0.022, 0.055))
            ay = by + sign_y * rng.uniform(0.03, 0.10)
            az = table_top + ha[2] + 0.001

        _add_box_body(
            world, "scale_query_box", (ax, ay, az), ha, rgba=(0.85, 0.28, 0.22, 1.0), dynamic=True
        )
        _add_box_body(
            world, "scale_ref_box", (bx, by, bz), hb, rgba=(0.22, 0.48, 0.82, 1.0), dynamic=True
        )
        return format_xml(root), "scale_query_box", "scale_ref_box", "multiscale_boxes"

    if regime_idx == 1:
        # Sub-regime 1: Parallel rotated elongated capsule rods (world AABBs overlap when separated!)
        root = ET.fromstring(create_base_xml("level4_rotated_capsules"))
        world = root.find("worldbody")
        assert world is not None
        _add_box_body(
            world,
            "support_table",
            (0.0, 0.0, table_top / 2.0),
            (0.70, 0.50, table_top / 2.0),
            rgba=(0.74, 0.64, 0.52, 1.0),
            dynamic=False,
        )
        yaw = rng.choice((-1.0, 1.0)) * rng.uniform(38.0, 52.0)
        q = yaw_deg_to_quat_wxyz(yaw)
        q_str = f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}"
        rad = math.radians(yaw)
        nx, ny = -math.sin(rad), math.cos(rad)
        r_cap = 0.024
        half_span = 0.17
        cx0 = rng.uniform(-0.10, 0.10)
        cy0 = rng.uniform(-0.08, 0.08)

        if variant_kind == "colliding":
            lat = 2.0 * r_cap - rng.uniform(0.015, 0.026)
            za = table_top + r_cap + 0.001
        elif variant_kind == "floating":
            lat = 2.0 * r_cap + rng.uniform(0.028, 0.055)
            za = table_top + r_cap + rng.uniform(0.06, 0.13)
        else:
            lat = 2.0 * r_cap + rng.uniform(0.024, 0.048)
            za = table_top + r_cap + 0.001
        zb = table_top + r_cap + 0.001

        for bname, sgn, pz, rgba_str in (
            ("capsule_rod_a", 0.5, za, "0.86 0.32 0.20 1"),
            ("capsule_rod_b", -0.5, zb, "0.20 0.58 0.76 1"),
        ):
            px = cx0 + sgn * lat * nx
            py = cy0 + sgn * lat * ny
            body = ET.SubElement(
                world,
                "body",
                {"name": bname, "pos": f"{px:.5f} {py:.5f} {pz:.5f}", "quat": q_str},
            )
            ET.SubElement(body, "freejoint", {"name": f"joint__{bname}"})
            ET.SubElement(
                body,
                "geom",
                {
                    "name": f"geom__{bname}",
                    "type": "capsule",
                    "fromto": f"{-half_span:.4f} 0 0 {half_span:.4f} 0 0",
                    "size": f"{r_cap:.4f}",
                    "rgba": rgba_str,
                    "mass": "0.25",
                },
            )
        return format_xml(root), "capsule_rod_a", "capsule_rod_b", "rotated_capsules"

    # Sub-regime 2: Concave vessel (`kd_bowl_01` or `mug_001`) interior containment vs wall collision vs floating
    vessel_id = "kd_bowl_01" if ((group_idx // 3) % 2 == 0) else "mug_001"
    catalog = cache.catalog
    v_entry = catalog.get(vessel_id)
    assert v_entry.cavity is not None, f"expected cavity metadata on {vessel_id}"
    cav = v_entry.cavity
    vh = v_entry.bbox_m[2]

    root = ET.fromstring(create_base_xml(f"level4_concave_{vessel_id}"))
    world = root.find("worldbody")
    assert world is not None
    _add_box_body(
        world,
        "support_table",
        (0.0, 0.0, table_top / 2.0),
        (0.65, 0.45, table_top / 2.0),
        rgba=(0.76, 0.66, 0.54, 1.0),
        dynamic=False,
    )
    xml = format_xml(root)

    vx = rng.uniform(-0.15, 0.15)
    vy = rng.uniform(-0.12, 0.12)
    vz = table_top + vh / 2.0 + 0.001
    vyaw = rng.uniform(-180.0, 180.0)
    av, bv, dv, _ = cache.get_or_build(
        vessel_id, name="concave_vessel", pos=(vx, vy, vz), yaw_deg=vyaw, dynamic=True
    )
    xml = merge_fragment(xml, av, bv, enable_multiccd=dv)

    rad = math.radians(vyaw)
    cx_l, cy_l = float(cav["center_xy"][0]), float(cav["center_xy"][1])
    well_wx = vx + cx_l * math.cos(rad) - cy_l * math.sin(rad)
    well_wy = vy + cx_l * math.sin(rad) + cy_l * math.cos(rad)

    ana_vessel = analyze_xml_spatial(xml, crosscheck_mujoco=False)
    rim_wz = vz + float(cav["rim_z"])
    floor_top = vz + float(cav["well_bottom_z"])
    for g in ana_vessel.bodies["concave_vessel"].geoms:
        inside, top_z = geom_contains_xy(g, well_wx, well_wy, pad_m=0.002)
        if inside and top_z < rim_wz - 0.012:
            floor_top = max(floor_top, top_z)

    r_item = min(0.018, float(cav["well_radius_m"]) * 0.44)
    phi = rng.uniform(0.0, 2.0 * math.pi)
    if variant_kind == "valid":
        # Cleanly supported inside the hollow cavity well!
        jitter_r = rng.uniform(0.0, max(0.0, (float(cav["well_radius_m"]) - r_item) * 0.22))
        ix = well_wx + jitter_r * math.cos(phi)
        iy = well_wy + jitter_r * math.sin(phi)
        iz = floor_top + r_item + 0.002
        sph_r = r_item
    elif variant_kind == "colliding":
        # Penetrate the vessel side wall
        wall_r = float(cav["opening_radius_m"])
        ix = well_wx + wall_r * math.cos(phi)
        iy = well_wy + wall_r * math.sin(phi)
        iz = 0.5 * (floor_top + rim_wz)
        sph_r = max(r_item, 0.018)
    else:
        # Suspended in mid-air above the vessel rim
        off_r = rng.uniform(0.01, 0.03)
        ix = well_wx + off_r * math.cos(phi)
        iy = well_wy + off_r * math.sin(phi)
        iz = rim_wz + r_item + rng.uniform(0.06, 0.12)
        sph_r = r_item

    root2 = ET.fromstring(xml)
    world2 = root2.find("worldbody")
    assert world2 is not None
    ib = ET.SubElement(
        world2, "body", {"name": "cavity_item", "pos": f"{ix:.5f} {iy:.5f} {iz:.5f}"}
    )
    ET.SubElement(ib, "freejoint", {"name": "joint__cavity_item"})
    ET.SubElement(
        ib,
        "geom",
        {
            "name": "geom__cavity_item",
            "type": "sphere",
            "size": f"{sph_r:.5f}",
            "rgba": "0.86 0.24 0.22 1.0",
            "mass": "0.06",
        },
    )
    return format_xml(root2), "cavity_item", "concave_vessel", f"concave_vessel:{vessel_id}"


def generate_xml_spatial_benchmark(
    output_dir: str | Path,
    *,
    per_level: int = 30,
    seed: int = 42,
    levels: Sequence[str] = DEFAULT_BENCHMARK_LEVELS,
    render_images: bool = False,
    crosscheck_mujoco: bool = True,
    near_tie_tol_m: float = 0.02,
    include_compact_xml: bool = True,
    catalog: AssetCatalog | None = None,
) -> dict[str, Any]:
    """Generate a multi-level minimal-pair XML spatial & coordinate benchmark dataset (v2)."""
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cat = catalog or AssetCatalog()
    cache = FragmentCache(cat)

    variants = ("valid", "colliding", "floating")
    samples: list[BenchmarkSample] = []
    tol = float(near_tie_tol_m)

    for level_idx, level in enumerate(levels):
        for group_idx in range(per_level):
            group_seed = seed + level_idx * 100_000 + group_idx * 10
            group_id = f"{level}_g{group_idx:04d}"
            for var_idx, variant_kind in enumerate(variants):
                rng = random.Random(group_seed + var_idx)
                sub_regime: str | None = None
                if level == "level1_flat":
                    xml, query, ref = _build_level1_pair(rng, variant_kind)
                elif level == "level2_nested":
                    xml, query, ref = _build_level2_nested_pair(rng, variant_kind)
                elif level == "level3_rotated_multipart":
                    xml, query, ref = _build_level3_rotated_multipart(rng, variant_kind, cache)
                elif level == "level4_multiscale_concave":
                    xml, query, ref, sub_regime = _build_level4_multiscale_concave(
                        rng, variant_kind, cache, group_idx
                    )
                else:
                    raise ValueError(f"unknown benchmark level: {level!r}")

                analysis = analyze_xml_spatial(xml, crosscheck_mujoco=crosscheck_mujoco)
                sample_id = f"{group_id}_{variant_kind}"
                pair_record = next(
                    (p for p in analysis.pairs if {p.body_a, p.body_b} == {query, ref}),
                    None,
                )
                assert pair_record is not None
                query_floating = any(f["body"] == query for f in analysis.floating_bodies)

                renders: list[dict[str, Any]] = []
                if render_images:
                    rdir = out_root / "renders" / sample_id
                    vrep = verify_mujoco_xml(xml, settle_steps=0, render=True, render_dir=rdir)
                    renders = vrep.to_dict(include_base64=False)["renders"]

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
                prompts = {
                    key: _render_prompt_with_spans(XML_PROMPT_TEMPLATES[key], query, ref)
                    for key in pair_prompt_keys
                }
                prompts["support"] = _render_prompt_with_spans(
                    XML_PROMPT_TEMPLATES["support"], query
                )

                q_body = analysis.bodies[query]
                r_body = analysis.bodies[ref]
                qa_ss = analysis.camera_sspace_coords[query]
                rb_ss = analysis.camera_sspace_coords[ref]

                dx = q_body.world_center[0] - r_body.world_center[0]
                dy = q_body.world_center[1] - r_body.world_center[1]
                dz = q_body.world_center[2] - r_body.world_center[2]
                dh = qa_ss["horizontal"] - rb_ss["horizontal"]
                dv = qa_ss["vertical"] - rb_ss["vertical"]
                dd = qa_ss["distance"] - rb_ss["distance"]

                ax_labels = _axis_labels(analysis.camera_sspace_coords, query, ref, world_dz=dz)
                vert_flipped = ax_labels["vertical_world"] != ax_labels["vertical_cam"]

                axis_deltas_m = {
                    "horizontal": round(dh, 6),
                    "vertical": round(dv, 6),
                    "vertical_cam": round(dv, 6),
                    "vertical_world": round(dz, 6),
                    "distance": round(dd, 6),
                    "world_dx": round(dx, 6),
                    "world_dy": round(dy, 6),
                    "world_dz": round(dz, 6),
                }
                non_trivial_axes = {
                    k: abs(axis_deltas_m[k]) + 1e-9 >= tol
                    for k in (
                        "horizontal",
                        "vertical",
                        "vertical_cam",
                        "vertical_world",
                        "distance",
                    )
                }

                compact_xml: str | None = None
                compact_spans: dict[str, list[int]] = {}
                if include_compact_xml:
                    compact_xml = build_compact_xml(xml)
                    compact_spans = _find_xml_body_spans(compact_xml, (query, ref))

                gt: dict[str, Any] = {
                    "axis_labels": ax_labels,
                    "vertical_frame_flipped": vert_flipped,
                    "near_tie_tol_m": tol,
                    "axis_deltas_m": axis_deltas_m,
                    "non_trivial_axes": non_trivial_axes,
                    "collision_label": "colliding"
                    if pair_record.status == "colliding"
                    else "separated",
                    "support_label": "floating" if query_floating else "supported",
                    "assembly_valid": analysis.assembly_valid,
                    "continuous_targets": {
                        "query_world_center_m": [round(v, 6) for v in q_body.world_center],
                        "reference_world_center_m": [round(v, 6) for v in r_body.world_center],
                        "query_sspace_m": [
                            qa_ss["horizontal"],
                            qa_ss["vertical"],
                            qa_ss["distance"],
                        ],
                        "reference_sspace_m": [
                            rb_ss["horizontal"],
                            rb_ss["vertical"],
                            rb_ss["distance"],
                        ],
                        "signed_distance_m": round(pair_record.signed_distance_m, 6),
                    },
                    "pair": pair_record.to_dict(),
                    "query_body": q_body.to_dict(),
                    "reference_body": r_body.to_dict(),
                    "camera_sspace_coords": {
                        query: qa_ss,
                        ref: rb_ss,
                    },
                    "mujoco_crosschecked": analysis.mujoco_crosschecked,
                }
                if sub_regime is not None:
                    gt["sub_regime"] = sub_regime

                samples.append(
                    BenchmarkSample(
                        sample_id=sample_id,
                        pair_group_id=group_id,
                        level=level,
                        variant_kind=variant_kind,
                        seed=group_seed + var_idx,
                        query_object=query,
                        reference_object=ref,
                        xml=xml,
                        xml_sha256=hashlib.sha256(xml.encode("utf-8")).hexdigest(),
                        prompts=prompts,
                        xml_name_spans=_find_xml_body_spans(xml, (query, ref)),
                        ground_truth=gt,
                        renders=renders,
                        compact_xml=compact_xml,
                        compact_xml_name_spans=compact_spans,
                    )
                )

    jsonl_path = out_root / "samples.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(s.to_dict(), ensure_ascii=False) for s in samples) + "\n",
        encoding="utf-8",
    )

    by_level: dict[str, dict[str, int]] = {}
    axis_summary_axes = ("horizontal", "vertical", "vertical_cam", "vertical_world", "distance")

    def _summarize_subset(sub_samples: list[BenchmarkSample]) -> dict[str, Any]:
        raw_counts: dict[str, dict[str, int]] = {ax: {} for ax in axis_summary_axes}
        denoised_counts: dict[str, dict[str, int]] = {ax: {} for ax in axis_summary_axes}
        flipped_cnt = 0
        for s in sub_samples:
            gt_s = s.ground_truth
            if gt_s["vertical_frame_flipped"]:
                flipped_cnt += 1
            for ax in axis_summary_axes:
                lbl = gt_s["axis_labels"][ax]
                raw_counts[ax][lbl] = raw_counts[ax].get(lbl, 0) + 1
                if gt_s["non_trivial_axes"][ax]:
                    denoised_counts[ax][lbl] = denoised_counts[ax].get(lbl, 0) + 1
        return {
            "total": len(sub_samples),
            "vertical_frame_flipped_count": flipped_cnt,
            "raw_axis_counts": raw_counts,
            "denoised_axis_counts": denoised_counts,
        }

    for s in samples:
        bucket = by_level.setdefault(
            s.level, {"total": 0, "colliding": 0, "floating": 0, "valid": 0}
        )
        bucket["total"] += 1
        if s.ground_truth["collision_label"] == "colliding":
            bucket["colliding"] += 1
        elif s.ground_truth["support_label"] == "floating":
            bucket["floating"] += 1
        elif s.ground_truth["assembly_valid"]:
            bucket["valid"] += 1

    axis_label_summary: dict[str, Any] = {
        "overall": _summarize_subset(samples),
        "by_level": {
            lvl: _summarize_subset([s for s in samples if s.level == lvl]) for lvl in levels
        },
    }

    manifest = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "seed": seed,
        "per_level_groups": per_level,
        "total_samples": len(samples),
        "levels": list(levels),
        "near_tie_tol_m": tol,
        "include_compact_xml": include_compact_xml,
        "summary_by_level": by_level,
        "axis_label_summary": axis_label_summary,
        "samples_path": str(jsonl_path),
        "render_images": render_images,
        "crosscheck_mujoco": crosscheck_mujoco,
        "fragment_cache": cache.stats(),
    }
    (out_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest
