"""Naked-LLM vs Guided/Agent Scene-to-MJCF collision & geometric layout plausibility benchmark.

Separates generation from evaluation:
- During generation, `mode="naked"` exposes ONLY basic file-editing tools (`write_xml`, `edit_xml`)
  with zero simulator feedback and optional zero Cordis prompt hints (`--no-plugins`).
- After generation finishes, `evaluate_scene_plausibility` runs offline analytical SE(3)+OBB
  geometry checks (`t=0`) and MuJoCo physics settling (`t=0` -> `150` steps) to quantify:
  1. XML & MuJoCo compile rate
  2. Direct generation collision rate & initial max penetration depth (`t=0`)
  3. Geometric layout plausibility breakdown:
     - Floating rate (dynamic objects suspended above supports)
     - Support out-of-bounds rate (elevated objects placed outside support footprints)
     - Physical scale plausibility rate (no degenerate / meter-scale unit hallucinations)
     - Settled physical stability rate (no tipping, falling off, or large drift)
"""

from __future__ import annotations

import concurrent.futures
import json
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from ..cordis import CordisContext, apply_cordis_config
from ..spatial.geometry import BodyGeometry, SpatialAnalysis, analyze_xml_spatial, geom_contains_xy
from .agent import SceneAgent
from .assets import AssetCatalog
from .llm import ChatModel
from .mjcf import FragmentCache, create_base_xml, merge_fragment
from .verifier import VerificationReport, verify_mujoco_xml


EVAL_SCHEMA_VERSION = "scene_factory.eval_baseline.v1"


@dataclass(frozen=True)
class EvalCase:
    """One scene authoring task (text-only or image + text)."""

    case_id: str
    tier: str
    prompt: str
    min_bodies: int = 2
    min_dynamic_bodies: int = 1
    reference_builder: str | None = None
    semantic_anchors: tuple[tuple[str, tuple[str, ...]], ...] = ()


@dataclass
class ScenePlausibilityReport:
    """Detailed post-hoc collision and geometric layout plausibility diagnosis for one XML."""

    xml_nonempty: bool
    xml_valid: bool
    compiled: bool
    compile_error: str | None = None
    body_count: int = 0
    dynamic_body_count: int = 0
    non_trivial: bool = False
    # Direct generation collision metrics at t=0 (before physics settling)
    has_direct_collision: bool = False
    obb_colliding_pairs: list[dict[str, Any]] = field(default_factory=list)
    colliding_pair_count: int = 0
    evaluated_pair_count: int = 0
    pair_collision_rate: float = 0.0
    initial_max_penetration_m: float = 0.0
    # Geometric layout plausibility sub-metrics
    has_floating: bool = False
    floating_bodies: list[dict[str, Any]] = field(default_factory=list)
    floating_body_count: int = 0
    floating_body_rate: float = 0.0
    out_of_bounds_bodies: list[str] = field(default_factory=list)
    has_out_of_bounds: bool = False
    scale_anomalies: list[str] = field(default_factory=list)
    scale_plausible: bool = True
    # Settled physics metrics (after gravity + contact resolution)
    settled_stable: bool = False
    fallen_bodies: list[str] = field(default_factory=list)
    max_settle_displacement_m: float = 0.0
    final_max_penetration_m: float = 0.0
    verifier_score: float = 0.0
    # Cross-modal S-Space pairwise XY spatial relation alignment (when reference scene exists)
    sspace_matched_relations: int = 0
    sspace_total_relations: int = 0
    sspace_relation_accuracy: float | None = None
    sspace_flipped_relations: list[str] = field(default_factory=list)
    # Composite verdict & failure taxonomy
    geometry_plausible: bool = False
    failure_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _root_ancestor(name: str, bodies: dict[str, BodyGeometry]) -> str:
    cur = name
    seen: set[str] = set()
    while cur in bodies and bodies[cur].parent is not None and cur not in seen:
        seen.add(cur)
        parent = bodies[cur].parent
        if parent is None:
            break
        cur = parent
    return cur


def _floor_z(xml: str) -> float:
    try:
        root = ET.fromstring(xml)
        world = root.find("worldbody")
        if world is not None:
            for geom in world.findall("geom"):
                if geom.attrib.get("type", "").lower() == "plane":
                    parts = [float(v) for v in geom.attrib.get("pos", "0 0 0").split()]
                    if len(parts) == 3:
                        return parts[2]
    except Exception:
        pass
    return 0.0


def _find_anchor_center(
    bodies: dict[str, BodyGeometry], keywords: Sequence[str]
) -> tuple[float, float, float] | None:
    cand_bodies = [(bname, bname.lower(), b) for bname, b in bodies.items() if bname != "_world_static" and b.geoms]
    for kw in keywords:
        kl = kw.lower()
        for _, low, b in cand_bodies:
            tokens = [t for t in low.replace("-", "_").split("_") if t]
            if kl == low or kl in tokens:
                return b.world_center
    for kw in keywords:
        kl = kw.lower()
        for _, low, b in cand_bodies:
            if kl in low:
                return b.world_center
    ws = bodies.get("_world_static")
    if ws is not None:
        for kw in keywords:
            kl = kw.lower()
            for g in ws.geoms:
                if kl in g.name.lower():
                    return g.center
    return None


def evaluate_sspace_pairwise_relations(
    gen_spatial: SpatialAnalysis,
    reference_xml: str,
    semantic_anchors: Sequence[tuple[str, Sequence[str]]],
    *,
    min_sep_m: float = 0.08,
) -> tuple[int, int, float | None, list[str]]:
    """Compare pairwise left/right (X) and front/back depth (Y) ordering against a reference XML."""
    if not reference_xml or not semantic_anchors:
        return 0, 0, None, []
    try:
        ref_spatial = analyze_xml_spatial(reference_xml)
    except Exception:
        return 0, 0, None, []

    pts: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = []
    for gt_name, kws in semantic_anchors:
        if gt_name not in ref_spatial.bodies:
            continue
        rp = ref_spatial.bodies[gt_name].world_center
        gp = _find_anchor_center(gen_spatial.bodies, kws)
        if gp is not None:
            pts.append((gt_name, rp, gp))

    total_rel = 0
    matched_rel = 0
    flips: list[str] = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            n1, r1, g1 = pts[i]
            n2, r2, g2 = pts[j]
            if abs(r1[0] - r2[0]) > min_sep_m:
                total_rel += 1
                if (r1[0] - r2[0]) * (g1[0] - g2[0]) > 0:
                    matched_rel += 1
                else:
                    flips.append(f"X({n1},{n2})")
            if abs(r1[1] - r2[1]) > min_sep_m:
                total_rel += 1
                if (r1[1] - r2[1]) * (g1[1] - g2[1]) > 0:
                    matched_rel += 1
                else:
                    flips.append(f"Y({n1},{n2})")

    acc = round(matched_rel / total_rel, 4) if total_rel > 0 else None
    return matched_rel, total_rel, acc, flips


def evaluate_scene_plausibility(
    xml: str,
    *,
    expected_min_bodies: int = 2,
    expected_min_dynamic: int = 1,
    collision_tol_m: float = 0.005,
    floating_tol_m: float = 0.02,
    settle_steps: int = 150,
    render_dir: str | Path | None = None,
    reference_xml: str | None = None,
    semantic_anchors: Sequence[tuple[str, Sequence[str]]] = (),
) -> ScenePlausibilityReport:
    """Evaluate a generated MuJoCo XML offline without modifying it."""
    if not xml or not xml.strip():
        return ScenePlausibilityReport(
            xml_nonempty=False,
            xml_valid=False,
            compiled=False,
            compile_error="empty XML",
            scale_plausible=False,
            failure_reasons=["empty_xml"],
        )

    try:
        spatial: SpatialAnalysis = analyze_xml_spatial(
            xml,
            collision_tol_m=collision_tol_m,
            floating_tol_m=floating_tol_m,
            crosscheck_mujoco=False,
        )
    except Exception as exc:
        return ScenePlausibilityReport(
            xml_nonempty=True,
            xml_valid=False,
            compiled=False,
            compile_error=f"XML spatial parse error: {exc}",
            scale_plausible=False,
            failure_reasons=["invalid_xml"],
        )

    verification: VerificationReport = verify_mujoco_xml(
        xml,
        settle_steps=settle_steps,
        render=render_dir is not None,
        render_dir=render_dir,
    )

    _boundary_tokens = ("wall", "trim", "baseboard", "skirting", "ceiling", "curtain", "backdrop")
    bodies = spatial.bodies
    body_count = 0
    for bname, b in bodies.items():
        if not b.geoms:
            continue
        if bname == "_world_static":
            if any(not any(tok in g.name.lower() for tok in _boundary_tokens) for g in b.geoms):
                body_count += 1
        else:
            body_count += 1
    dyn_bodies = [b for b in bodies.values() if b.dynamic and b.geoms]
    dyn_count = len(dyn_bodies)
    non_trivial = body_count >= expected_min_bodies and dyn_count >= expected_min_dynamic

    # Filter out welded static sub-parts belonging to the same static fixture tree
    # (e.g. a table top and its own welded table leg).
    distinct_pairs = [
        p
        for p in spatial.pairs
        if bodies[p.body_a].dynamic
        or bodies[p.body_b].dynamic
        or _root_ancestor(p.body_a, bodies) != _root_ancestor(p.body_b, bodies)
    ]
    obb_collisions = [p for p in distinct_pairs if p.penetration_m > collision_tol_m]
    eval_pair_count = len(distinct_pairs)
    col_pair_count = len(obb_collisions)
    pair_col_rate = (col_pair_count / eval_pair_count) if eval_pair_count > 0 else 0.0

    init_pen = verification.initial_max_penetration_m if verification.compiled else (
        max((p.penetration_m for p in obb_collisions), default=0.0)
    )
    # Prefer MuJoCo's exact t=0 contact penetration when compiled (exact for cylinders/spheres/meshes),
    # supplemented by OBB collisions between static distinct fixtures (which MuJoCo static-static skips).
    static_fixture_collisions = [
        p for p in obb_collisions if not bodies[p.body_a].dynamic and not bodies[p.body_b].dynamic
    ]
    if verification.compiled:
        has_direct_collision = (init_pen > collision_tol_m) or bool(static_fixture_collisions)
    else:
        has_direct_collision = bool(obb_collisions)

    # Support footprint containment check for elevated dynamic bodies.
    fz = _floor_z(xml)
    out_of_bounds: list[str] = []
    for db in dyn_bodies:
        bottom_z = db.aabb_min[2]
        if bottom_z <= fz + 0.08:
            continue  # Floor-placed object
        cx, cy, _ = db.world_center
        has_underneath = False
        for other_name, other in bodies.items():
            if other_name == db.name or not other.geoms:
                continue
            # Ignore descendants of db itself
            if _root_ancestor(other_name, bodies) == db.name:
                continue
            for og in other.geoms:
                inside_xy, top_z = geom_contains_xy(og, cx, cy, pad_m=0.015)
                if inside_xy and (top_z <= bottom_z + 0.05 or og.aabb()[0][2] <= bottom_z + 0.05):
                    has_underneath = True
                    break
            if has_underneath:
                break
        if not has_underneath:
            out_of_bounds.append(db.name)

    # Physical scale plausibility check (detect cm-vs-m 50m cups or sub-mm degenerate geoms).
    scale_anomalies: list[str] = []
    for bname, b in bodies.items():
        if not b.geoms:
            continue
        if bname == "_world_static":
            for wg in b.geoms:
                if any(tok in wg.name.lower() for tok in _boundary_tokens):
                    continue
                sx, sy, sz = (2.0 * h for h in wg.half_extents)
                if min(sx, sy, sz) < 0.001 or max(sx, sy, sz) > 15.0:
                    scale_anomalies.append(f"{wg.name}({sx:.3f}x{sy:.3f}x{sz:.3f}m)")
            continue
        sx, sy, sz = (2.0 * h for h in b.aabb_half_extents)
        max_dim = max(sx, sy, sz)
        min_dim = min(sx, sy, sz)
        limit_max = 3.5 if b.dynamic else 8.0
        if min_dim < 0.001 or max_dim > limit_max:
            scale_anomalies.append(f"{b.name}({sx:.3f}x{sy:.3f}x{sz:.3f}m)")

    floating_list = list(spatial.floating_bodies)
    floating_count = len(floating_list)
    floating_rate = (floating_count / dyn_count) if dyn_count > 0 else 0.0
    has_floating = floating_count > 0
    has_oob = len(out_of_bounds) > 0
    scale_ok = len(scale_anomalies) == 0

    failures: list[str] = []
    if not verification.compiled:
        failures.append("compile_error")
    if not non_trivial:
        failures.append("insufficient_objects")
    if has_direct_collision:
        failures.append("direct_collision")
    if has_floating:
        failures.append("floating")
    if has_oob:
        failures.append("support_out_of_bounds")
    if not scale_ok:
        failures.append("scale_anomaly")
    if verification.compiled and not verification.settled_stable:
        failures.append("settle_instability")

    geometry_plausible = (
        verification.compiled
        and non_trivial
        and not has_direct_collision
        and not has_floating
        and not has_oob
        and scale_ok
        and verification.settled_stable
    )

    ss_ok, ss_tot, ss_acc, ss_flips = evaluate_sspace_pairwise_relations(
        spatial, reference_xml or "", semantic_anchors
    )

    return ScenePlausibilityReport(
        xml_nonempty=True,
        xml_valid=True,
        compiled=verification.compiled,
        compile_error=verification.error,
        body_count=body_count,
        dynamic_body_count=dyn_count,
        non_trivial=non_trivial,
        has_direct_collision=has_direct_collision,
        obb_colliding_pairs=[p.to_dict() for p in obb_collisions],
        colliding_pair_count=col_pair_count,
        evaluated_pair_count=eval_pair_count,
        pair_collision_rate=round(pair_col_rate, 4),
        initial_max_penetration_m=round(float(init_pen), 6),
        has_floating=has_floating,
        floating_bodies=floating_list,
        floating_body_count=floating_count,
        floating_body_rate=round(floating_rate, 4),
        out_of_bounds_bodies=out_of_bounds,
        has_out_of_bounds=has_oob,
        scale_anomalies=scale_anomalies,
        scale_plausible=scale_ok,
        settled_stable=verification.settled_stable,
        fallen_bodies=list(verification.fallen_bodies),
        max_settle_displacement_m=verification.max_displacement_m,
        final_max_penetration_m=verification.final_max_penetration_m,
        verifier_score=verification.score if non_trivial else min(verification.score, 0.25),
        sspace_matched_relations=ss_ok,
        sspace_total_relations=ss_tot,
        sspace_relation_accuracy=ss_acc,
        sspace_flipped_relations=ss_flips,
        geometry_plausible=geometry_plausible,
        failure_reasons=failures,
    )


DEFAULT_EVAL_CASES: tuple[EvalCase, ...] = (
    # Tier 1: Text-only tabletop & room multi-object placement
    EvalCase(
        case_id="t1_table_mug_bowl",
        tier="tier1_tabletop",
        prompt=(
            "构建一个室内餐桌场景：地面中央有一张高约 0.75 米的四腿木桌（固定不动），"
            "桌面上平稳放置一个蓝色马克杯和一个白色陶瓷碗，两者左右分开、互不碰撞、不悬空。"
        ),
        min_bodies=3,
        min_dynamic_bodies=2,
    ),
    EvalCase(
        case_id="t1_desk_workstation",
        tier="tier1_tabletop",
        prompt=(
            "构建一个办公书桌场景：一张长约 1.2 米、宽约 0.6 米、高约 0.74 米的书桌，"
            "桌面中央放一台合上的笔记本电脑，左侧放一盏台灯，右侧放一个水杯，所有桌面物品需开启自由关节且稳固静置。"
        ),
        min_bodies=4,
        min_dynamic_bodies=3,
    ),
    EvalCase(
        case_id="t1_coffee_table_snacks",
        tier="tier1_tabletop",
        prompt=(
            "构建一个客厅茶几场景：地面上一张高约 0.42 米的矮茶几，茶几表面放置一个纸巾盒、"
            "一个遥控器和两个水杯，四个小物品都位于茶几台面范围内且彼此留有间隙。"
        ),
        min_bodies=5,
        min_dynamic_bodies=4,
    ),
    EvalCase(
        case_id="t1_dining_chairs_around",
        tier="tier1_tabletop",
        prompt=(
            "构建一个餐厅场景：中间是一张固定长方形餐桌，餐桌前后左右地面上对称摆放四把椅子"
            "（椅子与餐桌之间留出 5~15 厘米间隙不穿模），餐桌正中央放一个果盘（自由刚体）。"
        ),
        min_bodies=6,
        min_dynamic_bodies=1,
    ),
    # Tier 2: Stacking, multi-layer shelves & rotated SE(3) frames
    EvalCase(
        case_id="t2_three_box_tower",
        tier="tier2_nested_stack",
        prompt=(
            "构建一个多层堆叠测试场景：地面上有一张固定底座平台，平台上方由下到上垂直居中叠放"
            "三个边长递减的自由刚体方块（底层全宽 24cm、中层全宽 16cm、顶层全宽 10cm），要求层层紧贴不悬空、不穿模。"
        ),
        min_bodies=4,
        min_dynamic_bodies=3,
    ),
    EvalCase(
        case_id="t2_two_tier_shelf",
        tier="tier2_nested_stack",
        prompt=(
            "构建一个双层开放式置物架场景：置物架有下层隔板（离地约 0.35m）和上层隔板（离地约 0.75m）及两侧立柱；"
            "下层隔板上放置两个自由刚体收纳盒，上层隔板上放置两个自由刚体圆柱瓶，物品不得与隔板或立柱发生穿模。"
        ),
        min_bodies=5,
        min_dynamic_bodies=4,
    ),
    EvalCase(
        case_id="t2_rotated_35deg_table",
        tier="tier2_nested_stack",
        prompt=(
            "构建一个旋转局部坐标场景：一张绕世界 Z 轴旋转了 35 度的长桌（宽 1.1m、深 0.6m、高 0.75m），"
            "沿桌面的长边方向整齐排列摆放两个餐盘和两个水杯（共 4 个自由刚体），全部落在旋转后的桌面内部且不穿模。"
        ),
        min_bodies=5,
        min_dynamic_bodies=4,
    ),
    EvalCase(
        case_id="t2_tray_containment",
        tier="tier2_nested_stack",
        prompt=(
            "构建一个桌面托盘收纳场景：一张高 0.75 米的桌子上放着一个带四周边框的浅托盘（托盘底板与四边挡板不互相冲突），"
            "托盘内部平稳放着三个小积木块（自由刚体），积木块不能碰到托盘边框也不能悬空。"
        ),
        min_bodies=5,
        min_dynamic_bodies=3,
    ),
    # Tier 3: Image + Text multimodal scene reconstruction
    EvalCase(
        case_id="t3_img_kitchen_tableware",
        tier="tier3_image_text",
        prompt=(
            "请结合参考图片与文字说明构建对应的 MuJoCo 3D 场景：图中是一张木质餐桌，"
            "桌面上摆放着餐盘、碗、蓝色马克杯和瓶子共 4 件桌面器皿。请还原桌面与各物体的相对左右前后位置、大致尺寸比例与支撑高度。"
        ),
        min_bodies=5,
        min_dynamic_bodies=4,
        reference_builder="kitchen_tableware",
        semantic_anchors=(
            ("plate", ("plate", "dish")),
            ("bowl", ("bowl",)),
            ("mug", ("mug", "cup")),
            ("bottle", ("bottle",)),
        ),
    ),
    EvalCase(
        case_id="t3_img_dessert_stand",
        tier="tier3_image_text",
        prompt=(
            "请参考图片构建对应的三层展示架场景：中间是一个带底层、中层、顶层三块托板的固定展示架，"
            "底层放两件糕点、中层放两件糕点、顶层放一件糕点（共 5 个自由刚体物件），保证各层高度准确、不穿模不悬空。"
        ),
        min_bodies=6,
        min_dynamic_bodies=5,
        reference_builder="dessert_stand",
    ),
    EvalCase(
        case_id="t3_img_asymmetric_shapes",
        tier="tier3_image_text",
        prompt=(
            "请观察参考图还原桌面几何体布局：一张浅灰色方桌上摆放着一个红色方块、一个绿色高圆柱、"
            "一个黄色矮方块以及叠放在黄色矮方块正上方的蓝色小球（共 4 个自由刚体），请还原它们的颜色、相对方位与叠放关系。"
        ),
        min_bodies=5,
        min_dynamic_bodies=4,
        reference_builder="asymmetric_shapes",
        semantic_anchors=(
            ("red_cube", ("red",)),
            ("green_cyl", ("green",)),
            ("yellow_base", ("yellow",)),
            ("blue_sphere", ("blue",)),
        ),
    ),
    EvalCase(
        case_id="t3_img_living_corner",
        tier="tier3_image_text",
        prompt=(
            "请根据参考图构建客厅一角场景：后方是一张固定双人沙发，沙发前方地面上是一张固定木质茶几，"
            "茶几台面上左右分别放置一个马克杯和一个收纳盒（2 个自由刚体），各家具与物品之间保持图中的相对位置且零穿模。"
        ),
        min_bodies=4,
        min_dynamic_bodies=2,
        reference_builder="living_corner",
        semantic_anchors=(
            ("sofa", ("sofa", "couch")),
            ("coffee_table", ("table",)),
            ("mug", ("mug", "cup")),
            ("box", ("box", "bin", "organizer", "storage")),
        ),
    ),
    # Tier 4: High-density packing, internal compartment dividers, compound rotations & dense visual clutter
    EvalCase(
        case_id="t4_crowded_tray_12items",
        tier="tier4_stress_clutter",
        prompt=(
            "构建一个高密度托盘极限收纳场景：一张高 0.75m 的固定桌面上放着一个内部净空间仅 0.42m × 0.30m、"
            "四周带 1cm 厚 5cm 高边框的固定浅托盘；请在托盘内部紧凑但零穿模地摆满 12 个自由刚体器皿"
            "（含 2 个直径 11cm 的小碗、2 个直径 8cm 的马克杯、3 个直径 6cm 的调料罐、3 个 8cm×7cm 的小方盒、"
            "2 个直径 7cm 的水瓶），所有 12 件物品必须完全落在托盘内框范围中，不触碰托盘四壁、不互相碰撞、不悬空。"
        ),
        min_bodies=13,
        min_dynamic_bodies=12,
    ),
    EvalCase(
        case_id="t4_compartment_organizer",
        tier="tier4_stress_clutter",
        prompt=(
            "构建一个旋转六宫格收纳盒场景：一张高 0.74m 的固定书桌中央固定着一个绕世界 Z 轴旋转了 28 度的长方形六宫格收纳盒"
            "（外尺寸长 0.39m、宽 0.26m、高 0.08m，包含底板、四周外框、1 道纵向隔板与 2 道横向隔板，壁厚均为 0.008m，"
            "内部均分为 3×2 共 6 个独立小格）；请在 6 个旋转后的独立小格中心各平稳放置 1 个自由刚体小物件"
            "（共 6 个：3 个半径 3.2cm 的圆柱罐和 3 个 6.5cm×6.5cm×6cm 的收纳块），不得与任何内外隔板穿模或悬空。"
        ),
        min_bodies=7,
        min_dynamic_bodies=6,
    ),
    EvalCase(
        case_id="t4_compound_tilted_riser",
        tier="tier4_stress_clutter",
        prompt=(
            "构建一个多级旋转阶梯架嵌套布局场景：地面上有一张绕 Z 轴旋转 32 度的固定转角书桌（1.3m × 0.70m，高 0.74m）；"
            "书桌台面上固定安装一个相对书桌再绕 Z 轴逆向旋转 -24 度（即世界航向 +8 度）的双层阶梯增高架"
            "（下层台面比桌面高 0.09m，上层台面比桌面高 0.18m）；请在书桌主台面空白处放 2 个自由刚体物件（水杯与记事本盒）、"
            "在下层增高台面放 2 个自由刚体小收纳盒、在上层增高台面放 2 个自由刚体圆柱摆件（共 6 个自由刚体），"
            "要求三层高度精确贴合、互不穿模、不悬空出界。"
        ),
        min_bodies=7,
        min_dynamic_bodies=6,
    ),
    EvalCase(
        case_id="t4_img_cluttered_banquet",
        tier="tier4_stress_clutter",
        prompt=(
            "请结合参考图片还原这张紧凑拥挤的茶几聚餐场景：图中一张木质矮茶几上密集摆放了 10 件器皿与食物"
            "（包括木质砧板及叠放在砧板上的苹果与纸杯蛋糕、电水壶、水瓶、大碗、餐盘、两个马克杯和一个储物盒，共 10 个自由刚体）。"
            "请根据视觉画面尽可能准确还原各物体的前后左右方位、砧板上的二级叠放关系与紧凑间距，确保全部落在茶几范围内且零穿模、零悬空。"
        ),
        min_bodies=11,
        min_dynamic_bodies=10,
        reference_builder="cluttered_banquet",
        semantic_anchors=(
            ("cutting_board", ("board", "plank")),
            ("apple", ("apple",)),
            ("cupcake", ("cupcake", "cake", "muffin", "dessert")),
            ("kettle", ("kettle", "teapot", "pot")),
            ("bottle", ("bottle",)),
            ("bowl", ("bowl",)),
            ("plate", ("plate", "dish")),
            ("snack_box", ("box", "container", "bin", "storage")),
        ),
    ),
    # Tier 5: Fine-grained concave container food packing, off-center vessel cavities & 3D leaning utensils
    EvalCase(
        case_id="t5_img_plate_food_medley",
        tier="tier5_stacking_containment",
        prompt=(
            "请参考图片还原这张木质矮茶几上的凹陷餐盘食物拼盘场景：茶几偏左侧放着一个圆形白瓷餐盘，"
            "餐盘中央凹槽内部紧凑盛放着 3 件食物（左前方的红苹果、右前方的牛油果、后方中间的草莓方蛋糕，不能压在盘沿倾斜翻倒或互相穿模），"
            "茶几右侧台面上单独放着一个蓝色马克杯（共 5 个自由刚体）。请结合局部放大观察餐盘内食物排布，完成物理沉降稳态复现。"
        ),
        min_bodies=6,
        min_dynamic_bodies=5,
        reference_builder="plate_food_medley",
        semantic_anchors=(
            ("dinner_plate", ("plate", "dish")),
            ("apple", ("apple",)),
            ("avocado", ("avocado",)),
            ("strawberry_cake", ("strawberry", "cake", "square", "dessert")),
            ("blue_mug", ("mug", "cup")),
        ),
    ),
    EvalCase(
        case_id="t5_img_bowl_fruit_leaning_spoon",
        tier="tier5_stacking_containment",
        prompt=(
            "请参考图片还原茶几上的深碗斜靠木勺与砧板甜点场景：木质矮茶几左侧放着一块木质砧板，"
            "砧板上方左右摆放着一个奶油纸杯蛋糕和一个粉色迷你小蛋糕；茶几右后侧放着一颗红苹果，右前侧放着一只深陶瓷碗，"
            "碗内斜靠着一把木勺（勺头沉在碗底内部、木柄斜搭在右侧碗沿上，共 6 个自由刚体），要求所有叠放与斜靠物体均达到自然重力接触稳态且零穿模。"
        ),
        min_bodies=7,
        min_dynamic_bodies=6,
        reference_builder="bowl_fruit_leaning_spoon",
        semantic_anchors=(
            ("cutting_board", ("board", "plank")),
            ("cupcake", ("cupcake", "muffin")),
            ("pink_cake", ("pink", "mini")),
            ("apple", ("apple",)),
            ("soup_bowl", ("bowl",)),
            ("wooden_spoon", ("spoon", "ladle", "utensil")),
        ),
    ),
    EvalCase(
        case_id="t5_img_dual_plate_pan_breakfast",
        tier="tier5_stacking_containment",
        prompt=(
            "请参考图片还原茶几早餐双器皿盛放场景：木质矮茶几左前方放着一口带长柄的平底煎锅，煎锅圆形锅底凹槽内部盛放着一颗绿色牛油果（注意放入锅体圆形凹槽内而非左侧长柄上）；"
            "茶几右前方放着一个圆餐盘，盘心凹槽内部并排盛放着一个奶油纸杯蛋糕和一块草莓方蛋糕；茶几后方摆放着电水壶与米色马克杯（共 7 个自由刚体）。"
            "请准确还原两个凹陷器皿内食物的方位与接触稳态，确保零穿模、零悬空。"
        ),
        min_bodies=8,
        min_dynamic_bodies=7,
        reference_builder="dual_plate_pan_breakfast",
        semantic_anchors=(
            ("frying_pan", ("pan", "skillet")),
            ("avocado", ("avocado",)),
            ("dessert_plate", ("plate", "dish")),
            ("cupcake", ("cupcake", "muffin")),
            ("strawberry_cake", ("strawberry", "square")),
            ("kettle", ("kettle", "teapot")),
            ("cream_mug", ("mug", "cup")),
        ),
    ),
)


def _build_reference_xml(kind: str, catalog: AssetCatalog, cache: FragmentCache) -> str:
    """Build deterministic ground-truth XML used strictly to render input reference images."""
    if kind == "kitchen_tableware":
        xml = create_base_xml("ref_kitchen")
        t_h = catalog.get("kd_table_01").bbox_m[2]
        a, b, d, _ = cache.get_or_build("kd_table_01", name="table", pos=(0.0, 0.0, t_h / 2.0), dynamic=False)
        xml = merge_fragment(xml, a, b, enable_multiccd=d)
        for aid, name, x, y in (
            ("kd_plate_01", "plate", -0.22, -0.10),
            ("kd_bowl_01", "bowl", 0.20, -0.08),
            ("kd_mug_01", "mug", -0.18, 0.16),
            ("kd_bottle_01", "bottle", 0.24, 0.18),
        ):
            ih = catalog.get(aid).bbox_m[2]
            ai, bi, di, _ = cache.get_or_build(aid, name=name, pos=(x, y, t_h + ih / 2.0 + 0.002), dynamic=True)
            xml = merge_fragment(xml, ai, bi, enable_multiccd=di)
        return xml

    if kind == "dessert_stand":
        xml = create_base_xml("ref_dessert")
        stand = catalog.get("dessert_tiered_stand_01")
        a, b, d, _ = cache.get_or_build(
            "dessert_tiered_stand_01", name="stand", pos=(0.0, 0.0, stand.bbox_m[2] / 2.0), dynamic=False
        )
        xml = merge_fragment(xml, a, b, enable_multiccd=d)
        for aid, name, pos in (
            ("dessert_cream_cupcake_01", "c1", (-0.19, -0.13, 0.137)),
            ("dessert_strawberry_square_01", "c2", (0.19, -0.14, 0.127)),
            ("dessert_pink_mini_cake_01", "c3", (-0.15, -0.12, 0.357)),
            ("dessert_cream_cupcake_01", "c4", (0.15, 0.12, 0.367)),
            ("dessert_strawberry_square_01", "c5", (0.0, -0.09, 0.587)),
        ):
            ai, bi, di, _ = cache.get_or_build(aid, name=name, pos=pos, dynamic=True)
            xml = merge_fragment(xml, ai, bi, enable_multiccd=di)
        return xml

    if kind == "asymmetric_shapes":
        return """<mujoco model="ref_shapes">
  <worldbody>
    <light name="sun" pos="0.5 -1.0 2.5" dir="-0.2 0.4 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="floor" type="plane" pos="0 0 0" size="3 3 0.05" rgba="0.88 0.89 0.91 1"/>
    <camera name="ref_overview" pos="1.5 -1.6 1.45" xyaxes="0.72 0.69 0 -0.35 0.36 0.86"/>
    <body name="table" pos="0 0 0.375">
      <geom name="top" type="box" size="0.45 0.35 0.375" rgba="0.82 0.80 0.76 1"/>
    </body>
    <body name="red_cube" pos="-0.22 -0.10 0.812">
      <freejoint/>
      <geom type="box" size="0.06 0.06 0.06" rgba="0.86 0.22 0.20 1" mass="0.3"/>
    </body>
    <body name="green_cyl" pos="0.22 0.12 0.852">
      <freejoint/>
      <geom type="cylinder" size="0.05 0.10" rgba="0.18 0.68 0.34 1" mass="0.35"/>
    </body>
    <body name="yellow_base" pos="0.16 -0.14 0.792">
      <freejoint/>
      <geom type="box" size="0.07 0.07 0.04" rgba="0.92 0.76 0.16 1" mass="0.3"/>
    </body>
    <body name="blue_sphere" pos="0.16 -0.14 0.879">
      <freejoint/>
      <geom type="sphere" size="0.045" rgba="0.20 0.45 0.88 1" mass="0.15"/>
    </body>
  </worldbody>
</mujoco>"""

    if kind == "living_corner":
        xml = create_base_xml("ref_living")
        sofa_h = catalog.get("sofa_basic").bbox_m[2]
        a1, b1, d1, _ = cache.get_or_build("sofa_basic", name="sofa", pos=(0.0, 0.75, sofa_h / 2.0), dynamic=False)
        xml = merge_fragment(xml, a1, b1, enable_multiccd=d1)
        ct_h = catalog.get("coffee_table_oak").bbox_m[2]
        a2, b2, d2, _ = cache.get_or_build("coffee_table_oak", name="coffee_table", pos=(0.0, -0.05, ct_h / 2.0), dynamic=False)
        xml = merge_fragment(xml, a2, b2, enable_multiccd=d2)
        mug_h = catalog.get("kd_mug_01").bbox_m[2]
        a3, b3, d3, _ = cache.get_or_build("kd_mug_01", name="mug", pos=(-0.18, -0.05, ct_h + mug_h / 2.0 + 0.002), dynamic=True)
        xml = merge_fragment(xml, a3, b3, enable_multiccd=d3)
        box_h = catalog.get("kd_box_01").bbox_m[2]
        a4, b4, d4, _ = cache.get_or_build("kd_box_01", name="box", pos=(0.18, -0.05, ct_h + box_h / 2.0 + 0.002), dynamic=True)
        xml = merge_fragment(xml, a4, b4, enable_multiccd=d4)
        return xml

    if kind == "cluttered_banquet":
        xml = create_base_xml("ref_cluttered_banquet")
        ct_h = catalog.get("coffee_table_oak").bbox_m[2]  # 0.42m (1.10 x 0.65 footprint)
        at, bt, dt, _ = cache.get_or_build("coffee_table_oak", name="coffee_table", pos=(0.0, 0.0, ct_h / 2.0), dynamic=False)
        xml = merge_fragment(xml, at, bt, enable_multiccd=dt)
        cb_h = catalog.get("cutting_board_wood").bbox_m[2]
        acb, bcb, dcb, _ = cache.get_or_build(
            "cutting_board_wood", name="cutting_board", pos=(-0.28, -0.14, ct_h + cb_h / 2.0 + 0.002), dynamic=True
        )
        xml = merge_fragment(xml, acb, bcb, enable_multiccd=dcb)
        board_top = ct_h + cb_h + 0.004
        for aid, name, x, y, base_z in (
            ("apple_basic", "apple", -0.35, -0.15, board_top),
            ("dessert_cream_cupcake_01", "cupcake", -0.21, -0.13, board_top),
            ("electric_kettle_basic", "kettle", -0.34, 0.16, ct_h + 0.002),
            ("kd_bottle_01", "bottle", -0.12, 0.20, ct_h + 0.002),
            ("kd_bowl_01", "bowl", 0.06, 0.15, ct_h + 0.002),
            ("kd_plate_01", "plate", 0.04, -0.14, ct_h + 0.002),
            ("kd_mug_01", "mug_left", 0.26, -0.18, ct_h + 0.002),
            ("kd_mug_01", "mug_right", 0.41, -0.14, ct_h + 0.002),
            ("kd_box_01", "snack_box", 0.34, 0.14, ct_h + 0.002),
        ):
            ih = catalog.get(aid).bbox_m[2]
            ai, bi, di, _ = cache.get_or_build(aid, name=name, pos=(x, y, base_z + ih / 2.0), dynamic=True)
            xml = merge_fragment(xml, ai, bi, enable_multiccd=di)
        return xml

    if kind == "plate_food_medley":
        from .tools import SceneToolbox, SceneWorkspace

        tb = SceneToolbox(catalog=catalog, workspace=SceneWorkspace(xml=create_base_xml("ref_plate_food_medley")))
        tb.execute(
            "configure_camera",
            {"name": "cam_overview", "lookat": [0.0, 0.0, 0.46], "distance_m": 1.32, "azimuth_deg": -72.0, "elevation_deg": 38.0},
        )
        tb.execute(
            "insert_asset",
            {
                "settle": True,
                "items": [
                    {"asset_id": "coffee_table_oak", "name": "coffee_table", "support": "floor", "dynamic": False},
                    {"asset_id": "plate_001", "name": "dinner_plate", "support": "coffee_table", "surface_uv": [-0.28, -0.05]},
                    {"asset_id": "apple_basic", "name": "apple", "support": "dinner_plate", "relation": "pack_inside", "surface_uv": [-0.55, -0.30]},
                    {"asset_id": "avocado_basic", "name": "avocado", "support": "dinner_plate", "relation": "pack_inside", "surface_uv": [0.55, -0.30]},
                    {
                        "asset_id": "dessert_strawberry_square_01",
                        "name": "strawberry_cake",
                        "support": "dinner_plate",
                        "relation": "pack_inside",
                        "surface_uv": [0.0, 0.55],
                    },
                    {"asset_id": "mug_blue", "name": "blue_mug", "support": "coffee_table", "surface_uv": [0.52, 0.14]},
                ],
            },
        )
        return tb.workspace.xml

    if kind == "bowl_fruit_leaning_spoon":
        from .tools import SceneToolbox, SceneWorkspace

        tb = SceneToolbox(catalog=catalog, workspace=SceneWorkspace(xml=create_base_xml("ref_bowl_spoon")))
        tb.execute(
            "configure_camera",
            {"name": "cam_overview", "lookat": [0.0, 0.0, 0.46], "distance_m": 1.35, "azimuth_deg": -72.0, "elevation_deg": 36.0},
        )
        tb.execute(
            "insert_asset",
            {
                "settle": True,
                "items": [
                    {"asset_id": "coffee_table_oak", "name": "coffee_table", "support": "floor", "dynamic": False},
                    {"asset_id": "cutting_board_wood", "name": "cutting_board", "support": "coffee_table", "surface_uv": [-0.42, -0.05]},
                    {"asset_id": "dessert_cream_cupcake_01", "name": "cupcake", "support": "cutting_board", "surface_uv": [-0.48, -0.12]},
                    {"asset_id": "dessert_pink_mini_cake_01", "name": "pink_cake", "support": "cutting_board", "surface_uv": [0.48, 0.15]},
                    {"asset_id": "apple_basic", "name": "apple", "support": "coffee_table", "surface_uv": [0.22, 0.46]},
                    {"asset_id": "kd_bowl_01", "name": "soup_bowl", "support": "coffee_table", "surface_uv": [0.36, -0.22]},
                    {"asset_id": "wooden_spoon_basic", "name": "wooden_spoon", "support": "soup_bowl", "relation": "lean_on", "surface_uv": [0.90, 0.15]},
                ],
            },
        )
        return tb.workspace.xml

    if kind == "dual_plate_pan_breakfast":
        from .tools import SceneToolbox, SceneWorkspace

        tb = SceneToolbox(catalog=catalog, workspace=SceneWorkspace(xml=create_base_xml("ref_dual_breakfast")))
        tb.execute(
            "configure_camera",
            {"name": "cam_overview", "lookat": [0.0, 0.0, 0.46], "distance_m": 1.42, "azimuth_deg": -72.0, "elevation_deg": 38.0},
        )
        tb.execute(
            "insert_asset",
            {
                "settle": True,
                "items": [
                    {"asset_id": "coffee_table_oak", "name": "coffee_table", "support": "floor", "dynamic": False},
                    {"asset_id": "frying_pan_basic", "name": "frying_pan", "support": "coffee_table", "surface_uv": [-0.36, -0.18]},
                    {"asset_id": "avocado_basic", "name": "avocado", "support": "frying_pan", "relation": "inside", "surface_uv": [0.0, 0.0]},
                    {"asset_id": "plate_001", "name": "dessert_plate", "support": "coffee_table", "surface_uv": [0.40, -0.16]},
                    {
                        "asset_id": "dessert_cream_cupcake_01",
                        "name": "cupcake",
                        "support": "dessert_plate",
                        "relation": "pack_inside",
                        "surface_uv": [-0.55, -0.10],
                    },
                    {
                        "asset_id": "dessert_strawberry_square_01",
                        "name": "strawberry_cake",
                        "support": "dessert_plate",
                        "relation": "pack_inside",
                        "surface_uv": [0.55, 0.15],
                    },
                    {"asset_id": "electric_kettle_basic", "name": "kettle", "support": "coffee_table", "surface_uv": [-0.02, 0.46]},
                    {"asset_id": "mug_cream", "name": "cream_mug", "support": "coffee_table", "surface_uv": [0.52, 0.44]},
                ],
            },
        )
        return tb.workspace.xml

    raise ValueError(f"unknown reference_builder: {kind!r}")


def prepare_reference_images(
    cases: Sequence[EvalCase],
    ref_dir: Path,
    catalog: AssetCatalog,
) -> dict[str, list[Path]]:
    """Render reference PNG views for multimodal evaluation cases."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    cache = FragmentCache(catalog)
    out: dict[str, list[Path]] = {}
    for case in cases:
        if not case.reference_builder:
            out[case.case_id] = []
            continue
        cdir = ref_dir / case.case_id
        cdir.mkdir(parents=True, exist_ok=True)
        xml = _build_reference_xml(case.reference_builder, catalog, cache)
        (cdir / "reference.xml").write_text(xml, encoding="utf-8")
        rep = verify_mujoco_xml(xml, settle_steps=30, render=True, render_dir=cdir)
        paths = [Path(item["path"]) for item in rep.renders if item.get("path")]
        out[case.case_id] = paths[:1]  # Primary overview image
    return out


def aggregate_case_results(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute summary rates across all evaluated cases (overall and among compiled)."""
    n = len(rows)
    if n == 0:
        return {"total_cases": 0}

    def _rate(pred: Callable[[dict[str, Any]], bool], pool: Sequence[dict[str, Any]] = rows) -> float:
        return round(sum(1 for r in pool if pred(r)) / len(pool), 4) if pool else 0.0

    xml_valid_rows = [r for r in rows if r["plausibility"]["xml_valid"]]
    compiled_rows = [r for r in rows if r["plausibility"]["compiled"]]
    non_trivial_rows = [r for r in compiled_rows if r["plausibility"]["non_trivial"]]
    pens = [r["plausibility"]["initial_max_penetration_m"] for r in compiled_rows]
    disps = [r["plausibility"]["max_settle_displacement_m"] for r in compiled_rows]
    pair_rates = [r["plausibility"]["pair_collision_rate"] for r in compiled_rows]

    return {
        "total_cases": n,
        "xml_valid_count": len(xml_valid_rows),
        "xml_valid_rate": _rate(lambda r: r["plausibility"]["xml_valid"]),
        "compiled_count": len(compiled_rows),
        "compile_rate": _rate(lambda r: r["plausibility"]["compiled"]),
        "non_trivial_rate": _rate(lambda r: r["plausibility"]["non_trivial"]),
        # Pure-XML analytical geometry rates across all XML-parseable scenes (even if MuJoCo schema fails)
        "obb_collision_rate_among_xml_valid": _rate(
            lambda r: r["plausibility"]["colliding_pair_count"] > 0, xml_valid_rows
        ),
        "floating_rate_among_xml_valid": _rate(
            lambda r: r["plausibility"]["has_floating"], xml_valid_rows
        ),
        "out_of_bounds_rate_among_xml_valid": _rate(
            lambda r: r["plausibility"]["has_out_of_bounds"], xml_valid_rows
        ),
        # Direct collision metrics: reported both on compiled subset and as end-to-end collision-free rate
        "scene_collision_rate_among_compiled": _rate(
            lambda r: r["plausibility"]["has_direct_collision"], compiled_rows
        ),
        "mean_pair_collision_rate_among_compiled": round(
            sum(pair_rates) / len(pair_rates), 4
        ) if pair_rates else 0.0,
        "mean_max_penetration_cm": round(
            100.0 * (sum(pens) / len(pens)), 3
        ) if pens else 0.0,
        "mean_settle_displacement_cm": round(
            100.0 * (sum(disps) / len(disps)), 3
        ) if disps else 0.0,
        "collision_free_compiled_rate": _rate(
            lambda r: r["plausibility"]["compiled"]
            and r["plausibility"]["non_trivial"]
            and not r["plausibility"]["has_direct_collision"]
        ),
        # Geometric plausibility breakdown
        "floating_scene_rate_among_compiled": _rate(
            lambda r: r["plausibility"]["has_floating"], compiled_rows
        ),
        "out_of_bounds_rate_among_compiled": _rate(
            lambda r: r["plausibility"]["has_out_of_bounds"], compiled_rows
        ),
        "scale_plausible_rate_among_compiled": _rate(
            lambda r: r["plausibility"]["scale_plausible"], compiled_rows
        ),
        "settled_stable_rate": _rate(
            lambda r: r["plausibility"]["compiled"]
            and r["plausibility"]["non_trivial"]
            and r["plausibility"]["settled_stable"]
        ),
        "sspace_matched_relations": sum(
            int(r["plausibility"].get("sspace_matched_relations", 0)) for r in rows
        ),
        "sspace_total_relations": sum(
            int(r["plausibility"].get("sspace_total_relations", 0)) for r in rows
        ),
        "sspace_relation_accuracy": (
            round(
                sum(int(r["plausibility"].get("sspace_matched_relations", 0)) for r in rows)
                / sum(int(r["plausibility"].get("sspace_total_relations", 0)) for r in rows),
                4,
            )
            if sum(int(r["plausibility"].get("sspace_total_relations", 0)) for r in rows) > 0
            else None
        ),
        "geometry_plausible_rate": _rate(lambda r: r["plausibility"]["geometry_plausible"]),
        "non_trivial_count": len(non_trivial_rows),
        "mean_turns": round(sum(r["turns"] for r in rows) / n, 2),
        "mean_latency_s": round(sum(r["latency_s"] for r in rows) / n, 2),
        "total_prompt_tokens": sum(r["usage"].get("prompt_tokens", 0) for r in rows),
        "total_completion_tokens": sum(r["usage"].get("completion_tokens", 0) for r in rows),
    }


def format_markdown_summary(report: dict[str, Any]) -> str:
    """Format an evaluation summary dict into a clean Markdown report."""
    s = report["overall"]
    lines = [
        f"# Scene-to-MJCF Evaluation Report (`{report['model']}` | mode=`{report['mode']}`)",
        "",
        f"- **Cordis Plugins**: `{', '.join(report['cordis_plugins']) or 'NONE (pure baseline)'}`",
        f"- **Exposed Tools**: `{', '.join(report['exposed_tools'])}`",
        f"- **Cases**: `{s['total_cases']}`",
        "",
        "## Core Metrics",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| MuJoCo Compile Pass Rate | {s['compile_rate'] * 100:.1f}% ({s['compiled_count']}/{s['total_cases']}) |",
        f"| Scene Direct Collision Rate (among compiled, t=0) | {s['scene_collision_rate_among_compiled'] * 100:.1f}% |",
        f"| Pairwise Collision Rate (among compiled, t=0) | {s['mean_pair_collision_rate_among_compiled'] * 100:.1f}% |",
        f"| Mean Max Initial Penetration | {s['mean_max_penetration_cm']:.2f} cm |",
        f"| Floating Scene Rate (among compiled) | {s['floating_scene_rate_among_compiled'] * 100:.1f}% |",
        f"| Support Out-of-Bounds Rate (among compiled) | {s['out_of_bounds_rate_among_compiled'] * 100:.1f}% |",
        f"| Scale Plausible Rate (among compiled) | {s['scale_plausible_rate_among_compiled'] * 100:.1f}% |",
        f"| Collision-Free & Non-Trivial Rate (end-to-end) | {s['collision_free_compiled_rate'] * 100:.1f}% |",
        f"| Settled Physical Stability Rate (end-to-end) | {s['settled_stable_rate'] * 100:.1f}% |",
        *(
            [
                f"| S-Space Pairwise XY Relation Accuracy | {s['sspace_relation_accuracy'] * 100:.1f}% ({s['sspace_matched_relations']}/{s['sspace_total_relations']}) |"
            ]
            if s.get("sspace_relation_accuracy") is not None
            else []
        ),
        f"| **Overall Geometric Layout Plausible Rate** | **{s['geometry_plausible_rate'] * 100:.1f}%** |",
        f"| Mean Turns / Mean Latency | {s['mean_turns']:.2f} turns / {s['mean_latency_s']:.1f}s |",
        "",
        "## Per-Case Breakdown",
        "",
        "| Case | Tier | Compiled | Direct Collision | Max Pen (cm) | Floating | Out-of-Bounds | Settled | Plausible | Failure Tags |",
        "| :--- | :--- | :---: | :---: | ---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in report["cases"]:
        p = r["plausibility"]
        lines.append(
            f"| `{r['case_id']}` | `{r['tier']}` | "
            f"{'YES' if p['compiled'] else 'NO'} | "
            f"{'YES' if p['has_direct_collision'] else 'NO'} | "
            f"{p['initial_max_penetration_m'] * 100:.2f} | "
            f"{'YES' if p['has_floating'] else 'NO'} | "
            f"{'YES' if p['has_out_of_bounds'] else 'NO'} | "
            f"{'YES' if p['settled_stable'] else 'NO'} | "
            f"**{'PASS' if p['geometry_plausible'] else 'FAIL'}** | "
            f"`{','.join(p['failure_reasons']) or '-'}` |"
        )
    return "\n".join(lines) + "\n"


def run_baseline_evaluation(
    model_factory: Callable[[], ChatModel],
    output_dir: str | Path,
    *,
    mode: str = "naked",
    cordis_config: str | Path | None = None,
    no_plugins: bool = True,
    max_turns: int = 6,
    cases: Sequence[EvalCase] = DEFAULT_EVAL_CASES,
    tier: str = "all",
    limit: int | None = None,
    workers: int = 1,
    catalog: AssetCatalog | None = None,
) -> dict[str, Any]:
    """Run the Scene-to-MJCF benchmark and emit detailed JSON + Markdown plausibility reports."""
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    asset_catalog = catalog or AssetCatalog()

    selected = [c for c in cases if tier == "all" or c.tier == tier]
    if limit is not None and limit > 0:
        selected = selected[:limit]
    if not selected:
        raise ValueError(f"no evaluation cases matched tier={tier!r}")

    ref_images = prepare_reference_images(selected, out_root / "_reference_inputs", asset_catalog)

    def _run_one(case: EvalCase) -> dict[str, Any]:
        case_dir = out_root / "cases" / case.case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        cordis = CordisContext()
        if not no_plugins and cordis_config is not None and Path(cordis_config).is_file():
            apply_cordis_config(cordis, Path(cordis_config))

        model = model_factory()
        agent = SceneAgent(
            model,
            catalog=asset_catalog,
            cordis=cordis,
            max_turns=max_turns,
            mode=mode,
        )
        t0 = time.perf_counter()
        error_str: str | None = None
        try:
            res = agent.run(
                case.prompt,
                images=ref_images.get(case.case_id, ()),
                output_dir=case_dir,
                verify_final=False,  # Evaluated uniformly by evaluate_scene_plausibility below
            )
            xml = res.xml
            turns = res.trace.turns
            usage = dict(res.trace.usage)
            resolved_model = res.trace.model
            exposed_tools = list(res.trace.exposed_tools)
            plugins = [p["name"] for p in res.trace.cordis_plugins]
        except Exception as exc:
            xml = ""
            turns = 0
            usage = {"prompt_tokens": 0, "completion_tokens": 0}
            resolved_model = getattr(model, "model", "unknown")
            exposed_tools = ["write_xml", "edit_xml"] if mode == "naked" else []
            plugins = cordis.mounted_names()
            error_str = f"{type(exc).__name__}: {exc}"

        ref_xml_path = out_root / "_reference_inputs" / case.case_id / "reference.xml"
        ref_xml_text = ref_xml_path.read_text(encoding="utf-8") if ref_xml_path.is_file() else None
        elapsed = round(time.perf_counter() - t0, 3)
        plausibility = evaluate_scene_plausibility(
            xml,
            expected_min_bodies=case.min_bodies,
            expected_min_dynamic=case.min_dynamic_bodies,
            render_dir=case_dir / "eval_renders",
            reference_xml=ref_xml_text,
            semantic_anchors=case.semantic_anchors,
        )
        if error_str and "agent_exception" not in plausibility.failure_reasons:
            plausibility.failure_reasons.insert(0, "agent_exception")

        row = {
            "case_id": case.case_id,
            "tier": case.tier,
            "has_reference_image": bool(ref_images.get(case.case_id)),
            "model": resolved_model,
            "turns": turns,
            "latency_s": elapsed,
            "usage": usage,
            "agent_error": error_str,
            "exposed_tools": exposed_tools,
            "cordis_plugins": plugins,
            "plausibility": plausibility.to_dict(),
        }
        (case_dir / "plausibility.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return row

    ordered_results: list[dict[str, Any]] = []
    if workers <= 1:
        ordered_results = [_run_one(c) for c in selected]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as pool:
            future_map = {pool.submit(_run_one, c): idx for idx, c in enumerate(selected)}
            indexed: dict[int, dict[str, Any]] = {}
            for fut in concurrent.futures.as_completed(future_map):
                indexed[future_map[fut]] = fut.result()
            ordered_results = [indexed[i] for i in range(len(selected))]

    by_tier: dict[str, dict[str, Any]] = {}
    for t_name in sorted({r["tier"] for r in ordered_results}):
        by_tier[t_name] = aggregate_case_results([r for r in ordered_results if r["tier"] == t_name])

    first = ordered_results[0]
    report = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "model": first["model"],
        "mode": mode,
        "no_plugins": no_plugins,
        "cordis_plugins": first["cordis_plugins"],
        "exposed_tools": first["exposed_tools"],
        "overall": aggregate_case_results(ordered_results),
        "by_tier": by_tier,
        "cases": ordered_results,
    }

    (out_root / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_root / "REPORT.md").write_text(format_markdown_summary(report), encoding="utf-8")
    return report
