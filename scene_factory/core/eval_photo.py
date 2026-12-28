"""Blind Image-to-3D tabletop benchmark and evaluator-isolated scene acceptance suite.

Enforces strict separation between model inputs and ground-truth annotations:
during blind runs, the VLM receives ONLY the raw input photograph (no `photo_eval_specs`
and no `photo_layouts`). Ground-truth boxes, relations, anchor width targets, and
manipulation lift-separation checks are evaluated strictly post-hoc.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..spatial.geometry import analyze_xml_spatial
from .assets import AssetCatalog
from .photo import (
    assemble_photo,
    bbox_iou_and_center_error,
    project_scene_boxes_2d,
    reconstruct_photo,
    reference_size,
)
from .verifier import is_mujoco_available, verify_mujoco_xml

DEFAULT_SPECS_DIR = Path("docs/photo_eval_specs")


def load_photo_eval_specs(
    specs_dir: str | Path = DEFAULT_SPECS_DIR,
    *,
    case_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    root = Path(specs_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Photo evaluation specs directory not found: {root}")
    wanted = {str(c).strip() for c in case_ids} if case_ids else None
    specs: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        cid = str(data.get("case_id") or path.stem)
        if wanted and cid not in wanted:
            continue
        data["case_id"] = cid
        data["_spec_path"] = str(path.resolve())
        specs.append(data)
    return specs


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return round(ordered[mid], 4)
    return round(0.5 * (ordered[mid - 1] + ordered[mid]), 4)


def _fallback_verify_lift_separation(
    xml: str,
    target_body: str,
    *,
    stationary_bodies: Sequence[str] = (),
    carried_bodies: Sequence[str] = (),
    lift_height_m: float = 0.12,
    steps: int = 120,
) -> dict[str, Any]:
    """Fallback MuJoCo lift-separation simulator matching `verifier.verify_lift_separation`."""
    if not is_mujoco_available():
        return {
            "passed": False,
            "target_body": target_body,
            "lifted_dz_m": 0.0,
            "stationary_displacements_m": {},
            "carried_dz_m": {},
            "failures": ["mujoco_unavailable"],
        }
    import mujoco
    import numpy as np

    try:
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
    except Exception as exc:
        return {
            "passed": False,
            "target_body": target_body,
            "lifted_dz_m": 0.0,
            "stationary_displacements_m": {},
            "carried_dz_m": {},
            "failures": [f"compile_error: {exc}"],
        }

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, target_body)
    if bid <= 0:
        return {
            "passed": False,
            "target_body": target_body,
            "lifted_dz_m": 0.0,
            "stationary_displacements_m": {},
            "carried_dz_m": {},
            "failures": [f"missing_target_body:{target_body}"],
        }
    jnum = int(model.body_jntnum[bid])
    jadr = int(model.body_jntadr[bid]) if jnum > 0 else -1
    if jnum <= 0 or int(model.jnt_type[jadr]) != int(mujoco.mjtJoint.mjJNT_FREE):
        return {
            "passed": False,
            "target_body": target_body,
            "lifted_dz_m": 0.0,
            "stationary_displacements_m": {},
            "carried_dz_m": {},
            "failures": [f"target_not_free_body:{target_body}"],
        }

    # Settle briefly first so initial positions are at rest
    for _ in range(40):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)

    init_pos: dict[int, Any] = {b: data.xpos[b].copy() for b in range(1, int(model.nbody))}
    qadr = int(model.jnt_qposadr[jadr])
    dadr = int(model.jnt_dofadr[jadr])
    q0 = data.qpos[qadr : qadr + 7].copy()
    n_steps = max(20, int(steps))
    dt = float(model.opt.timestep) or 0.002
    vz = float(lift_height_m) / (n_steps * dt)

    for s in range(1, n_steps + 1):
        frac = s / n_steps
        # Kinematic vertical lift of target_body while solver resolves contacts on all other bodies
        data.qpos[qadr] = q0[0]
        data.qpos[qadr + 1] = q0[1]
        data.qpos[qadr + 2] = q0[2] + float(lift_height_m) * frac
        data.qpos[qadr + 3 : qadr + 7] = q0[3:7]
        data.qvel[dadr : dadr + 6] = [0.0, 0.0, vz, 0.0, 0.0, 0.0]
        mujoco.mj_step(model, data)
        data.qpos[qadr] = q0[0]
        data.qpos[qadr + 1] = q0[1]
        data.qpos[qadr + 2] = q0[2] + float(lift_height_m) * frac
        data.qpos[qadr + 3 : qadr + 7] = q0[3:7]
        data.qvel[dadr : dadr + 6] = 0.0
    mujoco.mj_forward(model, data)

    lifted_dz = float(data.xpos[bid][2] - init_pos[bid][2])
    failures: list[str] = []
    if lifted_dz < 0.7 * float(lift_height_m):
        failures.append(f"insufficient_lift:{lifted_dz:.4f}m")

    stat_disp: dict[str, float] = {}
    for sname in stationary_bodies:
        sbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, sname)
        if sbid <= 0:
            failures.append(f"missing_stationary_body:{sname}")
            continue
        disp = float(np.linalg.norm(data.xpos[sbid] - init_pos[sbid]))
        stat_disp[sname] = round(disp, 5)
        if disp >= 0.02:
            failures.append(f"stationary_moved:{sname}:{disp:.4f}m")

    carried_dz: dict[str, float] = {}
    for cname in carried_bodies:
        cbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cname)
        if cbid <= 0:
            failures.append(f"missing_carried_body:{cname}")
            continue
        cdz = float(data.xpos[cbid][2] - init_pos[cbid][2])
        carried_dz[cname] = round(cdz, 5)
        if cdz < 0.5 * float(lift_height_m):
            failures.append(f"carried_not_lifted:{cname}:{cdz:.4f}m")

    return {
        "passed": len(failures) == 0,
        "target_body": target_body,
        "lifted_dz_m": round(lifted_dz, 5),
        "stationary_displacements_m": stat_disp,
        "carried_dz_m": carried_dz,
        "failures": failures,
    }


def run_lift_separation_check(
    xml: str,
    target_body: str,
    *,
    stationary_bodies: Sequence[str] = (),
    carried_bodies: Sequence[str] = (),
    lift_height_m: float = 0.12,
    steps: int = 120,
) -> dict[str, Any]:
    from . import verifier as verifier_mod

    fn = getattr(verifier_mod, "verify_lift_separation", None)
    if callable(fn):
        return fn(
            xml,
            target_body,
            stationary_bodies=stationary_bodies,
            carried_bodies=carried_bodies,
            lift_height_m=lift_height_m,
            steps=steps,
        )
    return _fallback_verify_lift_separation(
        xml,
        target_body,
        stationary_bodies=stationary_bodies,
        carried_bodies=carried_bodies,
        lift_height_m=lift_height_m,
        steps=steps,
    )


def _infer_body_mesh_and_asset(
    xml: str,
    scene_graph: list[dict[str, Any]] | None,
    catalog: AssetCatalog,
) -> dict[str, dict[str, Any]]:
    """Determine for each top-level body whether it uses a detailed mesh or a coarse proxy."""
    import xml.etree.ElementTree as ET

    graph_by_name = {str(row.get("name", "")): row for row in (scene_graph or ())}
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    known_ids = {a.asset_id for a in catalog.list_all()}
    out: dict[str, dict[str, Any]] = {}
    if world is None:
        return out
    for body in world.findall("body"):
        bname = body.attrib.get("name", "")
        if not bname:
            continue
        geoms = list(body.iter("geom"))
        has_mesh_geom = any(
            (g.attrib.get("type", "").lower() == "mesh" or bool(g.attrib.get("mesh")))
            for g in geoms
        )
        grow = graph_by_name.get(bname, {})
        aid = grow.get("asset_id")
        if not aid and isinstance(grow.get("asset"), (list, tuple)) and grow["asset"]:
            aid = grow["asset"][0]
        if not aid and has_mesh_geom:
            for g in geoms:
                mref = g.attrib.get("mesh", "")
                for cand in known_ids:
                    if f"_{cand}_" in mref or mref.startswith(f"{bname}_{cand}"):
                        aid = cand
                        break
                if aid:
                    break
        cat = ""
        if aid and not str(aid).startswith("shape:"):
            try:
                cat = catalog.get(str(aid)).category
            except KeyError:
                cat = ""
        is_proxy = (not has_mesh_geom) or bool(aid and str(aid).startswith("shape:"))
        out[bname] = {
            "asset_id": aid,
            "category": cat,
            "has_mesh_geom": has_mesh_geom,
            "is_proxy": is_proxy,
            "declared_support": grow.get("support"),
        }
    return out


def _singular_word(tok: str) -> str:
    if len(tok) < 4 or not tok.isalpha():
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ves") and len(tok) > 4:
        stem = tok[:-3]
        if stem.endswith("kni") or stem.endswith("hal") or stem.endswith("loa") or stem.endswith("lea"):
            return (stem + "fe") if stem.endswith("kni") else (stem + "f")
    if tok.endswith(("oes", "shes", "ches", "xes", "sses")):
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def _tokenize_name(name: str) -> tuple[list[str], list[str]]:
    """Return `(alpha_singular_tokens, digit_tokens)` split from an identifier."""
    import re

    parts = [p for p in re.split(r"[^a-z0-9]+", name.lower()) if p]
    alpha: list[str] = []
    digits: list[str] = []
    for part in parts:
        for sub in re.findall(r"[a-z]+|\d+", part):
            if sub.isdigit():
                digits.append(sub)
            else:
                alpha.append(_singular_word(sub))
    return alpha, digits


def _max_weight_bipartite_match(
    n_left: int,
    n_right: int,
    edges: Sequence[tuple[float, int, int]],
) -> dict[int, int]:
    """Exact maximum-weight bipartite matching via SPFA min-cost augmenting paths."""
    # Graph nodes: 0 = source, 1..n_left = left, n_left+1..n_left+n_right = right, sink = last
    sink = n_left + n_right + 1
    total_nodes = sink + 1
    # Adjacency list entries: [to, rev_idx, cap, cost]
    adj: list[list[list[Any]]] = [[] for _ in range(total_nodes)]

    def add_edge(u: int, v: int, cap: int, cost: float) -> None:
        adj[u].append([v, len(adj[v]), cap, cost])
        adj[v].append([u, len(adj[u]) - 1, 0, -cost])

    for i in range(n_left):
        add_edge(0, 1 + i, 1, 0.0)
        # Allow leaving left node unmatched at zero gain
        add_edge(1 + i, sink, 1, 0.0)
    for j in range(n_right):
        add_edge(1 + n_left + j, sink, 1, 0.0)
    for weight, i, j in edges:
        if weight > 0.0:
            add_edge(1 + i, 1 + n_left + j, 1, -float(weight))

    INF = 1e18
    for _ in range(n_left):
        dist = [INF] * total_nodes
        parent_node = [-1] * total_nodes
        parent_edge = [-1] * total_nodes
        in_queue = [False] * total_nodes
        dist[0] = 0.0
        queue = [0]
        in_queue[0] = True
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            in_queue[u] = False
            du = dist[u]
            for e_idx, (v, _, cap, cost) in enumerate(adj[u]):
                if cap > 0 and du + cost < dist[v] - 1e-12:
                    dist[v] = du + cost
                    parent_node[v] = u
                    parent_edge[v] = e_idx
                    if not in_queue[v]:
                        queue.append(v)
                        in_queue[v] = True
        if dist[sink] >= -1e-9 or parent_node[sink] == -1:
            break
        cur = sink
        while cur != 0:
            pu = parent_node[cur]
            pe = parent_edge[cur]
            fwd = adj[pu][pe]
            rev = adj[cur][fwd[1]]
            fwd[2] -= 1
            rev[2] += 1
            cur = pu

    matched: dict[int, int] = {}
    for i in range(n_left):
        u = 1 + i
        for v, _, cap, cost in adj[u]:
            if cap == 0 and cost < -1e-9 and (1 + n_left) <= v < sink:
                matched[i] = v - (1 + n_left)
                break
    return matched


def _check_support_chain(
    support_pairs: Sequence[Sequence[str]],
    subject: str,
    targets: set[str],
    *,
    max_hops: int = 3,
) -> tuple[bool, bool, list[str]]:
    """Check 1-hop direct support and up to `max_hops` directed support chain (`child -> parent`)."""
    adj: dict[str, set[str]] = {}
    for pair in support_pairs:
        if len(pair) >= 2:
            adj.setdefault(str(pair[0]), set()).add(str(pair[1]))
    direct = bool(adj.get(subject, set()) & targets)
    if direct:
        hit = sorted(adj.get(subject, set()) & targets)[0]
        return True, True, [subject, hit]

    # Shortest directed support chain up to `max_hops` (e.g. food -> napkin -> plate)
    frontier: list[tuple[str, list[str]]] = [(subject, [subject])]
    visited = {subject}
    head = 0
    while head < len(frontier):
        cur, path = frontier[head]
        head += 1
        hops_used = len(path) - 1
        if hops_used >= max_hops:
            continue
        for nxt in sorted(adj.get(cur, set())):
            if nxt in targets:
                return False, True, [*path, nxt]
            if nxt not in visited:
                visited.add(nxt)
                frontier.append((nxt, [*path, nxt]))
    return False, False, []


def _match_objects(
    spec_objects: Sequence[Mapping[str, Any]],
    proj_boxes: Mapping[str, Mapping[str, Any]],
    body_meta: Mapping[str, Mapping[str, Any]],
    *,
    aspect: float,
) -> tuple[dict[str, str], list[str]]:
    """Maximum-weight bipartite matching between spec roles and predicted foreground bodies."""
    vessel_nouns = {
        "plate",
        "saucer",
        "dish",
        "coaster",
        "underplate",
        "bowl",
        "ramekin",
        "casserole",
        "mug",
        "cup",
        "spoon",
        "teaspoon",
        "ladle",
        "knife",
        "fork",
        "tray",
        "platter",
        "board",
        "holder",
        "stand",
        "rack",
        "caddy",
    }
    napkin_nouns = {"napkin", "serviette", "cloth", "linen", "tissue"}
    liquid_nouns = {
        "coffee",
        "latte",
        "espresso",
        "cappuccino",
        "americano",
        "tea",
        "drink",
        "beverage",
        "liquid",
        "foam",
        "crema",
        "milk",
        "water",
    }
    solid_food_nouns = {
        "scoop",
        "crumble",
        "cobbler",
        "berry",
        "physalis",
        "fruit",
        "garnish",
        "sandwich",
        "sub",
        "baguette",
        "bun",
        "bread",
        "roll",
        "toast",
        "sourdough",
        "slice",
        "food",
        "bacon",
        "ham",
        "meat",
        "pork",
        "sausage",
        "egg",
        "yolk",
        "omelet",
        "omelette",
        "tomato",
        "hashbrown",
        "potato",
        "patty",
        "fritter",
        "rosti",
        "pastry",
        "cake",
        "tart",
        "cupcake",
        "icecream",
        "vanilla",
        "gelato",
        "sauce",
        "relish",
        "dip",
        "mayonnaise",
        "mayo",
        "aioli",
        "butter",
        "jam",
        "ketchup",
        "salsa",
        "pesto",
        "dressing",
        "condiment",
        "filling",
        "topping",
        "syrup",
        "honey",
        "cream",
    }
    non_vessel_nouns = solid_food_nouns | liquid_nouns | napkin_nouns | {"magazine", "booklet"}
    trailing_modifiers = {
        "left",
        "right",
        "top",
        "upper",
        "mid",
        "middle",
        "bot",
        "bottom",
        "base",
        "lower",
        "cream",
        "green",
        "red",
        "blue",
        "white",
        "black",
        "small",
        "big",
        "large",
    }
    top_mods = {"top", "upper", "lid", "cap", "crown"}
    bot_mods = {"bottom", "bot", "base", "lower", "under"}
    left_mods = {"left"}
    right_mods = {"right"}
    food_groups: dict[str, set[str]] = {
        "bakery": {"bread", "bun", "roll", "baguette", "toast", "sourdough", "croissant", "brioche", "sub"},
        "meat": {"bacon", "ham", "pork", "meat", "sausage"},
        "egg": {"egg", "yolk", "omelet", "omelette", "poached"},
        "potato": {"hashbrown", "hash", "potato", "patty", "fritter", "rosti"},
        "tomato": {"tomato"},
        "icecream": {"icecream", "scoop", "vanilla", "gelato"},
        "dessert": {"crumble", "cobbler", "tart", "cake", "pastry"},
        "fruit": {"fruit", "berry", "physalis", "cherry", "garnish"},
    }

    def _food_group_of(tokens: set[str]) -> set[str]:
        return {g for g, words in food_groups.items() if tokens & words}

    fg_bodies = [
        bname
        for bname, pinfo in proj_boxes.items()
        if not pinfo.get("is_background_support", False)
    ]

    # Pre-parse foreground body descriptors once
    parsed_bodies: dict[str, dict[str, Any]] = {}
    for bname in fg_bodies:
        bl = bname.lower()
        alpha_toks, digit_toks = _tokenize_name(bl)
        tok_set = set(alpha_toks)
        head_noun = alpha_toks[-1] if alpha_toks else ""
        if head_noun in trailing_modifiers and len(alpha_toks) >= 2:
            head_noun = alpha_toks[-2]
        meta = body_meta.get(bname, {})
        aid = str(meta.get("asset_id") or "").lower()
        bcat = str(meta.get("category") or "").lower()
        is_knife = ("knife" in tok_set) or bcat == "kitchen_knife" or ("knife" in aid)
        is_fork = ("fork" in tok_set) and not is_knife
        is_spoon = bool(tok_set & {"spoon", "teaspoon", "ladle"}) or bcat == "wooden_spoon" or ("spoon" in aid)
        is_napkin = (head_noun in napkin_nouns) or bcat == "tissue"
        is_vessel = (
            head_noun in vessel_nouns
            or bcat
            in {
                "plate",
                "dish",
                "bowl",
                "mug",
                "cup",
                "kitchen_knife",
                "knife",
                "wooden_spoon",
                "spoon",
            }
            or is_knife
            or is_fork
            or is_spoon
        )
        is_non_vessel = head_noun in non_vessel_nouns and not is_vessel
        parsed_bodies[bname] = {
            "bl": bl,
            "alpha_toks": alpha_toks,
            "digit_toks": digit_toks,
            "tok_set": tok_set,
            "head_noun": head_noun,
            "aid": aid,
            "bcat": bcat,
            "is_knife": is_knife,
            "is_fork": is_fork,
            "is_spoon": is_spoon,
            "is_napkin": is_napkin,
            "is_vessel": is_vessel,
            "is_non_vessel": is_non_vessel,
            "has_top": bool(tok_set & top_mods) and not bool(tok_set & bot_mods),
            "has_bot": bool(tok_set & bot_mods) and not bool(tok_set & top_mods),
            "has_left": bool(tok_set & left_mods) and not bool(tok_set & right_mods),
            "has_right": bool(tok_set & right_mods) and not bool(tok_set & left_mods),
            "food_groups": _food_group_of(tok_set),
        }

    edges: list[tuple[float, int, int]] = []
    for i, sobj in enumerate(spec_objects):
        role_id = str(sobj["role_id"])
        aliases = [str(a).lower() for a in sobj.get("aliases", [role_id])]
        alias_parsed = [_tokenize_name(a) for a in [role_id.lower(), *aliases]]
        alias_tok_sets = [set(a_toks) for a_toks, _ in alias_parsed if a_toks]
        all_role_toks = set().union(*alias_tok_sets) if alias_tok_sets else set()
        role_has_top = bool(all_role_toks & top_mods) and not bool(all_role_toks & bot_mods)
        role_has_bot = bool(all_role_toks & bot_mods) and not bool(all_role_toks & top_mods)
        role_has_left = bool(all_role_toks & left_mods) and not bool(all_role_toks & right_mods)
        role_has_right = bool(all_role_toks & right_mods) and not bool(all_role_toks & left_mods)
        role_food_groups = _food_group_of(all_role_toks)

        want_cat = str(sobj.get("category", "")).lower()
        ref_box = sobj["bbox_norm"]
        for j, bname in enumerate(fg_bodies):
            pb = parsed_bodies[bname]
            bl = pb["bl"]
            tok_set = pb["tok_set"]
            head_noun = pb["head_noun"]
            aid = pb["aid"]
            bcat = pb["bcat"]

            # 1. Hard category incompatibility guards
            if want_cat == "knife" and (pb["is_fork"] or pb["is_spoon"]):
                continue
            if want_cat == "fork" and (pb["is_knife"] or pb["is_spoon"]):
                continue
            if want_cat == "spoon" and (pb["is_knife"] or pb["is_fork"]):
                continue
            if pb["is_napkin"] and want_cat != "napkin":
                continue
            if (
                want_cat == "napkin"
                and not pb["is_napkin"]
                and not bool(tok_set & {"napkin", "serviette", "cloth", "linen", "tissue", "mat", "wrap", "liner", "pad"})
            ):
                continue
            if want_cat in {"food", "liquid"} and pb["is_vessel"]:
                continue
            if (
                want_cat in {"plate", "saucer", "bowl", "mug", "spoon", "knife", "fork", "tray", "holder"}
                and pb["is_non_vessel"]
            ):
                continue
            if want_cat in {"plate", "saucer"} and (
                head_noun in {"mug", "cup"} or bcat in {"mug", "cup"}
            ) and not bool(tok_set & {"saucer", "plate", "underplate", "coaster"}):
                continue
            if want_cat == "mug" and (
                head_noun in {"plate", "saucer", "coaster"} or bcat in {"plate", "dish"}
            ):
                continue
            if want_cat == "liquid" and head_noun in solid_food_nouns:
                continue
            if want_cat == "food" and head_noun in liquid_nouns:
                continue

            iou_v, cerr_v = bbox_iou_and_center_error(
                proj_boxes[bname]["bbox_norm"], ref_box, aspect=aspect
            )

            # 2. Lexical / semantic affinity (with digit-index desensitization across distant positions)
            sem = 0.0
            exact_str = bl == role_id.lower() or bl in aliases
            exact_alpha_set = bool(tok_set) and any(tok_set == aset for aset in alias_tok_sets)
            if exact_str and (not pb["digit_toks"] or cerr_v <= 0.22):
                sem = 0.65
            elif exact_alpha_set and (not pb["digit_toks"] or cerr_v <= 0.22):
                sem = 0.62
            elif head_noun and any(aset == {head_noun} for aset in alias_tok_sets):
                sem = 0.50
            elif any(len(aset) >= 2 and aset <= tok_set for aset in alias_tok_sets):
                sem = 0.56
            elif any(len(aset) == 1 and aset <= tok_set for aset in alias_tok_sets):
                sem = 0.45
            elif any(al in bl or bl in al for al in aliases if len(al) >= 4):
                sem = 0.40
            elif want_cat and (want_cat == head_noun or want_cat in aid or want_cat == bcat):
                sem = 0.34
            elif want_cat in {"plate", "saucer"} and (
                "plate" in aid or "dish" in bcat or head_noun in {"plate", "saucer", "dish"}
            ):
                sem = 0.32
            elif want_cat == "mug" and ("mug" in aid or head_noun in {"mug", "cup"}):
                sem = 0.32
            elif want_cat == "bowl" and (
                bool(tok_set & {"sauce", "dip", "butter", "jam", "avocado", "relish"})
                and head_noun in {"cup", "bowl", "ramekin", "dish"}
            ):
                sem = 0.34

            # 3. Positional polarity (`top` vs `bottom/base`, `left` vs `right`) & food-group specificity
            if (role_has_top and pb["has_bot"]) or (role_has_bot and pb["has_top"]):
                sem -= 0.35
            elif (role_has_top and pb["has_top"]) or (role_has_bot and pb["has_bot"]):
                if want_cat == "food" and (pb["food_groups"] & role_food_groups):
                    sem = max(sem, 0.56)
                else:
                    sem += 0.08

            if (role_has_left and pb["has_right"]) or (role_has_right and pb["has_left"]):
                sem -= 0.35
            elif (role_has_left and pb["has_left"]) or (role_has_right and pb["has_right"]):
                sem += 0.08

            if (
                want_cat == "food"
                and pb["food_groups"]
                and role_food_groups
                and not (pb["food_groups"] & role_food_groups)
                and sem < 0.50
            ):
                sem -= 0.18

            spatial = 0.45 * iou_v + 0.32 * max(0.0, 1.0 - cerr_v / 0.32)
            total = sem + spatial
            if total >= 0.24:
                edges.append((total, i, j))

    assignment = _max_weight_bipartite_match(len(spec_objects), len(fg_bodies), edges)
    matched_role_to_body: dict[str, str] = {}
    used_bodies: set[str] = set()
    for i, j in assignment.items():
        role_id = str(spec_objects[i]["role_id"])
        bname = fg_bodies[j]
        matched_role_to_body[role_id] = bname
        used_bodies.add(bname)
    extras = sorted(b for b in fg_bodies if b not in used_bodies)
    return matched_role_to_body, extras


def evaluate_photo_reconstruction(
    scene_dir_or_xml: str | Path,
    spec: Mapping[str, Any],
    *,
    image_path: str | Path | None = None,
    catalog: AssetCatalog | None = None,
) -> dict[str, Any]:
    """Read-only offline evaluation of a reconstructed 3D photo scene against an isolated spec."""
    cat = catalog or AssetCatalog()
    target_path = Path(scene_dir_or_xml)
    scene_dir: Path | None = None
    scene_graph: list[dict[str, Any]] | None = None
    saved_quality: dict[str, Any] | None = None

    if target_path.is_dir():
        scene_dir = target_path
        xml_file = scene_dir / "scene.xml"
        if not xml_file.is_file():
            return {
                "case_id": spec.get("case_id", ""),
                "compiled": False,
                "overall_passed": False,
                "error": f"scene.xml missing in {scene_dir}",
            }
        xml = xml_file.read_text(encoding="utf-8")
        if (scene_dir / "scene_graph.json").is_file():
            scene_graph = json.loads((scene_dir / "scene_graph.json").read_text(encoding="utf-8"))
        if (scene_dir / "quality.json").is_file():
            saved_quality = json.loads((scene_dir / "quality.json").read_text(encoding="utf-8"))
    elif target_path.is_file():
        scene_dir = target_path.parent
        xml = target_path.read_text(encoding="utf-8")
    else:
        xml = str(scene_dir_or_xml)

    img_w, img_h = 720, 540
    if image_path and Path(image_path).is_file():
        sz = reference_size([Path(image_path)])
        if sz:
            img_w, img_h = sz["width"], sz["height"]
    elif isinstance(spec.get("image_size"), (list, tuple)) and len(spec["image_size"]) == 2:
        raw_w, raw_h = int(spec["image_size"][0]), int(spec["image_size"][1])
        ratio = 720.0 / max(raw_w, raw_h)
        img_w, img_h = max(1, round(raw_w * ratio)), max(1, round(raw_h * ratio))
    aspect = img_w / max(1, img_h)

    ver = verify_mujoco_xml(xml, settle_steps=300, render=False)
    if not ver.compiled:
        return {
            "case_id": spec.get("case_id", ""),
            "compiled": False,
            "overall_passed": False,
            "error": ver.error,
            "physics": ver.to_dict(include_base64=False),
        }

    sp = analyze_xml_spatial(xml)
    # Choose primary camera (`cam_overview` for photo.py, fallback `cam_front` for legacy agent scenes)
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml)
    cam_names = [c.attrib.get("name", "") for c in root.findall("worldbody/camera")]
    primary_cam = (
        "cam_overview"
        if "cam_overview" in cam_names
        else (cam_names[0] if cam_names else "cam_overview")
    )
    proj_boxes = project_scene_boxes_2d(xml, img_w, img_h, camera_name=primary_cam)
    body_meta = _infer_body_mesh_and_asset(xml, scene_graph, cat)

    spec_objs = list(spec.get("objects", []))
    role_to_body, extra_bodies = _match_objects(spec_objs, proj_boxes, body_meta, aspect=aspect)

    # 1. Completeness & Main-Object Proxy Audit
    key_objs = [o for o in spec_objs if o.get("key_instance", False)]
    matched_keys = [o["role_id"] for o in key_objs if o["role_id"] in role_to_body]
    missing_keys = [o["role_id"] for o in key_objs if o["role_id"] not in role_to_body]
    missing_all = [o["role_id"] for o in spec_objs if o["role_id"] not in role_to_body]
    fg_count = sum(1 for v in proj_boxes.values() if not v.get("is_background_support", False))

    key_recall = round(len(matched_keys) / len(key_objs), 4) if key_objs else 1.0
    overall_recall = round(len(role_to_body) / len(spec_objs), 4) if spec_objs else 1.0
    precision = round(len(role_to_body) / max(1, fg_count), 4) if fg_count > 0 else 0.0

    proxy_all = sorted(
        b
        for b, m in body_meta.items()
        if m.get("is_proxy") and not proj_boxes.get(b, {}).get("is_background_support", False)
    )
    proxy_main_roles: list[dict[str, str]] = []
    for sobj in spec_objs:
        rid = sobj["role_id"]
        if not sobj.get("is_main_vessel_or_utensil", False):
            continue
        bname = role_to_body.get(rid)
        if bname and body_meta.get(bname, {}).get("is_proxy", True):
            proxy_main_roles.append(
                {"role_id": rid, "body": bname, "asset_id": str(body_meta[bname].get("asset_id"))}
            )

    completeness = {
        "key_total": len(key_objs),
        "key_matched": len(matched_keys),
        "key_recall": key_recall,
        "visible_total": len(spec_objs),
        "visible_matched": len(role_to_body),
        "overall_recall": overall_recall,
        "predicted_foreground_count": fg_count,
        "precision": precision,
        "missing_key_objects": missing_keys,
        "missing_objects": missing_all,
        "extra_or_duplicate_bodies": extra_bodies,
        "role_to_body": role_to_body,
        "proxy_objects": proxy_all,
        "proxy_main_objects": proxy_main_roles,
        "proxy_main_object_count": len(proxy_main_roles),
        "passed": (key_recall >= 1.0 and overall_recall >= 0.90 and len(proxy_main_roles) == 0),
    }

    # 2. Composition & Reprojection Metrics (missing objects count as 0.0 IoU / 1.0 diag error)
    all_ious: list[float] = []
    key_center_errs: list[float] = []
    per_role_boxes: dict[str, dict[str, Any]] = {}
    unexpected_clipped: list[str] = []
    for sobj in spec_objs:
        rid = sobj["role_id"]
        rbox = sobj["bbox_norm"]
        bname = role_to_body.get(rid)
        if bname and bname in proj_boxes:
            pbox = proj_boxes[bname]["bbox_norm"]
            iou_v, cerr_v = bbox_iou_and_center_error(pbox, rbox, aspect=aspect)
            clipped = bool(proj_boxes[bname].get("clipped", False))
            if sobj.get("must_not_clip", False) and clipped:
                unexpected_clipped.append(bname)
            per_role_boxes[rid] = {
                "body": bname,
                "projected_bbox_norm": pbox,
                "reference_bbox_norm": rbox,
                "iou": iou_v,
                "center_error_diag_ratio": cerr_v,
                "clipped": clipped,
            }
        else:
            iou_v, cerr_v = 0.0, 1.0
            per_role_boxes[rid] = {
                "body": None,
                "projected_bbox_norm": None,
                "reference_bbox_norm": rbox,
                "iou": 0.0,
                "center_error_diag_ratio": 1.0,
                "clipped": False,
            }
        all_ious.append(iou_v)
        if sobj.get("key_instance", False):
            key_center_errs.append(cerr_v)

    anchor_spec = spec.get("anchor") or {}
    anchor_role = str(anchor_spec.get("role_id", ""))
    anchor_body = role_to_body.get(anchor_role)
    anchor_proj_w = (
        proj_boxes[anchor_body]["width_ratio"]
        if anchor_body and anchor_body in proj_boxes
        else None
    )
    anchor_target_w = float(anchor_spec.get("target_width_ratio", 0.5))
    anchor_max_err = float(anchor_spec.get("max_width_error", 0.08))
    anchor_w_err = (
        round(abs(anchor_proj_w - anchor_target_w), 4) if anchor_proj_w is not None else 1.0
    )

    med_key_cerr = _median(key_center_errs)
    med_iou = _median(all_ious)
    composition = {
        "primary_camera": primary_cam,
        "key_center_error_diag_median": med_key_cerr,
        "visible_iou_median": med_iou,
        "anchor_role": anchor_role,
        "anchor_body": anchor_body,
        "anchor_projected_width_ratio": anchor_proj_w,
        "anchor_target_width_ratio": anchor_target_w,
        "anchor_width_ratio_error": anchor_w_err,
        "anchor_width_within_target": anchor_w_err <= anchor_max_err,
        "unexpected_clipped_bodies": sorted(set(unexpected_clipped)),
        "per_object": per_role_boxes,
        "passed": bool(
            med_key_cerr is not None
            and med_key_cerr <= 0.12
            and anchor_w_err <= anchor_max_err
            and not unexpected_clipped
        ),
    }

    # 3. Confirmed Physical Support / Containment Relations (direct or <=3-hop support chain)
    contact_set = {tuple(sorted(p)) for p in ver.contact_pairs}
    bg_names = {"floor", "world"} | {
        b for b, p in proj_boxes.items() if p.get("is_background_support", False)
    }
    rel_details: list[dict[str, Any]] = []
    rel_passed = 0
    rel_specs = list(spec.get("confirmed_relations", []))
    for rspec in rel_specs:
        subj_role = str(rspec["subject"])
        rel_kind = str(rspec["relation"])
        tgt_expr = str(rspec["target"])
        subj_body = role_to_body.get(subj_role)
        if not subj_body:
            rel_details.append(
                {"relation": dict(rspec), "passed": False, "reason": "missing_subject"}
            )
            continue

        cand_targets: set[str] = set()
        for alt in tgt_expr.split("|"):
            alt = alt.strip()
            if alt == "table_or_floor":
                cand_targets |= bg_names
            elif alt in role_to_body:
                cand_targets.add(role_to_body[alt])

        if not cand_targets:
            rel_details.append(
                {"relation": dict(rspec), "passed": False, "reason": "missing_target"}
            )
            continue

        direct_sup, transitive_sup, sup_chain = _check_support_chain(
            ver.support_pairs, subj_body, cand_targets, max_hops=3
        )
        in_contact = any(tuple(sorted((subj_body, tb))) in contact_set for tb in cand_targets)
        spatial_inside = False
        if rel_kind == "inside" and subj_body in sp.bodies:
            sb = sp.bodies[subj_body]
            for tb in cand_targets:
                if tb in sp.bodies:
                    tinfo = sp.bodies[tb]
                    tr = 0.55 * max(
                        tinfo.aabb_max[0] - tinfo.aabb_min[0],
                        tinfo.aabb_max[1] - tinfo.aabb_min[1],
                    )
                    dxy = math.hypot(
                        sb.world_center[0] - tinfo.world_center[0],
                        sb.world_center[1] - tinfo.world_center[1],
                    )
                    if dxy <= tr and sb.aabb_min[2] >= tinfo.aabb_min[2] - 0.015:
                        spatial_inside = True
        if rel_kind == "inside":
            ok_rel = direct_sup or (spatial_inside and (in_contact or transitive_sup))
        else:
            ok_rel = direct_sup or transitive_sup
        if ok_rel:
            rel_passed += 1
        rel_details.append(
            {
                "relation": dict(rspec),
                "subject_body": subj_body,
                "candidate_targets": sorted(cand_targets),
                "direct_support": direct_sup,
                "transitive_support": transitive_sup,
                "support_chain": sup_chain,
                "spatial_inside": spatial_inside,
                "passed": ok_rel,
            }
        )

    rel_acc = round(rel_passed / len(rel_specs), 4) if rel_specs else 1.0
    relations = {
        "confirmed_total": len(rel_specs),
        "confirmed_passed": rel_passed,
        "relation_accuracy": rel_acc,
        "details": rel_details,
        "unconfirmable_whitelist": list(spec.get("unconfirmable_whitelist", [])),
        "passed": rel_acc >= 0.90,
    }

    # 4. Physics Review V2, Dynamic Movability Coverage & Lift-Separation Checks
    free_set = set(ver.free_body_names)
    req_mov_objs = [
        o for o in spec_objs if o.get("required_movable", False) and o.get("key_instance", False)
    ]
    mov_hit = sum(1 for o in req_mov_objs if role_to_body.get(o["role_id"]) in free_set)
    mov_cov = round(mov_hit / len(req_mov_objs), 4) if req_mov_objs else 1.0

    lift_specs = list(spec.get("lift_checks", []))
    lift_results: list[dict[str, Any]] = []
    lift_ok_count = 0
    for lchk in lift_specs:
        t_role = str(lchk["target"])
        t_body = role_to_body.get(t_role)
        if not t_body:
            lift_results.append(
                {"name": lchk["name"], "passed": False, "failures": [f"unmatched_target:{t_role}"]}
            )
            continue
        stat_bodies = [role_to_body[r] for r in lchk.get("stationary", []) if r in role_to_body]
        missing_stat = [r for r in lchk.get("stationary", []) if r not in role_to_body]
        carry_bodies = [role_to_body[r] for r in lchk.get("carried", []) if r in role_to_body]
        missing_carry = [r for r in lchk.get("carried", []) if r not in role_to_body]
        if missing_stat or missing_carry:
            lift_results.append(
                {
                    "name": lchk["name"],
                    "target_body": t_body,
                    "passed": False,
                    "failures": [f"unmatched_peers:{missing_stat + missing_carry}"],
                }
            )
            continue
        lres = run_lift_separation_check(
            xml,
            t_body,
            stationary_bodies=stat_bodies,
            carried_bodies=carry_bodies,
            lift_height_m=float(lchk.get("lift_height_m", 0.12)),
        )
        lres["name"] = lchk["name"]
        if lres["passed"]:
            lift_ok_count += 1
        lift_results.append(lres)

    lift_rate = round(lift_ok_count / len(lift_specs), 4) if lift_specs else 1.0
    physics = {
        "compiled": ver.compiled,
        "settled_stable": ver.settled_stable,
        "training_eligible": ver.training_eligible,
        "verifier_score": ver.score,
        "free_body_count": ver.free_body_count,
        "initial_max_penetration_m": ver.initial_max_penetration_m,
        "final_max_penetration_m": ver.final_max_penetration_m,
        "static_overlaps": ver.static_overlaps,
        "failure_reasons": ver.failure_reasons,
        "key_movable_total": len(req_mov_objs),
        "key_movable_dynamic": mov_hit,
        "key_movable_coverage": mov_cov,
        "lift_total": len(lift_specs),
        "lift_passed": lift_ok_count,
        "lift_pass_rate": lift_rate,
        "lift_checks": lift_results,
        "passed": (
            ver.settled_stable
            and ver.training_eligible
            and mov_cov >= 1.0
            and lift_rate >= 1.0
            and ver.initial_max_penetration_m <= 0.005
        ),
    }

    # 5. Delivery Bundle & GLB Roundtrip Audit
    glb_rt = (saved_quality or {}).get("glb_roundtrip")
    if glb_rt is None and scene_dir and (scene_dir / "scene.glb").is_file():
        from . import preview_glb as pglb

        rt_fn = getattr(pglb, "verify_glb_roundtrip", None)
        if callable(rt_fn):
            glb_rt = rt_fn(scene_dir / "scene.glb", xml, tol_m=0.02)
    views_found = (
        sorted(p.stem for p in (scene_dir / "views").glob("*.png"))
        if scene_dir and (scene_dir / "views").is_dir()
        else []
    )
    delivery = {
        "has_scene_xml": bool(scene_dir and (scene_dir / "scene.xml").is_file()),
        "has_scene_glb": bool(scene_dir and (scene_dir / "scene.glb").is_file()),
        "has_scene_graph": bool(scene_dir and (scene_dir / "scene_graph.json").is_file()),
        "has_quality_json": bool(scene_dir and (scene_dir / "quality.json").is_file()),
        "has_comparison_png": bool(scene_dir and (scene_dir / "comparison.png").is_file()),
        "views_present": views_found,
        "glb_roundtrip": glb_rt,
        "max_visual_grade": "medium" if proxy_main_roles else "high",
    }

    overall_passed = bool(
        completeness["passed"]
        and composition["passed"]
        and relations["passed"]
        and physics["passed"]
    )
    return {
        "case_id": spec.get("case_id", ""),
        "title": spec.get("title", ""),
        "compiled": True,
        "overall_passed": overall_passed,
        "completeness": completeness,
        "composition": composition,
        "relations": relations,
        "physics": physics,
        "delivery": delivery,
    }


def _resolve_case_image(spec: Mapping[str, Any], images_dir: Path | None) -> Path:
    rel = Path(str(spec["image_relpath"]))
    candidates = []
    if images_dir is not None:
        candidates.append(images_dir / rel.name)
        candidates.append(images_dir / rel)
    candidates.append(rel)
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"Input photo for case {spec.get('case_id')} not found: {candidates[0]}"
    )


def _format_photo_report_md(summary: Mapping[str, Any]) -> str:
    lines = [
        f"# Image-to-3D Photo Evaluation Report (`{summary['mode']}` | model=`{summary['model']}`)",
        "",
        f"- **Specs Directory**: `{summary['specs_dir']}` (strictly isolated from model inputs)",
        f"- **Cases**: `{summary['overall']['total_cases']}` · **Runs per Image**: `{summary['runs_per_image']}` · **Total Runs**: `{summary['overall']['total_runs']}`",
        f"- **Compile Rate**: `{summary['overall']['compile_rate'] * 100:.1f}%` · **Settled Physics Rate**: `{summary['overall']['physics_pass_rate'] * 100:.1f}%` · **Lift-Separation Pass Rate**: `{summary['overall']['lift_pass_rate'] * 100:.1f}%`",
        f"- **Mean Key Recall**: `{summary['overall']['mean_key_recall'] * 100:.1f}%` · **Mean Relation Accuracy**: `{summary['overall']['mean_relation_accuracy'] * 100:.1f}%` · **First-Run Overall Pass Rate**: `{summary['overall']['first_run_pass_rate'] * 100:.1f}%`",
        "",
        "## Per-Run Breakdown (All Runs Preserved Including Failures)",
        "",
        "| Case | Run | Compiled | Key Recall | Main Proxies | Anchor Width Err | Med Center Err | Rel Acc | Physics & Lift | Overall | Notes |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :--- |",
    ]
    for row in summary["runs"]:
        if not row.get("compiled"):
            lines.append(
                f"| `{row['case_id']}` | `{row['run_index']}` | NO | 0.0% | - | - | - | 0.0% | FAIL | **FAIL** | `{str(row.get('error', ''))[:60]}` |"
            )
            continue
        comp = row["completeness"]
        framing = row["composition"]
        rels = row["relations"]
        phys = row["physics"]
        cerr = framing["key_center_error_diag_median"]
        cerr_s = f"{cerr * 100:.1f}%" if cerr is not None else "-"
        werr = framing["anchor_width_ratio_error"]
        werr_s = f"{werr * 100:.1f}%" if werr is not None else "-"
        p_tag = (
            "PASS" if phys["passed"] else f"FAIL ({phys['lift_passed']}/{phys['lift_total']} lift)"
        )
        ov_tag = "**PASS**" if row["overall_passed"] else "FAIL"
        notes = []
        if comp["missing_key_objects"]:
            notes.append("miss:" + ",".join(comp["missing_key_objects"][:3]))
        elif comp["overall_recall"] < 0.90:
            notes.append(f"vis_recall:{comp['overall_recall'] * 100:.0f}%")
        if comp["proxy_main_object_count"]:
            notes.append(f"main_proxy:{comp['proxy_main_object_count']}")
        if framing["unexpected_clipped_bodies"]:
            notes.append("clip:" + ",".join(framing["unexpected_clipped_bodies"][:2]))
        if not framing["anchor_width_within_target"]:
            notes.append(f"anchor_w:{werr_s}")
        if phys["failure_reasons"]:
            notes.append(",".join(phys["failure_reasons"][:2]))
        lines.append(
            f"| `{row['case_id']}` | `{row['run_index']}` | YES | {comp['key_recall'] * 100:.1f}% | {comp['proxy_main_object_count']} | {werr_s} | {cerr_s} | {rels['relation_accuracy'] * 100:.1f}% | {p_tag} | {ov_tag} | {'; '.join(notes) or '-'} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_photo_benchmark(
    output_dir: str | Path,
    *,
    specs_dir: str | Path = DEFAULT_SPECS_DIR,
    images_dir: str | Path | None = None,
    client_factory: Callable[[], Any] | None = None,
    layout_dir: str | Path | None = None,
    runs_per_image: int = 1,
    photo_turns: int = 2,
    case_ids: Sequence[str] | None = None,
    render: bool = True,
    catalog: AssetCatalog | None = None,
) -> dict[str, Any]:
    """Run blind photo reconstruction (or deterministic layout replay) across `photo_eval_specs`."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cat = catalog or AssetCatalog()
    specs = load_photo_eval_specs(specs_dir, case_ids=case_ids)
    if not specs:
        raise ValueError(f"No photo evaluation specs matched in {specs_dir}")

    is_replay = layout_dir is not None
    if not is_replay and client_factory is None:
        raise ValueError(
            "Provide either `client_factory` for blind VLM eval or `layout_dir` for replay"
        )

    n_runs = 1 if is_replay else max(1, int(runs_per_image))
    img_root = Path(images_dir) if images_dir else None
    model_label = "deterministic_layout_replay"
    all_runs: list[dict[str, Any]] = []
    per_case_summary: list[dict[str, Any]] = []

    for spec in specs:
        cid = str(spec["case_id"])
        img_path = _resolve_case_image(spec, img_root)
        expected_sha = spec.get("image_sha256")
        actual_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
        if expected_sha and expected_sha != actual_sha:
            raise ValueError(
                f"Image SHA-256 mismatch for case {cid}: expected {expected_sha}, got {actual_sha}"
            )

        case_runs: list[dict[str, Any]] = []
        for run_idx in range(1, n_runs + 1):
            run_dir = out_root / "cases" / f"{cid}_run{run_idx:02d}"
            t0 = time.perf_counter()
            gen_error: str | None = None
            try:
                if is_replay:
                    lpath = Path(layout_dir) / f"{cid}.json"
                    layout = json.loads(lpath.read_text(encoding="utf-8-sig"))
                    assemble_photo(img_path, layout, run_dir, cat, render=render)
                else:
                    assert client_factory is not None
                    client = client_factory()
                    model_label = getattr(client, "model", model_label)
                    # STRICT BLIND ISOLATION: `spec` is NEVER passed to `reconstruct_photo` or `client`.
                    reconstruct_photo(
                        img_path,
                        client,
                        cat,
                        run_dir,
                        max_turns=photo_turns,
                        render=render,
                    )
            except Exception as exc:
                gen_error = f"{type(exc).__name__}: {exc}"

            elapsed = round(time.perf_counter() - t0, 3)
            if (run_dir / "scene.xml").is_file():
                eval_row = evaluate_photo_reconstruction(
                    run_dir, spec, image_path=img_path, catalog=cat
                )
            else:
                eval_row = {
                    "case_id": cid,
                    "title": spec.get("title", ""),
                    "compiled": False,
                    "overall_passed": False,
                    "error": gen_error or "scene.xml was not produced",
                }
            eval_row["run_index"] = run_idx
            eval_row["elapsed_s"] = elapsed
            eval_row["run_dir"] = str(run_dir.resolve())
            if gen_error and "error" not in eval_row:
                eval_row["generation_warning"] = gen_error
            all_runs.append(eval_row)
            case_runs.append(eval_row)

        pass_count = sum(1 for r in case_runs if r.get("overall_passed"))
        per_case_summary.append(
            {
                "case_id": cid,
                "image_sha256": actual_sha,
                "runs": n_runs,
                "passed_runs": pass_count,
                "first_run_passed": bool(case_runs[0].get("overall_passed")),
                "all_runs_passed": pass_count == n_runs,
                "majority_passed": pass_count >= math.ceil(n_runs * 2 / 3),
            }
        )

    total_runs = len(all_runs)
    compiled_runs = [r for r in all_runs if r.get("compiled")]
    overall = {
        "total_cases": len(specs),
        "total_runs": total_runs,
        "compile_rate": round(len(compiled_runs) / max(1, total_runs), 4),
        "physics_pass_rate": round(
            sum(1 for r in compiled_runs if r["physics"]["passed"]) / max(1, total_runs), 4
        ),
        "lift_pass_rate": round(
            sum(r["physics"]["lift_pass_rate"] for r in compiled_runs) / max(1, total_runs), 4
        ),
        "mean_key_recall": round(
            sum(r["completeness"]["key_recall"] for r in compiled_runs) / max(1, total_runs), 4
        ),
        "mean_relation_accuracy": round(
            sum(r["relations"]["relation_accuracy"] for r in compiled_runs) / max(1, total_runs),
            4,
        ),
        "first_run_pass_rate": round(
            sum(1 for c in per_case_summary if c["first_run_passed"])
            / max(1, len(per_case_summary)),
            4,
        ),
        "all_runs_pass_rate": round(
            sum(1 for r in all_runs if r.get("overall_passed")) / max(1, total_runs), 4
        ),
        "majority_case_pass_rate": round(
            sum(1 for c in per_case_summary if c["majority_passed"])
            / max(1, len(per_case_summary)),
            4,
        ),
    }

    summary = {
        "schema_version": "scene_factory.photo_eval_summary.v1",
        "mode": "layout_replay" if is_replay else "blind_photo_vlm",
        "model": model_label,
        "specs_dir": str(Path(specs_dir).resolve()),
        "blind_input_isolated": not is_replay,
        "runs_per_image": n_runs,
        "photo_turns": photo_turns,
        "overall": overall,
        "cases": per_case_summary,
        "runs": all_runs,
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_root / "REPORT.md").write_text(_format_photo_report_md(summary), encoding="utf-8")
    return summary


def clone_llm_config_with_model(cfg: Any, model_override: str | None) -> Any:
    if not model_override:
        return cfg
    return dataclasses.replace(cfg, model=str(model_override).strip())
