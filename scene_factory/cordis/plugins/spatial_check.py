"""Optional Cordis plugin: zero-render analytical XML collision, floating & S-Space hint.

Runs purely on the MuJoCo XML geometry tree (no renderer, no physics engine)
after `write_xml` / `edit_xml` / `insert_asset` / `edit_object` / `settle_scene` /
`configure_camera` to surface interpenetration or floating bodies, and enriches
camera/verification outputs with camera-frame S-Space (left-to-right / front-to-back)
ordering for cross-modal visual self-checking. Toggle via `config/cordis.toml`.
"""

from __future__ import annotations

from typing import Any

from ...spatial.geometry import BodyGeometry, analyze_xml_spatial
from ..kernel import PluginScope

_MONITORED_TOOLS = frozenset(
    {
        "write_xml",
        "edit_xml",
        "insert_asset",
        "edit_object",
        "settle_scene",
        "configure_camera",
    }
)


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


def _sspace_ordering_summary(analysis: Any) -> dict[str, list[str]]:
    coords = analysis.camera_sspace_coords
    names = [
        bname
        for bname, body in analysis.bodies.items()
        if bname != "_world_static" and body.geoms and bname in coords
    ]
    left_to_right = sorted(names, key=lambda n: coords[n]["horizontal"])
    front_to_back = sorted(names, key=lambda n: -coords[n]["distance"])
    return {
        "left_to_right": left_to_right,
        "front_to_back": front_to_back,
        "polarity_note": "front_to_back[0] = foreground/nearest camera (lower in 2D image); front_to_back[-1] = background/farthest (higher in 2D image).",
    }


def plugin(scope: PluginScope, config: dict[str, Any]) -> None:
    collision_tol = float(config.get("collision_tol_m", 0.004))
    floating_tol = float(config.get("floating_tol_m", 0.02))
    include_sspace_order = bool(config.get("include_sspace_order", True))

    def _after_tool(
        tool_name: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
        state: dict[str, Any],
    ) -> dict[str, Any] | None:
        if tool_name not in _MONITORED_TOOLS or not result.get("ok"):
            return None
        xml = str(state.get("xml") or arguments.get("xml", ""))
        if not xml.strip():
            return None
        try:
            analysis = analyze_xml_spatial(
                xml, collision_tol_m=collision_tol, floating_tol_m=floating_tol
            )
        except Exception:
            return None

        bodies = analysis.bodies
        distinct_collisions = [
            p
            for p in analysis.colliding_pairs
            if bodies[p.body_a].dynamic
            or bodies[p.body_b].dynamic
            or _root_ancestor(p.body_a, bodies) != _root_ancestor(p.body_b, bodies)
        ]

        notes: list[str] = []
        for pair in distinct_collisions[:4]:
            notes.append(
                f"analytical collision: {pair.body_a} <-> {pair.body_b} "
                f"(penetration={pair.penetration_m:.4f}m, sep_axis={[round(v, 2) for v in pair.separation_axis]})"
            )
        for flt in analysis.floating_bodies[:4]:
            notes.append(
                f"analytical floating: {flt['body']} (clearance={flt['clearance_m']:.4f}m above {flt['supporter']})"
            )

        want_sspace = include_sspace_order and (
            bool(state.get("has_images")) or tool_name == "configure_camera"
        )
        if not notes and not want_sspace:
            return None

        updated = dict(result)
        if notes:
            existing = list(updated.get("advisory_hints", []))
            existing.extend(f"[xml_spatial_hint] {note}" for note in notes)
            updated["advisory_hints"] = existing
        if want_sspace:
            updated["camera_sspace_order"] = _sspace_ordering_summary(analysis)
        return updated

    def _after_verify(xml: str, report: dict[str, Any]) -> dict[str, Any] | None:
        if not include_sspace_order or not xml.strip():
            return None
        try:
            analysis = analyze_xml_spatial(
                xml, collision_tol_m=collision_tol, floating_tol_m=floating_tol
            )
        except Exception:
            return None
        updated = dict(report)
        updated["camera_sspace_order"] = _sspace_ordering_summary(analysis)
        return updated

    scope.on_after_tool(_after_tool)
    scope.on_after_verify(_after_verify)
