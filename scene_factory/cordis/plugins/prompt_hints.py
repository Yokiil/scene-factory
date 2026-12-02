"""Prompt-injection plugin guiding high-fidelity MuJoCo MJCF construction.

Preferred Cordis pattern: guide the LLM's reasoning trace via prompt injection
rather than welding Python interception functions into the agent loop. Adapts
cleanly to both `full` mode and `naked` file-edit mode.
"""

from __future__ import annotations

from typing import Any

from ..kernel import PluginScope


_COMMON_GUIDANCE = """\
MuJoCo MJCF authoring guidelines (advisory):
- Coordinate frame: right-handed Z-up, meters, radians/degrees per `<compiler angle="degree"/>`.
- Box geom `size` uses HALF-extents `(hx, hy, hz)`, not full dimensions; cylinder `size` uses `(radius, half_height)`.
- Place resting objects cleanly on top of support surfaces: `body_z = support_top_z + object_half_height + 0.001` (remember a static box at `pos="0 0 h/2"` with `size="... h/2"` has top surface at `h`, NOT `h/2`).
- Add `<freejoint/>` to movable tabletop/floor items; keep large static furniture without `<freejoint/>`.
- Strict MJCF schema rules: `<light>` and `<camera>` MUST be placed inside `<worldbody>` (never directly under `<mujoco>`); `texrepeat` belongs on `<material>` (never on `<texture>`); avoid non-standard attributes on `<visual>` / `<global>` / `<map>`."""

_FULL_TOOL_GUIDANCE = (
    "- Prefer `search_assets` + `insert_asset` when a high-fidelity multi-part library asset matches the request; "
    "use `write_xml` or `edit_xml` freely for custom geometry, lighting, walls, and spatial composition.\n"
    "- Always call `verify_xml` after authoring or editing XML, inspect both the physical settling report AND the "
    "rendered views against the user request/reference image, and self-correct any collisions, falls, or layout discrepancies."
)

_NAKED_EDIT_GUIDANCE = (
    "- Double-check all support-surface top heights, rotated XY coordinates, and MJCF schema tag placements "
    "before finalizing with `write_xml` / `edit_xml`."
)


def plugin(scope: PluginScope, config: dict[str, Any]) -> None:
    extra = str(config.get("extra_prompt", "")).strip()
    include_defaults = bool(config.get("include_defaults", True))

    def _inject(state: dict[str, Any]) -> list[str]:
        is_naked = state.get("mode") == "naked"
        parts: list[str] = []
        if include_defaults:
            mode_line = _NAKED_EDIT_GUIDANCE if is_naked else _FULL_TOOL_GUIDANCE
            parts.append(f"{_COMMON_GUIDANCE}\n{mode_line}")
        if state.get("has_images"):
            depth_note = (
                "Reference image(s) were provided: match object count, relative left/right (-X/+X) and "
                "front/back (-Y/+Y) spatial layout, support heights, approximate scale, and color palette. "
                "For standard front/oblique views looking from -Y toward +Y, foreground objects lower in the "
                "image have smaller/more-negative Y while background objects higher in the image have larger +Y."
            )
            if not is_naked:
                depth_note += " Compare `verify_xml` rendered views directly against the input image(s)."
            parts.append(depth_note)
        if extra:
            parts.append(extra)
        return parts

    scope.on_prompt(_inject)
