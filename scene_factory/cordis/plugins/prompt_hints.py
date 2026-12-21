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
    "- Prefer `search_assets` + `insert_asset` when a high-fidelity 3D mesh library asset matches the request "
    "(real `.glb`-backed 3D mesh assets available, including concave plates, bowls, pans, and mugs with baked `cavity` inner-well geometry!). "
    "Pass `items: [...]` ordered from floor furniture to containers/boards to items inside/stacked on them; "
    "keep real hollow vessels, and for uncataloged/missing objects mix `shape:ellipsoid:0.08x0.05x0.02`, "
    "`shape:box:0.1x0.1x0.01`, or `shape:cylinder:0.07x0.07x0.09` (full X/Y/Z meters, `rgba`, and optional `material_crop`) "
    "with mesh IDs in the same batch.\n"
    "- Set `relation='pack_inside'` (or `'inside'`) for items inside concave plates/bowls, `relation='stack_on'` for vertical "
    "stacking, or `relation='lean_on'` for utensils/items leaning against a rim or edge, then call `settle_scene` "
    "(or pass `settle=True` to `insert_asset`) to bake natural 6-DoF resting equilibrium (`pos` + `quat`) into the XML.\n"
    "- Keep movable objects dynamic (`<freejoint/>`). For local refinements, use `edit_object` (`action='move'`, "
    "`'remove'`, or `'replace'` with `asset_id` to swap a vessel/object in-place while preserving its contained/supported "
    "children) instead of rebuilding the entire layout or freezing dynamic objects.\n"
    "- Use `configure_camera` to align the scene camera angle/framing (including `anchor` + `bbox_norm` for reference photos).\n"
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
                "Reference image(s) were provided: inventory visible objects, bounding boxes, and support relationships, "
                "and match object count, relative left/right (-X/+X) and front/back (-Y/+Y) spatial layout, support heights, "
                "approximate scale, original aspect ratio, and color palette. "
                "For standard front/oblique views looking from -Y toward +Y, foreground objects lower in the "
                "image have smaller/more-negative Y while background objects higher in the image have larger +Y."
            )
            if not is_naked:
                depth_note += (
                    " Tip: call `configure_camera(anchor='<main_body>', bbox_norm=[left, top, right, bottom])` to fit the "
                    "reference photo framing; `insert_asset(..., support='<table_or_container>', surface_uv=[u, v])` maps `u` "
                    "from -1 (left) to +1 (right) and `v` from -1 (foreground / lower in 2D image) to +1 (background / higher "
                    "in 2D image). When small foods, pastries, or utensils sit inside a plate, bowl, or board, call "
                    "`inspect_image_crop(bbox_norm=[x_min, y_min, x_max, y_max])` on that container to inspect a zoomed "
                    "close-up with a `[-1, +1]` UV ruler overlay, then insert inner items with `relation='pack_inside'` "
                    "(or `'lean_on'` / `'stack_on'`), optional `material_crop` swatches on `shape:*` proxies, and `settle=True` "
                    "so exact 6-DoF contact poses are baked before `verify_xml`."
                )
            parts.append(depth_note)
        if extra:
            parts.append(extra)
        return parts

    scope.on_prompt(_inject)
