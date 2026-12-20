"""Reference-image framing for tabletop scenes. Origin is the top left of the image."""

from __future__ import annotations

import math
import json
import struct
from pathlib import Path
from typing import Any, Sequence

from ..spatial.geometry import analyze_xml_spatial
from .image_ops import decode_image_rgb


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
    from xml.etree import ElementTree as ET
    from .mjcf import create_base_xml, format_xml

    root = ET.fromstring(create_base_xml())
    root.find("visual/headlight").attrib.update(
        ambient=".37 .37 .39", diffuse=".27 .27 .27", specular=".08 .08 .08"
    )
    root.find("worldbody/light").attrib.update(
        dir="0 0 -1", diffuse=".45 .44 .43", specular=".16 .16 .16"
    )
    return format_xml(root)


def photo_package(workspace, report, output: Path) -> dict:
    """Write a review bundle. Geometry comes from the exported XML, never from a backdrop."""
    import base64
    from .image_ops import encode_rgb_png
    from .preview_glb import export_glb

    output.mkdir(parents=True, exist_ok=True)
    quality = report.to_dict()
    quality["proxies"] = [
        name for name, (aid, _) in workspace.body_assets.items() if aid.startswith("shape:")
    ]
    quality["visual_review"] = "unrated"
    supports = set(report.support_pairs)
    quality["unconfirmed_supports"] = [
        [name, support]
        for name, support in workspace.body_supports.items()
        if (name, support) not in supports
    ]
    if report.compiled:
        try:
            patches = {}
            if workspace.material_crops and workspace.reference_images:
                import numpy as np

                width, height, raw = decode_image_rgb(workspace.reference_images[0])
                image = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
                for name, (left, top, right, bottom) in workspace.material_crops.items():
                    patch = image[
                        int(top * height) : math.ceil(bottom * height),
                        int(left * width) : math.ceil(right * width),
                    ]
                    # Attenuate slow brightness gradients from uneven source illumination.
                    if min(patch.shape[:2]) >= 12:
                        lum = patch.mean(axis=2)
                        baseline = max(1.0, lum.mean())
                        light = (lum.mean(0)[None, :] + lum.mean(1)[:, None]) * 0.5
                        gain = np.clip(baseline / np.maximum(light, 1.0), 0.82, 1.18)
                        patch = np.clip(patch * gain[:, :, None], 0, 255).astype(np.uint8)
                    patches[name] = encode_rgb_png(patch.shape[1], patch.shape[0], patch.tobytes())
            quality["glb"] = export_glb(workspace.xml, output / "scene.glb", patches)
        except (ValueError, RuntimeError, ImportError) as exc:
            quality["glb_error"] = str(exc)
        try:
            bodies = analyze_xml_spatial(workspace.xml).bodies
            graph = [
                {
                    "name": k,
                    "asset": workspace.body_assets.get(k),
                    "support": workspace.body_supports.get(k),
                    "pos_m": b.world_pos,
                    "rotation": b.world_rotation,
                    "dynamic": b.dynamic,
                }
                for k, b in bodies.items()
            ]
            (output / "scene_graph.json").write_text(
                json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf8"
            )
        except (ValueError, KeyError, IndexError) as exc:
            quality["graph_error"] = str(exc)
    if report.renders and workspace.reference_images:
        try:
            import numpy as np

            w, h, rgb = decode_image_rgb(workspace.reference_images[0])
            view = next(
                (v for v in report.renders if v["camera"] == "cam_overview"), report.renders[0]
            )
            rw, rh, render = decode_image_rgb(base64.b64decode(view["png_base64"]))
            ref = np.frombuffer(rgb, np.uint8).reshape(h, w, 3)
            ref = ref[np.arange(rh)[:, None] * h // rh, np.arange(rw) * w // rw]
            pair = np.concatenate(
                [
                    ref,
                    np.full((rh, 6, 3), 30, dtype=np.uint8),
                    np.frombuffer(render, np.uint8).reshape(rh, rw, 3),
                ],
                1,
            )
            (output / "comparison.png").write_bytes(
                encode_rgb_png(pair.shape[1], rh, pair.tobytes())
            )
        except (ImportError, ValueError, OSError) as exc:
            quality["comparison_error"] = str(exc)
    (output / "quality.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf8"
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
    from .tools import SceneWorkspace, SceneToolbox
    from .assets import sanitize_mjcf_name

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
        render_root=output / "views",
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
    return ws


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

    ws = _build_photo(image, layout, output, catalog, required_dynamic, render=render)
    write_xml_atomic(output / "scene.xml", ws.xml)
    return photo_package(ws, ws.last_verification, output)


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
    fields.pop("surface_xy")
    fields.pop("dynamic")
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
    from xml.etree import ElementTree as ET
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
            ws = _build_photo(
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
    report = photo_package(ws, ws.last_verification, output)
    report.update(
        selected_turn=turn,
        turns=len(history),
        center_offsets_right_down=history[turn - 1]["verification"]["center_offsets_right_down"],
    )
    (output / "quality.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return report
