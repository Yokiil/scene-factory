"""Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 stdio server.

Exposes SceneFactory's Scene-to-MJCF capabilities (asset search, MJCF fragment
assembly, MuJoCo physics verification & rendering, deterministic XML
randomization, and optional end-to-end multimodal XML generation) as a clean
external plugin — decoupled from simulator control or host agent loops.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

from ..core.assets import AssetCatalog, sanitize_mjcf_name
from ..core.mjcf import FragmentCache, create_base_xml, merge_fragment
from ..core.randomizer import randomize_xml
from ..core.tools import resolve_support_placement
from ..core.verifier import verify_mujoco_xml
from ..spatial.geometry import analyze_xml_spatial


_MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_assets",
        "description": "Search local high-fidelity 3D assets (bbox, physics, multi-part convex meshes).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "default": ""},
                "category": {"type": "string"},
                "detailed_only": {"type": "boolean", "default": False},
                "limit": {"type": "integer", "default": 12},
            },
        },
    },
    {
        "name": "compose_assets_xml",
        "description": (
            "Quickly assemble a base MuJoCo XML containing one or more local 3D library assets "
            "(supports explicit `pos` OR relative `support` + `surface_uv` / `surface_xy` with auto resting height)."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["objects"],
            "properties": {
                "model_name": {"type": "string", "default": "scene_factory_scene"},
                "objects": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["asset_id", "name"],
                        "properties": {
                            "asset_id": {"type": "string"},
                            "name": {"type": "string"},
                            "pos": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                            "support": {"type": "string"},
                            "support_surface": {"type": "string"},
                            "surface_uv": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                            "surface_xy": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                            "yaw_deg": {"type": "number", "default": 0.0},
                            "dynamic": {"type": "boolean", "default": True},
                            "scale": {"type": "number", "default": 1.0},
                        },
                    },
                },
            },
        },
    },
    {
        "name": "import_glb_asset",
        "description": (
            "Convert an external binary `.glb` 3D model into multi-part visual + collision geometry "
            "and register it in the local SceneFactory asset catalog."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["glb_path", "asset_id"],
            "properties": {
                "glb_path": {"type": "string"},
                "asset_id": {"type": "string"},
                "name": {"type": "string"},
                "category": {"type": "string", "default": "object"},
                "bbox_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "mass_kg": {"type": "number", "default": 0.5},
                "up_axis": {"type": "string", "enum": ["auto", "Y", "Z"], "default": "auto"},
            },
        },
    },
    {
        "name": "verify_mujoco_xml",
        "description": (
            "Compile a MuJoCo XML, run settling simulation, measure penetration/drift/falls, "
            "and optionally render multi-view RGB PNGs."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["xml"],
            "properties": {
                "xml": {"type": "string"},
                "settle_steps": {"type": "integer", "default": 150},
                "render": {"type": "boolean", "default": False},
                "render_dir": {"type": "string"},
            },
        },
    },
    {
        "name": "randomize_mujoco_xml",
        "description": (
            "Generate deterministic collision-checked layout/physics randomizations directly "
            "from an input MuJoCo XML."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["xml"],
            "properties": {
                "xml": {"type": "string"},
                "count": {"type": "integer", "default": 5},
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
    {
        "name": "spatial_check_xml",
        "description": (
            "Run zero-render analytical SE(3) + 3D OBB/SAT collision, support/floating, and "
            "camera-frame S-Space (horizontal/vertical/distance) checks directly on a MuJoCo XML."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["xml"],
            "properties": {
                "xml": {"type": "string"},
                "collision_tol_m": {"type": "number", "default": 0.003},
                "floating_tol_m": {"type": "number", "default": 0.015},
                "crosscheck_mujoco": {"type": "boolean", "default": False},
            },
        },
    },
]


class MCPServer:
    """Stateless JSON-RPC 2.0 handler for MCP initialize / tools/list / tools/call."""

    def __init__(self, catalog: AssetCatalog | None = None) -> None:
        self.catalog = catalog or AssetCatalog()
        self.fragments = FragmentCache(self.catalog)

    def handle_request(self, message: dict[str, Any]) -> dict[str, Any] | None:
        method = message.get("method")
        req_id = message.get("id")
        params = message.get("params") or {}

        if method == "notifications/initialized":
            return None
        if method == "initialize":
            return self._ok(
                req_id,
                {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "scene-factory", "version": "0.2.0"},
                    "capabilities": {"tools": {}},
                },
            )
        if method == "ping":
            return self._ok(req_id, {})
        if method == "tools/list":
            return self._ok(req_id, {"tools": _MCP_TOOLS})
        if method == "tools/call":
            return self._call_tool(req_id, str(params.get("name", "")), dict(params.get("arguments") or {}))
        return self._err(req_id, -32601, f"method not found: {method!r}")

    def _call_tool(self, req_id: Any, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "search_assets":
                data = self.catalog.search(
                    str(args.get("query", "")),
                    category=args.get("category"),
                    detailed_only=bool(args.get("detailed_only", False)),
                    limit=int(args.get("limit", 12)),
                )
                return self._tool_ok(req_id, {"assets": data})

            if name == "compose_assets_xml":
                xml = create_base_xml(str(args.get("model_name", "scene_factory_scene")))
                body_assets: dict[str, tuple[str, float]] = {}
                for obj in args["objects"]:
                    aid = str(obj["asset_id"])
                    bname = str(obj["name"])
                    yaw = float(obj.get("yaw_deg", 0.0))
                    dyn = bool(obj.get("dynamic", True))
                    scale = float(obj.get("scale", 1.0))
                    if obj.get("support"):
                        pos, _ = resolve_support_placement(
                            xml,
                            self.catalog,
                            self.fragments,
                            asset_id=aid,
                            body_name=bname,
                            support=str(obj["support"]),
                            support_surface=obj.get("support_surface"),
                            surface_uv=obj.get("surface_uv"),
                            surface_xy=obj.get("surface_xy"),
                            pos_hint=obj.get("pos"),
                            yaw_deg=yaw,
                            dynamic=dyn,
                            scale=scale,
                            body_assets=body_assets,
                        )
                    else:
                        raw_p = obj["pos"]
                        pos = (float(raw_p[0]), float(raw_p[1]), float(raw_p[2]))
                    assets, body, detailed, _ = self.fragments.get_or_build(
                        aid,
                        name=bname,
                        pos=pos,
                        yaw_deg=yaw,
                        dynamic=dyn,
                        scale=scale,
                    )
                    xml = merge_fragment(xml, assets, body, enable_multiccd=detailed)
                    body_assets[str(body.attrib.get("name") or sanitize_mjcf_name(bname))] = (aid, scale)
                return self._tool_ok(req_id, {"xml": xml, "fragment_cache": self.fragments.stats()})

            if name == "import_glb_asset":
                bbox_raw = args.get("bbox_m")
                bbox = (float(bbox_raw[0]), float(bbox_raw[1]), float(bbox_raw[2])) if bbox_raw else None
                entry = self.catalog.import_glb(
                    Path(str(args["glb_path"])),
                    asset_id=str(args["asset_id"]),
                    name=args.get("name"),
                    category=str(args.get("category", "object")),
                    bbox_m=bbox,
                    mass_kg=float(args.get("mass_kg", 0.5)),
                    up_axis=str(args.get("up_axis", "auto")),
                )
                return self._tool_ok(req_id, {"asset": entry.to_summary()})

            if name == "verify_mujoco_xml":
                want_render = bool(args.get("render", False))
                report = verify_mujoco_xml(
                    str(args["xml"]),
                    settle_steps=int(args.get("settle_steps", 150)),
                    render=want_render,
                    render_dir=Path(args["render_dir"]) if args.get("render_dir") else None,
                )
                image_blocks = [
                    {
                        "type": "image",
                        "data": item["png_base64"],
                        "mimeType": "image/png",
                    }
                    for item in report.renders
                    if want_render and item.get("png_base64")
                ]
                return self._tool_ok(
                    req_id,
                    report.to_dict(include_base64=False),
                    extra_content=image_blocks,
                )

            if name == "randomize_mujoco_xml":
                variants, stats = randomize_xml(
                    str(args["xml"]),
                    count=int(args.get("count", 5)),
                    seed=int(args.get("seed", 42)),
                    xy_jitter_m=float(args.get("xy_jitter_m", 0.08)),
                    yaw_jitter_deg=float(args.get("yaw_jitter_deg", 25.0)),
                    mass_scale_range=(
                        float(args.get("mass_scale_min", 1.0)),
                        float(args.get("mass_scale_max", 1.0)),
                    ),
                    friction_scale_range=(
                        float(args.get("friction_scale_min", 1.0)),
                        float(args.get("friction_scale_max", 1.0)),
                    ),
                )
                return self._tool_ok(
                    req_id,
                    {
                        "stats": stats,
                        "variants": [
                            {
                                "index": v.index,
                                "seed": v.seed,
                                "xml_sha256": v.xml_sha256,
                                "max_penetration_m": v.max_penetration_m,
                                "attempts_used": v.attempts_used,
                                "valid": v.valid,
                                "xml": v.xml,
                            }
                            for v in variants
                        ],
                    },
                )

            if name == "spatial_check_xml":
                analysis = analyze_xml_spatial(
                    str(args["xml"]),
                    collision_tol_m=float(args.get("collision_tol_m", 0.003)),
                    floating_tol_m=float(args.get("floating_tol_m", 0.015)),
                    crosscheck_mujoco=bool(args.get("crosscheck_mujoco", False)),
                )
                return self._tool_ok(req_id, analysis.to_dict())

            return self._err(req_id, -32602, f"unknown tool: {name!r}")
        except Exception as exc:
            return self._ok(
                req_id,
                {
                    "isError": True,
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                },
            )

    @staticmethod
    def _tool_ok(
        req_id: Any,
        payload: dict[str, Any],
        *,
        extra_content: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [
            {"type": "text", "text": json.dumps(payload, ensure_ascii=False)}
        ]
        if extra_content:
            content.extend(extra_content)
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": content},
        }

    @staticmethod
    def _ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _err(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def run_stdio_server(
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    *,
    catalog: AssetCatalog | None = None,
) -> int:
    """Serve newline-delimited JSON-RPC 2.0 MCP messages over stdio."""
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    server = MCPServer(catalog=catalog)
    for line in in_stream:
        raw = line.strip()
        if not raw:
            continue
        try:
            message = json.loads(raw)
        except json.JSONDecodeError as exc:
            reply: dict[str, Any] | None = MCPServer._err(None, -32700, f"parse error: {exc}")
        else:
            reply = server.handle_request(message)
        if reply is not None:
            out_stream.write(json.dumps(reply, ensure_ascii=False) + "\n")
            out_stream.flush()
    return 0
