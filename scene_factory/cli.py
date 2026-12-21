"""Clean v2 CLI for Scene-to-MJCF generation, verification, randomization, traces, and MCP."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .cordis import CordisContext, apply_cordis_config, default_cordis_path, load_cordis_config
from .core import (
    AssetCatalog,
    LLMClient,
    SceneAgent,
    export_sft_jsonl,
    load_llm_config,
    randomize_xml,
    run_baseline_evaluation,
    verify_mujoco_xml,
)
from .core.mjcf import write_xml_atomic
from .plugin_api import run_stdio_server
from .spatial import analyze_xml_spatial, generate_xml_spatial_benchmark
from .studio import run_studio


def _default_cordis_path() -> Path | None:
    return default_cordis_path()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scene-factory",
        description="Image + text to high-fidelity MuJoCo MJCF XML with Cordis plugin governance.",
    )
    parser.add_argument("--assets", type=Path, help="Override data/assets directory.")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser(
        "generate", help="Run the multimodal VLM/LLM agent to generate MuJoCo XML."
    )
    gen.add_argument("--prompt", required=True, help="Scene description text.")
    gen.add_argument(
        "--image", action="append", default=[], help="Reference image path (repeatable)."
    )
    gen.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for scene.xml, renders, trace.json.",
    )
    gen.add_argument("--max-turns", type=int, default=12)
    gen.add_argument(
        "--mode",
        choices=["full", "naked"],
        default="full",
        help="Tool exposure mode: 'naked' exposes only write_xml/edit_xml without simulator feedback.",
    )
    gen.add_argument("--randomize", type=int, default=0, help="Also emit N random layout variants.")
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--cordis", type=Path, help="Cordis plugin config (.toml or .json).")
    gen.add_argument(
        "--no-plugins", action="store_true", help="Disable all Cordis plugins (naked LLM baseline)."
    )
    gen.add_argument("--llm-config", type=Path, help="Optional config/llm.json override.")

    ev = sub.add_parser(
        "eval-baseline",
        help="Evaluate direct generation collision rate & geometric layout plausibility across 19 tasks (5 tiers).",
    )
    ev.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory for summary.json, REPORT.md, and cases/.",
    )
    ev.add_argument("--mode", choices=["naked", "full"], default="naked")
    ev.add_argument(
        "--with-plugins",
        action="store_true",
        help="Enable Cordis plugins during evaluation (default for eval-baseline is pure --no-plugins).",
    )
    ev.add_argument(
        "--cordis", type=Path, help="Cordis plugin config path (default: config/cordis.toml)."
    )
    ev.add_argument(
        "--tier",
        choices=[
            "all",
            "tier1_tabletop",
            "tier2_nested_stack",
            "tier3_image_text",
            "tier4_stress_clutter",
            "tier5_stacking_containment",
        ],
        default="all",
    )
    ev.add_argument("--limit", type=int, help="Evaluate only the first N selected cases.")
    ev.add_argument(
        "--max-turns",
        type=int,
        help="Max agent turns per case (default: 6 for naked, 14 for full).",
    )
    ev.add_argument("--workers", type=int, default=4, help="Concurrent LLM evaluation workers.")
    ev.add_argument("--llm-config", type=Path, help="Optional config/llm.json override.")

    layout = sub.add_parser(
        "assemble-photo",
        help="Assemble a photo locally or with bounded multimodal review.",
    )
    layout.add_argument("--image", type=Path, required=True)
    source = layout.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--layout", type=Path, help="Local JSON with items and camera, no model call."
    )
    source.add_argument(
        "--infer",
        action="store_true",
        help="Send photo to configured VLM, including visual review by default.",
    )
    layout.add_argument("--llm-config", type=Path)
    layout.add_argument(
        "--photo-turns",
        type=int,
        choices=(1, 2, 3),
        default=2,
        help="Max inference turns; 1 for a single plan.",
    )
    layout.add_argument("--require-dynamic", action="append", default=[], metavar="BODY")
    layout.add_argument("--no-render", action="store_true", help="Skip offscreen PNG rendering.")
    layout.add_argument("--output", type=Path, required=True)

    evp = sub.add_parser(
        "eval-photo",
        help="Evaluate blind Image-to-3D reconstruction or deterministic layout replay against isolated photo specs.",
    )
    evp.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for summary.json and REPORT.md.",
    )
    evp.add_argument(
        "--specs-dir",
        type=Path,
        default=Path("docs/photo_eval_specs"),
        help="Evaluator-only ground-truth specs directory (default: docs/photo_eval_specs).",
    )
    evp.add_argument(
        "--images-dir", type=Path, help="Optional directory containing input PNG photos."
    )
    evp.add_argument(
        "--case",
        action="append",
        default=[],
        help="Evaluate specific case IDs (repeatable, e.g. 01).",
    )
    evp.add_argument(
        "--runs", type=int, default=1, help="Independent blind runs per image (default: 1)."
    )
    evp.add_argument("--photo-turns", type=int, choices=(1, 2, 3), default=2)
    evp.add_argument(
        "--layout-replay",
        type=Path,
        help="Optional layout directory (e.g. docs/photo_layouts) for deterministic offline replay instead of VLM calls.",
    )
    evp.add_argument("--llm-config", type=Path, help="Optional config/llm.json override.")
    evp.add_argument("--model", help="Optional model name override in memory.")
    evp.add_argument("--no-render", action="store_true", help="Skip offscreen PNG rendering.")

    ver = sub.add_parser("verify", help="Compile, settle, and render a MuJoCo XML file.")
    ver.add_argument("xml", type=Path, help="Path to MuJoCo XML file.")
    ver.add_argument("--settle-steps", type=int, default=150)
    ver.add_argument("--render-dir", type=Path, help="Directory to save rendered PNG views.")
    ver.add_argument("--no-render", action="store_true")

    for command in (gen, ver):
        command.add_argument(
            "--allow-static",
            action="store_true",
            help="Allow decorative static scenes (excluded from training).",
        )
        command.add_argument(
            "--require-dynamic",
            action="append",
            default=[],
            metavar="BODY",
            help="Require a named free body (repeatable).",
        )

    rnd = sub.add_parser(
        "randomize", help="Generate deterministic random layout/physics XML variants."
    )
    rnd.add_argument("xml", type=Path, help="Base MuJoCo XML file.")
    rnd.add_argument(
        "--output", type=Path, required=True, help="Output directory for randomized XMLs."
    )
    rnd.add_argument("--count", type=int, default=5)
    rnd.add_argument("--seed", type=int, default=42)
    rnd.add_argument("--xy-jitter", type=float, default=0.08)
    rnd.add_argument("--yaw-jitter", type=float, default=25.0)
    rnd.add_argument(
        "--mass-scale", type=float, nargs=2, default=[1.0, 1.0], metavar=("MIN", "MAX")
    )
    rnd.add_argument(
        "--friction-scale", type=float, nargs=2, default=[1.0, 1.0], metavar=("MIN", "MAX")
    )

    assets = sub.add_parser("assets", help="Search or list local high-fidelity assets.")
    assets.add_argument("--query", default="")
    assets.add_argument("--category")
    assets.add_argument("--detailed-only", action="store_true")
    assets.add_argument("--limit", type=int, default=20)

    iglb = sub.add_parser(
        "import-glb", help="Convert an external .glb 3D model into geometry.json and register it."
    )
    iglb.add_argument("glb", type=Path, help="Path to uncompressed binary .glb file.")
    iglb.add_argument("--id", required=True, dest="asset_id", help="Unique asset_id to register.")
    iglb.add_argument("--name", help="Human-readable asset name.")
    iglb.add_argument("--category", default="object", help="Category tag (e.g. chair, mug, table).")
    iglb.add_argument(
        "--bbox",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="Optional target [x, y, z] dimensions in meters.",
    )
    iglb.add_argument("--mass", type=float, default=0.5, help="Mass in kg (default: 0.5).")
    iglb.add_argument(
        "--friction", type=float, default=0.65, help="Friction coefficient (default: 0.65)."
    )
    iglb.add_argument("--up-axis", choices=["auto", "Y", "Z"], default="auto")
    iglb.add_argument(
        "--collision-glb", type=Path, help="Optional convex-decomposed collision .glb file."
    )
    iglb.add_argument(
        "--copy-glb",
        action="store_true",
        help="Also copy the source .glb into data/assets/source/<id>/.",
    )

    plugins = sub.add_parser("plugins", help="Inspect Cordis plugin admission/exit configuration.")
    plugins.add_argument(
        "--cordis", type=Path, help="Cordis config path (default: config/cordis.toml)."
    )

    sft = sub.add_parser("export-sft", help="Export verified agent traces into SFT/RL JSONL.")
    sft.add_argument(
        "traces",
        nargs="+",
        type=Path,
        help="Trace JSON files or directories containing trace.json.",
    )
    sft.add_argument("--output", type=Path, required=True)
    sft.add_argument("--min-score", type=float, default=0.8)

    sp = sub.add_parser(
        "spatial-check", help="Zero-render analytical 3D coordinate & OBB collision check on XML."
    )
    sp.add_argument("xml", type=Path, help="Path to MuJoCo XML file.")
    sp.add_argument(
        "--crosscheck-mujoco",
        action="store_true",
        help="Also compare pairwise distances with MuJoCo.",
    )

    bm = sub.add_parser(
        "benchmark-xml",
        help="Generate multi-level XML-Spatial-Collision benchmark for S-Space probing.",
    )
    bm.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for samples.jsonl and manifest.json.",
    )
    bm.add_argument(
        "--per-level", type=int, default=30, help="Minimal-pair groups per difficulty level."
    )
    bm.add_argument("--seed", type=int, default=42)
    bm.add_argument("--levels", nargs="+", help="Explicit benchmark level names to generate.")
    bm.add_argument(
        "--all-levels",
        action="store_true",
        help="Generate all 4 benchmark levels including level4_multiscale_concave.",
    )
    bm.add_argument(
        "--no-compact-xml",
        action="store_true",
        help="Omit stripped compact_xml view from generated samples.",
    )
    bm.add_argument(
        "--near-tie-tol",
        type=float,
        default=0.02,
        help="Near-tie delta threshold in meters for denoising masks (default: 0.02).",
    )
    bm.add_argument(
        "--render-images",
        action="store_true",
        help="Also render PNG views for cross-modal S-Space alignment.",
    )
    bm.add_argument("--no-mujoco-crosscheck", action="store_true")

    sub.add_parser("mcp", help="Run zero-dependency MCP stdio plugin server for external agents.")

    st = sub.add_parser("studio", help="Launch Precision 3D Studio web UI for SceneFactory v2.")
    st.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    st.add_argument("--port", type=int, default=8788, help="Bind port (default: 8788).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "assemble-photo":
        from .core.photo import assemble_photo, reconstruct_photo

        catalog = AssetCatalog(args.assets) if args.assets else AssetCatalog()
        render = not args.no_render
        if args.infer:
            client = LLMClient(load_llm_config(args.llm_config))
            report = reconstruct_photo(
                args.image,
                client,
                catalog,
                args.output,
                max_turns=args.photo_turns,
                required_dynamic=args.require_dynamic,
                render=render,
            )
        else:
            layout = json.loads(args.layout.read_text(encoding="utf-8-sig"))
            report = assemble_photo(
                args.image,
                layout,
                args.output,
                catalog,
                args.require_dynamic,
                render=render,
            )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        renders_ok = bool(report.get("renders")) or not render or bool(report.get("render_error"))
        ok = (
            bool(report.get("settled_stable"))
            and not report.get("unconfirmed_supports")
            and "glb" in report
            and not report.get("glb_error")
            and not report.get("comparison_error")
            and not report.get("graph_error")
            and renders_ok
        )
        return 0 if ok else 2

    if args.command == "eval-photo":
        from .core.eval_photo import clone_llm_config_with_model, run_photo_benchmark

        catalog = AssetCatalog(args.assets) if args.assets else AssetCatalog()
        client_factory = None
        if args.layout_replay is None:
            cfg = clone_llm_config_with_model(load_llm_config(args.llm_config), args.model)

            def _make_client() -> LLMClient:
                return LLMClient(cfg)

            client_factory = _make_client
        summary = run_photo_benchmark(
            args.output,
            specs_dir=args.specs_dir,
            images_dir=args.images_dir,
            client_factory=client_factory,
            layout_dir=args.layout_replay,
            runs_per_image=args.runs,
            photo_turns=args.photo_turns,
            case_ids=args.case or None,
            render=not args.no_render,
            catalog=catalog,
        )
        print(
            json.dumps(
                {
                    "output_dir": str(args.output.resolve()),
                    "report_md": str((args.output / "REPORT.md").resolve()),
                    "mode": summary["mode"],
                    "model": summary["model"],
                    "overall": summary["overall"],
                    "cases": summary["cases"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "mcp":
        catalog = AssetCatalog(args.assets) if args.assets else AssetCatalog()
        return run_stdio_server(catalog=catalog)

    if args.command == "studio":
        return run_studio(host=args.host, port=args.port, assets_dir=args.assets)

    if args.command == "assets":
        catalog = AssetCatalog(args.assets) if args.assets else AssetCatalog()
        results = catalog.search(
            args.query,
            category=args.category,
            detailed_only=args.detailed_only,
            limit=args.limit,
        )
        print(
            json.dumps(
                {"total_catalog": len(catalog), "matches": results}, ensure_ascii=False, indent=2
            )
        )
        return 0

    if args.command == "import-glb":
        catalog = AssetCatalog(args.assets) if args.assets else AssetCatalog()
        bbox = (args.bbox[0], args.bbox[1], args.bbox[2]) if args.bbox else None
        entry = catalog.import_glb(
            args.glb,
            asset_id=args.asset_id,
            name=args.name,
            category=args.category,
            bbox_m=bbox,
            mass_kg=args.mass,
            friction=args.friction,
            up_axis=args.up_axis,
            collision_glb_path=args.collision_glb,
            copy_source_glb=args.copy_glb,
        )
        print(json.dumps({"imported": entry.to_summary()}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "plugins":
        path = args.cordis or _default_cordis_path()
        if path is None:
            print(json.dumps({"config": None, "plugins": []}, indent=2))
            return 0
        declarations = load_cordis_config(path)
        print(
            json.dumps({"config": str(path), "plugins": declarations}, ensure_ascii=False, indent=2)
        )
        return 0

    if args.command == "verify":
        xml = args.xml.read_text(encoding="utf-8")
        report = verify_mujoco_xml(
            xml,
            allow_static=args.allow_static,
            required_dynamic=tuple(args.require_dynamic),
            settle_steps=args.settle_steps,
            render=not args.no_render,
            render_dir=args.render_dir,
        )
        print(json.dumps(report.to_dict(include_base64=False), ensure_ascii=False, indent=2))
        return 0 if report.compiled and report.settled_stable else 2

    if args.command == "randomize":
        xml = args.xml.read_text(encoding="utf-8")
        variants, stats = randomize_xml(
            xml,
            count=args.count,
            seed=args.seed,
            xy_jitter_m=args.xy_jitter,
            yaw_jitter_deg=args.yaw_jitter,
            mass_scale_range=(args.mass_scale[0], args.mass_scale[1]),
            friction_scale_range=(args.friction_scale[0], args.friction_scale[1]),
        )
        args.output.mkdir(parents=True, exist_ok=True)
        written = []
        for var in variants:
            out_path = write_xml_atomic(
                args.output / f"variant_{var.index:03d}_seed{var.seed}.xml", var.xml
            )
            written.append(
                {
                    "index": var.index,
                    "seed": var.seed,
                    "path": str(out_path.resolve()),
                    "xml_sha256": var.xml_sha256,
                    "max_penetration_m": var.max_penetration_m,
                    "attempts_used": var.attempts_used,
                    "valid": var.valid,
                }
            )
        print(json.dumps({"stats": stats, "variants": written}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "export-sft":
        trace_files: list[Path] = []
        for entry in args.traces:
            if entry.is_dir():
                trace_files.extend(sorted(entry.rglob("trace.json")))
            elif entry.is_file():
                trace_files.append(entry)
        summary = export_sft_jsonl(trace_files, args.output, min_score=args.min_score)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "spatial-check":
        xml = args.xml.read_text(encoding="utf-8")
        analysis = analyze_xml_spatial(xml, crosscheck_mujoco=args.crosscheck_mujoco)
        print(json.dumps(analysis.to_dict(), ensure_ascii=False, indent=2))
        return 0 if analysis.assembly_valid else 2

    if args.command == "benchmark-xml":
        import inspect
        from . import spatial as spatial_mod

        catalog = AssetCatalog(args.assets) if args.assets else AssetCatalog()
        bm_kwargs: dict[str, object] = {
            "per_level": args.per_level,
            "seed": args.seed,
            "render_images": args.render_images,
            "crosscheck_mujoco": not args.no_mujoco_crosscheck,
            "catalog": catalog,
        }
        sig = inspect.signature(generate_xml_spatial_benchmark)
        if args.all_levels:
            all_lvls = getattr(
                spatial_mod,
                "ALL_BENCHMARK_LEVELS",
                (
                    "level1_flat",
                    "level2_nested",
                    "level3_rotated_multipart",
                    "level4_multiscale_concave",
                ),
            )
            bm_kwargs["levels"] = tuple(all_lvls)
        elif args.levels:
            bm_kwargs["levels"] = tuple(args.levels)
        if "include_compact_xml" in sig.parameters:
            bm_kwargs["include_compact_xml"] = not args.no_compact_xml
        if "near_tie_tol_m" in sig.parameters:
            bm_kwargs["near_tie_tol_m"] = args.near_tie_tol
        manifest = generate_xml_spatial_benchmark(args.output, **bm_kwargs)  # type: ignore[arg-type]
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    if args.command == "eval-baseline":
        catalog = AssetCatalog(args.assets) if args.assets else AssetCatalog()
        cfg = load_llm_config(args.llm_config)
        cordis_path = args.cordis or _default_cordis_path()
        report = run_baseline_evaluation(
            lambda: LLMClient(cfg),
            args.output,
            mode=args.mode,
            cordis_config=cordis_path,
            no_plugins=not args.with_plugins,
            max_turns=args.max_turns or (6 if args.mode == "naked" else 14),
            tier=args.tier,
            limit=args.limit,
            workers=args.workers,
            catalog=catalog,
        )
        print(
            json.dumps(
                {
                    "output_dir": str(args.output.resolve()),
                    "report_md": str((args.output / "REPORT.md").resolve()),
                    "model": report["model"],
                    "mode": report["mode"],
                    "cordis_plugins": report["cordis_plugins"],
                    "exposed_tools": report["exposed_tools"],
                    "overall": report["overall"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "generate":
        catalog = AssetCatalog(args.assets) if args.assets else AssetCatalog()
        cordis = CordisContext()
        cordis_path = None if args.no_plugins else (args.cordis or _default_cordis_path())
        apply_cordis_config(cordis, cordis_path, disable_all=args.no_plugins)
        client = LLMClient(load_llm_config(args.llm_config))
        agent = SceneAgent(
            client,
            catalog=catalog,
            cordis=cordis,
            max_turns=args.max_turns,
            mode=args.mode,
        )
        result = agent.run(
            args.prompt,
            images=args.image,
            allow_static=args.allow_static,
            required_dynamic=args.require_dynamic,
            output_dir=args.output,
            randomize_count=args.randomize,
            seed=args.seed,
        )
        print(
            json.dumps(
                {
                    "output_dir": str(result.output_dir),
                    "mode": args.mode,
                    "exposed_tools": result.trace.exposed_tools,
                    "xml_sha256": result.xml_sha256,
                    "compiled": result.verification.compiled,
                    "settled_stable": result.verification.settled_stable,
                    "score": result.verification.score,
                    "turns": result.trace.turns,
                    "variant_count": len(result.variants),
                    "cordis_plugins": [p["name"] for p in result.trace.cordis_plugins],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if result.verification.settled_stable else 2

    parser.print_help(sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
