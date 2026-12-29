# Changelog

## 0.2.0 - 2026-12-20

### Added (SceneFactory v2 — Scene-to-MJCF & Photo-to-3D Engine)

- **Standalone Static C++ `mjbin` Engine & Zero-Dependency Go `mjclient` SDK (`native/mjbin`, `go/mjclient`, `tests/test_mjbin_parity.py`, `.github/workflows/mjbin.yml`)**: single-file MuJoCo `3.3.7` physics binary (Windows `mjbin.exe` 3.59 MiB importing only OS `KERNEL32`/UCRT; Linux `musl` `mjbin-linux-amd64` with no `PT_INTERP`/`PT_DYNAMIC`) exposing `doctor` / `verify` / `settle` / `lift-check` / `randomize` / `spatial` / `step` / `render` (zero-OpenGL CPU Z-buffer rasterizer) plus `serve` NDJSON mode with in-memory `mjVFS` loading and `MjModel` LRU caching; pure-stdlib Go worker pool (64 MiB frames, context-timeout worker kill, transparent crash respawn, `FindBinary` discovery); Python↔C++ numerical parity suite with isolated empty-directory execution (skips cleanly when no binary is present); measured on i9-13980HX: cached `verify` `1.64 ms/op` single worker (`430x` vs Python subprocess CLI) and `5,290 ops/s` at 16-way Go concurrency, `step` `36,545 ops/s`; CI workflow building both static binaries, auditing linkage, and running Go + parity tests.
- **Tabletop Photo-to-Scene, Textured Y-Up GLB Roundtrip & Blind Photo Benchmark (`photo.py`, `eval_photo.py`, `preview_glb.py`, `image_ops.py`)**: deterministic & 1–3 turn VLM-reviewed tabletop photo reconstruction (`scene-factory assemble-photo` with `--layout` replay, `--infer`, and headless `--no-render`), general blind-reconstruction geometry & physics safeguards (auto foreground rigid anchor selection with ancestor-origin locking, 15-step 3D pinhole reprojection `fit_camera` width/center calibration, `bbox_norm`-authoritative multi-hop ray projection & apparent-size scaling, diagonal anti-clipping viewport guard, automatic `shape:*` main-vessel mesh upgrades via `AssetCatalog.rank_candidates`, oblique cup-on-saucer topology normalization, root static tabletop floor-clearance clamping, and curved-geom rolling friction with zero-damping true-equilibrium settling), evaluator-isolated blind Image-to-3D benchmark (`scene-factory eval-photo` backed by `docs/photo_eval_specs/01..03.json` with zero prompt leakage, `<=3`-hop directed physical support-chain auditing, and exact maximum-weight bipartite instance matching — advancing `01–03` blind `gpt-6.2-sol` evaluation from `0/3` baseline to `9/9` compile & settled physics stability live and `9/9 (100%)` overall pass across reassembled raw blind VLM plans), multi-view diagnostic rendering (`views/{main,left_30,right_30,topdown,reprojection_overlay}.png` via pure-stdlib `draw_bbox_comparison_overlay`), source-asset UV/normal/texture preservation in metre-scale Y-up `scene.glb` (`export_glb`) with reload pose verification (`verify_glb_roundtrip`), in-place content-preserving container replacement (`edit_object(action="replace")`), and isolated MuJoCo manipulation lift-separation checks (`verify_lift_separation`).
- **Zero-Dependency GLB Mesh Activation, Concave Vessel Cavities & 6-DoF Drop-and-Settle (`glb.py`, `assets.py`, `verifier.py`)**: pure-stdlib binary glTF 2.0 parser, vertex-clustering mesh decimator, top-down 2.5D heightfield cavity extractor, and 4-tier collision decomposition (`decomp_glb`, optional `coacd`, 16-sector `radial_concave_vessel` wedges, and greedy surface-voxel boxes), activating **43 high-fidelity multi-part mesh assets** (including all 4 YCB scans `bowl_001`, `plate_001`, `knife_001`, `mug_001`) and **9 concave vessels** across **48 active catalog assets** (51 registry records), paired with 3-stage quasi-static 6-DoF `settle_xml_poses` (`settle_scene`), `pack_inside` / `lean_on` placement, and local `edit_object` moves/removals.
- **Physics Review V2 Anti-Cheat & SFT Eligibility Gate (`verifier.py`, `trace.py`)**: tightened penetration tolerance to `5 mm`, added `mj_geomDistance` independent static-fixture interpenetration auditing (`static_overlaps`), last-8-step loaded directional support confirmation (`support_pairs`), mandatory dynamic body retention (`declared_movable` / `--require-dynamic` / `--allow-static`), and `physics_review_version = 2` `training_eligible` gating in `export-sft` and Studio.
- **Native Multimodal Scene-to-MJCF Agent (`scene_factory.core`)**: zero-dependency OpenAI-compatible VLM/LLM tool-calling loop (`full` mode with **10 orthogonal tools** and `naked` mode with pure `write_xml`/`edit_xml` file editing), content-addressed `FragmentCache`, automatic multi-turn superseded render compaction, and SFT/RL-ready `scene_factory.agent_trace.v2` exporter (`export-sft`).
- **Cordis-Style Reversible Plugin Microkernel (`scene_factory.cordis`)**: disposable `PluginScope` lifecycle governed by `config/cordis.toml` (`added_for_model` + `exit_criteria`), shipping mode-aware `mjcf_prompt_hints`, zero-render `xml_spatial_hint` (SE(3) + OBB collision/floating + camera S-Space ordering), and `xml_safety_guard`.
- **Zero-Render Analytical Spatial Solver & 4-Level S-Space Benchmark v2 (`scene_factory.spatial`)**: pure-Python MJCF `<default class>` / `childclass` inheritance, `<worldbody>` static fixtures, nested SE(3) kinematics, exact analytical sphere/cylinder signed distance + 15-axis 3D OBB Separating Axis Theorem (SAT), rotated support-footprint containment, 4-level minimal-pair `benchmark-xml` v2 (adding `level4_multiscale_concave`, continuous coordinate & signed-distance prompts, world/camera vertical frame disambiguation, stripped `compact_xml`, and `<2 cm` near-tie denoising masks), and 6D S-Space probing/steering (`sspace_probe`).
- **Two-Stage Joint + Annealed Gibbs Randomizer (`randomize_xml`)**: single-compile `MjModel` parameter patching (`mj_setConst + mj_resetData + mj_forward`) with coordinate-wise annealed Gibbs fallback for high-density scenes, `euler`/`axisangle`-safe quaternion composition, elevated support-surface boundary retention, and pure-Python OBB fallback.
- **5-Tier 19-Task Scene-to-MJCF Benchmark (`eval-baseline`)**: offline collision rate, floating/out-of-bounds/scale plausibility, settling stability, and S-Space cross-modal alignment evaluator (with the frozen 4-tier 16-task 96-run baseline documented in `docs/BASELINE_EVALUATION.md`, plus Tier 5 concave vessel packing & leaning utensil tasks).
- **Precision 3D Studio, 14-Command CLI & 8-Tool Zero-Dependency MCP Server**: browser-based Three.js + MuJoCo workspace (`scene-factory studio`), 14 CLI subcommands (including `assemble-photo`, `eval-photo`, and `import-glb`), and JSON-RPC 2.0 stdio MCP server (`scene-factory mcp` exposing `search_assets`, `import_glb_asset`, `compose_assets_xml`, `spatial_check_xml`, `verify_mujoco_xml`, `randomize_mujoco_xml`, `export_scene_glb`, and `assemble_photo_scene`).

### Changed

- Promoted `v2` architecture to `main` and archived the legacy v1 sandbox, Isaac Sim / Franka runtime, assembly recipes, and web queue under `archive/v1/` (and branch `v1-archive` / tag `v0.1-sandbox-archive`).
- Bundled `registry.jsonl`, all **43** multi-part `geometry.json` + `SOURCE.json` manifests (including normalized `data/assets/source/mug_001`), and `cordis.toml` into standalone wheels with out-of-tree path resolution, and synchronized `uv.lock` to `0.2.0`.

## 0.1-archive (Legacy Sandbox Snapshot)

### Added

- a read-only `scene_factory.world_state.v1` view (`build_world_state`,
  `SceneFactoryEnv.world_state`, `RuntimeSession.world_state`, and HTTP
  `GET /v1/sessions/{id}/world-state`) plus closed-loop Franka mug skills with
  contact-force-regulated gripping, headless `mug_physics.kit`, and verified
  same-episode failure recovery on the reference Isaac Sim 6.0.1.0 YCB mug slice.

- a three-tier dessert display recipe with four authored dessert assets, a
  build tool, scene validation and a web preview entry.

- recorded assembly fixtures and trial audits for peg-in-socket and 20/50/100
  object room assemblies, with fixture path mappings so old absolute paths
  resolve on another machine.

- a MuJoCo worker pool, measured incremental compilation with a four-way
  comparison, Isaac runtime packages with full-object and contact observations,
  online assembly criteria and a JEV decision adapter. Linux GPU runs and real
  JEV training stay marked as not executed.

- eleven original kitchen/dining USD and GLB assets with shared mesh geometry,
  authored convex collision parts, real contact/drop QA and portable MuJoCo
  meshes; three recipes add shelf containment, chairs around tables and explicit
  reserved corridors with independent validation and web previews.

- web Franka acceptance queue with persistent job status, verified read-only
  history, per-case physics/task results, and recorded-state trajectory replay.

- generated kitchen single-mug layouts can be screened, frozen at submission,
  and executed as source-bound Franka lift/place tasks in the same web queue.

- structured table-edge cup scenarios with measured support clearances, current
  task and pause consequences; advisory LLM priority decisions through the CLI
  and web UI preserve the distinction between motion assumptions and physics evidence.

- opt-in Franka controller settings with strict finite-value validation, active
  drive-gain readback, and separate tracking/hold recipes for paired comparisons
  against unchanged baseline layouts and task success conditions.

- sequential Isaac acceptance for paired sampled mug-lift/place candidates,
  source and asset fingerprints, real settling/contact/state traces, independently
  recomputed quality, offline validation, resumable batches and a Chinese results
  preview; Windows launcher/worker identity is verified through the live process tree.

- nine authored household GLB visuals for living-room and entry clutter, with
  reproducible Blender generation, hashes and packaged source metadata.

- Blender cases include a Windows one-click generator and usage instructions;
  the web can generate and download a texture-packed .blend file and include it
  in the case ZIP, with executable discovery for running and common installations.

- configuration-grouped candidate splits that keep shared initial layouts together
  across tasks, plus verified selected-artifact export and an offline HTML preview.

- stratified sampling plans with bounded candidate pools, quality quotas,
  region filtering, cross-stratum deduplication, coverage reports and resumable
  collection generation; candidate datasets retain their existing v1 contract.

- separate mug-lift and pick-and-place data recipes with seeded start positions
  outside the placement target; fixed robot acceptance recipes remain available.

- offline layered scene quality reports, dataset quality selection, failure
  taxonomy, coverage statistics and opt-in exact-layout deduplication; physics
  and task checks remain explicitly unverified, with existing v1 datasets supported.

- MuJoCo MJCF export and a lazy MuJoCo environment backend;
- portable scene bundles with artifact hashes, asset metadata and local GLB
  visual files;
- a Three.js WebGL scene preview with bounding-box fallback;
- eight CC0 furniture and kitchen visual assets with source manifests and
  notices.
- a 17-object after-cooking kitchen slice with seven additional CC0 appliance,
  cookware, food and utensil meshes.

### Changed

- core CI now runs on Ubuntu and Windows with Python 3.12; Windows checks
  include artifact builds and a fresh wheel installation outside the checkout.
- release documentation records the published v0.1.0 tag and GitHub artifacts
  separately from current development changes and next-release readiness.

- detailed prompts use semantic parsing even when fast templates are enabled;
  parser context and cache keys include asset capabilities. Intent compilation
  preserves counts, colors and entry regions, and the sofa seat uses measured height.

- generated Blender files open with a framed material preview and hidden helper
  overlays; transform holders remain available for editing and lights for rendering.

- visual models now share the collision proxy's centered bottom anchor; top
  supports fit their registered dimensions in web, scene bundles and Blender
  cases, and the kitchen counter depth encloses its declared support surface.

- layout sampling exhaustion retries bounded full layouts while preserving
  selected assets and fixtures; retries constrain regional sampling to usable
  support bounds, and previously successful layouts keep their original output.

- scene builds and the Web UI export MJCF by default;
- `SceneFactoryEnv` selects the MuJoCo backend by default, while explicit
  `DryRunBackend` use remains dependency-free;
- documentation and release artifact checks now describe the visual-asset and
  MuJoCo workflow boundaries.
- Three.js visual assets now use documented axis transforms, uniform scaling and
  bottom alignment; the kitchen preview includes walls, backsplash and lighting.

## 0.1.0 - 2026-08-28

Published as an early developer release on
[GitHub](https://github.com/Yokiil/scene-factory/releases/tag/v0.1.0).
Features listed under `Unreleased` belong to the current development branch and
are not included in the published v0.1.0 artifacts.

### Added

- deterministic household scene generation from recipes and external intents;
- reproducible batch datasets with validation and reproduction checks;
- articulated asset metadata and symbolic interaction planning;
- dry-run interaction execution and execution trace validation;
- executor capability inspection and core conformance reporting;
- a documented public Python API, runnable examples, and clean-install smoke coverage.

### Status

- Pure-Python SDK workflows are available without Isaac Sim, GPU, NumPy, or a
  network connection.
- Reference Isaac Sim 6.0.1 Franka and RGB-D acceptance passes are recorded for
  the official Local Assets environment; these checks remain environment-specific
  and are separate from the portable SDK release checks.
- Git tag `v0.1.0` and its GitHub Release were published on 2026-08-28, with
  `scene_factory-0.1.0-py3-none-any.whl`, `scene_factory-0.1.0.tar.gz`,
  `RELEASE_MANIFEST.json`, and `SHA256SUMS.txt` attached.
- As checked on 2026-10-07, PyPI has no `scene-factory` project listing; install
  the published wheel from the GitHub Release or build the current source.
