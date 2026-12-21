"""Lightweight asset catalog and high-fidelity MuJoCo MJCF fragment builder.

Reads the existing repository asset library (`data/assets/registry.jsonl` and
verified multi-part `geometry.json` meshes) with zero dependency on legacy v1
compilation pipelines.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .glb import convert_glb_to_geometry


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")

# Bilingual aliases to help both Chinese and English queries hit local assets.
_QUERY_ALIASES: dict[str, tuple[str, ...]] = {
    "杯": ("mug", "cup"),
    "马克杯": ("mug",),
    "碗": ("bowl",),
    "盘": ("plate", "dish"),
    "瓶": ("bottle",),
    "盒": ("box",),
    "桌": ("table", "coffee_table", "dining_table"),
    "餐桌": ("dining_table", "table"),
    "茶几": ("coffee_table",),
    "椅": ("chair",),
    "沙发": ("sofa",),
    "柜": ("cabinet", "side_cabinet", "kitchen_cabinet"),
    "架": ("shelf", "storage_shelf", "stand"),
    "台面": ("counter", "kitchen_counter"),
    "岛台": ("island", "kitchen_island"),
    "锅": ("pot", "frying_pan"),
    "刀": ("knife", "kitchen_knife"),
    "砧板": ("cutting_board",),
    "微波炉": ("microwave",),
    "炉": ("stove", "electric_stove"),
    "水壶": ("kettle", "electric_kettle"),
    "蛋糕": ("cake", "cupcake", "dessert"),
    "甜点": ("dessert", "cake", "stand"),
    "遥控器": ("remote", "remote_control"),
    "抱枕": ("cushion",),
    "靠垫": ("cushion",),
    "零食": ("snack", "snack_bag"),
    "背包": ("backpack",),
    "鞋": ("shoe",),
    "钥匙": ("key", "keys"),
    "凳": ("bench", "entry_bench"),
    "苹果": ("apple",),
    "牛油果": ("avocado",),
    "勺": ("spoon", "wooden_spoon"),
    "纸巾": ("tissue",),
}


def default_assets_dir() -> Path:
    """Resolve `data/assets` from env override, source checkout, or installed wheel."""
    env_dir = os.environ.get("SCENE_FACTORY_ASSETS_DIR", "").strip()
    if env_dir:
        env_path = Path(env_dir)
        if (env_path / "registry.jsonl").is_file():
            return env_path
    here = Path(__file__).resolve()
    candidates = [
        *(parent / "data" / "assets" for parent in here.parents),
        Path(sys.prefix) / "share" / "scene-factory" / "data" / "assets",
        Path(sys.base_prefix) / "share" / "scene-factory" / "data" / "assets",
        *(parent / "share" / "scene-factory" / "data" / "assets" for parent in here.parents),
    ]
    for candidate in candidates:
        if (candidate / "registry.jsonl").is_file():
            return candidate
    raise FileNotFoundError("could not locate data/assets/registry.jsonl")


def _fmt_nums(values: Any) -> str:
    return " ".join(f"{float(v):.9g}" for v in values)


def sanitize_mjcf_name(value: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", value.strip()).strip("_.-")
    return cleaned or "object"


def yaw_deg_to_quat_wxyz(yaw_deg: float) -> tuple[float, float, float, float]:
    half = math.radians(float(yaw_deg)) / 2.0
    return (math.cos(half), 0.0, 0.0, math.sin(half))


@dataclass(frozen=True)
class AssetEntry:
    """Compact, simulator-ready view of one library asset."""

    asset_id: str
    name: str
    category: str
    bbox_m: tuple[float, float, float]
    mass_kg: float
    friction: float
    primitive: str = "box"
    color: tuple[float, float, float] = (0.7, 0.7, 0.7)
    collision_enabled: bool = True
    status: str = "validated"
    tags: tuple[str, ...] = ()
    support_surfaces: tuple[dict[str, Any], ...] = ()
    cavity: dict[str, Any] | None = None
    has_mesh_geometry: bool = False
    geometry_sha256: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "asset_id": self.asset_id,
            "name": self.name,
            "category": self.category,
            "bbox_m": list(self.bbox_m),
            "mass_kg": self.mass_kg,
            "friction": self.friction,
            "primitive": self.primitive,
            "color_rgb": list(self.color),
            "has_detailed_mesh": self.has_mesh_geometry,
            "support_surfaces": [
                {
                    "name": s.get("name", "top"),
                    "center_m": s.get("center"),
                    "size_m": s.get("size"),
                }
                for s in self.support_surfaces
            ],
            "tags": list(self.tags),
        }
        if self.cavity is not None:
            out["cavity"] = self.cavity
        return out


class AssetCatalog:
    """Read-only catalog over `data/assets/registry.jsonl` and local mesh geometry."""

    def __init__(self, assets_dir: str | Path | None = None) -> None:
        self.assets_dir = Path(assets_dir) if assets_dir else default_assets_dir()
        self.registry_path = self.assets_dir / "registry.jsonl"
        self._entries: dict[str, AssetEntry] = {}
        self._mesh_cache: dict[str, list[dict[str, Any]] | None] = {}
        self._load()

    def _load(self) -> None:
        if not self.registry_path.is_file():
            raise FileNotFoundError(f"asset registry not found: {self.registry_path}")
        for line in self.registry_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            if raw.get("status") == "rejected":
                continue
            asset_id = str(raw["asset_id"])
            bbox = tuple(float(v) for v in raw.get("bbox_m", (0.1, 0.1, 0.1)))
            color = tuple(float(v) for v in raw.get("color", (0.7, 0.7, 0.7)))
            mass = float(
                raw.get("mass") if raw.get("mass") is not None else raw.get("mass_kg", 0.5)
            )
            friction = float(
                raw.get("friction")
                if raw.get("friction") is not None
                else raw.get("static_friction", 0.6)
            )
            surfaces = tuple(raw.get("support_surface") or raw.get("support_surfaces") or ())
            src_folder = self.assets_dir / "source" / asset_id
            geom_path = src_folder / "geometry.json"
            glb_candidates = sorted(src_folder.glob("*.glb")) if src_folder.is_dir() else []
            geom_sha = ""
            cavity_meta: dict[str, Any] | None = (
                raw.get("cavity") if isinstance(raw.get("cavity"), dict) else None
            )
            if geom_path.is_file():
                gbytes = geom_path.read_bytes()
                geom_sha = hashlib.sha256(gbytes).hexdigest()
                if cavity_meta is None:
                    try:
                        gjson = json.loads(gbytes.decode("utf-8"))
                        if isinstance(gjson.get("cavity"), dict):
                            cavity_meta = gjson["cavity"]
                    except Exception:
                        pass
            elif glb_candidates:
                geom_sha = hashlib.sha256(glb_candidates[0].read_bytes()).hexdigest()
            self._entries[asset_id] = AssetEntry(
                asset_id=asset_id,
                name=str(raw.get("name", asset_id)),
                category=str(raw.get("category", "object")),
                bbox_m=(bbox[0], bbox[1], bbox[2]),
                mass_kg=max(mass, 1e-4),
                friction=max(friction, 0.0),
                primitive=str(raw.get("primitive") or "box").lower(),
                color=(color[0], color[1], color[2]),
                collision_enabled=bool(raw.get("collision_enabled", True)),
                status=str(raw.get("status", "validated")),
                tags=tuple(str(t) for t in raw.get("tags", ())),
                support_surfaces=surfaces,
                cavity=cavity_meta,
                has_mesh_geometry=geom_path.is_file() or bool(glb_candidates),
                geometry_sha256=geom_sha,
                raw=raw,
            )

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, asset_id: str) -> AssetEntry:
        if asset_id.startswith("shape:"):
            # Inline dimensions are part of the fragment cache key. No registry writes.
            _, kind, dims = asset_id.split(":")
            xyz = tuple(float(v) for v in dims.split("x"))
            if (
                kind not in {"box", "ellipsoid", "cylinder"}
                or len(xyz) != 3
                or not all(math.isfinite(x) and 0 < x <= 20 for x in xyz)
            ):
                raise ValueError(
                    "Use shape:box|ellipsoid|cylinder:WxDxH with full extents in meters"
                )
            if kind == "cylinder":
                if not math.isclose(xyz[0], xyz[1], rel_tol=0.02, abs_tol=0.0001):
                    raise ValueError(
                        "cylinder diameters differ by >2%; use equal diameters or a mesh"
                    )
                diameter = (xyz[0] + xyz[1]) / 2
                xyz = (diameter, diameter, xyz[2])
            return AssetEntry(
                asset_id,
                kind,
                "custom",
                xyz,
                max(0.001, math.prod(xyz) * 450),
                0.8,
                primitive=kind,
                status="proxy",
            )
        if asset_id not in self._entries:
            raise KeyError(f"unknown asset_id: {asset_id!r}")
        return self._entries[asset_id]

    def list_all(self) -> list[AssetEntry]:
        return [self._entries[key] for key in sorted(self._entries)]

    def search(
        self,
        query: str = "",
        *,
        category: str | None = None,
        detailed_only: bool = False,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        """Rank local assets by keyword, Chinese/English aliases, and mesh fidelity."""
        terms = [t for t in re.split(r"[\s,;/，、]+", query.strip().lower()) if t]
        expanded: set[str] = set(terms)
        for zh, aliases in _QUERY_ALIASES.items():
            if zh in query:
                expanded.update(aliases)

        scored: list[tuple[int, str, AssetEntry]] = []
        for entry in self._entries.values():
            if category and entry.category.lower() != category.lower():
                continue
            if detailed_only and not entry.has_mesh_geometry:
                continue
            haystack = " ".join(
                (entry.asset_id, entry.name, entry.category, " ".join(entry.tags))
            ).lower()
            score = 0
            if not expanded:
                score = 2 if entry.has_mesh_geometry else 1
            else:
                for token in expanded:
                    if token == entry.asset_id.lower() or token == entry.category.lower():
                        score += 6
                    elif token in haystack:
                        score += 3
                if score == 0:
                    continue
                if entry.has_mesh_geometry:
                    score += 2
            scored.append((score, entry.asset_id, entry))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [entry.to_summary() for _, _, entry in scored[: max(1, min(limit, 50))]]

    def source_glb_info(self, asset_id: str) -> tuple[Path, dict[str, Any]] | None:
        """Return `(source_glb_path, source_manifest)` when a raw `.glb` exists on disk."""
        if asset_id.startswith("shape:") or asset_id not in self._entries:
            return None
        folder = self.assets_dir / "source" / asset_id
        if not folder.is_dir():
            return None
        glbs = sorted(folder.glob("*.glb"))
        if not glbs:
            return None
        manifest: dict[str, Any] = {}
        src_json = folder / "SOURCE.json"
        if src_json.is_file():
            try:
                manifest = json.loads(src_json.read_text(encoding="utf-8"))
            except Exception:
                manifest = {}
        pref_name = manifest.get("source_geometry")
        chosen = (
            folder / str(pref_name)
            if pref_name and (folder / str(pref_name)).is_file()
            else glbs[0]
        )
        return chosen, manifest

    def rank_candidates(
        self,
        query: str = "",
        *,
        category: str | None = None,
        target_bbox_m: Sequence[float] | None = None,
        require_cavity: bool | None = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Rank up to `top_k` local candidate assets by semantics, 3D aspect, size, mesh fidelity & cavity."""
        k_lim = max(1, min(int(top_k), 20))
        terms = [t for t in re.split(r"[\s,;/，、_-]+", query.strip().lower()) if t]
        expanded: set[str] = set(terms)
        for zh, aliases in _QUERY_ALIASES.items():
            if zh in query:
                expanded.update(aliases)
        cat_norm = category.strip().lower() if category and category.strip() else None
        if cat_norm:
            expanded.add(cat_norm)
            for zh, aliases in _QUERY_ALIASES.items():
                if zh in cat_norm:
                    expanded.update(aliases)

        tgt_dims: tuple[float, float, float] | None = None
        if target_bbox_m is not None:
            if len(target_bbox_m) != 3 or not all(
                math.isfinite(float(v)) and float(v) > 0 for v in target_bbox_m
            ):
                raise ValueError("target_bbox_m must be 3 positive finite floats [Wx, Dy, Hz]")
            tgt_dims = (float(target_bbox_m[0]), float(target_bbox_m[1]), float(target_bbox_m[2]))

        pool = list(self._entries.values())
        if require_cavity is True:
            cav_only = [e for e in pool if e.cavity is not None]
            if cav_only:
                pool = cav_only
        elif require_cavity is False:
            non_cav = [e for e in pool if e.cavity is None]
            if non_cav:
                pool = non_cav

        candidates: list[tuple[float, str, dict[str, Any]]] = []
        for entry in pool:
            e_cat = entry.category.lower()
            e_id = entry.asset_id.lower()
            hay_tokens = set(
                re.split(
                    r"[\s,;/，、_-]+",
                    " ".join(
                        (entry.asset_id, entry.name, entry.category, " ".join(entry.tags))
                    ).lower(),
                )
            )
            cat_exact = bool(cat_norm and e_cat == cat_norm)
            sem_hits = 0.0
            strong_sem = cat_exact
            if expanded:
                for tok in expanded:
                    if tok == e_id or tok == e_cat:
                        sem_hits += 3.0
                        strong_sem = True
                    elif tok in hay_tokens:
                        sem_hits += 1.6
                        strong_sem = True
                    elif any(
                        tok in ht or ht in tok
                        for ht in hay_tokens
                        if len(ht) >= 3 and len(tok) >= 3
                    ):
                        sem_hits += 0.8
                sem_score = min(1.0, sem_hits / max(2.5, len(expanded) * 1.2))
            else:
                sem_score = 1.0 if cat_exact else 0.5
                strong_sem = True if cat_norm is None else cat_exact

            aspect_err: float | None = None
            size_rel_err: float | None = None
            rec_scale = 1.0
            geom_score = 0.65
            if tgt_dims is not None:
                ex0, ex1 = sorted((entry.bbox_m[0], entry.bbox_m[1]))
                ez = entry.bbox_m[2]
                tx0, tx1 = sorted((tgt_dims[0], tgt_dims[1]))
                tz = tgt_dims[2]
                es = max(ex0 + ex1 + ez, 1e-6)
                ts = max(tx0 + tx1 + tz, 1e-6)
                aspect_err = (
                    abs(ex0 / es - tx0 / ts)
                    + abs(ex1 / es - tx1 / ts)
                    + 1.5 * abs(ez / es - tz / ts)
                )
                aspect_score = max(0.0, 1.0 - aspect_err / 0.75)

                log_diffs = [
                    abs(math.log(max(ex0, 1e-5) / max(tx0, 1e-5))),
                    abs(math.log(max(ex1, 1e-5) / max(tx1, 1e-5))),
                    abs(math.log(max(ez, 1e-5) / max(tz, 1e-5))),
                ]
                mean_log = sum(log_diffs) / 3.0
                size_score = math.exp(-1.35 * mean_log)
                size_rel_err = max(
                    abs(ex0 - tx0) / max(tx0, 1e-5),
                    abs(ex1 - tx1) / max(tx1, 1e-5),
                    abs(ez - tz) / max(tz, 1e-5),
                )
                rec_scale = round(
                    (math.prod(tgt_dims) / max(math.prod(entry.bbox_m), 1e-9)) ** (1.0 / 3.0),
                    4,
                )
                geom_score = 0.55 * aspect_score + 0.45 * size_score

            mesh_bonus = 0.18 if entry.has_mesh_geometry else 0.0
            cav_ok = require_cavity is None or (entry.cavity is not None) == require_cavity
            cav_bonus = (
                0.16
                if (require_cavity is True and entry.cavity is not None)
                else (0.0 if cav_ok else -0.35)
            )
            cat_bonus = 0.32 if cat_exact else (0.0 if cat_norm is None else -0.12)

            total = 0.42 * sem_score + 0.36 * geom_score + mesh_bonus + cav_bonus + cat_bonus

            notes: list[str] = []
            if cat_norm and not cat_exact:
                notes.append(f"category substitute ({entry.category!r} for {cat_norm!r})")
            elif (query.strip() or cat_norm) and not strong_sem:
                notes.append("no exact semantic match in local catalog; ranked by geometry/cavity")
            if not entry.has_mesh_geometry:
                notes.append("primitive proxy without detailed mesh")
            if not cav_ok:
                notes.append("cavity requirement mismatch")
            if aspect_err is not None and aspect_err > 0.24:
                notes.append(f"aspect ratio differs (aspect_error={aspect_err:.3f})")
            if size_rel_err is not None and size_rel_err > 0.35:
                notes.append(
                    f"size differs by {size_rel_err * 100:.0f}% (recommended scale={rec_scale}x)"
                )

            item = entry.to_summary()
            item.update(
                score=round(total, 4),
                aspect_error=None if aspect_err is None else round(aspect_err, 4),
                size_rel_error=None if size_rel_err is None else round(size_rel_err, 4),
                recommended_scale=rec_scale,
                approximate_substitute=bool(notes),
                substitute_note="; ".join(notes),
            )
            candidates.append((total, entry.asset_id, item))

        candidates.sort(key=lambda row: (-row[0], row[1]))
        return [row[2] for row in candidates[:k_lim]]

    def load_mesh_parts(self, asset_id: str) -> list[dict[str, Any]] | None:
        """Load verified multi-part geometry (`geometry.json` or on-the-fly `.glb` conversion)."""
        if asset_id.startswith("shape:"):
            return None
        if asset_id in self._mesh_cache:
            return self._mesh_cache[asset_id]
        folder = self.assets_dir / "source" / asset_id
        geom_path = folder / "geometry.json"
        if geom_path.is_file():
            data = geom_path.read_bytes()
            source_path = folder / "SOURCE.json"
            if source_path.is_file():
                manifest = json.loads(source_path.read_text(encoding="utf-8"))
                expected = manifest.get("geometry_sha256")
                if expected and hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"geometry_sha256 mismatch for asset {asset_id!r}")
            parts = json.loads(data).get("parts", [])
            self._mesh_cache[asset_id] = parts or None
            return self._mesh_cache[asset_id]

        # On-the-fly fallback for raw `.glb` folders without a pre-baked `geometry.json`.
        glbs = sorted(folder.glob("*.glb")) if folder.is_dir() else []
        if not glbs:
            self._mesh_cache[asset_id] = None
            return None
        entry = self.get(asset_id)
        col_glbs = (
            sorted((folder / "collision").glob("*.glb")) if (folder / "collision").is_dir() else []
        )
        payload, _ = convert_glb_to_geometry(
            glbs[0],
            target_bbox_m=entry.bbox_m,
            up_axis="auto",
            fallback_color=entry.color,
            collision_glb_path=col_glbs[0] if col_glbs else None,
            support_surfaces=entry.support_surfaces,
        )
        parts = payload.get("parts", [])
        self._mesh_cache[asset_id] = parts or None
        return self._mesh_cache[asset_id]

    def import_glb(
        self,
        glb_path: str | Path,
        *,
        asset_id: str,
        name: str | None = None,
        category: str = "object",
        bbox_m: tuple[float, float, float] | None = None,
        mass_kg: float = 0.5,
        friction: float = 0.65,
        color: tuple[float, float, float] = (0.72, 0.72, 0.72),
        up_axis: str = "auto",
        scale_mode: str = "auto",
        collision_glb_path: str | Path | None = None,
        support_surfaces: Sequence[dict[str, Any]] = (),
        tags: Sequence[str] = ("imported_glb",),
        copy_source_glb: bool = False,
        max_visual_tris: int = 800,
    ) -> AssetEntry:
        """Convert an external `.glb` 3D model into `geometry.json` and register it in this catalog."""
        src_glb = Path(glb_path).resolve()
        if not src_glb.is_file():
            raise FileNotFoundError(f"GLB file not found: {src_glb}")
        clean_id = sanitize_mjcf_name(asset_id)
        payload, meta = convert_glb_to_geometry(
            src_glb,
            target_bbox_m=bbox_m,
            up_axis=up_axis,
            scale_mode=scale_mode,
            fallback_color=color,
            collision_glb_path=collision_glb_path,
            support_surfaces=support_surfaces,
            max_visual_tris=max_visual_tris,
        )
        resolved_bbox = tuple(float(v) for v in meta["bbox_m"])
        folder = self.assets_dir / "source" / clean_id
        folder.mkdir(parents=True, exist_ok=True)
        if copy_source_glb and src_glb != (folder / "visual.glb").resolve():
            (folder / "visual.glb").write_bytes(src_glb.read_bytes())

        geom_bytes = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        geom_sha = hashlib.sha256(geom_bytes).hexdigest()
        tmp_geom = folder / "geometry.json.tmp"
        tmp_geom.write_bytes(geom_bytes)
        tmp_geom.replace(folder / "geometry.json")

        source_manifest: dict[str, Any] = {}
        source_file = folder / "SOURCE.json"
        if source_file.is_file():
            try:
                source_manifest = json.loads(source_file.read_text(encoding="utf-8"))
            except Exception:
                source_manifest = {}
        source_manifest.update(
            {
                "asset_id": clean_id,
                "source_geometry": src_glb.name,
                "sha256": hashlib.sha256(src_glb.read_bytes()).hexdigest(),
                "geometry_sha256": geom_sha,
                "bbox_m": list(resolved_bbox),
                "glb_conversion": meta,
            }
        )
        tmp_src = folder / "SOURCE.json.tmp"
        tmp_src.write_text(
            json.dumps(source_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        tmp_src.replace(source_file)

        # Upsert into registry.jsonl atomically.
        existing_lines: list[dict[str, Any]] = []
        if self.registry_path.is_file():
            for line in self.registry_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    existing_lines.append(json.loads(line))
        record = {
            "asset_id": clean_id,
            "name": name or clean_id.replace("_", " ").title(),
            "category": category,
            "bbox_m": list(resolved_bbox),
            "mass_kg": float(mass_kg),
            "friction": float(friction),
            "primitive": "mesh",
            "color": [round(float(c), 4) for c in color],
            "collision_enabled": True,
            "status": "validated",
            "tags": list(tags),
            "support_surfaces": list(support_surfaces),
        }
        replaced = False
        for i, row in enumerate(existing_lines):
            if row.get("asset_id") == clean_id:
                merged = {**row, **record}
                existing_lines[i] = merged
                record = merged
                replaced = True
                break
        if not replaced:
            existing_lines.append(record)
        tmp_reg = self.registry_path.with_suffix(".jsonl.tmp")
        tmp_reg.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in existing_lines) + "\n",
            encoding="utf-8",
        )
        tmp_reg.replace(self.registry_path)

        self._mesh_cache.pop(clean_id, None)
        self._entries.clear()
        self._load()
        return self.get(clean_id)

    def build_mjcf_fragment(
        self,
        asset_id: str,
        *,
        name: str,
        pos: tuple[float, float, float],
        quat_wxyz: tuple[float, float, float, float] | None = None,
        yaw_deg: float = 0.0,
        dynamic: bool = True,
        scale: float = 1.0,
        mass_kg: float | None = None,
        friction: float | None = None,
        rgba: tuple[float, float, float, float] | None = None,
    ) -> tuple[list[ET.Element], ET.Element, bool]:
        """Build MuJoCo `<mesh>` asset elements and one `<body/>` element.

        Returns `(asset_elements, body_element, uses_detailed_mesh)`.
        """
        entry = self.get(asset_id)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be positive and finite")
        body_name = sanitize_mjcf_name(name)
        quat = quat_wxyz if quat_wxyz is not None else yaw_deg_to_quat_wxyz(yaw_deg)
        norm = math.sqrt(sum(float(v) ** 2 for v in quat))
        if norm <= 0 or not math.isfinite(norm):
            raise ValueError("quaternion must be finite and non-zero")
        quat = tuple(float(v) / norm for v in quat)

        eff_mass = float(mass_kg) if mass_kg is not None else entry.mass_kg * (scale**3)
        eff_friction = float(friction) if friction is not None else entry.friction
        if not math.isfinite(eff_mass) or eff_mass <= 0:
            raise ValueError("mass_kg must be finite and positive")
        if not math.isfinite(eff_friction) or eff_friction < 0:
            raise ValueError("friction must be finite and non-negative")

        bbox = tuple(dim * scale for dim in entry.bbox_m)
        body = ET.Element(
            "body",
            {"name": body_name, "pos": _fmt_nums(pos), "quat": _fmt_nums(quat)},
        )
        if dynamic:
            ET.SubElement(body, "freejoint", {"name": f"joint__{body_name}"})

        parts = self.load_mesh_parts(asset_id)
        asset_elems: list[ET.Element] = []
        if parts:
            if dynamic:
                inertia = (
                    eff_mass * (bbox[1] ** 2 + bbox[2] ** 2) / 12.0,
                    eff_mass * (bbox[0] ** 2 + bbox[2] ** 2) / 12.0,
                    eff_mass * (bbox[0] ** 2 + bbox[1] ** 2) / 12.0,
                )
                ET.SubElement(
                    body,
                    "inertial",
                    {
                        "pos": "0 0 0",
                        "mass": _fmt_nums((eff_mass,)),
                        "diaginertia": _fmt_nums(inertia),
                    },
                )
            for idx, part in enumerate(parts):
                role = str(part.get("role", "both")).lower()
                is_visual_only = role == "visual"
                is_collision_only = role == "collision"
                mesh_name = f"mesh__{body_name}_{idx}"
                verts = [[float(c) * scale for c in v] for v in part["vertices"]]
                tris = [
                    (face[0], face[i], face[i + 1])
                    for face in part["faces"]
                    for i in range(1, len(face) - 1)
                ]
                asset_elems.append(
                    ET.Element(
                        "mesh",
                        {
                            "name": mesh_name,
                            "vertex": _fmt_nums(c for v in verts for c in v),
                            "face": " ".join(str(i) for tri in tris for i in tri),
                        },
                    )
                )
                rgb = rgba[:3] if rgba is not None else tuple(part.get("color", entry.color))[:3]
                alpha = 0.0 if is_collision_only else (rgba[3] if rgba is not None else 1.0)
                can_collide = entry.collision_enabled and not is_visual_only
                g_attrib: dict[str, str] = {
                    "name": f"geom__{body_name}_{idx}",
                    "type": "mesh",
                    "mesh": mesh_name,
                    "mass": "0",
                    "rgba": _fmt_nums((*rgb, alpha)),
                    "friction": _fmt_nums((eff_friction, 0.008, 0.001)),
                    "contype": "1" if can_collide else "0",
                    "conaffinity": "1" if can_collide else "0",
                }
                if is_collision_only:
                    g_attrib["group"] = "3"
                ET.SubElement(body, "geom", g_attrib)
            return asset_elems, body, True

        geom_type, size = _primitive_shape(entry.primitive, bbox)
        geom_rgba = rgba if rgba is not None else (*entry.color, 1.0)
        attrs = {
            "name": f"geom__{body_name}",
            "type": geom_type,
            "size": _fmt_nums(size),
            "rgba": _fmt_nums(geom_rgba),
            "friction": _fmt_nums((eff_friction, eff_friction * 0.02, 0.001)),
            "contype": "1" if entry.collision_enabled else "0",
            "conaffinity": "1" if entry.collision_enabled else "0",
        }
        if dynamic:
            attrs["mass"] = _fmt_nums((eff_mass,))
        ET.SubElement(body, "geom", attrs)
        return asset_elems, body, False


def _primitive_shape(
    primitive: str, bbox: tuple[float, float, float]
) -> tuple[str, tuple[float, ...]]:
    if primitive == "ellipsoid":
        return primitive, tuple(v / 2 for v in bbox)
    if primitive == "sphere":
        return "sphere", (max(bbox) / 2.0,)
    if primitive in {"cylinder", "capsule"}:
        return primitive, (max(bbox[0], bbox[1]) / 2.0, bbox[2] / 2.0)
    return "box", (bbox[0] / 2.0, bbox[1] / 2.0, bbox[2] / 2.0)
