"""Export visible MuJoCo geometry as a self-contained Y-up, metre-scale GLB preview and roundtrip verifier."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .glb import (
    align_visual_primitives,
    compute_alignment_transform,
    load_glb_visual_scene,
)

if TYPE_CHECKING:
    from .assets import AssetCatalog

__all__ = ["export_glb", "verify_glb_roundtrip"]

_SOURCE_GLB_CACHE: dict[str, dict[str, Any]] = {}
_CATALOG_SIG_CACHE: dict[str, dict[tuple[tuple[int, int], ...], list[str]]] = {}


def _load_cached_source_glb(glb_path: Path) -> dict[str, Any]:
    key = str(glb_path.resolve())
    cached = _SOURCE_GLB_CACHE.get(key)
    if cached is None:
        cached = load_glb_visual_scene(glb_path)
        _SOURCE_GLB_CACHE[key] = cached
    return cached


def _catalog_signature_map(catalog: AssetCatalog) -> dict[tuple[tuple[int, int], ...], list[str]]:
    key = str(catalog.assets_dir.resolve())
    cached = _CATALOG_SIG_CACHE.get(key)
    if cached is not None:
        return cached
    sig_map: dict[tuple[tuple[int, int], ...], list[str]] = {}
    for entry in catalog.list_all():
        if not entry.has_mesh_geometry:
            continue
        parts = catalog.load_mesh_parts(entry.asset_id)
        if not parts:
            continue
        sig_parts: list[tuple[int, int]] = []
        for p in parts:
            n_verts = len(p.get("vertices") or ())
            n_tris = sum(max(0, len(f) - 2) for f in (p.get("faces") or ()))
            sig_parts.append((n_verts, n_tris))
        sig_map.setdefault(tuple(sig_parts), []).append(entry.asset_id)
    _CATALOG_SIG_CACHE[key] = sig_map
    return sig_map


def _srgb_to_linear_scalar(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _mat3_to_quat_xyzw(m: Any) -> list[float]:
    """Convert a 3x3 proper rotation matrix into a unit glTF `[x, y, z, w]` quaternion."""
    m00, m01, m02 = float(m[0, 0]), float(m[0, 1]), float(m[0, 2])
    m10, m11, m12 = float(m[1, 0]), float(m[1, 1]), float(m[1, 2])
    m20, m21, m22 = float(m[2, 0]), float(m[2, 1]), float(m[2, 2])
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
        w, x, y, z = (m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
        w, x, y, z = (m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
        w, x, y, z = (m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    if w < 0.0:
        n = -n
    return [x / n, y / n, z / n, w / n]


def _surface(kind: Any, size: Any, mj: Any, np: Any) -> tuple[Any, list[tuple[int, int, int]]]:
    if kind == mj.mjGEOM_BOX:
        points = [[x, y, z] for z in (-1, 1) for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
        quads = [(3, 2, 1, 0), (4, 5, 6, 7)] + [
            (i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)
        ]
        return np.array(points) * size, [(a, b, c) for a, b, c, d in quads] + [
            (a, c, d) for a, b, c, d in quads
        ]
    n = 36
    r, h, _ = size
    scale = (r, r, 1)
    if kind == mj.mjGEOM_CYLINDER:
        rings = [(0, -h), (1, -h), (1, h), (0, h)]
    elif kind in (mj.mjGEOM_SPHERE, mj.mjGEOM_ELLIPSOID, mj.mjGEOM_CAPSULE):
        scale = size if kind == mj.mjGEOM_ELLIPSOID else (r, r, r)
        offset = h / r if kind == mj.mjGEOM_CAPSULE else 0
        rings = [
            (math.cos(i * math.pi / 20), math.sin(i * math.pi / 20) + side * offset)
            for side in (-1, 1)
            for i in (range(-10, 1) if side < 0 else range(0 if offset else 1, 11))
        ]
    else:
        raise ValueError(f"Cannot tessellate geom type {kind}")
    points = [
        (radius * math.cos(a * math.tau / n), radius * math.sin(a * math.tau / n), z)
        for radius, z in rings
        for a in range(n)
    ]
    faces: list[tuple[int, int, int]] = []
    for j in range(len(rings) - 1):
        for i in range(n):
            a, b = j * n + i, j * n + (i + 1) % n
            if j:
                faces.append((a, b, a + n))
            if j + 2 < len(rings):
                faces.append((b, b + n, a + n))
    return np.array(points) * scale, faces


def _shading(points: Any, faces: Any, np: Any) -> tuple[Any, Any, Any]:
    """Angle-weighted corner normals, including split vertices along imported mesh seams."""
    tri = np.asarray(points, dtype=float)[np.asarray(faces)]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    valid = lengths > 1e-14
    tri = tri[valid]
    face = cross[valid] / lengths[valid, None]
    normals = np.repeat(face, 3, axis=0)
    a, b = np.roll(tri, 1, axis=1) - tri, np.roll(tri, -1, axis=1) - tri
    weights = np.arctan2(np.linalg.norm(np.cross(a, b), axis=2), (a * b).sum(2)).ravel()
    # Bucketing in local coordinates avoids smoothing across distinct geoms.
    _, ids = np.unique(tri.reshape(-1, 3).round(7), axis=0, return_inverse=True)
    ids = ids.ravel()
    order = ids.argsort()
    out = normals.copy()
    for group in np.split(order, np.flatnonzero(np.diff(ids[order])) + 1):
        if len(group) < 2:
            continue
        n = normals[group]
        # Do not blend through the rim of a vessel, a cylinder cap or a box edge.
        neighbors = (n @ n.T) >= math.cos(math.radians(48))
        smooth = neighbors @ (n * weights[group, None])
        out[group] = smooth / np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-15)
    return tri, face, out.reshape(-1, 3, 3)


def _surface_groups(kind: Any, size: Any, tri: Any, face: Any, textured: bool, mj: Any, np: Any):
    """Project a swatch onto a single local face, never onto the reverse side."""
    mask = np.zeros(len(tri), dtype=bool)
    if textured:
        front = kind == mj.mjGEOM_BOX and size[2] > size[1]
        if front:
            mask = face[:, 1] < -0.99
            axes = [0, 2]
        else:
            mask = face[:, 2] > (0.99 if kind in (mj.mjGEOM_BOX, mj.mjGEOM_CYLINDER) else 0.03)
            axes = [0, 1]
        if mask.any():
            xy = tri[mask][:, :, axes].reshape(-1, 2)
            span = np.maximum(np.ptp(xy, axis=0), 1e-8)
            uv = (xy - xy.min(0)) / span
            uv[:, 1] = 1 - uv[:, 1]
            if not front and span.max() > 0.8:
                uv *= span / [0.38, 0.16]
            yield mask, uv
    if (~mask).any():
        yield ~mask, None


def _resolve_body_asset(
    body_name: str,
    all_geoms: list[int],
    vis_geoms: list[int],
    m: Any,
    mj: Any,
    np: Any,
    body_assets: Mapping[str, Any] | None,
    catalog: AssetCatalog | None,
) -> tuple[str | None, float]:
    """Resolve `(asset_id, scale)` from `body_assets`, naming convention, or mesh topology signature."""
    aid: str | None = None
    explicit_scale: float | None = None

    if body_assets and body_name in body_assets:
        raw_val = body_assets[body_name]
        if isinstance(raw_val, str):
            aid = raw_val
        elif isinstance(raw_val, Sequence) and len(raw_val) >= 1:
            aid = str(raw_val[0])
            if len(raw_val) >= 2 and raw_val[1] is not None:
                explicit_scale = float(raw_val[1])

    if catalog is None:
        return aid, explicit_scale if explicit_scale is not None else 1.0

    all_mesh = bool(all_geoms) and all(m.geom_type[g] == mj.mjGEOM_MESH for g in all_geoms)
    if aid is None and all_mesh:
        sig = tuple(
            (int(m.mesh_vertnum[m.geom_dataid[g]]), int(m.mesh_facenum[m.geom_dataid[g]]))
            for g in all_geoms
        )
        # 1) Check body name exact or prefix match against catalog IDs
        cat_ids = sorted(
            (e.asset_id for e in catalog.list_all() if e.has_mesh_geometry), key=len, reverse=True
        )
        for cid in cat_ids:
            if body_name == cid or body_name.startswith(f"{cid}_"):
                parts = catalog.load_mesh_parts(cid)
                if parts and len(parts) == len(sig):
                    aid = cid
                    break
        # 2) Exact mesh (vert_count, face_count) signature match
        if aid is None:
            sig_matches = _catalog_signature_map(catalog).get(sig, [])
            if len(sig_matches) == 1:
                aid = sig_matches[0]
            elif len(sig_matches) > 1 and vis_geoms:
                g_v0 = vis_geoms[0]
                k0 = int(m.geom_dataid[g_v0])
                s0 = int(m.mesh_vertadr[k0])
                v0 = m.mesh_vert[s0 : s0 + int(m.mesh_vertnum[k0])]
                best_err = 1e9
                for cand in sig_matches:
                    c_parts = catalog.load_mesh_parts(cand) or []
                    if not c_parts:
                        continue
                    cp0 = np.asarray(c_parts[0]["vertices"], dtype=float)
                    # Compare sorted singular values (rotation-invariant 3D principal extents)
                    sv_mj = np.linalg.svd(v0 - v0.mean(axis=0), compute_uv=False)
                    sv_c = np.linalg.svd(cp0 - cp0.mean(axis=0), compute_uv=False)
                    sv_mj = sv_mj / max(float(sv_mj.sum()), 1e-9)
                    sv_c = sv_c / max(float(sv_c.sum()), 1e-9)
                    err = float(np.abs(sv_mj - sv_c).sum())
                    if err < best_err:
                        best_err = err
                        aid = cand

    if aid is None or aid.startswith("shape:"):
        return aid, explicit_scale if explicit_scale is not None else 1.0

    try:
        parts = catalog.load_mesh_parts(aid)
    except KeyError:
        return aid, explicit_scale if explicit_scale is not None else 1.0

    # Verify the MJCF body still carries mesh geometry rather than a hand-edited primitive replacement.
    if not parts or not vis_geoms or any(m.geom_type[g] != mj.mjGEOM_MESH for g in vis_geoms):
        return None, 1.0

    if explicit_scale is not None:
        return aid, explicit_scale

    # Infer uniform scale via rotation/translation-invariant max radius from centroid on part 0.
    p0_verts = np.asarray(parts[0]["vertices"], dtype=float)
    ref_rad = float(np.linalg.norm(p0_verts - p0_verts.mean(axis=0), axis=1).max())
    g_first = all_geoms[0]
    k_first = int(m.geom_dataid[g_first])
    s_first = int(m.mesh_vertadr[k_first])
    mj_verts = m.mesh_vert[s_first : s_first + int(m.mesh_vertnum[k_first])]
    mj_rad = float(np.linalg.norm(mj_verts - mj_verts.mean(axis=0), axis=1).max())
    if ref_rad > 1e-6 and mj_rad > 1e-6:
        inferred = mj_rad / ref_rad
        return aid, 1.0 if abs(inferred - 1.0) < 1e-3 else round(inferred, 6)
    return aid, 1.0


def export_glb(
    xml: str,
    output_path: str | Path,
    patches: Mapping[str, bytes] | None = None,
    *,
    body_assets: Mapping[str, Any] | None = None,
    catalog: AssetCatalog | None = None,
) -> dict[str, Any]:
    """Export visible MuJoCo scene geometry as a metre-scale Y-up `.glb` preserving source UVs & textures."""
    import mujoco
    import numpy as np

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    cat = catalog
    if cat is None:
        try:
            from .assets import AssetCatalog as _AssetCatalog

            cat = _AssetCatalog()
        except Exception:
            cat = None

    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "SceneFactory"},
        "scene": 0,
        "scenes": [{"nodes": []}],
        "nodes": [],
        "meshes": [],
        "materials": [],
        "bufferViews": [],
        "accessors": [],
    }
    binary = bytearray()
    extensions_used: set[str] = set()

    def _pad4() -> None:
        rem = -len(binary) % 4
        if rem:
            binary.extend(b"\x00" * rem)

    def add_accessor(array: Any, *, is_vertex: bool, dtype_str: str | None = None) -> int:
        dt = dtype_str or ("<f4" if is_vertex else "<u4")
        arr = np.ascontiguousarray(array, dtype=dt)
        _pad4()
        ctype = 5126 if dt == "<f4" else 5125
        item: dict[str, Any] = {
            "componentType": ctype,
            "count": int(len(arr)),
            "type": f"VEC{arr.shape[1]}" if is_vertex else "SCALAR",
            "bufferView": len(doc["bufferViews"]),
        }
        if is_vertex:
            item["min"] = arr.min(0).tolist()
            item["max"] = arr.max(0).tolist()
        doc["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(binary), "byteLength": int(arr.nbytes)}
        )
        binary.extend(arr.tobytes())
        _pad4()
        doc["accessors"].append(item)
        return len(doc["accessors"]) - 1

    sampler_cache: dict[str, int] = {}
    image_cache: dict[str, int] = {}
    tex_pair_cache: dict[tuple[int, int, bool], int] = {}

    def add_sampler(spec: dict[str, Any]) -> int:
        canon = json.dumps(spec, sort_keys=True, separators=(",", ":"))
        if canon in sampler_cache:
            return sampler_cache[canon]
        idx = len(doc.setdefault("samplers", []))
        doc["samplers"].append(dict(spec))
        sampler_cache[canon] = idx
        return idx

    def add_image(img_bytes: bytes, mime_type: str, name: str | None = None) -> int:
        digest = hashlib.sha256(img_bytes).hexdigest() + ":" + mime_type
        if digest in image_cache:
            return image_cache[digest]
        _pad4()
        bv_idx = len(doc["bufferViews"])
        doc["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(binary), "byteLength": len(img_bytes)}
        )
        binary.extend(img_bytes)
        _pad4()
        img_entry: dict[str, Any] = {"mimeType": mime_type, "bufferView": bv_idx}
        if name:
            img_entry["name"] = str(name)
        idx = len(doc.setdefault("images", []))
        doc["images"].append(img_entry)
        image_cache[digest] = idx
        return idx

    def add_texture(
        img_idx: int, sampler_idx: int, *, uses_basis: bool = False, name: str | None = None
    ) -> int:
        key = (img_idx, sampler_idx, uses_basis)
        if key in tex_pair_cache:
            return tex_pair_cache[key]
        tex_entry: dict[str, Any] = {"source": img_idx, "sampler": sampler_idx}
        if name:
            tex_entry["name"] = str(name)
        if uses_basis:
            tex_entry["extensions"] = {"GOOGLE_texture_basis": {"source": img_idx}}
            extensions_used.add("GOOGLE_texture_basis")
        idx = len(doc.setdefault("textures", []))
        doc["textures"].append(tex_entry)
        tex_pair_cache[key] = idx
        return idx

    patch_textures: dict[str, int] = {}
    if patches:
        mirror_sampler = add_sampler({"wrapS": 33648, "wrapT": 33648})
        for pname, pbytes in patches.items():
            p_img = add_image(bytes(pbytes), "image/png", name=f"patch_{pname}")
            patch_textures[pname] = add_texture(p_img, mirror_sampler, name=f"patch_{pname}")

    # Collect all geoms and visible geoms per top-level body (`body_rootid`).
    all_geoms_by_root: dict[int, list[int]] = {}
    vis_geoms_by_root: dict[int, list[int]] = {}
    root_order: list[int] = []
    for g in range(int(m.ngeom)):
        kind = int(m.geom_type[g])
        if kind == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        bid = int(m.geom_bodyid[g])
        root_bid = int(m.body_rootid[bid]) if bid > 0 else 0
        all_geoms_by_root.setdefault(root_bid, []).append(g)
        mat = int(m.geom_matid[g])
        rgba = m.geom_rgba[g] if mat < 0 else m.mat_rgba[mat]
        if float(rgba[3]) <= 0.0:
            continue
        if root_bid not in vis_geoms_by_root:
            root_order.append(root_bid)
            vis_geoms_by_root[root_bid] = []
        vis_geoms_by_root[root_bid].append(g)

    c_yup_from_zup = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=float)

    skipped: list[int] = []
    node_object_ids: list[str] = []
    textured_asset_bodies: list[str] = []
    proxy_patch_bodies: list[str] = []

    for root_bid in root_order:
        vis_geoms = vis_geoms_by_root[root_bid]
        all_geoms = all_geoms_by_root.get(root_bid, vis_geoms)
        body_name = (
            (m.body(root_bid).name or f"body_{root_bid}") if root_bid > 0 else "_world_static"
        )
        p_top = d.xpos[root_bid].copy() if root_bid > 0 else np.zeros(3, dtype=float)
        r_top = d.xmat[root_bid].reshape(3, 3).copy() if root_bid > 0 else np.eye(3, dtype=float)

        resolved_aid, asset_scale = _resolve_body_asset(
            body_name, all_geoms, vis_geoms, m, mujoco.mjtGeom, np, body_assets, cat
        )

        primitives_out: list[dict[str, Any]] = []
        used_source_glb = False
        body_has_source_tex = False

        if (
            resolved_aid is not None
            and not resolved_aid.startswith("shape:")
            and cat is not None
            and body_name not in patch_textures
        ):
            glb_info = cat.source_glb_info(resolved_aid)
            if glb_info is not None:
                glb_path, manifest = glb_info
                try:
                    entry = cat.get(resolved_aid)
                    src_scene = _load_cached_source_glb(glb_path)
                    conv = manifest.get("glb_conversion") or {}
                    vis_tf = manifest.get("visual_transform") or {}
                    up_hint = str(conv.get("up_axis") or vis_tf.get("up_axis") or "auto")
                    scale_hint = str(conv.get("scale_mode") or vis_tf.get("scale_mode") or "auto")
                    has_top_sup = any(
                        s.get("name") in {"top", "cooktop"}
                        and isinstance(s.get("center"), (list, tuple))
                        and len(s["center"]) == 3
                        and abs(float(s["center"][2]) - entry.bbox_m[2] / 2.0) < 0.05
                        for s in entry.support_surfaces
                    )
                    tf = compute_alignment_transform(
                        src_scene["primitives"],
                        target_bbox_m=entry.bbox_m,
                        up_axis=up_hint,
                        scale_mode=scale_hint,
                        has_top_support=has_top_sup,
                    )
                    aligned_prims = align_visual_primitives(
                        src_scene["primitives"], tf, scale=asset_scale
                    )

                    # Transform from body frame (`geom_bodyid`, unaffected by MuJoCo's internal
                    # mesh inertia-axis shift `mesh_pos`/`mesh_quat`) into `root_bid` local Z-up frame.
                    g0 = vis_geoms[0]
                    bid_g0 = int(m.geom_bodyid[g0])
                    r_b0 = d.xmat[bid_g0].reshape(3, 3) if bid_g0 > 0 else np.eye(3, dtype=float)
                    p_b0 = d.xpos[bid_g0] if bid_g0 > 0 else np.zeros(3, dtype=float)
                    r_rel = r_top.T @ r_b0
                    t_rel = r_top.T @ (p_b0 - p_top)

                    g0_mat = int(m.geom_matid[g0])
                    mj_rgba = m.geom_rgba[g0] if g0_mat < 0 else m.mat_rgba[g0_mat]
                    parts_meta = cat.load_mesh_parts(resolved_aid) or []
                    vis_meta = [
                        p for p in parts_meta if str(p.get("role", "both")).lower() != "collision"
                    ]
                    default_rgb = tuple(
                        (vis_meta[0].get("color") if vis_meta else None) or entry.color
                    )[:3]
                    color_overridden = (
                        max(abs(float(mj_rgba[k]) - float(default_rgb[k])) for k in range(3)) > 0.02
                        or abs(float(mj_rgba[3]) - 1.0) > 0.01
                    )
                    mj_alpha = float(mj_rgba[3])
                    mj_lin_rgb = [_srgb_to_linear_scalar(float(mj_rgba[k])) for k in range(3)]

                    src_images = src_scene["images"]
                    src_samplers = src_scene["samplers"]
                    src_textures = src_scene["textures"]
                    src_materials = src_scene["materials"]

                    def _remap_src_tex(src_tex_idx: int) -> int | None:
                        if src_tex_idx < 0 or src_tex_idx >= len(src_textures):
                            return None
                        st = src_textures[src_tex_idx]
                        im_i = st.get("source")
                        if im_i is None or im_i < 0 or im_i >= len(src_images):
                            return None
                        im = src_images[im_i]
                        if not im["data"]:
                            return None
                        doc_im = add_image(im["data"], im["mime_type"], name=im.get("name"))
                        sp_i = st.get("sampler")
                        sp_spec = (
                            src_samplers[sp_i]
                            if sp_i is not None and 0 <= sp_i < len(src_samplers)
                            else {"wrapS": 10497, "wrapT": 10497}
                        )
                        doc_sp = add_sampler(sp_spec)
                        is_basis = (
                            bool(st.get("uses_basis_ext")) or im["mime_type"] == "image/x-basis"
                        )
                        return add_texture(doc_im, doc_sp, uses_basis=is_basis, name=st.get("name"))

                    for pr in aligned_prims:
                        pts_local = np.asarray(pr["vertices"], dtype=float) @ r_rel.T + t_rel
                        faces_arr = np.asarray(pr["faces"], dtype=np.uint32)
                        if pr.get("normals") is not None:
                            nrm_local = np.asarray(pr["normals"], dtype=float) @ r_rel.T
                            nrm_len = np.linalg.norm(nrm_local, axis=1, keepdims=True)
                            nrm_local = nrm_local / np.maximum(nrm_len, 1e-12)
                            attrs: dict[str, int] = {
                                "POSITION": add_accessor(pts_local, is_vertex=True),
                                "NORMAL": add_accessor(nrm_local, is_vertex=True),
                            }
                            if pr.get("uvs") is not None:
                                uv_arr = np.asarray(pr["uvs"], dtype=float)
                                attrs["TEXCOORD_0"] = add_accessor(uv_arr, is_vertex=True)
                            if pr.get("colors") is not None:
                                col_arr = np.asarray(pr["colors"], dtype=float)
                                attrs["COLOR_0"] = add_accessor(col_arr, is_vertex=True)
                            indices_idx = add_accessor(faces_arr.ravel(), is_vertex=False)
                        else:
                            tri, _, c_normals = _shading(pts_local, faces_arr, np)
                            pos_flat = tri.reshape(-1, 3)
                            nrm_flat = c_normals.reshape(-1, 3)
                            cols = [pos_flat, nrm_flat]
                            has_uv = pr.get("uvs") is not None
                            if has_uv:
                                uv_tri = np.asarray(pr["uvs"], dtype=float)[
                                    faces_arr[: len(tri)]
                                ].reshape(-1, 2)
                                cols.append(uv_tri)
                            packed = np.column_stack(cols).astype("<f4")
                            verts_u, idx_u = np.unique(packed, axis=0, return_inverse=True)
                            attrs = {
                                "POSITION": add_accessor(verts_u[:, :3], is_vertex=True),
                                "NORMAL": add_accessor(verts_u[:, 3:6], is_vertex=True),
                            }
                            if has_uv:
                                attrs["TEXCOORD_0"] = add_accessor(verts_u[:, 6:8], is_vertex=True)
                            indices_idx = add_accessor(idx_u.ravel(), is_vertex=False)

                        mat_idx = pr.get("material_index")
                        src_mat = (
                            src_materials[mat_idx]
                            if mat_idx is not None and 0 <= mat_idx < len(src_materials)
                            else {}
                        )
                        src_pbr = src_mat.get("pbrMetallicRoughness") or {}
                        bcf = src_pbr.get("baseColorFactor")
                        if isinstance(bcf, list) and len(bcf) >= 3:
                            base_factor = [
                                float(bcf[0]),
                                float(bcf[1]),
                                float(bcf[2]),
                                float(bcf[3]) if len(bcf) >= 4 else mj_alpha,
                            ]
                        else:
                            base_factor = [
                                *(
                                    [1.0, 1.0, 1.0]
                                    if "baseColorTexture" in src_pbr
                                    else [_srgb_to_linear_scalar(c) for c in entry.color]
                                ),
                                mj_alpha,
                            ]

                        pbr_out: dict[str, Any] = {
                            "baseColorFactor": base_factor,
                            "metallicFactor": float(src_pbr.get("metallicFactor", 0.0)),
                            "roughnessFactor": float(src_pbr.get("roughnessFactor", 0.58)),
                        }
                        has_bct = False
                        if (
                            isinstance(src_pbr.get("baseColorTexture"), dict)
                            and "TEXCOORD_0" in attrs
                        ):
                            bct_idx = _remap_src_tex(
                                int(src_pbr["baseColorTexture"].get("index", -1))
                            )
                            if bct_idx is not None:
                                bct_dict: dict[str, Any] = {"index": bct_idx}
                                if "texCoord" in src_pbr["baseColorTexture"]:
                                    bct_dict["texCoord"] = int(
                                        src_pbr["baseColorTexture"]["texCoord"]
                                    )
                                pbr_out["baseColorTexture"] = bct_dict
                                has_bct = True
                                body_has_source_tex = True

                        if (
                            isinstance(src_pbr.get("metallicRoughnessTexture"), dict)
                            and "TEXCOORD_0" in attrs
                        ):
                            mrt_idx = _remap_src_tex(
                                int(src_pbr["metallicRoughnessTexture"].get("index", -1))
                            )
                            if mrt_idx is not None:
                                pbr_out["metallicRoughnessTexture"] = {"index": mrt_idx}
                                body_has_source_tex = True

                        if color_overridden:
                            if has_bct:
                                pbr_out["baseColorFactor"] = [
                                    base_factor[0] * mj_lin_rgb[0],
                                    base_factor[1] * mj_lin_rgb[1],
                                    base_factor[2] * mj_lin_rgb[2],
                                    mj_alpha,
                                ]
                            else:
                                pbr_out["baseColorFactor"] = [*mj_lin_rgb, mj_alpha]

                        mat_out: dict[str, Any] = {
                            "doubleSided": bool(src_mat.get("doubleSided", True)),
                            "pbrMetallicRoughness": pbr_out,
                        }
                        if src_mat.get("name"):
                            mat_out["name"] = str(src_mat["name"])
                        if isinstance(src_mat.get("normalTexture"), dict) and "TEXCOORD_0" in attrs:
                            nt_idx = _remap_src_tex(int(src_mat["normalTexture"].get("index", -1)))
                            if nt_idx is not None:
                                nt_dict: dict[str, Any] = {"index": nt_idx}
                                if "scale" in src_mat["normalTexture"]:
                                    nt_dict["scale"] = float(src_mat["normalTexture"]["scale"])
                                mat_out["normalTexture"] = nt_dict
                                body_has_source_tex = True
                        if (
                            isinstance(src_mat.get("emissiveFactor"), list)
                            and len(src_mat["emissiveFactor"]) == 3
                        ):
                            mat_out["emissiveFactor"] = [
                                float(v) for v in src_mat["emissiveFactor"]
                            ]
                        alpha_mode = str(src_mat.get("alphaMode", "OPAQUE"))
                        if mj_alpha < 1.0 or pbr_out["baseColorFactor"][3] < 1.0:
                            alpha_mode = "BLEND"
                        if alpha_mode != "OPAQUE":
                            mat_out["alphaMode"] = alpha_mode
                            if alpha_mode == "MASK" and "alphaCutoff" in src_mat:
                                mat_out["alphaCutoff"] = float(src_mat["alphaCutoff"])

                        primitives_out.append(
                            {
                                "attributes": attrs,
                                "indices": indices_idx,
                                "material": len(doc["materials"]),
                            }
                        )
                        doc["materials"].append(mat_out)
                    used_source_glb = bool(primitives_out)
                except Exception:
                    primitives_out.clear()
                    used_source_glb = False
                    body_has_source_tex = False

        if not used_source_glb:
            body_patched = False
            for g in vis_geoms:
                kind = int(m.geom_type[g])
                mat = int(m.geom_matid[g])
                rgba = m.geom_rgba[g] if mat < 0 else m.mat_rgba[mat]
                if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
                    k = int(m.geom_dataid[g])
                    start = int(m.mesh_vertadr[k])
                    points = m.mesh_vert[start : start + int(m.mesh_vertnum[k])]
                    base = int(m.mesh_faceadr[k])
                    faces = m.mesh_face[base : base + int(m.mesh_facenum[k])]
                else:
                    try:
                        points, faces = _surface(kind, m.geom_size[g], mujoco.mjtGeom, np)
                    except ValueError:
                        skipped.append(g)
                        continue
                tri, face, normals = _shading(points, faces, np)
                r_geom = d.geom_xmat[g].reshape(3, 3)
                r_local = r_top.T @ r_geom
                t_local = r_top.T @ (d.geom_xpos[g] - p_top)
                rgb = np.clip(rgba[:3], 0, 1).astype(float)
                linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
                is_patched = body_name in patch_textures
                for mask, uv in _surface_groups(
                    kind, m.geom_size[g], tri, face, is_patched, mujoco.mjtGeom, np
                ):
                    pos = tri[mask].reshape(-1, 3) @ r_local.T + t_local
                    n = normals[mask].reshape(-1, 3) @ r_local.T
                    pbr: dict[str, Any] = {
                        "baseColorFactor": [*linear.tolist(), float(rgba[3])],
                        "metallicFactor": 0,
                        "roughnessFactor": 0.58,
                    }
                    material: dict[str, Any] = {"doubleSided": True, "pbrMetallicRoughness": pbr}
                    if float(rgba[3]) < 1.0:
                        material["alphaMode"] = "BLEND"
                    # Index by all vertex attributes so seams and hard edges survive Blender import.
                    values = np.column_stack([pos, n] if uv is None else [pos, n, uv]).astype("<f4")
                    vertices, indices = np.unique(values, axis=0, return_inverse=True)
                    attributes: dict[str, int] = {
                        "POSITION": add_accessor(vertices[:, :3], is_vertex=True),
                        "NORMAL": add_accessor(vertices[:, 3:6], is_vertex=True),
                    }
                    if uv is not None:
                        attributes["TEXCOORD_0"] = add_accessor(vertices[:, 6:], is_vertex=True)
                        pbr.update(
                            baseColorTexture={"index": patch_textures[body_name]},
                            baseColorFactor=[1, 1, 1, float(rgba[3])],
                        )
                        body_patched = True
                    primitives_out.append(
                        {
                            "attributes": attributes,
                            "indices": add_accessor(indices.ravel(), is_vertex=False),
                            "material": len(doc["materials"]),
                        }
                    )
                    doc["materials"].append(material)
            if body_patched:
                proxy_patch_bodies.append(body_name)

        if not primitives_out:
            continue

        if body_has_source_tex:
            textured_asset_bodies.append(body_name)

        x, y, z = (float(v) for v in p_top.tolist())
        q_xyzw = _mat3_to_quat_xyzw(c_yup_from_zup @ r_top)
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
        doc["nodes"].append(
            {
                "name": body_name,
                "mesh": len(doc["meshes"]),
                "translation": [x, z, -y],
                "rotation": q_xyzw,
                "extras": {
                    "object_id": body_name,
                    "asset_id": resolved_aid,
                    "mjcf_pos_zup_m": [round(x, 6), round(y, 6), round(z, 6)],
                    "coord_convention": "gltf_yup_meters_from_mjcf_zup",
                },
            }
        )
        doc["meshes"].append({"name": body_name, "primitives": primitives_out})
        node_object_ids.append(body_name)

    if not node_object_ids:
        raise ValueError("No visible 3D geometry")

    if extensions_used:
        doc["extensionsUsed"] = sorted(extensions_used)
    doc["buffers"] = [{"byteLength": len(binary)}]
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    header += b" " * (-len(header) % 4)
    path.write_bytes(
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(binary), len(header), b"JSON")
        + header
        + struct.pack("<I4s", len(binary), b"BIN\x00")
        + binary
    )

    textured_objects = list(dict.fromkeys([*textured_asset_bodies, *proxy_patch_bodies]))
    return {
        "nodes": len(node_object_ids),
        "node_object_ids": node_object_ids,
        "skipped_geoms": skipped,
        "textured_objects": textured_objects,
        "textured_asset_bodies": textured_asset_bodies,
        "proxy_patch_bodies": proxy_patch_bodies,
        "materials": "source PBR textures/UVs + base colors + optional proxy swatches; planes excluded",
    }


def _expected_mjcf_body_centers(xml: str) -> dict[str, tuple[float, float, float]]:
    """Compute MJCF Z-up world AABB centers for all visible non-plane top-level bodies."""
    from .verifier import is_mujoco_available

    if is_mujoco_available():
        import mujoco
        import numpy as np

        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        verts_by_root: dict[str, list[Any]] = {}
        for g in range(int(m.ngeom)):
            kind = int(m.geom_type[g])
            if kind == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue
            mat = int(m.geom_matid[g])
            rgba = m.geom_rgba[g] if mat < 0 else m.mat_rgba[mat]
            if float(rgba[3]) <= 0.0:
                continue
            if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
                k = int(m.geom_dataid[g])
                start = int(m.mesh_vertadr[k])
                pts = m.mesh_vert[start : start + int(m.mesh_vertnum[k])]
            else:
                try:
                    pts, _ = _surface(kind, m.geom_size[g], mujoco.mjtGeom, np)
                except ValueError:
                    continue
            bid = int(m.geom_bodyid[g])
            root_bid = int(m.body_rootid[bid]) if bid > 0 else 0
            bname = (
                (m.body(root_bid).name or f"body_{root_bid}") if root_bid > 0 else "_world_static"
            )
            wpts = np.asarray(pts, dtype=float) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            verts_by_root.setdefault(bname, []).append(wpts)

        centers: dict[str, tuple[float, float, float]] = {}
        for bname, arrs in verts_by_root.items():
            stacked = np.vstack(arrs)
            lo = stacked.min(axis=0)
            hi = stacked.max(axis=0)
            mid = 0.5 * (lo + hi)
            centers[bname] = (float(mid[0]), float(mid[1]), float(mid[2]))
        return centers

    # Pure-XML fallback when MuJoCo runtime is not installed.
    from ..spatial.geometry import analyze_xml_spatial

    sp = analyze_xml_spatial(xml)
    out: dict[str, tuple[float, float, float]] = {}
    for bname, body in sp.bodies.items():
        if body.geoms and body.parent is None:
            out[bname] = body.world_center
    return out


def verify_glb_roundtrip(
    glb_path: str | Path,
    xml: str,
    *,
    tol_m: float = 0.02,
) -> dict[str, Any]:
    """Reload an exported `.glb` and verify node object IDs and Y-up -> Z-up world AABB center alignment."""
    expected_centers: dict[str, tuple[float, float, float]] = {}
    try:
        expected_centers = _expected_mjcf_body_centers(xml)
    except Exception as exc:
        return {
            "consistent": False,
            "error": f"XML evaluation error: {exc}",
            "matched_bodies": [],
            "missing_bodies": [],
            "max_center_drift_m": float("inf"),
            "has_textures": False,
            "node_count": 0,
        }

    try:
        scene = load_glb_visual_scene(glb_path)
    except Exception as exc:
        return {
            "consistent": False,
            "error": f"GLB parse error: {exc}",
            "matched_bodies": [],
            "missing_bodies": list(expected_centers.keys()),
            "max_center_drift_m": float("inf"),
            "has_textures": False,
            "node_count": 0,
        }

    glb_centers: dict[str, tuple[float, float, float]] = {}
    for nd in scene["nodes_world"]:
        extras = nd.get("extras") or {}
        obj_id = str(extras.get("object_id") or nd.get("name") or "")
        if not obj_id:
            continue
        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        for pr in nd.get("primitives") or ():
            for xg, yg, zg in pr.get("vertices") or ():
                # Inverse of C = Rx(-90 deg): glTF Y-up (xg, yg, zg) -> MJCF Z-up (xg, -zg, yg)
                xs.append(float(xg))
                ys.append(-float(zg))
                zs.append(float(yg))
        if xs:
            glb_centers[obj_id] = (
                0.5 * (min(xs) + max(xs)),
                0.5 * (min(ys) + max(ys)),
                0.5 * (min(zs) + max(zs)),
            )

    matched = [name for name in expected_centers if name in glb_centers]
    missing = [name for name in expected_centers if name not in glb_centers]
    unexpected = [name for name in glb_centers if name not in expected_centers]

    drifts: dict[str, float] = {}
    for name in matched:
        drifts[name] = math.dist(glb_centers[name], expected_centers[name])
    max_drift = max(drifts.values(), default=0.0)
    has_textures = bool(scene["images"] and scene["textures"])

    consistent = (
        len(missing) == 0
        and len(unexpected) == 0
        and len(matched) == len(expected_centers)
        and len(matched) > 0
        and max_drift <= float(tol_m)
    )
    return {
        "consistent": bool(consistent),
        "matched_bodies": matched,
        "missing_bodies": missing,
        "unexpected_bodies": unexpected,
        "max_center_drift_m": round(float(max_drift), 6),
        "per_body_drift_m": {k: round(float(v), 6) for k, v in drifts.items()},
        "has_textures": bool(has_textures),
        "node_count": len(scene["nodes_world"]),
    }
