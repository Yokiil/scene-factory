"""Zero-dependency binary glTF 2.0 (.glb) parser, mesh decimator, and collision part decomposer.

Converts arbitrary uncompressed `.glb` 3D models into SceneFactory's portable `geometry.json`
multi-part format using Python 3.12 standard library only:
- Visual parts (`role="visual"`): color-grouped, vertex-clustered 3D triangle meshes preserving
  curved silhouettes and multi-material colors (`contype="0" conaffinity="0"` in MuJoCo).
- Collision parts (`role="collision"`): either exact convex hulls from `*_cv_decomp.glb` or
  greedy 3D surface-voxel merged cuboids preserving concave cavities (bowls, pots, sofas, table
  leg clearances) and flat stable resting/support planes (`group="3"` in MuJoCo).
"""

from __future__ import annotations

import base64
import collections
import json
import math
import struct
from pathlib import Path
from typing import Any, Sequence


Vec3 = tuple[float, float, float]
Tri = tuple[int, int, int]
Mat4 = tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]

_GLB_MAGIC = 0x46546C67  # b"glTF"
_CHUNK_JSON = 0x4E4F534A  # b"JSON"
_CHUNK_BIN = 0x004E4942  # b"BIN\0"

_EYE4: Mat4 = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)


def _mat4_mul(a: Mat4, b: Mat4) -> Mat4:
    return tuple(  # type: ignore[return-value]
        tuple(sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)) for i in range(4)
    )


def _mat4_apply(m: Mat4, p: Vec3) -> Vec3:
    x, y, z = p
    return (
        m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3],
        m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3],
        m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3],
    )


def _node_local_mat4(node: dict[str, Any]) -> Mat4:
    if "matrix" in node:
        m = [float(v) for v in node["matrix"]]
        if len(m) == 16:
            # glTF stores 4x4 matrices in column-major order.
            return (
                (m[0], m[4], m[8], m[12]),
                (m[1], m[5], m[9], m[13]),
                (m[2], m[6], m[10], m[14]),
                (m[3], m[7], m[11], m[15]),
            )
    tx, ty, tz = (float(v) for v in node.get("translation", (0.0, 0.0, 0.0)))
    qx, qy, qz, qw = (float(v) for v in node.get("rotation", (0.0, 0.0, 0.0, 1.0)))
    sx, sy, sz = (float(v) for v in node.get("scale", (1.0, 1.0, 1.0)))
    qn = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
    qx, qy, qz, qw = qx / qn, qy / qn, qz / qn, qw / qn
    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qz * qw)
    r02 = 2.0 * (qx * qz + qy * qw)
    r10 = 2.0 * (qx * qy + qz * qw)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r12 = 2.0 * (qy * qz - qx * qw)
    r20 = 2.0 * (qx * qz - qy * qw)
    r21 = 2.0 * (qy * qz + qx * qw)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
    return (
        (r00 * sx, r01 * sy, r02 * sz, tx),
        (r10 * sx, r11 * sy, r12 * sz, ty),
        (r20 * sx, r21 * sy, r22 * sz, tz),
        (0.0, 0.0, 0.0, 1.0),
    )


def _mat4_det3(m: Mat4) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _mat4_apply_normal(m: Mat4, n: Vec3) -> Vec3:
    """Transform a surface normal by `sign(det(A)) * cofactor(A)` and normalize."""
    det = _mat4_det3(m)
    sign = -1.0 if det < 0.0 else 1.0
    c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1]
    c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0])
    c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0]
    c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1])
    c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0]
    c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0])
    c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1]
    c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0])
    c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    nx = (c00 * n[0] + c01 * n[1] + c02 * n[2]) * sign
    ny = (c10 * n[0] + c11 * n[1] + c12 * n[2]) * sign
    nz = (c20 * n[0] + c21 * n[1] + c22 * n[2]) * sign
    ln = math.sqrt(nx * nx + ny * ny + nz * nz)
    if ln <= 1e-12:
        return (0.0, 0.0, 1.0)
    return (nx / ln, ny / ln, nz / ln)


def _linear_to_srgb(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055


def parse_glb_primitives(
    glb_path: str | Path,
    *,
    fallback_color: Vec3 = (0.72, 0.72, 0.72),
) -> list[dict[str, Any]]:
    """Parse a binary `.glb` file into world-transformed triangle primitive dicts.

    Returns a list of `{"name": str, "vertices": list[Vec3], "faces": list[Tri], "color": Vec3}`.
    """
    path = Path(glb_path)
    raw = path.read_bytes()
    if len(raw) < 20:
        raise ValueError(f"file is too small to be a valid GLB: {path}")
    magic, version, _total_len = struct.unpack_from("<III", raw, 0)
    if magic != _GLB_MAGIC:
        raise ValueError(f"invalid GLB magic header in {path}")
    if version != 2:
        raise ValueError(f"unsupported GLB version {version} in {path} (expected 2)")

    gltf: dict[str, Any] | None = None
    bin_chunk = b""
    offset = 12
    while offset + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        payload = raw[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == _CHUNK_JSON and gltf is None:
            gltf = json.loads(payload.decode("utf-8"))
        elif chunk_type == _CHUNK_BIN and not bin_chunk:
            bin_chunk = payload

    if gltf is None:
        raise ValueError(f"GLB has no JSON chunk: {path}")

    req_exts = gltf.get("extensionsRequired") or []
    unsupported = [
        e for e in req_exts if e in {"KHR_draco_mesh_compression", "EXT_meshopt_compression"}
    ]
    if unsupported:
        raise ValueError(
            f"GLB requires compressed mesh extension {unsupported} not supported by stdlib parser"
        )

    buffers: list[bytes] = []
    for idx, bspec in enumerate(gltf.get("buffers", [])):
        uri = bspec.get("uri")
        if uri is None:
            buffers.append(bin_chunk if idx == 0 else b"")
        elif isinstance(uri, str) and uri.startswith("data:"):
            _, b64 = uri.split(",", 1)
            buffers.append(base64.b64decode(b64))
        else:
            raise ValueError(f"external buffer URI is not self-contained in {path}: {uri!r}")
    if not buffers:
        buffers = [bin_chunk]

    accessors = gltf.get("accessors", [])
    buffer_views = gltf.get("bufferViews", [])
    materials = gltf.get("materials", [])
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])

    def _read_positions(acc_idx: int) -> list[Vec3]:
        acc = accessors[acc_idx]
        if acc.get("type") != "VEC3" or int(acc.get("componentType", 0)) != 5126:
            raise ValueError(f"unsupported POSITION accessor format in {path}: {acc}")
        bv = buffer_views[int(acc["bufferView"])]
        buf = buffers[int(bv.get("buffer", 0))]
        stride = int(bv.get("byteStride") or 12)
        base = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        count = int(acc["count"])
        return [struct.unpack_from("<fff", buf, base + i * stride) for i in range(count)]

    def _read_indices(acc_idx: int) -> list[int]:
        acc = accessors[acc_idx]
        ctype = int(acc["componentType"])
        bv = buffer_views[int(acc["bufferView"])]
        buf = buffers[int(bv.get("buffer", 0))]
        fmt, width = {5121: ("<B", 1), 5123: ("<H", 2), 5125: ("<I", 4)}.get(ctype, ("", 0))
        if not fmt:
            raise ValueError(f"unsupported index componentType {ctype} in {path}")
        stride = int(bv.get("byteStride") or width)
        base = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        count = int(acc["count"])
        return [int(struct.unpack_from(fmt, buf, base + i * stride)[0]) for i in range(count)]

    def _read_vertex_color_avg(acc_idx: int) -> Vec3 | None:
        acc = accessors[acc_idx]
        ctype = int(acc.get("componentType", 0))
        atype = str(acc.get("type", ""))
        channels = 3 if atype == "VEC3" else (4 if atype == "VEC4" else 0)
        if channels == 0 or "bufferView" not in acc:
            return None
        bv = buffer_views[int(acc["bufferView"])]
        buf = buffers[int(bv.get("buffer", 0))]
        count = int(acc["count"])
        if count <= 0:
            return None
        fmt_map = {5126: ("f", 4, 1.0), 5121: ("B", 1, 255.0), 5123: ("H", 2, 65535.0)}
        if ctype not in fmt_map:
            return None
        ch_fmt, ch_w, denom = fmt_map[ctype]
        stride = int(bv.get("byteStride") or (ch_w * channels))
        base = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        step = max(1, count // 64)
        rs = gs = bs = 0.0
        n = 0
        unpack_fmt = "<" + ch_fmt * 3
        for i in range(0, count, step):
            r, g, b = struct.unpack_from(unpack_fmt, buf, base + i * stride)
            rs += float(r) / denom
            gs += float(g) / denom
            bs += float(b) / denom
            n += 1
        return (_linear_to_srgb(rs / n), _linear_to_srgb(gs / n), _linear_to_srgb(bs / n))

    def _primitive_color(prim: dict[str, Any]) -> Vec3:
        attrs = prim.get("attributes") or {}
        if "COLOR_0" in attrs:
            vcol = _read_vertex_color_avg(int(attrs["COLOR_0"]))
            if vcol is not None:
                return vcol
        mat_idx = prim.get("material")
        if mat_idx is not None and 0 <= int(mat_idx) < len(materials):
            mat = materials[int(mat_idx)]
            pbr = mat.get("pbrMetallicRoughness") or {}
            bcf = pbr.get("baseColorFactor")
            has_tex = "baseColorTexture" in pbr
            if isinstance(bcf, list) and len(bcf) >= 3:
                rgb = (float(bcf[0]), float(bcf[1]), float(bcf[2]))
                # If a texture provides the actual albedo and baseColorFactor is pure white [1,1,1],
                # prefer the asset's curated fallback color over bleached white.
                if not (has_tex and min(rgb) > 0.97):
                    return (
                        _linear_to_srgb(rgb[0]),
                        _linear_to_srgb(rgb[1]),
                        _linear_to_srgb(rgb[2]),
                    )
        return fallback_color

    extracted: list[dict[str, Any]] = []

    def _emit_mesh(mesh_idx: int, world_m: Mat4, prefix: str) -> None:
        if mesh_idx < 0 or mesh_idx >= len(meshes):
            return
        mesh = meshes[mesh_idx]
        flip_winding = _mat4_det3(world_m) < 0.0
        mname = str(mesh.get("name") or f"{prefix}_m{mesh_idx}")
        for pidx, prim in enumerate(mesh.get("primitives", [])):
            mode = int(prim.get("mode", 4))
            if mode not in {4, 5, 6}:
                continue
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            local_verts = _read_positions(int(attrs["POSITION"]))
            if len(local_verts) < 3:
                continue
            verts = [_mat4_apply(world_m, p) for p in local_verts]
            if "indices" in prim:
                idx_list = _read_indices(int(prim["indices"]))
            else:
                idx_list = list(range(len(verts)))

            tris: list[Tri] = []
            if mode == 4:
                for i in range(0, len(idx_list) - 2, 3):
                    a, b, c = idx_list[i], idx_list[i + 1], idx_list[i + 2]
                    if a != b and b != c and a != c:
                        tris.append((a, c, b) if flip_winding else (a, b, c))
            elif mode == 5:  # TRIANGLE_STRIP
                for i in range(len(idx_list) - 2):
                    a, b, c = idx_list[i], idx_list[i + 1], idx_list[i + 2]
                    if a == b or b == c or a == c:
                        continue
                    tri = (a, c, b) if (i % 2 == 1) else (a, b, c)
                    tris.append((tri[0], tri[2], tri[1]) if flip_winding else tri)
            elif mode == 6:  # TRIANGLE_FAN
                for i in range(1, len(idx_list) - 1):
                    a, b, c = idx_list[0], idx_list[i], idx_list[i + 1]
                    if a != b and b != c and a != c:
                        tris.append((a, c, b) if flip_winding else (a, b, c))

            if tris:
                extracted.append(
                    {
                        "name": f"{mname}_p{pidx}",
                        "vertices": verts,
                        "faces": tris,
                        "color": _primitive_color(prim),
                    }
                )

    scenes = gltf.get("scenes", [])
    if nodes:
        if scenes:
            scene_idx = int(gltf.get("scene", 0))
            root_nodes = [int(n) for n in scenes[scene_idx].get("nodes", [])]
        else:
            child_set = {int(c) for nd in nodes for c in nd.get("children", [])}
            root_nodes = [i for i in range(len(nodes)) if i not in child_set]

        visited_mesh = False

        def _walk(nid: int, parent_m: Mat4, depth: int) -> None:
            nonlocal visited_mesh
            if depth > 64 or nid < 0 or nid >= len(nodes):
                return
            nd = nodes[nid]
            cur_m = _mat4_mul(parent_m, _node_local_mat4(nd))
            if "mesh" in nd:
                visited_mesh = True
                _emit_mesh(int(nd["mesh"]), cur_m, str(nd.get("name") or f"node_{nid}"))
            for cid in nd.get("children", []):
                _walk(int(cid), cur_m, depth + 1)

        for rn in root_nodes:
            _walk(rn, _EYE4, 0)
        if not visited_mesh:
            for midx in range(len(meshes)):
                _emit_mesh(midx, _EYE4, f"mesh_{midx}")
    else:
        for midx in range(len(meshes)):
            _emit_mesh(midx, _EYE4, f"mesh_{midx}")

    if not extracted:
        raise ValueError(f"no triangle primitives found in GLB: {path}")
    return extracted


def load_glb_visual_scene(glb_path: str | Path) -> dict[str, Any]:
    """Parse a `.glb` file preserving normals, `TEXCOORD_0` UVs, vertex colors, images, and node hierarchy."""
    path = Path(glb_path)
    raw = path.read_bytes()
    if len(raw) < 20:
        raise ValueError(f"file is too small to be a valid GLB: {path}")
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != _GLB_MAGIC:
        raise ValueError(f"invalid GLB magic header in {path}")
    if version != 2:
        raise ValueError(f"unsupported GLB version {version} in {path} (expected 2)")
    if total_len != len(raw):
        raise ValueError(
            f"GLB header length {total_len} does not match file size {len(raw)} in {path}"
        )

    gltf: dict[str, Any] | None = None
    bin_chunk = b""
    offset = 12
    while offset + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        if offset + chunk_len > len(raw):
            raise ValueError(f"truncated GLB chunk in {path}")
        payload = raw[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == _CHUNK_JSON and gltf is None:
            gltf = json.loads(payload.decode("utf-8"))
        elif chunk_type == _CHUNK_BIN and not bin_chunk:
            bin_chunk = payload

    if gltf is None:
        raise ValueError(f"GLB has no JSON chunk: {path}")

    req_exts = gltf.get("extensionsRequired") or []
    unsupported = [
        e for e in req_exts if e in {"KHR_draco_mesh_compression", "EXT_meshopt_compression"}
    ]
    if unsupported:
        raise ValueError(
            f"GLB requires compressed mesh extension {unsupported} not supported by stdlib parser"
        )

    buffers: list[bytes] = []
    for idx, bspec in enumerate(gltf.get("buffers", [])):
        uri = bspec.get("uri")
        if uri is None:
            buffers.append(bin_chunk if idx == 0 else b"")
        elif isinstance(uri, str) and uri.startswith("data:"):
            _, b64 = uri.split(",", 1)
            buffers.append(base64.b64decode(b64))
        else:
            raise ValueError(f"external buffer URI is not self-contained in {path}: {uri!r}")
    if not buffers:
        buffers = [bin_chunk]

    accessors = gltf.get("accessors", [])
    buffer_views = gltf.get("bufferViews", [])
    materials = gltf.get("materials", [])
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    samplers = gltf.get("samplers", [])

    images: list[dict[str, Any]] = []
    for im in gltf.get("images", []):
        img_bytes = b""
        mime = str(im.get("mimeType") or "")
        if "bufferView" in im:
            bv = buffer_views[int(im["bufferView"])]
            buf = buffers[int(bv.get("buffer", 0))]
            boff = int(bv.get("byteOffset", 0))
            blen = int(bv.get("byteLength", 0))
            img_bytes = bytes(buf[boff : boff + blen])
        elif isinstance(im.get("uri"), str) and im["uri"].startswith("data:"):
            head, b64 = im["uri"].split(",", 1)
            if not mime and ";" in head and ":" in head:
                mime = head.split(":", 1)[1].split(";", 1)[0]
            img_bytes = base64.b64decode(b64)
        if not mime:
            if img_bytes.startswith(b"\x89PNG"):
                mime = "image/png"
            elif img_bytes.startswith(b"\xff\xd8\xff"):
                mime = "image/jpeg"
            elif img_bytes.startswith(b"sB"):
                mime = "image/x-basis"
            else:
                mime = "application/octet-stream"
        images.append({"name": im.get("name"), "mime_type": mime, "data": img_bytes})

    textures: list[dict[str, Any]] = []
    for tex in gltf.get("textures", []):
        src = tex.get("source")
        exts = tex.get("extensions") or {}
        uses_basis = False
        if src is None and "GOOGLE_texture_basis" in exts:
            src = exts["GOOGLE_texture_basis"].get("source")
            uses_basis = True
        elif "GOOGLE_texture_basis" in exts:
            uses_basis = True
        textures.append(
            {
                "name": tex.get("name"),
                "source": None if src is None else int(src),
                "sampler": None if tex.get("sampler") is None else int(tex["sampler"]),
                "uses_basis_ext": uses_basis,
            }
        )

    def _read_vec3_f32(acc_idx: int) -> list[Vec3]:
        acc = accessors[acc_idx]
        if acc.get("type") != "VEC3" or int(acc.get("componentType", 0)) != 5126:
            raise ValueError(f"unsupported VEC3 accessor format in {path}: {acc}")
        bv = buffer_views[int(acc["bufferView"])]
        buf = buffers[int(bv.get("buffer", 0))]
        stride = int(bv.get("byteStride") or 12)
        base = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        count = int(acc["count"])
        return [struct.unpack_from("<fff", buf, base + i * stride) for i in range(count)]

    def _read_uv2(acc_idx: int) -> list[tuple[float, float]] | None:
        acc = accessors[acc_idx]
        if acc.get("type") != "VEC2" or "bufferView" not in acc:
            return None
        ctype = int(acc.get("componentType", 0))
        fmt_map = {5126: ("<ff", 8, 1.0), 5123: ("<HH", 4, 65535.0), 5121: ("<BB", 2, 255.0)}
        if ctype not in fmt_map:
            return None
        fmt, width, denom = fmt_map[ctype]
        bv = buffer_views[int(acc["bufferView"])]
        buf = buffers[int(bv.get("buffer", 0))]
        stride = int(bv.get("byteStride") or width)
        base = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        count = int(acc["count"])
        out: list[tuple[float, float]] = []
        for i in range(count):
            u, v = struct.unpack_from(fmt, buf, base + i * stride)
            out.append((float(u) / denom, float(v) / denom))
        return out

    def _read_color4(acc_idx: int) -> list[tuple[float, float, float, float]] | None:
        acc = accessors[acc_idx]
        atype = str(acc.get("type", ""))
        ch = 3 if atype == "VEC3" else (4 if atype == "VEC4" else 0)
        if ch == 0 or "bufferView" not in acc:
            return None
        ctype = int(acc.get("componentType", 0))
        fmt_map = {5126: ("f", 4, 1.0), 5123: ("H", 2, 65535.0), 5121: ("B", 1, 255.0)}
        if ctype not in fmt_map:
            return None
        cfmt, cw, denom = fmt_map[ctype]
        bv = buffer_views[int(acc["bufferView"])]
        buf = buffers[int(bv.get("buffer", 0))]
        stride = int(bv.get("byteStride") or (cw * ch))
        base = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        count = int(acc["count"])
        upk = "<" + cfmt * ch
        out: list[tuple[float, float, float, float]] = []
        for i in range(count):
            vals = struct.unpack_from(upk, buf, base + i * stride)
            r, g, b = float(vals[0]) / denom, float(vals[1]) / denom, float(vals[2]) / denom
            a = float(vals[3]) / denom if ch == 4 else 1.0
            out.append((r, g, b, a))
        return out

    def _read_indices(acc_idx: int) -> list[int]:
        acc = accessors[acc_idx]
        ctype = int(acc["componentType"])
        bv = buffer_views[int(acc["bufferView"])]
        buf = buffers[int(bv.get("buffer", 0))]
        fmt, width = {5121: ("<B", 1), 5123: ("<H", 2), 5125: ("<I", 4)}.get(ctype, ("", 0))
        if not fmt:
            raise ValueError(f"unsupported index componentType {ctype} in {path}")
        stride = int(bv.get("byteStride") or width)
        base = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        count = int(acc["count"])
        return [int(struct.unpack_from(fmt, buf, base + i * stride)[0]) for i in range(count)]

    def _decode_mesh(mesh_idx: int, world_m: Mat4, prefix: str) -> list[dict[str, Any]]:
        if mesh_idx < 0 or mesh_idx >= len(meshes):
            return []
        mesh = meshes[mesh_idx]
        flip_winding = _mat4_det3(world_m) < 0.0
        mname = str(mesh.get("name") or f"{prefix}_m{mesh_idx}")
        prims_out: list[dict[str, Any]] = []
        for pidx, prim in enumerate(mesh.get("primitives", [])):
            mode = int(prim.get("mode", 4))
            if mode not in {4, 5, 6}:
                continue
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            local_verts = _read_vec3_f32(int(attrs["POSITION"]))
            if len(local_verts) < 3:
                continue
            verts = [_mat4_apply(world_m, p) for p in local_verts]
            normals: list[Vec3] | None = None
            if "NORMAL" in attrs:
                raw_n = _read_vec3_f32(int(attrs["NORMAL"]))
                if len(raw_n) == len(verts):
                    normals = [_mat4_apply_normal(world_m, n) for n in raw_n]
            uvs = _read_uv2(int(attrs["TEXCOORD_0"])) if "TEXCOORD_0" in attrs else None
            if uvs is not None and len(uvs) != len(verts):
                uvs = None
            colors = _read_color4(int(attrs["COLOR_0"])) if "COLOR_0" in attrs else None
            if colors is not None and len(colors) != len(verts):
                colors = None

            idx_list = (
                _read_indices(int(prim["indices"]))
                if "indices" in prim
                else list(range(len(verts)))
            )
            tris: list[Tri] = []
            if mode == 4:
                for i in range(0, len(idx_list) - 2, 3):
                    a, b, c = idx_list[i], idx_list[i + 1], idx_list[i + 2]
                    if a != b and b != c and a != c:
                        tris.append((a, c, b) if flip_winding else (a, b, c))
            elif mode == 5:
                for i in range(len(idx_list) - 2):
                    a, b, c = idx_list[i], idx_list[i + 1], idx_list[i + 2]
                    if a == b or b == c or a == c:
                        continue
                    tri = (a, c, b) if (i % 2 == 1) else (a, b, c)
                    tris.append((tri[0], tri[2], tri[1]) if flip_winding else tri)
            elif mode == 6:
                for i in range(1, len(idx_list) - 1):
                    a, b, c = idx_list[0], idx_list[i], idx_list[i + 1]
                    if a != b and b != c and a != c:
                        tris.append((a, c, b) if flip_winding else (a, b, c))

            if tris:
                mat_i = prim.get("material")
                prims_out.append(
                    {
                        "name": f"{mname}_p{pidx}",
                        "vertices": verts,
                        "normals": normals,
                        "uvs": uvs,
                        "colors": colors,
                        "faces": tris,
                        "material_index": None if mat_i is None else int(mat_i),
                    }
                )
        return prims_out

    all_primitives: list[dict[str, Any]] = []
    nodes_world: list[dict[str, Any]] = []
    scenes = gltf.get("scenes", [])
    if nodes:
        if scenes:
            scene_idx = int(gltf.get("scene", 0))
            root_nodes = [int(n) for n in scenes[scene_idx].get("nodes", [])]
        else:
            child_set = {int(c) for nd in nodes for c in nd.get("children", [])}
            root_nodes = [i for i in range(len(nodes)) if i not in child_set]

        for rn in root_nodes:
            if rn < 0 or rn >= len(nodes):
                continue
            root_nd = nodes[rn]
            sub_prims: list[dict[str, Any]] = []

            def _walk_sub(nid: int, parent_m: Mat4, depth: int) -> None:
                if depth > 64 or nid < 0 or nid >= len(nodes):
                    return
                nd = nodes[nid]
                cur_m = _mat4_mul(parent_m, _node_local_mat4(nd))
                if "mesh" in nd:
                    sub_prims.extend(
                        _decode_mesh(int(nd["mesh"]), cur_m, str(nd.get("name") or f"node_{nid}"))
                    )
                for cid in nd.get("children", []):
                    _walk_sub(int(cid), cur_m, depth + 1)

            _walk_sub(rn, _EYE4, 0)
            all_primitives.extend(sub_prims)
            nodes_world.append(
                {
                    "node_index": rn,
                    "name": str(root_nd.get("name") or f"node_{rn}"),
                    "extras": dict(root_nd.get("extras") or {})
                    if isinstance(root_nd.get("extras"), dict)
                    else {},
                    "primitives": sub_prims,
                }
            )
        if not all_primitives:
            for midx in range(len(meshes)):
                mps = _decode_mesh(midx, _EYE4, f"mesh_{midx}")
                all_primitives.extend(mps)
                if mps:
                    nodes_world.append(
                        {
                            "node_index": midx,
                            "name": f"mesh_{midx}",
                            "extras": {},
                            "primitives": mps,
                        }
                    )
    else:
        for midx in range(len(meshes)):
            mps = _decode_mesh(midx, _EYE4, f"mesh_{midx}")
            all_primitives.extend(mps)
            if mps:
                nodes_world.append(
                    {"node_index": midx, "name": f"mesh_{midx}", "extras": {}, "primitives": mps}
                )

    if not all_primitives:
        raise ValueError(f"no triangle primitives found in GLB: {path}")

    return {
        "gltf": gltf,
        "images": images,
        "samplers": samplers,
        "textures": textures,
        "materials": materials,
        "primitives": all_primitives,
        "nodes_world": nodes_world,
    }


def align_visual_primitives(
    primitives: Sequence[dict[str, Any]],
    tf: dict[str, Any],
    *,
    scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Transform rich visual primitives (positions + normals) into SceneFactory's local Z-up frame."""
    up_axis = str(tf["up_axis"])
    yaw_90 = bool(tf["yaw_90"])
    sx, sy, sz = (float(v) for v in tf["scales"])
    ox, oy, oz = (float(v) for v in tf["offset"])
    sc = float(scale)
    out: list[dict[str, Any]] = []
    for pr in primitives:
        verts: list[Vec3] = []
        for v in pr["vertices"]:
            rx, ry, rz = _rotate_pt_up_axis(v, up_axis, yaw_90)
            verts.append(((rx * sx + ox) * sc, (ry * sy + oy) * sc, (rz * sz + oz) * sc))
        normals: list[Vec3] | None = None
        if pr.get("normals") is not None:
            normals = []
            for n in pr["normals"]:
                rnx, rny, rnz = _rotate_pt_up_axis(n, up_axis, yaw_90)
                nx, ny, nz = rnx / max(sx, 1e-9), rny / max(sy, 1e-9), rnz / max(sz, 1e-9)
                ln = math.sqrt(nx * nx + ny * ny + nz * nz)
                normals.append((nx / ln, ny / ln, nz / ln) if ln > 1e-12 else (0.0, 0.0, 1.0))
        out.append(
            {
                "name": pr["name"],
                "vertices": verts,
                "normals": normals,
                "uvs": pr.get("uvs"),
                "colors": pr.get("colors"),
                "faces": list(pr["faces"]),
                "material_index": pr.get("material_index"),
            }
        )
    return out


def _bounds_of_primitives(prims: Sequence[dict[str, Any]]) -> tuple[Vec3, Vec3]:
    xs = [v[0] for p in prims for v in p["vertices"]]
    ys = [v[1] for p in prims for v in p["vertices"]]
    zs = [v[2] for p in prims for v in p["vertices"]]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def _rotate_pt_up_axis(p: Vec3, up_axis: str, yaw_90: bool) -> Vec3:
    x, y, z = p
    if up_axis.upper() == "Y":
        # Rx(+90 deg): glTF Y-up (x, y_up, z_fwd) -> MuJoCo Z-up (x, -z_fwd, y_up)
        rx, ry, rz = x, -z, y
    else:
        rx, ry, rz = x, y, z
    if yaw_90:
        return (-ry, rx, rz)
    return (rx, ry, rz)


def compute_alignment_transform(
    prims: Sequence[dict[str, Any]],
    *,
    target_bbox_m: Vec3 | None = None,
    up_axis: str = "auto",
    scale_mode: str = "auto",
    has_top_support: bool = False,
) -> dict[str, Any]:
    """Determine up-axis, XY principal-axis alignment, scale, and bottom-anchored translation."""
    lo_raw, hi_raw = _bounds_of_primitives(prims)
    ext_z = (
        max(hi_raw[0] - lo_raw[0], 1e-6),
        max(hi_raw[1] - lo_raw[1], 1e-6),
        max(hi_raw[2] - lo_raw[2], 1e-6),
    )
    ext_y = (ext_z[0], ext_z[2], ext_z[1])  # extents after Rx(+90)

    resolved_up = up_axis.upper()
    if resolved_up == "AUTO":
        if target_bbox_m is not None:
            tb = target_bbox_m

            def _aspect_err(ext: Vec3) -> float:
                # Compare normalized sorted XY + Z aspect against target_bbox_m
                s_e = sum(ext)
                s_t = sum(tb) or 1.0
                ez = ext[2] / s_e
                tz = tb[2] / s_t
                exy = sorted((ext[0] / s_e, ext[1] / s_e))
                txy = sorted((tb[0] / s_t, tb[1] / s_t))
                return abs(ez - tz) * 2.0 + abs(exy[0] - txy[0]) + abs(exy[1] - txy[1])

            resolved_up = "Z" if _aspect_err(ext_z) + 0.08 < _aspect_err(ext_y) else "Y"
        else:
            resolved_up = "Y"

    ext_oriented = ext_y if resolved_up == "Y" else ext_z
    yaw_90 = False
    if target_bbox_m is not None:
        dx, dy, _ = ext_oriented
        bx, by, _ = target_bbox_m
        if (dx - dy) * (bx - by) < 0:
            r_src = max(dx / dy, dy / dx)
            r_tgt = max(bx / max(by, 1e-6), by / max(bx, 1e-6))
            if r_src > 1.12 and r_tgt > 1.12:
                yaw_90 = True

    rot_lo = [1e18, 1e18, 1e18]
    rot_hi = [-1e18, -1e18, -1e18]
    for pr in prims:
        for v in pr["vertices"]:
            rv = _rotate_pt_up_axis(v, resolved_up, yaw_90)
            for a in range(3):
                if rv[a] < rot_lo[a]:
                    rot_lo[a] = rv[a]
                if rv[a] > rot_hi[a]:
                    rot_hi[a] = rv[a]

    span = (
        max(rot_hi[0] - rot_lo[0], 1e-6),
        max(rot_hi[1] - rot_lo[1], 1e-6),
        max(rot_hi[2] - rot_lo[2], 1e-6),
    )
    final_bbox = target_bbox_m if target_bbox_m is not None else span
    ratios = (
        final_bbox[0] / span[0],
        final_bbox[1] / span[1],
        final_bbox[2] / span[2],
    )
    mode = scale_mode.lower()
    if mode == "auto":
        ratio_spread = max(ratios) / max(min(ratios), 1e-6)
        mode = "fit_bbox" if (has_top_support or ratio_spread <= 1.45) else "uniform_contain"

    if mode == "fit_bbox":
        scales: Vec3 = ratios
    else:
        u = min(ratios)
        scales = (u, u, u)

    # Center X/Y on 0 and anchor minimum Z directly to `-final_bbox[2] / 2` so resting poses match bbox_m.
    offset = (
        -scales[0] * (rot_lo[0] + rot_hi[0]) / 2.0,
        -scales[1] * (rot_lo[1] + rot_hi[1]) / 2.0,
        -final_bbox[2] / 2.0 - scales[2] * rot_lo[2],
    )
    return {
        "up_axis": resolved_up,
        "yaw_90": yaw_90,
        "scale_mode": mode,
        "scales": scales,
        "offset": offset,
        "bbox_m": final_bbox,
    }


def apply_alignment_transform(
    prims: Sequence[dict[str, Any]], tf: dict[str, Any]
) -> list[dict[str, Any]]:
    up_axis = str(tf["up_axis"])
    yaw_90 = bool(tf["yaw_90"])
    sx, sy, sz = tf["scales"]
    ox, oy, oz = tf["offset"]
    out: list[dict[str, Any]] = []
    for pr in prims:
        verts = []
        for v in pr["vertices"]:
            rx, ry, rz = _rotate_pt_up_axis(v, up_axis, yaw_90)
            verts.append((rx * sx + ox, ry * sy + oy, rz * sz + oz))
        faces = list(pr["faces"])
        if yaw_90:
            # (-y, x, z) is det = +1 (proper rotation), Rx(+90) is det = +1 -> winding preserved!
            pass
        out.append({"name": pr["name"], "vertices": verts, "faces": faces, "color": pr["color"]})
    return out


def _cluster_decimate_mesh(
    vertices: Sequence[Vec3],
    faces: Sequence[Tri],
    *,
    target_faces: int,
) -> tuple[list[Vec3], list[Tri]]:
    """Fast spatial vertex-clustering mesh decimation in pure Python stdlib."""
    if len(faces) <= target_faces:
        # Compact unreferenced vertices only.
        used: dict[int, int] = {}
        new_verts: list[Vec3] = []
        new_faces: list[Tri] = []
        for a, b, c in faces:
            if a == b or b == c or a == c:
                continue
            for idx in (a, b, c):
                if idx not in used:
                    used[idx] = len(new_verts)
                    new_verts.append(vertices[idx])
            new_faces.append((used[a], used[b], used[c]))
        return new_verts, new_faces

    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    zs = [v[2] for v in vertices]
    diag = math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2)
    if diag <= 1e-9:
        return list(vertices[:4]), list(faces[:2])

    def _run_cell(cell: float) -> tuple[list[Vec3], list[Tri]]:
        inv = 1.0 / cell
        buckets: dict[tuple[int, int, int], list[float]] = {}
        cell_id: dict[tuple[int, int, int], int] = {}
        v_map = [0] * len(vertices)
        for idx, (vx, vy, vz) in enumerate(vertices):
            key = (int(math.floor(vx * inv)), int(math.floor(vy * inv)), int(math.floor(vz * inv)))
            cid = cell_id.get(key)
            if cid is None:
                cid = len(cell_id)
                cell_id[key] = cid
                buckets[key] = [vx, vy, vz, 1.0]
            else:
                acc = buckets[key]
                acc[0] += vx
                acc[1] += vy
                acc[2] += vz
                acc[3] += 1.0
            v_map[idx] = cid

        c_verts: list[Vec3] = [(0.0, 0.0, 0.0)] * len(cell_id)
        for key, cid in cell_id.items():
            acc = buckets[key]
            n = acc[3]
            c_verts[cid] = (acc[0] / n, acc[1] / n, acc[2] / n)

        seen_tris: set[tuple[int, int, int]] = set()
        c_faces: list[Tri] = []
        for a, b, c in faces:
            ma, mb, mc = v_map[a], v_map[b], v_map[c]
            if ma == mb or mb == mc or ma == mc:
                continue
            canon = tuple(sorted((ma, mb, mc)))
            if canon in seen_tris:
                continue
            seen_tris.add(canon)  # type: ignore[arg-type]
            c_faces.append((ma, mb, mc))
        return c_verts, c_faces

    lo_cell = diag / 220.0
    hi_cell = diag / 4.0
    best_v, best_f = list(vertices), list(faces)
    for _ in range(11):
        mid = 0.5 * (lo_cell + hi_cell)
        cv, cf = _run_cell(mid)
        if len(cf) >= 4:
            best_v, best_f = cv, cf
        if len(cf) > target_faces:
            lo_cell = mid
        else:
            hi_cell = mid
    return best_v, best_f


def _ensure_3d_thickness(verts: list[Vec3], min_span: float = 2e-4) -> list[Vec3]:
    if len(verts) < 4:
        while len(verts) < 4:
            base = verts[-1] if verts else (0.0, 0.0, 0.0)
            verts.append((base[0] + min_span, base[1] + min_span, base[2] + min_span))
    out = [list(v) for v in verts]
    for axis in range(3):
        vals = [v[axis] for v in out]
        if max(vals) - min(vals) < min_span:
            out[0][axis] -= min_span * 0.5
            out[-1][axis] += min_span * 0.5
    return [(round(v[0], 6), round(v[1], 6), round(v[2], 6)) for v in out]


def build_visual_parts(
    aligned_prims: Sequence[dict[str, Any]],
    *,
    max_visual_tris: int = 800,
) -> list[dict[str, Any]]:
    """Group primitives by RGB color and decimate into crisp, compact 3D visual meshes."""
    by_color: dict[tuple[int, int, int], dict[str, Any]] = {}
    for pr in aligned_prims:
        c = pr["color"]
        ckey = (int(round(c[0] * 50)), int(round(c[1] * 50)), int(round(c[2] * 50)))
        grp = by_color.get(ckey)
        if grp is None:
            grp = {
                "color": [round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)],
                "verts": [],
                "faces": [],
            }
            by_color[ckey] = grp
        base_idx = len(grp["verts"])
        grp["verts"].extend(pr["vertices"])
        grp["faces"].extend((a + base_idx, b + base_idx, d + base_idx) for a, b, d in pr["faces"])

    total_tris = sum(len(g["faces"]) for g in by_color.values()) or 1
    visual_parts: list[dict[str, Any]] = []
    for g_idx, grp in enumerate(by_color.values()):
        share = max(24, int(round(max_visual_tris * (len(grp["faces"]) / total_tris))))
        dv, df = _cluster_decimate_mesh(grp["verts"], grp["faces"], target_faces=share)
        if len(df) < 2 or len(dv) < 3:
            continue
        safe_v = _ensure_3d_thickness(dv)
        visual_parts.append(
            {
                "name": f"vis_{g_idx:02d}",
                "role": "visual",
                "color": grp["color"],
                "vertices": [list(v) for v in safe_v],
                "faces": [list(f) for f in df],
            }
        )
    return visual_parts


def _cuboid_part(
    name: str,
    lo: Vec3,
    hi: Vec3,
    color: Sequence[float],
    *,
    role: str = "collision",
) -> dict[str, Any]:
    x0, y0, z0 = (round(v, 6) for v in lo)
    x1, y1, z1 = (round(max(hi[i], lo[i] + 1e-3), 6) for i in range(3))
    verts = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ]
    faces = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]
    return {
        "name": name,
        "role": role,
        "color": [round(float(c), 4) for c in color[:3]],
        "vertices": verts,
        "faces": faces,
    }


def _connected_components(
    prims: Sequence[dict[str, Any]],
) -> list[tuple[list[Vec3], list[Tri], Vec3]]:
    """Split triangle soup into connected triangle islands (recovers individual convex hulls)."""
    out: list[tuple[list[Vec3], list[Tri], Vec3]] = []
    for pr in prims:
        verts: list[Vec3] = pr["vertices"]
        faces: list[Tri] = pr["faces"]
        if not faces:
            continue
        # Weld vertices by 0.05mm quantization to connect shared triangle edges.
        pos_to_canon: dict[tuple[int, int, int], int] = {}
        v_to_canon = [0] * len(verts)
        for vi, (x, y, z) in enumerate(verts):
            q = (int(round(x * 20000)), int(round(y * 20000)), int(round(z * 20000)))
            ci = pos_to_canon.get(q)
            if ci is None:
                ci = vi
                pos_to_canon[q] = ci
            v_to_canon[vi] = ci

        v_to_faces: dict[int, list[int]] = collections.defaultdict(list)
        for fi, (a, b, c) in enumerate(faces):
            v_to_faces[v_to_canon[a]].append(fi)
            v_to_faces[v_to_canon[b]].append(fi)
            v_to_faces[v_to_canon[c]].append(fi)

        seen_f = [False] * len(faces)
        for start_f in range(len(faces)):
            if seen_f[start_f]:
                continue
            queue = collections.deque([start_f])
            seen_f[start_f] = True
            comp_f_idx: list[int] = []
            while queue:
                cur = queue.popleft()
                comp_f_idx.append(cur)
                a, b, c = faces[cur]
                for cv in (v_to_canon[a], v_to_canon[b], v_to_canon[c]):
                    for nf in v_to_faces[cv]:
                        if not seen_f[nf]:
                            seen_f[nf] = True
                            queue.append(nf)
            used: dict[int, int] = {}
            c_verts: list[Vec3] = []
            c_faces: list[Tri] = []
            for fi in comp_f_idx:
                a, b, c = faces[fi]
                for vi in (a, b, c):
                    if vi not in used:
                        used[vi] = len(c_verts)
                        c_verts.append(verts[vi])
                c_faces.append((used[a], used[b], used[c]))
            if len(c_verts) >= 4 and len(c_faces) >= 2:
                out.append((c_verts, c_faces, pr["color"]))
    return out


def build_collision_parts_from_decomp_glb(
    collision_glb_path: str | Path,
    tf: dict[str, Any],
    *,
    fallback_color: Vec3 = (0.7, 0.7, 0.7),
) -> list[dict[str, Any]]:
    """Extract exact convex hull collision parts from a pre-decomposed `*_cv_decomp.glb`."""
    raw_prims = parse_glb_primitives(collision_glb_path, fallback_color=fallback_color)
    aligned = apply_alignment_transform(raw_prims, tf)
    islands = _connected_components(aligned)
    parts: list[dict[str, Any]] = []
    for idx, (verts, faces, color) in enumerate(islands[:48]):
        dv, df = _cluster_decimate_mesh(verts, faces, target_faces=64)
        xs = [v[0] for v in dv]
        ys = [v[1] for v in dv]
        zs = [v[2] for v in dv]
        if (
            len(dv) < 4
            or len(df) < 4
            or min(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) < 8e-4
        ):
            parts.append(
                _cuboid_part(
                    f"col_{idx:02d}",
                    (min(xs), min(ys), min(zs)),
                    (max(xs), max(ys), max(zs)),
                    color,
                )
            )
        else:
            parts.append(
                {
                    "name": f"col_{idx:02d}",
                    "role": "collision",
                    "color": [round(float(c), 4) for c in color[:3]],
                    "vertices": [[round(v[0], 6), round(v[1], 6), round(v[2], 6)] for v in dv],
                    "faces": [list(f) for f in df],
                }
            )
    return parts


def build_voxel_collision_parts(
    aligned_prims: Sequence[dict[str, Any]],
    bbox_m: Vec3,
    *,
    color: Sequence[float] = (0.7, 0.7, 0.7),
    grid_res: tuple[int, int, int] = (8, 8, 8),
    support_surfaces: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Decompose an arbitrary triangle mesh into merged 3D cuboids preserving cavities & flat supports."""
    lo, hi = _bounds_of_primitives(aligned_prims)
    # Clamp outer bounds slightly to declared bbox_m centered at (0,0,0)
    x_min, y_min, z_min = lo[0], lo[1], -bbox_m[2] / 2.0
    x_max, y_max, z_max = hi[0], hi[1], max(hi[2], lo[2] + 1e-3)
    sx = max(x_max - x_min, 1e-4)
    sy = max(y_max - y_min, 1e-4)
    sz = max(z_max - z_min, 1e-4)

    nx = max(2, min(grid_res[0], int(max(2, round(sx / 0.012)))))
    ny = max(2, min(grid_res[1], int(max(2, round(sy / 0.012)))))
    nz = max(2, min(grid_res[2], int(max(2, round(sz / 0.012)))))
    dx, dy, dz = sx / nx, sy / ny, sz / nz

    occupied: set[tuple[int, int, int]] = set()

    def _mark(px: float, py: float, pz: float) -> None:
        ix = max(0, min(nx - 1, int((px - x_min) / dx)))
        iy = max(0, min(ny - 1, int((py - y_min) / dy)))
        iz = max(0, min(nz - 1, int((pz - z_min) / dz)))
        occupied.add((ix, iy, iz))

    min_cell = min(dx, dy, dz)
    for pr in aligned_prims:
        verts = pr["vertices"]
        for a, b, c in pr["faces"]:
            pa, pb, pc = verts[a], verts[b], verts[c]
            max_edge = max(
                math.dist(pa, pb),
                math.dist(pb, pc),
                math.dist(pc, pa),
            )
            steps = max(1, min(10, int(math.ceil(max_edge / max(min_cell * 0.75, 1e-4)))))
            for u_i in range(steps + 1):
                u = u_i / steps
                for v_i in range(steps + 1 - u_i):
                    v = v_i / steps
                    w = 1.0 - u - v
                    _mark(
                        u * pa[0] + v * pb[0] + w * pc[0],
                        u * pa[1] + v * pb[1] + w * pc[1],
                        u * pa[2] + v * pb[2] + w * pc[2],
                    )

    if not occupied:
        return [
            _cuboid_part(
                "col_00",
                (-bbox_m[0] / 2.0, -bbox_m[1] / 2.0, -bbox_m[2] / 2.0),
                (bbox_m[0] / 2.0, bbox_m[1] / 2.0, bbox_m[2] / 2.0),
                color,
            )
        ]

    # Greedy 3D box merging over occupied voxels
    remaining = set(occupied)
    boxes: list[tuple[int, int, int, int, int, int]] = []
    while remaining:
        ix0, iy0, iz0 = min(remaining, key=lambda t: (t[2], t[1], t[0]))
        ix1 = ix0
        while (ix1 + 1, iy0, iz0) in remaining:
            ix1 += 1
        iy1 = iy0
        while all((x, iy1 + 1, iz0) in remaining for x in range(ix0, ix1 + 1)):
            iy1 += 1
        iz1 = iz0
        while all(
            (x, y, iz1 + 1) in remaining for x in range(ix0, ix1 + 1) for y in range(iy0, iy1 + 1)
        ):
            iz1 += 1
        for x in range(ix0, ix1 + 1):
            for y in range(iy0, iy1 + 1):
                for z in range(iz0, iz1 + 1):
                    remaining.discard((x, y, z))
        boxes.append((ix0, iy0, iz0, ix1 + 1, iy1 + 1, iz1 + 1))

    # Cap collision box count if very fragmented by keeping largest + boundary boxes or coarsening.
    if len(boxes) > 24 and max(nx, ny, nz) > 4:
        return build_voxel_collision_parts(
            aligned_prims,
            bbox_m,
            color=color,
            grid_res=(max(4, nx - 2), max(4, ny - 2), max(4, nz - 2)),
            support_surfaces=support_surfaces,
        )

    parts: list[dict[str, Any]] = []
    for idx, (ix0, iy0, iz0, ix1, iy1, iz1) in enumerate(boxes):
        blo = (x_min + ix0 * dx, y_min + iy0 * dy, z_min + iz0 * dz)
        bhi = (x_min + ix1 * dx, y_min + iy1 * dy, z_min + iz1 * dz)
        # Trim vertical voxel-quantization overshoot on interior flat support planes (e.g. sofa/chair seat).
        for surf in support_surfaces:
            if str(surf.get("name", "")).lower() == "rim":
                continue
            sc = surf.get("center")
            ss = surf.get("size")
            if (
                isinstance(sc, (list, tuple))
                and len(sc) == 3
                and isinstance(ss, (list, tuple))
                and len(ss) >= 2
            ):
                scx, scy, scz = float(sc[0]), float(sc[1]), float(sc[2])
                shx, shy = float(ss[0]) / 2.0, float(ss[1]) / 2.0
                if (
                    blo[0] >= scx - shx - dx * 0.6
                    and bhi[0] <= scx + shx + dx * 0.6
                    and blo[1] >= scy - shy - dy * 0.6
                    and bhi[1] <= scy + shy + dy * 0.6
                    and blo[2] < scz < bhi[2] <= scz + dz + 0.02
                ):
                    bhi = (bhi[0], bhi[1], scz)
        if bhi[2] - blo[2] >= 2e-3:
            parts.append(_cuboid_part(f"col_{idx:02d}", blo, bhi, color))

    # Ensure declared horizontal support surfaces (e.g. tabletop, sofa seat, counter top) have an exact flat slab.
    for s_idx, surf in enumerate(support_surfaces):
        center = surf.get("center")
        size = surf.get("size")
        if (
            isinstance(center, (list, tuple))
            and len(center) == 3
            and isinstance(size, (list, tuple))
            and len(size) >= 2
        ):
            cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
            hx, hy = float(size[0]) / 2.0, float(size[1]) / 2.0
            slab_th = min(0.016, max(0.004, bbox_m[2] * 0.08))
            parts.append(
                _cuboid_part(
                    f"col_support_{s_idx}",
                    (cx - hx, cy - hy, cz - slab_th),
                    (cx + hx, cy + hy, cz),
                    color,
                )
            )
    return parts


def extract_cavity_profile(
    parts_or_prims: Sequence[dict[str, Any]],
    bbox_m: Vec3,
    *,
    grid_n: int = 36,
) -> dict[str, Any] | None:
    """Detect an open-top concave container cavity (`inner_well` + `rim`) via top-down 2.5D heightfield.

    Uses a 4-cardinal-direction enclosure invariant (`min(max_+X, max_-X, max_+Y, max_-Y) - z_cell`)
    on the highest `+Z` raycast surface `H(x, y)`. Closed containers (kettles with lids), solid tables,
    3-sided sofa seats, and tiered stands with central poles are naturally excluded without category rules.
    """
    visual_subset = [p for p in parts_or_prims if p.get("role") == "visual"]
    source_parts = visual_subset if visual_subset else list(parts_or_prims)
    tris_3d: list[tuple[Vec3, Vec3, Vec3]] = []
    for pr in source_parts:
        verts = pr.get("vertices") or ()
        faces = pr.get("faces") or ()
        for f in faces:
            if len(f) >= 3:
                pa, pb, pc = verts[int(f[0])], verts[int(f[1])], verts[int(f[2])]
                tris_3d.append(
                    (
                        (float(pa[0]), float(pa[1]), float(pa[2])),
                        (float(pb[0]), float(pb[1]), float(pb[2])),
                        (float(pc[0]), float(pc[1]), float(pc[2])),
                    )
                )
    if not tris_3d:
        return None

    xs_all = [p[0] for tri in tris_3d for p in tri]
    ys_all = [p[1] for tri in tris_3d for p in tri]
    x_min, x_max = min(xs_all), max(xs_all)
    y_min, y_max = min(ys_all), max(ys_all)
    sx = max(x_max - x_min, 1e-4)
    sy = max(y_max - y_min, 1e-4)
    n = max(16, int(grid_n))
    dx, dy = sx / n, sy / n

    height: list[list[float | None]] = [[None] * n for _ in range(n)]
    for pa, pb, pc in tris_3d:
        # Project triangle onto XY grid cells overlapping its 2D AABB
        tx0 = max(0, int((min(pa[0], pb[0], pc[0]) - x_min) / dx))
        tx1 = min(n - 1, int((max(pa[0], pb[0], pc[0]) - x_min) / dx))
        ty0 = max(0, int((min(pa[1], pb[1], pc[1]) - y_min) / dy))
        ty1 = min(n - 1, int((max(pa[1], pb[1], pc[1]) - y_min) / dy))
        denom = (pb[1] - pc[1]) * (pa[0] - pc[0]) + (pc[0] - pb[0]) * (pa[1] - pc[1])
        if abs(denom) < 1e-11:
            continue
        inv_d = 1.0 / denom
        for ix in range(tx0, tx1 + 1):
            gx = x_min + (ix + 0.5) * dx
            for iy in range(ty0, ty1 + 1):
                gy = y_min + (iy + 0.5) * dy
                w1 = ((pb[1] - pc[1]) * (gx - pc[0]) + (pc[0] - pb[0]) * (gy - pc[1])) * inv_d
                if w1 < -1e-4:
                    continue
                w2 = ((pc[1] - pa[1]) * (gx - pc[0]) + (pa[0] - pc[0]) * (gy - pc[1])) * inv_d
                if w2 < -1e-4:
                    continue
                w3 = 1.0 - w1 - w2
                if w3 < -1e-4:
                    continue
                hz = w1 * pa[2] + w2 * pb[2] + w3 * pc[2]
                prev = height[ix][iy]
                if prev is None or hz > prev:
                    height[ix][iy] = hz

    enclosure: list[list[float]] = [[0.0] * n for _ in range(n)]
    best_enc = 0.0
    seed_ij: tuple[int, int] | None = None
    best_rim_est = 0.0

    for ix in range(1, n - 1):
        for iy in range(1, n - 1):
            h0 = height[ix][iy]
            if h0 is None:
                continue
            m_px = max(
                (height[x][iy] for x in range(ix + 1, n) if height[x][iy] is not None), default=h0
            )
            m_nx = max(
                (height[x][iy] for x in range(0, ix) if height[x][iy] is not None), default=h0
            )
            m_py = max(
                (height[ix][y] for y in range(iy + 1, n) if height[ix][y] is not None), default=h0
            )
            m_ny = max(
                (height[ix][y] for y in range(0, iy) if height[ix][y] is not None), default=h0
            )
            enc = min(m_px, m_nx, m_py, m_ny) - h0
            if enc > 0.0:
                enclosure[ix][iy] = enc
                if enc > best_enc:
                    best_enc = enc
                    seed_ij = (ix, iy)
                    rings = sorted((m_px, m_nx, m_py, m_ny))
                    best_rim_est = 0.5 * (rings[1] + rings[2])

    min_depth = max(0.007, min(0.014, bbox_m[2] * 0.16))
    if seed_ij is None or best_enc < min_depth:
        return None

    # Flood-fill connected cavity basin around `seed_ij`
    basin: set[tuple[int, int]] = {seed_ij}
    q: collections.deque[tuple[int, int]] = collections.deque([seed_ij])
    enc_floor = max(0.0035, 0.22 * best_enc)
    while q:
        cx_i, cy_i = q.popleft()
        for nx_i, ny_i in ((cx_i + 1, cy_i), (cx_i - 1, cy_i), (cx_i, cy_i + 1), (cx_i, cy_i - 1)):
            if 0 <= nx_i < n and 0 <= ny_i < n and (nx_i, ny_i) not in basin:
                if height[nx_i][ny_i] is not None and enclosure[nx_i][ny_i] >= enc_floor:
                    basin.add((nx_i, ny_i))
                    q.append((nx_i, ny_i))

    if len(basin) < 6:
        return None

    basin_hs = sorted(height[ix][iy] for ix, iy in basin if height[ix][iy] is not None)  # type: ignore[misc]
    well_bottom_z = basin_hs[max(0, int(0.15 * len(basin_hs)))]
    rim_z = max(best_rim_est, well_bottom_z + best_enc)
    depth_m = rim_z - well_bottom_z
    if depth_m < min_depth:
        return None

    # Flat/gentle inner well region where items rest without sliding off steep rim slopes
    well_z_cap = well_bottom_z + max(0.005, 0.30 * depth_m)
    well_cells = [(ix, iy) for ix, iy in basin if (height[ix][iy] or 0.0) <= well_z_cap]
    if len(well_cells) < 4:
        well_cells = list(basin)

    w_xs = [x_min + (ix + 0.5) * dx for ix, _ in well_cells]
    w_ys = [y_min + (iy + 0.5) * dy for _, iy in well_cells]
    cx = 0.5 * (min(w_xs) + max(w_xs))
    cy = 0.5 * (min(w_ys) + max(w_ys))
    well_sx = max(max(w_xs) - min(w_xs) + 0.5 * dx, dx)
    well_sy = max(max(w_ys) - min(w_ys) + 0.5 * dy, dy)

    # Measure opening radius along 8 rays from `(cx, cy)` to surrounding rim peaks
    ray_rim_radii: list[float] = []
    ray_well_radii: list[float] = []
    step_len = 0.5 * min(dx, dy)
    max_march = math.hypot(sx, sy)
    for k in range(8):
        ang = k * (math.pi / 4.0)
        ux, uy = math.cos(ang), math.sin(ang)
        peak_h = well_bottom_z
        peak_r = 0.5 * min(well_sx, well_sy)
        well_r = 0.0
        r = step_len
        while r <= max_march:
            px, py = cx + ux * r, cy + uy * r
            ix = int((px - x_min) / dx)
            iy = int((py - y_min) / dy)
            if not (0 <= ix < n and 0 <= iy < n):
                break
            hv = height[ix][iy]
            if hv is None:
                if peak_h > well_bottom_z + 0.4 * depth_m:
                    break
            else:
                if hv <= well_z_cap and peak_h <= well_z_cap + 0.003:
                    well_r = r
                if hv > peak_h:
                    peak_h = hv
                    peak_r = r
                elif peak_h >= well_bottom_z + 0.6 * depth_m and hv < peak_h - 0.35 * depth_m:
                    break
            r += step_len
        ray_rim_radii.append(peak_r)
        ray_well_radii.append(max(well_r, 0.25 * min(well_sx, well_sy)))

    ray_rim_radii.sort()
    ray_well_radii.sort()
    opening_r = ray_rim_radii[len(ray_rim_radii) // 2]
    well_r = min(0.5 * min(well_sx, well_sy), ray_well_radii[len(ray_well_radii) // 2])
    if well_r < 0.018 or opening_r < 0.024:
        return None
    # Exclude narrow furniture crevices (e.g. gap behind sofa cushions) via aspect ratio & footprint share.
    well_aspect = max(well_sx, well_sy) / max(min(well_sx, well_sy), 1e-4)
    footprint_area = max(bbox_m[0] * bbox_m[1], 1e-5)
    if well_aspect > 2.6 or (math.pi * opening_r * opening_r) / footprint_area < 0.14:
        return None

    return {
        "center_xy": [round(cx, 5), round(cy, 5)],
        "well_size_xy": [
            round(min(well_sx, 2.0 * opening_r * 0.92), 5),
            round(min(well_sy, 2.0 * opening_r * 0.92), 5),
        ],
        "well_radius_m": round(well_r, 5),
        "opening_radius_m": round(max(opening_r, well_r + 0.004), 5),
        "well_bottom_z": round(well_bottom_z, 5),
        "rim_z": round(rim_z, 5),
        "depth_m": round(depth_m, 5),
    }


def _try_coacd_collision_parts(
    aligned_prims: Sequence[dict[str, Any]],
    *,
    color: Sequence[float] = (0.7, 0.7, 0.7),
) -> list[dict[str, Any]] | None:
    """Optional hook: use external `coacd` approximate convex decomposition when installed."""
    import importlib

    try:
        coacd = importlib.import_module("coacd")
        np = importlib.import_module("numpy")
    except Exception:
        return None
    verts_all: list[Vec3] = []
    faces_all: list[Tri] = []
    for pr in aligned_prims:
        base = len(verts_all)
        verts_all.extend(pr["vertices"])
        for a, b, c in pr["faces"]:
            faces_all.append((base + a, base + b, base + c))
    if len(verts_all) < 4 or len(faces_all) < 4:
        return None
    try:
        mesh = coacd.Mesh(np.asarray(verts_all, dtype=float), np.asarray(faces_all, dtype=int))
        hulls = coacd.run_coacd(mesh, threshold=0.05, max_convex_hull=28)
    except Exception:
        return None
    out: list[dict[str, Any]] = []
    rgb = [round(float(c), 4) for c in color[:3]]
    for idx, (hv, hf) in enumerate(hulls):
        v_list = [[round(float(p[0]), 6), round(float(p[1]), 6), round(float(p[2]), 6)] for p in hv]
        f_list = [[int(t[0]), int(t[1]), int(t[2])] for t in hf]
        if len(v_list) >= 4 and len(f_list) >= 4:
            out.append(
                {
                    "name": f"col_{idx:02d}",
                    "role": "collision",
                    "color": rgb,
                    "vertices": v_list,
                    "faces": f_list,
                }
            )
    return out or None


def build_concave_vessel_collision_parts(
    aligned_prims: Sequence[dict[str, Any]],
    bbox_m: Vec3,
    cavity: dict[str, Any],
    *,
    color: Sequence[float] = (0.7, 0.7, 0.7),
    n_sectors: int = 16,
) -> list[dict[str, Any]]:
    """Build smooth radial-bevel convex wedges + flat well floor + exterior handle boxes for concave vessels."""
    lo, hi = _bounds_of_primitives(aligned_prims)
    z_ext_min = max(lo[2], -bbox_m[2] / 2.0)
    cx, cy = float(cavity["center_xy"][0]), float(cavity["center_xy"][1])
    r_well = max(0.012, float(cavity["well_radius_m"]))
    r_open = max(r_well + 0.006, float(cavity["opening_radius_m"]))
    z_well = max(z_ext_min + 0.003, float(cavity["well_bottom_z"]))
    z_rim = max(z_well + 0.006, min(hi[2], float(cavity["rim_z"])))
    wall_th = max(0.005, min(0.022, 0.14 * r_open))
    r_outer = r_open + wall_th
    rgb = [round(float(c), 4) for c in color[:3]]

    parts: list[dict[str, Any]] = []
    # 1) Convex 12-sided prism floor under the inner well `[z_ext_min, z_well]`
    n_fl = 12
    r_fl = min(r_outer * 0.96, max(r_well * 1.12, 0.5 * (r_well + r_open)))
    fl_verts: list[list[float]] = []
    for z_lv in (z_ext_min, z_well):
        for k in range(n_fl):
            ang = k * (2.0 * math.pi / n_fl)
            fl_verts.append(
                [
                    round(cx + r_fl * math.cos(ang), 6),
                    round(cy + r_fl * math.sin(ang), 6),
                    round(z_lv, 6),
                ]
            )
    fl_faces: list[list[int]] = []
    for k in range(1, n_fl - 1):
        fl_faces.append([0, k + 1, k])
        fl_faces.append([n_fl, n_fl + k, n_fl + k + 1])
    for k in range(n_fl):
        kn = (k + 1) % n_fl
        fl_faces.append([k, kn, n_fl + kn])
        fl_faces.append([k, n_fl + kn, n_fl + k])
    parts.append(
        {
            "name": "col_well_floor",
            "role": "collision",
            "color": rgb,
            "vertices": fl_verts,
            "faces": fl_faces,
        }
    )

    # 2) `n_sectors` smooth beveled convex wall wedges around `(cx, cy)`
    ns = max(8, int(n_sectors))
    r_in_bot = max(0.008, r_well * 0.98)
    r_out_bot = max(r_in_bot + 0.005, min(r_outer, r_fl))
    r_in_top = max(r_in_bot + 0.002, r_open - 0.35 * wall_th)
    r_out_top = max(r_in_top + 0.005, r_outer)
    wedge_faces = [
        [0, 1, 2],
        [0, 2, 3],  # bottom
        [4, 6, 5],
        [4, 7, 6],  # top
        [0, 4, 5],
        [0, 5, 1],  # inner bevel face (smooth conical slope!)
        [3, 2, 6],
        [3, 6, 7],  # outer wall
        [0, 3, 7],
        [0, 7, 4],  # sector side 0
        [1, 5, 6],
        [1, 6, 2],  # sector side 1
    ]
    for s_idx in range(ns):
        a0 = s_idx * (2.0 * math.pi / ns)
        a1 = (s_idx + 1) * (2.0 * math.pi / ns)
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        wv = [
            [round(cx + r_in_bot * c0, 6), round(cy + r_in_bot * s0, 6), round(z_ext_min, 6)],
            [round(cx + r_in_bot * c1, 6), round(cy + r_in_bot * s1, 6), round(z_ext_min, 6)],
            [round(cx + r_out_bot * c1, 6), round(cy + r_out_bot * s1, 6), round(z_ext_min, 6)],
            [round(cx + r_out_bot * c0, 6), round(cy + r_out_bot * s0, 6), round(z_ext_min, 6)],
            [round(cx + r_in_top * c0, 6), round(cy + r_in_top * s0, 6), round(z_rim, 6)],
            [round(cx + r_in_top * c1, 6), round(cy + r_in_top * s1, 6), round(z_rim, 6)],
            [round(cx + r_out_top * c1, 6), round(cy + r_out_top * s1, 6), round(z_rim, 6)],
            [round(cx + r_out_top * c0, 6), round(cy + r_out_top * s0, 6), round(z_rim, 6)],
        ]
        parts.append(
            {
                "name": f"col_wall_{s_idx:02d}",
                "role": "collision",
                "color": rgb,
                "vertices": wv,
                "faces": wedge_faces,
            }
        )

    # 3) Exterior appendages outside the bowl ring (e.g. frying pan handle, pot/mug ear handles)
    ext_pts_by_quad: dict[int, list[Vec3]] = {}
    r_cut = r_out_top * 1.06
    for pr in aligned_prims:
        for vx, vy, vz in pr["vertices"]:
            dx_c, dy_c = vx - cx, vy - cy
            if math.hypot(dx_c, dy_c) > r_cut:
                q_idx = int(((math.atan2(dy_c, dx_c) + math.pi) / (2.0 * math.pi)) * 4.0) % 4
                ext_pts_by_quad.setdefault(q_idx, []).append((vx, vy, vz))
    for q_idx, pts in sorted(ext_pts_by_quad.items()):
        if len(pts) < 3:
            continue
        pxs = [p[0] for p in pts]
        pys = [p[1] for p in pts]
        pzs = [p[2] for p in pts]
        blo = (min(pxs), min(pys), min(pzs))
        bhi = (
            max(max(pxs), blo[0] + 0.006),
            max(max(pys), blo[1] + 0.006),
            max(max(pzs), blo[2] + 0.006),
        )
        parts.append(_cuboid_part(f"col_handle_{q_idx}", blo, bhi, color))

    return parts


def convert_glb_to_geometry(
    glb_path: str | Path,
    *,
    target_bbox_m: Vec3 | None = None,
    up_axis: str = "auto",
    scale_mode: str = "auto",
    fallback_color: Vec3 = (0.72, 0.72, 0.72),
    collision_glb_path: str | Path | None = None,
    support_surfaces: Sequence[dict[str, Any]] = (),
    max_visual_tris: int = 800,
    prefer_coacd: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert a `.glb` file into a SceneFactory `geometry.json` dict and transform metadata."""
    raw_prims = parse_glb_primitives(glb_path, fallback_color=fallback_color)
    has_top_sup = any(
        s.get("name") in {"top", "cooktop"}
        and isinstance(s.get("center"), (list, tuple))
        and len(s["center"]) == 3
        and target_bbox_m is not None
        and abs(float(s["center"][2]) - target_bbox_m[2] / 2.0) < 0.05
        for s in support_surfaces
    )
    tf = compute_alignment_transform(
        raw_prims,
        target_bbox_m=target_bbox_m,
        up_axis=up_axis,
        scale_mode=scale_mode,
        has_top_support=has_top_sup,
    )
    aligned = apply_alignment_transform(raw_prims, tf)
    visual_parts = build_visual_parts(aligned, max_visual_tris=max_visual_tris)
    cavity = extract_cavity_profile(aligned, tf["bbox_m"])

    col_method = "voxel"
    if collision_glb_path is not None and Path(collision_glb_path).is_file():
        collision_parts = build_collision_parts_from_decomp_glb(
            collision_glb_path, tf, fallback_color=fallback_color
        )
        col_method = "decomp_glb"
    else:
        coacd_parts = (
            _try_coacd_collision_parts(aligned, color=fallback_color) if prefer_coacd else None
        )
        if coacd_parts:
            collision_parts = coacd_parts
            col_method = "coacd"
        elif cavity is not None and float(cavity.get("well_radius_m", 0.0)) >= 0.022:
            collision_parts = build_concave_vessel_collision_parts(
                aligned, tf["bbox_m"], cavity, color=fallback_color
            )
            col_method = "radial_concave_vessel"
        else:
            collision_parts = build_voxel_collision_parts(
                aligned,
                tf["bbox_m"],
                color=fallback_color,
                support_surfaces=support_surfaces,
            )

    geometry_payload: dict[str, Any] = {"parts": [*visual_parts, *collision_parts]}
    if cavity is not None:
        geometry_payload["cavity"] = cavity
    meta = {
        "bbox_m": [round(float(v), 5) for v in tf["bbox_m"]],
        "up_axis": tf["up_axis"],
        "yaw_90": tf["yaw_90"],
        "scale_mode": tf["scale_mode"],
        "collision_method": col_method,
        "has_cavity": cavity is not None,
        "cavity": cavity,
        "visual_part_count": len(visual_parts),
        "collision_part_count": len(collision_parts),
        "visual_triangle_count": sum(len(p["faces"]) for p in visual_parts),
    }
    return geometry_payload, meta
