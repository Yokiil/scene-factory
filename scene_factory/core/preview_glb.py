"""Export visible MuJoCo geometry as a self-contained Y-up, metre-scale GLB preview."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path


def _surface(kind, size, mj, np):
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
    faces = []
    for j in range(len(rings) - 1):
        for i in range(n):
            a, b = j * n + i, j * n + (i + 1) % n
            if j:
                faces.append((a, b, a + n))
            if j + 2 < len(rings):
                faces.append((b, b + n, a + n))
    return np.array(points) * scale, faces


def _shading(points, faces, np):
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


def _surface_groups(kind, size, tri, face, textured, mj, np):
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


def export_glb(xml: str, path: Path, patches: dict[str, bytes] | None = None) -> dict:
    import mujoco
    import numpy as np

    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    doc = {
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

    def add(array, vertex):
        array = np.ascontiguousarray(array, dtype="<f4" if vertex else "<u4")
        item = {
            "componentType": 5126 if vertex else 5125,
            "count": len(array),
            "type": f"VEC{array.shape[1]}" if vertex else "SCALAR",
            "bufferView": len(doc["bufferViews"]),
        }
        if vertex:
            item.update(min=array.min(0).tolist(), max=array.max(0).tolist())
        doc["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(binary), "byteLength": array.nbytes}
        )
        binary.extend(array.tobytes())
        doc["accessors"].append(item)
        return len(doc["accessors"]) - 1

    textures = {}
    for name, image in (patches or {}).items():
        idx = len(textures)
        textures[name] = idx
        doc.setdefault("images", []).append(
            {"mimeType": "image/png", "bufferView": len(doc["bufferViews"])}
        )
        doc.setdefault("textures", []).append({"source": idx, "sampler": 0})
        doc["samplers"] = [{"wrapS": 33648, "wrapT": 33648}]
        doc["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(binary), "byteLength": len(image)}
        )
        binary.extend(image)
        binary.extend(b"\x00" * (-len(binary) % 4))
    groups = {}
    skipped = []
    for g in range(m.ngeom):
        kind = m.geom_type[g]
        mat = m.geom_matid[g]
        rgba = m.geom_rgba[g] if mat < 0 else m.mat_rgba[mat]
        if rgba[3] <= 0 or kind == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            start = m.mesh_vertadr[k]
            points = m.mesh_vert[start : start + m.mesh_vertnum[k]]
            base = m.mesh_faceadr[k]
            faces = m.mesh_face[base : base + m.mesh_facenum[k]]
        else:
            try:
                points, faces = _surface(kind, m.geom_size[g], mujoco.mjtGeom, np)
            except ValueError:
                skipped.append(g)
                continue
        bid = m.geom_bodyid[g]
        tri, face, normals = _shading(points, faces, np)
        rotation = d.geom_xmat[g].reshape(3, 3).T
        name = m.body(bid).name
        rgb = np.clip(rgba[:3], 0, 1).astype(float)
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        for mask, uv in _surface_groups(
            kind, m.geom_size[g], tri, face, name in textures, mujoco.mjtGeom, np
        ):
            pos = tri[mask].reshape(-1, 3) @ rotation + d.geom_xpos[g] - d.xpos[bid]
            n = normals[mask].reshape(-1, 3) @ rotation
            pbr = {
                "baseColorFactor": [*linear.tolist(), float(rgba[3])],
                "metallicFactor": 0,
                "roughnessFactor": 0.58,
            }
            material = {"doubleSided": True, "pbrMetallicRoughness": pbr}
            if rgba[3] < 1:
                material["alphaMode"] = "BLEND"
            # Index by all vertex attributes so seams and hard edges survive Blender import.
            values = np.column_stack([pos, n] if uv is None else [pos, n, uv]).astype("<f4")
            vertices, indices = np.unique(values, axis=0, return_inverse=True)
            attributes = {
                "POSITION": add(vertices[:, :3], True),
                "NORMAL": add(vertices[:, 3:6], True),
            }
            if uv is not None:
                attributes["TEXCOORD_0"] = add(vertices[:, 6:], True)
                pbr.update(
                    baseColorTexture={"index": textures[name]},
                    baseColorFactor=[1, 1, 1, float(rgba[3])],
                )
            groups.setdefault(bid, []).append(
                {
                    "attributes": attributes,
                    "indices": add(indices.ravel(), False),
                    "material": len(doc["materials"]),
                }
            )
            doc["materials"].append(material)
    if not groups:
        raise ValueError("No visible 3D geometry")
    for bid, primitives in groups.items():
        x, y, z = d.xpos[bid].tolist()
        name = m.body(bid).name or f"body_{bid}"
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
        doc["nodes"].append(
            {
                "name": name,
                "mesh": len(doc["meshes"]),
                "translation": [x, z, -y],
                "rotation": [-math.sqrt(0.5), 0, 0, math.sqrt(0.5)],
            }
        )
        doc["meshes"].append({"name": name, "primitives": primitives})
    doc["buffers"] = [{"byteLength": len(binary)}]
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    path.write_bytes(
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(binary), len(header), b"JSON")
        + header
        + struct.pack("<I4s", len(binary), b"BIN\x00")
        + binary
    )
    return {
        "nodes": len(groups),
        "skipped_geoms": skipped,
        "textured_objects": list(textures),
        "materials": "base color and optional image swatches; planes excluded",
    }
