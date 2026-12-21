"""Zero-dependency reference-image ROI crop-and-zoom with camera-aligned `[-1, +1]` UV grid overlay.

Supports pure-stdlib 8-bit PNG decoding/encoding (RFC 2083 scanline filters + zlib) so core
remains 100% dependency-free, while seamlessly delegating JPEG/WEBP/16-bit decoding to `PIL.Image`
whenever Pillow is available in the environment.
"""

from __future__ import annotations

import hashlib
import importlib
import struct
import zlib
from pathlib import Path
from typing import Any, Sequence


_GLYPHS_5X7: dict[str, tuple[int, ...]] = {
    "0": (0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110),
    "1": (0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "2": (0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111),
    "3": (0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110),
    "4": (0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010),
    "5": (0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110),
    "6": (0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110),
    "7": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000),
    "8": (0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110),
    "9": (0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100),
    "+": (0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000),
    "-": (0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000),
    "=": (0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000),
    ".": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100),
    ",": (0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000),
    ":": (0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000),
    "/": (0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0b00000),
    "%": (0b11001, 0b11010, 0b00100, 0b00100, 0b01011, 0b10011, 0b00000),
    "_": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111),
    "(": (0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010),
    ")": (0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000),
    "[": (0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110),
    "]": (0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110),
    " ": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000),
    "A": (0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "B": (0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110),
    "C": (0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110),
    "D": (0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100),
    "E": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111),
    "F": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000),
    "G": (0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110),
    "H": (0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "I": (0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "J": (0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100),
    "K": (0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001),
    "L": (0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111),
    "M": (0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001),
    "N": (0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001),
    "O": (0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "P": (0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000),
    "Q": (0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101),
    "R": (0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001),
    "S": (0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110),
    "T": (0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100),
    "U": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "V": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100),
    "W": (0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001),
    "X": (0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001),
    "Y": (0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100),
    "Z": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111),
}


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _decode_png_stdlib(data: bytes) -> tuple[int, int, bytearray]:
    """Decode an 8-bit non-interlaced PNG into packed `bytearray(width * height * 3)` RGB."""
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a valid PNG byte stream (install Pillow for JPEG/WEBP decoding)")

    pos = 8
    width = height = 0
    bit_depth = color_type = interlace = 0
    palette: bytes = b""
    idat_parts: list[bytes] = []

    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk_data = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", chunk_data[:13])
        elif ctype == b"PLTE":
            palette = chunk_data
        elif ctype == b"IDAT":
            idat_parts.append(chunk_data)
        elif ctype == b"IEND":
            break

    if width <= 0 or height <= 0:
        raise ValueError("invalid PNG dimensions")
    if bit_depth != 8 or interlace != 0:
        raise ValueError(f"stdlib PNG decoder supports 8-bit non-interlaced PNG (got depth={bit_depth}, interlace={interlace})")

    channels_by_type = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if color_type not in channels_by_type:
        raise ValueError(f"unsupported PNG color_type={color_type}")
    bpp = channels_by_type[color_type]
    stride = width * bpp
    raw = zlib.decompress(b"".join(idat_parts))
    expected_len = height * (1 + stride)
    if len(raw) < expected_len:
        raise ValueError("truncated PNG IDAT scanlines")

    prev_row = bytearray(stride)
    cur_row = bytearray(stride)
    rgb = bytearray(width * height * 3)
    src_off = 0
    dst_off = 0

    for _ in range(height):
        ftype = raw[src_off]
        src_off += 1
        scan = raw[src_off : src_off + stride]
        src_off += stride

        if ftype == 0:
            cur_row[:] = scan
        elif ftype == 1:
            for i in range(stride):
                left = cur_row[i - bpp] if i >= bpp else 0
                cur_row[i] = (scan[i] + left) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                cur_row[i] = (scan[i] + prev_row[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = cur_row[i - bpp] if i >= bpp else 0
                cur_row[i] = (scan[i] + ((left + prev_row[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = cur_row[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                cur_row[i] = (scan[i] + _paeth(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"unknown PNG filter type {ftype}")

        if color_type == 2:
            rgb[dst_off : dst_off + width * 3] = cur_row
            dst_off += width * 3
        elif color_type == 6:
            for x in range(width):
                r, g, b, a = cur_row[4 * x], cur_row[4 * x + 1], cur_row[4 * x + 2], cur_row[4 * x + 3]
                inv_a = 255 - a
                rgb[dst_off] = (r * a + 245 * inv_a) // 255
                rgb[dst_off + 1] = (g * a + 245 * inv_a) // 255
                rgb[dst_off + 2] = (b * a + 245 * inv_a) // 255
                dst_off += 3
        elif color_type == 0:
            for x in range(width):
                v = cur_row[x]
                rgb[dst_off] = v
                rgb[dst_off + 1] = v
                rgb[dst_off + 2] = v
                dst_off += 3
        elif color_type == 4:
            for x in range(width):
                v, a = cur_row[2 * x], cur_row[2 * x + 1]
                c = (v * a + 245 * (255 - a)) // 255
                rgb[dst_off] = c
                rgb[dst_off + 1] = c
                rgb[dst_off + 2] = c
                dst_off += 3
        elif color_type == 3:
            for x in range(width):
                idx = cur_row[x] * 3
                if idx + 2 < len(palette):
                    rgb[dst_off] = palette[idx]
                    rgb[dst_off + 1] = palette[idx + 1]
                    rgb[dst_off + 2] = palette[idx + 2]
                dst_off += 3

        prev_row[:] = cur_row

    return width, height, rgb


def decode_image_rgb(path_or_bytes: str | Path | bytes) -> tuple[int, int, bytearray]:
    """Decode an image file or bytes into `(width, height, rgb_bytearray)`."""
    raw = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        try:
            return _decode_png_stdlib(raw)
        except Exception:
            pass
    try:
        import io
        pil_image = importlib.import_module("PIL.Image")
        img = pil_image.open(io.BytesIO(raw)).convert("RGB")
        w, h = img.size
        return int(w), int(h), bytearray(img.tobytes())
    except Exception as exc:
        if raw[:8] == b"\x89PNG\r\n\x1a\n":
            return _decode_png_stdlib(raw)
        raise ValueError(f"cannot decode non-PNG image without Pillow installed: {exc}") from exc


def encode_rgb_png(width: int, height: int, rgb: bytes | bytearray) -> bytes:
    """Encode packed `width * height * 3` RGB bytes into an 8-bit PNG using Python stdlib only."""
    stride = width * 3
    mv = memoryview(rgb)
    raw_rows = b"".join(b"\x00" + bytes(mv[y * stride : (y + 1) * stride]) for y in range(height))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", int(width), int(height), 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )


def _crop_and_resize_rgb(
    src_w: int,
    src_h: int,
    src_rgb: bytearray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    out_w: int,
    out_h: int,
) -> bytearray:
    """Bilinearly sample `[x0:x1, y0:y1]` into `(out_w, out_h)` RGB bytearray."""
    cw = max(1, x1 - x0)
    ch = max(1, y1 - y0)
    out = bytearray(out_w * out_h * 3)

    x_i0 = [0] * out_w
    x_i1 = [0] * out_w
    x_w1 = [0] * out_w  # fixed-point 0..256
    for ox in range(out_w):
        fx = x0 + ((ox + 0.5) * cw / out_w) - 0.5
        ix = int(fx) if fx >= 0 else 0
        if fx < 0.0:
            ix = x0
            frac = 0
        elif ix >= x1 - 1:
            ix = max(x0, x1 - 1)
            frac = 0
        else:
            ix = max(x0, ix)
            frac = int((fx - ix) * 256.0)
        x_i0[ox] = min(src_w - 1, ix) * 3
        x_i1[ox] = min(src_w - 1, ix + (1 if ix + 1 < x1 else 0)) * 3
        x_w1[ox] = max(0, min(256, frac))

    row_stride = src_w * 3
    dst = 0
    for oy in range(out_h):
        fy = y0 + ((oy + 0.5) * ch / out_h) - 0.5
        if fy < y0:
            iy0 = iy1 = max(0, min(src_h - 1, y0))
            wy1 = 0
        elif int(fy) >= y1 - 1:
            iy0 = iy1 = max(0, min(src_h - 1, y1 - 1))
            wy1 = 0
        else:
            iy0 = max(0, min(src_h - 1, int(fy)))
            iy1 = min(src_h - 1, iy0 + 1)
            wy1 = max(0, min(256, int((fy - iy0) * 256.0)))
        wy0 = 256 - wy1
        r0_base = iy0 * row_stride
        r1_base = iy1 * row_stride

        for ox in range(out_w):
            wx1 = x_w1[ox]
            wx0 = 256 - wx1
            p00 = r0_base + x_i0[ox]
            p10 = r0_base + x_i1[ox]
            p01 = r1_base + x_i0[ox]
            p11 = r1_base + x_i1[ox]
            w00 = wx0 * wy0
            w10 = wx1 * wy0
            w01 = wx0 * wy1
            w11 = wx1 * wy1
            out[dst] = (src_rgb[p00] * w00 + src_rgb[p10] * w10 + src_rgb[p01] * w01 + src_rgb[p11] * w11) >> 16
            out[dst + 1] = (src_rgb[p00 + 1] * w00 + src_rgb[p10 + 1] * w10 + src_rgb[p01 + 1] * w01 + src_rgb[p11 + 1] * w11) >> 16
            out[dst + 2] = (src_rgb[p00 + 2] * w00 + src_rgb[p10 + 2] * w10 + src_rgb[p01 + 2] * w01 + src_rgb[p11 + 2] * w11) >> 16
            dst += 3
    return out


def _blend_px(rgb: bytearray, w: int, h: int, x: int, y: int, color: tuple[int, int, int], alpha: int = 200) -> None:
    if 0 <= x < w and 0 <= y < h:
        idx = (y * w + x) * 3
        inv = 255 - alpha
        rgb[idx] = (color[0] * alpha + rgb[idx] * inv) // 255
        rgb[idx + 1] = (color[1] * alpha + rgb[idx + 1] * inv) // 255
        rgb[idx + 2] = (color[2] * alpha + rgb[idx + 2] * inv) // 255


def _draw_text_pill(
    rgb: bytearray,
    w: int,
    h: int,
    x: int,
    y: int,
    text: str,
    *,
    fg: tuple[int, int, int] = (255, 248, 170),
    bg: tuple[int, int, int] = (14, 22, 36),
    scale: int = 2,
) -> None:
    char_w = 6 * scale
    box_w = len(text) * char_w + 4 * scale
    box_h = 7 * scale + 4 * scale
    x0 = max(0, min(w - box_w, x))
    y0 = max(0, min(h - box_h, y))
    for py in range(y0, min(h, y0 + box_h)):
        for px in range(x0, min(w, x0 + box_w)):
            _blend_px(rgb, w, h, px, py, bg, alpha=190)
    cx = x0 + 2 * scale
    cy = y0 + 2 * scale
    for ch in text.upper():
        rows = _GLYPHS_5X7.get(ch, _GLYPHS_5X7[" "])
        for ry, mask in enumerate(rows):
            for rx in range(5):
                if mask & (1 << (4 - rx)):
                    for sy in range(scale):
                        for sx in range(scale):
                            _blend_px(rgb, w, h, cx + rx * scale + sx, cy + ry * scale + sy, fg, alpha=250)
        cx += char_w


def draw_uv_ruler_overlay(width: int, height: int, rgb: bytearray) -> None:
    """Overlay `surface_uv` grid (`U`: -1 left..+1 right; `V`: +1 top/far..-1 bottom/near)."""
    halo = (15, 23, 42)
    major = (56, 232, 255)
    minor = (255, 214, 102)

    for frac, is_major in ((0.25, False), (0.50, True), (0.75, False)):
        gx = int(round(frac * (width - 1)))
        gy = int(round(frac * (height - 1)))
        col = major if is_major else minor
        al = 205 if is_major else 145
        for y in range(height):
            if not is_major and (y // 5) % 2 == 1:
                continue
            _blend_px(rgb, width, height, gx - 1, y, halo, 140)
            _blend_px(rgb, width, height, gx + 1, y, halo, 140)
            _blend_px(rgb, width, height, gx, y, col, al)
        for x in range(width):
            if not is_major and (x // 5) % 2 == 1:
                continue
            _blend_px(rgb, width, height, x, gy - 1, halo, 140)
            _blend_px(rgb, width, height, x, gy + 1, halo, 140)
            _blend_px(rgb, width, height, x, gy, col, al)

    sc = 2 if min(width, height) >= 280 else 1
    _draw_text_pill(rgb, width, height, width // 2 - 34 * sc, 4, "V=+1 FAR", scale=sc)
    _draw_text_pill(rgb, width, height, width // 2 - 38 * sc, height - 13 * sc, "V=-1 NEAR", scale=sc)
    _draw_text_pill(rgb, width, height, 4, height // 2 - 6 * sc, "U=-1", scale=sc)
    _draw_text_pill(rgb, width, height, width - 30 * sc, height // 2 - 6 * sc, "U=+1", scale=sc)
    _draw_text_pill(rgb, width, height, width // 2 + 4, height // 2 + 4, "(0,0)", fg=(120, 245, 255), scale=sc)
    if min(width, height) >= 320:
        _draw_text_pill(rgb, width, height, int(width * 0.25) - 14 * sc, height // 2 + 4, "-0.5", scale=1)
        _draw_text_pill(rgb, width, height, int(width * 0.75) - 14 * sc, height // 2 + 4, "+0.5", scale=1)
        _draw_text_pill(rgb, width, height, width // 2 + 4, int(height * 0.25) + 3, "+0.5", scale=1)
        _draw_text_pill(rgb, width, height, width // 2 + 4, int(height * 0.75) + 3, "-0.5", scale=1)


def crop_and_annotate_image(
    image_path: str | Path,
    bbox_norm: Sequence[float],
    *,
    target_long_side: int = 560,
    draw_uv_grid: bool = True,
) -> dict[str, Any]:
    """Crop `[x_min, y_min, x_max, y_max]` in `[0, 1]`, upscale, and annotate `surface_uv` axes."""
    if len(bbox_norm) != 4:
        raise ValueError("bbox_norm must be [x_min, y_min, x_max, y_max] in [0, 1]")
    nx0, ny0, nx1, ny1 = (max(0.0, min(1.0, float(v))) for v in bbox_norm)
    if nx0 > nx1:
        nx0, nx1 = nx1, nx0
    if ny0 > ny1:
        ny0, ny1 = ny1, ny0
    # Ensure non-degenerate minimum 6% span around requested center
    if nx1 - nx0 < 0.06:
        mid = 0.5 * (nx0 + nx1)
        nx0, nx1 = max(0.0, mid - 0.03), min(1.0, mid + 0.03)
    if ny1 - ny0 < 0.06:
        mid = 0.5 * (ny0 + ny1)
        ny0, ny1 = max(0.0, mid - 0.03), min(1.0, mid + 0.03)

    src_w, src_h, src_rgb = decode_image_rgb(image_path)
    px0 = max(0, min(src_w - 2, int(round(nx0 * src_w))))
    py0 = max(0, min(src_h - 2, int(round(ny0 * src_h))))
    px1 = max(px0 + 2, min(src_w, int(round(nx1 * src_w))))
    py1 = max(py0 + 2, min(src_h, int(round(ny1 * src_h))))

    cw, ch = px1 - px0, py1 - py0
    long_side = max(160, min(1024, int(target_long_side)))
    if cw >= ch:
        out_w = long_side
        out_h = max(96, int(round(long_side * ch / cw)))
    else:
        out_h = long_side
        out_w = max(96, int(round(long_side * cw / ch)))

    cropped_rgb = _crop_and_resize_rgb(src_w, src_h, src_rgb, px0, py0, px1, py1, out_w, out_h)
    if draw_uv_grid:
        draw_uv_ruler_overlay(out_w, out_h, cropped_rgb)

    png_bytes = encode_rgb_png(out_w, out_h, cropped_rgb)
    return {
        "png_bytes": png_bytes,
        "sha256": hashlib.sha256(png_bytes).hexdigest(),
        "width": out_w,
        "height": out_h,
        "source_size": [src_w, src_h],
        "crop_px": [px0, py0, px1, py1],
        "bbox_norm": [round(nx0, 4), round(ny0, 4), round(nx1, 4), round(ny1, 4)],
    }


def _normalize_rgb_color(raw_rgb: Any, *, default: tuple[int, int, int]) -> tuple[int, int, int]:
    if not isinstance(raw_rgb, (list, tuple)) or len(raw_rgb) < 3:
        return default
    vals = [float(raw_rgb[0]), float(raw_rgb[1]), float(raw_rgb[2])]
    if all(isinstance(raw_rgb[i], float) for i in range(3)) and max(vals) <= 1.0:
        return tuple(max(0, min(255, int(round(v * 255.0)))) for v in vals)  # type: ignore[return-value]
    return tuple(max(0, min(255, int(round(v)))) for v in vals)  # type: ignore[return-value]


def draw_bbox_comparison_overlay(
    image_source: str | Path | bytes,
    boxes: Sequence[dict[str, Any]],
    *,
    target_long_side: int = 720,
) -> bytes:
    """Draw normalized 2D bounding boxes (solid or dashed) with 5x7 bitmap labels onto an image.

    Each entry in `boxes` supports:
    - `bbox_norm`: `[x0, y0, x1, y1]` in normalized `[0, 1]` coordinates;
    - `label`: optional text label rendered in a dark high-contrast pill;
    - `rgb`: optional `(r, g, b)` color (`0..255` ints or `0.0..1.0` floats);
    - `dashed`: optional `bool` (`True` draws dashed outline, `False` draws solid outline).
    """
    src_w, src_h, src_rgb = decode_image_rgb(image_source)
    long_side = max(64, min(2048, int(target_long_side)))
    if src_w >= src_h:
        out_w = long_side
        out_h = max(32, int(round(long_side * src_h / max(1, src_w))))
    else:
        out_h = long_side
        out_w = max(32, int(round(long_side * src_w / max(1, src_h))))

    if out_w == src_w and out_h == src_h:
        canvas = bytearray(src_rgb)
    else:
        canvas = _crop_and_resize_rgb(src_w, src_h, src_rgb, 0, 0, src_w, src_h, out_w, out_h)

    halo = (12, 18, 30)
    sc = 2 if min(out_w, out_h) >= 420 else 1
    dash_period = 10 if sc == 2 else 8
    dash_on = 6 if sc == 2 else 5

    for idx, item in enumerate(boxes):
        if not isinstance(item, dict):
            continue
        raw_box = item.get("bbox_norm")
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            continue
        nx0, ny0, nx1, ny1 = (max(0.0, min(1.0, float(v))) for v in raw_box)
        if nx0 > nx1:
            nx0, nx1 = nx1, nx0
        if ny0 > ny1:
            ny0, ny1 = ny1, ny0

        dashed = bool(item.get("dashed", False))
        default_col = (255, 190, 64) if dashed else (56, 232, 255)
        color = _normalize_rgb_color(item.get("rgb"), default=default_col)

        px0 = max(0, min(out_w - 1, int(round(nx0 * (out_w - 1)))))
        py0 = max(0, min(out_h - 1, int(round(ny0 * (out_h - 1)))))
        px1 = max(px0, min(out_w - 1, int(round(nx1 * (out_w - 1)))))
        py1 = max(py0, min(out_h - 1, int(round(ny1 * (out_h - 1)))))

        # Horizontal edges
        for step, x in enumerate(range(px0, px1 + 1)):
            if dashed and (step % dash_period) >= dash_on:
                continue
            for dy in (-1, 2):
                _blend_px(canvas, out_w, out_h, x, py0 + dy, halo, 130)
                _blend_px(canvas, out_w, out_h, x, py1 + dy, halo, 130)
            for dy in (0, 1):
                _blend_px(canvas, out_w, out_h, x, py0 + dy, color, 235)
                _blend_px(canvas, out_w, out_h, x, py1 - dy, color, 235)

        # Vertical edges
        for step, y in enumerate(range(py0, py1 + 1)):
            if dashed and (step % dash_period) >= dash_on:
                continue
            for dx in (-1, 2):
                _blend_px(canvas, out_w, out_h, px0 + dx, y, halo, 130)
                _blend_px(canvas, out_w, out_h, px1 + dx, y, halo, 130)
            for dx in (0, 1):
                _blend_px(canvas, out_w, out_h, px0 + dx, y, color, 235)
                _blend_px(canvas, out_w, out_h, px1 - dx, y, color, 235)

        label = str(item.get("label") or "").strip()
        if label:
            pill_h = 11 * sc
            fg_col = (
                max(110, color[0]),
                max(110, color[1]),
                max(110, color[2]),
            )
            ly = py0 - pill_h - 1 if py0 >= pill_h + 2 else min(out_h - pill_h, py0 + 2 + (idx % 2) * (pill_h + 1))
            _draw_text_pill(canvas, out_w, out_h, px0, ly, label[:36], fg=fg_col, scale=sc)

    return encode_rgb_png(out_w, out_h, canvas)
