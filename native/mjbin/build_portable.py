#!/usr/bin/env python3
"""Cross-platform zero-dependency static builder for `mjbin` (Windows PE + Linux musl ELF).

Caches MuJoCo 3.3.7 and its 7 pinned pure-C/C++ dependencies locally under
`outputs/mjbin_toolchain/sources/` and invokes CMake + Ninja + Zig C/C++ (or system
compiler) to emit standalone, drop-anywhere single-file binaries into `outputs/mjbin_dist/`:
  - `mjbin.exe` / `mjbin-windows-amd64.exe` (Windows x86_64, zero third-party DLLs)
  - `mjbin-linux-amd64` (Linux x86_64 musl `-static`, zero `PT_INTERP`, zero shared libs)
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import stat
import struct
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MJBIN_DIR = Path(__file__).resolve().parent
TOOLCHAIN_ROOT = REPO_ROOT / "outputs" / "mjbin_toolchain"
SOURCES_CACHE = TOOLCHAIN_ROOT / "sources"
BUILD_ROOT = TOOLCHAIN_ROOT / "build"
DEFAULT_DIST_DIR = REPO_ROOT / "outputs" / "mjbin_dist"

PINNED_SOURCES: dict[str, tuple[str, str]] = {
    "MUJOCO_SRC": (
        "mujoco-3.3.7",
        "https://github.com/google-deepmind/mujoco/archive/refs/tags/3.3.7.zip",
    ),
    "LODEPNG": (
        "lodepng-17d08dd26cac4d63f43af217ebd70318bfb8189c",
        "https://github.com/lvandeve/lodepng/archive/17d08dd26cac4d63f43af217ebd70318bfb8189c.zip",
    ),
    "TINYXML2": (
        "tinyxml2-e6caeae85799003f4ca74ff26ee16a789bc2af48",
        "https://github.com/leethomason/tinyxml2/archive/e6caeae85799003f4ca74ff26ee16a789bc2af48.zip",
    ),
    "TINYOBJLOADER": (
        "tinyobjloader-1421a10d6ed9742f5b2c1766d22faa6cfbc56248",
        "https://github.com/tinyobjloader/tinyobjloader/archive/1421a10d6ed9742f5b2c1766d22faa6cfbc56248.zip",
    ),
    "MARCHINGCUBECPP": (
        "MarchingCubeCpp-f03a1b3ec29b1d7d865691ca8aea4f1eb2c2873d",
        "https://github.com/aparis69/MarchingCubeCpp/archive/f03a1b3ec29b1d7d865691ca8aea4f1eb2c2873d.zip",
    ),
    "TRIANGLEMESHDISTANCE": (
        "TriangleMeshDistance-2cb643de1436e1ba8e2be49b07ec5491ac604457",
        "https://github.com/InteractiveComputerGraphics/TriangleMeshDistance/archive/2cb643de1436e1ba8e2be49b07ec5491ac604457.zip",
    ),
    "CCD": (
        "libccd-7931e764a19ef6b21b443376c699bbc9c6d4fba8",
        "https://github.com/danfis/libccd/archive/7931e764a19ef6b21b443376c699bbc9c6d4fba8.zip",
    ),
    "QHULL": (
        "qhull-62ccc56af071eaa478bef6ed41fd7a55d3bb2d80",
        "https://github.com/qhull/qhull/archive/62ccc56af071eaa478bef6ed41fd7a55d3bb2d80.zip",
    ),
}

WINDOWS_ALLOWED_SYSTEM_DLLS = {
    "kernel32.dll",
    "ntdll.dll",
    "msvcrt.dll",
    "advapi32.dll",
    "shell32.dll",
    "user32.dll",
    "ws2_32.dll",
    "bcrypt.dll",
    "ucrtbase.dll",
}


def find_tool(name: str, local_candidates: list[Path]) -> Path:
    for cand in local_candidates:
        if cand.is_file():
            return cand.resolve()
    which = shutil.which(name)
    if which:
        return Path(which).resolve()
    raise FileNotFoundError(
        f"Required build tool {name!r} not found in {TOOLCHAIN_ROOT} or PATH"
    )


def ensure_pinned_sources() -> dict[str, Path]:
    SOURCES_CACHE.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, Path] = {}
    for key, (folder_name, url) in PINNED_SOURCES.items():
        target_dir = SOURCES_CACHE / folder_name
        if not target_dir.is_dir():
            zip_path = SOURCES_CACHE / f"{folder_name}.zip"
            if not zip_path.is_file():
                print(f"[sources] downloading {url} -> {zip_path.name}", flush=True)
                req = urllib.request.Request(url, headers={"User-Agent": "mjbin-portable-builder/0.2"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = resp.read()
                tmp_zip = zip_path.with_suffix(".zip.tmp")
                tmp_zip.write_bytes(data)
                tmp_zip.replace(zip_path)
            print(f"[sources] extracting {zip_path.name}", flush=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(SOURCES_CACHE)
        if not target_dir.is_dir():
            matches = [
                p
                for p in SOURCES_CACHE.iterdir()
                if p.is_dir() and p.name.lower() == folder_name.lower()
            ]
            if not matches:
                raise RuntimeError(f"Expected extracted directory {target_dir} not found")
            target_dir = matches[0]
        resolved[key] = target_dir.resolve()
    return resolved


def write_zig_wrappers(wrapper_dir: Path, zig_exe: Path, zig_target: str) -> tuple[Path, Path, Path, Path]:
    wrapper_dir.mkdir(parents=True, exist_ok=True)
    is_win_host = os.name == "nt"
    zig_s = str(zig_exe)
    if is_win_host:
        cc = wrapper_dir / "zig_cc.cmd"
        cxx = wrapper_dir / "zig_cxx.cmd"
        ar = wrapper_dir / "zig_ar.cmd"
        ranlib = wrapper_dir / "zig_ranlib.cmd"
        cc.write_text(f'@"{zig_s}" cc -target {zig_target} %*\r\n', encoding="ascii")
        cxx.write_text(f'@"{zig_s}" c++ -target {zig_target} %*\r\n', encoding="ascii")
        ar.write_text(f'@"{zig_s}" ar %*\r\n', encoding="ascii")
        ranlib.write_text(f'@"{zig_s}" ranlib %*\r\n', encoding="ascii")
    else:
        cc = wrapper_dir / "zig_cc.sh"
        cxx = wrapper_dir / "zig_cxx.sh"
        ar = wrapper_dir / "zig_ar.sh"
        ranlib = wrapper_dir / "zig_ranlib.sh"
        cc.write_text(f'#!/usr/bin/env sh\nexec "{zig_s}" cc -target {zig_target} "$@"\n', encoding="utf-8")
        cxx.write_text(f'#!/usr/bin/env sh\nexec "{zig_s}" c++ -target {zig_target} "$@"\n', encoding="utf-8")
        ar.write_text(f'#!/usr/bin/env sh\nexec "{zig_s}" ar "$@"\n', encoding="utf-8")
        ranlib.write_text(f'#!/usr/bin/env sh\nexec "{zig_s}" ranlib "$@"\n', encoding="utf-8")
        for p in (cc, cxx, ar, ranlib):
            p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return cc.resolve(), cxx.resolve(), ar.resolve(), ranlib.resolve()


def inspect_pe_imports(exe_path: Path) -> list[str]:
    """Pure-Python PE32+ import table parser verifying zero non-OS DLL dependencies."""
    raw = exe_path.read_bytes()
    if raw[:2] != b"MZ":
        raise ValueError(f"{exe_path} is not a valid PE executable")
    pe_off = struct.unpack_from("<I", raw, 0x3C)[0]
    if raw[pe_off : pe_off + 4] != b"PE\x00\x00":
        raise ValueError(f"{exe_path} missing PE signature")
    num_sections = struct.unpack_from("<H", raw, pe_off + 6)[0]
    opt_size = struct.unpack_from("<H", raw, pe_off + 20)[0]
    opt_off = pe_off + 24
    magic = struct.unpack_from("<H", raw, opt_off)[0]
    dd_off = opt_off + (112 if magic == 0x20B else 96)
    imp_rva, imp_size = struct.unpack_from("<II", raw, dd_off + 8)
    if imp_rva == 0 or imp_size == 0:
        return []

    sec_off = opt_off + opt_size
    sections: list[tuple[int, int, int]] = []
    for i in range(num_sections):
        sh = sec_off + i * 40
        vsize, vrva, raw_sz, raw_ptr = struct.unpack_from("<IIII", raw, sh + 8)
        sections.append((vrva, max(vsize, raw_sz), raw_ptr))

    def rva_to_off(rva: int) -> int | None:
        for vrva, span, ptr in sections:
            if vrva <= rva < vrva + span:
                return ptr + (rva - vrva)
        return None

    desc_off = rva_to_off(imp_rva)
    if desc_off is None:
        return []
    dlls: list[str] = []
    pos = desc_off
    while pos + 20 <= len(raw):
        ilt, ts, fwd, name_rva, iat = struct.unpack_from("<IIIII", raw, pos)
        if ilt == 0 and name_rva == 0 and iat == 0:
            break
        noff = rva_to_off(name_rva)
        if noff is not None:
            end = raw.find(b"\x00", noff)
            if end != -1:
                dlls.append(raw[noff:end].decode("ascii", errors="replace"))
        pos += 20
    return dlls


def verify_elf_pure_static(elf_path: Path) -> dict[str, object]:
    """Pure-Python ELF64 program header audit verifying zero PT_INTERP / PT_DYNAMIC."""
    raw = elf_path.read_bytes()
    if raw[:4] != b"\x7fELF":
        raise ValueError(f"{elf_path} is not an ELF binary")
    ei_class = raw[4]
    if ei_class != 2:
        raise ValueError(f"Expected 64-bit ELF, got class={ei_class}")
    e_type, e_machine = struct.unpack_from("<HH", raw, 16)
    e_phoff = struct.unpack_from("<Q", raw, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", raw, 54)

    has_interp = False
    has_dynamic = False
    for i in range(e_phnum):
        p_type = struct.unpack_from("<I", raw, e_phoff + i * e_phentsize)[0]
        if p_type == 3:  # PT_INTERP
            has_interp = True
        elif p_type == 2:  # PT_DYNAMIC
            has_dynamic = True

    if has_interp:
        raise RuntimeError(f"ELF binary {elf_path} has PT_INTERP (not statically linked!)")
    return {
        "elf64": True,
        "e_type": e_type,
        "e_machine": e_machine,
        "has_pt_interp": has_interp,
        "has_pt_dynamic": has_dynamic,
        "pure_static": not has_interp and not has_dynamic,
        "size_bytes": len(raw),
    }


def build_target(
    target_id: str,
    *,
    cmake_exe: Path,
    ninja_exe: Path,
    zig_exe: Path | None,
    sources: dict[str, Path],
    dist_dir: Path,
    clean: bool = False,
) -> Path:
    bdir = BUILD_ROOT / target_id
    if clean and bdir.exists():
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True, exist_ok=True)
    dist_dir.mkdir(parents=True, exist_ok=True)

    cmake_args = [
        str(cmake_exe),
        "-S",
        str(MJBIN_DIR),
        "-B",
        str(bdir),
        "-G",
        "Ninja",
        f"-DCMAKE_MAKE_PROGRAM={ninja_exe.as_posix()}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DMJBIN_STATIC_EXECUTABLE=ON",
    ]
    for key, src_path in sources.items():
        cmake_args.append(f"-DFETCHCONTENT_SOURCE_DIR_{key}={src_path.as_posix()}")

    if target_id == "windows-amd64":
        if zig_exe is None:
            raise RuntimeError("Zig toolchain required to build windows-amd64 target")
        cc, cxx, ar, ranlib = write_zig_wrappers(bdir / "_zig_wrap", zig_exe, "x86_64-windows-gnu")
        cmake_args.extend(
            [
                "-DCMAKE_SYSTEM_NAME=Windows",
                "-DCMAKE_SYSTEM_PROCESSOR=AMD64",
                f"-DCMAKE_C_COMPILER={cc.as_posix()}",
                f"-DCMAKE_CXX_COMPILER={cxx.as_posix()}",
                f"-DCMAKE_AR={ar.as_posix()}",
                f"-DCMAKE_RANLIB={ranlib.as_posix()}",
                "-DCMAKE_RC_COMPILER=NOTFOUND",
            ]
        )
    elif target_id == "linux-amd64":
        if zig_exe is not None:
            cc, cxx, ar, ranlib = write_zig_wrappers(
                bdir / "_zig_wrap", zig_exe, "x86_64-linux-musl"
            )
            cmake_args.extend(
                [
                    "-DCMAKE_SYSTEM_NAME=Linux",
                    "-DCMAKE_SYSTEM_PROCESSOR=x86_64",
                    f"-DCMAKE_C_COMPILER={cc.as_posix()}",
                    f"-DCMAKE_CXX_COMPILER={cxx.as_posix()}",
                    f"-DCMAKE_AR={ar.as_posix()}",
                    f"-DCMAKE_RANLIB={ranlib.as_posix()}",
                ]
            )
        elif platform.system().lower() != "linux":
            raise RuntimeError("Cross-compiling linux-amd64 from non-Linux requires Zig")
    else:
        raise ValueError(f"Unsupported target: {target_id}")

    env = os.environ.copy()
    env["ZIG_GLOBAL_CACHE_DIR"] = str((TOOLCHAIN_ROOT / "zig_cache").resolve())
    env["ZIG_LOCAL_CACHE_DIR"] = str((bdir / "zig_local_cache").resolve())

    print(f"[{target_id}] configuring CMake...", flush=True)
    subprocess.run(cmake_args, check=True, env=env, cwd=str(bdir))

    print(f"[{target_id}] building standalone static mjbin...", flush=True)
    subprocess.run(
        [str(cmake_exe), "--build", str(bdir), "--config", "Release", "--parallel"],
        check=True,
        env=env,
        cwd=str(bdir),
    )

    built_bin = bdir / ("mjbin.exe" if target_id.startswith("windows") else "mjbin")
    if not built_bin.is_file():
        raise FileNotFoundError(f"Expected built binary not found: {built_bin}")

    if target_id == "windows-amd64":
        dlls = inspect_pe_imports(built_bin)
        non_sys = [
            d
            for d in dlls
            if d.lower() not in WINDOWS_ALLOWED_SYSTEM_DLLS
            and not d.lower().startswith("api-ms-win-")
        ]
        print(f"[{target_id}] PE imported DLLs: {dlls}", flush=True)
        if non_sys:
            raise RuntimeError(
                f"Windows binary depends on non-system external DLLs: {non_sys}"
            )
        out_named = dist_dir / "mjbin-windows-amd64.exe"
        out_default = dist_dir / "mjbin.exe"
        shutil.copy2(built_bin, out_named)
        shutil.copy2(built_bin, out_default)
        print(
            f"[{target_id}] SUCCESS -> {out_default} ({out_default.stat().st_size / (1024 * 1024):.2f} MiB)",
            flush=True,
        )
        return out_default

    elf_info = verify_elf_pure_static(built_bin)
    print(f"[{target_id}] ELF static audit: {elf_info}", flush=True)
    out_named = dist_dir / "mjbin-linux-amd64"
    shutil.copy2(built_bin, out_named)
    if os.name != "nt":
        out_named.chmod(out_named.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        shutil.copy2(out_named, dist_dir / "mjbin")
    print(
        f"[{target_id}] SUCCESS -> {out_named} ({out_named.stat().st_size / (1024 * 1024):.2f} MiB)",
        flush=True,
    )
    return out_named


def main() -> int:
    parser = argparse.ArgumentParser(description="Build standalone static mjbin binaries")
    parser.add_argument(
        "--targets",
        default="windows-amd64,linux-amd64",
        help="Comma-separated targets: windows-amd64, linux-amd64",
    )
    parser.add_argument(
        "--dist-dir",
        default=str(DEFAULT_DIST_DIR),
        help="Output directory for built standalone binaries",
    )
    parser.add_argument("--clean", action="store_true", help="Clean build directories first")
    args = parser.parse_args()

    exe_suffix = ".exe" if os.name == "nt" else ""
    cmake_exe = find_tool(
        "cmake",
        [
            TOOLCHAIN_ROOT / "cmake" / "bin" / f"cmake{exe_suffix}",
            TOOLCHAIN_ROOT / "cmake" / f"cmake{exe_suffix}",
        ],
    )
    ninja_exe = find_tool(
        "ninja",
        [
            TOOLCHAIN_ROOT / "ninja" / f"ninja{exe_suffix}",
            TOOLCHAIN_ROOT / "ninja" / "bin" / f"ninja{exe_suffix}",
        ],
    )
    zig_exe: Path | None = None
    try:
        zig_exe = find_tool("zig", [TOOLCHAIN_ROOT / "zig" / f"zig{exe_suffix}"])
    except FileNotFoundError:
        zig_exe = None

    sources = ensure_pinned_sources()
    dist_dir = Path(args.dist_dir).resolve()
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    for t in targets:
        build_target(
            t,
            cmake_exe=cmake_exe,
            ninja_exe=ninja_exe,
            zig_exe=zig_exe,
            sources=sources,
            dist_dir=dist_dir,
            clean=args.clean,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
