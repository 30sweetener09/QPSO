"""Biên dịch code C++ chính thức của CEC2017 / CEC2022 thành DLL (chỉ để đối chiếu).

    python -m evobench.build_native                   # cả hai bộ
    python -m evobench.build_native --suite cec2022

Cần g++ (trên Windows: MSYS2 UCRT64, ví dụ C:/msys64/ucrt64/bin/g++.exe).
DLL được liên kết tĩnh nên chạy được trên máy không cài g++: chỉ một người cần
build rồi chia sẻ file DLL trong third_party/<bộ hàm>/.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

THIRD_PARTY = Path(__file__).resolve().parent.parent / "third_party"
_EXT = ".dll" if sys.platform == "win32" else ".so"
_PREFIX = "" if sys.platform == "win32" else "lib"

# bộ hàm -> (thư mục, file C gốc, số đường dẫn "input_data/..." phải đổi, tên DLL)
NATIVE = {
    "cec2017": (THIRD_PARTY / "cec2017", "cec17_test_func.cpp", 4, f"{_PREFIX}cec17{_EXT}"),
    "cec2022": (THIRD_PARTY / "cec2022", "cec22_test_func.cpp", 3, f"{_PREFIX}cec22{_EXT}"),
}
CEC2017_DIR, DLL_NAME = NATIVE["cec2017"][0], NATIVE["cec2017"][3]


def dll_path(suite: str) -> Path:
    folder, _, _, name = NATIVE[suite]
    return folder / name


def patch_source(suite: str = "cec2017") -> Path:
    """Tạo <tên>_patched.cpp: chỉ đổi "input_data/..." thành "%s/..." + cec_data_dir."""
    folder, source, n_paths, _ = NATIVE[suite]
    original = (folder / source).read_text(encoding="latin-1")
    pattern = re.compile(r'sprintf\(FileName, "input_data/([^"]*)",')
    patched, count = pattern.subn(r'sprintf(FileName, "%s/\1", cec_data_dir,', original)
    if count != n_paths:
        raise RuntimeError(f"{suite}: cần đổi đúng {n_paths} đường dẫn dữ liệu, tìm thấy {count}")
    out = folder / source.replace("_test_func.cpp", "_patched.cpp")
    out.write_text(patched, encoding="latin-1")
    return out


def find_compiler() -> str:
    for candidate in ("g++", "C:/msys64/ucrt64/bin/g++.exe", "C:/msys64/mingw64/bin/g++.exe"):
        path = shutil.which(candidate) or (candidate if Path(candidate).exists() else None)
        if path:
            return path
    raise RuntimeError("không tìm thấy g++; trên Windows hãy cài MSYS2 (gói mingw-w64-ucrt-x86_64-gcc)")


def build(suite: str = "cec2017") -> Path:
    folder = NATIVE[suite][0]
    patch_source(suite)
    gxx = find_compiler()
    out = dll_path(suite)
    cmd = [gxx, "-O2", "-shared", "-o", str(out), str(folder / "wrapper.cpp")]
    if sys.platform == "win32":
        cmd += ["-static", "-static-libgcc", "-static-libstdc++"]
    else:
        cmd += ["-fPIC"]
    # Thư mục chứa g++ phải nằm trong PATH để g++ gọi được cc1plus, as, ld.
    env = dict(os.environ)
    env["PATH"] = str(Path(gxx).parent) + os.pathsep + env.get("PATH", "")
    subprocess.run(cmd, check=True, cwd=folder, env=env)
    return out


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Build DLL từ code C chính thức của CEC.")
    ap.add_argument("--suite", choices=[*NATIVE, "all"], default="all")
    args = ap.parse_args(argv)
    for suite in (NATIVE if args.suite == "all" else [args.suite]):
        print(f"đã tạo {build(suite)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
