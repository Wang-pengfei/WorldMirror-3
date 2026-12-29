"""Install prebuilt Hopper kernels from Hugging Face or use an explicit local build."""

import argparse
import hashlib
from importlib import metadata
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "requirements/native-wheels.txt"
CHECKSUMS = REQUIREMENTS.with_suffix(".sha256")
DEFAULT_BASE_URL = (
    "https://huggingface.co/TeslaYang123/Delta3R/resolve/"
    "0a8172e39a44838567f87a6147843e76420b63bc/wheels/torch2.7.1-cu126-cxx11abi1-sm90"
)


def wheel_manifest():
    wheels = {ROOT / line for line in REQUIREMENTS.read_text().splitlines() if line.endswith(".whl")}
    hashes = {}
    for line in CHECKSUMS.read_text().splitlines():
        digest, name = line.split()
        hashes[ROOT / name] = digest
    if not wheels or wheels != hashes.keys():
        raise SystemExit("Wheel filenames and release checksums disagree.")
    return hashes


def check_environment():
    if (platform.system(), platform.machine(), sys.implementation.name, sys.version_info[:2]) != (
        "Linux", "x86_64", "cpython", (3, 11)
    ):
        raise SystemExit("Native wheels require Linux x86-64 and CPython 3.11.")
    import torch

    if (torch.__version__, torch.version.cuda, torch.compiled_with_cxx11_abi()) != (
        "2.7.1+cu126", "12.6", True
    ):
        raise SystemExit("Install requirements/torch.txt with the C++11 ABI first.")

    for package, expected in (("torchvision", "0.22.1+cu126"), ("triton", "3.3.1")):
        try:
            installed = metadata.version(package)
        except metadata.PackageNotFoundError:
            installed = None
        if installed != expected:
            raise SystemExit(f"Expected {package}=={expected}, found {installed}. Install requirements/torch.txt.")


def check_prebuilt_runtime():
    # torch has loaded the library the extensions will actually use.
    # A newer copy on disk does not imply the loader selected it.
    try:
        for line in Path("/proc/self/maps").read_text().splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) != 6 or not Path(fields[5]).name.startswith("libstdc++.so.6"):
                continue
            library = Path(fields[5])
            if b"GLIBCXX_3.4.32\0" not in library.read_bytes():
                raise SystemExit(
                    f"{library} lacks GLIBCXX_3.4.32 required by the prebuilt kernels. "
                    "Install a newer libstdc++ and put its lib directory first in "
                    "LD_LIBRARY_PATH before starting Python. See docs/en/installation.md."
                )
            return
    except OSError:
        # Restricted /proc or an unreadable mapping. Keep the post-install import test.
        pass


def check_jit_compiler():
    """MagiAttention uses nvcc on first use, even for prebuilt wheels."""
    import torch
    from torch.utils.cpp_extension import CUDA_HOME

    if not CUDA_HOME:
        raise SystemExit("Set CUDA_HOME to the CUDA Toolkit for MagiAttention JIT.")
    nvcc = Path(CUDA_HOME) / "bin/nvcc"
    if not nvcc.is_file():
        raise SystemExit(f"Cannot find {nvcc}. Set CUDA_HOME to the CUDA Toolkit.")
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "probe.cu"
        source.write_text("#include <c10/util/C++17.h>\n")
        result = subprocess.run([
            str(nvcc), "-std=c++17", "-arch=sm_90",
            "-I", str(Path(torch.__file__).parent / "include"),
            "-c", str(source), "-o", str(Path(tmp) / "probe.o"),
        ])
        if result.returncode:
            raise SystemExit(
                "MagiAttention JIT compiler check failed. Use a CUDA Toolkit with "
                "SM90 support and a compatible C++17 compiler (GCC >= 9). "
                "See docs/en/installation.md."
            )


def check_runtime(check_gpu):
    # Load in a fresh process so a previously imported extension cannot mask a broken install.
    command = [sys.executable, "-I", str(ROOT / "scripts/verify_native.py")]
    if check_gpu:
        command.append("--check-gpu")
    subprocess.run(command, check=True)


def verify(path, expected):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise SystemExit(f"SHA256 mismatch for {path}. For your own build use --local.")


def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", *args], cwd=ROOT, check=True)


def build():
    command = ["bash", "scripts/build_native_wheels.sh"]
    subprocess.run(command, cwd=ROOT, check=True)


def prepare(wheels, url=None):
    missing = [path for path in wheels if not path.is_file()]
    for path, digest in wheels.items():
        if path.is_file():
            verify(path, digest)
    if not missing:
        return
    url = url or os.getenv("DELTA3R_WHEEL_BASE_URL") or DEFAULT_BASE_URL
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.query or parsed.fragment:
        raise SystemExit("Provide a trusted HTTPS release directory URL.")
    directory = missing[0].parent
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        links = [f"{url.rstrip('/')}/{p.name}#sha256={wheels[p]}" for p in missing]
        pip("download", "--no-index", "--no-deps", "--dest", tmp, *links)
        for path in missing:
            verify(Path(tmp) / path.name, wheels[path])
        for path in missing:
            (Path(tmp) / path.name).replace(path)


def install_wheels(wheels, local):
    paths = [
        ROOT / "build/native-local" / path.parent.name / path.name if local else path
        for path in wheels
    ]
    # pip may skip a different binary with the same distribution version.
    # Reinstall only the selected native wheels, never the entire CUDA stack.
    existing = []
    for path in paths:
        name, version, *_ = path.name.split("-")
        try:
            if metadata.version(name) == version:
                existing.append(str(path))
        except metadata.PackageNotFoundError:
            pass
    deps = [
        line.strip() for line in REQUIREMENTS.read_text().splitlines()
        if line.strip() and not line.startswith("#") and not line.endswith(".whl")
    ]
    pip("install", *deps, *map(str, paths))
    if existing:
        pip("install", "--no-deps", "--force-reinstall", *existing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-gpu", action="store_true", help="Run BF16 forward and backward on one selected SM90 GPU")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--base-url", help="HTTPS directory containing the requested release wheels")
    group.add_argument("--local", action="store_true", help="Trust your own locally built wheels")
    group.add_argument("--source", action="store_true", help="Run the source build explicitly")
    args = parser.parse_args()
    if args.check_gpu:
        devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not devices or "," in devices:
            parser.error("--check-gpu requires one explicit CUDA_VISIBLE_DEVICES entry.")
    check_environment()
    wheels = wheel_manifest()
    local = args.source or args.local
    if args.source:
        build()
    elif not args.local:
        check_prebuilt_runtime()
        check_jit_compiler()
        prepare(wheels, args.base_url)
    install_wheels(wheels, local)
    pip("check")
    check_runtime(args.check_gpu)


if __name__ == "__main__":
    main()
