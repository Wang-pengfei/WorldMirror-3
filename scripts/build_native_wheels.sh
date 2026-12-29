#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if (( $# )); then
    echo "Usage: $0" >&2
    exit 2
fi

if [[ -z ${CUDA_HOME:-} && -x ${CONDA_PREFIX:-/nonexistent}/bin/nvcc ]]; then
    CUDA_HOME="$CONDA_PREFIX"
fi
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
if [[ ! -x "$CUDA_HOME/bin/nvcc" || $("$CUDA_HOME/bin/nvcc" --version) != *"release 12.6,"* ]]; then
    echo "Set CUDA_HOME to a CUDA 12.6 development toolkit with nvcc." >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES=''
torch_nvidia=$(python - <<'PY'
import os
from pathlib import Path
import shlex
import subprocess
import sys

import torch

if (
    sys.version_info[:2] != (3, 11)
    or torch.__version__ != "2.7.1+cu126"
    or torch.version.cuda != "12.6"
    or not torch.compiled_with_cxx11_abi()
):
    raise SystemExit("Use Python 3.11 and PyTorch 2.7.1 with CUDA 12.6 and the C++11 ABI.")
torch_root = Path(torch.__file__).resolve().parent
# Check the installed PyTorch headers before cloning the CUDA dependencies.
compiler = shlex.split(os.environ.get("CXX") or "c++")
try:
    subprocess.run(
        [*compiler, "-std=c++17", "-fsyntax-only", "-I", str(torch_root / "include"),
         "-x", "c++", "-"],
        input=b"#include <c10/util/C++17.h>\n",
        check=True,
    )
except (OSError, subprocess.CalledProcessError):
    raise SystemExit(
        f"PyTorch C++17 compiler check failed for {shlex.join(compiler)}. "
        "Select a CUDA-compatible compiler (e.g. GCC 13) using PATH or CXX."
    )
print(torch_root.parent / "nvidia")
PY
)

cuda_target="$CUDA_HOME/targets/x86_64-linux"
if [[ -d "$cuda_target/include" ]]; then
    export CPATH="$cuda_target/include:$torch_nvidia/cublas/include:$torch_nvidia/cusparse/include:$torch_nvidia/cusolver/include${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$cuda_target/lib/stubs:$cuda_target/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi

python -m pip install 'setuptools>=78.1.1' 'packaging>=24.2' wheel ninja 'debugpy==1.8.23' einops versioningit 'nvidia-nvshmem-cu12==3.4.5'
wheel_dir=build/native-local/torch2.7.1-cu126-cxx11abi1-sm90
mkdir -p "$wheel_dir"
staging=$(mktemp -d "$wheel_dir/.build.XXXXXXXX")
trap 'rm -rf -- "$staging"' EXIT
env -u NVSHMEM_DIR FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS=90 FLASH_ATTENTION_DISABLE_SM80=TRUE \
    TORCH_CUDA_ARCH_LIST=9.0 NVCC_THREADS="${NVCC_THREADS:-2}" MAGI_ATTENTION_PREBUILD_FFA=0 MAX_JOBS="${MAX_JOBS:-4}" \
    python -m pip wheel --no-build-isolation --no-deps -r requirements/native-sources.txt \
        --wheel-dir "$staging"
while read -r path; do
    if [[ ! -f "$staging/${path##*/}" ]]; then
        echo "Build did not produce ${path##*/}" >&2
        exit 1
    fi
done < <(awk '/[.]whl$/ {print $1}' requirements/native-wheels.txt)
mv "$staging"/*.whl "$wheel_dir/"
