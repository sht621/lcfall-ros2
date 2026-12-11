#!/usr/bin/env bash
# Run in the amd64 Ubuntu Noble GPU image's dependency stage.
set -euo pipefail

source /etc/os-release
if [[ "$ID" != ubuntu || "$VERSION_ID" != 24.04 || "$(dpkg --print-architecture)" != amd64 ]]; then
    echo 'GPU runtime requires Ubuntu 24.04 amd64' >&2
    exit 1
fi
if (( $# > 1 )) || [[ ${1:-} != '' && ${1:-} != --cuda-only ]]; then
    echo 'Usage: gpu-runtime-tools.sh [--cuda-only]' >&2
    exit 1
fi

export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export DEBIAN_FRONTEND=noninteractive
cuda_ready() {
    [[ -x "$CUDA_HOME/bin/nvcc" ]] &&
        "$CUDA_HOME/bin/nvcc" --version | grep -Fq 'release 12.8,' &&
        [[ -r "$CUDA_HOME/include/cuda.h" && -r "$CUDA_HOME/include/cuda_runtime.h" &&
           -r "$CUDA_HOME/include/cublas_v2.h" && -r "$CUDA_HOME/lib64/libcudart.so" &&
           -r "$CUDA_HOME/lib64/libcublas.so" && -r "$CUDA_HOME/lib64/libcurand.so" &&
           -r "$CUDA_HOME/lib64/libcusparse.so" && -r "$CUDA_HOME/lib64/stubs/libcuda.so" ]]
}

if cuda_ready; then
    echo "Reusing the CUDA 12.8 toolchain in $CUDA_HOME"
else
    apt-get update
    if ! dpkg-query -W -f='${db:Status-Status}' cuda-keyring 2>/dev/null | grep -qx installed; then
        apt-get install -y --no-install-recommends ca-certificates curl
        keyring="$(mktemp)"
        trap 'rm -f -- "$keyring"' EXIT
        curl -fsSL -o "$keyring" \
            https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
        dpkg -i "$keyring"
        apt-get update
    fi
    # Toolkit components needed for compilation and inference. Keep the
    # compiler, runtime and cuBLAS aligned with the old 12.8.1 image.
    toolkit=(
        cuda-compiler-12-8=12.8.1-1 cuda-libraries-12-8=12.8.1-1
        cuda-libraries-dev-12-8=12.8.1-1
        cuda-toolkit-config-common=12.8.90-1 cuda-toolkit-12-config-common=12.8.90-1
        cuda-nvcc-12-8=12.8.93-1 cuda-cudart-12-8=12.8.90-1
        cuda-cudart-dev-12-8=12.8.90-1
        libcublas-12-8=12.8.4.1-1 libcublas-dev-12-8=12.8.4.1-1
    )
    # cuda-driver-dev-12-8 contains development stubs, which are needed only
    # for linking. Do not accept real driver packages in the transaction.
    if ! plan="$(apt-get -s install --no-install-recommends "${toolkit[@]}")"; then
        printf '%s\n' "$plan" >&2
        exit 1
    fi
    if grep -Eq '^Inst (cuda-drivers|nvidia-(driver|dkms|kernel|open|utils|headless)|libnvidia-|linux-(modules|objects)-nvidia)' <<< "$plan"; then
        echo 'CUDA Toolkit APT transaction unexpectedly includes an NVIDIA driver' >&2
        exit 1
    fi
    apt-get install -y --no-install-recommends "${toolkit[@]}"
    if ! cuda_ready; then
        echo "CUDA 12.8 installation is incomplete in $CUDA_HOME" >&2
        exit 1
    fi
fi
nvcc --version
if [[ ${1:-} == --cuda-only ]]; then
    exit 0
fi

apt-get update
apt-get install -y --no-install-recommends git python3-dev python3-pip libgl1 libglib2.0-0
python=/usr/bin/python3
"$python" -c 'import sys; assert sys.version_info[:2] == (3, 12) and sys.prefix == sys.base_prefix'
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9;9.0+PTX}"
export MAX_JOBS="${MAX_JOBS:-2}"

# Noble marks system Python as externally managed (PEP 668). In this image,
# pip uses Ubuntu's /usr/local scheme, which can shadow APT Python packages
# without replacing their files in /usr/lib/python3/dist-packages.
pip_install() {
    "$python" -m pip install --break-system-packages --no-cache-dir "$@"
}
# pip on Noble can uninstall python3-setuptools and part of
# python3-pkg-resources when upgrading it. Overlay only this wheel instead.
pip_install --ignore-installed --no-deps 'setuptools==79.0.1'
pip_install wheel ninja psutil
pip_install 'torch==2.11.0' 'torchvision==0.26.0' \
    --index-url https://download.pytorch.org/whl/cu128

# Install contrib OpenCV before MMEngine and MMCV inspect cv2.
pip_install \
        'numpy==1.26.4' 'opencv-contrib-python==4.9.0.80' \
        einops matplotlib scipy Pillow decord
pip_install --no-build-isolation \
        'mmengine @ https://github.com/open-mmlab/mmengine/archive/refs/tags/v0.10.7.tar.gz'
FORCE_CUDA=1 MMCV_WITH_OPS=1 \
        TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" MAX_JOBS="${MAX_JOBS}" \
        pip_install --no-build-isolation 'mmcv==2.1.0' \
        --find-links https://download.openmmlab.com/mmcv/dist/cu128/torch2.11/index.html
# pip prefers a compatible wheel if available; otherwise the same pinned MMCV
# release is built from the official sdist. Build errors must be investigated,
# never hidden by mmcv-lite, version changes, or source/version-assert patches.

# v1.2.0's wheel omits the DRN namespace directory. The standard editable
# install exposes the complete official source tree without source patches.
if [[ ! -e /opt/mmaction2 ]]; then
    git -c advice.detachedHead=false clone --depth 1 --branch v1.2.0 \
        https://github.com/open-mmlab/mmaction2.git /opt/mmaction2
fi
if [[ "$(git -C /opt/mmaction2 describe --tags --exact-match HEAD)" != v1.2.0 ||
      -n "$(git -C /opt/mmaction2 status --porcelain --untracked-files=no)" ]]; then
    echo 'Expected the unmodified MMAction2 v1.2.0 checkout at /opt/mmaction2' >&2
    exit 1
fi
pip_install --no-build-isolation --no-deps -e /opt/mmaction2
"$python" -m pip check
