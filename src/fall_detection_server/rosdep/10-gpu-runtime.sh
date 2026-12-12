#!/usr/bin/env bash
set -euo pipefail

# The provider's final image inherits the exec dependency stage.
case ${1:-} in
    exec)
        [[ $# == 1 && "$(dpkg --print-architecture)" == amd64 ]] || exit 0
        shift
        ;;
    buildtool_export|build|buildtool|build_export)
        exit 0
        ;;
esac

source /etc/os-release
if [[ "$ID" != ubuntu || "$VERSION_ID" != 24.04 || "$(dpkg --print-architecture)" != amd64 ]]; then
    echo 'GPU runtime requires Ubuntu 24.04 amd64' >&2
    exit 1
fi
if (( $# > 1 )) || [[ ${1:-} != '' && ${1:-} != --cuda-only ]]; then
    echo 'Usage: 10-gpu-runtime.sh [--cuda-only]' >&2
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
    # Use the compiler and libraries directly to keep the 12.8.1 pins
    # without pulling in the toolkit's visualization tools.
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
    plan="$(apt-get -s install --no-install-recommends "${toolkit[@]}")"
    if grep -Eq '^Inst (cuda-drivers|nvidia-(driver|dkms|kernel|open|utils|headless)|libnvidia-|linux-(modules|objects)-nvidia)' <<< "$plan"; then
        echo 'CUDA Toolkit APT transaction unexpectedly includes an NVIDIA driver' >&2
        exit 1
    fi
    apt-get install -y --no-install-recommends "${toolkit[@]}"
fi
nvcc --version
if [[ ${1:-} == --cuda-only ]]; then
    exit 0
fi

apt-get update
apt-get install -y --no-install-recommends git python3-dev python3-pip libgl1 libglib2.0-0
python=/usr/bin/python3
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9;9.0+PTX}"
export MAX_JOBS="${MAX_JOBS:-2}"

# Allow pip installs on Noble's system Python inside the image build.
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
        einops matplotlib scipy Pillow

# PyPI's decord 0.6.0 x86_64 wheel advertises py3-none in its filename
# but cp36-cp36m in WHEEL. Use the verified payload with consistent tags.
(
    wheel_dir="$(mktemp -d)"
    trap 'rm -rf -- "$wheel_dir"' EXIT
    wheel_file=decord-0.6.0-py3-none-manylinux2010_x86_64.whl
    wheel_url=https://files.pythonhosted.org/packages/11/79/936af42edf90a7bd4e41a6cac89c913d4b47fa48a26b042d5129a9242ee3
    wheel_sha256=51997f20be8958e23b7c4061ba45d0efcd86bffd5fe81c695d0befee0d442976
    "$python" -m pip download --no-cache-dir --no-deps --no-index --dest "$wheel_dir" \
        "$wheel_url/$wheel_file#sha256=$wheel_sha256"
    unpacked="$wheel_dir/decord-0.6.0"
    # The pinned archive's RECORD also has a stale top_level.txt hash.
    # After checking the archive hash above, extract it and rebuild RECORD.
    "$python" -m zipfile -e "$wheel_dir/$wheel_file" "$unpacked"
    sed -i 's/^Tag: cp36-cp36m-manylinux2010_x86_64$/Tag: py3-none-manylinux2010_x86_64/' \
        "$unpacked/decord-0.6.0.dist-info/WHEEL"
    mkdir "$wheel_dir/repacked"
    SOURCE_DATE_EPOCH=315532800 "$python" -m wheel pack --dest-dir "$wheel_dir/repacked" "$unpacked"
    pip_install --no-deps --no-index --force-reinstall "$wheel_dir/repacked/$wheel_file"
)

pip_install --no-build-isolation \
        'mmengine @ https://github.com/open-mmlab/mmengine/archive/refs/tags/v0.10.7.tar.gz'
FORCE_CUDA=1 MMCV_WITH_OPS=1 \
        pip_install --no-build-isolation 'mmcv==2.1.0' \
        --find-links https://download.openmmlab.com/mmcv/dist/cu128/torch2.11/index.html

# v1.2.0's wheel omits the DRN namespace directory. The standard editable
# install exposes the complete official source tree without source patches.
if [[ ! -e /opt/mmaction2 ]]; then
    git clone --depth 1 --branch v1.2.0 \
        https://github.com/open-mmlab/mmaction2.git /opt/mmaction2
fi
test "$(git -C /opt/mmaction2 rev-parse HEAD)" = "$(git -C /opt/mmaction2 rev-list -n 1 v1.2.0)"
git -C /opt/mmaction2 diff --exit-code HEAD
pip_install --no-build-isolation --no-deps -e /opt/mmaction2
"$python" -m pip check
