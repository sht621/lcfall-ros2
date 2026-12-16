#!/usr/bin/env bash
set -euo pipefail

# EdgeRM retains the exec stage in the final image.
[[ $# == 0 || ( $# == 1 && $1 == exec ) ]] || exit 0
[[ "$(dpkg --print-architecture)" == amd64 ]] || exit 0

source /etc/os-release
if [[ "$ID" != ubuntu || "$VERSION_ID" != 24.04 ]]; then
    echo 'GPU runtime requires Ubuntu 24.04' >&2
    exit 1
fi

export DEBIAN_FRONTEND=noninteractive
keyring="$(mktemp)"
curl -fsSL -o "$keyring" \
    https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
dpkg -i "$keyring"
rm "$keyring"
apt-get update
# The Toolkit meta-package leaves driver installation to the host.
apt-get install -y --no-install-recommends cuda-toolkit-12-8 ninja-build libgl1 libglib2.0-0

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9;9.0+PTX}"
export MAX_JOBS="${MAX_JOBS:-2}"

# Allow pip installs on Noble's system Python inside the image build.
pip_install() {
    /usr/bin/python3 -m pip install --break-system-packages --no-cache-dir "$@"
}
pip_install 'torch==2.11.0' 'torchvision==0.26.0' \
    --index-url https://download.pytorch.org/whl/cu128

# Install contrib OpenCV before MMEngine and MMCV inspect cv2.
pip_install 'opencv-contrib-python==4.9.0.80'

# PyPI's decord 0.6.0 x86_64 wheel advertises py3-none in its filename
# but cp36-cp36m in WHEEL. Use the verified payload with consistent tags.
(
    wheel_dir="$(mktemp -d)"
    trap 'rm -rf -- "$wheel_dir"' EXIT
    wheel_file=decord-0.6.0-py3-none-manylinux2010_x86_64.whl
    wheel_url=https://files.pythonhosted.org/packages/11/79/936af42edf90a7bd4e41a6cac89c913d4b47fa48a26b042d5129a9242ee3
    wheel_sha256=51997f20be8958e23b7c4061ba45d0efcd86bffd5fe81c695d0befee0d442976
    /usr/bin/python3 -m pip download --no-cache-dir --no-deps --dest "$wheel_dir" \
        "$wheel_url/$wheel_file#sha256=$wheel_sha256"
    unpacked="$wheel_dir/decord-0.6.0"
    # The pinned archive's RECORD also has a stale top_level.txt hash.
    # After checking the archive hash above, extract it and rebuild RECORD.
    /usr/bin/python3 -m zipfile -e "$wheel_dir/$wheel_file" "$unpacked"
    sed -i 's/^Tag: cp36-cp36m-manylinux2010_x86_64$/Tag: py3-none-manylinux2010_x86_64/' \
        "$unpacked/decord-0.6.0.dist-info/WHEEL"
    SOURCE_DATE_EPOCH=315532800 /usr/bin/python3 -m wheel pack --dest-dir "$wheel_dir" "$unpacked"
    pip_install --no-deps --force-reinstall "$wheel_dir/$wheel_file"
)

# Keep Noble's NumPy ABI when pip resolves matplotlib and SciPy.
pip_install --no-build-isolation 'numpy<2' \
    'mmengine @ https://github.com/open-mmlab/mmengine/archive/refs/tags/v0.10.7.tar.gz'
FORCE_CUDA=1 MMCV_WITH_OPS=1 \
    pip_install --no-build-isolation --no-binary=mmcv 'mmcv==2.1.0'

# The v1.2.0 wheel omits DRN. Noble's pip 24 needs the egg fragment in editable URLs.
pip_install --no-build-isolation 'numpy<2' --src /opt \
    --editable 'git+https://github.com/open-mmlab/mmaction2.git@v1.2.0#egg=mmaction2'
/usr/bin/python3 -m pip check
