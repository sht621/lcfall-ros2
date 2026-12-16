#!/usr/bin/env bash
set -euo pipefail

# EdgeRM retains dependencies installed in the exec stage.
[[ $# == 1 && $1 == exec && "$(dpkg --print-architecture)" == arm64 ]] || exit 0

config_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../config" && pwd -P)"
if [[ -z "${LIBREALSENSE_COMMIT:-}${LIVOX_SDK2_COMMIT:-}" ]]; then
    source "$config_dir/driver-commits.env"
fi
jobs="${BUILD_JOBS:-1}"

apt-get install -y --no-install-recommends \
    build-essential cmake pkg-config \
    libusb-1.0-0-dev libudev-dev libssl-dev libcurl4-openssl-dev libgl1-mesa-dev libglfw3-dev \
    python3-argcomplete python3-contextlib2 python3-future python3-netaddr python3-netifaces

work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
cd "$work"

build_sdk() (
    local name="$1" url="$2" commit="$3"
    shift 3
    [[ "$commit" =~ ^[0-9a-f]{40}$ ]] || { echo "Expected a full commit SHA for $name" >&2; exit 1; }
    git init --quiet "$name"
    cd "$name"
    git fetch --quiet --no-tags --depth 1 "$url" "$commit"
    git checkout --quiet --detach FETCH_HEAD
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release "$@"
    cmake --build build -j "$jobs"
    cmake --install build
)

# The Jazzy deb builds with the default Linux backend. Pi deployment needs RSUSB.
build_sdk librealsense https://github.com/realsenseai/librealsense.git "$LIBREALSENSE_COMMIT" \
    -DFORCE_RSUSB_BACKEND=ON -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF \
    -DBUILD_PYTHON_BINDINGS=OFF -DBUILD_WITH_CUDA=OFF
# Livox publishes source for the SDK, including the pinned Noble build fix.
build_sdk Livox-SDK2 https://github.com/Livox-SDK/Livox-SDK2.git "$LIVOX_SDK2_COMMIT"

hailort=4.23.0
hailo_url=https://dev-public.hailo.ai/2025_10/Hailo8
deb="hailort_${hailort}_arm64.deb"
curl -fsSL --proto '=https' --proto-redir '=https' -O "$hailo_url/$deb"

# The deb postinst calls systemctl. Extract only the user-space runtime and CLI.
dpkg-deb --fsys-tarfile "$deb" |
    tar -x --no-overwrite-dir -C / "./usr/lib/libhailort.so.$hailort" \
        ./usr/bin/hailortcli ./usr/share/doc/hailort/copyright
ln -sfn "libhailort.so.$hailort" /usr/lib/libhailort.so
ldconfig
# With no index, pip checks the wheel against the APT dependencies already installed.
/usr/bin/python3 -m pip install --break-system-packages --no-cache-dir --no-index \
    "$hailo_url/hailort-${hailort}-cp312-cp312-linux_aarch64.whl"

hef_url=https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.18.0/hailo8/yolov8m_pose.hef
hef_sha256=54f22e23ee5e161e3b5d8507add82035122f72fa6357b453eb8773c63c0eb4b7
curl -fsSL --proto '=https' --proto-redir '=https' -o yolov8m_pose.hef "$hef_url"
printf '%s  %s\n' "$hef_sha256" yolov8m_pose.hef | sha256sum --check
install -Dm644 yolov8m_pose.hef /models/yolov8m_pose.hef
install -m644 "$config_dir/pose_model.yaml" /models/pose_model.yaml
install -Dm644 "$config_dir/MID360_config.json" /opt/edge-config/MID360_config.json
install -m644 "$config_dir/fastdds.xml" /opt/edge-config/fastdds.xml
