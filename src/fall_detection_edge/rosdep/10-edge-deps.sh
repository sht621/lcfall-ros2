#!/usr/bin/env bash
set -euo pipefail

# The provider's final image inherits the exec dependency stage.
[[ $# == 1 && $1 == exec && "$(dpkg --print-architecture)" == arm64 ]] || exit 0

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
config_dir="$script_dir/../config"
source "$config_dir/driver-commits.env"
export LIBREALSENSE_COMMIT LIVOX_SDK2_COMMIT

apt-get update
apt-get install -y --no-install-recommends \
    ca-certificates curl git cmake build-essential pkg-config \
    libusb-1.0-0-dev libudev-dev libssl-dev libcurl4-openssl-dev \
    libgl1-mesa-dev libglfw3-dev \
    python3-pip python3-packaging python3-numpy python3-argcomplete \
    python3-contextlib2 python3-future python3-netaddr python3-netifaces

bash "$script_dir/sensor-sdk-install.sh"
source "$script_dir/hailo-runtime-tools.sh"
install-hailort
install -Dm644 "$config_dir/pose_model.yaml" /models/pose_model.yaml
prepare-pose-model
install -Dm644 "$config_dir/MID360_config.json" /opt/edge-config/MID360_config.json
install -Dm644 "$config_dir/fastdds.xml" /opt/edge-config/fastdds.xml
