#!/usr/bin/env bash
set -euo pipefail

# The provider calls exec separately from the build dependency types.
[[ $# == 1 && $1 == exec ]] || exit 0
[[ "$(dpkg --print-architecture)" == arm64 ]] || exit 0

deployment="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../deployment" && pwd -P)"
source "$deployment/driver-commits.env"
export LIBREALSENSE_COMMIT LIVOX_SDK2_COMMIT

# Prerequisites for the native SDK builds and the fixed HailoRT wheel.
apt-get update
apt-get install -y --no-install-recommends \
    ca-certificates curl git cmake build-essential pkg-config \
    libusb-1.0-0-dev libudev-dev libssl-dev libcurl4-openssl-dev \
    libgl1-mesa-dev libglfw3-dev \
    python3-pip python3-packaging python3-numpy python3-argcomplete \
    python3-contextlib2 python3-future python3-netaddr python3-netifaces

bash "$deployment/sensor-sdk-install.sh"
source "$deployment/hailo-runtime-tools.sh"
install-hailort
install -Dm644 "$deployment/pose_model.yaml" /models/pose_model.yaml
prepare-pose-model
install -Dm644 "$deployment/MID360_config.json" /opt/edge-config/MID360_config.json
install -Dm644 "$deployment/fastdds.xml" /opt/edge-config/fastdds.xml
