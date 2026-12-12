#!/usr/bin/env bash
set -euo pipefail

: "${LIBREALSENSE_COMMIT:?Set the locked librealsense commit}"
: "${LIVOX_SDK2_COMMIT:?Set the locked Livox-SDK2 commit}"
build_jobs="${BUILD_JOBS:-1}"
if [[ ! "$LIBREALSENSE_COMMIT" =~ ^[0-9a-f]{40}$ || ! "$LIVOX_SDK2_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
    echo 'Expected two full lowercase SDK commit SHAs' >&2
    exit 1
fi

mkdir -p /var/cache/edge-build /opt/edge-source-locks
workspace="$(mktemp -d /var/cache/edge-build/sensor-sdks.XXXXXXXX)"
trap 'rm -rf -- "$workspace"' EXIT

fetch_sdk() (
    local name="$1" repository="$2" commit="$3"
    git init --quiet "$workspace/$name"
    cd "$workspace/$name"
    git remote add origin "$repository"
    git fetch --quiet --no-tags --depth 1 origin "$commit"
    git checkout --quiet --detach "$commit"
    git submodule update --init --recursive --checkout
    {
        printf '%s\n' "$repository" "$commit"
        git submodule status --recursive
    } > "/opt/edge-source-locks/$name.txt"
)

fetch_sdk librealsense https://github.com/realsenseai/librealsense.git "$LIBREALSENSE_COMMIT"
cd "$workspace/librealsense"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFORCE_RSUSB_BACKEND=ON \
    -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF \
    -DBUILD_PYTHON_BINDINGS=OFF -DBUILD_WITH_CUDA=OFF
cmake --build build -j "$build_jobs"
cmake --install build

fetch_sdk Livox-SDK2 https://github.com/Livox-SDK/Livox-SDK2.git "$LIVOX_SDK2_COMMIT"
cd "$workspace/Livox-SDK2"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j "$build_jobs"
cmake --install build
ldconfig
