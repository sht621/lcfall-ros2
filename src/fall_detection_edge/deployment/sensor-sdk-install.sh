#!/usr/bin/env bash
# Install the two non-ROS sensor SDKs in a disposable image build stage.
# Re-runs start from fresh sources and reinstall into the default /usr/local
# prefix. A failure stops the stage; already installed files are not rolled back.
set -euo pipefail

: "${LIBREALSENSE_COMMIT:?Set the locked librealsense commit}"
: "${LIVOX_SDK2_COMMIT:?Set the locked Livox-SDK2 commit}"
build_jobs="${BUILD_JOBS:-1}"
if [[ ! "$LIBREALSENSE_COMMIT" =~ ^[0-9a-f]{40}$ ||
      ! "$LIVOX_SDK2_COMMIT" =~ ^[0-9a-f]{40}$ ||
      ! "$build_jobs" =~ ^[1-9][0-9]*$ ]]; then
    echo 'Expected two full lowercase SDK commit SHAs and a positive BUILD_JOBS' >&2
    exit 1
fi

mkdir -p /var/cache/edge-build /opt/edge-source-locks
workspace="$(mktemp -d /var/cache/edge-build/sensor-sdks.XXXXXXXX)"
trap 'rm -rf -- "$workspace"' EXIT

export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_TERMINAL_PROMPT=0
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=credential.helper GIT_CONFIG_VALUE_0=''
export GIT_ASKPASS=/bin/false

fetch_sdk() (
    local name="$1" repository="$2" commit="$3"
    mkdir "$workspace/$name"
    cd "$workspace/$name"
    git init --quiet .
    git remote add origin "$repository"
    git fetch --quiet --no-tags --depth 1 origin "$commit"
    if [[ "$(git rev-parse FETCH_HEAD)" != "$commit" ]]; then
        echo "$name fetched commit differs from the configured SDK lock" >&2
        exit 1
    fi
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
