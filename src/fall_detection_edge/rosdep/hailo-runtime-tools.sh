#!/bin/bash
# Sourced during image construction after the sensor SDKs.
install-hailort() (
    set -euo pipefail
    local version=4.23.0
    local base_url=https://dev-public.hailo.ai/2025_10/Hailo8
    local download_directory
    download_directory="$(mktemp -d)"
    trap 'rm -rf -- "$download_directory"' EXIT
    local deb="hailort_${version}_arm64.deb"
    local wheel="hailort-${version}-cp312-cp312-linux_aarch64.whl"

    test "$(dpkg --print-architecture)" = arm64
    cd "$download_directory"
    curl -fsSLO --proto '=https' --proto-redir '=https' "$base_url/$deb"
    curl -fsSLO --proto '=https' --proto-redir '=https' "$base_url/$wheel"
    apt-get install -y --no-install-recommends libc6 libstdc++6 libgcc-s1

    # Extract only the user-space files. Configuring the deb would run systemctl.
    local runtime="$download_directory/runtime"
    dpkg-deb --extract "$deb" "$runtime"
    install -d /usr/lib /usr/bin /usr/include /usr/lib/cmake /usr/share/doc/hailort
    install -m 644 "$runtime/usr/lib/libhailort.so.$version" /usr/lib/
    install -m 755 "$runtime/usr/bin/hailortcli" /usr/bin/
    cp -a "$runtime/usr/include/hailo" /usr/include/
    cp -a "$runtime/usr/lib/cmake/HailoRT" /usr/lib/cmake/
    install -m 644 "$runtime/usr/share/doc/hailort/copyright" /usr/share/doc/hailort/
    # The deb postinst normally creates this link.
    ln -sfn "libhailort.so.$version" /usr/lib/libhailort.so
    ldconfig
    /usr/bin/python3 -m pip install --break-system-packages --no-cache-dir \
        --no-index --no-deps "$wheel"
    # Check the wheel's dependencies without letting pip replace APT's NumPy.
    /usr/bin/python3 - <<'PYTHON'
from importlib.metadata import requires, version
from packaging.requirements import Requirement

for entry in requires('hailort') or []:
    requirement = Requirement(entry)
    if requirement.marker is None or requirement.marker.evaluate({'extra': ''}):
        installed = version(requirement.name)
        if installed not in requirement.specifier:
            raise SystemExit(f'HailoRT requires {requirement}, found {installed}')
PYTHON
)

prepare-pose-model() (
    set -euo pipefail
    local -r url=https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.18.0/hailo8/yolov8m_pose.hef
    local -r hef_sha256=54f22e23ee5e161e3b5d8507add82035122f72fa6357b453eb8773c63c0eb4b7
    local download_directory
    download_directory="$(mktemp -d /tmp/edge-pose-model.XXXXXXXX)"
    trap 'rm -rf -- "$download_directory"' EXIT
    curl -fsSL --proto '=https' --proto-redir '=https' -o "$download_directory/model.hef" "$url"
    printf '%s  %s\n' "$hef_sha256" "$download_directory/model.hef" | sha256sum --strict --check
    install -m 644 "$download_directory/model.hef" /models/yolov8m_pose.hef
)
