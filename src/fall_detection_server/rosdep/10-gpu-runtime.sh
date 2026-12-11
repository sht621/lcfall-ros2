#!/usr/bin/env bash
set -euo pipefail

# The provider calls exec separately from the build dependency types.
[[ $# == 1 && $1 == exec ]] || exit 0
[[ "$(dpkg --print-architecture)" == amd64 ]] || exit 0

deployment="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../deployment" && pwd -P)"
exec bash "$deployment/gpu-runtime-tools.sh"
