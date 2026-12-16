#!/bin/bash
set -e

source /opt/ros/jazzy/setup.bash --
source /opt/edge_ws/install/setup.bash --
mkdir -p "${XDG_CACHE_HOME:-/tmp/edge-cache}"
exec "$@"
