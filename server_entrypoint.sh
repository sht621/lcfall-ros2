#!/bin/bash
set -e
source /opt/ros/jazzy/setup.bash
source /opt/server_ws/install/setup.bash
source /opt/venv/bin/activate
exec "$@"
