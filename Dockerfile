# syntax=docker/dockerfile:1
# Standard ROS only. Source/configuration artifact; no build has been run.
FROM ros:jazzy-ros-base
SHELL ["/bin/bash", "-e", "-o", "pipefail", "-c"]
ARG DEBIAN_FRONTEND=noninteractive
ARG LIBREALSENSE_COMMIT
ARG REALSENSE_ROS_COMMIT
ARG LIVOX_SDK2_COMMIT
ARG LIVOX_DRIVER_COMMIT
ARG BUILD_JOBS=1
ENV PYTHONUNBUFFERED=1 \
    LD_LIBRARY_PATH=/usr/local/lib \
    CMAKE_PREFIX_PATH=/usr/local \
    RCUTILS_LOGGING_USE_STDOUT=1 \
    RCUTILS_LOGGING_BUFFERED_STREAM=1
WORKDIR /opt/edge_ws
RUN test "$(dpkg --print-architecture)" = arm64 && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates curl git python3-colcon-common-extensions python3-dev python3-pip python3-rosdep

COPY docker/build-tools.sh /usr/local/lib/edge-build-tools.sh
RUN <<'BUILD'
source /usr/local/lib/edge-build-tools.sh
mkdir -p src
fetch-driver https://github.com/realsenseai/realsense-ros.git "$REALSENSE_ROS_COMMIT" src/realsense-ros
fetch-driver https://github.com/Livox-SDK/livox_ros_driver2.git "$LIVOX_DRIVER_COMMIT" src/livox_ros_driver2
cp src/livox_ros_driver2/package_ROS2.xml src/livox_ros_driver2/package.xml
BUILD
COPY src/fall_detection_msgs/ src/fall_detection_msgs/
COPY src/fall_detection_edge/ src/fall_detection_edge/
RUN <<'DEPS'
source /opt/ros/jazzy/setup.bash
if [[ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]]; then rosdep init; fi
rosdep update --rosdistro jazzy
# RealSense 4.56.4 requires these directly in CMake but omits them from package.xml.
apt-get install -y --no-install-recommends libopencv-dev ros-jazzy-rclcpp-action
# The project supplies its RSUSB build of librealsense through the shared hook.
rosdep install --ignore-src --rosdistro jazzy -y \
    -t buildtool -t build -t build_export -t buildtool_export -t exec \
    --skip-keys librealsense2 \
    --from-paths src/fall_detection_msgs src/fall_detection_edge src/livox_ros_driver2 \
    src/realsense-ros/realsense2_camera src/realsense-ros/realsense2_camera_msgs
bash src/fall_detection_edge/rosdep/10-edge-deps.sh exec
apt-get clean
DEPS
RUN <<'BUILD'
source /opt/ros/jazzy/setup.bash
export CMAKE_BUILD_PARALLEL_LEVEL="$BUILD_JOBS" MAKEFLAGS="-j$BUILD_JOBS"
colcon build --base-paths src --merge-install --executor sequential \
    --packages-up-to realsense2_camera livox_ros_driver2 fall_detection_edge \
    --catkin-skip-building-tests \
    --cmake-args -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release -DROS_EDITION=ROS2 -DDISTRO_ROS=jazzy
BUILD
COPY --chmod=755 ros_entrypoint.sh /ros_entrypoint.sh
RUN if ! getent passwd 1000 > /dev/null; then useradd --uid 1000 --create-home --shell /bin/bash edge; fi
USER 1000:1000
ENV XDG_CACHE_HOME=/tmp/edge-cache ROS_LOG_DIR=/tmp/ros-logs \
    LIVOX_CONFIG_PATH=/opt/edge-config/MID360_config.json
ENTRYPOINT ["/ros_entrypoint.sh"]
CMD ["ros2", "launch", "fall_detection_edge", "edge.launch.py"]
