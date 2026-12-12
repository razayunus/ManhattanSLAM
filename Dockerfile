# ManhattanSLAM (ICRA 2021) — RGB-D SLAM with points, lines, planes and Mixture of Manhattan Frames.
#
# Build:   docker build -t osrr/razayunus__manhattanslam:demo .
#
# Run the headless demo (downloads TUM RGB-D fr3/structure_texture_far, ~0.5 GB extracted, into /data
# unless already present, runs ManhattanSLAM under Xvfb, computes ATE RMSE vs ground truth;
# prints "[demo] RESULT: PASS" if ATE RMSE < 0.10 m). About 40 s per sequence on CPU.
#          docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data osrr/razayunus__manhattanslam:demo
#          docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data osrr/razayunus__manhattanslam:demo \
#              /ManhattanSLAM/docker/run_demo.sh rgbd_dataset_freiburg1_xyz TUM1.yaml
#
# With the Pangolin viewer on a Linux X11 host:
#          xhost +local:docker
#          docker run --rm -it -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix -v <data>:/data \
#              -e HEADLESS=0 osrr/razayunus__manhattanslam:demo
#
# Outputs (CameraTrajectory.txt, KeyFrameTrajectory.txt, Surfels.ply) go to /data/results/<sequence>/.
# Pinned to Ubuntu 18.04: OpenCV 3.2 + contrib (line_descriptor, CV_* C constants), PCL 1.8,
# Eigen 3.3; Pangolin v0.5 and tinyply 2.3.2 built from source. CPU only (no GPU needed).

FROM ubuntu:18.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates wget \
        libeigen3-dev libopencv-dev libopencv-contrib-dev libpcl-dev \
        libglew-dev libgl1-mesa-dev libegl1-mesa-dev libxkbcommon-dev libpython2.7-dev \
        xvfb libgl1-mesa-dri python3 python3-numpy \
    && rm -rf /var/lib/apt/lists/*

# Pangolin v0.5 (the version ORB-SLAM2-era code expects)
RUN git clone --depth 1 -b v0.5 https://github.com/stevenlovegrove/Pangolin.git /opt/Pangolin \
    && mkdir /opt/Pangolin/build && cd /opt/Pangolin/build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_TOOLS=OFF \
    && make -j"$(nproc)" install && cd / \
    && rm -rf /opt/Pangolin

# tinyply 2.3.2 (shared library, as linked by CMakeLists: libtinyply.so). Its installed CMake config
# leaves tinyply_LIBRARY_DIR/INCLUDE_DIR empty (GNUInstallDirs not included), so fill them in.
RUN git clone --depth 1 -b 2.3.2 https://github.com/ddiakopoulos/tinyply.git /opt/tinyply \
    && mkdir /opt/tinyply/build && cd /opt/tinyply/build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release -DSHARED_LIB=ON \
    && make -j"$(nproc)" install && cd / \
    && sed -i -e 's|_LIBRARY_DIR ""|_LIBRARY_DIR "/usr/local/lib"|' -e 's|_INCLUDE_DIR ""|_INCLUDE_DIR "/usr/local/include"|' \
         /usr/local/lib/cmake/tinyply/tinyplyConfig.cmake \
    && grep -n DIR /usr/local/lib/cmake/tinyply/tinyplyConfig.cmake \
    && rm -rf /opt/tinyply && ldconfig

COPY . /ManhattanSLAM
WORKDIR /ManhattanSLAM

# Same steps as build.sh (stale tracked CMake cache in Thirdparty/ is not used).
RUN cd Thirdparty/DBoW2 && rm -rf build && mkdir build && cd build \
       && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j"$(nproc)" \
    && cd /ManhattanSLAM/Thirdparty/g2o && rm -rf build && mkdir build && cd build \
       && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j"$(nproc)" \
    && cd /ManhattanSLAM/Vocabulary && tar -xf ORBvoc.txt.tar.gz \
    && cd /ManhattanSLAM && rm -rf build && mkdir build && cd build \
       && cmake .. -DCMAKE_BUILD_TYPE=Release \
       && make -j"$(nproc)"

RUN chmod +x docker/*.sh
CMD ["/ManhattanSLAM/docker/run_demo.sh"]
