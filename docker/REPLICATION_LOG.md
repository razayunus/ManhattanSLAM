---
venue: ICRA
year: 2021
repo: razayunus__ManhattanSLAM
url: https://github.com/razayunus/ManhattanSLAM
commit: 8b29a70
paper: "ManhattanSLAM: Robust Planar Tracking and Mapping Leveraging Mixture of Manhattan Frames"
languages: C++
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/associate.py, docker/evaluate_ate.py
base_image: ubuntu:18.04
gpu_required: "no"
data: downloaded TUM RGB-D fr3/structure_texture_far (~0.5 GB extracted); optionally fr1/xyz (~0.4 GB)
demo: runs manhattan_slam headless (Xvfb) on a TUM RGB-D sequence, saves trajectories + surfel map, computes ATE RMSE vs ground truth
run_command: docker build -t osrr/razayunus__manhattanslam:demo . && docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data osrr/razayunus__manhattanslam:demo
result: success
result_detail: fr3/s-t-far 907 frames tracked, ATE RMSE 0.025-0.030 m over 4 runs (paper 0.022); fr1/xyz ATE 0.0093 m (paper 0.010); 10.6k/28.3k surfels saved
fixes: Ubuntu 18.04 for OpenCV 3.2 + contrib line_descriptor; Pangolin v0.5 and tinyply 2.3.2 from source; patched installed tinyplyConfig.cmake (empty tinyply_LIBRARY_DIR); Xvfb + Mesa for the always-on Pangolin viewer; own associate/ATE scripts
image_size: 2.24 GB
build_minutes: 5
work_minutes: 30
date: "2026-12-12"
---

## Summary

ManhattanSLAM (ORB-SLAM2-based RGB-D SLAM with points, lines, planes and Mixture-of-Manhattan-Frames tracking plus
a surfel map) builds in an Ubuntu 18.04 image and runs headless under Xvfb. On TUM RGB-D fr1/xyz the ATE RMSE
(0.0093 m) matches the paper's Table I (0.010 m). On fr3/structure_texture_far it is 0.025-0.030 m, against 0.022 m
in the paper: same order, slightly worse. CPU only, about 40 s per sequence.

## Repository

- C++14 library `libManhattanSLAM.so` (`src/`, `include/`, `include/peac` AHC plane fitter), the bundled
  `Thirdparty/DBoW2` and `Thirdparty/g2o`, `Vocabulary/ORBvoc.txt.tar.gz`, `build.sh`.
- `Example/manhattan_slam.cc`, the TUM/ICL/TAMU RGB-D runner (`vocab settings seq associations`). It always starts the
  Pangolin viewer and writes `CameraTrajectory.txt`, `KeyFrameTrajectory.txt` and `Surfels.ply` to the working directory.
- Dependencies: OpenCV 3.x + contrib (`line_descriptor`), PCL, Eigen 3.3, Pangolin, tinyply 2.3.2. There is no
  Dockerfile, no data, and no evaluation script (the README points to the TUM `associate.py`).

## Steps

1. Read the README, CMakeLists.txt and the example. The code uses the OpenCV 3 C constants (`CV_LOAD_IMAGE_UNCHANGED`,
   `CV_RGB2GRAY`) and `cv::line_descriptor`, so I chose Ubuntu 18.04 (OpenCV 3.2 + `libopencv-contrib-dev`,
   PCL 1.8.1, Eigen 3.3.4) and built Pangolin v0.5 and tinyply 2.3.2 from source.
2. First build: `cmake -S/-B` is not supported by CMake 3.10 ("The source directory /opt/Pangolin/build does not
   exist"). Switched to the classic `mkdir build && cmake ..`.
3. Second build: `No rule to make target '/libtinyply.so'`. tinyply 2.3.2's installed `tinyplyConfig.cmake` sets
   `tinyply_LIBRARY_DIR` to `""`, because its `Config.cmake.in` uses `CMAKE_INSTALL_FULL_LIBDIR` without including
   GNUInstallDirs. Its `set()` also overrides a `-D` cache value. Fix: in the Dockerfile, sed the installed config
   to `/usr/local/lib` and `/usr/local/include`. After that the build succeeded (warnings only).
4. Demo script `docker/run_demo.sh`: downloads the TUM sequence if it is missing, associates rgb/depth
   (`docker/associate.py`, TUM logic, 0.02 s), runs `manhattan_slam` under `xvfb-run` with Mesa software GL, then
   runs `docker/evaluate_ate.py` (timestamp association, rigid SVD alignment, RMSE) and prints a PASS line if the
   ATE is below 0.10 m.
5. Ran fr3/structure_texture_far four times (0.0299, 0.0268, 0.0265 m, and 0.0247 m in the run that tested the download) and fr1/xyz once (0.0093 m). The download
   run started from an empty `/data`, which tested the in-container download path.

## Result

```
Framebuffer with requested attributes not available. Using available framebuffer. You may see visual artifacts.MakeCurrent: Not available with non-pangolin window.
-------
median tracking time: 0.0290886
mean tracking time: 0.0290576
Saving camera trajectory to CameraTrajectory.txt ...
trajectory saved!
Saving keyframe trajectory to KeyFrameTrajectory.txt ...
trajectory saved!
[demo] manhattan_slam exit code 0
[demo] trajectory poses: 907, keyframes: 29
[demo] surfels: element vertex 10584
ATE pairs: 904
ATE RMSE: 0.0299 m  mean 0.0294 m  median 0.0290 m  max 0.0478 m
[demo] RESULT: PASS (rgbd_dataset_freiburg3_structure_texture_far ATE RMSE 0.0299 m < 0.10 m)
```

fr1/xyz (`run_demo.sh rgbd_dataset_freiburg1_xyz TUM1.yaml`):

```
[demo] trajectory poses: 792, keyframes: 211
[demo] surfels: element vertex 28268
ATE pairs: 790
ATE RMSE: 0.0093 m  mean 0.0082 m  median 0.0074 m  max 0.0270 m
[demo] RESULT: PASS (rgbd_dataset_freiburg1_xyz ATE RMSE 0.0093 m < 0.10 m)
```

| Sequence | Paper (Table I) | Replication |
|---|---|---|
| fr1/xyz | 0.010 m | 0.0093 m |
| fr3/s-t-far | 0.022 m | 0.0299 / 0.0268 / 0.0265 / 0.0247 m |

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/razayunus__ManhattanSLAM.git
cd razayunus__ManhattanSLAM
docker build -t osrr/razayunus__manhattanslam:demo .
mkdir -p <data>
docker run --rm -v <data>:/data osrr/razayunus__manhattanslam:demo      # downloads fr3/structure_texture_far
docker run --rm -v <data>:/data osrr/razayunus__manhattanslam:demo \
    /ManhattanSLAM/docker/run_demo.sh rgbd_dataset_freiburg1_xyz TUM1.yaml
# results in <data>/results/<sequence>/ (trajectories, Surfels.ply, run.log)
```

On a host whose default Docker runtime is nvidia, add `-e NVIDIA_VISIBLE_DEVICES=void` (no GPU is needed).

## Limitations / notes

- The paper's own evaluation tool is not in the repository. ATE here comes from a reimplementation of the TUM
  `evaluate_ate.py` approach (rigid alignment, no scale). The paper's "MF frames" count is not printed by the code,
  so it was not checked.
- Tracking is multithreaded and paced to real time by the example, so the results vary slightly between runs
  (fr3/s-t-far 0.025-0.030 m). This is about 0.003-0.008 m worse than the paper on that sequence; fr1/xyz matches.
- The viewer runs under Xvfb with software GL, which prints a harmless "Framebuffer ... not available" warning.
  `Surfels.ply` is written, but I did not inspect it visually.
- ICL-NUIM, TAMU and the other TUM sequences were not run; any TUM sequence name works with `run_demo.sh`.
- The tracked `Thirdparty/CMakeCache.txt` and `Thirdparty/CMakeFiles/` are stale upstream build leftovers and are ignored.
