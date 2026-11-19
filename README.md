# NeuroSLAM

Hybrid classical + learned visual SLAM in C++20.
- **Inputs:** ORB or SuperPoint features; Kinect or neural (Depth Anything V2) depth.
- **SLAM:** keyframe PnP-RANSAC tracking, then a Ceres backend with local bundle adjustment, bag-of-words loop closure and pose-graph optimization.
- **Runtime:** a threaded pipeline with bounded queues, fed by a webcam or a dataset replayed in real time.
- **Output and evaluation:** coloured point-cloud maps, plus in-tree evaluation (ATE, RPE, depth error, per-stage latency).
- **Neural models** run through ONNX Runtime on the CPU or any DirectX 12 GPU (DirectML).

- Design, conventions and decision records: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Phases, exit criteria and **measured results**: [docs/ROADMAP.md](docs/ROADMAP.md)

## Results at a glance (RTX 4050 Laptop)

**Odometry on TUM fr1/xyz**

| Pipeline | ATE RMSE | Frame time p50 |
|---|---|---|
| ORB + Kinect depth, keyframes | 3.42 cm | 25 ms |
| SuperPoint + Kinect depth, keyframes | 6.88 cm | 38 ms |
| SuperPoint + Kinect depth, keyframes, `--depth-edge 0.02` | 3.11 cm | 35 ms |
| SuperPoint + neural depth (RGB only) | 3.64 cm after Sim(3) scale alignment (11.1 cm without) | 77 ms |

**SLAM on TUM fr3/long_office_household** (one large loop)

| Pipeline | Odometry ATE | With backend (BA + loop closure) |
|---|---|---|
| ORB + Kinect depth | 16.96 cm | **2.86 cm** |
| SuperPoint + Kinect depth, `--depth-edge 0.02` | 10.93 cm | **2.11 cm** |
| SuperPoint + neural depth (RGB only), Sim(3) | 58.8 cm | 21.2 cm |

**Threaded runtime:** ORB + Kinect + backend ran for 5 minutes at 30 FPS with 0 dropped frames and 11 ms p95 end-to-end latency. The camera-free path (network depth) tracks about 18 FPS and drops the rest at capture.

Depth Anything V2-S inference takes 34 ms on the GPU and 920 ms on the CPU (518×392).
See the roadmap for the full tables, open findings and caveats.

## Layout

```
src/core        camera model + back-projection, pose types, frames, timestamp association, latency stats
src/io          TUM RGB-D reader, TUM trajectory format
src/inference   ONNX Runtime session wrapper (CPU / DirectML)
src/features    ORB, SuperPoint (ONNX), ratio-test matching for binary or float descriptors
src/depth       Depth Anything V2 (ONNX)
src/odometry    PnP-RANSAC pose estimation, keyframe-based RGB-D odometry
src/mapping     point clouds from RGB-D, voxel grid, statistical outlier removal, PLY/PCD export
src/eval        ATE (SE3 / Sim3), RPE, depth metrics
src/backend     BoW vocabulary + loop detection, local bundle adjustment, pose graph (Ceres)
src/runtime     threads, bounded queues, paced dataset replay, webcam source
apps/           neuroslam_vo (sequential run + evaluate), neuroslam_run (threaded runtime),
                neuroslam_vocab (train a vocabulary), neuroslam_bench (model latency CPU vs GPU)
config/         camera calibration files (OpenCV format)
tests/          GoogleTest unit tests; model/dataset tests skip when files are absent
scripts/        fetch_deps.ps1: ONNX Runtime + DirectML + models (pinned versions and hashes)
```

## Build (Windows x64, MSVC)

Prerequisites: Visual Studio 2022 (or Build Tools) with the C++ workload, CMake ≥ 3.25,
[vcpkg](https://github.com/microsoft/vcpkg), and a DirectX 12 GPU for the `dml` device (optional).

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fetch_deps.ps1   # ONNX Runtime, DirectML, models (~125 MB)
$env:VCPKG_ROOT = "D:\vcpkg"                                       # wherever vcpkg is cloned
cmake --preset msvc                                                # first run builds OpenCV etc. via vcpkg
cmake --build --preset release
ctest --preset release
```

Dependencies are release-only (`x64-windows-release` triplet), so build `Release` or
`RelWithDebInfo`, not `Debug` (ADR-001).

## Run

Download a sequence from the [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)
and extract it into `data/`.

```powershell
$bin = "build\msvc\apps\Release"
# Odometry, then SLAM (the loop-closure vocabulary is trained once, on a different sequence)
& $bin\neuroslam_vo.exe data\rgbd_dataset_freiburg1_xyz --out results\orb.txt --map results\orb_map.ply
& $bin\neuroslam_vocab.exe data\rgbd_dataset_freiburg1_xyz --features orb --out models\vocab_orb.bin
& $bin\neuroslam_vo.exe data\rgbd_dataset_freiburg3_long_office_household --slam --out results\slam.txt
& $bin\neuroslam_vo.exe data\rgbd_dataset_freiburg1_xyz --features superpoint --depth neural --out results\rgb_only.txt
# Threaded runtime: dataset replayed at 30 FPS for 5 minutes, or a webcam
& $bin\neuroslam_run.exe --source tum:data\rgbd_dataset_freiburg3_long_office_household --slam --pingpong --duration 300
& $bin\neuroslam_run.exe --source camera:0 --calib config\webcam_640x480_approx.yaml --features superpoint --depth neural --duration 30
& $bin\neuroslam_bench.exe data\rgbd_dataset_freiburg1_xyz
```

`neuroslam_vo` options:
- `--features orb|superpoint`, `--depth sensor|neural`, `--device cpu|dml`, `--models DIR`
- `--depth-height N`: depth network input height, a multiple of 14.
- `--depth-edge R`: skip keypoints whose 3×3 depth window spans more than R × depth. 0.02 helps SuperPoint with sensor depth.
- `--frame-to-frame`: track against the previous frame instead of keyframes.
- `--map FILE.ply|.pcd`: export the keyframe point-cloud map.
- `--slam`: run the backend. Tune it with `--ba-window N` (0 turns BA off), `--no-loops` and `--vocab FILE`.

`neuroslam_run` takes the same options, plus:
- `--source tum:DIR|camera:N` and `--calib FILE`
- `--fps F`, `--duration S`, `--pingpong`, `--no-pacing`
- `--capture-queue N`: 1 gives the lowest latency when perception is slower than the camera.

For TUM data the calibration is chosen from the folder name (`freiburg1/2/3`). Live cameras take an
OpenCV calibration file. Trajectories are written in TUM format, so TUM's official
`evaluate_ate.py` can cross-check them.

## Third-party models and licences

Fetched by `scripts/fetch_deps.ps1`, never committed:

- Depth Anything V2 Small, metric indoor, ONNX export by [fabio-sim/Depth-Anything-ONNX](https://github.com/fabio-sim/Depth-Anything-ONNX), Apache-2.0.
- SuperPoint, ONNX export by [fabio-sim/LightGlue-ONNX](https://github.com/fabio-sim/LightGlue-ONNX). The Magic Leap weights are licensed for **non-commercial research use only**.
- ONNX Runtime (MIT) and DirectML redistributable (Microsoft), from nuget.org.

Built by vcpkg: OpenCV (Apache-2.0), Eigen (MPL-2.0), Ceres Solver (Apache-2.0) with glog/gflags
(BSD-3-Clause) and METIS (Apache-2.0), nanoflann (BSD-2-Clause), GoogleTest (BSD-3-Clause).
Loop-closure vocabularies are trained locally with `neuroslam_vocab` and live in `models/` (not committed).
