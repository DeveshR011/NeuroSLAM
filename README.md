# NeuroSLAM

Hybrid classical + learned visual odometry and mapping in C++20. ORB or
SuperPoint features, Kinect or neural (Depth Anything V2) depth, keyframe
PnP-RANSAC tracking, coloured point-cloud maps, and in-tree evaluation (ATE,
RPE, depth error, per-stage latency). Neural models run through ONNX Runtime
on CPU or any DirectX 12 GPU (DirectML).

- Design, conventions and decision records: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Phases, exit criteria and **measured results**: [docs/ROADMAP.md](docs/ROADMAP.md)

## Results at a glance (TUM fr1/xyz, RTX 4050 Laptop)

| Pipeline | ATE RMSE | Frame time p50 |
|---|---|---|
| ORB + Kinect depth, keyframes | 3.42 cm | 25 ms |
| SuperPoint + Kinect depth, keyframes | 6.88 cm | 38 ms |
| SuperPoint + Kinect depth, keyframes, `--depth-edge 0.02` | 3.11 cm | 35 ms |
| SuperPoint + neural depth (RGB only) | 3.64 cm after Sim(3) scale alignment (11.1 cm without) | 77 ms |

Depth Anything V2-S inference: 34 ms on the GPU vs 920 ms on the CPU (518×392).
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
apps/           neuroslam_vo (run + evaluate), neuroslam_bench (model latency CPU vs GPU)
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
$vo = "build\msvc\apps\Release\neuroslam_vo.exe"
& $vo data\rgbd_dataset_freiburg1_xyz --out results\orb.txt --map results\orb_map.ply
& $vo data\rgbd_dataset_freiburg1_xyz --features superpoint --depth neural --device dml --out results\rgb_only.txt
build\msvc\apps\Release\neuroslam_bench.exe data\rgbd_dataset_freiburg1_xyz
```

Options: `--features orb|superpoint`, `--depth sensor|neural`, `--device cpu|dml`,
`--depth-height N` (multiple of 14), `--depth-edge R` (skip keypoints whose 3×3 depth window
spans more than R × depth; 0.02 helps SuperPoint with sensor depth), `--frame-to-frame`,
`--models DIR`, `--map FILE.ply|.pcd`.
The camera calibration is chosen from the folder name (`freiburg1/2/3`). Trajectories are written in
TUM format, so TUM's official `evaluate_ate.py` can cross-check them.

## Third-party models and licences

Fetched by `scripts/fetch_deps.ps1`, never committed:

- Depth Anything V2 Small, metric indoor, ONNX export by [fabio-sim/Depth-Anything-ONNX](https://github.com/fabio-sim/Depth-Anything-ONNX), Apache-2.0.
- SuperPoint, ONNX export by [fabio-sim/LightGlue-ONNX](https://github.com/fabio-sim/LightGlue-ONNX). The Magic Leap weights are licensed for **non-commercial research use only**.
- ONNX Runtime (MIT) and DirectML redistributable (Microsoft), from nuget.org.
