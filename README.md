# NeuroSLAM

Hybrid classical + learned visual SLAM in C++20.
- **Inputs:** ORB, SuperPoint or DISK features, matched with a ratio test (or LightGlue for SuperPoint); Kinect or neural depth (Depth Anything V2-S or -B, FP32 / FP16 / INT8; MiDaS for comparison).
- **SLAM:** keyframe PnP-RANSAC tracking, optionally refined (or replaced) by point-to-plane or point-to-point ICP on the depth, then a Ceres backend with local bundle adjustment, bag-of-words loop closure and pose-graph optimization.
- **Runtime:** a threaded pipeline with bounded queues, fed by a webcam, a video file or a dataset replayed in real time; any source can be recorded to a video.
- **Perception Studio:** a Qt6 GUI with live camera, depth and match views, a 3D OpenGL map, telemetry, run controls, map export and session files.
- **Output and evaluation:** coloured point-cloud maps, plus in-tree evaluation (ATE, RPE, depth error, per-stage latency).
- **Neural models** run through ONNX Runtime on the CPU or any DirectX 12 GPU (DirectML), or, in a second build, on an NVIDIA GPU (CUDA).

- Design, conventions and decision records: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Phases, exit criteria and **measured results**: [docs/ROADMAP.md](docs/ROADMAP.md), which opens with what the original spec asked for and where each item is
- Multi-sequence experiments and ablations: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)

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

**Full system on four TUM sequences** (ATE RMSE in cm; sequential time per frame)

| Pipeline (BA + loop closure) | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | ms / frame |
|---|---|---|---|---|---|
| SuperPoint + Kinect depth | 1.13 | 1.69 | 1.60 | 2.11 | 41 |
| ORB + Kinect depth | 1.41 | 2.45 | 1.43 | 3.21 | 21 |
| SuperPoint + neural depth (RGB only), Sim(3) | 1.72 | 7.27 | 4.33 | 21.15 | 90 |

The Kinect rows use `--depth-edge 0.02`, which makes no difference once the backend runs.
Removing loop closure roughly doubles the error (+99%); replacing neural depth with Kinect depth cuts RGB-only error by 79%.

**LightGlue instead of the ratio test** (SuperPoint + Kinect depth, mean over the four sequences)

| Pipeline | Ratio test | LightGlue | LightGlue, 512 keypoints |
|---|---|---|---|
| Odometry | 6.88 cm, 21 ms | 6.04 cm (−18%), 55 ms | **5.11 cm (−25%)**, 39 ms |
| BA + loop closure | 1.58 cm, 39 ms | 1.57 cm (−1%), 103 ms | 1.61 cm (+1%), 70 ms |

LightGlue raises the inlier share from 67–78% to 74–88% and halves odometry error on fr1/desk. Once the backend runs, the
gain disappears, and each matched pair costs about 40 ms on the GPU (20 ms at 512 keypoints). The ratio test therefore
stays the default. For SuperPoint odometry without the backend, `--matcher lightglue --max-features 512` is the best option measured.

**Scale alignment for network depth (Phase 9):** chaining each keyframe's depth scale to the map's (`--depth-align 1`)
cuts RGB-only SLAM error on the slow fr2/xyz by 42%, but raises it on the fast fr1/desk by 68%. The network's scale
wanders by 7–16% between keyframes and comes back rather than drifting, so the chain's own errors win out. Alignment is off by default.

**ICP and other depth networks (Phase 10)** (mean ATE over the four sequences, cm)

| Pipeline | Default | Phase 10 option | Change |
|---|---|---|---|
| ORB odometry, Kinect depth | PnP: 6.70 | `--icp refine`: 7.36 | +21% |
| Full RGB-D (SuperPoint, BA + loops) | PnP: 1.63 | `--icp refine`: 1.89 | +18% |
| Full RGB-only, Sim(3) | V2-S depth: 8.62, 90 ms | `--depth-model da2-b`: 6.84, 159 ms | **−30%** |

ICP refinement fixes SuperPoint's fr1/xyz scale problem but drifts more in rotation elsewhere, so it stays off; ICP alone
tracks every frame without features, at about twice ORB's error. FP16 and INT8 models keep the accuracy, but only FP16
SuperPoint is faster (4.2 vs 8.9 ms on the GPU); FP16 Depth Anything is about 5× slower on DirectML.

**DISK, CUDA and video (Phase 11)** (mean ATE over the four sequences, cm)

| Pipeline | Default | Phase 11 option | Change |
|---|---|---|---|
| Odometry, Kinect depth | SuperPoint: 6.88, 21 ms | `--features disk`: 5.53, 68 ms | −18% |
| Full RGB-D (BA + loops) | SuperPoint: 1.58, 39 ms | `--features disk`: 2.09, 80 ms | +19% |
| Full RGB-only, Sim(3) | DirectML build: 8.62 | CUDA build: 8.70 | same accuracy |

DISK has the cleanest matches (85–93% inliers) but accepted one wrong loop on fr3/office, which cost it the full
system. On CUDA, Depth Anything runs 1.7–2× faster than on DirectML and FP16 Depth Anything 25× faster (15 vs 378 ms),
but SuperPoint is 1.7× slower. An H.264 MP4 of fr1/xyz tracks like its PNGs (2.50 vs 2.35 cm, Sim(3)).
Live, the laptop camera with network depth ran SuperPoint + BA + loops for 30 s: 8.5 FPS tracked, 13 keyframes and
9 loops, with 46% of the tracked frames lost (one run, while the GPU was busy with an experiment; no ground truth).

**Threaded runtime:** ORB + Kinect + backend ran for 5 minutes at 30 FPS with 0 dropped frames and 11 ms p95 end-to-end latency. The camera-free path (network depth) tracks about 18 FPS and drops the rest at capture.

Depth Anything V2-S inference takes 34 ms on the GPU and 207–920 ms on the CPU (518×392), depending on the session: the laptop's CPU speed varies between runs.
See the roadmap for the full tables, open findings and caveats.

## Layout

```
src/core        camera model + back-projection, pose types, frames, timestamp association, latency stats
src/io          TUM RGB-D reader, TUM trajectory format
src/inference   ONNX Runtime session wrapper (CPU / DirectML, or CUDA in the msvc-cuda build)
src/features    ORB, SuperPoint and DISK (ONNX), matchers: ratio test (binary or float descriptors), LightGlue (ONNX)
src/depth       depth networks (ONNX): Depth Anything V2-S / -B (FP32, FP16, INT8), MiDaS v2.1 small
src/odometry    PnP-RANSAC pose estimation, keyframe-based RGB-D odometry, ICP refinement or ICP-only tracking
src/mapping     point clouds from RGB-D, voxel grid, statistical and radius outlier removal, ICP
                (point-to-point, point-to-plane), PLY/PCD export
src/eval        ATE (SE3 / Sim3), RPE, depth metrics
src/backend     BoW vocabulary + loop detection, local bundle adjustment, pose graph (Ceres)
src/runtime     threads, bounded queues, paced dataset replay, webcam and video-file sources, video writer
apps/           neuroslam_vo (sequential run + evaluate), neuroslam_run (threaded runtime),
                neuroslam_vocab (train a vocabulary), neuroslam_bench (model latency and memory, CPU vs GPU,
                FP32 / FP16 / INT8; depth-model accuracy with --depth-eval)
apps/studio/    neuroslam_studio: Qt6 Perception Studio (GUI) and its Qt-free run engine
config/         camera calibration files (OpenCV format)
tests/          GoogleTest unit tests; model/dataset tests skip when files are absent
scripts/        fetch_deps.ps1: ONNX Runtime + DirectML + models (pinned versions and hashes); -Cuda for the CUDA build;
                convert_models.py: FP16 and INT8 variants of SuperPoint and Depth Anything V2-S;
                run_experiments.py + make_report.py: the experiment matrix (Phases 7-11) and report
docs/           ARCHITECTURE.md, ROADMAP.md, EXPERIMENTS.md (multi-sequence results), figures/
```

## Build (Windows x64, MSVC)

Prerequisites: Visual Studio 2022 (or Build Tools) with the C++ workload, CMake ≥ 3.25,
[vcpkg](https://github.com/microsoft/vcpkg), and a DirectX 12 GPU for the `dml` device (optional).

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fetch_deps.ps1   # ONNX Runtime, DirectML, models (~610 MB of models)
$env:VCPKG_ROOT = "D:\vcpkg"                                       # wherever vcpkg is cloned
cmake --preset msvc                                                # first run builds OpenCV etc. via vcpkg
cmake --build --preset release
ctest --preset release
```

Dependencies are release-only (`x64-windows-release` triplet), so build `Release` or
`RelWithDebInfo`, not `Debug` (ADR-001).

The FP16 and INT8 model variants are converted locally, with Python tools kept in their own virtual
environment (the tests and the benchmark skip the variants that are missing):

```powershell
python -m venv --system-site-packages third_party\pytools
third_party\pytools\Scripts\python -m pip install onnx==1.23.2 onnxruntime==1.32.0
third_party\pytools\Scripts\python scripts\convert_models.py   # writes models\*_fp16.onnx and *_int8.onnx
```

The Perception Studio needs Qt 6.5+ (msvc2022_64, with the OpenGL module), for example from the
Qt online installer. Point CMake at it once; without Qt everything else still builds:

```powershell
cmake --preset msvc -DNEUROSLAM_QT_DIR=C:/Qt/6.8.3/msvc2022_64   # or set the QT_DIR environment variable
cmake --build --preset release                                    # windeployqt copies the Qt DLLs
```

CUDA instead of DirectML is a second build next to the first (ADR-021). It needs an NVIDIA GPU with a recent
driver, and Python with pip to unpack NVIDIA's CUDA 12 and cuDNN 9 DLLs (about 1.7 GB of downloads, 2.3 GB on disk):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fetch_deps.ps1 -Cuda
cmake --preset msvc-cuda                  # builds into build\msvc-cuda; --device cuda is its default
cmake --build --preset release-cuda
ctest --preset release-cuda
```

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
# A video file (colour only, so network depth), or a TUM sequence recorded to video and scored against its ground truth
& $bin\neuroslam_run.exe --source video:clip.mp4 --calib my_camera.yaml --depth neural --slam
& $bin\neuroslam_run.exe --source tum:data\rgbd_dataset_freiburg1_xyz --no-pacing --capture-queue 1000 --record results\fr1_xyz.mp4
& $bin\neuroslam_run.exe --source video:results\fr1_xyz.mp4 --tum-timing data\rgbd_dataset_freiburg1_xyz --depth neural --slam
& $bin\neuroslam_vo.exe data\rgbd_dataset_freiburg1_xyz --icp refine --out results\icp.txt   # PnP refined by ICP
& $bin\neuroslam_bench.exe data\rgbd_dataset_freiburg1_xyz                                   # latency and memory
& $bin\neuroslam_bench.exe data\rgbd_dataset_freiburg1_xyz --depth-eval results\depth.json   # depth models vs Kinect
```

Perception Studio (GUI): pick a sequence or webcam, features, matcher, depth source and backend, then Start.
"Process every frame" reproduces `neuroslam_vo` exactly; unticked, frames are dropped like a live camera.

```powershell
& build\msvc\apps\studio\Release\neuroslam_studio.exe
# scripted: run, save results, the map and a screenshot, then exit
& build\msvc\apps\studio\Release\neuroslam_studio.exe --dataset data\rgbd_dataset_freiburg1_xyz --backend loops `
    --no-pacing --autorun --save-session results\run.json --export-map results\map.ply --screenshot results\run.png --quit-when-done
# scripted webcam run: 30 s, then exit
& build\msvc\apps\studio\Release\neuroslam_studio.exe --camera 0 --calib config\webcam_640x480_approx.yaml --duration 30 `
    --drop-frames --autorun --save-session results\webcam.json --quit-when-done
```

Multi-sequence experiments (Phases 7–11): `python scripts/run_experiments.py --rerun`, then `python scripts/make_report.py`
(writes `docs/EXPERIMENTS.md` and `docs/figures/`). The published metrics are committed in `results/phase7/`,
so `make_report.py` also works on its own.

`neuroslam_vo` options:
- `--features orb|superpoint|disk`, `--depth sensor|neural`, `--device cpu|dml|cuda` (default: the build's GPU), `--models DIR`.
  DISK needs its own vocabulary for `--slam`: `neuroslam_vocab ... --features disk --out models\vocab_disk.bin`.
- `--threads N`: ONNX Runtime's CPU threads per operator (default 0: one per physical core). Also in `neuroslam_bench`.
  On the development laptop's 8 + 8-core hybrid CPU, `--threads 8` ran Depth Anything V2-S twice as fast as the default.
- `--depth-model NAME`: the depth network for `--depth neural`: `da2-s` (default), `da2-b`, `da2-s-fp16` or `da2-s-int8`.
  Tracking needs metric depth, so the relative MiDaS model (`midas-s`) is only in `neuroslam_bench --depth-eval`.
- `--icp off|refine|only` and `--icp-method plane|point`: refine each PnP pose by ICP of the frame's depth against its
  keyframe's, or track by ICP alone from a constant-velocity guess (Phase 10).
- `--matcher ratio|lightglue`: LightGlue needs SuperPoint features. `--backend-matcher ratio|lightglue`
  picks the backend's matcher separately (default: the same as `--matcher`).
- `--max-features N`: keypoints per frame (default 1000). LightGlue's static session is pinned to N, so its cost
  follows: about 39 ms at 1000 keypoints, 20 ms at 512 and 10 ms at 256.
- `--depth-height N`: depth network input height, a multiple of 14.
- `--depth-edge R`: skip keypoints whose 3×3 depth window spans more than R × depth. 0.02 fixed SuperPoint odometry on fr1/xyz but did not help on other sequences (Phase 7).
- `--depth-align A`: with `--depth neural`, multiply each new keyframe's depth by its scale estimate against the current
  keyframe, raised to A (0..1; default 0 = off). 1 helped on slow fr2/xyz and hurt on fast fr1/desk (Phase 9).
- `--frame-to-frame`: track against the previous frame instead of keyframes.
- `--map FILE.ply|.pcd`: export the keyframe point-cloud map.
- `--slam`: run the backend. Tune it with `--ba-window N` (0 turns BA off), `--no-loops` and `--vocab FILE`.
- `--metrics FILE`: write every result as JSON. `--map-eval`: score the map against a reference built from ground-truth poses and Kinect depth,
  with statistical and with radius outlier removal.

`neuroslam_run` takes the same options, plus:
- `--source tum:DIR|camera:N|video:FILE` and `--calib FILE` (its image size must match the camera or video)
- `--record FILE.mp4|.avi`: also write the source's frames to a video (H.264 or Motion JPEG)
- `--tum-timing DIR`: for a video recorded from TUM sequence DIR, use that sequence's timestamps, calibration and
  ground truth
- `--fps F` (a video's own rate by default), `--duration S`, `--pingpong`, `--no-pacing`
- `--capture-queue N`: 1 gives the lowest latency when perception is slower than the camera.

For TUM data the calibration is chosen from the folder name (`freiburg1/2/3`). Live cameras take an
OpenCV calibration file. Trajectories are written in TUM format, so TUM's official
`evaluate_ate.py` can cross-check them.

## Third-party models and licences

Fetched by `scripts/fetch_deps.ps1`, never committed:

- Depth Anything V2 Small, metric indoor, ONNX export by [fabio-sim/Depth-Anything-ONNX](https://github.com/fabio-sim/Depth-Anything-ONNX), Apache-2.0.
- Depth Anything V2 Base, metric indoor, from the same repository. The Base weights are licensed **CC-BY-NC-4.0 (non-commercial)**.
- MiDaS v2.1 small (`model-small.onnx`) from [isl-org/MiDaS](https://github.com/isl-org/MiDaS) release v2_1, MIT.
- SuperPoint, ONNX export by [fabio-sim/LightGlue-ONNX](https://github.com/fabio-sim/LightGlue-ONNX). The Magic Leap weights are licensed for **non-commercial research use only**.
- LightGlue for SuperPoint (`superpoint_lightglue_fused_cpu.onnx`, release v1.0.0 of the same repository); the LightGlue weights are Apache-2.0.
- DISK (`disk.onnx`, the same release), from [cvlab-epfl/disk](https://github.com/cvlab-epfl/disk), Apache-2.0.
- ONNX Runtime (MIT) and DirectML redistributable (Microsoft), from nuget.org.
- With `-Cuda`: ONNX Runtime's CUDA package (MIT) from nuget.org, and NVIDIA's CUDA runtime, cuBLAS, cuFFT and
  cuDNN from their PyPI wheels, under NVIDIA's licence agreements.

Qt 6 (LGPL-3.0) is linked dynamically and deployed next to the studio by `windeployqt`.

Built by vcpkg: OpenCV (Apache-2.0), Eigen (MPL-2.0), Ceres Solver (Apache-2.0) with glog/gflags
(BSD-3-Clause) and METIS (Apache-2.0), nanoflann (BSD-2-Clause), GoogleTest (BSD-3-Clause).
Loop-closure vocabularies are trained locally with `neuroslam_vocab` and live in `models/` (not committed).
