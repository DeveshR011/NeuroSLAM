# NeuroSLAM

**Hybrid classical + learned visual SLAM in C++20.** NeuroSLAM tracks a camera and builds a 3D map from RGB-D or
colour-only input. It combines ORB, SuperPoint and DISK features, Depth Anything V2 depth, and a Ceres backend with
bundle adjustment and loop closure. It ships a Qt6 GUI and an evaluation suite that measured every design choice on
four TUM RGB-D sequences.

![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C)
![Windows x64](https://img.shields.io/badge/platform-Windows%20x64-0078D6)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.24-005CED)
![Qt 6](https://img.shields.io/badge/Qt-6-41CD52)
![Tests](https://img.shields.io/badge/tests-87%20GoogleTest-6E6E6E)

![Perception Studio replaying TUM fr3/long_office_household](docs/figures/studio.png)

*Perception Studio replaying TUM fr3/long_office_household. The run uses ORB features, Kinect depth, local bundle
adjustment and loop closure: 2,488 frames, 215 keyframes, 31 loop closures, 2.86 cm ATE. Middle column: camera with
keypoints, depth, and matches against the keyframe. Right: the 3D map with the estimated and ground-truth
trajectories, per-stage latency and pipeline counters.*

## What it does

- **Features:** ORB, SuperPoint or DISK. They are matched with a ratio test, or with LightGlue for SuperPoint.
- **Depth:** the Kinect, or a depth network when there is no depth sensor. The networks are Depth Anything V2-S or -B, in FP32, FP16 or INT8; MiDaS runs for comparison only.
- **Tracking:** keyframe-based PnP-RANSAC. ICP on the depth images can refine its poses or replace it.
- **Backend:** local bundle adjustment, bag-of-words loop closure and pose-graph optimization (Ceres).
- **Inputs:** TUM RGB-D sequences replayed in real time, a webcam, or a video file. Any source can be recorded to video.
- **Runtime:** a threaded pipeline with bounded queues that drops frames at capture, like a live camera, when it falls behind.
- **Perception Studio:** a Qt6 GUI with live camera, depth and match views, a 3D OpenGL map, telemetry, map export and session files.
- **Evaluation:** ATE (SE(3) and Sim(3)), RPE, depth error against the Kinect, map accuracy, per-stage latency and memory.
- **Neural models** run through ONNX Runtime on the CPU or any DirectX 12 GPU (DirectML), or, in a second build, on an NVIDIA GPU (CUDA).

## How it works

```mermaid
flowchart TD
    subgraph SRC["Sources"]
        direction LR
        tum["TUM RGB-D replay<br/>colour + Kinect depth"]
        cam["Webcam<br/>colour only"]
        vid["Video file, MP4 / AVI<br/>colour only"]
    end
    subgraph PER["Perception, ONNX Runtime on the GPU"]
        feat["Keypoints + descriptors<br/>ORB / SuperPoint / DISK"]
        dep["Depth per pixel<br/>Kinect, or Depth Anything V2"]
    end
    subgraph TRK["Tracking, every frame"]
        match["Match against the keyframe<br/>ratio test / LightGlue"]
        pnp["PnP-RANSAC pose<br/>optional ICP refinement"]
        kf{"New keyframe?<br/>moved 10 cm or 10°,<br/>or fewer than 150 inliers"}
    end
    subgraph BE["Backend, every keyframe"]
        ba["Local bundle adjustment<br/>8-keyframe window"]
        loop["Loop closure<br/>bag of words + PnP check"]
        pg["Pose-graph optimization"]
    end
    traj["Trajectory<br/>TUM format"]
    map["Point-cloud map<br/>voxel grid + outlier removal<br/>PLY / PCD"]
    ev["Evaluation<br/>ATE, RPE, depth and map error"]

    SRC --> feat & dep
    feat & dep --> match --> pnp --> kf
    kf -- "no" --> traj
    kf -- "yes" --> ba --> loop --> pg --> traj
    pg --> map
    traj & map --> ev
```

Every frame gets a pose from PnP against the current keyframe. Keyframes go to the backend: bundle adjustment over a
sliding window, then a bag-of-words query for an earlier place. A candidate loop is verified with PnP (at least 50
inliers) and added to a robust pose graph. Finally every frame's pose is re-expressed relative to its corrected
keyframe. Without a depth sensor, the depth network gives each frame metric depth, and accuracy is reported after a
Sim(3) fit because that depth is off in scale.

**Threaded runtime** (`neuroslam_run`, and the studio when frames may drop): one thread per stage, bounded queues in
between. Only the capture queue drops frames, so the source is never slowed down and a slow GPU shows up as dropped
frames, as it would with a live camera.

```mermaid
flowchart LR
    S["Source thread<br/>TUM replay at 30 FPS,<br/>webcam or video"] --> Q1[["capture queue, 2 frames<br/>drops the oldest"]]
    Q1 --> P["Perception thread<br/>features + depth on the GPU"]
    P --> Q2[["queue, 2 frames<br/>blocks"]]
    Q2 --> T["Tracking thread<br/>matching + PnP"]
    T --> Q3[["keyframe queue, 64<br/>never drops"]]
    Q3 --> K["Keyframe thread<br/>BA, loop closure, map"]
```

**Modules** are static libraries with dependencies that point toward `core`. Algorithm modules never spawn threads,
read files or include Qt, so every algorithm is tested on in-memory data.

```mermaid
graph TD
    apps["apps<br/>neuroslam_vo, neuroslam_run,<br/>neuroslam_vocab, neuroslam_bench"]
    studio["apps/studio<br/>Qt6 Perception Studio"]
    runtime["runtime<br/>threads, queues, replay,<br/>webcam, video"]
    backend["backend<br/>loop closure, local BA,<br/>pose graph"]
    odometry["odometry<br/>PnP-RANSAC, ICP,<br/>keyframe tracking"]
    features["features<br/>ORB, SuperPoint, DISK,<br/>ratio test, LightGlue"]
    depth["depth<br/>Depth Anything V2, MiDaS"]
    mapping["mapping<br/>clouds, filters, ICP"]
    inference["inference<br/>ONNX Runtime: CPU,<br/>DirectML or CUDA"]
    eval["eval<br/>ATE, RPE, depth metrics"]
    io["io<br/>TUM reader, calibration,<br/>trajectories"]
    core["core<br/>camera model, poses, frames"]

    apps --> runtime & backend & depth & mapping & eval
    studio --> runtime & backend & mapping & eval
    runtime --> io & odometry
    backend --> odometry
    odometry --> features & mapping
    features --> inference & core
    depth --> inference
    mapping --> core
    eval --> core
    io --> core
```

The design decisions behind each module are recorded as ADRs in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Screenshots and figures

![Perception Studio without a depth sensor on TUM fr1/xyz](docs/figures/studio_rgb_only.png)

*No depth sensor: SuperPoint features with Depth Anything V2-S depth on the GPU, plus bundle adjustment and loop
closure, on TUM fr1/xyz. The run covers 792 frames with 100 keyframes and 36 loop closures, at 1.72 cm ATE after a
Sim(3) fit. The depth panel shows the network's prediction.*

<p align="center">
  <img src="docs/figures/trajectory_fr3_office.png" width="49%" alt="Trajectories on fr3/long_office_household: odometry against BA and loop closure">
  <img src="docs/figures/latency_vs_accuracy.png" width="49%" alt="Processing time per frame against ATE for every configuration">
</p>

*Left: on the 2,488-frame fr3/long_office_household loop, odometry alone drifts to 10.2 cm ATE; bundle adjustment and
loop closure bring it to 1.9 cm (`scripts/plot_trajectory.py`). Right: time per frame against accuracy for every
configuration in the experiments (`scripts/make_report.py`).*

## Results

Measured on four TUM RGB-D sequences on an RTX 4050 Laptop GPU, one sequential run per cell; ATE RMSE in cm. The full
protocol, 160 runs and their caveats are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

**The full system** (BA + loop closure):

| Pipeline | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | Mean | ms / frame |
|---|---|---|---|---|---|---|
| SuperPoint + Kinect depth | 1.13 | 1.69 | 1.60 | 2.11 | **1.63** | 41 |
| ORB + Kinect depth | 1.41 | 2.45 | 1.43 | 3.21 | 2.13 | 21 |
| SuperPoint + network depth (RGB only), Sim(3) | 1.72 | 7.27 | 4.33 | 21.15 | 8.62 | 90 |

The Kinect rows use `--depth-edge 0.02`, which makes no difference once the backend runs.

**Every option measured against the default** (mean ATE over the four sequences; "Change" is the geometric mean over
sequences):

| Option | Pipeline | Default → option | Change | ms / frame |
|---|---|---|---|---|
| No loop closure | Full RGB-D | | **+99%** | |
| Kinect depth instead of the network | Full, colour + depth | 8.62 → 1.33 | **−79%** | |
| LightGlue, 512 keypoints (Phase 8) | SuperPoint odometry | 6.88 → 5.11 | **−25%** | 21 → 39 |
| LightGlue (Phase 8) | Full RGB-D | 1.58 → 1.57 | −1% | 39 → 103 |
| Per-keyframe depth-scale alignment (Phase 9) | Full RGB-only | 8.62 → 9.10 | −5% (fr2/xyz −42%, fr1/desk +68%) | |
| ICP refinement, point-to-plane (Phase 10) | ORB odometry | 6.70 → 7.36 | +21% | 11 → 46 |
| ICP refinement, point-to-plane (Phase 10) | Full RGB-D | 1.63 → 1.89 | +18% | 41 → 74 |
| Depth Anything V2-B instead of V2-S (Phase 10) | Full RGB-only | 8.62 → 6.84 | **−30%** | 90 → 159 |
| DISK instead of SuperPoint (Phase 11) | Odometry | 6.88 → 5.53 | −18% | 21 → 68 |
| DISK instead of SuperPoint (Phase 11) | Full RGB-D | 1.58 → 2.09 | +19% | 39 → 80 |
| CUDA build instead of DirectML (Phase 11) | Full RGB-only | 8.62 → 8.70 | same accuracy | |

**What the measurements say:**
- **Loop closure matters most.** Removing it doubles the RGB-D error (+99%) and raises the RGB-only error by 52%.
- **Learned features pay off in the full system, not in odometry.** SuperPoint beats ORB once the backend runs (1.63 vs 2.13 cm) at twice the time per frame.
- **Without a depth sensor, the depth network is the dominant error.** It reads 1.2–1.6× too far, and its scale wanders 7–16% between keyframes. Kinect depth in the same system cuts the error by 79%. The larger V2-B network is the best colour-only option (−30%), at 1.8× the time and under a non-commercial licence.
- **Better matching helps odometry, not the full system.** LightGlue and DISK both raise the inlier share (to 74–88% and 85–93%, from SuperPoint's 67–78%) and lower odometry error. With the backend running the gain disappears, and DISK accepted one wrong loop.
- **ICP refinement fixes one sequence and hurts the rest.** It fixes SuperPoint's scale problem on fr1/xyz (6.88 → 2.39 cm) but drifts more in rotation elsewhere. ICP alone tracks every frame without features, at about twice ORB's error.
- **GPU inference** (p50 on DirectML; CUDA in brackets):

  | Model | Time |
  |---|---|
  | SuperPoint | 9.6 ms (16.4 ms) |
  | DISK | 58 ms |
  | LightGlue, 1000 keypoints | 42 ms |
  | Depth Anything V2-S | 39 ms (23 ms) |

  FP16 halves SuperPoint's time on DirectML but makes Depth Anything 5–10× slower there; on CUDA, FP16 Depth Anything takes 15 ms.
- **Real time:** ORB + Kinect + backend ran for 5 minutes at 30 FPS with no dropped frames and 11 ms p95 end-to-end latency. The colour-only path tracks about 18 FPS and drops the rest at capture.
- **Video:** an H.264 MP4 recorded from fr1/xyz tracks like the original images (2.50 vs 2.35 cm, Sim(3)).

The defaults stay SuperPoint with the ratio test at 1000 keypoints, V2-S depth, no ICP and no scale alignment, on
DirectML. Every alternative either lost accuracy in the full system or cost much more time; V2-B also has a
non-commercial licence. [docs/ROADMAP.md](docs/ROADMAP.md) records each phase's exit criterion, tables and open
findings.

## Project status

Complete: eleven phases, each ending in measured results. The roadmap opens with a table that maps every item of the
original specification to where it is implemented. Not done:
- EuRoC MAV and KITTI. KITTI was skipped and EuRoC was not downloaded.
- IMU fusion, which needs IMU data such as EuRoC's.
- A depth camera. None was available, so live tests used the laptop camera with network depth.
- LightGlue for DISK.

The code is Windows x64 only (MSVC, DirectML), and all four test sequences are indoor TUM Kinect v1 data.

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

Dependencies are release-only (`x64-windows-release` triplet), so build `Release` or `RelWithDebInfo`, not `Debug`
(ADR-001).

The **Perception Studio** needs Qt 6.5+ (msvc2022_64, with the OpenGL module), for example from the Qt online
installer. Point CMake at it once; without Qt everything else still builds:

```powershell
cmake --preset msvc -DNEUROSLAM_QT_DIR=C:/Qt/6.8.3/msvc2022_64   # or set the QT_DIR environment variable
cmake --build --preset release                                    # windeployqt copies the Qt DLLs
```

**CUDA** instead of DirectML is a second build next to the first (ADR-021). It needs an NVIDIA GPU with a recent
driver, and Python with pip to unpack NVIDIA's CUDA 12 and cuDNN 9 DLLs (about 1.7 GB of downloads, 2.3 GB on disk):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fetch_deps.ps1 -Cuda
cmake --preset msvc-cuda                  # builds into build\msvc-cuda; --device cuda is its default
cmake --build --preset release-cuda
ctest --preset release-cuda
```

**FP16 and INT8** model variants are converted locally, with Python tools kept in their own virtual environment (the
tests and the benchmark skip the variants that are missing):

```powershell
python -m venv --system-site-packages third_party\pytools
third_party\pytools\Scripts\python -m pip install onnx==1.23.2 onnxruntime==1.32.0
third_party\pytools\Scripts\python scripts\convert_models.py   # writes models\*_fp16.onnx and *_int8.onnx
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

**Perception Studio:** pick a sequence or webcam, features, matcher, depth source and backend, then Start.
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

**Experiments** (Phases 7–11): `python scripts/run_experiments.py --rerun`, then `python scripts/make_report.py`
(writes `docs/EXPERIMENTS.md` and `docs/figures/`). The published metrics are committed in `results/phase7/`, so
`make_report.py` also works on its own. `scripts/plot_trajectory.py` draws trajectories against ground truth.

For TUM data the calibration is chosen from the folder name (`freiburg1/2/3`). Live cameras and videos take an
OpenCV calibration file. Trajectories are written in TUM format, so TUM's official `evaluate_ate.py` can cross-check
them.

<details>
<summary><b>All command-line options</b></summary>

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

</details>

<details>
<summary><b>Repository layout</b></summary>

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
                run_experiments.py + make_report.py: the experiment matrix (Phases 7-11) and report;
                plot_trajectory.py: trajectories against ground truth
docs/           ARCHITECTURE.md, ROADMAP.md, EXPERIMENTS.md (multi-sequence results), figures/
```

</details>

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): module boundaries, data flow, conventions and 22 decision records (ADRs).
- [docs/ROADMAP.md](docs/ROADMAP.md): the spec-coverage table, then each phase's goal, exit criterion and measured results.
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): 160 runs on four sequences, findings, ablations and caveats.

## Third-party models, data and licences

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

The screenshots and results use the [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
(Sturm et al., IROS 2012), licensed CC BY 4.0.
