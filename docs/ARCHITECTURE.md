# NeuroSLAM Architecture

NeuroSLAM is a hybrid (classical + learned) visual SLAM system in C++20. This
document fixes the module boundaries, conventions and key decisions. The phased
build-out, exit criteria and measured results live in [ROADMAP.md](ROADMAP.md).

## 1. Shape of the system

A **modular monolith**: one process, one repository, one static library per
module. Modules talk through plain structs and free functions; a virtual
interface is introduced only when runtime polymorphism is actually needed
(see ADR-007).

```mermaid
graph LR
    subgraph Built[Built - Phases 1-3]
        core[core<br/>camera, pose, frame,<br/>timestamps, latency]
        io[io<br/>TUM reader,<br/>trajectory files]
        inference[inference<br/>ONNX Runtime CPU / DirectML]
        features[features<br/>ORB, SuperPoint,<br/>descriptor matching]
        depth[depth<br/>Depth Anything V2]
        odometry[odometry<br/>PnP-RANSAC,<br/>keyframe RGB-D VO]
        mapping[mapping<br/>point clouds, voxel grid,<br/>outlier removal, PLY/PCD]
        eval[eval<br/>ATE, RPE, depth metrics]
        apps[apps<br/>neuroslam_vo, neuroslam_bench]
    end
    subgraph Later[Planned - Phases 4-6]
        backend[backend<br/>pose graph, loop closure]
        runtime[runtime<br/>threads, queues, live camera]
        gui[gui<br/>Qt6 Perception Studio]
    end
    io --> core
    features --> core
    features --> inference
    depth --> inference
    odometry --> features
    mapping --> core
    eval --> core
    apps --> io & odometry & depth & mapping & eval
    backend -.-> odometry
    runtime -.-> odometry & mapping & backend
    gui -.-> runtime
```

**Dependency rule:** arrows point toward `core`. Nothing depends on `apps`,
`gui` or `runtime`. Algorithm modules never include Qt, never spawn threads,
and never read files; `io` and `runtime` own those concerns. This keeps every
algorithm testable with in-memory data.

### Mapping from the spec's seven layers

| Spec layer | Module(s) | Phase |
|---|---|---|
| 1. Sensor input | `io` (datasets), `runtime` (live camera) | 1, 5 |
| 2. Image processing | `io` (decode, depth scaling); undistortion is done on keypoints, not images | 1 |
| 3A. Classical vision | `features` (ORB + Hamming matching) | 1 |
| 3B. Neural vision | `inference`, `depth`, `features` (SuperPoint) | 3 |
| 4. Visual odometry | `odometry` (keyframe-based) | 1, 2 |
| 5. 3D reconstruction | `mapping` | 2 |
| 6. SLAM backend | `backend` | 4 |
| 7. Visualization | `gui` | 6 |
| Evaluation (spec section 13) | `eval`, `apps/neuroslam_bench` | 1, 3 |

## 2. Per-frame data flow (sequential)

```
TUM sequence dir
  └─ io::loadFrame ── rgb↔depth associated (≤20 ms) ──► RgbdFrame {id, t, color, gray, depth_m}
                                                             │
        [--depth neural]  depth::NeuralDepth::predict(color) ─┤ replaces depth_m (sensor depth kept only to score it)
                                                             │
   features: OrbExtractor | SuperPointExtractor (ONNX) ──────┤ Features {keypoints, descriptors}
                                                             ▼
                          odometry::RgbdOdometry::track(frame, features)
                            1. match keyframe→current descriptors (ratio test; Hamming or L2)
                            2. back-project keyframe keypoints with keyframe depth → 3D
                            3. solvePnPRansac(3D_kf, 2D_cur) → T_cur_kf
                            4. T_world_cur = T_world_kf · T_cur_kf⁻¹
                            5. new keyframe if moved ≥ 10 cm / 10° or < 150 inliers
                                                             │
                 keyframe? ── mapping::cloudFromRgbd → accumulate
                                                             ▼
   end of run: voxel grid (1 cm) → statistical outlier removal → PLY/PCD
               trajectory (TUM format) → eval: ATE (SE3 + Sim3), RPE, depth metrics
```

On a tracking failure the keyframe is kept, so the next frame is matched
against the last good keyframe instead of compounding a bad estimate.

## 3. Conventions (binding for all modules)

| Topic | Convention |
|---|---|
| Pose type | `Eigen::Isometry3d` (alias `neuroslam::Pose`) |
| Pose naming | `T_a_b` maps points from frame *b* into frame *a*: `p_a = T_a_b · p_b`. So `T_world_cam` is the camera pose in the world. |
| Composition | `T_a_c = T_a_b · T_b_c`, so subscripts must chain. |
| Camera frame | OpenCV/TUM optical frame: x right, y down, z forward. |
| Units | metres, seconds, radians internally; degrees only when printing. |
| Depth images | `CV_32F`, metres, `0` = invalid. Sensor scaling (TUM: 5000 per metre) happens in `io` only. |
| Timestamps | `double` seconds, as in TUM files. |
| Trajectory files | TUM format: `t tx ty tz qx qy qz qw`, pose = `T_world_cam`. Directly usable with TUM's official `evaluate_ate.py`. |
| Distortion | Images stay raw. Keypoints are undistorted when back-projected (`cv::undistortPoints`); PnP receives raw pixels plus distortion coefficients. Depth is looked up at the raw keypoint pixel because TUM depth is registered to the raw RGB image. |
| Descriptors | `CV_8U` rows = binary (Hamming), `CV_32F` rows = float (L2). The type selects the matching norm. |
| Model I/O | Each ONNX wrapper is built for one image size and pins the model's symbolic dimensions (ADR-009). |

## 4. Architecture Decision Records

### ADR-001: Toolchain is MSVC + vcpkg manifest + CMake presets
- **Context.** Windows 11, VS 2022 Build Tools (MSVC 14.44), Qt 6.8.3 `msvc2022_64`, RTX 4050. MinGW g++ 15 is also installed.
- **Decision.** Build with MSVC. Dependencies come from a vcpkg manifest (`vcpkg.json`) using the `x64-windows-release` triplet. CMake presets select the toolchain.
- **Why.** The installed Qt is an MSVC build, ONNX Runtime ships MSVC binaries, and C++ ABIs cannot be mixed between MinGW and MSVC. A release-only triplet halves dependency build time.
- **Cost.** There is no Debug configuration: Debug would need `/MDd`, which does not match release-only dependencies. Use `RelWithDebInfo` for debugging.

### ADR-002: Modular monolith, one static library per module
- **Decision.** Each module is a static library target (`neuroslam::core`, …). Link dependencies encode the dependency rule in §1.
- **Why.** One developer, one deployable desktop app; module boundaries matter, process boundaries do not. Static libraries make illegal dependencies a link error instead of a code-review comment.

### ADR-003: Eigen for geometry, OpenCV for images and vision primitives
- **Decision.** Poses, points and alignment use Eigen (`Isometry3d`, `Eigen::umeyama`). OpenCV is used for image I/O, ORB, matching, `undistortPoints` and `solvePnPRansac`. Conversions happen at the OpenCV call sites only.
- **Why.** Eigen is what g2o and Ceres speak (Phase 4); OpenCV is the de-facto vision toolbox. One pose type everywhere prevents silent convention mix-ups.

### ADR-004: Track with sensor depth first; neural depth replaces it as data
- **Context.** Monocular two-view geometry recovers translation only up to scale.
- **Decision.** Tracking is 3D–2D PnP against depth-lifted keyframe points. The depth comes from the Kinect or, with `--depth neural`, from Depth Anything V2, which overwrites `RgbdFrame::depth` before tracking and mapping.
- **Why.** Gives a metric, verifiable baseline from day one; the sensor-depth run is the upper bound for neural-depth experiments, and the RGB-only path reuses every downstream module unchanged.

### ADR-005: Sequential pipeline first, concurrency after profiling
- **Decision.** Phases 1–3 run one loop on one thread and record per-stage latency (p50/p95, with preprocess / inference / postprocess split for models). The threaded pipeline is Phase 5.
- **Why.** Dataset playback has no real-time deadline. The measurements now show where threading would pay off: neural depth (~41 ms) dominates the RGB-only frame.

### ADR-006: Evaluation lives in-tree and follows the TUM protocol
- **Decision.** `eval` implements ATE (Horn/Umeyama alignment), RPE (drift per second, Δ = 1 s) with one-to-one timestamp association ≤ 20 ms, and dense depth metrics (AbsRel, RMSE, δ<1.25). These correspond to TUM's `evaluate_ate.py` and `evaluate_rpe.py --fixed_delta --delta 1 --delta_unit s`.
- **Why.** Every experiment needs the same yardstick, run from the same binary, without a Python dependency. Trajectories are also written in TUM format so the official scripts can cross-check.

### ADR-007: Polymorphism by selection, not class hierarchies
- **Decision.** There is still no virtual interface. `RgbdOdometry::track` takes a `Features` struct; the app picks ORB or SuperPoint and wraps the choice in a `std::function`. Neural depth is a data replacement (ADR-004), so the planned `DepthSource` interface turned out to be unnecessary.
- **Why.** Both swaps the spec asks for are satisfied by "caller provides the data". An interface can still be added in Phase 5 if the threaded runtime needs to own extractors.

### ADR-008: In-house point-cloud processing on nanoflann instead of PCL
- **Context.** PCL from vcpkg pulls about 16 Boost libraries plus flann and qhull (45–90 min build) for the three operations Phase 2 needs.
- **Decision.** Voxel grid, PCL-style statistical outlier removal, and PLY/PCD export are implemented in `mapping` (~200 lines) on nanoflann (header-only KD-tree). Output files are PCL-compatible.
- **Why.** Same results at a fraction of the dependency weight. Revisit when ICP / registration is needed (Phase 4); PCL can be added then without changing `PointCloud` users.

### ADR-009: ONNX Runtime from Microsoft's prebuilt DirectML package, with static shapes
- **Context.** vcpkg's `onnxruntime` port builds from source and is CPU-only. The laptop has an Intel iGPU (DirectML adapter 0) and an RTX 4050.
- **Decision.** `scripts/fetch_deps.ps1` downloads `Microsoft.ML.OnnxRuntime.DirectML` 1.24.4 and `Microsoft.AI.DirectML` 1.15.4 (pinned versions; models pinned by SHA-256). The DLLs are copied next to each executable. Sessions request the **high-performance GPU** (`SessionOptionsAppendExecutionProvider_DML2`) and **pin all symbolic input dimensions** (`AddFreeDimensionOverrideByName`).
- **Why.** DirectML runs on any DX12 GPU without the CUDA toolkit. Each of the two session settings was measured: adapter 0 ran depth on the iGPU, and dynamic shapes stop DirectML from fusing the graph. With static shapes, depth inference fell from ~235 ms to 34 ms (p50). The local DLL copy matters too, because Windows 11 ships an older `onnxruntime.dll` in System32.

### ADR-010: Score neural depth and RGB-only trajectories with and without scale alignment
- **Decision.** Depth metrics are reported raw (metric claim) and median-scaled (structure). ATE is reported with rigid SE(3) alignment (TUM default) and Sim(3) alignment, with the recovered scale.
- **Why.** The "metric" indoor model reads TUM ~1.5× too far. Raw numbers expose that; scale-aligned numbers show the trajectory and depth structure are still useful. Reporting only one would mislead in either direction.

## 5. Known limitations
- Odometry only: no loop closure, local bundle adjustment or relocalization yet (Phase 4). A long tracking failure is unrecoverable.
- Camera intrinsics are chosen from the sequence name (`freiburg1/2/3`); other sources need a calibration file (Phase 5).
- Depth Anything V2 metric-indoor overestimates TUM depth by ~1.5× (median scale 0.667 at 518×392), so RGB-only trajectories are too large by a similar factor.
- SuperPoint + sensor depth shows a systematic trajectory scale of 0.86 (Sim(3)) that ORB does not. Most of it comes from keypoints on depth edges. `OdometryParams::depth_edge_threshold` (`--depth-edge`, off by default) removes them: at 0.02 the scale is 0.97 and ATE 3.11 cm. It is validated on fr1/xyz only; see ROADMAP Experiment 1b.
- ONNX Runtime packaging is Windows x64 only (DirectML).
