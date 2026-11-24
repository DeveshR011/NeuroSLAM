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
    subgraph Built[Built - Phases 1-11]
        core[core<br/>camera, pose, frame,<br/>timestamps, latency]
        io[io<br/>TUM reader, calibration files,<br/>trajectory files]
        inference[inference<br/>ONNX Runtime CPU / DirectML<br/>or CUDA build]
        features[features<br/>ORB, SuperPoint, DISK,<br/>ratio test, LightGlue]
        depth[depth<br/>model registry: Depth Anything V2<br/>S / B, FP16, INT8; MiDaS]
        odometry[odometry<br/>PnP-RANSAC, ICP refine / only,<br/>keyframe RGB-D VO]
        mapping[mapping<br/>point clouds, voxel grid,<br/>outlier removal, ICP, PLY/PCD]
        eval[eval<br/>ATE, RPE, depth metrics]
        backend[backend<br/>BoW loop closure, local BA,<br/>pose graph - Ceres]
        runtime[runtime<br/>threads, bounded queues,<br/>replay, webcam, video sources]
        apps[apps<br/>neuroslam_vo, neuroslam_run,<br/>neuroslam_vocab, neuroslam_bench]
        gui[apps/studio<br/>Qt6 Perception Studio]
    end
    io --> core
    features --> core
    features --> inference
    depth --> inference
    odometry --> features & mapping
    mapping --> core
    eval --> core
    backend --> odometry
    runtime --> io & odometry
    apps --> runtime & backend & depth & mapping & eval
    gui --> runtime & backend & mapping & eval
```

**Dependency rule:** arrows point toward `core`. Nothing depends on `apps`,
the studio or `runtime`. Algorithm modules never include Qt, never spawn threads,
and never read files; `io` and `runtime` own those concerns. This keeps every
algorithm testable with in-memory data.

### Mapping from the spec's seven layers

| Spec layer | Module(s) | Phase |
|---|---|---|
| 1. Sensor input | `io` (datasets, calibration files), `runtime` (paced replay, webcam, video files) | 1, 5, 11 |
| 2. Image processing | `io` (decode, depth scaling); undistortion is done on keypoints, not images | 1 |
| 3A. Classical vision | `features` (ORB + Hamming matching) | 1 |
| 3B. Neural vision | `inference`, `depth`, `features` (SuperPoint, DISK, LightGlue) | 3, 8, 11 |
| 4. Visual odometry | `odometry` (keyframe-based PnP; ICP refinement or ICP alone) | 1, 2, 10 |
| 5. 3D reconstruction | `mapping` (clouds, filters, ICP registration) | 2, 10 |
| 6. SLAM backend | `backend` | 4 |
| 7. Visualization | `apps/studio` (Qt6 Perception Studio) | 6 |
| Evaluation (spec section 13) | `eval`, `apps/neuroslam_bench`, `scripts/run_experiments.py` | 1, 3, 7 |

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
                            1. match keyframe→current: ratio test (Hamming or L2), or LightGlue
                               on positions + descriptors (--matcher lightglue, SuperPoint; ADR-017)
                            2. back-project keyframe keypoints with keyframe depth → 3D
                            3. solvePnPRansac(3D_kf, 2D_cur) → T_cur_kf
                            4. T_world_cur = T_world_kf · T_cur_kf⁻¹
                            5. depth scale vs the keyframe: median of predicted / own depth over the inliers
                            6. new keyframe if moved ≥ 10 cm / 10° or < 150 inliers; with --depth-align A
                               it stores depth × estimate^A, also given to the backend and map (ADR-018)
                                                             │
                 keyframe? ── mapping::cloudFromRgbd → accumulate
                                                             ▼
   end of run: voxel grid (1 cm) → statistical outlier removal → PLY/PCD
               trajectory (TUM format) → eval: ATE (SE3 + Sim3), RPE, depth metrics
```

On a tracking failure the keyframe is kept, so the next frame is matched
against the last good keyframe instead of compounding a bad estimate.

With `--slam`, every keyframe also goes to `backend::SlamBackend::addKeyframe`:

```
keyframe (features, depth, reference keyframe id, T_ref_kf)
  1. place it: T_world_kf = T_world_ref (corrected) · T_ref_kf; add odometry edge ref → kf
  2. local BA: match against the other 7 window keyframes (PnP-verified; --backend-matcher), chain into tracks,
     Ceres BA (reprojection + disparity, Huber), oldest fixed; refined steps replace odometry edges
  3. loop closure: BoW query (≥ 10 s older, score ≥ 0.3 × previous keyframe's) → best 3
     → PnP-RANSAC with the candidate's depth (≥ 50 inliers) → robust loop edge → pose graph
end of run: each frame = corrected pose of its reference keyframe · T_ref_cam (ADR-013)
```

## 2b. Concurrent runtime (`neuroslam_run`)

```
source ──► [capture queue: 2, drop oldest] ──► perception ──► [2, blocking] ──► tracking ──► [64, blocking] ──► keyframe
(replay at 30 FPS     ▲ the only place a frame        (network depth,               (odometry)        never drops   (backend + map,
 webcam, video)       │ is dropped; counted            features; GPU)                                              own thread)
```

Each stage is one thread and runs a caller-supplied function (ADR-014). If
tracking falls behind, perception blocks, the capture queue fills, and the
oldest captured frame is dropped. The source is never slowed down. End-to-end latency is
measured from capture returning a frame to its pose being available.

## 2c. Perception Studio (`neuroslam_studio`)

```
                 Session (no Qt; owns models, odometry, backend for one run)
  worker thread ─► runPipeline(capture ─► perception ─► tracking ─► keyframe)
                       │ pause/stop      │ timings       │ frame view    │ keyframe poses, loops,
                       │ (cond. var)     │               │ (images,      │ camera-frame cloud
                       ▼                 ▼               ▼  matches)     ▼
                   ┌────────────── mutex-protected latest state ──────────────┐
                   └──────────────────────────▲───────────────────────────────┘
  GUI thread: QTimer 30 Hz ─ copy ────────────┘
     image panels (camera + keypoints, depth colormap, keyframe|current matches)
     MapView (QOpenGLWidget): one VBO per keyframe cloud, drawn with the keyframe's
       latest corrected pose; trajectory = corrected reference pose · T_ref_cam
     telemetry: pipeline counters, rolling stage latencies, CPU/RAM (Win32), GPU (PDH, DXGI)
```

The stages publish copies of small data and shared, never-written image
buffers; the GUI only reads (ADR-015). "Process every frame" makes the capture
queue block instead of drop, so a GUI run reproduces `neuroslam_vo` exactly.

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
- **Outcome (Phase 5).** `neuroslam_vo` stays sequential and is the reference for accuracy. `neuroslam_run` is the threaded runtime. With no frame dropped, it reproduces the sequential trajectory exactly.

### ADR-006: Evaluation lives in-tree and follows the TUM protocol
- **Decision.** `eval` implements ATE (Horn/Umeyama alignment), RPE (drift per second, Δ = 1 s) with one-to-one timestamp association ≤ 20 ms, and dense depth metrics (AbsRel, RMSE, δ<1.25). These correspond to TUM's `evaluate_ate.py` and `evaluate_rpe.py --fixed_delta --delta 1 --delta_unit s`.
- **Why.** Every experiment needs the same yardstick, run from the same binary, without a Python dependency. Trajectories are also written in TUM format so the official scripts can cross-check.

### ADR-007: Polymorphism by selection, not class hierarchies
- **Decision.** There is still no virtual interface. `RgbdOdometry::track` takes a `Features` struct; the app picks ORB or SuperPoint and wraps the choice in a `std::function`. Neural depth is a data replacement (ADR-004), so the planned `DepthSource` interface turned out to be unnecessary.
- **Why.** Both swaps the spec asks for are satisfied by "caller provides the data". In Phase 5 the runtime did not need to own extractors either: its stages and frame sources are `std::function`s (ADR-014).
- **Outcome (Phase 8).** The first virtual interface is `FeatureMatcher` (ADR-017). A matcher is called from inside odometry and the backend, not before them, so "caller provides the data" does not apply. Both consumers take an optional, non-owning pointer; without one they use the ratio test exactly as before.

### ADR-008: In-house point-cloud processing on nanoflann instead of PCL
- **Context.** PCL from vcpkg pulls about 16 Boost libraries plus flann and qhull (45–90 min build) for the three operations Phase 2 needs.
- **Decision.** Voxel grid, PCL-style statistical outlier removal, and PLY/PCD export are implemented in `mapping` (~200 lines) on nanoflann (header-only KD-tree). Output files are PCL-compatible.
- **Why.** Same results at a fraction of the dependency weight. Revisit when ICP / registration is needed (Phase 4); PCL can be added then without changing `PointCloud` users.
- **Outcome (Phase 10).** ICP (ADR-020) and radius outlier removal were added the same way, in about 250 more lines on nanoflann and Eigen. PCL is still not needed.

### ADR-009: ONNX Runtime from Microsoft's prebuilt DirectML package, with static shapes
- **Context.** vcpkg's `onnxruntime` port builds from source and is CPU-only. The laptop has an Intel iGPU (DirectML adapter 0) and an RTX 4050.
- **Decision.** `scripts/fetch_deps.ps1` downloads `Microsoft.ML.OnnxRuntime.DirectML` 1.24.4 and `Microsoft.AI.DirectML` 1.15.4 (pinned versions; models pinned by SHA-256). The DLLs are copied next to each executable. Sessions request the **high-performance GPU** (`SessionOptionsAppendExecutionProvider_DML2`) and **pin all symbolic input dimensions** (`AddFreeDimensionOverrideByName`).
- **Why.** DirectML runs on any DX12 GPU without the CUDA toolkit. Each of the two session settings was measured: adapter 0 ran depth on the iGPU, and dynamic shapes stop DirectML from fusing the graph. With static shapes, depth inference fell from ~235 ms to 34 ms (p50). The local DLL copy matters too, because Windows 11 ships an older `onnxruntime.dll` in System32.

### ADR-010: Score neural depth and RGB-only trajectories with and without scale alignment
- **Decision.** Depth metrics are reported raw (metric claim) and median-scaled (structure). ATE is reported with rigid SE(3) alignment (TUM default) and Sim(3) alignment, with the recovered scale.
- **Why.** The "metric" indoor model reads TUM ~1.5× too far. Raw numbers expose that; scale-aligned numbers show the trajectory and depth structure are still useful. Reporting only one would mislead in either direction.

### ADR-011: Ceres Solver for the backend
- **Context.** The spec names g2o or Ceres. The backend needs SE(3) pose-graph optimization and bundle adjustment, with the full OpenCV distortion model in the projection.
- **Decision.** Ceres 2.2 from vcpkg with the `eigensparse` feature (Apache-2.0; pulls in glog, gflags and METIS, a one-time 7 min build). Cost functions use automatic differentiation; quaternions live on `EigenQuaternionManifold`. The pose graph uses sparse Cholesky (Eigen); local BA uses dense Schur.
- **Why.** Automatic derivatives make the distortion-aware reprojection error a dozen lines with no hand-written Jacobians. Ceres is maintained, and vcpkg builds it with MSVC without patches. Ceres stays a private dependency of `backend`; nothing else sees its headers.

### ADR-012: In-house vocabulary tree for loop detection
- **Context.** DBoW2/DBoW3 ship ORB-only descriptor classes, and the common ORB vocabulary file comes with ORB-SLAM2 (GPLv3). SuperPoint needs a float vocabulary.
- **Decision.**
  - `backend/bow` implements hierarchical k-means (`cv::kmeans`), TF-IDF weights, L1 scoring and an inverted file (about 250 lines).
  - Binary descriptors are unpacked to 0/1 floats, so one code path clusters ORB (squared L2 distance = Hamming) and SuperPoint.
  - `neuroslam_vocab` trains the vocabulary in about 5 s, on a sequence other than the evaluated ones (fr1/xyz for fr3).
- **Why.** No licence entanglement, one design for both descriptor types, and training is fast enough to regenerate. Geometric verification does the real filtering: on fr3 there were 0 false loops among 31 accepted.

### ADR-013: The backend never corrects the tracker
- **Decision.**
  - The tracker keeps its own keyframe poses.
  - The backend keeps corrected copies and places each new keyframe by chaining the tracker's relative pose onto the corrected reference keyframe.
  - Every frame records `reference_id` and `T_ref_cam`, and its final pose is the corrected reference pose times `T_ref_cam`.
- **Why.** There is no feedback path, so there are no locks between tracking and backend, and no pose jumps inside the tracker. The backend can run inline or on its own thread with the same results. The cost is that the live pose is the odometry pose until the run ends. A GUI (Phase 6) can apply the latest corrections when it draws.

### ADR-014: Runtime of plain threads, bounded queues and function stages
- **Decision.**
  - Four threads (capture, perception, tracking, keyframe) are joined by `BoundedQueue`s.
  - The capture queue drops the oldest frame. All other queues block, so overload turns into counted drops at the one place where dropping is harmless.
  - Stages and sources are `std::function`s, so the runtime depends on no algorithm choice and is unit-tested with fake stages.
  - On Windows, `neuroslam_run` requests 1 ms timer resolution for the replay pacing.
- **Why.** Per-stage profiling (ADR-005) showed one heavy stage (GPU perception) and one occasional heavy stage (the backend, ~0.1 s per keyframe). A linear pipeline with one thread each handles both, with no thread pool or task graph.

### ADR-015: The studio polls a Qt-free session engine
- **Decision.**
  - `apps/studio/Session` owns one run: it builds the models, odometry and backend on a worker thread and runs the Phase 5 `runPipeline` with stages that also publish their results into a mutex-protected state (latest frame view, per-frame records, keyframe poses, keyframe clouds, rolling latencies).
  - The GUI copies that state on a 30 Hz timer (map at 10 Hz). There are no Qt signals across threads.
  - The map view keeps each keyframe's cloud in its camera frame in its own GPU buffer and draws it with the keyframe's latest pose, so a loop closure moves whole clouds without re-uploading points.
  - The runtime gained only small hooks: an optional blocking capture queue (`PipelineConfig::drop_frames`), live counters, `TumReplaySource::restartPacing()` for pause, and `OdometryParams::record_matches` for the match view.
- **Why.** The algorithms stay testable without Qt (ADR-002), and a slow GUI can never stall tracking: the stages hold the lock only to copy a few kilobytes. Polling at display rate also drops intermediate frames for free, which signals per frame would queue. Blocking capture is what lets the exit criterion (same ATE as the CLI) hold exactly rather than approximately.

### ADR-016: Phase 7 protocol
- **Decision.**
  - Every configuration runs once per sequence through the sequential `neuroslam_vo` (one thread, deterministic), driven by `scripts/run_experiments.py`, with metrics written as JSON (`--metrics`).
  - The headline accuracy is ATE RMSE after SE(3) alignment for Kinect depth and after Sim(3) alignment for network depth, whose metric scale is known to be wrong (ADR-010). Both are always recorded.
  - Maps are scored against a reference cloud: the same keyframes placed with ground-truth poses and back-projected with Kinect depth (`--map-eval`). The map is aligned with the trajectory's ATE alignment, not with ICP, so pose error counts.
  - Latency is the sequential per-frame time without disk loading; backend and map work are amortized over all frames.
- **Why.** The sequential app removes scheduling noise from accuracy, and one protocol for every cell makes rows comparable across sequences. Scoring the map against ground-truth geometry turns "point-cloud filtering helps" into numbers (outlier share, completeness) instead of a visual impression.

### ADR-017: LightGlue through a matcher interface, one static session per thread
- **Context.** The ratio test matches descriptors one by one and ignores where keypoints are. SuperPoint + ratio test lost to ORB as odometry on both fr1 sequences (Phase 7). LightGlue (ICCV 2023) is the matcher trained for SuperPoint. It attends over both images' keypoints, positions included, and returns matches with a confidence.
- **Decision.**
  - `features` gains `FeatureMatcher::match(a, b)`, where each side is keypoint positions plus descriptors. `RatioTestMatcher` wraps the old code and `LightGlueMatcher` runs the ONNX model: `superpoint_lightglue_fused_cpu.onnx` from fabio-sim/LightGlue-ONNX v1.0.0, pinned by SHA-256 in `fetch_deps.ps1`. Keypoints are normalized to the longer image side, and the model's own filter keeps matches scoring above 0.1.
  - `RgbdOdometry` and `SlamBackend` take an optional matcher; `--matcher` and `--backend-matcher` choose it. Only SuperPoint is accepted, since the model is trained on its 256-d descriptors.
  - Like every model here (ADR-009), the session pins its symbolic dimensions: both keypoint counts are fixed at 1000, the SuperPoint cap. Shorter lists are padded with keypoints far outside the image (normalized −4) and zero descriptors, and matches to padding are dropped. Lists longer than 1000 fall back to a second, dynamic session.
  - DirectML runs one inference at a time per session, so every thread that matches owns its own `LightGlueMatcher`. `neuroslam_run` and the studio build two, one for tracking and one for the backend.
- **Why.**
  - With dynamic shapes, inference took 60 ms p50 on the RTX 4050, with a long tail (p95 128 ms, max 534 ms) as keypoint counts changed. The pinned session takes 37.5 ms p50 and 42.5 ms p95.
  - Padding is close to transparent: on a 900 × 850 keypoint pair, more than 98% of matches are shared with the unpadded run (unit test). On a real pair it reproduced 743 of the 750 matches.
  - The interface keeps ORB and every earlier configuration on the old code path, unchanged.
- **Cost.** One LightGlue call costs 3–4 SuperPoint inferences, so the tracker's frame budget grows by about 38 ms. In the backend every window pair and loop candidate needs its own call. On the CPU a pair took 0.2–1.7 s, depending on the run.
- **Outcome (Phase 8 experiments).** LightGlue lowers SuperPoint odometry ATE by 18% over the four sequences, but leaves the full system unchanged (−1%) while running at 103 instead of 39 ms per frame. The ratio test therefore stays the default, and LightGlue remains an option.
  - The session follows `--max-features`. With 512 keypoints, LightGlue costs 20 ms, and SuperPoint odometry ATE drops by 25%, the best odometry measured.
  - Used in the backend only, LightGlue accepted 3 wrong loops on fr3/office. The 50-inlier verification threshold was set with the ratio test and has not been retuned for LightGlue.

### ADR-018: Network depth's scale is aligned per keyframe in the tracker, off by default
- **Context.** Depth Anything V2's metric scale is wrong by 1.2–1.6× (ADR-010), and it varies within a sequence. The backend's SE(3) pose graph and the tracker cannot absorb that variation, and RGB-only ATE is about 5× the RGB-D ATE (Phase 7).
- **Decision.**
  - `RgbdOdometry` estimates each tracked frame's depth scale against its keyframe: the median, over the PnP inliers, of the keyframe's predicted depth divided by the frame's own. With `OdometryParams::depth_scale_alignment` A > 0, a new keyframe stores its depth multiplied by estimate^A, and `TrackResult::depth_scale` reports the factor.
  - The tracker owns the correction, so the backend and the map receive depth that is already rescaled: each app multiplies a keyframe's depth by `depth_scale` before `addKeyframe` and the point cloud. The backend's interface is unchanged.
  - A is a fraction rather than a switch, so that each keyframe can be pulled only part of the way toward the map's scale.
- **Why.** The estimate costs one median per frame, and it reuses the PnP inliers that tracking already has. It needs no new model and no change to BA.
- **Outcome (Phase 9 experiments).** The estimate is unbiased, but its error is 1.5–5.4% per keyframe. The network's scale wanders by 7–16% and returns rather than drifting, so chaining keyframes (A = 1) turns the estimate's error into a random walk. That wins only on slow sequences (fr2/xyz full system −42%) and loses on fast ones (fr1/desk +68%). A = 0.5 gains nothing. A stays 0 by default.

### ADR-019: Depth networks through a registry; reduced precision as separate model files
- **Context.** The spec compares depth networks (Depth Anything, MiDaS, ZoeDepth) and FP32 / FP16 / INT8 inference. ZoeDepth publishes PyTorch checkpoints only (1.4 GB), no ONNX export.
- **Decision.**
  - `depthModels()` lists each network once: a name for the command line (`da2-s`, `da2-b`, `midas-s`, ...), its file, whether it predicts metric depth or relative inverse depth, and a fixed input size if the export has one. `NeuralDepth` takes an entry; the apps take `--depth-model NAME`.
  - Depth Anything V2-B (metric indoor, ViT-B) stands in for ZoeDepth as the larger metric model. MiDaS v2.1 small is the relative-depth baseline.
  - Tracking and mapping accept metric models only. A relative model is scored against the Kinect after a per-frame least-squares scale and shift in inverse depth (`alignInverseDepth`), the standard protocol for MiDaS, and every model is also scored that way so that they compare on equal terms.
  - FP16 and INT8 are separate ONNX files written by `scripts/convert_models.py`: FP16 by ONNX Runtime's converter with FP32 inputs and outputs, INT8 by dynamic quantization of the weights. The C++ side treats them as ordinary models.
- **Why.** A registry keeps the model list in one place for the apps, the studio, the benchmark and the tests. Converting offline keeps the converter (Python, `onnx`, `onnxruntime`) out of the build and out of the runtime.
- **Cost.** Each variant is a whole extra model file (FP16 and INT8 Depth Anything V2-S: 50 and 27 MB beside the 99 MB FP32 file).
- **Outcome (Phase 10 experiments).**
  - Both reduced precisions keep the accuracy: against the Kinect, FP16 Depth Anything V2-S matches FP32 to 0.001 AbsRel and INT8 to 0.005.
  - Neither is a general speed-up here. On DirectML, FP16 halves SuperPoint's time (4.2 vs 8.9 ms) but makes Depth Anything V2-S about 5× slower (161 vs 34 ms). INT8 runs on both devices and is slower on both (CPU 513 vs 207 ms for Depth Anything). FP32 stays the default.
  - V2-B lowers the RGB-only full system's error by 30% (8.62 → 6.84 cm) at 1.8× the time per frame and 1.1 GB of GPU memory. V2-S stays the default.
  - MiDaS v2.1 small has about twice V2-S's error after the per-frame fit (AbsRel 0.129 vs 0.067).

### ADR-020: ICP in `mapping`; the odometry may depend on `mapping`
- **Context.** The spec asks for point-to-point and point-to-plane ICP. The tracker is feature-based (PnP), and the depth images carry geometry it does not use.
- **Decision.**
  - `IcpTarget` (in `mapping`) holds a target cloud, its kd-tree and its PCA normals, and aligns any number of source clouds to it. Point-to-point uses the closed-form rigid fit (Umeyama); point-to-plane takes one Gauss-Newton step of the linearized normal-distance cost per iteration. Correspondences are nearest neighbours within a distance gate.
  - `OdometryParams::icp_mode`: `Refine` refines each PnP pose by ICP of the frame's depth against its keyframe's, and keeps the PnP pose if too few points match; `Only` skips feature matching and starts ICP from a constant-velocity guess. Each keyframe builds its target once.
  - So `odometry` links `mapping`. The dependency still points toward `core`, and `mapping` depends on nothing but `core`.
- **Why.** ICP is registration, which is the mapping module's domain. Keeping it there leaves it usable by the backend or the map later, and the tracker only decides when to call it.
- **Outcome (Phase 10 experiments).** Refinement is worse on average: ORB odometry +21%, the full RGB-D system +18% (1.63 → 1.89 cm). Rotational drift rises on every sequence, while ICP matches 93–95% of the points, so its fit statistics do not reveal the error. It fixes SuperPoint's fr1/xyz scale (6.88 → 2.39 cm). ICP alone was never lost, at about twice ORB's error. `--icp` stays off by default.
- **Note.** Products of poses drift off SO(3) by rounding, and `Isometry3d::inverse()` transposes the rotation as if they did not. The constant-velocity guess multiplies a pose by an inverse and a pose every frame, which roughly quadrupled that drift per frame until ICP-only tracking failed after about 25 frames on fr1/xyz. The tracker now projects those poses back onto SO(3), and a 60-frame test checks it.

### ADR-021: CUDA as a second build of ONNX Runtime; DirectML stays the default
- **Context.** The spec lists the CUDA execution provider. Microsoft ships ONNX Runtime with DirectML and with CUDA as separate packages, each with its own `onnxruntime.dll`, so one process can hold only one of them. The CUDA provider also needs NVIDIA's CUDA 12 runtime, cuBLAS, cuFFT and cuDNN 9 DLLs, 2.1 GB installed.
- **Decision.**
  - The CMake cache variable `NEUROSLAM_ORT` picks the package: `directml` (default) or `cuda`. The preset `msvc-cuda` builds the CUDA flavour into `build/msvc-cuda` from the same sources and vcpkg packages.
  - `Device::Cuda` (`--device cuda`) exists in both builds. A session on a device the build lacks throws `Ort::Exception`, like a GPU that is missing at run time, so device-specific tests skip themselves. `gpuDevice()` is the build's GPU and the apps' default device.
  - `fetch_deps.ps1 -Cuda` installs NVIDIA's DLLs from their PyPI wheels into `third_party/cuda-wheels` (pip only unpacks them; nothing runs Python later). Before the first CUDA session, `onnx_model.cpp` puts their four `bin` directories in front of the process's `PATH`, instead of copying 2 GB next to every executable.
  - The CUDA provider runs with ONNX Runtime's defaults (GPU 0, exhaustive cuDNN convolution search, its memory arena).
- **Why.** DirectML runs on any DirectX 12 GPU and needs 200 MB of downloads; CUDA runs on NVIDIA GPUs only and needs about 1.7 GB. A build option keeps one code path for both.
- **Cost.** A second build directory and 2.3 GB of dependencies. The studio's device list offers CPU and DirectML only, so the studio is not part of the CUDA flavour.
- **Outcome (Phase 11).**
  - On the RTX 4050 Laptop, CUDA runs Depth Anything 1.7–2× faster than DirectML (V2-S 22.9 vs 38.7 ms p50).
  - It runs FP16 Depth Anything in 14.9 ms, where DirectML takes 378 ms.
  - SuperPoint is 1.7× slower on CUDA (16.4 vs 9.6 ms); DISK and LightGlue take about the same.
  - The full RGB-only system tracks with the same accuracy on both (mean Sim(3) ATE 8.70 vs 8.62 cm).
  - DirectML stays the default, because it runs on any DirectX 12 GPU.

### ADR-022: Video files through Media Foundation; recording for replays
- **Context.** The spec lists recorded video as an input. The vcpkg OpenCV build has no FFmpeg (`msmf` only), so OpenCV reads video files through Windows Media Foundation.
- **Decision.**
  - `VideoSource` reads a file like `CameraSource` reads the webcam: colour frames only, so tracking needs `--depth neural`. Frames are paced at the file's rate (or `--fps`), or unpaced with `--no-pacing`. Timestamps are frame / rate, or given.
  - `openVideoWriter` writes H.264 MP4 through Media Foundation or Motion JPEG AVI through OpenCV's own encoder. `neuroslam_run --record FILE` writes every captured frame, before the capture queue can drop it.
  - `--tum-timing DIR` gives a video recorded from TUM sequence DIR that sequence's timestamps, calibration and ground truth, so the video path is scored like the dataset.
- **Why.** Media Foundation is already in the build for the webcam, and H.264 MP4 is what phones and cameras record. Recording a source makes a live session replayable.
- **Cost.** Only the formats Media Foundation reads (on Windows 11: MP4 / H.264, AVI / MJPEG and others; HEVC needs a Store extension). Media Foundation decodes OpenCV's Motion JPEG 8–14 grey levels off, which a unit test documents.
- **Outcome (Phase 11).** fr1/xyz recorded to a 30 MB H.264 MP4 tracks like the PNG sequence. With ORB, network depth and BA + loops in `neuroslam_run`, Sim(3) ATE is 2.50 cm from the video and 2.35 cm from the PNGs (SE(3): 12.81 and 12.69 cm, since network depth is off in scale).

## 5. Known limitations
- No relocalization and no keyframe culling. A long tracking failure is unrecoverable, and memory grows with keyframes: about 0.1 MB each for ORB and 1.2 MB each for SuperPoint.
- Camera intrinsics come from the TUM sequence name (`freiburg1/2/3`) or from an OpenCV calibration file (`--calib`). The bundled webcam file is an uncalibrated guess.
- Live and video input are colour only (webcam or video file + network depth). RGB-D cameras need their vendor SDK.
- Depth Anything V2 metric-indoor overestimates TUM depth by 1.2–1.6×: median per-frame scale 0.63–0.85 across four sequences at 518×392. RGB-only trajectories are too large by a similar factor, and the factor varies by 7–16% between keyframes without drifting. Aligning each keyframe's scale to the previous keyframe's (`--depth-align`, Phase 9) did not help on average. The backend cannot remove a global scale error (ROADMAP Phase 4), and RGB-only ATE is about 5× the RGB-D ATE (Phase 7). The larger V2-B model (`--depth-model da2-b`, Phase 10) reads 1.18–1.34× too far and lowers RGB-only ATE by 30%, at 1.8× the time.
- SuperPoint + sensor depth odometry shows a trajectory scale of 0.86 (Sim(3)) on fr1/xyz, mostly from keypoints on depth edges. `--depth-edge 0.02` (`OdometryParams::depth_edge_threshold`, off by default) fixes that sequence (6.88 → 3.11 cm). Phase 7 showed that it does not generalize: it is neutral or slightly harmful on the other three sequences and makes no difference with the backend. ICP refinement (`--icp refine`, Phase 10) also fixes fr1/xyz (2.39 cm) but makes the other sequences worse.
- ICP refinement and ICP-only tracking trust the Kinect depth more than the keypoints and drift more in rotation (Phase 10). They are options, off by default.
- PnP rejects a refined pose without enough inliers in front of the camera (Phase 10). The guard was added after a webcam run accepted a pose 4×10¹² m away, and `countConsistentInliers` is unit-tested on synthetic poses; the camera was not reopened after the fix.
- One depth factor (5000) is used for every TUM sequence. On fr2/xyz every Kinect-depth run has a Sim(3) scale of about 0.96, so that sensor appears to read about 3.5% too far; it is not corrected.
- The loop-closure vocabularies are trained on fr1/xyz. They worked without wrong loops on three unseen TUM sequences, but no other environment has been tested.
- ONNX Runtime packaging is Windows x64 only: DirectML, or CUDA as a second build (ADR-021).
- Two thresholds count inliers in absolute terms and were set for the ratio test with 1000 keypoints: a new keyframe below 150 inliers, and a loop accepted at 50 or more. Fewer keypoints make more keyframes (324 of 792 frames at 256 keypoints), and LightGlue in the backend only accepted 3 wrong loops on fr3/office (ROADMAP Phase 8).
