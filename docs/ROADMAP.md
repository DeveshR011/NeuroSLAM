# NeuroSLAM Roadmap

Each phase ends with a **measurable exit criterion**. A phase is done when the
criterion is met and its results are recorded here, not when the code compiles.
Module names refer to [ARCHITECTURE.md](ARCHITECTURE.md).

| Phase | Theme | Modules | Status |
|---|---|---|---|
| 1 | RGB-D visual odometry baseline | core, io, features, odometry, eval | ✅ done |
| 2 | Keyframes + point-cloud mapping | mapping | ✅ done (fr1/xyz only) |
| 3 | Neural perception via ONNX | inference, depth, features (SuperPoint) | ✅ done (see scope notes) |
| 4 | SLAM backend | backend | ✅ done (see scope notes) |
| 5 | Concurrent runtime + live camera | runtime | ✅ done (RGB-D live camera untested) |
| 6 | Qt6 Perception Studio | apps/studio | ✅ done (webcam tested in the GUI in Phase 10) |
| 7 | Experiments + ablations report | scripts, eval | ✅ done (4 sequences, [EXPERIMENTS.md](EXPERIMENTS.md)) |
| 8 | LightGlue matching | features (LightGlue), odometry, backend | ✅ done (odometry −25% with 512 keypoints, full system unchanged; ratio test stays default) |
| 9 | Scale alignment for network depth | odometry, apps | ✅ done (no gain on average: fr2/xyz −42%, fr1/desk +68% in the full system; off by default) |
| 10 | ICP, depth networks, reduced precision | mapping, odometry, depth, apps | ✅ done (ICP +18% in the full system, off by default; ViT-B depth −30% RGB-only; FP16 / INT8 rarely faster) |
| 11 | DISK, CUDA, video input | features, inference, runtime, apps | ✅ done (DISK −18% odometry, +19% full system; CUDA: depth 1.7–2× faster, SuperPoint 1.7× slower; video tracks like the PNGs) |

## Spec coverage
What the original spec asked for, and where it is. "Instead" marks a substitute chosen on purpose; "not done" items are listed with the reason.

| Spec item | Status | Where |
|---|---|---|
| Sensor input: RGB camera, RGB-D camera, recorded video | Webcam, video files (Media Foundation: MP4 / H.264, AVI / MJPEG) and TUM RGB-D sequences replayed in real time; any source can be recorded to video. Instead of an RGB-D camera: the webcam with network depth, tested live in Phase 11. Not done: a depth camera (none available; it needs a vendor SDK) | `io`, `runtime`; Phases 1, 5, 10, 11; ADR-022 |
| Image processing: undistortion, grayscale, image pyramids | Done (ORB's own pyramid) | `core/camera`, `io`, `features` |
| ORB features, Hamming matching, ratio test | Done | `features`; Phase 1 |
| SuperPoint and LightGlue through ONNX Runtime | Done | `features`; Phases 3, 8 |
| DISK | Done: DISK through ONNX Runtime, matched with the ratio test. LightGlue for DISK is not included | `features`; Phase 11 |
| Depth networks: MiDaS, Depth Anything V2, ZoeDepth | MiDaS v2.1 small, Depth Anything V2-S and -B. Instead of ZoeDepth (no ONNX export): Depth Anything V2-B | `depth`; Phases 3, 10; ADR-019 |
| Back-projection to coloured point clouds | Done | `mapping`; Phase 2 |
| Voxel grid, statistical and radius outlier removal | Done | `mapping`; Phases 2, 7, 10 |
| ICP (point-to-point and point-to-plane), KD-tree, RANSAC | Done: ICP on a nanoflann kd-tree; RANSAC in PnP | `mapping`, `odometry`; Phase 10; ADR-020 |
| PCL | Instead: nanoflann and Eigen, with the same operations | ADR-008 |
| Visual odometry: feature-based, PnP-RANSAC | Done, keyframe-based | `odometry`; Phases 1, 2 |
| Essential matrix for monocular VO | Instead: RGB-only mode takes metric scale from the depth network and uses PnP | Phase 3 |
| SLAM backend: pose graph, loop closure, bundle adjustment (g2o or Ceres) | Done with Ceres | `backend`; Phase 4 |
| ONNX Runtime in C++, latency split into preprocess / inference / postprocess | Done | `inference`; Phase 3 |
| Graph optimization, FP16, INT8, DirectML, thread tuning, buffer reuse | Done | `inference`; Phases 3, 10 |
| CUDA execution provider | Done as a second build (preset `msvc-cuda`, `fetch_deps.ps1 -Cuda`); DirectML stays the default | `inference`; Phase 11; ADR-021 |
| Multithreaded pipeline, timestamped bounded queues | Done | `runtime`; Phase 5 |
| Qt6 desktop application with the spec's ten features | Done | `apps/studio`; Phase 6; webcam tested in Phase 10 |
| Stack: C++20, CMake, OpenCV, Eigen, Qt6, OpenGL, Ceres, GoogleTest | Done | – |
| Stack: OpenMP, Tracy / Google Benchmark, nanobind, PyTorch training | Instead: `std::thread`; built-in latency statistics and `neuroslam_bench`; no Python bindings; published pretrained ONNX exports, no training | – |
| Dataset: TUM RGB-D | Four sequences | Phase 7 |
| EuRoC MAV, KITTI | Not done: KITTI was skipped, and EuRoC (about 6 GB for the Vicon Room 1 sequences) was not downloaded | – |
| IMU | Not done: it needs IMU data, such as EuRoC's (not downloaded), or an IMU on the camera | – |
| Metrics: ATE, RPE, depth AbsRel and RMSE, point-cloud accuracy, FPS, p50/p95 latency, memory | Done | `eval`, apps; Phases 7, 10 |
| Experiments 1–5 (features, depth models, CPU vs GPU, classical vs hybrid, ablations) | Done on four sequences | [EXPERIMENTS.md](EXPERIMENTS.md) |

**Setup for all results below:** TUM RGB-D `freiburg1_xyz` (792 associated
frames; from Phase 4 also `freiburg3_long_office_household`, 2,488 frames
with one large loop; Phase 7 adds `freiburg1_desk`, 573 frames, and
`freiburg2_xyz`, 3,615 frames), factory calibration, ORB/SuperPoint capped at 1000 features,
ratio test 0.8, PnP-RANSAC 3 px / 200 iterations, one run per configuration.
Hardware: laptop, Intel CPU, NVIDIA RTX 4050 Laptop (6 GB) via DirectML,
ONNX Runtime 1.24.4. Release build. Latency is wall clock per frame.

> **Run-to-run sensitivity.** Small input changes (grayscale conversion path,
> GPU vs CPU float rounding in depth) moved ATE on this sequence by up to
> ~0.7 cm. Differences below ~1 cm between single runs on one sequence are not
> significant. Phase 7 evaluates four sequences.

---

## Phase 1: RGB-D visual odometry baseline ✅
ORB features, Hamming ratio-test matching, depth back-projection with
distortion handling, PnP-RANSAC, frame-to-frame tracking; ATE/RPE evaluator;
per-stage latency.

**Exit criterion met:** end-to-end run on fr1/xyz with metrics; unit tests green.

| Config | Tracked | ATE RMSE | RPE trans / rot (per s) | ORB + track |
|---|---|---|---|---|
| ORB + Kinect depth, frame-to-frame | 792/792 | 4.86 cm | 4.10 cm / 2.08° | 7.7 + 3.7 ms |

(The first Phase 1 run gave 5.26 cm. The difference comes from Phase 2 deriving
grayscale with `cvtColor` instead of the PNG decoder's conversion; see the note
above.)

## Phase 2: Keyframes and point-cloud mapping ✅
- Keyframe-based tracking: a new keyframe when the camera has moved ≥ 10 cm or
  ≥ 10° from the current one, or tracking dropped below 150 inliers.
  `--frame-to-frame` keeps the Phase 1 behaviour for ablation.
- Coloured world-frame point clouds from keyframes (every 4th pixel, depth ≤ 4 m).
- 1 cm voxel grid + statistical outlier removal (k = 16, 2σ) on nanoflann
  (ADR-008, instead of PCL); PLY (binary) and PCD (ASCII) export.

| Config | Keyframes | ATE RMSE | RPE trans / rot (per s) | Map points raw → voxel → filtered |
|---|---|---|---|---|
| ORB + Kinect, frame-to-frame | 792 | 4.86 cm | 4.10 cm / 2.08° | — |
| **ORB + Kinect, keyframes** | 75 | **3.42 cm** | **3.04 cm / 1.63°** | 1,098,444 → 280,818 → 266,682 |

Keyframe tracking reduced ATE by 30%. Map construction costs 9.4 ms per
keyframe; final filtering of the map takes about 1 s.

**Not done:** the criterion also named fr1/desk, which was not downloaded.
Point-to-plane ICP refinement is deferred to Phase 4 together with PCL.

## Phase 3: Neural perception through ONNX Runtime ✅
- `inference`: ONNX Runtime session wrapper, CPU or DirectML (high-performance
  GPU), pinned input shapes, reused input buffers, preprocess / inference /
  postprocess timing.
- `depth`: Depth Anything V2 Small, **metric indoor** head (Hypersim), ONNX.
- `features`: SuperPoint (ONNX) producing the same `Features` struct as ORB;
  matching switches to L2 automatically.
- `eval`: depth AbsRel / RMSE / δ<1.25 (raw and median-scaled); Sim(3) ATE.
- `neuroslam_bench`: isolated model latency, CPU vs GPU.

### Experiment 1: ORB vs SuperPoint (Kinect depth, keyframes)
| Features | Keyframes | Inliers/frame | ATE SE(3) | ATE Sim(3) (scale) | RPE trans / rot (per s) | Extract + track |
|---|---|---|---|---|---|---|
| ORB | 75 | 359 | **3.42 cm** | 3.42 cm (0.998) | 3.04 cm / 1.63° | 7.4 + 3.8 ms |
| SuperPoint | 68 | 370 | 6.88 cm | 6.25 cm (0.859) | **2.33 cm / 1.34°** | 13.3 + 11.6 ms |

SuperPoint gives better *local* motion (RPE −23% / −18%) but drifts more
globally, with a systematic trajectory scale of 0.86 that ORB does not show.
Experiment 1b traces most of that to keypoints on depth edges. Float L2
matching roughly triples tracking time.

### Experiment 1b: Depth-edge rejection (`--depth-edge R`)
A keyframe keypoint is skipped when its 3×3 depth window has a hole or spans
more than R × its depth. This tests whether keypoints on occlusion edges pick
up the background's depth.

| Features + depth | R | Correspondences/frame | ATE SE(3) | ATE Sim(3) (scale) | RPE trans / rot (per s) |
|---|---|---|---|---|---|
| ORB + Kinect | off | 424 | 3.42 cm | 3.42 cm (0.998) | 3.04 cm / 1.63° |
| ORB + Kinect | 0.01 | 349 | 3.08 cm | 3.08 cm (0.999) | 2.54 cm / 1.40° |
| ORB + Kinect | 0.02 | 386 | 3.93 cm | 3.90 cm (0.976) | 2.30 cm / 1.35° |
| ORB + Kinect | 0.05 | 392 | 3.68 cm | 3.68 cm (1.005) | 2.86 cm / 1.52° |
| SuperPoint + Kinect | off | 526 | 6.88 cm | 6.25 cm (0.859) | 2.33 cm / 1.34° |
| SuperPoint + Kinect | 0.01 | 446 | 4.72 cm | 4.54 cm (0.933) | 2.01 cm / 1.17° |
| **SuperPoint + Kinect** | **0.02** | 478 | **3.11 cm** | **3.07 cm (0.973)** | 2.24 cm / 1.32° |
| SuperPoint + Kinect | 0.05 | 491 | 4.73 cm | 4.66 cm (0.957) | 2.06 cm / 1.23° |
| SuperPoint + Kinect | 0.10 | 505 | 6.07 cm | 5.51 cm (0.875) | 2.27 cm / 1.33° |
| SuperPoint + network 518×392 | off | 653 | 11.11 cm | 3.64 cm (0.635) | 14.50 cm / 1.41° |
| SuperPoint + network 518×392 | 0.02 | 541 | 13.83 cm | 4.75 cm (0.581) | 15.22 cm / 1.83° |

- **Depth-edge keypoints cause most of the SuperPoint bias.** With R ≤ 0.05
  the Sim(3) scale moves from 0.86 to 0.93–0.97 and ATE falls by 31–55%. At
  R = 0.02, SuperPoint reaches 3.11 cm, below ORB's 3.42 cm, after dropping 9%
  of correspondences. Frame time p50 is 35 ms (38 ms without the filter).
- The direction of the bias fits this cause. Background depth is larger than
  the true depth, which inflates the PnP translation: unfiltered, the
  estimated trajectory was 16% too long (scale 0.86 maps it onto ground truth).
- **ORB shows no trend.** Its ATE ranges from 3.08 to 3.93 cm and its scale
  from 0.976 to 1.005, in no order by R. The pipeline is deterministic (a
  repeat run reproduces 3.11 cm exactly), so this spread comes from which
  frames become keyframes. On fr1/xyz, single-run differences below ~0.8 cm
  are not meaningful. That includes the choice of 0.02 over 0.01 or 0.05.
- Both extractors lose a similar share of correspondences to the filter (8%
  for ORB, 7% for SuperPoint at R = 0.05), so SuperPoint does not detect more
  edge keypoints. It is not established why ORB's edge keypoints do no harm.
- **Network depth gets worse with the filter** (Sim(3) 3.64 → 4.75 cm). Its
  dominant error is the global scale (Experiment 2), which the filter cannot
  fix. The upsampled network depth is also likely smooth across object
  boundaries, so the test mostly removes points on slanted surfaces instead.
- The filter stays **off by default** so the earlier tables reproduce. Use
  `--depth-edge 0.02` with SuperPoint and sensor depth.

### Experiment 2: Neural depth (Depth Anything V2-S metric indoor vs Kinect)
| Input | AbsRel raw | δ<1.25 raw | AbsRel median-scaled | δ<1.25 scaled | Median scale | Depth latency (GPU) |
|---|---|---|---|---|---|---|
| 518×392 | 0.497 | 0.050 | **0.061** | **0.943** | 0.667 | 41 ms |
| 686×518 | 0.344 | 0.287 | 0.067 | 0.936 | 0.741 | 112 ms |

The metric head reads TUM depth ~1.35–1.5× too far, so its raw metric claim
does not transfer from Hypersim to the Kinect. Relative structure is good:
after one scale factor, 94% of pixels are within 25%. Higher input resolution
reduces the scale error but not the structural error, at 2.7× the cost.

### RGB-only odometry (network depth replaces the Kinect everywhere)
| Features + depth | ATE SE(3) | ATE Sim(3) (scale) | RPE trans / rot (per s) | Frame time p50 (incl. disk load) |
|---|---|---|---|---|
| ORB + Kinect (reference) | 3.42 cm | 3.42 cm (0.998) | 3.04 cm / 1.63° | 25 ms |
| ORB + network 518×392 | 18.28 cm | 6.70 cm (0.505) | 18.37 cm / 2.49° | 68 ms |
| ORB + network 686×518 | 15.65 cm | 6.32 cm (0.550) | 16.22 cm / 3.10° | 136 ms |
| **SuperPoint + network 518×392** | 11.11 cm | **3.64 cm** (0.635) | 14.50 cm / 1.41° | 77 ms |

With one global scale correction, **SuperPoint + network depth from RGB alone
(3.64 cm) comes within 0.2 cm of ORB with the Kinect (3.42 cm)**. Without that
correction, the depth scale error dominates (11–18 cm). Removing the scale
error, by calibrating the depth head to the camera or using metric depth
priors in the backend, is the most valuable next step for the RGB-only path.

### Experiment 3: CPU vs GPU inference (`neuroslam_bench`, 50 iterations, p50/p95)
| Model | Input | CPU inference | DirectML inference | Speed-up |
|---|---|---|---|---|
| SuperPoint | 640×480 | 266 / 288 ms | 8.7 / 9.9 ms | 30× |
| Depth Anything V2-S | 518×392 | 920 / 1008 ms | 34.1 / 35.6 ms | 27× |
| Depth Anything V2-S | 686×518 | 1380 / 1532 ms | 93.2 / 112.2 ms | 15× |

Two DirectML settings each mattered (ADR-009). Default adapter 0 is the Intel
iGPU on this laptop. With dynamic shapes, depth inference took ~235 ms on the
GPU; pinning the shapes lets DirectML fuse the graph and brings it to 34 ms.
Pre- and post-processing stay under 2 ms (GPU path) / 16 ms (CPU path).

### Scope notes and open findings
- **Not done from the original Phase 3 list:** MiDaS (second depth model),
  LightGlue matching, FP16/INT8 variants. SuperPoint uses ratio-test L2 matching.
- **Mostly explained: SuperPoint scale bias with sensor depth (Sim(3) scale
  0.86).** Experiment 1b traces most of it to keypoints on depth
  discontinuities, where the nearest-pixel depth lookup picks the background.
  A residual scale of 0.93–0.97 remains. Two untested causes could account for
  it: the export returns integer-pixel keypoints with no sub-pixel refinement,
  and the ratio test may admit more near-duplicate matches than LightGlue
  would. Confirm on more sequences (fr1/desk, fr2/xyz) before turning the
  filter on by default.
- **Open: metric depth scale.** See Experiment 2.

---

## Phase 4: SLAM backend ✅
`backend` module, on Ceres 2.2 (ADR-011):
- **Pose graph** over keyframes. It has SE(3) odometry and loop edges with diagonal information (σ = 2 cm, 1°) and a Huber loss on loop edges, solved by sparse Cholesky.
- **Loop closure** uses a bag-of-words vocabulary tree: k = 10, 4 levels, 10,000 words, TF-IDF weighting (ADR-012). `neuroslam_vocab` trains it on fr1/xyz, a different scene from fr3.
  - Candidates are keyframes at least 10 s older whose score is at least 0.3 × the score against the previous keyframe.
  - The best 3 candidates are checked by PnP-RANSAC using the candidate's depth, and a loop needs at least 50 inliers.
  - Each accepted loop triggers a full pose-graph optimization.
- **Local bundle adjustment** over the newest 8 keyframes:
  - Matches between every pair in the window are checked by PnP and chained into tracks.
  - The cost is reprojection error with the full distortion model, plus a virtual-stereo disparity term (bf = 40) where depth is known, under a Huber loss. The oldest keyframe is fixed.
  - The refined relative poses replace the odometry edges inside the window.
- **The tracker is never corrected** (ADR-013). Each frame records the keyframe it was tracked against and its pose relative to that keyframe, and is re-anchored on the corrected keyframe at the end.
- `neuroslam_vo --slam` runs the backend on the tracking thread after each keyframe. `neuroslam_run --slam` runs it on its own thread.

### Experiment 4: Backend ablation (exit criterion)
fr3/long_office_household with Kinect depth:

| Features | Backend | Loops | ATE SE(3) | ATE Sim(3) (scale) | RPE trans / rot (per s) | Backend per keyframe |
|---|---|---|---|---|---|---|
| ORB | none (odometry) | — | 16.96 cm | 16.54 cm (0.982) | 1.56 cm / 0.63° | — |
| ORB | local BA only | — | 9.16 cm | 8.83 cm (0.988) | 1.34 cm / 0.57° | 64 ms |
| ORB | loop closure only | 31 | 6.27 cm | 3.84 cm (1.025) | 1.50 cm / 0.60° | 9 ms |
| **ORB** | **BA + loop closure** | 31 | **2.86 cm** | 2.32 cm (1.008) | 1.29 cm / 0.55° | 74 ms |
| SuperPoint, `--depth-edge 0.02` | none (odometry) | — | 10.93 cm | 10.59 cm (0.987) | 1.54 cm / 0.69° | — |
| **SuperPoint, `--depth-edge 0.02`** | **BA + loop closure** | 31 | **2.11 cm** | 1.75 cm (1.006) | 1.23 cm / 0.55° | 99 ms |

**Exit criterion met.** Loop closure lowers ATE from 16.96 to 2.86 cm with ORB and from 10.93 to 2.11 cm with SuperPoint.

- **Local BA and loop closure fix different errors, and the gains add up.**
  - BA alone removes 46% of the error by making each keyframe-to-keyframe step more accurate.
  - Loop closure alone pulls the end of the loop back onto the start. It leaves a 2.5% scale error (Sim(3) 3.84 cm vs SE(3) 6.27 cm), which the BA-refined steps remove.
- **No false loops.** Every accepted loop's relative pose was compared with ground truth.
  - ORB: median error 1.4 cm / 0.46°, worst 3.8 cm / 1.4°.
  - SuperPoint: worst 4.6 cm. No loop was off by more than 10 cm in either run.
- **fr1/xyz** also has frequent loops, because the camera moves back and forth over one desk. ORB improves from 3.42 to 1.40 cm (29 loops), and SuperPoint from 3.11 to 1.13 cm (26 loops).
- **Cost.** For ORB, the backend takes 74 ms per keyframe: window matching 34 ms, BA 30 ms, loop detection 10 ms, plus 4 ms of pose-graph optimization per loop. A keyframe arrives about every 0.4 s. Run inline, the backend raises the sequential app's p95 frame time to 97 ms; Phase 5 moves it off the tracking thread.

### RGB-only SLAM (SuperPoint + network depth, fr3)
| Run | ATE SE(3) | ATE Sim(3) (scale) | Loops (off by > 10 cm vs GT) |
|---|---|---|---|
| odometry | 88.6 cm | 58.8 cm (0.749) | — |
| BA + loop closure | 86.8 cm | **21.2 cm** (0.709) | 37 (10) |

The backend cuts the scale-aligned error by 64%, but it cannot fix the metric scale. On fr3 the network reads depth about 1.27× too far (median scale 0.788), and every constraint inherits that error. Loop edges are scaled too, so 10 of 37 are off by more than 10 cm, and the worst is off by 7.2° in rotation. The Huber loss keeps them from dominating.

### Scope notes
- **Not done: the depth-scale variable for RGB-only runs.** Every constraint is in network-depth units, so one global scale cannot be observed from them. Estimating it needs an outside metric reference, such as an IMU, a known object size or a few frames of sensor depth.
- **PCL/ICP was not needed.** PnP plus BA on depth-lifted features already reaches 2–3 cm (ADR-008 stands).
- **Missing for long runs: keyframe culling and relocalization.** Memory grows with every keyframe, and a lost tracker does not recover.
- Only one sequence with a large loop was tested here. Phase 7 adds three more: the full SuperPoint system reaches 1.13–2.11 cm on all four.

## Phase 5: Concurrent runtime and live input ✅
- **`runtime` module.**
  - `BoundedQueue` blocks or drops the oldest item when full, and counts drops and peak depth.
  - `runPipeline` runs four threads: capture → perception (network depth + features) → tracking → keyframe (backend + map). The stages are plugged in as functions (ADR-014).
- **Back-pressure.** The capture queue (2 slots, drop-oldest) is the only place a frame can be dropped.
  - Perception hands frames to tracking through a blocking 2-slot queue.
  - Keyframes go through a blocking 64-slot queue and are never dropped.
- **Sources.**
  - `TumReplaySource` replays a dataset on a fixed 30 FPS schedule. Optionally it plays forward and then backward ("pingpong"), so an 83 s sequence can run for 5 minutes with continuous motion.
  - `CameraSource` reads a webcam through Media Foundation.
  - Camera models load from OpenCV calibration files (`io/calibration`).
- **Timer resolution.** `neuroslam_run` asks Windows for 1 ms timer resolution; with the default 15.6 ms ticks, replay pacing would jitter.
- **`neuroslam_run`** reports per-stage latency, end-to-end latency (from capture returning to the pose being available), drops, and peak queue depths. Rates are measured over the stream, not counting source start-up.

### Experiment 5: Sustained 30 FPS (exit criterion)
fr3/long_office_household replayed at 30 FPS with the backend on (BA + loop closure):

| Run | Duration | Captured | Tracked | Dropped | Peak queue depth: capture / perception / keyframe | End-to-end p50 / p95 / max | Peak memory |
|---|---|---|---|---|---|---|---|
| **ORB + Kinect, pingpong** | 300 s | 9,000 (30.00 FPS) | 9,000 | **0%** | 1/2, 1/2, 2/64 | **7.2 / 11.2 / 33.1 ms** | 108 MB |
| SuperPoint + network depth (RGB only), pingpong | 300 s | 9,000 (29.96 FPS) | 5,462 (18.2 FPS) | 39.3% | 2/2, 1/2, 4/64 | 125 / 153 / 343 ms | 1,261 MB |
| same, capture queue of 1 | 60 s | 1,800 | 1,122 (18.7 FPS) | 37.7% | 1/1, 1/2, 1/64 | 87 / 110 / 136 ms | — |

**Exit criterion met for ORB + Kinect.** The run lasted 5 minutes at 30 FPS with no drops, no queue held more than 1 frame, and p95 end-to-end latency was 11 ms.
- Per frame, perception took 5.4 ms and tracking 2.3 ms.
- The backend took 103 ms per keyframe on its own thread: 773 keyframes and 589 loop closures, because the replay keeps revisiting the same office.

**RGB-only does not sustain 30 FPS.**
- The GPU runs depth (≈ 41 ms) and SuperPoint (≈ 10 ms) on every frame, so perception takes 55 ms. About 18 FPS gets tracked, and the rest is dropped at capture, as designed. The queues stay bounded.
- Tracking takes 20 ms instead of ORB's 2.3 ms, because float descriptor matching competes with the backend's window matching for CPU.
- Most of the end-to-end latency is time spent waiting in the capture queue. With one slot instead of two, p50 falls from 125 to 87 ms at the same throughput.
- Memory grows by about 1.2 MB per keyframe, mostly SuperPoint descriptors, because keyframes are never culled.

**Single real-time pass (no pingpong), compared with the sequential app:**

| Run | Dropped | ATE with backend | Sequential app |
|---|---|---|---|
| ORB + Kinect | 0% (0.24% in an earlier identical run) | 2.86 cm | 2.86 cm |
| SuperPoint + network depth, capture queue of 1 | 41.0% | Sim(3) 23.4 cm (0.691) | Sim(3) 21.2 cm |

- **ORB:** with no frame dropped, the threaded pipeline reproduces the sequential trajectory exactly.
  - An earlier identical run dropped 6 consecutive frames (559–564) in one stall of about 200 ms. The stall did not repeat, and that run's ATE was also 2.86 cm.
- **RGB-only:** tracking survives dropping 41% of frames (0 lost), and Sim(3) ATE is only 2.2 cm worse than when every frame is processed.

### Live webcam (30 s)
- **Setup:** the laptop's ACER HD webcam is colour only, so depth came from the network.
  - It ran at 640×480 with approximate, uncalibrated intrinsics (`config/webcam_640x480_approx.yaml`).
  - The pipeline was SuperPoint + network depth + backend with a capture queue of 1.
- **Camera:** it took 5.5 s to deliver its first frame, then delivered 903 frames in 30 s (30 FPS).
- **Throughput:** 565 frames were tracked (about 18.8 FPS), 37% were dropped and none were lost.
- **Latency:** end-to-end p50 77 ms, p95 108 ms. Perception took 52 ms and tracking 7 ms.
- **Caveat:** the camera sat still on the desk (2 keyframes), so this tested the runtime, not tracking accuracy.

### Scope notes
- **No live RGB-D camera.** `CameraSource` reads colour only, and live depth comes from the network. A Kinect or RealSense needs its vendor SDK. No such camera was available.
- **The webcam intrinsics are a guess** (about 67° field of view). Calibrate with a checkerboard for real use.
- **Replay depends on the disk.** Dataset replay decodes PNGs on the capture thread, so a disk stall delays frames. One 5 s run right after a build captured only 22 FPS; repeats ran at 29.9 FPS.

## Phase 6: Qt6 Perception Studio ✅
`apps/studio` builds `neuroslam_studio` (Qt 6.8 Widgets + OpenGL), optional: it is skipped when Qt is not found.
- **Engine.** `Session` has no Qt (ADR-015). It runs one Phase 5 pipeline on a worker thread, and its stages publish the latest frame, keyframe clouds, corrected keyframe poses, loop edges and rolling latencies. The GUI polls that state at 30 Hz.
- **Panels.**
  - Camera with keypoints (PnP inliers in green).
  - Depth as a 0–5 m colormap, from the Kinect or the network.
  - Keyframe | current image with the inlier matches joined.
  - A 3D map (OpenGL 3.3): one GPU buffer per keyframe cloud, drawn with the keyframe's latest corrected pose, so loop closures visibly move whole clouds. The view also shows the corrected trajectory, ground truth, keyframe frustums, loop edges and the live camera. Orbit, pan, zoom and fit.
  - Telemetry: capture and tracked FPS, frames, drops, lost frames, keyframes, loops; mean and p95 latency of capture, perception, tracking, keyframe and end-to-end over the last 300 frames, with a live plot; process CPU and RAM (Win32), GPU utilization (the "GPU Engine" performance counters, as in Task Manager) and video memory (DXGI).
- **Controls.**
  - Start, pause / resume and stop. Pause holds the source, and the replay schedule restarts on resume so missed frames do not arrive in a burst.
  - TUM dataset or webcam (+ calibration file); ORB or SuperPoint; Kinect or network depth; DirectML or CPU; backend off / BA / BA + loops.
  - "Process every frame": the capture queue blocks instead of dropping (evaluation mode), or real-time behaviour with drops. Replay at 30 FPS or as fast as frames load.
  - Export the map as PLY or PCD (1 cm voxel grid, optional outlier removal) with the final keyframe poses. Save and load sessions as JSON (settings, results, trajectory).
- **Scripting.** `--dataset --features --depth --backend --autorun --save-session --export-map --screenshot --quit-when-done` run a configuration without clicks; this is how the results below were produced.
- **Runtime hooks added.** `PipelineConfig::drop_frames` and live `PipelineCounters`, `TumReplaySource::restartPacing()`, and `OdometryParams::record_matches` (inlier pairs for the match view). None of them changes the default behaviour.

### Exit criterion: the GUI reproduces the CLI
fr1/xyz, ORB + Kinect depth, BA + loop closure, "Process every frame", unpaced:

| Run | Odometry ATE | Backend ATE (Sim(3), scale) | RPE (1 s) | Keyframes | Loops |
|---|---|---|---|---|---|
| `neuroslam_vo --slam` (sequential CLI) | 3.42 cm | 1.40 cm (1.36 cm, 1.020) | 2.18 cm / 1.245° | 75 | 29 |
| `neuroslam_studio` | 3.42 cm | 1.40 cm (1.36 cm, 1.020) | 2.18 cm / 1.245° | 75 | 29 |

**Exit criterion met.** Every printed digit matches, because blocking capture
makes the threaded run process the same frames in the same order. The run took
22 s (36 FPS with the GUI drawing); end-to-end latency p50 11.3 ms, p95 16.2 ms.

A second scripted run on fr3/office (ORB + Kinect, BA + loops, unpaced, 40 s) also matched the CLI:
- odometry 16.96 cm, backend 2.86 cm, Sim(3) 2.32 cm (scale 1.008), RPE 1.29 cm / 0.55°, 31 loops;
- 0 drops, end-to-end p50 12.4 ms, p95 19.3 ms;
- the exported map has 1.10 M points after the voxel grid and outlier removal.

![Perception Studio after the fr3/office run: camera with inliers, Kinect depth, keyframe matches, the corrected map with trajectory and ground truth, and telemetry](figures/studio.png)

**Real-time mode, RGB only** (SuperPoint + network depth, BA + loops, replay at 30 FPS, drops allowed):
792 frames captured, 422 tracked, 370 dropped (47%), 0 lost, 95 keyframes, 35
loops. End-to-end p50 148 ms, p95 189 ms. ATE Sim(3) 1.85 cm (scale 0.668),
SE(3) 9.46 cm. Process memory was 0.8 GB working set, video memory 1.1 GB (0.3 GB
for ORB + Kinect).

### Scope notes
- **Webcam input in the GUI was tested in Phase 10** (30 s, see there). It uses the same `CameraSource` as `neuroslam_run`.
- **Pause, resume and stop** are covered by engine tests (`StudioSession.*`) rather than by clicking.
- **The live pose is corrected as the backend works**, but the map clouds come from keyframes only (stride 8 for display, stride 4 for export), as in Phase 2.

## Phase 7: Experiments and ablations ✅
Experiments 1–3 were rerun on four TUM sequences: fr1/xyz, fr1/desk, fr2/xyz and fr3/office. All four use the same calibration source, association and alignment, and the ablations were added. That is 13 configurations × 4 sequences = 52 runs of `neuroslam_vo --metrics`, plus `neuroslam_bench`, all through the protocol of ADR-016.
- `scripts/run_experiments.py` runs the matrix and `scripts/make_report.py` writes the tables and plots.
- **Full results, findings and caveats:** [EXPERIMENTS.md](EXPERIMENTS.md).

**Tooling added.**
- `neuroslam_vo --metrics FILE` writes every result as JSON: ATE (SE(3) and Sim(3)), RPE, per-stage latency, depth error, loop check and map scores.
- `--map-eval` scores the map against a reference built from ground-truth poses and Kinect depth: nearest-neighbour accuracy and completeness at 5 cm, for the raw, voxelized and outlier-filtered maps.
- `nearestDistances()` was added to `mapping`.

### Exit criterion: one results table and latency/accuracy plots
**Met.** [EXPERIMENTS.md](EXPERIMENTS.md) holds the results table (13 configurations × 4 sequences, with time per frame), the per-experiment and ablation tables, and three plots: ATE by configuration, latency vs accuracy, and per-stage latency.

ATE RMSE in cm: SE(3) for Kinect depth, Sim(3) for network depth. "Change" is the geometric mean over sequences.

| System | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | Mean | Change | ms / frame |
|---|---|---|---|---|---|---|---|
| **Full RGB-D**: SuperPoint + Kinect, edge filter, BA + loops | 1.13 | 1.69 | 1.60 | 2.11 | 1.63 | – | 41 |
| − learned features (ORB) | 1.41 | 2.45 | 1.43 | 3.21 | 2.13 | +26% | 21 |
| − loop closure (BA only) | 2.04 | 6.64 | 1.55 | 4.83 | 3.76 | +99% | 37 |
| − backend (odometry) | 3.11 | 8.07 | 1.71 | 10.93 | 5.96 | +193% | 21 |
| − depth-edge filter | 1.21 | 1.68 | 1.50 | 1.92 | 1.58 | −2% | 39 |
| **Full RGB-only**: SuperPoint + network depth, BA + loops (Sim(3)) | 1.72 | 7.27 | 4.33 | 21.15 | 8.62 | – | 90 |
| − learned features (ORB) | 2.35 | 12.20 | 3.39 | 17.02 | 8.74 | +9% | 67 |
| − loop closure (BA only) | 2.57 | 10.44 | 4.24 | 54.07 | 17.83 | +52% | 85 |
| − neural depth (Kinect depth instead) | 1.21 | 1.60 | 0.60 | 1.91 | 1.33 | −79% | 39 |

Point-cloud filtering (RGB-D maps vs the ground-truth reference):
- A 1 cm voxel grid shrinks maps 3–5× at unchanged completeness.
- Outlier removal then cuts points more than 5 cm off by 50–96% and lowers the mean error by about 7%, at a cost of 2–3 points of completeness.
- The filtered maps are 0.86–1.38 cm from the reference on average, with 93–98% completeness.

**Findings** (details in EXPERIMENTS.md):
1. **Loop closure is the largest single contributor** (+99% ATE without it). No RGB-D loop was wrong by more than 4.8 cm or 3°, including on the three sequences the vocabulary was not trained on.
2. **SuperPoint pays off only with the backend.** As odometry it loses to ORB on both fr1 sequences.
3. **The Phase 3 depth-edge filter does not generalize.** It fixed a scale problem specific to fr1/xyz and is neutral or slightly harmful elsewhere.
4. **Network depth dominates the RGB-only error.** It reads 1.2–1.6× too far, and the factor drifts within a sequence.
5. **The fr2/xyz Kinect depth reads about 3.5% too far.** All Kinect configurations have Sim(3) scale 0.96 there.
6. **Time per frame (sequential):** full RGB-D 41 ms (24 FPS), ORB RGB-D 21 ms, and RGB-only 90 ms, of which the depth network takes about 39 ms. DirectML is 25–30× faster than the CPU.

### Scope notes
- **One run per cell.** Single sub-centimetre differences are not significant (see the run-to-run note at the top); the findings rest on large or cross-sequence effects.
- **The map reference uses Kinect depth.** It shares the sensor's noise and the fr2 scale bias, so RGB-D map scores mostly measure pose quality.
- **Timing is sequential** (`neuroslam_vo`), not the threaded runtime. Phases 5 and 6 cover threaded latency.
- **Not covered:** outdoor data, other RGB-D sensors, and the fr2 depth-scale correction (one calibration for all sequences, by protocol).

## Phase 8: LightGlue matching ✅
**Goal:** replace the ratio test with LightGlue, the matcher trained for SuperPoint, in tracking and in the backend, and measure it on the four Phase 7 sequences. Phase 7 found that SuperPoint lost to ORB as odometry on both fr1 sequences, and the ratio test, which ignores keypoint positions, was the obvious suspect.

**Built.**
- A `FeatureMatcher` interface with `RatioTestMatcher` and `LightGlueMatcher`. `RgbdOdometry` and `SlamBackend` take an optional matcher; without one nothing changes (ADR-007, ADR-017).
- LightGlue runs through ONNX Runtime (fabio-sim/LightGlue-ONNX v1.0.0, fetched and hash-checked by `fetch_deps.ps1`). On DirectML it uses a session with both keypoint counts pinned to 1000, and shorter lists are padded. `OnnxModel` now runs multi-input models.
- `--matcher ratio|lightglue` and `--backend-matcher` in `neuroslam_vo` and `neuroslam_run`. The threaded runtime and the studio give the tracking and backend threads their own matcher, since DirectML runs one inference at a time per session.
- In the studio, a matcher selector (SuperPoint only) that is saved in session files.
- `--max-features N` in `neuroslam_vo` and `neuroslam_run` (default 1000). LightGlue's static session is pinned to N.
- In `neuroslam_bench`, LightGlue rows at 1000, 512 and 256 keypoints, and `--only`.
- Ten new experiment configurations (Experiments 1c and 1d): 40 runs that extend `results/phase7/` under the same protocol (ADR-016), plus `bench_lightglue.log`.
- Tests:
  - On a shifted image, LightGlue's matches are 100% correct within 4 px, against 94% for the ratio test.
  - DirectML and the CPU agree, and padding keeps the matches (> 98% shared in both tests).
  - Other models and binary descriptors are rejected.
  - Odometry passes keypoint positions to an injected matcher.
  - 62/62 tests pass.

### Exit criterion: LightGlue against the ratio test on four sequences, in every app
**Met.**
- [EXPERIMENTS.md](EXPERIMENTS.md) Experiment 1c compares the two matchers for odometry and the full system, with Kinect and network depth: ATE, RPE, inliers and time per frame. Experiment 1d repeats the Kinect comparison with 512 keypoints.
- The studio reproduces the CLI on fr1/xyz, processing every frame: 1.18 cm ATE with 30 loops, the same as `neuroslam_vo`.
- `neuroslam_run` at 30 FPS tracked 14 FPS with 0 lost frames and 1.16 cm ATE. Its 29 loops are all within 3.2 cm of ground truth.

ATE RMSE in cm, SuperPoint features. "Change" is the geometric mean over sequences against the ratio test.

| System | Matcher | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | Mean | Change | ms / frame |
|---|---|---|---|---|---|---|---|---|
| Odometry, Kinect (SE(3)) | ratio test | 6.88 | 8.95 | 1.51 | 10.19 | 6.88 | – | 21 |
| | LightGlue | 4.56 | 4.14 | 1.65 | 13.83 | 6.04 | −18% | 55 |
| BA + loops, Kinect (SE(3)) | ratio test | 1.21 | 1.68 | 1.50 | 1.92 | 1.58 | – | 39 |
| | LightGlue in tracking only | 1.12 | 2.01 | 1.54 | 2.52 | 1.80 | +11% | 74 |
| | LightGlue in the backend only | 1.28 | 2.01 | 1.55 | 2.23 | 1.77 | +11% | 89 |
| | LightGlue | 1.18 | 1.65 | 1.51 | 1.96 | 1.57 | −1% | 103 |
| Odometry, network depth (Sim(3)) | ratio test | 3.64 | 13.65 | 3.79 | 58.75 | 19.96 | – | 60 |
| | LightGlue | 3.35 | 13.18 | 3.62 | 58.72 | 19.72 | −4% | 104 |
| BA + loops, network depth (Sim(3)) | ratio test | 1.72 | 7.27 | 4.33 | 21.15 | 8.62 | – | 90 |
| | LightGlue | 1.80 | 7.75 | 3.44 | 21.21 | 8.55 | −3% | 176 |

**Findings** (details in EXPERIMENTS.md, finding 8):
1. **LightGlue gives better matches, not more.** Correspondences per frame stay about the same, but inliers rise 5–18% and the inlier share goes from 67–78% to 74–88%. RPE is equal or lower on all four sequences.
2. **Odometry gains 18%, unevenly.** fr1/desk halves (8.95 → 4.14 cm, now below ORB's 5.00 cm) and fr1/xyz improves (6.88 → 4.56 cm). fr3/office gets worse (10.19 → 13.83 cm) even though its per-second error improves.
3. **The full system does not improve, wherever LightGlue runs.** The result is −1% with LightGlue everywhere, and +11% (within noise) with LightGlue only in tracking or only in the backend. With LightGlue everywhere, verification accepts more loops (fr3/office 28 → 45) and none is wrong.
4. **LightGlue only in the backend is the one setup that accepted wrong RGB-D loops:** 3 on fr3/office, up to 16.3 cm and 4.2° off, among 51 accepted. LightGlue finds more PnP inliers on a loop candidate than the ratio test, so the 50-inlier acceptance threshold, set with the ratio test, is too loose for it. The robust pose graph kept fr3/office at 2.23 cm.
5. **RGB-only gains are within noise** (−3 to −4%); network depth dominates.
6. **The cost is about 40 ms per matched pair at 1000 keypoints.** Tracking goes from 5–10 ms to about 42 ms, and backend window matching from about 90 to about 340 ms per keyframe. The full RGB-D system drops from 26 to 10 FPS (sequential). In every benchmark run, the pinned, padded session was faster than running the exact size. On the CPU a pair took 0.2–1.7 s, depending on the run.

### Follow-up: fewer keypoints (Experiment 1d)
`--max-features 512` halves SuperPoint's keypoints, and LightGlue's static session follows. The cap was chosen with a fr1/xyz odometry sweep (one run per cell):

| Keypoints | LightGlue ATE | Ratio test ATE | LightGlue inference p50 | Keyframes, LightGlue / ratio test |
|---|---|---|---|---|
| 1000 | 4.56 cm | 6.88 cm | 38.8 ms | 63 / 68 |
| 768 | 3.83 cm | 3.73 cm | 32.2 ms | 64 / 76 |
| 512 | 3.20 cm | 5.35 cm | 20.5 ms | 74 / 86 |
| 384 | 4.27 cm | 4.86 cm | 15.2 ms | 104 / 129 |
| 256 | 4.28 cm | 7.77 cm | 10.3 ms | 324 / 531 |

Below 512 the fixed keyframe rule (a new keyframe below 150 inliers) takes over: at 256 keypoints, 324–531 of the 792 frames become keyframes. That is why 512 was run on all four sequences:

| System | Matcher, keypoints | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | Mean | Change | ms / frame |
|---|---|---|---|---|---|---|---|---|
| Odometry, Kinect (SE(3)) | ratio test, 1000 | 6.88 | 8.95 | 1.51 | 10.19 | 6.88 | – | 21 |
| | ratio test, 512 | 5.35 | 6.48 | 1.53 | 10.40 | 5.94 | −13% | 22 |
| | LightGlue, 1000 | 4.56 | 4.14 | 1.65 | 13.83 | 6.04 | −18% | 55 |
| | **LightGlue, 512** | 3.20 | 6.10 | 1.62 | 9.53 | **5.11** | **−25%** | 39 |
| BA + loops, Kinect (SE(3)) | ratio test, 1000 | 1.21 | 1.68 | 1.50 | 1.92 | 1.58 | – | 39 |
| | ratio test, 512 | 1.11 | 1.94 | 1.53 | 2.18 | 1.69 | +5% | 39 |
| | LightGlue, 512 | 1.10 | 1.83 | 1.48 | 2.01 | 1.61 | +1% | 70 |

7. **512 keypoints halve LightGlue's cost.** Inference takes 20–21 instead of 39–40 ms p50 in the runs, and a keyframe's backend work 280–317 instead of 493–561 ms.
8. **LightGlue at 512 keypoints is the best SuperPoint odometry measured:** −25%, at 39 instead of 55 ms per frame. Its mean of 5.11 cm also beats ORB odometry (6.70 cm) and SuperPoint with the edge filter (5.96 cm). The ratio test at 512 improves too (−13%) but saves no time, because SuperPoint inference dominates.
9. **The full system still does not improve** (+1% with LightGlue, +5% with the ratio test). With LightGlue it is now 70 instead of 103 ms per frame, which is still slower than the ratio test at 39 ms.
10. **Decision:** the ratio test with 1000 keypoints stays the default. For SuperPoint odometry without a backend, use `--matcher lightglue --max-features 512`.

### Scope notes
- **One run per cell.** The full-system differences (−1% to +11%) are below the run-to-run noise measured in Phase 1.
- **Loop verification is not retuned for LightGlue.** The 50-inlier threshold comes from the ratio test (finding 4). A stricter threshold for LightGlue was not tried.
- **The keypoint cap also changes the keyframe rate**, since the keyframe rule counts inliers in absolute terms. A rule relative to the cap was not tried.
- **Timing varies between sessions on this laptop** (an i7-13700HX with performance and efficiency cores, and an RTX 4050). Back-to-back benchmark runs gave 34–49 ms for LightGlue at 1000 keypoints on the GPU and 0.2–1.7 s on the CPU; thread placement on the two core types is the likely cause, but this was not proven. The per-run inference times in the metrics files were steadier: 39–40 ms on 2026-11-21, 34.8 ms for a rerun on 2026-11-22.
- **Not tested:** LightGlue's other exports, such as fp16 or other opsets, which would need another download; and a learned matcher for ORB.
- **The threaded runtime shares one GPU** between SuperPoint and two LightGlue sessions. In `neuroslam_run`, perception rose to 70 ms p50, against about 12 ms for SuperPoint alone, and backend window matching to 540 ms p50.

## Phase 9: Scale alignment for network depth ✅
**Goal:** network depth is the largest error left in RGB-only mode (Phase 7, finding 4): the full system reaches 8.62 cm Sim(3) ATE with Depth Anything V2 against 1.33 cm with the Kinect. The network's scale varies within a sequence, and one Sim(3) alignment cannot absorb that. Correct each new keyframe's depth scale against the depth the map already has, with no new model.

**Built.**
- `RgbdOdometry` estimates, for every tracked frame, the scale of its depth against its keyframe: the median, over at least 20 PnP inliers with valid depth, of the depth the keyframe predicts (through the PnP pose) divided by the frame's own depth (`TrackResult::depth_scale_estimate`).
- `OdometryParams::depth_scale_alignment` (A, 0..1, default 0 = off). A new keyframe stores its depth multiplied by the latest estimate^A (`TrackResult::depth_scale`), and the apps give the backend and the map the same rescaled depth (ADR-018). A = 1 chains every keyframe to the first one's scale.
- `--depth-align A` in `neuroslam_vo` and `neuroslam_run`. The studio has a "Scale alignment" box (neural depth only) and a `--depth-align A` option, and saves the value in session files.
- `neuroslam_vo` scores the scale against the Kinect:
  - each keyframe's network-to-Kinect factor, raw and as stored (CV, p10, p90);
  - the autocorrelation of the raw factor across keyframes;
  - the error of the estimates (`keyframe_depth_scale` in the metrics).
- Four configurations (Experiment 2b): odometry and BA + loops, each with A = 0.5 and A = 1. That adds 16 runs, for 108 in `results/phase7/`.
- Tests:
  - A frame whose depth reads 25% too far gets an estimate of 1/1.25, and with alignment off nothing is rescaled.
  - At A = 1, a keyframe whose depth reads 30% too far is brought back to the map's scale, and the poses match ground truth to 1 mm.
  - At A = 0.5, the keyframe is rescaled by the square root of the estimate.
  - 65/65 tests pass.

### Exit criterion: keyframe scale spread and RGB-only ATE on four sequences
**Met, with a negative result.** Details are in [EXPERIMENTS.md](EXPERIMENTS.md), Experiment 2b and finding 9.

Sim(3) ATE RMSE in cm, SuperPoint + network depth. "Change" is the geometric mean over sequences against no alignment.

| System | Alignment A | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | Mean | Change |
|---|---|---|---|---|---|---|---|
| Odometry | off | 3.64 | 13.65 | 3.79 | 58.75 | 19.96 | – |
| | 0.5 | 5.94 | 15.46 | 4.49 | 63.13 | 22.26 | +24% |
| | 1 (chain) | 5.67 | 21.31 | 3.03 | 86.63 | 29.16 | +30% |
| BA + loops | off | 1.72 | 7.27 | 4.33 | 21.15 | 8.62 | – |
| | 0.5 | 1.56 | 7.53 | 4.66 | 21.94 | 8.92 | +1% |
| | 1 (chain) | 1.49 | 12.20 | 2.52 | 20.19 | 9.10 | −5% |

The keyframes' depth scale against the Kinect, from the A = 1 odometry runs:

| | fr1/xyz | fr1/desk | fr2/xyz | fr3/office |
|---|---|---|---|---|
| Keyframes | 88 | 191 | 92 | 295 |
| Network scale, CV | 6.8% | 16.4% | 8.4% | 14.2% |
| Stored scale with A = 1, CV | 4.9% | 23.1% | 1.8% | 15.6% |
| Estimate error per new keyframe (std) | 2.3% | 5.4% | 1.5% | 3.0% |
| Autocorrelation of the network scale, lag 1 / lag 20 | 0.58 / −0.07 | 0.77 / −0.09 | 0.86 / −0.28 | 0.88 / 0.11 |

**Findings**
1. **The premise was wrong: the network's scale does not drift.** It varies by 7–16% between keyframes, but it comes back. Its autocorrelation falls from 0.6–0.9 between neighbouring keyframes to about 0 twenty keyframes apart.
2. **The estimator is unbiased** (mean error within ±0.5%), and its error grows with motion: 1.5% per keyframe on fr2/xyz, 5.4% on fr1/desk.
3. **Chaining (A = 1) accumulates those errors.**
   - On fr2/xyz (92 slow keyframes), the stored scale stays within a CV of 1.8% instead of 8.4%. ATE drops by 20% for odometry and 42% for the full system.
   - On fr1/desk (191 fast keyframes), the scale walks from 0.72 to 0.33. ATE rises by 56% for odometry and 68% for the full system.
4. **A = 0.5 gains nothing:** +24% for odometry, +1% for the full system.
5. **Decision:** alignment stays off by default (`--depth-align 0`). `--depth-align 1` is an option for slow, short sequences.

### Scope notes
- **One run per cell.** Full-system differences below about 1 cm per sequence are within noise.
- **Not tried: a per-keyframe scale in the backend.** A scale variable per keyframe in BA would be constrained by the window's geometry, a prior toward the network's own scale, and loop closures. It does not chain pairwise estimates, so it is the natural next step.
- **Where the diagnostics come from.** The estimate errors and autocorrelations are recorded in the A = 1 odometry metrics files and tabulated in EXPERIMENTS.md, Experiment 2b. Those four runs were repeated to record them, and the repeat reproduced every ATE and keyframe count exactly. The A = 0.5 files do not have them.
- **Timing.** The aligned runs took 80–114 ms per frame, against 60–90 ms for the Phase 7 runs made on another day. The alignment itself adds one median over the inliers per frame. Repeating the A = 1 odometry runs gave identical trajectories at 80 instead of 69 ms per frame, so these timings vary between runs and are not an alignment cost.

## Phase 10: Closing the spec's gaps ✅
**Goal:** finish the items of the original spec that earlier phases left out: ICP (point-to-point and point-to-plane), radius outlier removal, a comparison of depth networks (Depth Anything, MiDaS, ZoeDepth), FP16 and INT8 inference, memory metrics, and the webcam in the studio.

**Built.**
- **ICP** (`mapping`, ADR-020). `IcpTarget` holds a keyframe's cloud, its kd-tree (nanoflann) and its PCA normals. Point-to-point uses the closed-form rigid fit (Umeyama); point-to-plane takes one Gauss-Newton step per iteration. Correspondences are nearest neighbours within a distance gate.
- **ICP in the tracker.**
  - `--icp refine` replaces each PnP pose with ICP of the frame's depth (every 4th pixel, 2 cm voxels) against its keyframe's, and keeps the PnP pose below a fitness of 0.3.
  - `--icp only` skips feature matching and starts ICP from a constant-velocity guess. It makes a keyframe when the fitness falls below 0.6 and is lost below 0.3.
  - `--icp-method plane|point`, in `neuroslam_vo` and `neuroslam_run`.
- **Poses stay on SO(3).** Products of poses drift off SO(3) by rounding, and `Isometry3d::inverse()` assumes they do not. The constant-velocity guess amplified that drift about 4× per frame, and ICP-only tracking failed after about 25 frames on fr1/xyz until the tracker projected its poses back onto SO(3).
- **Radius outlier removal** (`removeRadiusOutliers`), scored by `--map-eval` beside statistical removal.
- **Depth-model registry** (ADR-019).
  - `--depth-model da2-s|da2-b|da2-s-fp16|da2-s-int8` in the apps and the studio. `midas-s` predicts relative depth, so it is in the benchmark only.
  - Depth Anything V2-B metric indoor (389 MB) stands in for ZoeDepth, which has no ONNX export. MiDaS v2.1 small (67 MB) is the relative-depth baseline.
- **FP16 and INT8.** `scripts/convert_models.py` writes FP16 (ONNX Runtime's converter, FP32 inputs and outputs) and INT8 (dynamic quantization) versions of SuperPoint and Depth Anything V2-S. It runs in its own Python environment (`third_party/pytools`).
- **Depth evaluation.** `neuroslam_bench --depth-eval` scores each network against the Kinect three ways: raw, median-scaled, and with a per-frame least-squares scale and shift in inverse depth (`alignInverseDepth`), the protocol for relative models.
- **Memory metrics.** `neuroslam_bench` reports each model's growth of the working set and of video memory (`apps/resource_usage.*`), one process per model.
- **Thread tuning.** `setInferenceThreads` sets ONNX Runtime's CPU threads per operator for new sessions; `--threads N` in `neuroslam_vo`, `neuroslam_run` and `neuroslam_bench` (default 0: ONNX Runtime's choice). Experiment 3c sweeps 1–16 threads.
- **PnP guard.** A refined PnP pose now needs at least the minimum inlier count in front of the camera within 3× the reprojection threshold. Without it, the webcam test below accepted a pose 4×10¹² m away. Eleven committed Phase 7 runs reproduce exactly with the guard.
- **Studio:** `--camera N`, `--calib FILE` and `--duration S` script a webcam run.
- **Experiments:** nine configurations × four sequences (36 runs, 144 in `results/phase7/`), a depth evaluation per sequence, a precision benchmark (`bench_precision.log`) and a thread-count benchmark (`bench_threads.log`). EXPERIMENTS.md has them as Experiments 2c, 3b, 3c and 4 and findings 10–12.
- **Tests:**
  - ICP recovers a known motion with both methods (under 1 mm and 0.05°) and stops unconverged with too few correspondences.
  - Normals face the viewpoint; radius removal drops isolated points.
  - The tracker follows a synthetic room by ICP alone, refines PnP by ICP, keeps its rotations orthonormal over 60 frames, and is lost without depth.
  - The depth registry, every downloaded depth model, FP16 and INT8 against FP32, and the inverse-depth alignment.
  - `countConsistentInliers`, the PnP guard's check: it keeps the inliers of a correct pose and rejects those 12 px off, those behind the camera (which still reproject exactly) and those of a pose 4×10¹² m away.
  - One CPU thread gives the same depth as the default thread pool.
  - 80/80 tests pass.

### Exit criterion: every remaining spec item implemented, tested and measured on four sequences
**Met.** Details are in [EXPERIMENTS.md](EXPERIMENTS.md), Experiments 2c, 3b, 3c and 4 and findings 10–12.

ICP with Kinect depth, ATE SE(3) in cm. "Change" is the geometric mean over sequences against PnP.

| System | Tracking | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | Mean | Change | ms / frame |
|---|---|---|---|---|---|---|---|---|
| ORB odometry | PnP | 3.42 | 5.00 | 1.42 | 16.96 | 6.70 | – | 10.9 |
| | PnP + ICP, point-to-plane | 2.50 | 7.94 | 2.75 | 16.23 | 7.36 | +21% | 45.6 |
| | PnP + ICP, point-to-point | 5.23 | 11.50 | 2.92 | 42.61 | 15.56 | +106% | 73.6 |
| | ICP only, point-to-plane | 15.05 | 18.69 | 3.36 | 17.97 | 13.77 | +153% | 30.9 |
| SuperPoint odometry | PnP | 6.88 | 8.95 | 1.51 | 10.19 | 6.88 | – | 21.1 |
| | PnP + ICP, point-to-plane | 2.39 | 14.97 | 2.75 | 39.63 | 14.94 | +43% | 54.8 |
| Full RGB-D, BA + loops | PnP | 1.13 | 1.69 | 1.60 | 2.11 | 1.63 | – | 41.2 |
| | PnP + ICP, point-to-plane | 1.68 | 2.06 | 1.70 | 2.13 | 1.89 | +18% | 74.0 |

Depth networks against the Kinect (every 10th frame of the four sequences, 749 frames per model), and the RGB-only full system (SuperPoint, BA + loops, Sim(3) ATE):

| Network | AbsRel after per-frame scale + shift | Raw AbsRel | Inference p50 (DirectML) | GPU memory | Full system, mean ATE | ms / frame |
|---|---|---|---|---|---|---|
| Depth Anything V2-S | 0.067 | 0.40 | 34 ms | 408 MB | 8.62 cm | 90 |
| Depth Anything V2-S, FP16 | 0.067 | 0.41 | 168 ms | 259 MB | – | – |
| Depth Anything V2-B | 0.054 | 0.28 | 88 ms | 1,109 MB | 6.84 cm (−30%) | 159 |
| MiDaS v2.1 small (relative) | 0.129 | – | 4 ms | 302 MB | – (no metric scale) | – |

Precision, inference p50 (first fr1/desk frame, 50 calls, one process per model and device):

| Model | CPU: FP32 / FP16 / INT8 | DirectML: FP32 / FP16 / INT8 |
|---|---|---|
| SuperPoint, 640×480 | 103 / 101 / 1161 ms | 8.9 / 4.2 / 19.9 ms |
| Depth Anything V2-S, 518×392 | 207 / 416 / 513 ms | 33.6 / 161 / 37.5 ms |

CPU threads per operator, inference p50 (another session, 20 calls per process):

| Threads | 1 | 2 | 4 | 8 | 16 | Default |
|---|---|---|---|---|---|---|
| SuperPoint | 1105 ms | 550 ms | 165 ms | 124 ms | 100 ms | 103 ms |
| Depth Anything V2-S | 1989 ms | 1028 ms | 656 ms | **416 ms** | 835 ms | 847 ms |

### Webcam in the studio (30 s)
- **Setup:** `neuroslam_studio --camera 0 --calib config\webcam_640x480_approx.yaml --duration 30 --drop-frames --autorun`: ORB + network depth (V2-S on DirectML) + BA + loops, in real time with drops.
- **Throughput:** 785 frames captured (25.6 FPS), 600 processed (19.6 FPS), 185 dropped. End-to-end latency p50 89 ms, p95 124 ms. Process RAM 623 MB, video memory 747 MB.
- **Tracking:** 519 of the 600 frames were lost, with 11 keyframes and no loops. The camera stood still while the scene in front of it moved, and the network's depth was nearly flat. So the run tested the GUI's live path, not tracking.
- **It exposed a PnP failure:** a pose 4×10¹² m away was accepted, which led to the PnP guard above.

**Findings**
1. **ICP refinement is worse on average** (ORB odometry +21%, full system +18%), because rotational drift rises on every sequence. It does fix SuperPoint's fr1/xyz scale problem (6.88 → 2.39 cm). It stays off by default.
2. **ICP alone tracks every frame of all four sequences** without features, at about twice ORB's error.
3. **ViT-B depth cuts the RGB-only full system's error by 30%**, at 1.8× the time per frame and 2.7× the GPU memory, under a non-commercial licence. ViT-S stays the default.
4. **Reduced precision keeps the accuracy but rarely the time.** FP16 halves SuperPoint's GPU time but makes Depth Anything 5× slower; INT8 is slower on both devices. FP32 stays the default.
5. **On this 8 + 8-core hybrid CPU, Depth Anything runs twice as fast with 8 threads as with ONNX Runtime's default** (416 vs 847 ms); SuperPoint is fastest with the default. CPU timings also vary up to 4× between sessions.
6. **Radius outlier removal keeps more of the map** than statistical removal (0.2–0.7 instead of 1.7–3.0 points of completeness lost) but removes fewer stray points (18–32% instead of 48–84% of those more than 5 cm off).

### Scope notes
- **ZoeDepth was not evaluated.** It publishes PyTorch checkpoints only (1.4 GB), so Depth Anything V2-B stands in as the larger metric model.
- **FP16 SuperPoint is benchmarked only.** The apps load the FP32 model.
- **INT8 is dynamic quantization** (INT8 weights, activations quantized at run time). Static quantization with calibration data was not tried. INT8 runs under DirectML too, contrary to an assumption made while planning this phase.
- **Why FP16 Depth Anything is slow on DirectML was not investigated.**
- **The PnP guard is tested on synthetic poses and the TUM reruns** (identical results), not on the webcam again: the camera was not reopened after the fix.
- **One run per cell.** CPU timings differ between sessions on this laptop: the CPU here was 2.5–4× faster than in the Phase 7 benchmark, while GPU times agreed within 4% (EXPERIMENTS.md, Experiment 3b).
- **Not tried:** a joint PnP + ICP cost instead of replacing the PnP pose, ICP in the backend, and colour ICP.

## Phase 11: DISK, CUDA and video input ✅
**Goal:** implement the spec items still open after Phase 10 that this laptop can run: DISK features, the CUDA execution provider and recorded video as an input. There is no depth camera here, so the laptop camera with network depth stands in for a live RGB-D source in one 30 s test.

**Built.**
- **DISK** (`features`). `DiskExtractor` runs `models/disk.onnx` (4.4 MB, pinned by hash in `fetch_deps.ps1`).
  - It takes the colour image as planar RGB in [0, 1] and returns keypoints, scores and 128-d unit descriptors.
  - The 1000 strongest keypoints are kept by the same `strongestKeypoints` as SuperPoint's and matched with the ratio test.
  - `--features disk` works in `neuroslam_vo`, `neuroslam_run`, `neuroslam_vocab`, `neuroslam_bench` and the studio. Its loop-closure vocabulary (`models/vocab_disk.bin`) was trained on fr1/xyz like the others.
- **CUDA** (`inference`, ADR-021).
  - `Device::Cuda` (`--device cuda`) and a second build next to the DirectML one: preset `msvc-cuda`, dependencies from `fetch_deps.ps1 -Cuda`.
  - `gpuDevice()` is the build's GPU and the apps' default device.
  - `neuroslam_bench` measures every device the build has.
- **Video files** (`runtime`, ADR-022).
  - `VideoSource` reads MP4 / H.264 and AVI / Motion JPEG through Media Foundation, paced at the file's rate or unpaced. `openVideoWriter` writes them.
  - `neuroslam_run` gains three options:
    - `--source video:FILE` reads a video file;
    - `--record FILE` saves any source to a video file;
    - `--tum-timing DIR` scores a video recorded from a TUM sequence against that sequence's ground truth.
- **Experiments:** four configurations × four sequences (16 runs, 160 in `results/phase7/`), and a DirectML vs CUDA benchmark (`bench_gpu.log`). EXPERIMENTS.md has them as Experiments 1e and 3d and findings 13–15.
- **Tests:**
  - DISK: bounded, unit-norm descriptors; on an image shifted by a known offset, the ratio test matches 917 of 1000 keypoints, 98.9% of them correctly. DirectML finds the same keypoints as the CPU.
  - CUDA: depth and SuperPoint keypoints match the CPU's. Each build has the CPU and exactly one GPU flavour.
  - Video: every frame of an MP4 and an AVI is read back with the right content, and reading stops after the duration and uses given timestamps.
  - 87 tests in each build. The DirectML build passes all of them except the CUDA test, which skips itself; the CUDA build skips the three DirectML tests.

### Exit criterion: DISK, CUDA and video implemented, tested and measured on the four sequences
**Met.** Details are in [EXPERIMENTS.md](EXPERIMENTS.md), Experiments 1e and 3d and findings 13–15.

DISK against SuperPoint, both with the ratio test and 1000 keypoints (ATE in cm, mean over the four sequences; "Change" is the geometric mean over sequences):

| System | SuperPoint | DISK | Change | ms / frame (SuperPoint → DISK) |
|---|---|---|---|---|
| Odometry, Kinect depth, SE(3) | 6.88 | 5.53 | −18% | 21 → 68 |
| BA + loops, Kinect depth, SE(3) | 1.58 | 2.09 | +19% (all from fr3/office) | 39 → 80 |
| BA + loops, network depth, Sim(3) | 8.62 | 8.92 | +7% | 90 → 164 |

DirectML against CUDA, inference p50 (50 calls on the first fr1/desk frame, one process per model and provider, one session):

| Model | DirectML | CUDA | CUDA / DirectML |
|---|---|---|---|
| SuperPoint, 640×480 | 9.6 ms | 16.4 ms | 1.71× |
| SuperPoint FP16 | 4.4 ms | 12.8 ms | 2.90× |
| DISK, 640×480 | 58.2 ms | 60.0 ms | 1.03× |
| LightGlue, 512 keypoints | 16.4 ms | 17.0 ms | 1.04× |
| Depth Anything V2-S, 518×392 | 38.7 ms | 22.9 ms | 0.59× |
| Depth Anything V2-S FP16 | 378 ms | 14.9 ms | 0.04× |
| Depth Anything V2-B, 518×392 | 98.8 ms | 56.3 ms | 0.57× |

The full RGB-only system (SuperPoint, network depth, BA + loops) on CUDA: mean Sim(3) ATE 8.70 cm against DirectML's 8.62 cm, at 104 against 90 ms per frame, from a different session.

Video, fr1/xyz in `neuroslam_run` (ORB, network depth, BA + loops, unpaced with a 1000-frame capture queue, so nothing dropped):

| Source | Keyframes | Loops | Odometry only, Sim(3) | BA + loops, Sim(3) | BA + loops, SE(3) |
|---|---|---|---|---|---|
| PNG sequence | 111 | 47 | 6.70 cm | 2.35 cm | 12.69 cm |
| H.264 MP4 (30 MB), recorded with `--record` | 110 | 46 | 4.81 cm | 2.50 cm | 12.81 cm |

### Live laptop-camera RGB-D test (30 s)
- **Setup:** `neuroslam_run --source camera:0 --calib config\webcam_640x480_approx.yaml --features superpoint --depth neural --slam --duration 30`. SuperPoint and Depth Anything V2-S ran on DirectML, with BA and loop closure, in real time; frames were dropped at capture when the queue was full.
- **It shared the GPU with a DISK experiment** that was running at the same time, so its latencies are pessimistic.
- **Throughput:**
  - The camera delivered 400 frames (13.2 FPS, against 25.6 FPS in the Phase 10 studio run).
  - 257 frames were tracked (8.5 FPS) and 143 dropped (36%).
  - Perception (SuperPoint + depth) took 121 ms p50 and tracking 6 ms. A keyframe's backend work took 187 ms p50.
  - End-to-end latency was 247 ms p50 and 380 ms p95.
- **Tracking:** 118 of the 257 frames were lost. The run made 13 keyframes and closed 9 loops.
- **Map:** 249,600 points; 106,768 after the 1 cm voxel grid and 103,333 after outlier removal.
- **There is no ground truth, so there is no accuracy number.** The trajectory and map show the room and stay in the ignored `results/webcam/` folder.

**Findings**
1. **DISK gives the cleanest matches.**
   - Its inlier share is 85–93%, against SuperPoint's 67–78%.
   - Its translational RPE is the lowest of the three extractors on every sequence.
   - Odometry improves by 18% over SuperPoint, about as much as ORB's 19%.
2. **DISK does not improve the full system.**
   - With Kinect depth it is +19%, all from fr3/office (3.94 vs 1.92 cm), where it accepted one loop 17.4 cm off. On the other three sequences it is within 0.11 cm of SuperPoint.
   - With network depth it is +7%.
   - It costs 54–71 ms of inference per frame instead of SuperPoint's 12 ms, and 1.16 instead of 0.40 GB of GPU memory.
3. **CUDA speeds up the depth network, but not SuperPoint.**
   - Depth Anything runs 1.7–2× faster on CUDA, and FP16 Depth Anything 25× faster than on DirectML (14.9 vs 378 ms). The FP16 slowdown measured in Phase 10 is therefore specific to DirectML.
   - SuperPoint is 1.7× slower on CUDA.
   - The full system's accuracy is the same on both providers.
4. **Video compression barely moves the full system.**
   - The full system's Sim(3) ATE is 2.50 cm from the MP4 against 2.35 cm from the PNGs.
   - The threaded runtime on the PNGs gives exactly `neuroslam_vo`'s result for the same configuration (2.35 cm).
   - Odometry alone moves more (4.81 vs 6.70 cm). Single runs move about this much from small numerical changes (EXPERIMENTS.md finding 12).
5. **The live test ran end to end without a depth sensor**, with keyframes, loop closures and a filtered map. Tracking was lost on 46% of the tracked frames.

### Scope notes
- **No LightGlue for DISK.** Its ONNX model (45.8 MB) was not downloaded.
- **DISK uses SuperPoint's settings:** 1000 keypoints, the ratio test's threshold and the 50-inlier loop acceptance threshold. Retuning them for DISK, whose matches have more inliers, was not tried.
- **The studio has neither a video source nor the CUDA device** (ADR-021).
- **`--record` was used on a TUM replay only,** not on the webcam.
- **No depth camera.** The live RGB-D test used the laptop camera with network depth; a real depth camera needs its vendor SDK.
- **EuRoC, KITTI and the IMU are not done.**
  - KITTI was skipped.
  - EuRoC (about 6 GB) was not downloaded.
  - IMU fusion needs IMU data, such as EuRoC's.
- **Why SuperPoint is slower on CUDA was not investigated.** The CUDA provider runs with ONNX Runtime's default options.
- **One run per cell.** The CUDA full-system runs come from a different session than the DirectML runs. In that session the CPU-only stages were also slower (tracking 35%, BA 4–11%), so the per-frame times do not compare the providers.
- **The live test is one run.** It had no ground truth and shared the GPU.
