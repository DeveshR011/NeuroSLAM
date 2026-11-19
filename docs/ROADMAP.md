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
| 6 | Qt6 Perception Studio | gui | planned |
| 7 | Experiments + ablations report | — | planned |

**Setup for all results below:** TUM RGB-D `freiburg1_xyz` (792 associated
frames; from Phase 4 also `freiburg3_long_office_household`, 2,488 frames
with one large loop), factory calibration, ORB/SuperPoint capped at 1000 features,
ratio test 0.8, PnP-RANSAC 3 px / 200 iterations, one run per configuration.
Hardware: laptop, Intel CPU, NVIDIA RTX 4050 Laptop (6 GB) via DirectML,
ONNX Runtime 1.24.4. Release build. Latency is wall clock per frame.

> **Run-to-run sensitivity.** Small input changes (grayscale conversion path,
> GPU vs CPU float rounding in depth) moved ATE on this sequence by up to
> ~0.7 cm. Differences below ~1 cm between single runs on one sequence are not
> significant. Multi-sequence evaluation is a Phase 7 task.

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
- Only one sequence with a large loop was tested. Multi-sequence numbers are a Phase 7 task.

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

## Phase 6: Qt6 Perception Studio
- Panels: camera feed, depth view, feature matches, 3D map + trajectory (OpenGL), telemetry (FPS, per-stage latency, CPU/GPU/memory).
- Controls: start/pause/stop, dataset vs live, ORB vs SuperPoint, depth model switch, export PLY/PCD, save/load session.

**Exit.** The GUI drives a full fr1 sequence run and shows the same ATE as the CLI.

## Phase 7: Experiments and ablations
Re-run Experiments 1–3 across several TUM sequences (fr1/desk, fr2/xyz,
fr3/office) with identical calibration, association and alignment; add the
ablations (no learned features, no neural depth, no loop closure, no
point-cloud filtering). Output: one results table + latency/accuracy plots.
