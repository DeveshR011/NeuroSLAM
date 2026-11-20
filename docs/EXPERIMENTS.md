# NeuroSLAM Experiments

Phase 7 reruns Experiments 1–3 from the roadmap on four TUM RGB-D sequences and adds the
ablations. There are 13 configurations × 4 sequences = 52 runs, plus a CPU vs GPU model benchmark.
Everything below the generated marker is produced by `scripts/make_report.py` from the JSON files
that `scripts/run_experiments.py` writes. Those files and the benchmark log are committed in
`results/phase7/`, so the report can be rebuilt without the datasets. The protocol is ADR-016 in
[ARCHITECTURE.md](ARCHITECTURE.md).

**Setup.**
- Sequences: fr1/xyz, fr1/desk, fr2/xyz and fr3/long_office_household ("fr3/office").
- Calibration: TUM factory calibration, picked from the folder name. Depth factor 5000 for every sequence.
- Timestamps associated within 20 ms; ORB/SuperPoint capped at 1000 features.
- Loop-closure vocabularies trained on fr1/xyz, so the other three sequences are unseen by them.
- Hardware: RTX 4050 Laptop through DirectML. Release build, one run per cell.
- No run lost tracking.

## Findings

1. **Loop closure is the largest single contributor.**
   - Removing it raises RGB-D ATE by 99% (geometric mean over sequences) and RGB-only ATE by 52%.
   - fr1/desk goes from 1.69 to 6.64 cm and fr3/office from 2.11 to 4.83 cm.
   - With Kinect depth, every accepted loop agreed with ground truth to within 4.8 cm and 3°. That includes the three sequences the vocabulary never saw.
   - The whole backend (BA + loops) takes RGB-D odometry from 5.96 to 1.63 cm mean.
   - On fr2/xyz, slow motion with 1.7 cm odometry error, it changes nothing measurable.
2. **Learned features pay off in the full system, not in odometry.**
   - In odometry, SuperPoint is worse than ORB on fr1/xyz (6.88 vs 3.42 cm) and fr1/desk (8.95 vs 5.00 cm). It is better on fr3/office (10.19 vs 16.96 cm).
   - With BA and loop closure, SuperPoint wins on 3 of 4 sequences: mean 1.63 vs 2.13 cm; ORB is +26%. It costs twice the time: 41 vs 21 ms per frame.
   - In the RGB-only system the feature choice is within noise (ORB +9%; ORB is better on fr2 and fr3).
3. **The depth-edge filter does not generalize.**
   - The Phase 3 result (SuperPoint odometry 6.88 → 3.11 cm on fr1/xyz) came from a trajectory-scale problem specific to that sequence. SuperPoint's Sim(3) scale is 0.86 there and 0.96–1.00 elsewhere.
   - On fr2/xyz and fr3/office the filter slightly hurts (1.51 → 1.71 cm, 10.19 → 10.93 cm).
   - In the full system it makes no difference (1.63 cm with it, 1.58 cm without). It stays off by default.
4. **Network depth is the dominant error in RGB-only mode.**
   - Swapping Depth Anything V2 for Kinect depth in the same SuperPoint + backend system lowers Sim(3) ATE by 79% (8.62 → 1.33 cm mean).
   - The network reads 1.2–1.6× too far (median per-frame scale 0.63–0.85; AbsRel 0.21–0.61 raw, 0.06–0.09 after per-frame median scaling).
   - The factor drifts within a sequence, which one Sim(3) cannot absorb. On fr3/office, RGB-only odometry is 58.8 cm and still 21.2 cm after 37 loop closures.
   - Loop closure still helps RGB-only on every sequence except fr2/xyz. Its loop edges have small rotation errors (≤ 7° for SuperPoint) but translations in the network's distorted scale.
5. **Point-cloud filtering: a voxel grid for size, outlier removal for stray points.**
   - With Kinect depth, the 1 cm voxel grid shrinks maps 3–5× at the same completeness. Statistical outlier removal then:
     - cuts the share of points more than 5 cm off by 50–96%;
     - lowers the mean error by about 7%;
     - costs 2–3 points of completeness.
   - The filtered RGB-D maps sit about 1 cm from the reference (mean 0.86–1.38 cm, p90 1.6–2.9 cm).
   - RGB-only maps are a different class: 34–60% of points are more than 5 cm off and completeness is 40–71%. Outlier removal barely helps, because the error is a smooth depth distortion, not isolated outliers.
6. **fr2/xyz Kinect depth appears to read about 3.5% too far.**
   - All eight Kinect-depth configurations have a Sim(3) scale of 0.961–0.966 on fr2/xyz. With the backend, the other sequences come out at 0.98–1.01.
   - SE(3) ATE on fr2/xyz is therefore about twice Sim(3) (1.42 vs 0.64 cm for ORB odometry).
   - ORB-SLAM2 ships a depth factor of 5208 instead of 5000 for freiburg2 (a 4% correction), which is consistent with this.
   - The protocol keeps one calibration for all sequences, so this was not corrected.
7. **Cost.**
   - Sequential processing time per frame, excluding disk loading, mean over sequences:
     - ORB odometry: 11 ms
     - full ORB RGB-D: 21 ms (47 FPS)
     - full SuperPoint RGB-D: 41 ms (24 FPS)
     - full RGB-only: 90 ms (11 FPS)
   - On fr3/office the depth network takes 39 of the RGB-only system's 77 ms, and the backend about 20 ms amortized.
   - DirectML is 25–30× faster than the CPU for both models at 518×392 and 640×480.

**Caveats.**
- Each cell is a single run. Phase 1 measured run-to-run changes of up to about 0.7 cm on fr1/xyz. The findings above rest on effects that are large or consistent across sequences, not on single sub-centimetre differences.
- The map reference uses Kinect depth, so it shares the sensor's noise and the fr2 scale bias. For RGB-D maps the score mostly measures pose quality, not absolute geometry.
- All four sequences are indoor TUM Kinect v1 data; outdoor or other sensors are untested.

<!-- BEGIN GENERATED -->
_Generated by `scripts/make_report.py` from `results/phase7/` (52 runs). Frames per sequence:
fr1/xyz 792, fr1/desk 573, fr2/xyz 3615, fr3/office 2488._

### Results table (ATE RMSE in cm, one run per cell)
SE(3) alignment for Kinect-depth runs, Sim(3) for network-depth runs (their
metric scale is wrong; Experiment 2). "ms / frame" is the mean sequential
processing time without disk loading, averaged over the sequences.

| Configuration | ATE | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | Mean | ms / frame |
|---|---|---|---|---|---|---|---|
| ORB, odometry | SE(3) | 3.42 | 5.00 | 1.42 | 16.96 | 6.70 | 10.9 |
| ORB + edge filter, odometry | SE(3) | 3.93 | 4.21 | 1.52 | 16.91 | 6.64 | 10.7 |
| SuperPoint, odometry | SE(3) | 6.88 | 8.95 | 1.51 | 10.19 | 6.88 | 21.1 |
| SuperPoint + edge filter, odometry | SE(3) | 3.11 | 8.07 | 1.71 | 10.93 | 5.96 | 20.9 |
| **Full RGB-D**: SuperPoint + edge filter, BA + loops | SE(3) | 1.13 | 1.69 | 1.60 | 2.11 | 1.63 | 41.2 |
| ORB + edge filter, BA + loops | SE(3) | 1.41 | 2.45 | 1.43 | 3.21 | 2.13 | 21.1 |
| SuperPoint + edge filter, BA only | SE(3) | 2.04 | 6.64 | 1.55 | 4.83 | 3.76 | 36.8 |
| SuperPoint, BA + loops | SE(3) | 1.21 | 1.68 | 1.50 | 1.92 | 1.58 | 38.7 |
| ORB + network depth, odometry | Sim(3) | 6.70 | 11.02 | 4.80 | 59.55 | 20.52 | 52.6 |
| SuperPoint + network depth, odometry | Sim(3) | 3.64 | 13.65 | 3.79 | 58.75 | 19.96 | 60.0 |
| **Full RGB-only**: SuperPoint + network depth, BA + loops | Sim(3) | 1.72 | 7.27 | 4.33 | 21.15 | 8.62 | 90.4 |
| ORB + network depth, BA + loops | Sim(3) | 2.35 | 12.20 | 3.39 | 17.02 | 8.74 | 67.0 |
| SuperPoint + network depth, BA only | Sim(3) | 2.57 | 10.44 | 4.24 | 54.07 | 17.83 | 85.4 |

![ATE by configuration and sequence](figures/ablation_ate.png)

![Latency vs accuracy](figures/latency_vs_accuracy.png)

![Per-stage latency](figures/latency_breakdown.png)

### Experiment 1 / 1b: ORB vs SuperPoint, depth-edge filter (Kinect depth, odometry)
| Sequence | Features | Edge filter | Inliers / frame | ATE SE(3) | ATE Sim(3) (scale) | RPE trans / rot (per s) |
|---|---|---|---|---|---|---|
| fr1/xyz | ORB | off | 359 | 3.42 cm | 3.42 cm (0.998) | 3.04 cm / 1.63° |
| fr1/xyz | ORB | 0.02 | 335 | 3.93 cm | 3.90 cm (0.976) | 2.30 cm / 1.35° |
| fr1/xyz | SuperPoint | off | 370 | 6.88 cm | 6.25 cm (0.859) | 2.33 cm / 1.34° |
| fr1/xyz | SuperPoint | 0.02 | 341 | 3.11 cm | 3.07 cm (0.973) | 2.24 cm / 1.32° |
| fr1/desk | ORB | off | 331 | 5.00 cm | 4.69 cm (1.020) | 4.58 cm / 2.50° |
| fr1/desk | ORB | 0.02 | 291 | 4.21 cm | 4.21 cm (1.000) | 3.19 cm / 2.04° |
| fr1/desk | SuperPoint | off | 320 | 8.95 cm | 8.95 cm (1.004) | 3.28 cm / 1.82° |
| fr1/desk | SuperPoint | 0.02 | 287 | 8.07 cm | 8.06 cm (1.002) | 3.55 cm / 2.04° |
| fr2/xyz | ORB | off | 409 | 1.42 cm | 0.64 cm (0.966) | 0.49 cm / 0.33° |
| fr2/xyz | ORB | 0.02 | 351 | 1.52 cm | 0.78 cm (0.966) | 0.48 cm / 0.33° |
| fr2/xyz | SuperPoint | off | 388 | 1.51 cm | 0.70 cm (0.965) | 0.49 cm / 0.32° |
| fr2/xyz | SuperPoint | 0.02 | 317 | 1.71 cm | 0.97 cm (0.963) | 0.52 cm / 0.33° |
| fr3/office | ORB | off | 464 | 16.96 cm | 16.54 cm (0.982) | 1.56 cm / 0.63° |
| fr3/office | ORB | 0.02 | 395 | 16.91 cm | 16.58 cm (0.984) | 1.59 cm / 0.69° |
| fr3/office | SuperPoint | off | 310 | 10.19 cm | 10.06 cm (0.992) | 1.44 cm / 0.65° |
| fr3/office | SuperPoint | 0.02 | 262 | 10.93 cm | 10.59 cm (0.987) | 1.54 cm / 0.68° |

### Experiment 2: Network depth vs Kinect (Depth Anything V2-S metric indoor, 518×392)
Depth scores are the mean over all frames of each sequence; "scaled" is after
one median scale factor per frame. The ATE columns are RGB-only odometry.

| Sequence | AbsRel raw | δ<1.25 raw | AbsRel scaled | δ<1.25 scaled | Median scale | ORB + net ATE SE(3) / Sim(3) (scale) | SuperPoint + net ATE SE(3) / Sim(3) (scale) |
|---|---|---|---|---|---|---|---|
| fr1/xyz | 0.497 | 0.050 | 0.061 | 0.943 | 0.667 | 18.3 / 6.70 cm (0.505) | 11.1 / 3.64 cm (0.635) |
| fr1/desk | 0.606 | 0.090 | 0.083 | 0.922 | 0.631 | 65.1 / 11.02 cm (0.574) | 65.8 / 13.65 cm (0.572) |
| fr2/xyz | 0.213 | 0.689 | 0.078 | 0.914 | 0.847 | 12.4 / 4.80 cm (0.761) | 10.6 / 3.79 cm (0.786) |
| fr3/office | 0.308 | 0.455 | 0.094 | 0.891 | 0.788 | 92.2 / 59.55 cm (0.738) | 88.6 / 58.75 cm (0.749) |

### Experiment 3: CPU vs DirectML inference
`neuroslam_bench` (50 iterations on the first fr1/desk frame; the inputs are fixed-size, so the numbers
do not depend on the sequence):

| Model | Input | CPU p50 / p95 | DirectML p50 / p95 | Speed-up |
|---|---|---|---|---|
| superpoint | 640x480 | 259.8 / 279.0 ms | 8.6 / 10.1 ms | 30× |
| depth-v2-s | 518x392 | 845.6 / 884.3 ms | 33.8 / 35.2 ms | 25× |
| depth-v2-s | 686x518 | 1331.4 / 1398.3 ms | 94.1 / 94.9 ms | 14× |

GPU inference inside the full runs, per sequence (from the odometry runs):

| Sequence | SuperPoint inference p50 / p95 | Depth inference (518×392) p50 / p95 |
|---|---|---|
| fr1/xyz | 12.4 / 13.7 ms | 34.1 / 39.6 ms |
| fr1/desk | 12.2 / 13.3 ms | 34.1 / 39.8 ms |
| fr2/xyz | 12.2 / 13.5 ms | 34.1 / 35.9 ms |
| fr3/office | 11.8 / 13.1 ms | 34.1 / 37.4 ms |

### Ablations: RGB-D system (ATE SE(3), cm)
"Change vs full" is the geometric mean over sequences of ATE / ATE(full) − 1.

| Configuration | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | Mean | Change vs full |
|---|---|---|---|---|---|---|
| Full RGB-D (SuperPoint + edge filter, BA + loops) | 1.13 | 1.69 | 1.60 | 2.11 | 1.63 | – |
| − learned features (ORB) | 1.41 | 2.45 | 1.43 | 3.21 | 2.13 | +26% |
| − loop closure (BA only) | 2.04 | 6.64 | 1.55 | 4.83 | 3.76 | +99% |
| − backend (odometry only) | 3.11 | 8.07 | 1.71 | 10.93 | 5.96 | +193% |
| − depth-edge filter | 1.21 | 1.68 | 1.50 | 1.92 | 1.58 | -2% |

### Ablations: RGB-only system (ATE Sim(3), cm)
| Configuration | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | Mean | Change vs full |
|---|---|---|---|---|---|---|
| Full RGB-only (SuperPoint + network depth, BA + loops) | 1.72 | 7.27 | 4.33 | 21.15 | 8.62 | – |
| − learned features (ORB) | 2.35 | 12.20 | 3.39 | 17.02 | 8.74 | +9% |
| − loop closure (BA only) | 2.57 | 10.44 | 4.24 | 54.07 | 17.83 | +52% |
| − backend (odometry only) | 3.64 | 13.65 | 3.79 | 58.75 | 19.96 | +76% |
| − neural depth (Kinect depth instead) | 1.21 | 1.60 | 0.60 | 1.91 | 1.33 | -79% |

### Ablation: point-cloud filtering (map vs ground-truth reference)
Reference: the same keyframes placed with ground-truth poses and back-projected
with Kinect depth (stride 4, ≤ 4 m), 1 cm voxel grid. Maps are aligned with the
trajectory's ATE alignment. Error = distance from each map point to the nearest
reference point; completeness = share of reference points within 5 cm of the map.
The unfiltered mean is weighted by point density (surfaces seen by many keyframes
count many times), so compare the two filtered rows with each other.

| Sequence | System | Map | Points | Mean error | p90 error | > 5 cm | Completeness (5 cm) |
|---|---|---|---|---|---|---|---|
| fr1/xyz | RGB-D (SE(3)) | no filtering | 982,995 | 0.67 cm | 1.10 cm | 0.24% | 97.8% |
| fr1/xyz | RGB-D (SE(3)) | 1 cm voxel grid | 193,687 | 1.11 cm | 2.27 cm | 1.17% | 97.8% |
| fr1/xyz | RGB-D (SE(3)) | voxel + outlier removal | 184,875 | 1.02 cm | 2.04 cm | 0.43% | 95.0% |
| fr1/xyz | RGB-only (Sim(3)) | no filtering | 1,831,860 | 4.13 cm | 10.46 cm | 28.01% | 75.6% |
| fr1/xyz | RGB-only (Sim(3)) | 1 cm voxel grid | 1,056,095 | 5.20 cm | 12.93 cm | 36.16% | 75.6% |
| fr1/xyz | RGB-only (Sim(3)) | voxel + outlier removal | 1,000,375 | 4.81 cm | 11.92 cm | 34.14% | 70.4% |
| fr1/desk | RGB-D (SE(3)) | no filtering | 1,598,571 | 0.72 cm | 1.26 cm | 0.19% | 97.9% |
| fr1/desk | RGB-D (SE(3)) | 1 cm voxel grid | 518,068 | 1.01 cm | 1.94 cm | 0.59% | 97.9% |
| fr1/desk | RGB-D (SE(3)) | voxel + outlier removal | 496,058 | 0.94 cm | 1.77 cm | 0.20% | 96.1% |
| fr1/desk | RGB-only (Sim(3)) | no filtering | 2,859,581 | 9.43 cm | 21.80 cm | 58.75% | 43.6% |
| fr1/desk | RGB-only (Sim(3)) | 1 cm voxel grid | 2,180,706 | 10.50 cm | 24.83 cm | 61.55% | 43.6% |
| fr1/desk | RGB-only (Sim(3)) | voxel + outlier removal | 2,073,301 | 9.79 cm | 22.63 cm | 60.07% | 40.5% |
| fr2/xyz | RGB-D (SE(3)) | no filtering | 824,883 | 0.89 cm | 1.71 cm | 0.56% | 96.2% |
| fr2/xyz | RGB-D (SE(3)) | 1 cm voxel grid | 193,912 | 1.48 cm | 3.09 cm | 2.33% | 96.2% |
| fr2/xyz | RGB-D (SE(3)) | voxel + outlier removal | 186,074 | 1.38 cm | 2.87 cm | 1.17% | 93.2% |
| fr2/xyz | RGB-only (Sim(3)) | no filtering | 1,349,792 | 10.28 cm | 28.87 cm | 52.91% | 64.6% |
| fr2/xyz | RGB-only (Sim(3)) | 1 cm voxel grid | 861,860 | 13.24 cm | 35.29 cm | 61.66% | 64.6% |
| fr2/xyz | RGB-only (Sim(3)) | voxel + outlier removal | 824,772 | 12.20 cm | 32.67 cm | 60.22% | 59.1% |
| fr3/office | RGB-D (SE(3)) | no filtering | 4,072,342 | 0.73 cm | 1.28 cm | 0.08% | 99.7% |
| fr3/office | RGB-D (SE(3)) | 1 cm voxel grid | 1,298,609 | 0.92 cm | 1.77 cm | 0.26% | 99.7% |
| fr3/office | RGB-D (SE(3)) | voxel + outlier removal | 1,242,497 | 0.86 cm | 1.61 cm | 0.01% | 97.7% |
| fr3/office | RGB-only (Sim(3)) | no filtering | 5,206,746 | 10.71 cm | 23.62 cm | 59.71% | 75.7% |
| fr3/office | RGB-only (Sim(3)) | 1 cm voxel grid | 4,205,038 | 11.15 cm | 24.68 cm | 59.99% | 75.7% |
| fr3/office | RGB-only (Sim(3)) | voxel + outlier removal | 4,036,629 | 10.45 cm | 23.21 cm | 58.97% | 70.5% |

### Loop closures (accepted loops; edges checked against ground truth)
Each accepted loop's relative pose is compared with the ground-truth relative pose.
For network depth the translation is in the network's own scale (final Sim(3)
scale 0.56–0.80), so its error mixes scale with registration error; the rotation
error does not depend on scale.

| Configuration | fr1/xyz | fr1/desk | fr2/xyz | fr3/office |
|---|---|---|---|---|
| **Full RGB-D**: SuperPoint + edge filter, BA + loops | 26 (0 > 10 cm; max 2.6 cm, 1.8°) | 18 (0 > 10 cm; max 3.4 cm, 2.0°) | 58 (0 > 10 cm; max 3.9 cm, 1.1°) | 31 (0 > 10 cm; max 4.6 cm, 1.4°) |
| ORB + edge filter, BA + loops | 29 (0 > 10 cm; max 4.8 cm, 3.0°) | 10 (0 > 10 cm; max 4.4 cm, 2.3°) | 57 (0 > 10 cm; max 3.6 cm, 1.0°) | 31 (0 > 10 cm; max 4.8 cm, 1.7°) |
| SuperPoint, BA + loops | 26 (0 > 10 cm; max 4.1 cm, 2.2°) | 20 (0 > 10 cm; max 2.9 cm, 1.7°) | 58 (0 > 10 cm; max 4.0 cm, 1.1°) | 28 (0 > 10 cm; max 3.1 cm, 1.3°) |
| **Full RGB-only**: SuperPoint + network depth, BA + loops | 36 (5 > 10 cm; max 23.9 cm, 2.5°) | 24 (18 > 10 cm; max 44.0 cm, 6.4°) | 76 (21 > 10 cm; max 47.4 cm, 3.0°) | 37 (10 > 10 cm; max 44.6 cm, 7.2°) |
| ORB + network depth, BA + loops | 47 (14 > 10 cm; max 23.3 cm, 3.8°) | 14 (9 > 10 cm; max 38.5 cm, 11.4°) | 72 (18 > 10 cm; max 25.5 cm, 2.7°) | 40 (13 > 10 cm; max 28.5 cm, 4.7°) |
<!-- END GENERATED -->
