# NeuroSLAM Experiments

Phase 7 reruns Experiments 1–3 from the roadmap on four TUM RGB-D sequences and adds the
ablations. There are 13 configurations × 4 sequences = 52 runs, plus a CPU vs GPU model benchmark.
Phase 8 adds ten LightGlue and keypoint-cap configurations under the same protocol (Experiments 1c and 1d), and
Phase 9 four network-depth scale-alignment configurations (Experiment 2b), for 108 runs in total.
Everything below the generated marker is produced by `scripts/make_report.py` from the JSON files
that `scripts/run_experiments.py` writes. Those files and the benchmark log are committed in
`results/phase7/`, so the report can be rebuilt without the datasets. The protocol is ADR-016 in
[ARCHITECTURE.md](ARCHITECTURE.md).

**Setup.**
- Sequences: fr1/xyz, fr1/desk, fr2/xyz and fr3/long_office_household ("fr3/office").
- Calibration: TUM factory calibration, picked from the folder name. Depth factor 5000 for every sequence.
- Timestamps associated within 20 ms; ORB/SuperPoint capped at 1000 features (512 in Experiment 1d).
- Loop-closure vocabularies trained on fr1/xyz, so the other three sequences are unseen by them.
- Hardware: RTX 4050 Laptop through DirectML. Release build, one run per cell.
- No run lost tracking.

## Findings

1. **Loop closure is the largest single contributor.**
   - Removing it raises RGB-D ATE by 99% (geometric mean over sequences) and RGB-only ATE by 52%.
   - fr1/desk goes from 1.69 to 6.64 cm and fr3/office from 2.11 to 4.83 cm.
   - With Kinect depth, every accepted loop agreed with ground truth to within 4.8 cm and 3° (6.7 cm with LightGlue). That includes the three sequences the vocabulary never saw. The one exception is LightGlue verifying loops behind ratio-test tracking, which accepted 3 wrong loops on fr3/office (finding 8).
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
   - The factor varies within a sequence (a CV of 7–16% across keyframes), which one Sim(3) cannot absorb. On fr3/office, RGB-only odometry is 58.8 cm and still 21.2 cm after 37 loop closures.
   - Phase 9 found that this variation is not a slow drift, and that chaining each keyframe's scale to the previous one's makes the average worse (finding 9).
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
8. **LightGlue (Phase 8) makes SuperPoint odometry better, but not the full system.**
   - **Odometry, Kinect depth:** −18% ATE (geometric mean over sequences).
     - fr1/desk improves from 8.95 to 4.14 cm and fr1/xyz from 6.88 to 4.56 cm. On fr1/desk, SuperPoint odometry now beats ORB (5.00 cm).
     - fr2/xyz is unchanged (1.51 → 1.65 cm) and fr3/office is worse (10.19 → 13.83 cm).
   - **Frame-to-frame error improves on all four sequences.**
     - RPE drops from 2.33 to 2.08 cm/s on fr1/xyz and from 3.28 to 2.94 cm/s on fr1/desk, and is equal or lower on the other two.
     - Inliers per frame rise 5–18% from about as many correspondences. The inlier share goes from 67–78% to 74–88%, so the matches are more often right, not more numerous.
     - Long-sequence odometry ATE depends on how slow drift happens to add up, which is why fr3/office can get worse while its per-second error improves.
   - **Full system (BA + loops), Kinect depth:** no gain wherever LightGlue runs.
     - LightGlue everywhere: −1% (1.58 → 1.57 cm mean). LightGlue in tracking only: +11% (1.80 cm). LightGlue in the backend only: +11% (1.77 cm). The +11% results are within single-run noise.
     - The backend already removes most of what a better matcher fixes in tracking.
     - LightGlue verification accepts more loops (fr1/desk 20 → 29, fr3/office 28 → 45). With LightGlue everywhere none was wrong: all within 6.7 cm and 2.0° of ground truth.
     - **LightGlue in the backend only accepted 3 wrong loops** on fr3/office, up to 16.3 cm and 4.2° off: the only wrong loops in any Kinect-depth run. It accepted 51 loops there, against 28 with the ratio test.
       - LightGlue finds more PnP inliers on a loop candidate, so the 50-inlier acceptance threshold, set with the ratio test, lets more through.
       - The robust pose graph limited the damage (fr3/office 2.23 instead of 1.92 cm), but LightGlue needs a stricter threshold before it is safe for loop verification.
   - **512 keypoints instead of 1000 (Experiment 1d).**
     - LightGlue's inference halves: 20–21 instead of 39–40 ms p50 in the runs. Tracking takes 20–24 ms, and a keyframe's backend work 280–317 instead of 493–561 ms.
     - **Odometry:** LightGlue at 512 keypoints is the best SuperPoint odometry measured, at −25% (5.11 cm mean; fr1/xyz 3.20 cm, fr3/office 9.53 cm), and it runs at 39 instead of 55 ms per frame. The ratio test also improves at 512 (−13%, 5.94 cm) but saves no time, because SuperPoint inference dominates.
     - **Full system:** no gain (ratio test +5%, LightGlue +1%). LightGlue's full system runs at 70 instead of 103 ms per frame.
     - Fewer keypoints give fewer inliers, so the fixed 150-inlier keyframe rule makes more keyframes (487 instead of 450 with LightGlue). In a fr1/xyz sweep at 256 keypoints the rule took over, with 324 keyframes instead of 63–74 at 512–1000 keypoints (ROADMAP Phase 8).
   - **RGB only:** −4% for odometry, −3% for the full system. Network depth dominates the error (finding 4).
   - **Cost.**
     - LightGlue inference takes 39–40 ms p50 per frame inside the runs, so tracking goes from 5–10 ms to about 42 ms p50.
     - In the backend, the 7 window pairs per keyframe take 307–369 ms with LightGlue against 76–103 ms with the ratio test. A keyframe costs 493–561 ms instead of 147–208 ms.
     - The full RGB-D system goes from 39 to 103 ms per frame (26 → 10 FPS sequential), and the full RGB-only system from 90 to 176 ms.
     - Pinning the session to 1000 keypoints and padding was faster than running the exact size in every benchmark run: 34–49 vs 40–66 ms for an 834 × 892 keypoint pair.
     - Benchmark timings varied between back-to-back runs on this laptop (Experiment 3). On the CPU, LightGlue took 0.2–1.7 s per pair at 1000 keypoints.
   - **Verdict:** the ratio test stays the default. For SuperPoint odometry without a backend, `--matcher lightglue --max-features 512` is the best option measured: −25% at 39 ms per frame.

9. **Aligning each keyframe's network depth to the map's scale (Phase 9) does not help on average.**
   - `--depth-align A` estimates, for every tracked frame, the scale of its network depth against its keyframe: the median, over the PnP inliers, of the depth the keyframe predicts divided by the frame's own depth. Each new keyframe's depth is multiplied by that estimate^A. A = 1 chains every keyframe to the first one's scale; A = 0.5 goes halfway (Experiment 2b).
   - **The estimate is unbiased but not exact.** Against the Kinect, its error at each new keyframe has a mean within ±0.5% and a standard deviation of 1.5% on fr2/xyz, 2.3% on fr1/xyz, 3.0% on fr3/office and 5.4% on fr1/desk.
   - **The network's scale does not drift; it wanders and comes back.**
     - Across keyframes, the log of the network's scale has an autocorrelation of 0.58–0.88 between neighbours, but −0.28 to 0.11 twenty keyframes apart.
     - Its spread stays bounded: a CV of 6.8% on fr1/xyz, 8.4% on fr2/xyz, 14.2% on fr3/office and 16.4% on fr1/desk.
   - **Chaining turns the estimate's error into a random walk.** With A = 1 the errors multiply from keyframe to keyframe.
     - On fr2/xyz (slow motion, 92 keyframes) the stored scale stays within a CV of 1.8% instead of 8.4%.
     - On fr1/desk (fast motion, 191 keyframes) it walks from 0.72 to 0.33 (CV 23.1%), and on fr3/office (295 keyframes) from 0.77 to 1.06.
   - **Accuracy follows the walk** (Sim(3) ATE, A = 1 against off):
     - Odometry: +30% (geometric mean over sequences). fr2/xyz improves (3.79 → 3.03 cm); fr1/desk (13.65 → 21.31 cm) and fr3/office (58.75 → 86.63 cm) get worse.
     - BA + loops: −5% as a geometric mean, but the mean rises from 8.62 to 9.10 cm. fr2/xyz improves by 42% (4.33 → 2.52 cm), and fr1/xyz and fr3/office slightly (1.72 → 1.49 cm, 21.15 → 20.19 cm). fr1/desk gets 68% worse (7.27 → 12.20 cm).
     - A = 0.5 is worse than off for odometry (+24%) and the same in the full system (+1%).
     - The RGB-only maps' mean error stays within 0.8 cm of the unaligned maps on every sequence.
   - **Verdict:** alignment stays off by default. Chaining pays only where the estimate's accumulated error stays below the network's own spread, which held only on fr2/xyz. A fix needs a per-keyframe scale constrained by the map's geometry and loop closures, for example a scale variable per keyframe in BA, not a chain of pairwise estimates.
   - The estimate errors and autocorrelations are recorded in the A = 1 odometry metrics (`keyframe_depth_scale`: `estimate_log_error`, `raw_autocorrelation`; Experiment 2b). Those four runs were repeated to record them, and the repeat reproduced every ATE and keyframe count exactly.
   - The aligned runs took 80–114 ms per frame, against 60–90 ms for the Phase 7 runs made on another day. The alignment itself adds one median over the inliers per frame. Repeating the A = 1 odometry runs gave identical trajectories at 80 instead of 69 ms per frame, so these timings vary between runs and are not an alignment cost.

**Caveats.**
- Each cell is a single run. Phase 1 measured run-to-run changes of up to about 0.7 cm on fr1/xyz. The findings above rest on effects that are large or consistent across sequences, not on single sub-centimetre differences.
- The map reference uses Kinect depth, so it shares the sensor's noise and the fr2 scale bias. For RGB-D maps the score mostly measures pose quality, not absolute geometry.
- All four sequences are indoor TUM Kinect v1 data; outdoor or other sensors are untested.

<!-- BEGIN GENERATED -->
_Generated by `scripts/make_report.py` from `results/phase7/` (108 runs). Frames per sequence:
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
| SuperPoint + LightGlue, odometry | SE(3) | 4.56 | 4.14 | 1.65 | 13.83 | 6.04 | 55.0 |
| SuperPoint + LightGlue (tracking only), BA + loops | SE(3) | 1.12 | 2.01 | 1.54 | 2.52 | 1.80 | 74.2 |
| SuperPoint + LightGlue, BA + loops | SE(3) | 1.18 | 1.65 | 1.51 | 1.96 | 1.57 | 103.2 |
| SuperPoint + LightGlue + network depth, odometry | Sim(3) | 3.35 | 13.18 | 3.62 | 58.72 | 19.72 | 104.2 |
| SuperPoint + LightGlue + network depth, BA + loops | Sim(3) | 1.80 | 7.75 | 3.44 | 21.21 | 8.55 | 175.9 |
| SuperPoint + LightGlue (backend only), BA + loops | SE(3) | 1.28 | 2.01 | 1.55 | 2.23 | 1.77 | 89.0 |
| SuperPoint 512 keypoints, odometry | SE(3) | 5.35 | 6.48 | 1.53 | 10.40 | 5.94 | 21.7 |
| SuperPoint 512 keypoints + LightGlue, odometry | SE(3) | 3.20 | 6.10 | 1.62 | 9.53 | 5.11 | 38.9 |
| SuperPoint 512 keypoints, BA + loops | SE(3) | 1.11 | 1.94 | 1.53 | 2.18 | 1.69 | 38.8 |
| SuperPoint 512 keypoints + LightGlue, BA + loops | SE(3) | 1.10 | 1.83 | 1.48 | 2.01 | 1.61 | 69.6 |
| SuperPoint + network depth, scale aligned (0.5), odometry | Sim(3) | 5.94 | 15.46 | 4.49 | 63.13 | 22.26 | 80.6 |
| SuperPoint + network depth, scale chained (1), odometry | Sim(3) | 5.67 | 21.31 | 3.03 | 86.63 | 29.16 | 80.4 |
| SuperPoint + network depth, scale aligned (0.5), BA + loops | Sim(3) | 1.56 | 7.53 | 4.66 | 21.94 | 8.92 | 114.5 |
| SuperPoint + network depth, scale chained (1), BA + loops | Sim(3) | 1.49 | 12.20 | 2.52 | 20.19 | 9.10 | 113.8 |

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

### Experiment 1c (Phase 8): LightGlue vs the ratio test (SuperPoint)
Same features and settings; only the matcher changes. "LightGlue in tracking
only" keeps the ratio test for the backend's window and loop verification.
"Change vs ratio test" is the geometric mean over sequences of ATE / ATE(ratio) − 1.

| System (SuperPoint) | Matcher | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | Mean | Change vs ratio test | ms / frame | Keyframes (all sequences) |
|---|---|---|---|---|---|---|---|---|---|
| Odometry, Kinect depth (SE(3)) | ratio test | 6.88 | 8.95 | 1.51 | 10.19 | 6.88 | – | 21.1 | 485 |
|  | LightGlue | 4.56 | 4.14 | 1.65 | 13.83 | 6.04 | -18% | 55.0 | 450 |
| BA + loops, Kinect depth (SE(3)) | ratio test | 1.21 | 1.68 | 1.50 | 1.92 | 1.58 | – | 38.7 | 485 |
|  | LightGlue in tracking only | 1.12 | 2.01 | 1.54 | 2.52 | 1.80 | +11% | 74.2 | 450 |
|  | LightGlue in the backend only | 1.28 | 2.01 | 1.55 | 2.23 | 1.77 | +11% | 89.0 | 485 |
|  | LightGlue | 1.18 | 1.65 | 1.51 | 1.96 | 1.57 | -1% | 103.2 | 450 |
| Odometry, network depth (Sim(3)) | ratio test | 3.64 | 13.65 | 3.79 | 58.75 | 19.96 | – | 60.0 | 635 |
|  | LightGlue | 3.35 | 13.18 | 3.62 | 58.72 | 19.72 | -4% | 104.2 | 621 |
| BA + loops, network depth (Sim(3)) | ratio test | 1.72 | 7.27 | 4.33 | 21.15 | 8.62 | – | 90.4 | 635 |
|  | LightGlue | 1.80 | 7.75 | 3.44 | 21.21 | 8.55 | -3% | 175.9 | 621 |

![ATE with the ratio test and LightGlue](figures/matcher_ate.png)

Odometry with Kinect depth, per sequence. Correspondences are matches with
valid depth that reach PnP; inliers survive RANSAC. Tracking time includes
matching (LightGlue inference for the LightGlue rows).

| Sequence | Features + matcher | Correspondences / frame | Inliers / frame | Inlier share | ATE SE(3) | RPE trans / rot (per s) | Tracking p50 / p95 |
|---|---|---|---|---|---|---|---|
| fr1/xyz | ORB + ratio test | 424 | 359 | 85% | 3.42 cm | 3.04 cm / 1.63° | 3.5 / 5.6 ms |
| fr1/xyz | SuperPoint + ratio test | 526 | 370 | 70% | 6.88 cm | 2.33 cm / 1.34° | 9.6 / 18.5 ms |
| fr1/xyz | SuperPoint + LightGlue | 552 | 437 | 79% | 4.56 cm | 2.08 cm / 1.24° | 41.9 / 48.6 ms |
| fr1/desk | ORB + ratio test | 398 | 331 | 83% | 5.00 cm | 4.58 cm / 2.50° | 3.6 / 6.6 ms |
| fr1/desk | SuperPoint + ratio test | 475 | 320 | 67% | 8.95 cm | 3.28 cm / 1.82° | 9.9 / 19.2 ms |
| fr1/desk | SuperPoint + LightGlue | 473 | 351 | 74% | 4.14 cm | 2.94 cm / 1.70° | 42.8 / 53.9 ms |
| fr2/xyz | ORB + ratio test | 461 | 409 | 89% | 1.42 cm | 0.49 cm / 0.33° | 3.3 / 4.3 ms |
| fr2/xyz | SuperPoint + ratio test | 500 | 388 | 78% | 1.51 cm | 0.49 cm / 0.32° | 8.4 / 10.2 ms |
| fr2/xyz | SuperPoint + LightGlue | 462 | 406 | 88% | 1.65 cm | 0.48 cm / 0.32° | 41.1 / 48.7 ms |
| fr3/office | ORB + ratio test | 525 | 464 | 88% | 16.96 cm | 1.56 cm / 0.63° | 3.3 / 4.0 ms |
| fr3/office | SuperPoint + ratio test | 419 | 310 | 74% | 10.19 cm | 1.44 cm / 0.65° | 5.2 / 8.9 ms |
| fr3/office | SuperPoint + LightGlue | 400 | 328 | 82% | 13.83 cm | 1.36 cm / 0.60° | 41.7 / 49.3 ms |

### Experiment 1d (Phase 8): 512 instead of 1000 keypoints
`--max-features 512` halves the SuperPoint keypoints per frame, and LightGlue's static session follows the cap.
The keyframe rule (a new keyframe below 150 inliers) is unchanged.

| System (SuperPoint) | Matcher, keypoints | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | Mean | Change vs ratio test, 1000 | ms / frame | Keyframes (all sequences) |
|---|---|---|---|---|---|---|---|---|---|
| Odometry, Kinect depth (SE(3)) | ratio test, 1000 | 6.88 | 8.95 | 1.51 | 10.19 | 6.88 | – | 21.1 | 485 |
|  | ratio test, 512 | 5.35 | 6.48 | 1.53 | 10.40 | 5.94 | -13% | 21.7 | 531 |
|  | LightGlue, 1000 | 4.56 | 4.14 | 1.65 | 13.83 | 6.04 | -18% | 55.0 | 450 |
|  | LightGlue, 512 | 3.20 | 6.10 | 1.62 | 9.53 | 5.11 | -25% | 38.9 | 487 |
| BA + loops, Kinect depth (SE(3)) | ratio test, 1000 | 1.21 | 1.68 | 1.50 | 1.92 | 1.58 | – | 38.7 | 485 |
|  | ratio test, 512 | 1.11 | 1.94 | 1.53 | 2.18 | 1.69 | +5% | 38.8 | 531 |
|  | LightGlue, 1000 | 1.18 | 1.65 | 1.51 | 1.96 | 1.57 | -1% | 103.2 | 450 |
|  | LightGlue, 512 | 1.10 | 1.83 | 1.48 | 2.01 | 1.61 | +1% | 69.6 | 487 |

### Experiment 2: Network depth vs Kinect (Depth Anything V2-S metric indoor, 518×392)
Depth scores are the mean over all frames of each sequence; "scaled" is after
one median scale factor per frame. The ATE columns are RGB-only odometry.

| Sequence | AbsRel raw | δ<1.25 raw | AbsRel scaled | δ<1.25 scaled | Median scale | ORB + net ATE SE(3) / Sim(3) (scale) | SuperPoint + net ATE SE(3) / Sim(3) (scale) |
|---|---|---|---|---|---|---|---|
| fr1/xyz | 0.497 | 0.050 | 0.061 | 0.943 | 0.667 | 18.3 / 6.70 cm (0.505) | 11.1 / 3.64 cm (0.635) |
| fr1/desk | 0.606 | 0.090 | 0.083 | 0.922 | 0.631 | 65.1 / 11.02 cm (0.574) | 65.8 / 13.65 cm (0.572) |
| fr2/xyz | 0.213 | 0.689 | 0.078 | 0.914 | 0.847 | 12.4 / 4.80 cm (0.761) | 10.6 / 3.79 cm (0.786) |
| fr3/office | 0.308 | 0.455 | 0.094 | 0.891 | 0.788 | 92.2 / 59.55 cm (0.738) | 88.6 / 58.75 cm (0.749) |

### Experiment 2b (Phase 9): aligning the network depth's scale per keyframe
`--depth-align A` multiplies each new keyframe's depth by e^A, where e is the median, over its PnP inliers, of
the depth the current keyframe predicts divided by the frame's own depth. A = 1 chains every keyframe to the
first one's scale; A = 0.5 pulls each keyframe halfway back to the network's own scale. "off" is the
Experiment 2 / Phase 7 run.

| System (SuperPoint) | Alignment A | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | Mean | Change vs off | ms / frame | Keyframes (all sequences) |
|---|---|---|---|---|---|---|---|---|---|
| Odometry, network depth (Sim(3)) | off | 3.64 | 13.65 | 3.79 | 58.75 | 19.96 | – | 60.0 | 635 |
|  | 0.5 | 5.94 | 15.46 | 4.49 | 63.13 | 22.26 | +24% | 80.6 | 640 |
|  | 1 (chain) | 5.67 | 21.31 | 3.03 | 86.63 | 29.16 | +30% | 80.4 | 666 |
| BA + loops, network depth (Sim(3)) | off | 1.72 | 7.27 | 4.33 | 21.15 | 8.62 | – | 90.4 | 635 |
|  | 0.5 | 1.56 | 7.53 | 4.66 | 21.94 | 8.92 | +1% | 114.5 | 640 |
|  | 1 (chain) | 1.49 | 12.20 | 2.52 | 20.19 | 9.10 | -5% | 113.8 | 666 |

Spread of the keyframes' depth scale against the Kinect within each sequence (odometry runs): the
coefficient of variation and the 90th / 10th percentile ratio of the per-keyframe median scale factor.
"Network" is the raw network depth at the keyframes of the A = 1 run.

| Sequence | Keyframes | CV: network | CV: 0.5 | CV: 1 (chain) | p90 / p10: network | p90 / p10: 0.5 | p90 / p10: 1 (chain) | Tracked frames without an estimate |
|---|---|---|---|---|---|---|---|---|
| fr1/xyz | 88 | 6.8% | 6.2% | 4.9% | 1.21 | 1.17 | 1.13 | 0 |
| fr1/desk | 191 | 16.4% | 13.2% | 23.1% | 1.39 | 1.41 | 1.74 | 0 |
| fr2/xyz | 92 | 8.4% | 7.2% | 1.8% | 1.24 | 1.20 | 1.05 | 0 |
| fr3/office | 295 | 14.2% | 13.8% | 15.6% | 1.44 | 1.45 | 1.51 | 0 |

The A = 1 odometry runs also record how wrong each scale estimate is and whether the network's scale
drifts. The estimate error is log(estimate / ideal), where the ideal is the frame's network-to-Kinect
factor over the one of the depth its keyframe stored. Chaining accumulates the error at each new keyframe.
The autocorrelation is that of the log network scale across keyframes: near 1 at every lag for a slow
drift, falling to 0 for variation that does not persist.

| Sequence | Estimate error, new keyframes: mean | std | Estimate error, all frames: std | Network scale autocorrelation: lag 1 | lag 5 | lag 10 | lag 20 |
|---|---|---|---|---|---|---|---|
| fr1/xyz | -0.03% | 2.30% | 1.86% | 0.58 | -0.45 | 0.12 | -0.07 |
| fr1/desk | +0.41% | 5.41% | 3.72% | 0.77 | 0.34 | 0.11 | -0.09 |
| fr2/xyz | +0.02% | 1.55% | 1.28% | 0.86 | 0.34 | -0.10 | -0.28 |
| fr3/office | -0.11% | 3.01% | 2.18% | 0.88 | 0.68 | 0.36 | 0.11 |

RGB-only maps (BA + loops, voxel grid + outlier removal, Sim(3)-aligned) against the reference of the
map-filtering ablation below:

| Sequence | Mean error: off | 0.5 | 1 (chain) | Completeness (5 cm): off | 0.5 | 1 (chain) |
|---|---|---|---|---|---|---|
| fr1/xyz | 4.81 cm | 4.60 cm | 5.53 cm | 70.4% | 69.1% | 81.2% |
| fr1/desk | 9.79 cm | 10.42 cm | 8.99 cm | 40.5% | 38.7% | 38.3% |
| fr2/xyz | 12.20 cm | 12.22 cm | 12.36 cm | 59.1% | 54.7% | 49.4% |
| fr3/office | 10.45 cm | 10.90 cm | 10.90 cm | 70.5% | 63.6% | 70.2% |

### Experiment 3: CPU vs DirectML inference
`neuroslam_bench` (50 iterations on the first fr1/desk frame; the inputs are fixed-size, so the numbers
do not depend on the sequence). LightGlue matches that frame with frame 10, using the SuperPoint
keypoints found in each (834 and 892). `lightglue` is the session the apps use: both keypoint counts
are pinned to 1000 and shorter lists are padded. `lightglue-dyn` is the same model with dynamic shapes. The
512 and 256 rows cap SuperPoint at that many keypoints (`--max-features`), with the session pinned to the cap.
LightGlue's rows varied between back-to-back runs of this benchmark on this laptop: 34–49 ms for the
1000-keypoint GPU row and 0.2–1.7 s for its CPU row. The ratio between the cap rows stayed the same, so
the per-sequence table below, measured inside the runs, is the reference for LightGlue's cost:

| Model | Input | CPU p50 / p95 | DirectML p50 / p95 | Speed-up |
|---|---|---|---|---|
| superpoint | 640x480 | 259.8 / 279.0 ms | 8.6 / 10.1 ms | 30× |
| depth-v2-s | 518x392 | 845.6 / 884.3 ms | 33.8 / 35.2 ms | 25× |
| depth-v2-s | 686x518 | 1331.4 / 1398.3 ms | 94.1 / 94.9 ms | 14× |
| lightglue | 834x892 keypoints | 303.9 / 328.6 ms | 48.0 / 48.5 ms | 6× |
| lightglue-dyn | 834x892 keypoints | 232.2 / 246.4 ms | 54.3 / 56.0 ms | 4× |
| lightglue | 512x512 keypoints | 145.5 / 163.6 ms | 18.7 / 19.3 ms | 8× |
| lightglue | 256x256 keypoints | 78.0 / 85.6 ms | 9.3 / 9.9 ms | 8× |

GPU inference inside the full runs, per sequence (from the odometry runs):

| Sequence | SuperPoint inference p50 / p95 | Depth inference (518×392) p50 / p95 | LightGlue inference, 1000 keypoints p50 / p95 | LightGlue inference, 512 keypoints p50 / p95 |
|---|---|---|---|---|
| fr1/xyz | 12.4 / 13.7 ms | 34.1 / 39.6 ms | 38.8 / 42.0 ms | 20.1 / 22.4 ms |
| fr1/desk | 12.2 / 13.3 ms | 34.1 / 39.8 ms | 38.8 / 42.6 ms | 20.6 / 23.0 ms |
| fr2/xyz | 12.2 / 13.5 ms | 34.1 / 35.9 ms | 39.1 / 46.5 ms | 20.6 / 23.7 ms |
| fr3/office | 11.8 / 13.1 ms | 34.1 / 37.4 ms | 39.7 / 46.2 ms | 19.7 / 22.0 ms |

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
| fr1/xyz | RGB-only + LightGlue (Sim(3)) | no filtering | 1,788,374 | 4.25 cm | 10.21 cm | 29.78% | 76.4% |
| fr1/xyz | RGB-only + LightGlue (Sim(3)) | 1 cm voxel grid | 1,046,279 | 5.21 cm | 12.61 cm | 37.13% | 76.4% |
| fr1/xyz | RGB-only + LightGlue (Sim(3)) | voxel + outlier removal | 989,833 | 4.83 cm | 11.50 cm | 35.18% | 69.8% |
| fr1/desk | RGB-D (SE(3)) | no filtering | 1,598,571 | 0.72 cm | 1.26 cm | 0.19% | 97.9% |
| fr1/desk | RGB-D (SE(3)) | 1 cm voxel grid | 518,068 | 1.01 cm | 1.94 cm | 0.59% | 97.9% |
| fr1/desk | RGB-D (SE(3)) | voxel + outlier removal | 496,058 | 0.94 cm | 1.77 cm | 0.20% | 96.1% |
| fr1/desk | RGB-only (Sim(3)) | no filtering | 2,859,581 | 9.43 cm | 21.80 cm | 58.75% | 43.6% |
| fr1/desk | RGB-only (Sim(3)) | 1 cm voxel grid | 2,180,706 | 10.50 cm | 24.83 cm | 61.55% | 43.6% |
| fr1/desk | RGB-only (Sim(3)) | voxel + outlier removal | 2,073,301 | 9.79 cm | 22.63 cm | 60.07% | 40.5% |
| fr1/desk | RGB-only + LightGlue (Sim(3)) | no filtering | 2,783,697 | 10.25 cm | 22.94 cm | 63.22% | 41.7% |
| fr1/desk | RGB-only + LightGlue (Sim(3)) | 1 cm voxel grid | 2,131,639 | 11.33 cm | 26.29 cm | 65.39% | 41.7% |
| fr1/desk | RGB-only + LightGlue (Sim(3)) | voxel + outlier removal | 2,027,841 | 10.66 cm | 23.96 cm | 64.10% | 38.1% |
| fr2/xyz | RGB-D (SE(3)) | no filtering | 824,883 | 0.89 cm | 1.71 cm | 0.56% | 96.2% |
| fr2/xyz | RGB-D (SE(3)) | 1 cm voxel grid | 193,912 | 1.48 cm | 3.09 cm | 2.33% | 96.2% |
| fr2/xyz | RGB-D (SE(3)) | voxel + outlier removal | 186,074 | 1.38 cm | 2.87 cm | 1.17% | 93.2% |
| fr2/xyz | RGB-only (Sim(3)) | no filtering | 1,349,792 | 10.28 cm | 28.87 cm | 52.91% | 64.6% |
| fr2/xyz | RGB-only (Sim(3)) | 1 cm voxel grid | 861,860 | 13.24 cm | 35.29 cm | 61.66% | 64.6% |
| fr2/xyz | RGB-only (Sim(3)) | voxel + outlier removal | 824,772 | 12.20 cm | 32.67 cm | 60.22% | 59.1% |
| fr2/xyz | RGB-only + LightGlue (Sim(3)) | no filtering | 1,382,852 | 10.99 cm | 29.11 cm | 58.71% | 59.1% |
| fr2/xyz | RGB-only + LightGlue (Sim(3)) | 1 cm voxel grid | 892,354 | 13.62 cm | 35.13 cm | 64.62% | 59.1% |
| fr2/xyz | RGB-only + LightGlue (Sim(3)) | voxel + outlier removal | 854,605 | 12.59 cm | 32.43 cm | 63.28% | 55.5% |
| fr3/office | RGB-D (SE(3)) | no filtering | 4,072,342 | 0.73 cm | 1.28 cm | 0.08% | 99.7% |
| fr3/office | RGB-D (SE(3)) | 1 cm voxel grid | 1,298,609 | 0.92 cm | 1.77 cm | 0.26% | 99.7% |
| fr3/office | RGB-D (SE(3)) | voxel + outlier removal | 1,242,497 | 0.86 cm | 1.61 cm | 0.01% | 97.7% |
| fr3/office | RGB-only (Sim(3)) | no filtering | 5,206,746 | 10.71 cm | 23.62 cm | 59.71% | 75.7% |
| fr3/office | RGB-only (Sim(3)) | 1 cm voxel grid | 4,205,038 | 11.15 cm | 24.68 cm | 59.99% | 75.7% |
| fr3/office | RGB-only (Sim(3)) | voxel + outlier removal | 4,036,629 | 10.45 cm | 23.21 cm | 58.97% | 70.5% |
| fr3/office | RGB-only + LightGlue (Sim(3)) | no filtering | 5,026,021 | 10.89 cm | 23.73 cm | 61.29% | 76.1% |
| fr3/office | RGB-only + LightGlue (Sim(3)) | 1 cm voxel grid | 4,077,932 | 11.25 cm | 24.52 cm | 61.20% | 76.1% |
| fr3/office | RGB-only + LightGlue (Sim(3)) | voxel + outlier removal | 3,915,775 | 10.59 cm | 23.22 cm | 60.35% | 70.0% |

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
| SuperPoint + LightGlue (tracking only), BA + loops | 27 (0 > 10 cm; max 2.9 cm, 1.9°) | 19 (0 > 10 cm; max 4.2 cm, 2.1°) | 58 (0 > 10 cm; max 4.5 cm, 1.1°) | 29 (0 > 10 cm; max 3.7 cm, 1.2°) |
| SuperPoint + LightGlue (backend only), BA + loops | 27 (0 > 10 cm; max 3.0 cm, 2.6°) | 30 (0 > 10 cm; max 4.1 cm, 2.7°) | 59 (0 > 10 cm; max 5.1 cm, 1.6°) | 51 (3 > 10 cm; max 16.3 cm, 4.2°) |
| SuperPoint + LightGlue, BA + loops | 30 (0 > 10 cm; max 4.4 cm, 2.9°) | 29 (0 > 10 cm; max 3.8 cm, 2.7°) | 59 (0 > 10 cm; max 3.8 cm, 1.5°) | 45 (0 > 10 cm; max 6.7 cm, 2.0°) |
| SuperPoint 512 keypoints, BA + loops | 30 (0 > 10 cm; max 4.3 cm, 2.5°) | 17 (0 > 10 cm; max 3.5 cm, 1.8°) | 58 (0 > 10 cm; max 4.2 cm, 1.0°) | 30 (0 > 10 cm; max 3.1 cm, 0.8°) |
| SuperPoint 512 keypoints + LightGlue, BA + loops | 28 (0 > 10 cm; max 4.0 cm, 2.6°) | 28 (0 > 10 cm; max 3.9 cm, 2.3°) | 59 (0 > 10 cm; max 3.2 cm, 1.0°) | 46 (0 > 10 cm; max 6.4 cm, 1.7°) |
| **Full RGB-only**: SuperPoint + network depth, BA + loops | 36 (5 > 10 cm; max 23.9 cm, 2.5°) | 24 (18 > 10 cm; max 44.0 cm, 6.4°) | 76 (21 > 10 cm; max 47.4 cm, 3.0°) | 37 (10 > 10 cm; max 44.6 cm, 7.2°) |
| ORB + network depth, BA + loops | 47 (14 > 10 cm; max 23.3 cm, 3.8°) | 14 (9 > 10 cm; max 38.5 cm, 11.4°) | 72 (18 > 10 cm; max 25.5 cm, 2.7°) | 40 (13 > 10 cm; max 28.5 cm, 4.7°) |
| SuperPoint + LightGlue + network depth, BA + loops | 38 (9 > 10 cm; max 23.7 cm, 5.2°) | 45 (39 > 10 cm; max 64.8 cm, 9.7°) | 79 (24 > 10 cm; max 25.2 cm, 3.7°) | 42 (13 > 10 cm; max 56.7 cm, 9.3°) |
| SuperPoint + network depth, scale aligned (0.5), BA + loops | 37 (9 > 10 cm; max 21.6 cm, 4.1°) | 24 (20 > 10 cm; max 43.4 cm, 6.4°) | 76 (21 > 10 cm; max 48.6 cm, 3.0°) | 34 (6 > 10 cm; max 17.5 cm, 1.5°) |
| SuperPoint + network depth, scale chained (1), BA + loops | 34 (5 > 10 cm; max 15.0 cm, 3.3°) | 29 (24 > 10 cm; max 52.9 cm, 7.1°) | 81 (30 > 10 cm; max 30.6 cm, 3.7°) | 34 (17 > 10 cm; max 57.2 cm, 8.8°) |
<!-- END GENERATED -->
