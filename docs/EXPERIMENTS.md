# NeuroSLAM Experiments

Phase 7 reruns Experiments 1–3 from the roadmap on four TUM RGB-D sequences and adds the
ablations. There are 13 configurations × 4 sequences = 52 runs, plus a CPU vs GPU model benchmark.
Phase 8 adds ten LightGlue and keypoint-cap configurations under the same protocol (Experiments 1c and 1d), and
Phase 9 four network-depth scale-alignment configurations (Experiment 2b), and Phase 10 nine ICP and
depth-network configurations (Experiments 2c and 4), and Phase 11 four DISK and CUDA configurations (Experiments 1e
and 3d), for 160 runs in total. Phase 10 also scores each depth network against the Kinect on every sequence
(Experiment 2c), and benchmarks FP32, FP16 and INT8 (Experiment 3b) and the CPU thread count (Experiment 3c).
Phase 11 benchmarks DirectML against CUDA (Experiment 3d).
Everything below the generated marker is produced by `scripts/make_report.py` from the JSON files
that `scripts/run_experiments.py` writes. Those files and the benchmark logs are committed in
`results/phase7/`, so the report can be rebuilt without the datasets. The protocol is ADR-016 in
[ARCHITECTURE.md](ARCHITECTURE.md).

**Setup.**
- Sequences: fr1/xyz, fr1/desk, fr2/xyz and fr3/long_office_household ("fr3/office").
- Calibration: TUM factory calibration, picked from the folder name. Depth factor 5000 for every sequence.
- Timestamps associated within 20 ms; ORB, SuperPoint and DISK capped at 1000 features (512 in Experiment 1d).
- Loop-closure vocabularies trained on fr1/xyz, so the other three sequences are unseen by them.
- Hardware: RTX 4050 Laptop through DirectML (CUDA where Experiment 3d says so). Release build, one run per cell.
- No run lost tracking, including the ICP-only runs.

## Findings

1. **Loop closure is the largest single contributor.**
   - Removing it raises RGB-D ATE by 99% (geometric mean over sequences) and RGB-only ATE by 52%.
   - fr1/desk goes from 1.69 to 6.64 cm and fr3/office from 2.11 to 4.83 cm.
   - With Kinect depth, every accepted loop agreed with ground truth to within 4.8 cm and 3° (6.7 cm with LightGlue). That includes the three sequences the vocabulary never saw. The exceptions are LightGlue verifying loops behind ratio-test tracking, which accepted 3 wrong loops on fr3/office (finding 8), and DISK, which accepted one there (finding 13).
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
   - Radius outlier removal (Phase 10: fewer than 8 neighbours within 5 cm) is gentler. On the RGB-D + ICP maps it cuts the points more than 5 cm off by 18–32% (statistical removal: 48–84%) and costs 0.2–0.7 points of completeness (statistical: 1.7–3.0).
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
   - In the Phase 7 benchmark DirectML was 25–30× faster than the CPU for both models at 518×392 and 640×480. The Phase 10 benchmark measured the same DirectML times but a CPU 2.5–4× faster, so 6–12× (Experiment 3b): the CPU's speed on this laptop differs between sessions.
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
     - **LightGlue in the backend only accepted 3 wrong loops** on fr3/office, up to 16.3 cm and 4.2° off: the only wrong loops in any Kinect-depth run until DISK's one (finding 13). It accepted 51 loops there, against 28 with the ratio test.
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

10. **ICP on the depth images (Phase 10) does not improve tracking on average.**
   - `--icp refine` replaces each PnP pose with point-to-plane ICP of the frame's depth against its keyframe's, started from the PnP pose (Experiment 4).
   - **Odometry:** ORB +21% (geometric mean over sequences; mean 6.70 → 7.36 cm), SuperPoint +43%.
     - It helps where PnP has a scale problem. SuperPoint on fr1/xyz goes from 6.88 to 2.39 cm, its Sim(3) scale from 0.86 to 0.98: better than the depth-edge filter's 3.11 cm (finding 3). ORB on fr1/xyz goes from 3.42 to 2.50 cm.
     - It hurts elsewhere: ORB on fr1/desk 5.00 → 7.94 cm and fr2/xyz 1.42 → 2.75 cm; SuperPoint on fr3/office 10.19 → 39.63 cm.
   - **Full RGB-D system:** +18% (1.63 → 1.89 cm mean), worse on every sequence by 0.02–0.55 cm. Its loops all stay within 3.7 cm and 2.2° of ground truth.
   - **The cost is rotation.** Rotational drift (RPE over 1 s) rises on all four sequences, in odometry (ORB: fr1/desk 2.50° → 4.37°, fr3/office 0.63° → 1.37°) and in the full system (0.33–1.42° → 0.50–1.99°). Translational drift falls only on fr1/xyz. Keypoints constrain rotation through their image positions, ICP through the Kinect depth, whose noise grows with the square of the distance. That is a likely reason, not a tested one.
   - **The fit statistics do not show it.** ICP matched 93–95% of each frame's points at 1.3–1.5 cm RMSE on every sequence, so the fallback to the PnP pose (fitness below 0.3) never triggered.
   - **Point-to-point is worse than point-to-plane** everywhere: +106% for ORB odometry, at 74 instead of 46 ms per frame.
   - **ICP alone** (`--icp only`: no features, started from a constant-velocity guess) was never lost, at 13.77 cm mean ATE (+153% over ORB with PnP). On fr3/office it nearly matches ORB (17.97 vs 16.96 cm). Point-to-point ICP alone: 34.16 cm.
   - **Cost:** refinement adds about 35 ms per frame to ORB odometry (10.9 → 45.6 ms); tracking takes 22–42 ms p50.
   - **Verdict:** ICP stays off by default (`--icp off`).

11. **The larger depth network (ViT-B) is the largest gain for the RGB-only system so far (Phase 10).**
   - Depth Anything V2-B metric indoor stands in for ZoeDepth, which has no ONNX export (ADR-019). Against the Kinect, on every 10th frame (Experiment 2c):
     - after a per-frame scale and shift, AbsRel 0.054 instead of ViT-S's 0.067 (δ<1.25: 0.969 vs 0.949);
     - raw, AbsRel 0.28 instead of 0.40. It reads 1.18–1.34× too far instead of 1.18–1.59× (median per-frame scale 0.75–0.85 vs 0.63–0.85), and its scale is steadier: a CV across frames of 5–13% instead of 8–14%.
   - **Full RGB-only system:** −30% (8.62 → 6.84 cm mean), better on all four sequences (fr1/desk 7.27 → 4.16 cm, fr2/xyz 4.33 → 2.46 cm).
     - Loop edges more than 10 cm off fall from 54 to 34.
     - The maps' mean error falls on every sequence (fr1/desk 9.79 → 5.91 cm). Completeness rises on fr1 and falls on fr2/xyz (59% → 49%) and fr3/office (71% → 69%).
   - **Odometry:** −2%, within noise.
   - **Cost:** 88 instead of 34 ms of inference on DirectML and 1.1 instead of 0.4 GB of GPU memory. The full system takes 159 instead of 90 ms per frame (6 FPS sequential). The weights are licensed CC-BY-NC-4.0 (non-commercial).
   - **MiDaS v2.1 small** takes 4 ms, but its error after the per-frame fit is about twice ViT-S's (AbsRel 0.129, δ<1.25 0.82). It predicts relative inverse depth with no metric scale, so it cannot drive tracking.
   - **Verdict:** ViT-S stays the default. `--depth-model da2-b` is the more accurate option when time, memory and the licence allow.

12. **Reduced precision keeps the accuracy but rarely saves time on this hardware (Phase 10).**
   - **Accuracy.** FP16 Depth Anything V2-S matches FP32 to 0.001 AbsRel on every sequence. INT8 is within 0.005 (mean 0.068 vs 0.067; Experiment 2c).
   - **FP16 on DirectML** (Experiment 3b):
     - SuperPoint runs 2.1× faster (4.2 vs 8.9 ms) in about a third less GPU memory.
     - Depth Anything V2-S runs about 5× slower (161–168 vs 34 ms), also in about a third less GPU memory. Why was not investigated.
     - With FP16 depth, odometry takes 319 instead of 60 ms per frame. Its ATE differs from FP32 by +10% although the depth agrees to 0.001 AbsRel, which shows how far a small numerical change moves a single run's ATE.
   - **FP16 on the CPU** runs at FP32 speed for SuperPoint and at half speed for Depth Anything.
   - **INT8** (dynamic quantization) is slower everywhere. On the CPU it is 2.5× slower for Depth Anything (513 vs 207 ms) and 11× for SuperPoint (1161 vs 103 ms). On DirectML it takes 37.5 vs 33.6 ms and 19.9 vs 8.9 ms. It saves memory: 247 instead of 283 MB of RAM on the CPU, and 270 instead of 408 MB of GPU memory for Depth Anything.
   - **CPU threads per operator** (Experiment 3c, `--threads N`):
     - SuperPoint keeps getting faster up to 16 threads: 1105 ms with one thread, 100–103 ms with 16 or ONNX Runtime's default.
     - Depth Anything V2-S is fastest with 8 threads (416 ms) and twice as slow with 16 threads or the default (835–847 ms). On this CPU the default (one thread per physical core) includes the 8 efficiency cores. That they slow the transformer's operators down is a likely reason, not a tested one.
     - These numbers come from one session. Its default timings match the Phase 7 benchmark (846 ms for Depth Anything), while the Experiment 3b session ran the default at 207 ms.
   - **Verdict:** FP32 stays the default. FP16 SuperPoint on DirectML is the only faster variant; only `neuroslam_bench` loads it so far. For Depth Anything on the CPU, `--threads 8` halved the time in this session.

13. **DISK (Phase 11) gives the cleanest matches but not a better full system.**
   - DISK runs through ONNX Runtime with the same 1000-keypoint cap and ratio test as SuperPoint (Experiment 1e).
   - **Odometry, Kinect depth:** −18% against SuperPoint (mean 6.88 → 5.53 cm), about as good as ORB (−19%). fr1/xyz goes from 6.88 to 3.82 cm, fr1/desk from 8.95 to 7.03 cm and fr3/office from 10.19 to 9.63 cm. fr2/xyz is 1.66 instead of 1.51 cm.
   - **Matches:** 4–40% more correspondences than SuperPoint, and an inlier share of 85–93% (SuperPoint 67–78%, ORB 83–89%). Its translational RPE is the lowest of the three extractors on every sequence (fr1/xyz: 1.91 cm/s, against 2.33 for SuperPoint and 3.04 for ORB).
   - **Full RGB-D system:** +19% (1.58 → 2.09 cm mean).
     - The whole difference is fr3/office (1.92 → 3.94 cm), where DISK accepted one loop 17.4 cm off. On the other three sequences it is within 0.11 cm of SuperPoint.
     - This is the second feature set, after LightGlue in the backend (finding 8), whose loops passed the 50-inlier acceptance threshold set with SuperPoint's ratio test while being wrong. DISK finds 521 inliers per frame on fr3/office against SuperPoint's 310. That the threshold is too loose for it is a likely reason, not a tested one.
   - **Full RGB-only system:** +7% (8.62 → 8.92 cm), at 164 instead of 90 ms per frame.
   - **Cost:** DISK's inference takes 54–71 ms p50 in the runs, against SuperPoint's 12 ms, and 1.16 instead of 0.40 GB of GPU memory. On the CPU it takes about 1.4 s. Odometry runs at 68 instead of 21 ms per frame.
   - **Verdict:** SuperPoint stays the default. For odometry without a backend, SuperPoint with LightGlue at 512 keypoints is still better and faster (5.11 cm at 39 ms per frame; finding 8).

14. **CUDA (Phase 11) speeds up the depth network, not the keypoint models.**
   - The CUDA build runs ONNX Runtime's CUDA execution provider with its default options (Experiment 3d, one session, one process per model and provider).
   - **Depth Anything** runs 1.7–2× faster than on DirectML: V2-S 22.9 vs 38.7 ms at 518×392 and 51 vs 104 ms at 686×518; V2-B 56 vs 99 ms.
   - **FP16 Depth Anything** takes 14.9 ms on CUDA, against 378 ms on DirectML. The FP16 slowdown of finding 12 is therefore specific to DirectML.
   - **SuperPoint** is 1.7× slower on CUDA (16.4 vs 9.6 ms), and FP16 SuperPoint 2.9× slower (12.8 vs 4.4 ms). DISK and LightGlue at 512 or more keypoints take about the same time on both. Why was not investigated.
   - **GPU memory:** the CUDA process grows more than the DirectML one for SuperPoint (690 vs 404 MB) and Depth Anything V2-S at 518×392 (676 vs 408 MB). It grows less for LightGlue (152–222 vs 235–349 MB) and V2-S at 686×518 (530 vs 805 MB).
   - **Full RGB-only system:** mean Sim(3) ATE 8.70 cm against 8.62 cm on DirectML (−2% as a geometric mean), the same within single-run noise.
     - Its time per frame (104 vs 90 ms) comes from a different session from the DirectML runs.
     - In that session the depth network took 22–35 ms p50 and SuperPoint 15–24 ms (DirectML: 34 and 10–11 ms).
     - The CPU-only stages were also slower in that session: tracking by about 35% and BA by 4–11%.
   - **Verdict:** DirectML stays the default build: it runs on any DirectX 12 GPU and needs 200 MB of downloads instead of 1.7 GB. On an NVIDIA GPU, CUDA is the faster choice for the depth network and the only one where FP16 depth pays off.

15. **Video input (Phase 11) tracks like the image sequence.**
   - fr1/xyz was recorded with `neuroslam_run --record` to a 30 MB H.264 MP4 and replayed with `--tum-timing`, which gives the video the sequence's timestamps, calibration and ground truth.
   - With ORB, network depth and BA + loops in the threaded runtime, Sim(3) ATE is 2.50 cm from the video and 2.35 cm from the PNGs, with 110 vs 111 keyframes and 46 vs 47 loops.
   - On the PNGs, the threaded runtime gives exactly the result of `neuroslam_vo` for the same configuration (2.35 cm, Experiment 1e).
   - Odometry alone differs more (4.81 cm from the video, 6.70 cm from the PNGs). Single runs move about this much from small numerical changes (finding 12).

**Caveats.**
- Each cell is a single run. Phase 1 measured run-to-run changes of up to about 0.7 cm on fr1/xyz. The findings above rest on effects that are large or consistent across sequences, not on single sub-centimetre differences.
- The map reference uses Kinect depth, so it shares the sensor's noise and the fr2 scale bias. For RGB-D maps the score mostly measures pose quality, not absolute geometry.
- All four sequences are indoor TUM Kinect v1 data; outdoor or other sensors are untested.
- CPU timings differ between sessions on this laptop: the Phase 10 benchmark's CPU was 2.5–4× faster than Phase 7's for the same models, while the GPU times agreed within 4%. Compare CPU times within one table.

<!-- BEGIN GENERATED -->
_Generated by `scripts/make_report.py` from `results/phase7/` (160 runs). Frames per sequence:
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
| ORB, PnP + ICP (point-to-plane), odometry | SE(3) | 2.50 | 7.94 | 2.75 | 16.23 | 7.36 | 45.6 |
| ORB, PnP + ICP (point-to-point), odometry | SE(3) | 5.23 | 11.50 | 2.92 | 42.61 | 15.56 | 73.6 |
| SuperPoint, PnP + ICP (point-to-plane), odometry | SE(3) | 2.39 | 14.97 | 2.75 | 39.63 | 14.94 | 54.8 |
| ICP only (point-to-plane), odometry | SE(3) | 15.05 | 18.69 | 3.36 | 17.97 | 13.77 | 30.9 |
| ICP only (point-to-point), odometry | SE(3) | 15.70 | 37.55 | 7.52 | 75.87 | 34.16 | 56.9 |
| Full RGB-D + ICP (point-to-plane), BA + loops | SE(3) | 1.68 | 2.06 | 1.70 | 2.13 | 1.89 | 74.0 |
| SuperPoint + network depth (ViT-S FP16), odometry | Sim(3) | 4.59 | 14.07 | 4.00 | 63.41 | 21.52 | 318.6 |
| SuperPoint + network depth (ViT-B), odometry | Sim(3) | 4.20 | 10.89 | 3.73 | 60.35 | 19.79 | 126.8 |
| SuperPoint + network depth (ViT-B), BA + loops | Sim(3) | 1.41 | 4.16 | 2.46 | 19.33 | 6.84 | 158.7 |
| DISK, odometry | SE(3) | 3.82 | 7.03 | 1.66 | 9.63 | 5.53 | 68.0 |
| DISK, BA + loops | SE(3) | 1.13 | 1.79 | 1.50 | 3.94 | 2.09 | 80.1 |
| DISK + network depth, BA + loops | Sim(3) | 2.36 | 6.88 | 4.14 | 22.31 | 8.92 | 163.9 |
| Full RGB-only on CUDA instead of DirectML | Sim(3) | 1.86 | 6.02 | 4.21 | 22.71 | 8.70 | 104.0 |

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

### Experiment 1e (Phase 11): DISK features
DISK (`--features disk`, `models/disk.onnx`) finds keypoints and 128-d float descriptors on the colour
image. As with SuperPoint, the 1000 strongest are matched with the ratio test; there is no LightGlue for
DISK here. Its loop-closure vocabulary (`models/vocab_disk.bin`) was trained on fr1/xyz like the others.
"Change vs SuperPoint" is the geometric mean over sequences of ATE / ATE(SuperPoint) − 1.

| System | Features | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | Mean | Change vs SuperPoint | ms / frame | Keyframes (all sequences) |
|---|---|---|---|---|---|---|---|---|---|
| Odometry, Kinect depth (SE(3)) | SuperPoint | 6.88 | 8.95 | 1.51 | 10.19 | 6.88 | – | 21.1 | 485 |
|  | ORB | 3.42 | 5.00 | 1.42 | 16.96 | 6.70 | -19% | 10.9 | 457 |
|  | DISK | 3.82 | 7.03 | 1.66 | 9.63 | 5.53 | -18% | 68.0 | 453 |
| BA + loops, Kinect depth (SE(3)) | SuperPoint | 1.21 | 1.68 | 1.50 | 1.92 | 1.58 | – | 38.7 | 485 |
|  | DISK | 1.13 | 1.79 | 1.50 | 3.94 | 2.09 | +19% | 80.1 | 453 |
| BA + loops, network depth (Sim(3)) | SuperPoint | 1.72 | 7.27 | 4.33 | 21.15 | 8.62 | – | 90.4 | 635 |
|  | ORB | 2.35 | 12.20 | 3.39 | 17.02 | 8.74 | +9% | 67.0 | 635 |
|  | DISK | 2.36 | 6.88 | 4.14 | 22.31 | 8.92 | +7% | 163.9 | 637 |

Odometry with Kinect depth, per sequence, as in Experiment 1c.

| Sequence | Features + matcher | Correspondences / frame | Inliers / frame | Inlier share | ATE SE(3) | RPE trans / rot (per s) | Tracking p50 / p95 |
|---|---|---|---|---|---|---|---|
| fr1/xyz | ORB | 424 | 359 | 85% | 3.42 cm | 3.04 cm / 1.63° | 3.5 / 5.6 ms |
| fr1/xyz | SuperPoint | 526 | 370 | 70% | 6.88 cm | 2.33 cm / 1.34° | 9.6 / 18.5 ms |
| fr1/xyz | DISK | 586 | 521 | 89% | 3.82 cm | 1.91 cm / 1.16° | 5.2 / 7.7 ms |
| fr1/desk | ORB | 398 | 331 | 83% | 5.00 cm | 4.58 cm / 2.50° | 3.6 / 6.6 ms |
| fr1/desk | SuperPoint | 475 | 320 | 67% | 8.95 cm | 3.28 cm / 1.82° | 9.9 / 19.2 ms |
| fr1/desk | DISK | 494 | 420 | 85% | 7.03 cm | 3.11 cm / 1.84° | 5.3 / 8.3 ms |
| fr2/xyz | ORB | 461 | 409 | 89% | 1.42 cm | 0.49 cm / 0.33° | 3.3 / 4.3 ms |
| fr2/xyz | SuperPoint | 500 | 388 | 78% | 1.51 cm | 0.49 cm / 0.32° | 8.4 / 10.2 ms |
| fr2/xyz | DISK | 528 | 492 | 93% | 1.66 cm | 0.43 cm / 0.31° | 5.2 / 7.8 ms |
| fr3/office | ORB | 525 | 464 | 88% | 16.96 cm | 1.56 cm / 0.63° | 3.3 / 4.0 ms |
| fr3/office | SuperPoint | 419 | 310 | 74% | 10.19 cm | 1.44 cm / 0.65° | 5.2 / 8.9 ms |
| fr3/office | DISK | 587 | 521 | 89% | 9.63 cm | 1.26 cm / 0.54° | 6.1 / 8.6 ms |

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

### Experiment 2c (Phase 10): depth networks
Every model predicts every 10th frame of each sequence (749 frames per model in all) and is
scored against the Kinect (`neuroslam_bench --depth-eval`). The common protocol fits a least-squares scale
and shift to the inverse depth of each frame, the only fair one for MiDaS, whose output is relative inverse
depth; the metric models are also scored raw and with one median scale per frame. INT8 (dynamic
quantization, a CPU format) is compared with the FP32 model on the CPU; it also runs under DirectML
(Experiment 3b). Latency is inference only, memory the growth of the process from before loading the model
to after the last frame.

| Model | Device | Output | AbsRel fr1/xyz | AbsRel fr1/desk | AbsRel fr2/xyz | AbsRel fr3/office | Mean AbsRel | Mean δ<1.25 | Median-scaled AbsRel | Raw AbsRel | Inference p50 | RAM | GPU memory |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Depth Anything V2-S (metric indoor) | DirectML | metric | 0.057 | 0.069 | 0.061 | 0.079 | 0.067 | 0.949 | 0.079 | 0.403 | 33.7 ms | 368 MB | 408 MB |
| Depth Anything V2-S, FP16 | DirectML | metric | 0.057 | 0.069 | 0.061 | 0.079 | 0.067 | 0.950 | 0.079 | 0.406 | 167.5 ms | 190 MB | 259 MB |
| Depth Anything V2-B (metric indoor) | DirectML | metric | 0.047 | 0.045 | 0.054 | 0.069 | 0.054 | 0.969 | 0.065 | 0.279 | 87.7 ms | 461 MB | 1109 MB |
| MiDaS v2.1 small (relative) | DirectML | relative inverse | 0.094 | 0.144 | 0.121 | 0.158 | 0.129 | 0.817 | – | – | 4.0 ms | 171 MB | 302 MB |
| Depth Anything V2-S | CPU | metric | 0.057 | 0.069 | 0.061 | 0.079 | 0.067 | 0.949 | 0.079 | 0.403 | 211.0 ms | 285 MB | 0 MB |
| Depth Anything V2-S, INT8 | CPU | metric | 0.058 | 0.071 | 0.060 | 0.084 | 0.068 | 0.948 | 0.081 | 0.423 | 514.1 ms | 228 MB | 0 MB |

Tracking with each network's depth (SuperPoint, RGB only). MiDaS cannot drive tracking: it has no metric
scale at all, not even a consistent one between frames.

| System (SuperPoint) | Depth network | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | Mean | Change vs ViT-S | ms / frame | Keyframes (all sequences) |
|---|---|---|---|---|---|---|---|---|---|
| Odometry, network depth (Sim(3)) | ViT-S | 3.64 | 13.65 | 3.79 | 58.75 | 19.96 | – | 60.0 | 635 |
|  | ViT-S, FP16 | 4.59 | 14.07 | 4.00 | 63.41 | 21.52 | +10% | 318.6 | 639 |
|  | ViT-B | 4.20 | 10.89 | 3.73 | 60.35 | 19.79 | -2% | 126.8 | 587 |
| BA + loops, network depth (Sim(3)) | ViT-S | 1.72 | 7.27 | 4.33 | 21.15 | 8.62 | – | 90.4 | 635 |
|  | ViT-B | 1.41 | 4.16 | 2.46 | 19.33 | 6.84 | -30% | 158.7 | 587 |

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

### Experiment 3b (Phase 10): FP32, FP16 and INT8
`scripts/convert_models.py` converts SuperPoint and Depth Anything V2-S to FP16 (weights and arithmetic, FP32
inputs and outputs) and INT8 (dynamic quantization of the weights; activations are quantized at run time).
One `neuroslam_bench` process per model and device (`bench_precision.log`), so "RAM" and "GPU memory" are
that model's own growth of the working set and of dedicated + shared video memory, measured after its
timed calls. Every model ran on both devices. These CPU rows are 2.5–4× faster than the Phase 7 benchmark's
for the same FP32 models (Experiment 3: SuperPoint 260 vs 103 ms, Depth Anything V2-S 846 vs 207 ms), while
the DirectML rows agree within 4%. This laptop's CPU speed differs between sessions, so compare CPU rows
within one table only.

| Model | Input | CPU p50 / p95 | CPU RAM | DirectML p50 / p95 | DirectML RAM | DirectML GPU memory |
|---|---|---|---|---|---|---|
| superpoint | 640x480 | 103.2 / 108.6 ms | 349 MB | 8.9 / 9.7 ms | 270 MB | 404 MB |
| superpoint-fp16 | 640x480 | 101.4 / 107.0 ms | 352 MB | 4.2 / 4.5 ms | 330 MB | 259 MB |
| superpoint-int8 | 640x480 | 1160.8 / 1195.5 ms | 578 MB | 19.9 / 21.1 ms | 348 MB | 389 MB |
| depth-v2-s | 518x392 | 206.8 / 215.0 ms | 283 MB | 33.6 / 34.0 ms | 367 MB | 408 MB |
| depth-v2-s-fp16 | 518x392 | 416.4 / 439.2 ms | 350 MB | 161.4 / 188.4 ms | 342 MB | 259 MB |
| depth-v2-s-int8 | 518x392 | 512.8 / 534.4 ms | 247 MB | 37.5 / 37.8 ms | 369 MB | 270 MB |
| depth-v2-b | 518x392 | 636.9 / 665.1 ms | 712 MB | 89.3 / 92.2 ms | 639 MB | 1109 MB |
| midas-s | 256x256 | 18.6 / 19.4 ms | 137 MB | 3.9 / 4.8 ms | 336 MB | 302 MB |

### Experiment 3c (Phase 10): CPU threads per operator
`--threads N` sets ONNX Runtime's intra-op thread pool (`setInferenceThreads`); 0 keeps its default, one
thread per physical core. One CPU `neuroslam_bench` process per thread count (`bench_threads.log`), 20 timed
calls on the first fr1/desk frame. The laptop's i7-13700HX has 8 performance and 8 efficiency cores
(24 hardware threads).

| CPU threads per operator | superpoint (640x480) p50 / p95 | depth-v2-s (518x392) p50 / p95 |
|---|---|---|
| 1 | 1105.3 / 1314.4 ms | 1988.5 / 2012.3 ms |
| 2 | 550.3 / 563.3 ms | 1027.9 / 1066.5 ms |
| 4 | 164.6 / 362.8 ms | 655.8 / 727.3 ms |
| 8 | 124.5 / 195.8 ms | 415.9 / 453.8 ms |
| 16 | 99.8 / 102.8 ms | 835.5 / 872.2 ms |
| default (0) | 102.8 / 109.0 ms | 846.6 / 887.9 ms |

### Experiment 3d (Phase 11): DirectML vs CUDA
The CUDA build (CMake preset `msvc-cuda`, `fetch_deps.ps1 -Cuda`) uses ONNX Runtime 1.24.4's CUDA execution
provider with CUDA 12.9 and cuDNN 9.28 and ONNX Runtime's default CUDA options. One `neuroslam_bench`
process per model and device (`bench_gpu.log`), 50 timed calls on the first fr1/desk frame, both builds in
one session on the laptop's RTX 4050 Laptop GPU (6 GB). "GPU memory" is the process's growth of dedicated +
shared video memory.

| Model | Input | DirectML p50 / p95 | CUDA p50 / p95 | CUDA / DirectML (p50) | DirectML GPU memory | CUDA GPU memory |
|---|---|---|---|---|---|---|
| superpoint | 640x480 | 9.6 / 11.5 ms | 16.4 / 21.2 ms | 1.71× | 404 MB | 690 MB |
| superpoint-fp16 | 640x480 | 4.4 / 5.9 ms | 12.8 / 16.1 ms | 2.90× | 259 MB | 690 MB |
| disk | 640x480 | 58.2 / 64.4 ms | 60.0 / 77.6 ms | 1.03× | 1158 MB | 1200 MB |
| lightglue | 834x892 / 833x891 | 41.7 / 46.3 ms | 39.6 / 50.0 ms | 0.95× | 349 MB | 222 MB |
| lightglue | 512x512 | 16.4 / 18.3 ms | 17.0 / 18.5 ms | 1.04× | 285 MB | 216 MB |
| lightglue | 256x256 | 8.1 / 9.2 ms | 13.3 / 15.3 ms | 1.64× | 235 MB | 152 MB |
| depth-v2-s | 518x392 | 38.7 / 44.9 ms | 22.9 / 29.6 ms | 0.59× | 408 MB | 676 MB |
| depth-v2-s | 686x518 | 103.9 / 112.4 ms | 51.4 / 66.4 ms | 0.49× | 805 MB | 530 MB |
| depth-v2-s-fp16 | 518x392 | 378.0 / 471.4 ms | 14.9 / 17.3 ms | 0.04× | 259 MB | 424 MB |
| depth-v2-b | 518x392 | 98.8 / 111.8 ms | 56.3 / 72.6 ms | 0.57× | 1109 MB | 1198 MB |

The full RGB-only system on each (the DirectML runs are Experiment 1's, from an earlier session):

| System | Execution provider | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | Mean | Change vs DirectML | ms / frame | Keyframes (all sequences) |
|---|---|---|---|---|---|---|---|---|---|
| Full RGB-only, BA + loops (Sim(3)) | DirectML | 1.72 | 7.27 | 4.33 | 21.15 | 8.62 | – | 90.4 | 635 |
|  | CUDA | 1.86 | 6.02 | 4.21 | 22.71 | 8.70 | -2% | 104.0 | 640 |

### Experiment 4 (Phase 10): ICP on the depth images (Kinect depth, ATE SE(3), cm)
`--icp refine` refines each PnP pose by ICP of the frame's depth against its keyframe's; `--icp only` drops
feature matching and starts ICP from a constant-velocity guess. Both clouds are the depth sampled every 4
pixels and voxel-downsampled to 2 cm, matched by nearest neighbour within 5 cm (refine) or 10 cm (only).

| System | Tracking | fr1/xyz | fr1/desk | fr2/xyz | fr3/office | Mean | Change vs PnP | ms / frame | Keyframes (all sequences) |
|---|---|---|---|---|---|---|---|---|---|
| ORB odometry | PnP | 3.42 | 5.00 | 1.42 | 16.96 | 6.70 | – | 10.9 | 457 |
|  | PnP + ICP, point-to-plane | 2.50 | 7.94 | 2.75 | 16.23 | 7.36 | +21% | 45.6 | 457 |
|  | PnP + ICP, point-to-point | 5.23 | 11.50 | 2.92 | 42.61 | 15.56 | +106% | 73.6 | 453 |
|  | ICP only, point-to-plane | 15.05 | 18.69 | 3.36 | 17.97 | 13.77 | +153% | 30.9 | 428 |
|  | ICP only, point-to-point | 15.70 | 37.55 | 7.52 | 75.87 | 34.16 | +434% | 56.9 | 394 |
| SuperPoint odometry | PnP | 6.88 | 8.95 | 1.51 | 10.19 | 6.88 | – | 21.1 | 485 |
|  | PnP + ICP, point-to-plane | 2.39 | 14.97 | 2.75 | 39.63 | 14.94 | +43% | 54.8 | 486 |
| Full RGB-D, BA + loops | PnP | 1.13 | 1.69 | 1.60 | 2.11 | 1.63 | – | 41.2 | 516 |
|  | PnP + ICP, point-to-plane | 1.68 | 2.06 | 1.70 | 2.13 | 1.89 | +18% | 74.0 | 520 |

"ICP pose used" counts the frames whose pose came from ICP (refine falls back to the PnP pose below a
fitness of 0.3; ICP only is lost there). Fitness is the share of the frame's points with a match, RMSE
their point-to-point distance.

| Sequence | Configuration | ICP pose used | Fitness | RMSE | Keyframes | Tracking p50 / p95 |
|---|---|---|---|---|---|---|
| fr1/xyz | ORB | – | – | – | 75 | 3.5 / 5.6 ms |
| fr1/xyz | ORB, PnP + ICP (point-to-plane) | 100.0% | 0.927 | 1.29 cm | 76 | 21.7 / 66.5 ms |
| fr1/xyz | ORB, PnP + ICP (point-to-point) | 100.0% | 0.933 | 1.29 cm | 75 | 46.5 / 98.0 ms |
| fr1/xyz | ICP only (point-to-plane) | 100.0% | 0.963 | 1.80 cm | 67 | 15.7 / 59.4 ms |
| fr1/xyz | ICP only (point-to-point) | 100.0% | 0.964 | 1.89 cm | 56 | 36.7 / 83.7 ms |
| fr1/desk | ORB | – | – | – | 102 | 3.6 / 6.6 ms |
| fr1/desk | ORB, PnP + ICP (point-to-plane) | 100.0% | 0.935 | 1.34 cm | 99 | 30.0 / 94.7 ms |
| fr1/desk | ORB, PnP + ICP (point-to-point) | 100.0% | 0.940 | 1.35 cm | 98 | 58.7 / 126.9 ms |
| fr1/desk | ICP only (point-to-plane) | 100.0% | 0.969 | 1.87 cm | 85 | 22.8 / 83.0 ms |
| fr1/desk | ICP only (point-to-point) | 100.0% | 0.955 | 1.98 cm | 75 | 49.7 / 113.5 ms |
| fr2/xyz | ORB | – | – | – | 65 | 3.3 / 4.3 ms |
| fr2/xyz | ORB, PnP + ICP (point-to-plane) | 100.0% | 0.938 | 1.55 cm | 63 | 31.0 / 82.0 ms |
| fr2/xyz | ORB, PnP + ICP (point-to-point) | 100.0% | 0.941 | 1.51 cm | 66 | 52.2 / 93.1 ms |
| fr2/xyz | ICP only (point-to-plane) | 100.0% | 0.975 | 2.00 cm | 64 | 23.4 / 82.0 ms |
| fr2/xyz | ICP only (point-to-point) | 100.0% | 0.978 | 2.01 cm | 61 | 42.9 / 85.4 ms |
| fr3/office | ORB | – | – | – | 215 | 3.3 / 4.0 ms |
| fr3/office | ORB, PnP + ICP (point-to-plane) | 100.0% | 0.950 | 1.46 cm | 219 | 41.8 / 115.2 ms |
| fr3/office | ORB, PnP + ICP (point-to-point) | 100.0% | 0.950 | 1.45 cm | 214 | 100.2 / 164.9 ms |
| fr3/office | ICP only (point-to-plane) | 100.0% | 0.978 | 1.86 cm | 212 | 32.2 / 102.2 ms |
| fr3/office | ICP only (point-to-point) | 100.0% | 0.980 | 1.87 cm | 202 | 85.6 / 157.1 ms |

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
Statistical outlier removal drops points whose mean distance to their 16 nearest neighbours is more than
2 standard deviations above the cloud's mean (the exported map); radius outlier removal (Phase 10) drops
points with fewer than 8 others within 5 cm.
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
| fr1/xyz | RGB-D (SE(3)) | voxel + statistical outlier removal | 184,875 | 1.02 cm | 2.04 cm | 0.43% | 95.0% |
| fr1/xyz | RGB-D + ICP (SE(3)) | no filtering | 1,066,844 | 0.66 cm | 1.03 cm | 0.29% | 97.9% |
| fr1/xyz | RGB-D + ICP (SE(3)) | 1 cm voxel grid | 220,758 | 1.12 cm | 2.29 cm | 1.36% | 97.9% |
| fr1/xyz | RGB-D + ICP (SE(3)) | voxel + statistical outlier removal | 209,738 | 1.02 cm | 2.05 cm | 0.71% | 94.9% |
| fr1/xyz | RGB-D + ICP (SE(3)) | voxel + radius outlier removal | 218,199 | 1.09 cm | 2.21 cm | 1.08% | 97.2% |
| fr1/xyz | RGB-only (Sim(3)) | no filtering | 1,831,860 | 4.13 cm | 10.46 cm | 28.01% | 75.6% |
| fr1/xyz | RGB-only (Sim(3)) | 1 cm voxel grid | 1,056,095 | 5.20 cm | 12.93 cm | 36.16% | 75.6% |
| fr1/xyz | RGB-only (Sim(3)) | voxel + statistical outlier removal | 1,000,375 | 4.81 cm | 11.92 cm | 34.14% | 70.4% |
| fr1/xyz | RGB-only + LightGlue (Sim(3)) | no filtering | 1,788,374 | 4.25 cm | 10.21 cm | 29.78% | 76.4% |
| fr1/xyz | RGB-only + LightGlue (Sim(3)) | 1 cm voxel grid | 1,046,279 | 5.21 cm | 12.61 cm | 37.13% | 76.4% |
| fr1/xyz | RGB-only + LightGlue (Sim(3)) | voxel + statistical outlier removal | 989,833 | 4.83 cm | 11.50 cm | 35.18% | 69.8% |
| fr1/xyz | RGB-only, ViT-B depth (Sim(3)) | no filtering | 1,601,281 | 3.51 cm | 8.62 cm | 22.79% | 84.1% |
| fr1/xyz | RGB-only, ViT-B depth (Sim(3)) | 1 cm voxel grid | 706,453 | 5.07 cm | 12.44 cm | 35.38% | 84.1% |
| fr1/xyz | RGB-only, ViT-B depth (Sim(3)) | voxel + statistical outlier removal | 672,492 | 4.68 cm | 11.31 cm | 33.38% | 77.0% |
| fr1/xyz | RGB-only, ViT-B depth (Sim(3)) | voxel + radius outlier removal | 688,854 | 4.85 cm | 11.78 cm | 34.30% | 79.3% |
| fr1/xyz | RGB-only, DISK (Sim(3)) | no filtering | 1,958,469 | 5.06 cm | 11.67 cm | 37.46% | 71.2% |
| fr1/xyz | RGB-only, DISK (Sim(3)) | 1 cm voxel grid | 1,126,056 | 5.79 cm | 14.11 cm | 40.95% | 71.2% |
| fr1/xyz | RGB-only, DISK (Sim(3)) | voxel + statistical outlier removal | 1,066,663 | 5.47 cm | 13.20 cm | 39.36% | 66.3% |
| fr1/xyz | RGB-only, DISK (Sim(3)) | voxel + radius outlier removal | 1,101,648 | 5.63 cm | 13.66 cm | 40.19% | 68.8% |
| fr1/desk | RGB-D (SE(3)) | no filtering | 1,598,571 | 0.72 cm | 1.26 cm | 0.19% | 97.9% |
| fr1/desk | RGB-D (SE(3)) | 1 cm voxel grid | 518,068 | 1.01 cm | 1.94 cm | 0.59% | 97.9% |
| fr1/desk | RGB-D (SE(3)) | voxel + statistical outlier removal | 496,058 | 0.94 cm | 1.77 cm | 0.20% | 96.1% |
| fr1/desk | RGB-D + ICP (SE(3)) | no filtering | 1,568,935 | 0.71 cm | 1.22 cm | 0.20% | 98.3% |
| fr1/desk | RGB-D + ICP (SE(3)) | 1 cm voxel grid | 513,986 | 1.00 cm | 1.91 cm | 0.60% | 98.3% |
| fr1/desk | RGB-D + ICP (SE(3)) | voxel + statistical outlier removal | 491,710 | 0.93 cm | 1.75 cm | 0.26% | 96.6% |
| fr1/desk | RGB-D + ICP (SE(3)) | voxel + radius outlier removal | 511,213 | 0.98 cm | 1.88 cm | 0.49% | 98.1% |
| fr1/desk | RGB-only (Sim(3)) | no filtering | 2,859,581 | 9.43 cm | 21.80 cm | 58.75% | 43.6% |
| fr1/desk | RGB-only (Sim(3)) | 1 cm voxel grid | 2,180,706 | 10.50 cm | 24.83 cm | 61.55% | 43.6% |
| fr1/desk | RGB-only (Sim(3)) | voxel + statistical outlier removal | 2,073,301 | 9.79 cm | 22.63 cm | 60.07% | 40.5% |
| fr1/desk | RGB-only + LightGlue (Sim(3)) | no filtering | 2,783,697 | 10.25 cm | 22.94 cm | 63.22% | 41.7% |
| fr1/desk | RGB-only + LightGlue (Sim(3)) | 1 cm voxel grid | 2,131,639 | 11.33 cm | 26.29 cm | 65.39% | 41.7% |
| fr1/desk | RGB-only + LightGlue (Sim(3)) | voxel + statistical outlier removal | 2,027,841 | 10.66 cm | 23.96 cm | 64.10% | 38.1% |
| fr1/desk | RGB-only, ViT-B depth (Sim(3)) | no filtering | 2,415,783 | 4.56 cm | 14.34 cm | 23.07% | 67.7% |
| fr1/desk | RGB-only, ViT-B depth (Sim(3)) | 1 cm voxel grid | 1,474,949 | 6.44 cm | 19.79 cm | 33.94% | 67.7% |
| fr1/desk | RGB-only, ViT-B depth (Sim(3)) | voxel + statistical outlier removal | 1,409,948 | 5.91 cm | 18.43 cm | 31.85% | 63.0% |
| fr1/desk | RGB-only, ViT-B depth (Sim(3)) | voxel + radius outlier removal | 1,455,122 | 6.25 cm | 19.37 cm | 33.30% | 65.8% |
| fr1/desk | RGB-only, DISK (Sim(3)) | no filtering | 2,802,413 | 9.95 cm | 21.89 cm | 63.22% | 43.6% |
| fr1/desk | RGB-only, DISK (Sim(3)) | 1 cm voxel grid | 2,129,231 | 10.92 cm | 24.63 cm | 65.00% | 43.6% |
| fr1/desk | RGB-only, DISK (Sim(3)) | voxel + statistical outlier removal | 2,022,839 | 10.29 cm | 22.63 cm | 63.69% | 40.0% |
| fr1/desk | RGB-only, DISK (Sim(3)) | voxel + radius outlier removal | 2,090,264 | 10.72 cm | 23.98 cm | 64.56% | 41.2% |
| fr2/xyz | RGB-D (SE(3)) | no filtering | 824,883 | 0.89 cm | 1.71 cm | 0.56% | 96.2% |
| fr2/xyz | RGB-D (SE(3)) | 1 cm voxel grid | 193,912 | 1.48 cm | 3.09 cm | 2.33% | 96.2% |
| fr2/xyz | RGB-D (SE(3)) | voxel + statistical outlier removal | 186,074 | 1.38 cm | 2.87 cm | 1.17% | 93.2% |
| fr2/xyz | RGB-D + ICP (SE(3)) | no filtering | 800,740 | 0.88 cm | 1.67 cm | 0.42% | 97.2% |
| fr2/xyz | RGB-D + ICP (SE(3)) | 1 cm voxel grid | 186,414 | 1.43 cm | 2.97 cm | 1.81% | 97.2% |
| fr2/xyz | RGB-D + ICP (SE(3)) | voxel + statistical outlier removal | 178,845 | 1.32 cm | 2.74 cm | 0.53% | 94.6% |
| fr2/xyz | RGB-D + ICP (SE(3)) | voxel + radius outlier removal | 184,491 | 1.39 cm | 2.90 cm | 1.31% | 96.5% |
| fr2/xyz | RGB-only (Sim(3)) | no filtering | 1,349,792 | 10.28 cm | 28.87 cm | 52.91% | 64.6% |
| fr2/xyz | RGB-only (Sim(3)) | 1 cm voxel grid | 861,860 | 13.24 cm | 35.29 cm | 61.66% | 64.6% |
| fr2/xyz | RGB-only (Sim(3)) | voxel + statistical outlier removal | 824,772 | 12.20 cm | 32.67 cm | 60.22% | 59.1% |
| fr2/xyz | RGB-only + LightGlue (Sim(3)) | no filtering | 1,382,852 | 10.99 cm | 29.11 cm | 58.71% | 59.1% |
| fr2/xyz | RGB-only + LightGlue (Sim(3)) | 1 cm voxel grid | 892,354 | 13.62 cm | 35.13 cm | 64.62% | 59.1% |
| fr2/xyz | RGB-only + LightGlue (Sim(3)) | voxel + statistical outlier removal | 854,605 | 12.59 cm | 32.43 cm | 63.28% | 55.5% |
| fr2/xyz | RGB-only, ViT-B depth (Sim(3)) | no filtering | 1,362,339 | 8.56 cm | 23.26 cm | 46.90% | 54.7% |
| fr2/xyz | RGB-only, ViT-B depth (Sim(3)) | 1 cm voxel grid | 749,811 | 11.87 cm | 29.79 cm | 60.99% | 54.7% |
| fr2/xyz | RGB-only, ViT-B depth (Sim(3)) | voxel + statistical outlier removal | 719,900 | 11.12 cm | 28.05 cm | 59.71% | 49.1% |
| fr2/xyz | RGB-only, ViT-B depth (Sim(3)) | voxel + radius outlier removal | 724,246 | 11.21 cm | 28.26 cm | 59.89% | 50.0% |
| fr2/xyz | RGB-only, DISK (Sim(3)) | no filtering | 1,373,088 | 10.41 cm | 29.40 cm | 52.52% | 59.6% |
| fr2/xyz | RGB-only, DISK (Sim(3)) | 1 cm voxel grid | 873,571 | 13.50 cm | 36.73 cm | 61.33% | 59.6% |
| fr2/xyz | RGB-only, DISK (Sim(3)) | voxel + statistical outlier removal | 837,195 | 12.43 cm | 33.48 cm | 59.90% | 55.1% |
| fr2/xyz | RGB-only, DISK (Sim(3)) | voxel + radius outlier removal | 846,046 | 12.67 cm | 34.15 cm | 60.24% | 56.4% |
| fr3/office | RGB-D (SE(3)) | no filtering | 4,072,342 | 0.73 cm | 1.28 cm | 0.08% | 99.7% |
| fr3/office | RGB-D (SE(3)) | 1 cm voxel grid | 1,298,609 | 0.92 cm | 1.77 cm | 0.26% | 99.7% |
| fr3/office | RGB-D (SE(3)) | voxel + statistical outlier removal | 1,242,497 | 0.86 cm | 1.61 cm | 0.01% | 97.7% |
| fr3/office | RGB-D + ICP (SE(3)) | no filtering | 4,104,396 | 0.68 cm | 1.14 cm | 0.10% | 99.5% |
| fr3/office | RGB-D + ICP (SE(3)) | 1 cm voxel grid | 1,272,977 | 0.90 cm | 1.71 cm | 0.31% | 99.5% |
| fr3/office | RGB-D + ICP (SE(3)) | voxel + statistical outlier removal | 1,218,898 | 0.84 cm | 1.55 cm | 0.05% | 97.5% |
| fr3/office | RGB-D + ICP (SE(3)) | voxel + radius outlier removal | 1,264,817 | 0.89 cm | 1.68 cm | 0.21% | 99.2% |
| fr3/office | RGB-only (Sim(3)) | no filtering | 5,206,746 | 10.71 cm | 23.62 cm | 59.71% | 75.7% |
| fr3/office | RGB-only (Sim(3)) | 1 cm voxel grid | 4,205,038 | 11.15 cm | 24.68 cm | 59.99% | 75.7% |
| fr3/office | RGB-only (Sim(3)) | voxel + statistical outlier removal | 4,036,629 | 10.45 cm | 23.21 cm | 58.97% | 70.5% |
| fr3/office | RGB-only + LightGlue (Sim(3)) | no filtering | 5,026,021 | 10.89 cm | 23.73 cm | 61.29% | 76.1% |
| fr3/office | RGB-only + LightGlue (Sim(3)) | 1 cm voxel grid | 4,077,932 | 11.25 cm | 24.52 cm | 61.20% | 76.1% |
| fr3/office | RGB-only + LightGlue (Sim(3)) | voxel + statistical outlier removal | 3,915,775 | 10.59 cm | 23.22 cm | 60.35% | 70.0% |
| fr3/office | RGB-only, ViT-B depth (Sim(3)) | no filtering | 4,880,739 | 9.45 cm | 21.84 cm | 55.89% | 73.5% |
| fr3/office | RGB-only, ViT-B depth (Sim(3)) | 1 cm voxel grid | 3,637,486 | 9.91 cm | 22.99 cm | 56.78% | 73.5% |
| fr3/office | RGB-only, ViT-B depth (Sim(3)) | voxel + statistical outlier removal | 3,487,768 | 9.14 cm | 21.56 cm | 55.53% | 68.7% |
| fr3/office | RGB-only, ViT-B depth (Sim(3)) | voxel + radius outlier removal | 3,583,873 | 9.63 cm | 22.42 cm | 56.31% | 71.4% |
| fr3/office | RGB-only, DISK (Sim(3)) | no filtering | 5,123,064 | 12.81 cm | 26.56 cm | 68.96% | 63.7% |
| fr3/office | RGB-only, DISK (Sim(3)) | 1 cm voxel grid | 4,198,849 | 13.04 cm | 27.37 cm | 68.32% | 63.7% |
| fr3/office | RGB-only, DISK (Sim(3)) | voxel + statistical outlier removal | 4,031,396 | 12.35 cm | 26.21 cm | 67.66% | 57.5% |
| fr3/office | RGB-only, DISK (Sim(3)) | voxel + radius outlier removal | 4,144,431 | 12.77 cm | 26.90 cm | 68.04% | 61.0% |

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
| Full RGB-D + ICP (point-to-plane), BA + loops | 30 (0 > 10 cm; max 3.7 cm, 2.2°) | 20 (0 > 10 cm; max 2.8 cm, 1.6°) | 56 (0 > 10 cm; max 3.3 cm, 1.4°) | 28 (0 > 10 cm; max 2.9 cm, 0.9°) |
| **Full RGB-only**: SuperPoint + network depth, BA + loops | 36 (5 > 10 cm; max 23.9 cm, 2.5°) | 24 (18 > 10 cm; max 44.0 cm, 6.4°) | 76 (21 > 10 cm; max 47.4 cm, 3.0°) | 37 (10 > 10 cm; max 44.6 cm, 7.2°) |
| ORB + network depth, BA + loops | 47 (14 > 10 cm; max 23.3 cm, 3.8°) | 14 (9 > 10 cm; max 38.5 cm, 11.4°) | 72 (18 > 10 cm; max 25.5 cm, 2.7°) | 40 (13 > 10 cm; max 28.5 cm, 4.7°) |
| SuperPoint + LightGlue + network depth, BA + loops | 38 (9 > 10 cm; max 23.7 cm, 5.2°) | 45 (39 > 10 cm; max 64.8 cm, 9.7°) | 79 (24 > 10 cm; max 25.2 cm, 3.7°) | 42 (13 > 10 cm; max 56.7 cm, 9.3°) |
| SuperPoint + network depth, scale aligned (0.5), BA + loops | 37 (9 > 10 cm; max 21.6 cm, 4.1°) | 24 (20 > 10 cm; max 43.4 cm, 6.4°) | 76 (21 > 10 cm; max 48.6 cm, 3.0°) | 34 (6 > 10 cm; max 17.5 cm, 1.5°) |
| SuperPoint + network depth, scale chained (1), BA + loops | 34 (5 > 10 cm; max 15.0 cm, 3.3°) | 29 (24 > 10 cm; max 52.9 cm, 7.1°) | 81 (30 > 10 cm; max 30.6 cm, 3.7°) | 34 (17 > 10 cm; max 57.2 cm, 8.8°) |
| SuperPoint + network depth (ViT-B), BA + loops | 32 (1 > 10 cm; max 10.2 cm, 2.2°) | 26 (7 > 10 cm; max 15.0 cm, 2.7°) | 78 (24 > 10 cm; max 26.0 cm, 2.4°) | 34 (2 > 10 cm; max 63.4 cm, 8.8°) |
| DISK, BA + loops | 31 (0 > 10 cm; max 3.1 cm, 1.7°) | 14 (0 > 10 cm; max 2.6 cm, 1.6°) | 57 (0 > 10 cm; max 3.4 cm, 1.3°) | 31 (1 > 10 cm; max 17.4 cm, 1.9°) |
| DISK + network depth, BA + loops | 43 (15 > 10 cm; max 23.1 cm, 3.2°) | 18 (15 > 10 cm; max 39.0 cm, 6.0°) | 74 (14 > 10 cm; max 52.3 cm, 3.7°) | 40 (13 > 10 cm; max 46.9 cm, 6.6°) |
| Full RGB-only on CUDA instead of DirectML | 38 (5 > 10 cm; max 23.5 cm, 4.5°) | 23 (19 > 10 cm; max 43.5 cm, 7.0°) | 76 (22 > 10 cm; max 50.8 cm, 3.0°) | 37 (10 > 10 cm; max 47.2 cm, 7.7°) |
<!-- END GENERATED -->
