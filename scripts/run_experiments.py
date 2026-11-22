"""Phase 7 experiment matrix: every configuration on every TUM sequence.

Runs neuroslam_vo (sequential, the reference for accuracy) once per
sequence x configuration and keeps its log, trajectory and metrics JSON under
results/phase7/<sequence>/<config>.*. Existing metrics files are skipped, so
an interrupted run can be resumed; the repository ships the published metrics,
so pass --rerun to measure again. Finally runs neuroslam_bench (Experiment 3,
CPU vs DirectML inference; LightGlue in bench_lightglue.log).

    python scripts/run_experiments.py [--rerun] [--only fr1_xyz,fr2_xyz] [--configs odo_orb,...]

Then: python scripts/make_report.py
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SEQUENCES = {
    "fr1_xyz": "rgbd_dataset_freiburg1_xyz",
    "fr1_desk": "rgbd_dataset_freiburg1_desk",
    "fr2_xyz": "rgbd_dataset_freiburg2_xyz",
    "fr3_office": "rgbd_dataset_freiburg3_long_office_household",
}

SP = ["--features", "superpoint"]
ORB = ["--features", "orb"]
LG = ["--matcher", "lightglue"]  # Phase 8: LightGlue instead of the ratio test
CAP512 = ["--max-features", "512"]  # Phase 8: half the keypoints (LightGlue's static size follows)
EDGE = ["--depth-edge", "0.02"]
NET = ["--depth", "neural"]
ALIGN = ["--depth-align", "1"]  # Phase 9: network depth's scale chained from keyframe to keyframe
ALIGN05 = ["--depth-align", "0.5"]  # ... and pulled halfway back to the network's own scale
SLAM = ["--slam"]
BA = ["--slam", "--no-loops"]

# name -> neuroslam_vo options. Kinect-depth runs first (faster), then network depth.
CONFIGS = {
    # Experiment 1 / 1b: features and depth-edge filter, odometry only, Kinect depth.
    "odo_orb": ORB,
    "odo_orb_edge": ORB + EDGE,
    "odo_sp": SP,
    "odo_sp_edge": SP + EDGE,
    # RGB-D SLAM: full system and single-factor ablations.
    "slam_sp_edge": SP + EDGE + SLAM + ["--map-eval"],  # full RGB-D system
    "slam_orb_edge": ORB + EDGE + SLAM,  # - learned features
    "ba_sp_edge": SP + EDGE + BA,  # - loop closure
    "slam_sp": SP + SLAM,  # - depth-edge filter (also: RGB-only full with Kinect depth)
    # Experiment 2: network depth replaces the Kinect (RGB only), odometry only.
    "odo_orb_net": ORB + NET,
    "odo_sp_net": SP + NET,
    # RGB-only SLAM: full system and ablations.
    "slam_sp_net": SP + NET + SLAM + ["--map-eval"],  # full RGB-only system
    "slam_orb_net": ORB + NET + SLAM,  # - learned features
    "ba_sp_net": SP + NET + BA,  # - loop closure
    # Phase 8 (Experiment 1c): LightGlue matching for SuperPoint, against the
    # ratio-test runs odo_sp / slam_sp / odo_sp_net / slam_sp_net above.
    "odo_sp_lg": SP + LG,
    "slam_sp_lg": SP + LG + SLAM,  # LightGlue for tracking and the backend
    "slam_sp_lgt": SP + LG + SLAM + ["--backend-matcher", "ratio"],  # LightGlue for tracking only
    "odo_sp_lg_net": SP + LG + NET,
    "slam_sp_lg_net": SP + LG + NET + SLAM + ["--map-eval"],  # mirrors slam_sp_net
    # Phase 8 follow-up: LightGlue only in the backend, and a 512-keypoint cap. The ratio-test runs
    # at the same cap separate the effect of the cap from that of the matcher.
    "slam_sp_lgb": SP + SLAM + ["--backend-matcher", "lightglue"],
    "odo_sp_512": SP + CAP512,
    "odo_sp_lg_512": SP + LG + CAP512,
    "slam_sp_512": SP + SLAM + CAP512,
    "slam_sp_lg_512": SP + LG + SLAM + CAP512,
    # Phase 9 (Experiment 2b): per-keyframe scale alignment of the network depth, against the
    # RGB-only runs odo_sp_net / slam_sp_net above.
    "odo_sp_net_a1": SP + NET + ALIGN,
    "slam_sp_net_a1": SP + NET + SLAM + ALIGN + ["--map-eval"],
    "odo_sp_net_a05": SP + NET + ALIGN05,
    "slam_sp_net_a05": SP + NET + SLAM + ALIGN05 + ["--map-eval"],
}


def run(cmd, log_path):
    start = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("$ " + " ".join(str(c) for c in cmd) + "\n")
        log.flush()
        code = subprocess.call([str(c) for c in cmd], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    return code, time.time() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin", default=ROOT / "build/msvc/apps/Release", type=Path)
    parser.add_argument("--data", default=ROOT / "data", type=Path)
    parser.add_argument("--out", default=ROOT / "results/phase7", type=Path)
    parser.add_argument("--only", help="comma-separated sequence keys")
    parser.add_argument("--configs", help="comma-separated configuration names")
    parser.add_argument("--no-bench", action="store_true")
    parser.add_argument("--rerun", action="store_true", help="run again even when the metrics files exist")
    args = parser.parse_args()

    sequences = args.only.split(",") if args.only else list(SEQUENCES)
    configs = args.configs.split(",") if args.configs else list(CONFIGS)
    vo = args.bin / "neuroslam_vo.exe"
    failures = 0
    # Kinect-depth configurations on all sequences first, then network depth.
    order = [c for c in configs if "net" not in c] + [c for c in configs if "net" in c]
    for config in order:
        for key in sequences:
            out_dir = args.out / key
            out_dir.mkdir(parents=True, exist_ok=True)
            metrics = out_dir / f"{config}.json"
            if metrics.exists() and not args.rerun:
                continue
            cmd = [vo, args.data / SEQUENCES[key], *CONFIGS[config], "--out", out_dir / f"{config}.txt",
                   "--metrics", metrics]
            code, seconds = run(cmd, out_dir / f"{config}.log")
            status = "ok" if code == 0 else f"FAILED ({code})"
            failures += code != 0
            print(f"{key:11s} {config:14s} {seconds:7.1f} s  {status}", flush=True)

    # Phase 7 inference benchmark, and LightGlue's (Phase 8) in its own log.
    benches = [("bench.log", ["--only", "superpoint,depth-v2-s"]),
               ("bench_lightglue.log", ["--only", "lightglue,lightglue-dyn"])]
    for name, only in benches:
        bench_log = args.out / name
        if args.no_bench or (bench_log.exists() and not args.rerun):
            continue
        code, seconds = run([args.bin / "neuroslam_bench.exe", args.data / SEQUENCES["fr1_desk"], *only], bench_log)
        failures += code != 0
        print(f"{name} {seconds:.1f} s {'ok' if code == 0 else 'FAILED'}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
