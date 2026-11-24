"""Phase 7 experiment matrix: every configuration on every TUM sequence.

Runs neuroslam_vo (sequential, the reference for accuracy) once per
sequence x configuration and keeps its log, trajectory and metrics JSON under
results/phase7/<sequence>/<config>.*. Existing metrics files are skipped, so
an interrupted run can be resumed; the repository ships the published metrics,
so pass --rerun to measure again. Then runs neuroslam_bench: Experiment 3
(CPU vs DirectML inference; LightGlue in bench_lightglue.log), Experiment 3b
(FP32 / FP16 / INT8 latency and memory, bench_precision.log), Experiment 3c
(CPU threads per operator, bench_threads.log), Experiment 3d (DirectML vs
CUDA, bench_gpu.log; needs the CUDA build, --cuda-bin) and, per sequence,
Experiment 2c (depth-model accuracy, <sequence>/depth_eval*.json).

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
DISK = ["--features", "disk"]  # Phase 11: DISK keypoints and 128-d descriptors (ratio test)
ORB = ["--features", "orb"]
LG = ["--matcher", "lightglue"]  # Phase 8: LightGlue instead of the ratio test
CAP512 = ["--max-features", "512"]  # Phase 8: half the keypoints (LightGlue's static size follows)
EDGE = ["--depth-edge", "0.02"]
NET = ["--depth", "neural"]
ALIGN = ["--depth-align", "1"]  # Phase 9: network depth's scale chained from keyframe to keyframe
ALIGN05 = ["--depth-align", "0.5"]  # ... and pulled halfway back to the network's own scale
SLAM = ["--slam"]
BA = ["--slam", "--no-loops"]
ICP = ["--icp", "refine"]  # Phase 10: the PnP pose refined by point-to-plane ICP on the depth
ICP_ONLY = ["--icp", "only"]  # ... or ICP alone, from a constant-velocity guess
POINT = ["--icp-method", "point"]  # point-to-point instead of point-to-plane
NET_B = NET + ["--depth-model", "da2-b"]  # Phase 10: Depth Anything V2 ViT-B instead of ViT-S
NET_FP16 = NET + ["--depth-model", "da2-s-fp16"]  # ... ViT-S converted to FP16
CUDA = ["--device", "cuda"]  # Phase 11: the CUDA build (--cuda-bin) instead of DirectML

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
    # Phase 10 (Experiment 4): ICP on the Kinect depth, against odo_orb / odo_sp / slam_sp_edge.
    "odo_orb_icp": ORB + ICP,
    "odo_orb_icp_point": ORB + ICP + POINT,
    "odo_sp_icp": SP + ICP,
    "odo_icp": ICP_ONLY,  # no feature matching at all
    "odo_icp_point": ICP_ONLY + POINT,
    "slam_sp_edge_icp": SP + EDGE + SLAM + ICP + ["--map-eval"],  # full RGB-D system + ICP
    # Phase 10 (Experiment 2c): other depth networks for RGB-only tracking, against odo_sp_net / slam_sp_net.
    "odo_sp_net_b": SP + NET_B,
    "slam_sp_net_b": SP + NET_B + SLAM + ["--map-eval"],
    "odo_sp_net_fp16": SP + NET_FP16,
    # Phase 11 (Experiment 1d): DISK features, against odo_orb / odo_sp, slam_sp and slam_sp_net.
    "odo_disk": DISK,
    "slam_disk": DISK + SLAM,
    "slam_disk_net": DISK + NET + SLAM + ["--map-eval"],
    # Phase 11 (Experiment 3d): the full RGB-only system on CUDA, against slam_sp_net on DirectML.
    "slam_sp_net_cuda": SP + NET + SLAM + CUDA + ["--map-eval"],
}

# Experiment 2c: depth models scored per sequence against the Kinect (neuroslam_bench --depth-eval).
# INT8 (dynamic quantization, a CPU format) is scored on the CPU against the FP32 model there.
DEPTH_EVALS = {
    "depth_eval.json": ["--depth-models", "da2-s,da2-s-fp16,da2-b,midas-s", "--device", "dml"],
    "depth_eval_cpu.json": ["--depth-models", "da2-s,da2-s-int8", "--device", "cpu"],
}

# Experiment 3b: one bench process per model and device, so a row's memory growth is that model's alone.
PRECISION_MODELS = ["superpoint", "superpoint-fp16", "superpoint-int8", "depth-v2-s", "depth-v2-s-fp16",
                    "depth-v2-s-int8", "depth-v2-b", "midas-s"]

# Experiment 3c: ONNX Runtime's CPU threads per operator; 0 is its default (one per physical core).
THREAD_COUNTS = [1, 2, 4, 8, 16, 0]

# Experiment 3d: DirectML (--bin) against CUDA (--cuda-bin), one bench process per model and device.
GPU_MODELS = ["superpoint", "superpoint-fp16", "disk", "lightglue", "depth-v2-s", "depth-v2-s-fp16", "depth-v2-b"]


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
    parser.add_argument("--cuda-bin", default=ROOT / "build/msvc-cuda/apps/Release", type=Path,
                        help="the CUDA build (preset msvc-cuda), for the *_cuda runs and bench_gpu.log")
    parser.add_argument("--data", default=ROOT / "data", type=Path)
    parser.add_argument("--out", default=ROOT / "results/phase7", type=Path)
    parser.add_argument("--only", help="comma-separated sequence keys")
    parser.add_argument("--configs", help="comma-separated configuration names")
    parser.add_argument("--no-bench", action="store_true")
    parser.add_argument("--rerun", action="store_true", help="run again even when the metrics files exist")
    args = parser.parse_args()

    sequences = args.only.split(",") if args.only else list(SEQUENCES)
    configs = args.configs.split(",") if args.configs else list(CONFIGS)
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
            vo = (args.cuda_bin if CUDA[1] in CONFIGS[config] else args.bin) / "neuroslam_vo.exe"
            if not vo.exists():
                print(f"{key:11s} {config:14s} skipped: no {vo}", flush=True)
                continue
            cmd = [vo, args.data / SEQUENCES[key], *CONFIGS[config], "--out", out_dir / f"{config}.txt",
                   "--metrics", metrics]
            code, seconds = run(cmd, out_dir / f"{config}.log")
            status = "ok" if code == 0 else f"FAILED ({code})"
            failures += code != 0
            print(f"{key:11s} {config:14s} {seconds:7.1f} s  {status}", flush=True)

    bench = args.bin / "neuroslam_bench.exe"
    if not args.no_bench:
        for key in sequences:
            for name, options in DEPTH_EVALS.items():
                out = args.out / key / name
                if out.exists() and not args.rerun:
                    continue
                code, seconds = run([bench, args.data / SEQUENCES[key], "--depth-eval", out, *options],
                                    out.with_suffix(".log"))
                failures += code != 0
                print(f"{key:11s} {name:20s} {seconds:7.1f} s  {'ok' if code == 0 else 'FAILED'}", flush=True)

        precision_log = args.out / "bench_precision.log"
        if not precision_log.exists() or args.rerun:
            parts = []
            for model in PRECISION_MODELS:
                for device in ["cpu", "dml"]:
                    part = args.out / f"bench_precision_{model}_{device}.part"
                    code, _ = run([bench, args.data / SEQUENCES["fr1_desk"], "--only", model, "--devices", device],
                                  part)
                    failures += code != 0
                    parts.append(part)
            with open(precision_log, "w", encoding="utf-8") as log:
                for part in parts:
                    log.write(part.read_text(encoding="utf-8"))
                    part.unlink()
            print(f"bench_precision.log ({len(parts)} processes) done", flush=True)

        threads_log = args.out / "bench_threads.log"
        if not threads_log.exists() or args.rerun:
            parts = []
            for threads in THREAD_COUNTS:
                part = args.out / f"bench_threads_{threads}.part"
                code, _ = run([bench, args.data / SEQUENCES["fr1_desk"], "--only", "superpoint,depth-v2-s",
                               "--devices", "cpu", "--threads", threads, "--iterations", 20], part)
                failures += code != 0
                parts.append(part)
            with open(threads_log, "w", encoding="utf-8") as log:
                for part in parts:
                    log.write(part.read_text(encoding="utf-8"))
                    part.unlink()
            print(f"bench_threads.log ({len(parts)} processes) done", flush=True)

        gpu_log = args.out / "bench_gpu.log"
        cuda_bench = args.cuda_bin / "neuroslam_bench.exe"
        if cuda_bench.exists() and (not gpu_log.exists() or args.rerun):
            parts = []
            for model in GPU_MODELS:
                for device, binary in [("dml", bench), ("cuda", cuda_bench)]:
                    part = args.out / f"bench_gpu_{model}_{device}.part"
                    code, _ = run([binary, args.data / SEQUENCES["fr1_desk"], "--only", model, "--devices", device],
                                  part)
                    failures += code != 0
                    parts.append(part)
            with open(gpu_log, "w", encoding="utf-8") as log:
                for part in parts:
                    log.write(part.read_text(encoding="utf-8"))
                    part.unlink()
            print(f"bench_gpu.log ({len(parts)} processes) done", flush=True)

    # Phase 7 inference benchmark, and LightGlue's (Phase 8) in its own log.
    benches = [("bench.log", ["--only", "superpoint,depth-v2-s"]),
               ("bench_lightglue.log", ["--only", "lightglue,lightglue-dyn"])]
    for name, only in benches:
        bench_log = args.out / name
        if args.no_bench or (bench_log.exists() and not args.rerun):
            continue
        code, seconds = run([bench, args.data / SEQUENCES["fr1_desk"], *only], bench_log)
        failures += code != 0
        print(f"{name} {seconds:.1f} s {'ok' if code == 0 else 'FAILED'}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
