"""Builds the Phase 7 report (and the results of Phases 8-10) from results/phase7
(see run_experiments.py).

Writes the tables between the GENERATED markers of docs/EXPERIMENTS.md (text
outside the markers is kept) and the figures to docs/figures/.

    python scripts/make_report.py
"""

import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results/phase7"
DOC = ROOT / "docs/EXPERIMENTS.md"
FIGURES = ROOT / "docs/figures"
BEGIN, END = "<!-- BEGIN GENERATED -->", "<!-- END GENERATED -->"

SEQUENCES = ["fr1_xyz", "fr1_desk", "fr2_xyz", "fr3_office"]
SEQ_LABEL = {"fr1_xyz": "fr1/xyz", "fr1_desk": "fr1/desk", "fr2_xyz": "fr2/xyz", "fr3_office": "fr3/office"}

# Configurations: label, depth source. Network-depth runs are scored with Sim(3) ATE.
CONFIGS = {
    "odo_orb": ("ORB, odometry", "kinect"),
    "odo_orb_edge": ("ORB + edge filter, odometry", "kinect"),
    "odo_sp": ("SuperPoint, odometry", "kinect"),
    "odo_sp_edge": ("SuperPoint + edge filter, odometry", "kinect"),
    "slam_sp_edge": ("**Full RGB-D**: SuperPoint + edge filter, BA + loops", "kinect"),
    "slam_orb_edge": ("ORB + edge filter, BA + loops", "kinect"),
    "ba_sp_edge": ("SuperPoint + edge filter, BA only", "kinect"),
    "slam_sp": ("SuperPoint, BA + loops", "kinect"),
    "odo_orb_net": ("ORB + network depth, odometry", "net"),
    "odo_sp_net": ("SuperPoint + network depth, odometry", "net"),
    "slam_sp_net": ("**Full RGB-only**: SuperPoint + network depth, BA + loops", "net"),
    "slam_orb_net": ("ORB + network depth, BA + loops", "net"),
    "ba_sp_net": ("SuperPoint + network depth, BA only", "net"),
    # Phase 8: LightGlue matching instead of the ratio test.
    "odo_sp_lg": ("SuperPoint + LightGlue, odometry", "kinect"),
    "slam_sp_lgt": ("SuperPoint + LightGlue (tracking only), BA + loops", "kinect"),
    "slam_sp_lg": ("SuperPoint + LightGlue, BA + loops", "kinect"),
    "odo_sp_lg_net": ("SuperPoint + LightGlue + network depth, odometry", "net"),
    "slam_sp_lg_net": ("SuperPoint + LightGlue + network depth, BA + loops", "net"),
    # Phase 8 follow-up: LightGlue only in the backend; 512 keypoints instead of 1000.
    "slam_sp_lgb": ("SuperPoint + LightGlue (backend only), BA + loops", "kinect"),
    "odo_sp_512": ("SuperPoint 512 keypoints, odometry", "kinect"),
    "odo_sp_lg_512": ("SuperPoint 512 keypoints + LightGlue, odometry", "kinect"),
    "slam_sp_512": ("SuperPoint 512 keypoints, BA + loops", "kinect"),
    "slam_sp_lg_512": ("SuperPoint 512 keypoints + LightGlue, BA + loops", "kinect"),
    # Phase 9: per-keyframe scale alignment of the network depth (--depth-align A).
    "odo_sp_net_a05": ("SuperPoint + network depth, scale aligned (0.5), odometry", "net"),
    "odo_sp_net_a1": ("SuperPoint + network depth, scale chained (1), odometry", "net"),
    "slam_sp_net_a05": ("SuperPoint + network depth, scale aligned (0.5), BA + loops", "net"),
    "slam_sp_net_a1": ("SuperPoint + network depth, scale chained (1), BA + loops", "net"),
    # Phase 10: ICP on the depth images (--icp refine | only), and other depth networks.
    "odo_orb_icp": ("ORB, PnP + ICP (point-to-plane), odometry", "kinect"),
    "odo_orb_icp_point": ("ORB, PnP + ICP (point-to-point), odometry", "kinect"),
    "odo_sp_icp": ("SuperPoint, PnP + ICP (point-to-plane), odometry", "kinect"),
    "odo_icp": ("ICP only (point-to-plane), odometry", "kinect"),
    "odo_icp_point": ("ICP only (point-to-point), odometry", "kinect"),
    "slam_sp_edge_icp": ("Full RGB-D + ICP (point-to-plane), BA + loops", "kinect"),
    "odo_sp_net_fp16": ("SuperPoint + network depth (ViT-S FP16), odometry", "net"),
    "odo_sp_net_b": ("SuperPoint + network depth (ViT-B), odometry", "net"),
    "slam_sp_net_b": ("SuperPoint + network depth (ViT-B), BA + loops", "net"),
    # Phase 11: DISK features, and the full RGB-only system on the CUDA build.
    "odo_disk": ("DISK, odometry", "kinect"),
    "slam_disk": ("DISK, BA + loops", "kinect"),
    "slam_disk_net": ("DISK + network depth, BA + loops", "net"),
    "slam_sp_net_cuda": ("Full RGB-only on CUDA instead of DirectML", "net"),
}

# Experiment 1c: each system with the ratio test (first, the baseline) and LightGlue.
MATCHER_GROUPS = [
    ("Odometry, Kinect depth (SE(3))", "ate_m", [("ratio test", "odo_sp"), ("LightGlue", "odo_sp_lg")]),
    ("BA + loops, Kinect depth (SE(3))", "ate_m",
     [("ratio test", "slam_sp"), ("LightGlue in tracking only", "slam_sp_lgt"),
      ("LightGlue in the backend only", "slam_sp_lgb"), ("LightGlue", "slam_sp_lg")]),
    ("Odometry, network depth (Sim(3))", "ate_sim3_m", [("ratio test", "odo_sp_net"), ("LightGlue", "odo_sp_lg_net")]),
    ("BA + loops, network depth (Sim(3))", "ate_sim3_m",
     [("ratio test", "slam_sp_net"), ("LightGlue", "slam_sp_lg_net")]),
]

# Experiment 1d: 512 instead of 1000 keypoints per frame, both matchers (baseline: ratio test, 1000).
CAP_GROUPS = [
    ("Odometry, Kinect depth (SE(3))", "ate_m",
     [("ratio test, 1000", "odo_sp"), ("ratio test, 512", "odo_sp_512"), ("LightGlue, 1000", "odo_sp_lg"),
      ("LightGlue, 512", "odo_sp_lg_512")]),
    ("BA + loops, Kinect depth (SE(3))", "ate_m",
     [("ratio test, 1000", "slam_sp"), ("ratio test, 512", "slam_sp_512"), ("LightGlue, 1000", "slam_sp_lg"),
      ("LightGlue, 512", "slam_sp_lg_512")]),
]

# Experiment 2b (Phase 9): network depth with its per-keyframe scale aligned (baseline: off).
ALIGN_GROUPS = [
    ("Odometry, network depth (Sim(3))", "ate_sim3_m",
     [("off", "odo_sp_net"), ("0.5", "odo_sp_net_a05"), ("1 (chain)", "odo_sp_net_a1")]),
    ("BA + loops, network depth (Sim(3))", "ate_sim3_m",
     [("off", "slam_sp_net"), ("0.5", "slam_sp_net_a05"), ("1 (chain)", "slam_sp_net_a1")]),
]

# Experiment 4 (Phase 10): ICP on the Kinect depth (baseline: PnP alone).
ICP_GROUPS = [
    ("ORB odometry", "ate_m",
     [("PnP", "odo_orb"), ("PnP + ICP, point-to-plane", "odo_orb_icp"), ("PnP + ICP, point-to-point", "odo_orb_icp_point"),
      ("ICP only, point-to-plane", "odo_icp"), ("ICP only, point-to-point", "odo_icp_point")]),
    ("SuperPoint odometry", "ate_m", [("PnP", "odo_sp"), ("PnP + ICP, point-to-plane", "odo_sp_icp")]),
    ("Full RGB-D, BA + loops", "ate_m", [("PnP", "slam_sp_edge"), ("PnP + ICP, point-to-plane", "slam_sp_edge_icp")]),
]

# Experiment 2c (Phase 10): the depth network behind RGB-only tracking (baseline: ViT-S FP32).
DEPTH_GROUPS = [
    ("Odometry, network depth (Sim(3))", "ate_sim3_m",
     [("ViT-S", "odo_sp_net"), ("ViT-S, FP16", "odo_sp_net_fp16"), ("ViT-B", "odo_sp_net_b")]),
    ("BA + loops, network depth (Sim(3))", "ate_sim3_m", [("ViT-S", "slam_sp_net"), ("ViT-B", "slam_sp_net_b")]),
]

# Experiment 1e (Phase 11): DISK features (ratio test), against SuperPoint (the baseline) and ORB.
DISK_GROUPS = [
    ("Odometry, Kinect depth (SE(3))", "ate_m", [("SuperPoint", "odo_sp"), ("ORB", "odo_orb"), ("DISK", "odo_disk")]),
    ("BA + loops, Kinect depth (SE(3))", "ate_m", [("SuperPoint", "slam_sp"), ("DISK", "slam_disk")]),
    ("BA + loops, network depth (Sim(3))", "ate_sim3_m",
     [("SuperPoint", "slam_sp_net"), ("ORB", "slam_orb_net"), ("DISK", "slam_disk_net")]),
]

# Experiment 3d (Phase 11): the full RGB-only system with each GPU execution provider.
CUDA_GROUPS = [
    ("Full RGB-only, BA + loops (Sim(3))", "ate_sim3_m", [("DirectML", "slam_sp_net"), ("CUDA", "slam_sp_net_cuda")]),
]

# Experiment 2c: depth models in the per-sequence evaluations (file, model) and their row labels.
DEPTH_EVAL_ROWS = [
    ("depth_eval.json", "da2-s", "Depth Anything V2-S (metric indoor)", "DirectML"),
    ("depth_eval.json", "da2-s-fp16", "Depth Anything V2-S, FP16", "DirectML"),
    ("depth_eval.json", "da2-b", "Depth Anything V2-B (metric indoor)", "DirectML"),
    ("depth_eval.json", "midas-s", "MiDaS v2.1 small (relative)", "DirectML"),
    ("depth_eval_cpu.json", "da2-s", "Depth Anything V2-S", "CPU"),
    ("depth_eval_cpu.json", "da2-s-int8", "Depth Anything V2-S, INT8", "CPU"),
]

# Reference palette (dataviz skill, light mode): categorical slots in fixed order.
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def load():
    data = {}
    for seq in SEQUENCES:
        for cfg in CONFIGS:
            path = RESULTS / seq / f"{cfg}.json"
            if path.exists():
                data[(seq, cfg)] = json.loads(path.read_text(encoding="utf-8"))
    return data


def num(x):
    return 0.0 if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def ate_cm(m, cfg):
    """Headline ATE: SE(3) with Kinect depth, Sim(3) with network depth (no metric scale)."""
    key = "ate_sim3_m" if CONFIGS[cfg][1] == "net" else "ate_m"
    return 100 * m["final"][key]


def stage_ms(m):
    lat = m["latency_ms"]
    frames = m["frames"]

    def amortized(name):
        s = lat.get(name)
        return num(s["mean"]) * num(s["n"]) / frames if s and num(s["n"]) else 0.0

    return {
        "depth network": num(lat["depth"]["mean"]) if num(lat["depth"]["n"]) else 0.0,
        "features": num(lat["extract"]["mean"]),
        "tracking": num(lat["track"]["mean"]),
        "backend": amortized("backend_per_kf"),
        "map": amortized("map_per_kf"),
    }


def processing_ms(m):
    """Per-frame time without disk loading."""
    return num(m["latency_ms"]["total"]["mean"]) - num(m["latency_ms"]["load"]["mean"])


def fmt(x, digits=2):
    return "–" if x is None else f"{x:.{digits}f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def main_table(data):
    header = ["Configuration", "ATE"] + [SEQ_LABEL[s] for s in SEQUENCES] + ["Mean", "ms / frame"]
    rows = []
    for cfg, (label, depth) in CONFIGS.items():
        cells = [ate_cm(data[(s, cfg)], cfg) if (s, cfg) in data else None for s in SEQUENCES]
        times = [processing_ms(data[(s, cfg)]) for s in SEQUENCES if (s, cfg) in data]
        rows.append([label, "Sim(3)" if depth == "net" else "SE(3)"] + [fmt(c) for c in cells] +
                    [fmt(mean(cells)), fmt(mean(times), 1)])
    return table(header, rows)


def exp1_table(data):
    header = ["Sequence", "Features", "Edge filter", "Inliers / frame", "ATE SE(3)", "ATE Sim(3) (scale)",
              "RPE trans / rot (per s)"]
    rows = []
    for seq in SEQUENCES:
        for cfg, feat, edge in [("odo_orb", "ORB", "off"), ("odo_orb_edge", "ORB", "0.02"),
                                ("odo_sp", "SuperPoint", "off"), ("odo_sp_edge", "SuperPoint", "0.02")]:
            m = data.get((seq, cfg))
            if not m:
                continue
            f = m["final"]
            rows.append([SEQ_LABEL[seq], feat, edge, f"{m['inliers']:.0f}", f"{100 * f['ate_m']:.2f} cm",
                         f"{100 * f['ate_sim3_m']:.2f} cm ({f['sim3_scale']:.3f})",
                         f"{100 * f['rpe_trans_m']:.2f} cm / {f['rpe_rot_deg']:.2f}°"])
    return table(header, rows)


def exp1c_table(data, systems=(("odo_orb", "ORB + ratio test"), ("odo_sp", "SuperPoint + ratio test"),
                               ("odo_sp_lg", "SuperPoint + LightGlue"))):
    header = ["Sequence", "Features + matcher", "Correspondences / frame", "Inliers / frame", "Inlier share",
              "ATE SE(3)", "RPE trans / rot (per s)", "Tracking p50 / p95"]
    rows = []
    for seq in SEQUENCES:
        for cfg, name in systems:
            m = data.get((seq, cfg))
            if not m:
                continue
            f, track = m["final"], m["latency_ms"]["track"]
            share = m["inliers"] / m["correspondences"] if m["correspondences"] else 0.0
            rows.append([SEQ_LABEL[seq], name, f"{m['correspondences']:.0f}", f"{m['inliers']:.0f}", f"{share:.0%}",
                         f"{100 * f['ate_m']:.2f} cm", f"{100 * f['rpe_trans_m']:.2f} cm / {f['rpe_rot_deg']:.2f}°",
                         f"{track['p50']:.1f} / {track['p95']:.1f} ms"])
    return table(header, rows)


def matcher_table(data, groups=MATCHER_GROUPS, variant="Matcher", baseline="ratio test", system="System (SuperPoint)"):
    """ATE per sequence for each group's variants; the first variant of a group is its baseline."""
    header = [system, variant] + [SEQ_LABEL[s] for s in SEQUENCES] + \
             ["Mean", f"Change vs {baseline}", "ms / frame", "Keyframes (all sequences)"]
    rows = []
    for system, key, variants in groups:
        base = [100 * data[(s, variants[0][1])]["final"][key] if (s, variants[0][1]) in data else None
                for s in SEQUENCES]
        for i, (matcher, cfg) in enumerate(variants):
            vals = [100 * data[(s, cfg)]["final"][key] if (s, cfg) in data else None for s in SEQUENCES]
            ratios = [v / b for v, b in zip(vals, base) if v is not None and b]
            change = "–" if i == 0 or not ratios else f"{100 * (math.prod(ratios) ** (1 / len(ratios)) - 1):+.0f}%"
            times = [processing_ms(data[(s, cfg)]) for s in SEQUENCES if (s, cfg) in data]
            keyframes = sum(data[(s, cfg)]["keyframes"] for s in SEQUENCES if (s, cfg) in data)
            rows.append([system if i == 0 else "", matcher] + [fmt(v) for v in vals] +
                        [fmt(mean(vals)), change, fmt(mean(times), 1), f"{keyframes:.0f}"])
    return table(header, rows)


def exp2_table(data):
    header = ["Sequence", "AbsRel raw", "δ<1.25 raw", "AbsRel scaled", "δ<1.25 scaled", "Median scale",
              "ORB + net ATE SE(3) / Sim(3) (scale)", "SuperPoint + net ATE SE(3) / Sim(3) (scale)"]
    rows = []
    for seq in SEQUENCES:
        m = data.get((seq, "odo_sp_net"))
        o = data.get((seq, "odo_orb_net"))
        if not m:
            continue
        raw, sc = m["depth_raw"], m["depth_scaled"]

        def ate(r):
            if not r:
                return "–"
            f = r["final"]
            return f"{100 * f['ate_m']:.1f} / {100 * f['ate_sim3_m']:.2f} cm ({f['sim3_scale']:.3f})"

        rows.append([SEQ_LABEL[seq], f"{raw['abs_rel']:.3f}", f"{raw['delta1']:.3f}", f"{sc['abs_rel']:.3f}",
                     f"{sc['delta1']:.3f}", f"{sc['scale']:.3f}", ate(o), ate(m)])
    return table(header, rows)


def exp2b_tables(data):
    """Keyframe depth scale against the Kinect (spread within each sequence), and the RGB-only maps."""
    header = ["Sequence", "Keyframes", "CV: network", "CV: 0.5", "CV: 1 (chain)", "p90 / p10: network",
              "p90 / p10: 0.5", "p90 / p10: 1 (chain)", "Tracked frames without an estimate"]
    rows = []
    for seq in SEQUENCES:
        a05, a1 = data.get((seq, "odo_sp_net_a05")), data.get((seq, "odo_sp_net_a1"))
        if not a05 or not a1 or "keyframe_depth_scale" not in a1:
            continue
        raw, used05, used1 = (a1["keyframe_depth_scale"]["raw"], a05["keyframe_depth_scale"]["used"],
                              a1["keyframe_depth_scale"]["used"])
        missing = a05["keyframe_depth_scale"]["missing_estimates"] + a1["keyframe_depth_scale"]["missing_estimates"]
        rows.append([SEQ_LABEL[seq], f"{a1['keyframes']:.0f}", f"{100 * raw['cv']:.1f}%", f"{100 * used05['cv']:.1f}%",
                     f"{100 * used1['cv']:.1f}%", f"{raw['p90'] / raw['p10']:.2f}",
                     f"{used05['p90'] / used05['p10']:.2f}", f"{used1['p90'] / used1['p10']:.2f}", f"{missing:.0f}"])
    scale_table = table(header, rows)

    # Diagnostics of the A = 1 runs: how wrong each estimate is, and whether the network's scale drifts.
    diag_header = ["Sequence", "Estimate error, new keyframes: mean", "std", "Estimate error, all frames: std",
                   "Network scale autocorrelation: lag 1", "lag 5", "lag 10", "lag 20"]
    diag_rows = []
    for seq in SEQUENCES:
        a1 = data.get((seq, "odo_sp_net_a1"))
        k = a1.get("keyframe_depth_scale", {}) if a1 else {}
        if "estimate_log_error_keyframes" not in k or "raw_autocorrelation" not in k:
            continue
        kf, frames, ac = k["estimate_log_error_keyframes"], k["estimate_log_error"], k["raw_autocorrelation"]
        diag_rows.append([SEQ_LABEL[seq], f"{100 * kf['mean']:+.2f}%", f"{100 * kf['std']:.2f}%",
                          f"{100 * frames['std']:.2f}%"] +
                         [f"{ac[f'lag{lag}']:.2f}" if f"lag{lag}" in ac else "–" for lag in (1, 5, 10, 20)])
    diag_table = table(diag_header, diag_rows)

    map_rows = []
    for seq in SEQUENCES:
        cells = []
        for cfg in ["slam_sp_net", "slam_sp_net_a05", "slam_sp_net_a1"]:
            m = data.get((seq, cfg))
            cells.append(m["map"]["filtered"] if m and "map" in m else None)
        if not any(cells):
            continue
        map_rows.append([SEQ_LABEL[seq]] + [f"{100 * c['accuracy_mean_m']:.2f} cm" if c else "–" for c in cells] +
                        [f"{100 * c['completeness_5cm']:.1f}%" if c else "–" for c in cells])
    map_header = ["Sequence", "Mean error: off", "0.5", "1 (chain)", "Completeness (5 cm): off", "0.5", "1 (chain)"]
    return scale_table, diag_table, table(map_header, map_rows)


def exp3_tables(data):
    rows = []
    pattern = re.compile(r"^(\S+)\s+(cpu|dml)\s+(\d+x\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")
    # bench.log: Phase 7 (images); bench_lightglue.log: Phase 8 (input = keypoints per image).
    for bench in [RESULTS / "bench.log", RESULTS / "bench_lightglue.log"]:
        if not bench.exists():
            continue
        found = {}
        for line in bench.read_text(encoding="utf-8").splitlines():
            g = pattern.match(line)
            if g:
                found[(g[1], g[3], g[2])] = (float(g[5]), float(g[6]))
        for (model, size) in dict.fromkeys((k[0], k[1]) for k in found):
            cpu, dml = found.get((model, size, "cpu")), found.get((model, size, "dml"))
            if cpu and dml:
                label = size + " keypoints" if model.startswith("lightglue") else size
                rows.append([model, label, f"{cpu[0]:.1f} / {cpu[1]:.1f} ms", f"{dml[0]:.1f} / {dml[1]:.1f} ms",
                             f"{cpu[0] / dml[0]:.0f}×"])
    bench_table = table(["Model", "Input", "CPU p50 / p95", "DirectML p50 / p95", "Speed-up"], rows) if rows else \
        "_bench.log missing_"
    seq_rows = []

    def p50_p95(m, key):
        s = m["latency_ms"].get(key) if m else None
        return f"{s['p50']:.1f} / {s['p95']:.1f} ms" if s and num(s["n"]) else "–"

    for seq in SEQUENCES:
        sp, net = data.get((seq, "odo_sp")), data.get((seq, "odo_sp_net"))
        lg, lg512 = data.get((seq, "odo_sp_lg")), data.get((seq, "odo_sp_lg_512"))
        if not sp or not net:
            continue
        seq_rows.append([SEQ_LABEL[seq], p50_p95(sp, "extract_inference"), p50_p95(net, "depth_inference"),
                         p50_p95(lg, "match_inference"), p50_p95(lg512, "match_inference")])
    seq_table = table(["Sequence", "SuperPoint inference p50 / p95", "Depth inference (518×392) p50 / p95",
                       "LightGlue inference, 1000 keypoints p50 / p95", "LightGlue inference, 512 keypoints p50 / p95"],
                      seq_rows)
    return bench_table, seq_table


def icp_detail_table(data):
    """ICP's own numbers in the odometry runs: how often its pose was used, and its fit."""
    header = ["Sequence", "Configuration", "ICP pose used", "Fitness", "RMSE", "Keyframes", "Tracking p50 / p95"]
    rows = []
    for seq in SEQUENCES:
        for cfg in ["odo_orb", "odo_orb_icp", "odo_orb_icp_point", "odo_icp", "odo_icp_point"]:
            m = data.get((seq, cfg))
            if not m:
                continue
            icp, track = m.get("icp"), m["latency_ms"]["track"]
            used = f"{icp['accepted'] / (m['frames'] - 1):.1%}" if icp else "–"
            rows.append([SEQ_LABEL[seq], CONFIGS[cfg][0].replace(", odometry", ""), used,
                         f"{icp['fitness']:.3f}" if icp else "–", f"{100 * icp['rmse_m']:.2f} cm" if icp else "–",
                         f"{m['keyframes']:.0f}", f"{track['p50']:.1f} / {track['p95']:.1f} ms"])
    return table(header, rows)


def depth_eval_table():
    """Experiment 2c: every depth model against the Kinect, mean over each sequence's evaluated frames."""
    evals = {}
    for seq in SEQUENCES:
        for name in {row[0] for row in DEPTH_EVAL_ROWS}:
            path = RESULTS / seq / name
            if path.exists():
                evals[(seq, name)] = json.loads(path.read_text(encoding="utf-8"))
    if not evals:
        return "_depth_eval*.json missing_", 0
    header = ["Model", "Device", "Output"] + [f"AbsRel {SEQ_LABEL[s]}" for s in SEQUENCES] + \
             ["Mean AbsRel", "Mean δ<1.25", "Median-scaled AbsRel", "Raw AbsRel", "Inference p50", "RAM", "GPU memory"]
    rows = []
    frames = 0
    for name, model, label, device in DEPTH_EVAL_ROWS:
        runs = [evals[(s, name)]["models"].get(model) if (s, name) in evals else None for s in SEQUENCES]
        if not any(runs):
            continue
        frames = max(frames, sum(int(r["frames"]) for r in runs if r))
        ok = [r for r in runs if r]
        metric = ok[0]["output"] == "metric"
        rows.append([label, device, "metric" if metric else "relative inverse"] +
                    [f"{r['affine']['abs_rel']:.3f}" if r else "–" for r in runs] +
                    [f"{mean([r['affine']['abs_rel'] for r in ok]):.3f}", f"{mean([r['affine']['delta1'] for r in ok]):.3f}",
                     f"{mean([r['median']['abs_rel'] for r in ok]):.3f}" if metric else "–",
                     f"{mean([r['raw']['abs_rel'] for r in ok]):.3f}" if metric else "–",
                     f"{mean([r['inference_ms']['p50'] for r in ok]):.1f} ms",
                     f"{mean([r['ram_mb'] for r in ok]):.0f} MB",
                     f"{mean([r['gpu_mb'] for r in ok]):.0f} MB" if all("gpu_mb" in r for r in ok) else "–"])
    return table(header, rows), frames


def precision_table():
    """Experiment 3b: bench_precision.log, one bench process per model and device."""
    log = RESULTS / "bench_precision.log"
    if not log.exists():
        return "_bench_precision.log missing_"
    row = re.compile(r"^(\S+)\s+(cpu|dml)\s+(\d+x\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)\s+(\S+)")
    unsupported = re.compile(r"^(\S+)\s+(cpu|dml)\s+unsupported")
    found = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        if g := row.match(line):
            found.setdefault((g[1], g[2]), (g[3], float(g[5]), float(g[6]), g[8], g[9]))
        elif g := unsupported.match(line):
            found.setdefault((g[1], g[2]), None)
    header = ["Model", "Input", "CPU p50 / p95", "CPU RAM", "DirectML p50 / p95", "DirectML RAM", "DirectML GPU memory"]
    rows = []
    for model in dict.fromkeys(k[0] for k in found):
        cells = []
        size = next((found[(model, d)][0] for d in ("cpu", "dml") if found.get((model, d))), "–")
        for device in ("cpu", "dml"):
            r = found.get((model, device), "missing")
            if r is None or r == "missing":
                cells += ["unsupported" if r is None else "–", "–"] + (["–"] if device == "dml" else [])
                continue
            cells += [f"{r[1]:.1f} / {r[2]:.1f} ms", f"{r[3]} MB"] + ([f"{r[4]} MB"] if device == "dml" else [])
        rows.append([model, size] + cells)
    return table(header, rows)


def threads_table():
    """Experiment 3c: bench_threads.log, one CPU bench process per thread count."""
    log = RESULTS / "bench_threads.log"
    if not log.exists():
        return "_bench_threads.log missing_"
    threads_line = re.compile(r"^cpu threads per operator: (\d+)")
    row = re.compile(r"^(\S+)\s+cpu\s+(\d+x\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")
    found, threads = {}, None
    for line in log.read_text(encoding="utf-8").splitlines():
        if g := threads_line.match(line):
            threads = int(g[1])
        elif (g := row.match(line)) and threads is not None and g[2] != "686x518":
            found[(g[1], threads)] = (g[2], float(g[4]), float(g[5]))
    models = list(dict.fromkeys(k[0] for k in found))
    counts = sorted({k[1] for k in found}, key=lambda t: (t == 0, t))
    header = ["CPU threads per operator"] + [f"{m} ({found[(m, counts[0])][0]}) p50 / p95" for m in models]
    rows = []
    for t in counts:
        cells = []
        for m in models:
            r = found.get((m, t))
            cells.append(f"{r[1]:.1f} / {r[2]:.1f} ms" if r else "–")
        rows.append(["default (0)" if t == 0 else str(t)] + cells)
    return table(header, rows)


def gpu_table():
    """Experiment 3d: bench_gpu.log, one bench process per model and device (DirectML and CUDA builds)."""
    log = RESULTS / "bench_gpu.log"
    if not log.exists():
        return "_bench_gpu.log missing_"
    row = re.compile(r"^(\S+)\s+(dml|cuda)\s+(\d+x\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)\s+(\S+)")
    unsupported = re.compile(r"^(\S+)\s+(dml|cuda)\s+unsupported")
    # A model's k-th row on one device pairs with its k-th row on the other. LightGlue's input is the keypoint
    # count of each image, which differs by a keypoint or two between the devices' SuperPoint.
    found, models, count = {}, {}, {}
    for line in log.read_text(encoding="utf-8").splitlines():
        g = row.match(line) or unsupported.match(line)
        if not g:
            continue
        k = count[(g[1], g[2])] = count.get((g[1], g[2]), -1) + 1
        found[(g[1], k, g[2])] = (g[3], float(g[5]), float(g[6]), g[9]) if g.re is row else None
        models.setdefault((g[1], k), None)
    header = ["Model", "Input", "DirectML p50 / p95", "CUDA p50 / p95", "CUDA / DirectML (p50)",
              "DirectML GPU memory", "CUDA GPU memory"]
    rows = []
    for model, k in models:
        dml, cuda = found.get((model, k, "dml")), found.get((model, k, "cuda"))
        sizes = list(dict.fromkeys(r[0] for r in (dml, cuda) if r))
        cells = [f"{r[1]:.1f} / {r[2]:.1f} ms" if r else "unsupported" for r in (dml, cuda)]
        ratio = f"{cuda[1] / dml[1]:.2f}×" if dml and cuda else "–"
        rows.append([model, " / ".join(sizes) or "–"] + cells + [ratio] + [f"{r[3]} MB" if r else "–" for r in (dml, cuda)])
    return table(header, rows)


def ablation_table(data, full, rows_spec, metric):
    header = ["Configuration"] + [SEQ_LABEL[s] for s in SEQUENCES] + ["Mean", "Change vs full"]
    key = "ate_sim3_m" if metric == "sim3" else "ate_m"
    full_vals = [100 * data[(s, full)]["final"][key] if (s, full) in data else None for s in SEQUENCES]
    rows = []
    for label, cfg in rows_spec:
        vals = [100 * data[(s, cfg)]["final"][key] if (s, cfg) in data else None for s in SEQUENCES]
        ratios = [v / f for v, f in zip(vals, full_vals) if v is not None and f]
        change = "–" if cfg == full or not ratios else f"{100 * (math.prod(ratios) ** (1 / len(ratios)) - 1):+.0f}%"
        rows.append([label] + [fmt(v) for v in vals] + [fmt(mean(vals)), change])
    return table(header, rows)


def map_table(data):
    header = ["Sequence", "System", "Map", "Points", "Mean error", "p90 error", "> 5 cm", "Completeness (5 cm)"]
    rows = []
    for seq in SEQUENCES:
        for cfg, system in [("slam_sp_edge", "RGB-D (SE(3))"), ("slam_sp_edge_icp", "RGB-D + ICP (SE(3))"),
                            ("slam_sp_net", "RGB-only (Sim(3))"), ("slam_sp_lg_net", "RGB-only + LightGlue (Sim(3))"),
                            ("slam_sp_net_b", "RGB-only, ViT-B depth (Sim(3))"),
                            ("slam_disk_net", "RGB-only, DISK (Sim(3))")]:
            m = data.get((seq, cfg))
            if not m or "map" not in m:
                continue
            for key, label in [("raw", "no filtering"), ("voxel", "1 cm voxel grid"),
                               ("filtered", "voxel + statistical outlier removal"),
                               ("radius", "voxel + radius outlier removal")]:
                v = m["map"].get(key)
                if not v:
                    continue
                rows.append([SEQ_LABEL[seq], system, label, f"{v['points']:,.0f}", f"{100 * v['accuracy_mean_m']:.2f} cm",
                             f"{100 * v['accuracy_p90_m']:.2f} cm", f"{100 * v['outliers_over_5cm']:.2f}%",
                             f"{100 * v['completeness_5cm']:.1f}%"])
    return table(header, rows)


def loop_table(data):
    header = ["Configuration"] + [SEQ_LABEL[s] for s in SEQUENCES]
    rows = []
    for cfg in ["slam_sp_edge", "slam_orb_edge", "slam_sp", "slam_sp_lgt", "slam_sp_lgb", "slam_sp_lg", "slam_sp_512",
                "slam_sp_lg_512", "slam_sp_edge_icp", "slam_sp_net", "slam_orb_net", "slam_sp_lg_net", "slam_sp_net_a05",
                "slam_sp_net_a1", "slam_sp_net_b", "slam_disk", "slam_disk_net", "slam_sp_net_cuda"]:
        cells = []
        for seq in SEQUENCES:
            m = data.get((seq, cfg))
            if not m:
                cells.append("–")
                continue
            lc = m.get("loop_check")
            if not lc:
                cells.append(f"{m['loops']:.0f}")
            else:
                cells.append(f"{m['loops']:.0f} ({lc['over_10cm']:.0f} > 10 cm; max {100 * lc['trans_max_m']:.1f} cm, "
                             f"{lc['rot_max_deg']:.1f}°)")
        rows.append([CONFIGS[cfg][0]] + cells)
    return table(header, rows)


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


ABLATION_PANELS = [
    ("RGB-D (Kinect depth): ATE SE(3), cm", "ate_m",
     [("Odometry", "odo_sp_edge"), ("+ local BA", "ba_sp_edge"), ("+ loop closure (full)", "slam_sp_edge"),
      ("Full, ORB features", "slam_orb_edge")]),
    ("RGB only (network depth): ATE Sim(3), cm", "ate_sim3_m",
     [("Odometry", "odo_sp_net"), ("+ local BA", "ba_sp_net"), ("+ loop closure (full)", "slam_sp_net"),
      ("Full, ORB features", "slam_orb_net")]),
]
MATCHER_PANELS = [
    ("SuperPoint, Kinect depth: ATE SE(3), cm", "ate_m",
     [("Odometry, ratio test", "odo_sp"), ("Odometry, LightGlue", "odo_sp_lg"),
      ("BA + loops, ratio test", "slam_sp"), ("BA + loops, LightGlue", "slam_sp_lg")]),
    ("SuperPoint, network depth: ATE Sim(3), cm", "ate_sim3_m",
     [("Odometry, ratio test", "odo_sp_net"), ("Odometry, LightGlue", "odo_sp_lg_net"),
      ("BA + loops, ratio test", "slam_sp_net"), ("BA + loops, LightGlue", "slam_sp_lg_net")]),
]


def figure_ablation(data, path, panels=ABLATION_PANELS):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    for ax, (title, key, series) in zip(axes, panels):
        style(ax)
        width = 0.8 / len(series)
        for i, (name, cfg) in enumerate(series):
            xs, ys = [], []
            for j, seq in enumerate(SEQUENCES):
                if (seq, cfg) in data:
                    xs.append(j - 0.4 + width * (i + 0.5))
                    ys.append(100 * data[(seq, cfg)]["final"][key])
            ax.bar(xs, ys, width=width, color=SLOTS[i], edgecolor=SURFACE, linewidth=1.5, label=name)
        ax.set_xticks(range(len(SEQUENCES)), [SEQ_LABEL[s] for s in SEQUENCES])
        ax.set_title(title, color=TEXT, fontsize=10.5, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9, labelcolor=TEXT2,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


SHORT = {
    "odo_orb": "ORB odo", "odo_orb_edge": "ORB+edge odo", "odo_sp": "SP odo", "odo_sp_edge": "SP+edge odo",
    "slam_sp_edge": "SP+edge full", "slam_orb_edge": "ORB+edge full", "ba_sp_edge": "SP+edge BA",
    "slam_sp": "SP full", "odo_orb_net": "ORB+net odo", "odo_sp_net": "SP+net odo", "slam_sp_net": "SP+net full",
    "slam_orb_net": "ORB+net full", "ba_sp_net": "SP+net BA",
    "odo_sp_lg": "SP+LG odo", "slam_sp_lgt": "SP+LG track full", "slam_sp_lg": "SP+LG full",
    "odo_sp_lg_net": "SP+LG+net odo", "slam_sp_lg_net": "SP+LG+net full",
    "slam_sp_lgb": "SP+LG backend full", "odo_sp_512": "SP512 odo", "odo_sp_lg_512": "SP512+LG odo",
    "slam_sp_512": "SP512 full", "slam_sp_lg_512": "SP512+LG full",
    "odo_sp_net_a05": "SP+net align0.5 odo", "odo_sp_net_a1": "SP+net chain odo",
    "slam_sp_net_a05": "SP+net align0.5 full", "slam_sp_net_a1": "SP+net chain full",
    "odo_orb_icp": "ORB+ICP odo", "odo_orb_icp_point": "ORB+ICP(pt) odo", "odo_sp_icp": "SP+ICP odo",
    "odo_icp": "ICP-only odo", "odo_icp_point": "ICP-only(pt) odo", "slam_sp_edge_icp": "SP+edge+ICP full",
    "odo_sp_net_fp16": "SP+net FP16 odo", "odo_sp_net_b": "SP+net-B odo", "slam_sp_net_b": "SP+net-B full",
    "odo_disk": "DISK odo", "slam_disk": "DISK full", "slam_disk_net": "DISK+net full",
    "slam_sp_net_cuda": "SP+net full CUDA",
}
# Variants shown only in their experiment's table; in the scatter they would sit on other points.
SCATTER_SKIP = {"slam_sp_lgt", "slam_sp_lgb", "odo_sp_512", "slam_sp_512",
                "odo_sp_net_a05", "odo_sp_net_a1", "slam_sp_net_a05", "slam_sp_net_a1",
                "odo_orb_icp_point", "odo_sp_icp", "odo_icp", "odo_icp_point", "slam_sp_edge_icp",
                "odo_sp_net_fp16", "odo_sp_net_b", "slam_sp_net_cuda"}
# Points that land on top of each other in the scatter get their labels pushed apart.
LABEL_OFFSET = {"ORB odo": (0, 8, "center"), "ORB+edge odo": (-18, -16, "center"), "SP full": (-6, -12, "right"),
                "SP512+LG full": (6, -12, "left"), "SP+LG+net full": (-6, -12, "right"),
                "SP+net-B full": (-6, -3, "right")}


def figure_latency_accuracy(data, path):
    fig, ax = plt.subplots(figsize=(8.5, 5), facecolor=SURFACE)
    style(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    for group, (name, color) in {"kinect": ("Kinect depth (ATE SE(3))", SLOTS[0]),
                                 "net": ("Network depth, RGB only (ATE Sim(3))", SLOTS[1])}.items():
        xs, ys, labels = [], [], []
        for cfg, (_, depth) in CONFIGS.items():
            if depth != group or cfg in SCATTER_SKIP:
                continue
            runs = [data[(s, cfg)] for s in SEQUENCES if (s, cfg) in data]
            if len(runs) < len(SEQUENCES):
                continue
            xs.append(mean([processing_ms(m) for m in runs]))
            ys.append(mean([ate_cm(m, cfg) for m in runs]))
            labels.append(SHORT[cfg])
        ax.scatter(xs, ys, s=64, color=color, edgecolor=SURFACE, linewidth=2, label=name, zorder=3)
        for x, y, label in zip(xs, ys, labels):
            dx, dy, ha = LABEL_OFFSET.get(label, (6, 4, "left"))
            ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=TEXT2, ha=ha)
    ax.set_xlabel("Processing time per frame, mean over sequences (ms, excludes disk load)", color=TEXT2, fontsize=9)
    ax.set_ylabel("ATE, mean over 4 sequences (cm)", color=TEXT2, fontsize=9)
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT2, loc="upper right", bbox_to_anchor=(1.0, 0.64))
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def figure_breakdown(data, path, seq="fr3_office"):
    cfgs = ["odo_orb", "odo_sp", "odo_sp_lg", "slam_orb_edge", "slam_sp_edge", "slam_sp_lg", "odo_sp_net",
            "slam_sp_net"]
    cfgs = [c for c in cfgs if (seq, c) in data]
    stages = ["depth network", "features", "tracking", "backend", "map"]
    fig, ax = plt.subplots(figsize=(8.5, 3.8), facecolor=SURFACE)
    style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    lefts = [0.0] * len(cfgs)
    for i, stage in enumerate(stages):
        widths = [stage_ms(data[(seq, c)])[stage] for c in cfgs]
        ax.barh(range(len(cfgs)), widths, left=lefts, height=0.6, color=SLOTS[i], edgecolor=SURFACE, linewidth=1.5,
                label=stage)
        lefts = [a + b for a, b in zip(lefts, widths)]
    for y, total in enumerate(lefts):
        ax.annotate(f"{total:.0f} ms", (total, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8,
                    color=TEXT2)
    ax.set_yticks(range(len(cfgs)), [SHORT[c] for c in cfgs])
    ax.invert_yaxis()
    ax.set_xlabel(f"Mean time per frame on {SEQ_LABEL[seq]} (ms; backend and map amortized over all frames)",
                  color=TEXT2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT2, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    data = load()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_ablation(data, FIGURES / "ablation_ate.png")
    figure_latency_accuracy(data, FIGURES / "latency_vs_accuracy.png")
    figure_breakdown(data, FIGURES / "latency_breakdown.png")
    figure_ablation(data, FIGURES / "matcher_ate.png", MATCHER_PANELS)

    frames = {s: int(data[(s, "odo_orb")]["frames"]) for s in SEQUENCES if (s, "odo_orb") in data}
    bench_table, seq_table = exp3_tables(data)
    scale_table, diag_table, align_map_table = exp2b_tables(data)
    depth_models_table, depth_eval_frames = depth_eval_table()
    rgbd_rows = [("Full RGB-D (SuperPoint + edge filter, BA + loops)", "slam_sp_edge"),
                 ("− learned features (ORB)", "slam_orb_edge"),
                 ("− loop closure (BA only)", "ba_sp_edge"),
                 ("− backend (odometry only)", "odo_sp_edge"),
                 ("− depth-edge filter", "slam_sp")]
    rgb_rows = [("Full RGB-only (SuperPoint + network depth, BA + loops)", "slam_sp_net"),
                ("− learned features (ORB)", "slam_orb_net"),
                ("− loop closure (BA only)", "ba_sp_net"),
                ("− backend (odometry only)", "odo_sp_net"),
                ("− neural depth (Kinect depth instead)", "slam_sp")]
    generated = f"""{BEGIN}
_Generated by `scripts/make_report.py` from `results/phase7/` ({len(data)} runs). Frames per sequence:
{", ".join(f"{SEQ_LABEL[s]} {n}" for s, n in frames.items())}._

### Results table (ATE RMSE in cm, one run per cell)
SE(3) alignment for Kinect-depth runs, Sim(3) for network-depth runs (their
metric scale is wrong; Experiment 2). "ms / frame" is the mean sequential
processing time without disk loading, averaged over the sequences.

{main_table(data)}

![ATE by configuration and sequence](figures/ablation_ate.png)

![Latency vs accuracy](figures/latency_vs_accuracy.png)

![Per-stage latency](figures/latency_breakdown.png)

### Experiment 1 / 1b: ORB vs SuperPoint, depth-edge filter (Kinect depth, odometry)
{exp1_table(data)}

### Experiment 1c (Phase 8): LightGlue vs the ratio test (SuperPoint)
Same features and settings; only the matcher changes. "LightGlue in tracking
only" keeps the ratio test for the backend's window and loop verification.
"Change vs ratio test" is the geometric mean over sequences of ATE / ATE(ratio) − 1.

{matcher_table(data)}

![ATE with the ratio test and LightGlue](figures/matcher_ate.png)

Odometry with Kinect depth, per sequence. Correspondences are matches with
valid depth that reach PnP; inliers survive RANSAC. Tracking time includes
matching (LightGlue inference for the LightGlue rows).

{exp1c_table(data)}

### Experiment 1d (Phase 8): 512 instead of 1000 keypoints
`--max-features 512` halves the SuperPoint keypoints per frame, and LightGlue's static session follows the cap.
The keyframe rule (a new keyframe below 150 inliers) is unchanged.

{matcher_table(data, CAP_GROUPS, "Matcher, keypoints", "ratio test, 1000")}

### Experiment 1e (Phase 11): DISK features
DISK (`--features disk`, `models/disk.onnx`) finds keypoints and 128-d float descriptors on the colour
image. As with SuperPoint, the 1000 strongest are matched with the ratio test; there is no LightGlue for
DISK here. Its loop-closure vocabulary (`models/vocab_disk.bin`) was trained on fr1/xyz like the others.
"Change vs SuperPoint" is the geometric mean over sequences of ATE / ATE(SuperPoint) − 1.

{matcher_table(data, DISK_GROUPS, "Features", "SuperPoint", "System")}

Odometry with Kinect depth, per sequence, as in Experiment 1c.

{exp1c_table(data, [("odo_orb", "ORB"), ("odo_sp", "SuperPoint"), ("odo_disk", "DISK")])}

### Experiment 2: Network depth vs Kinect (Depth Anything V2-S metric indoor, 518×392)
Depth scores are the mean over all frames of each sequence; "scaled" is after
one median scale factor per frame. The ATE columns are RGB-only odometry.

{exp2_table(data)}

### Experiment 2b (Phase 9): aligning the network depth's scale per keyframe
`--depth-align A` multiplies each new keyframe's depth by e^A, where e is the median, over its PnP inliers, of
the depth the current keyframe predicts divided by the frame's own depth. A = 1 chains every keyframe to the
first one's scale; A = 0.5 pulls each keyframe halfway back to the network's own scale. "off" is the
Experiment 2 / Phase 7 run.

{matcher_table(data, ALIGN_GROUPS, "Alignment A", "off")}

Spread of the keyframes' depth scale against the Kinect within each sequence (odometry runs): the
coefficient of variation and the 90th / 10th percentile ratio of the per-keyframe median scale factor.
"Network" is the raw network depth at the keyframes of the A = 1 run.

{scale_table}

The A = 1 odometry runs also record how wrong each scale estimate is and whether the network's scale
drifts. The estimate error is log(estimate / ideal), where the ideal is the frame's network-to-Kinect
factor over the one of the depth its keyframe stored. Chaining accumulates the error at each new keyframe.
The autocorrelation is that of the log network scale across keyframes: near 1 at every lag for a slow
drift, falling to 0 for variation that does not persist.

{diag_table}

RGB-only maps (BA + loops, voxel grid + outlier removal, Sim(3)-aligned) against the reference of the
map-filtering ablation below:

{align_map_table}

### Experiment 2c (Phase 10): depth networks
Every model predicts every 10th frame of each sequence ({depth_eval_frames} frames per model in all) and is
scored against the Kinect (`neuroslam_bench --depth-eval`). The common protocol fits a least-squares scale
and shift to the inverse depth of each frame, the only fair one for MiDaS, whose output is relative inverse
depth; the metric models are also scored raw and with one median scale per frame. INT8 (dynamic
quantization, a CPU format) is compared with the FP32 model on the CPU; it also runs under DirectML
(Experiment 3b). Latency is inference only, memory the growth of the process from before loading the model
to after the last frame.

{depth_models_table}

Tracking with each network's depth (SuperPoint, RGB only). MiDaS cannot drive tracking: it has no metric
scale at all, not even a consistent one between frames.

{matcher_table(data, DEPTH_GROUPS, "Depth network", "ViT-S")}

### Experiment 3: CPU vs DirectML inference
`neuroslam_bench` (50 iterations on the first fr1/desk frame; the inputs are fixed-size, so the numbers
do not depend on the sequence). LightGlue matches that frame with frame 10, using the SuperPoint
keypoints found in each (834 and 892). `lightglue` is the session the apps use: both keypoint counts
are pinned to 1000 and shorter lists are padded. `lightglue-dyn` is the same model with dynamic shapes. The
512 and 256 rows cap SuperPoint at that many keypoints (`--max-features`), with the session pinned to the cap.
LightGlue's rows varied between back-to-back runs of this benchmark on this laptop: 34–49 ms for the
1000-keypoint GPU row and 0.2–1.7 s for its CPU row. The ratio between the cap rows stayed the same, so
the per-sequence table below, measured inside the runs, is the reference for LightGlue's cost:

{bench_table}

GPU inference inside the full runs, per sequence (from the odometry runs):

{seq_table}

### Experiment 3b (Phase 10): FP32, FP16 and INT8
`scripts/convert_models.py` converts SuperPoint and Depth Anything V2-S to FP16 (weights and arithmetic, FP32
inputs and outputs) and INT8 (dynamic quantization of the weights; activations are quantized at run time).
One `neuroslam_bench` process per model and device (`bench_precision.log`), so "RAM" and "GPU memory" are
that model's own growth of the working set and of dedicated + shared video memory, measured after its
timed calls. Every model ran on both devices. These CPU rows are 2.5–4× faster than the Phase 7 benchmark's
for the same FP32 models (Experiment 3: SuperPoint 260 vs 103 ms, Depth Anything V2-S 846 vs 207 ms), while
the DirectML rows agree within 4%. This laptop's CPU speed differs between sessions, so compare CPU rows
within one table only.

{precision_table()}

### Experiment 3c (Phase 10): CPU threads per operator
`--threads N` sets ONNX Runtime's intra-op thread pool (`setInferenceThreads`); 0 keeps its default, one
thread per physical core. One CPU `neuroslam_bench` process per thread count (`bench_threads.log`), 20 timed
calls on the first fr1/desk frame. The laptop's i7-13700HX has 8 performance and 8 efficiency cores
(24 hardware threads).

{threads_table()}

### Experiment 3d (Phase 11): DirectML vs CUDA
The CUDA build (CMake preset `msvc-cuda`, `fetch_deps.ps1 -Cuda`) uses ONNX Runtime 1.24.4's CUDA execution
provider with CUDA 12.9 and cuDNN 9.28 and ONNX Runtime's default CUDA options. One `neuroslam_bench`
process per model and device (`bench_gpu.log`), 50 timed calls on the first fr1/desk frame, both builds in
one session on the laptop's RTX 4050 Laptop GPU (6 GB). "GPU memory" is the process's growth of dedicated +
shared video memory.

{gpu_table()}

The full RGB-only system on each (the DirectML runs are Experiment 1's, from an earlier session):

{matcher_table(data, CUDA_GROUPS, "Execution provider", "DirectML", "System")}

### Experiment 4 (Phase 10): ICP on the depth images (Kinect depth, ATE SE(3), cm)
`--icp refine` refines each PnP pose by ICP of the frame's depth against its keyframe's; `--icp only` drops
feature matching and starts ICP from a constant-velocity guess. Both clouds are the depth sampled every 4
pixels and voxel-downsampled to 2 cm, matched by nearest neighbour within 5 cm (refine) or 10 cm (only).

{matcher_table(data, ICP_GROUPS, "Tracking", "PnP", "System")}

"ICP pose used" counts the frames whose pose came from ICP (refine falls back to the PnP pose below a
fitness of 0.3; ICP only is lost there). Fitness is the share of the frame's points with a match, RMSE
their point-to-point distance.

{icp_detail_table(data)}

### Ablations: RGB-D system (ATE SE(3), cm)
"Change vs full" is the geometric mean over sequences of ATE / ATE(full) − 1.

{ablation_table(data, "slam_sp_edge", rgbd_rows, "se3")}

### Ablations: RGB-only system (ATE Sim(3), cm)
{ablation_table(data, "slam_sp_net", rgb_rows, "sim3")}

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

{map_table(data)}

### Loop closures (accepted loops; edges checked against ground truth)
Each accepted loop's relative pose is compared with the ground-truth relative pose.
For network depth the translation is in the network's own scale (final Sim(3)
scale 0.56–0.80), so its error mixes scale with registration error; the rotation
error does not depend on scale.

{loop_table(data)}
{END}"""

    text = DOC.read_text(encoding="utf-8") if DOC.exists() else f"# NeuroSLAM Experiments\n\n{BEGIN}\n{END}\n"
    start, end = text.index(BEGIN), text.index(END) + len(END)
    DOC.write_text(text[:start] + generated + text[end:], encoding="utf-8")
    print(f"{DOC.relative_to(ROOT)}: {len(data)} runs; figures in {FIGURES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
