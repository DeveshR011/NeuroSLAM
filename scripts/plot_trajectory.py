"""Plot estimated trajectories against TUM ground truth, seen from above.

    python scripts/plot_trajectory.py --gt data/SEQ/groundtruth.txt \
        --run "Odometry=results/phase7/SEQ/odo_sp.txt" --run "BA + loop closure=results/phase7/SEQ/slam_sp.txt" \
        --title "fr3/long_office_household" --out docs/figures/trajectory.png

Each run is aligned to the ground truth like the evaluation does it: timestamps associated within 20 ms, then a
rigid fit (Umeyama), or a similarity fit with --sim3. The legend gives each run's ATE RMSE after that fit.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# The palette of scripts/make_report.py.
SURFACE, TEXT2, GRID = "#fcfcfb", "#52514e", "#e4e3df"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def load(path):
    rows = [line.split() for line in open(path, encoding="utf-8") if line.strip() and not line.startswith("#")]
    data = np.array([[float(v) for v in row[:4]] for row in rows])
    return data[:, 0], data[:, 1:4]


def associate(t_est, t_gt, max_dt=0.02):
    j = np.clip(np.searchsorted(t_gt, t_est), 1, len(t_gt) - 1)
    j = np.where(np.abs(t_gt[j - 1] - t_est) < np.abs(t_gt[j] - t_est), j - 1, j)
    keep = np.abs(t_gt[j] - t_est) <= max_dt
    return np.nonzero(keep)[0], j[keep]


def umeyama(src, dst, with_scale):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    u, d, vt = np.linalg.svd(xd.T @ xs / len(src))
    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[2, 2] = -1
    r = u @ s @ vt
    c = np.trace(np.diag(d) @ s) / xs.var(0).sum() if with_scale else 1.0
    return c, r, mu_d - c * r @ mu_s


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--run", action="append", required=True, help="LABEL=TRAJECTORY_FILE (TUM format)")
    parser.add_argument("--sim3", action="store_true", help="similarity fit (for network depth)")
    parser.add_argument("--title", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    t_gt, p_gt = load(args.gt)
    # Look along the ground truth's axis of least extent, so the plot shows the plane the camera moved in.
    axes = np.argsort(p_gt.var(0))[::-1][:2]
    fig, ax = plt.subplots(figsize=(6.5, 6.0), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ax.spines.values():
        side.set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    # Ground truth goes on top, dashed, so a run that follows it does not hide it.
    ax.plot(p_gt[:, axes[0]], p_gt[:, axes[1]], color=TEXT2, linewidth=1.5, linestyle=(0, (4, 3)),
            label="Ground truth", zorder=5)
    ax.plot(*p_gt[0, axes], "o", color=TEXT2, markersize=8, zorder=6, label="Start")

    for slot, spec in enumerate(args.run):
        label, path = spec.split("=", 1)
        t_est, p_est = load(path)
        i, j = associate(t_est, t_gt)
        c, r, t = umeyama(p_est[i], p_gt[j], args.sim3)
        aligned = (c * (r @ p_est.T)).T + t
        ate = np.sqrt(((aligned[i] - p_gt[j]) ** 2).sum(1).mean())
        print(f"{label}: ATE {ate * 100:.2f} cm over {len(i)} poses")
        ax.plot(aligned[:, axes[0]], aligned[:, axes[1]], color=SLOTS[slot], linewidth=2,
                label=f"{label} (ATE {ate * 100:.1f} cm)", zorder=3)

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("m", color=TEXT2, fontsize=9)
    ax.set_ylabel("m", color=TEXT2, fontsize=9)
    if args.title:
        ax.set_title(args.title, color=TEXT2, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT2, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
