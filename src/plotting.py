# plotting.py
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
WIDTH = 3.45            # inches, one column of a 7 in two-column page
KV_CAPACITY = 20480
plt.rcParams.update({"font.size": 7, "lines.markersize": 3.5,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.alpha": 0.3, "axes.axisbelow": True})


def errorbars(g, col, scale):
    # min/max across replicas as asymmetric error bars, if analyze.py wrote them
    if f"{col}_min" not in g:
        return None
    y = g[col] * scale
    return [(y - g[f"{col}_min"] * scale).clip(lower=0), (g[f"{col}_max"] * scale - y).clip(lower=0)]


def fig_e1(summary, out):
    e1 = summary[(summary.experiment == "E1") & (summary.users > 1)]
    panels = [("tasks_per_min", 1, "Throughput (tasks/min)"), ("lat_p95", 1, "p95 latency (s)"),
              ("fail_rate", 100, "Failed tasks (%)"), ("peak_kv_active", 1 / 1000, "Peak KV (k tokens)")]
    workloads = [("light", "Light"), ("mixed", "Mixed"), ("agent_heavy", "Agent-heavy")]

    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 3.2), sharex=True)
    for ax, (col, scale, title) in zip(axs.flat, panels):
        for w, name in workloads:
            g = e1[e1.workload == w].sort_values("k")
            ax.errorbar(g.k, g[col] * scale, yerr=errorbars(g, col, scale), fmt="o-", capsize=2, label=name)
        ax.set_title(title)
        ax.set_ylim(bottom=0)
    axs[1, 1].axhline(KV_CAPACITY / 1000, color="gray", linestyle="--", linewidth=1, label="Capacity")
    axs[1, 0].set_ylim(0, 100)
    axs[1, 0].legend(loc="upper left", fontsize=6)   # the empty corner of the failure panel
    for ax in axs[1]:
        ax.set_xlabel("Concurrency K")
        ax.set_xticks(sorted(e1.k.unique()))
    fig.tight_layout()
    fig.savefig(out / "fig_e1.png", dpi=300)
    plt.close(fig)


def by_param(summary, experiment, k, prefix):
    g = summary[(summary.experiment == experiment) & (summary.k == k) & (summary.users > 1)].copy()
    g["x"] = g.workload.str.removeprefix(prefix).astype(int)
    return g.sort_values("x")


def fig_mechanisms(summary, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 1.9))

    # context growth
    e2 = by_param(summary, "E2", 1, "steps")
    a.plot(e2.x, e2.t_prefill, "o-", label="Prefill")
    a.plot(e2.x, e2.t_decode, "o-", label="Decode")
    a.set_xticks(e2.x)
    a.set_xlabel("Agent steps")
    a.set_ylabel("Seconds per task")
    a.set_title("(a) Context growth")
    a.set_ylim(0, max(e2.t_decode.max(), e2.t_prefill.max()) * 1.25)   # headroom for the legend
    a.legend(loc="upper left", fontsize=6)

    # idle periods
    e3 = by_param(summary, "E3", 2, "delay")
    x, bottom = np.arange(len(e3)), np.zeros(len(e3))
    for col, name in [("t_queue", "Queue"), ("t_prefill", "Prefill"), ("t_decode", "Decode"), ("t_tool", "Tool")]:
        b.bar(x, e3[col], bottom=bottom, label=name)
        bottom += e3[col].to_numpy()
    b.set_xticks(x, [f"{d} s" for d in e3.x])
    b.set_xlabel("Tool delay")
    b.set_title("(b) Idle periods")
    b.set_ylim(0, bottom.max() * 1.55)       # headroom for the legend
    b.legend(ncol=2, fontsize=6, loc="upper left", handlelength=1, columnspacing=0.6)

    fig.tight_layout()
    fig.savefig(out / "fig_mechanisms.png", dpi=300)
    plt.close(fig)


# Phase 2: same policy order everywhere, so default colors match across figures (FIFO at its best K)
POLICIES = [("fifo", "FIFO"), ("slot", "Greedy"), ("slot_reserve", "Reserved"), ("slot_discard", "No Cache")]
MIXES = [("light", "Light"), ("mixed", "Mixed"), ("agent_heavy", "Agent Heavy")]


def fifo_best(summary):
    # FIFO at its best fixed K: highest E1 throughput with no failures in any replica
    e1 = summary[(summary.experiment == "E1") & (summary.users > 1) & (summary.fail_rate_max == 0)]
    return e1.loc[e1.groupby("workload").tasks_per_min.idxmax()]


def fig_closed(summary, out):
    # closed loop: FIFO at its best K against the memory-aware policies
    rows = pd.concat([fifo_best(summary), summary[summary.experiment == "P1"]])
    panels = [("tasks_per_min", "(a) Throughput (tasks/min)"), ("lat_p50", "(b) p50 latency (s)"),
              ("lat_p95", "(c) p95 latency (s)")]
    x, w = np.arange(len(MIXES)), 0.8 / len(POLICIES)

    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 3.2))
    for ax, (col, title) in zip(axs.flat, panels):
        for i, (p, name) in enumerate(POLICIES):
            g = rows[rows.policy == p].set_index("workload").loc[[m for m, _ in MIXES]]
            ax.bar(x + (i - 1.5) * w, g[col], w, yerr=errorbars(g, col, 1), capsize=1.5, label=name)
        ax.set_xticks(x, [n.replace(" ", "\n") for _, n in MIXES])   # "Agent Heavy" on two lines
        ax.set_title(title)
    axs[1, 1].axis("off")   # the empty fourth panel holds the legend
    axs[1, 1].legend(*axs[0, 0].get_legend_handles_labels(), loc="center")
    fig.tight_layout()
    fig.savefig(out / "fig_closed.png", dpi=300)
    plt.close(fig)


def fig_breakdown(summary, out):
    # where each task's time goes, per policy
    rows = pd.concat([fifo_best(summary), summary[summary.experiment == "P1"]])

    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 3.2))
    for ax, (m, name) in zip(axs.flat, MIXES):
        g = rows[rows.workload == m].set_index("policy").loc[[p for p, _ in POLICIES]]
        x, bottom = np.arange(len(g)), np.zeros(len(g))
        for col, part in [("t_queue", "Queue"), ("t_prefill", "Prefill"), ("t_decode", "Decode"), ("t_tool", "Tool")]:
            ax.bar(x, g[col], bottom=bottom, label=part)
            bottom += g[col].to_numpy()
        ax.set_xticks(x, [n for _, n in POLICIES], rotation=30, ha="right", fontsize=6)
        ax.set_title(name)
    axs[0, 0].set_ylabel("Seconds per task")
    axs[1, 0].set_ylabel("Seconds per task")
    axs[1, 1].axis("off")
    axs[1, 1].legend(*axs[0, 0].get_legend_handles_labels(), loc="center")
    fig.tight_layout()
    fig.savefig(out / "fig_breakdown.png", dpi=300)
    plt.close(fig)


def fig_memory(summary, out):
    # how each policy uses the KV pool: reuse, evictions of in-progress contexts, and peak occupancy
    rows = pd.concat([fifo_best(summary), summary[summary.experiment == "P1"]])
    panels = [("cache_hit", 100, "(a) Cache hit (%)"), ("evict_rate", 100, "(b) Evictions per 100 req."),
              ("peak_kv_active", 1 / 1000, "(c) Peak active KV (k tokens)")]
    x, w = np.arange(len(MIXES)), 0.8 / len(POLICIES)

    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 3.2))
    for ax, (col, scale, title) in zip(axs.flat, panels):
        for i, (p, name) in enumerate(POLICIES):
            g = rows[rows.policy == p].set_index("workload").loc[[m for m, _ in MIXES]]
            ax.bar(x + (i - 1.5) * w, g[col] * scale, w, label=name)
        ax.set_xticks(x, [n.replace(" ", "\n") for _, n in MIXES])   # "Agent Heavy" on two lines
        ax.set_title(title)
    axs[0, 0].set_ylim(0, 100)
    axs[1, 0].axhline(KV_CAPACITY / 1000, color="gray", linestyle="--", linewidth=1)   # the KV pool
    axs[1, 1].axis("off")
    axs[1, 1].legend(*axs[0, 0].get_legend_handles_labels(), loc="center")
    fig.tight_layout()
    fig.savefig(out / "fig_memory.png", dpi=300)
    plt.close(fig)


def fig_load(summary, out):
    p2 = summary[summary.experiment == "P2"].copy()
    p2["mix"] = p2.workload.str.replace(r"_load\d+", "", regex=True)
    p2["load"] = p2.workload.str.extract(r"load(\d+)")[0].astype(int)

    fig, axs = plt.subplots(2, 3, figsize=(2 * WIDTH, 3.2))
    for j, (m, name) in enumerate(MIXES):
        for p, label in POLICIES[:3]:
            g = p2[(p2.mix == m) & (p2.policy == p)].sort_values("load")
            axs[0, j].plot(g.load, g.lat_p95, "o-", label=label)
            axs[1, j].plot(g.load, g.cache_hit * 100, "o-")
        axs[0, j].set_title(name)
        axs[0, j].set_ylim(bottom=0)
        axs[1, j].set_ylim(0, 100)
        for ax in axs[:, j]:
            ax.set_xticks(sorted(p2.load.unique()))
        axs[1, j].set_xlabel("Load (% of FIFO capacity)")
    axs[0, 0].set_ylabel("p95 latency (s)")
    axs[1, 0].set_ylabel("Cache hit (%)")
    axs[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "fig_load.png", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, default=ROOT / "results" / "summary.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "plots")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(a.summary)
    fig_e1(summary, a.out)
    fig_mechanisms(summary, a.out)
    fig_closed(summary, a.out)
    fig_breakdown(summary, a.out)
    fig_memory(summary, a.out)
    fig_load(summary, a.out)
    print(f"wrote figures to {a.out}")


if __name__ == "__main__":
    main()
