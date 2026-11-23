"""Figures for the README, from results/*.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"

# One color per engine, fixed everywhere (validated categorical order).
COLOR = {
    "paged+fork": "#2a78d6",
    "paged": "#eb6834",
    "contiguous": "#1baf7a",
    "static": "#eda100",
    "paged+apc": "#e87ba4",
    "paged+apc-eager": "#008300",
    "paged+fork+apc": "#6250d6",
}
MARKER = {"paged+fork": "o", "paged": "s", "contiguous": "^", "static": "D", "paged+apc": "v", "paged+fork+apc": "P"}
LABEL = {
    "static": "static batching",
    "contiguous": "continuous, contiguous KV",
    "paged": "continuous, paged KV",
    "paged+apc": "paged + prefix cache",
    "paged+apc-eager": "paged + prefix cache, eager",
    "paged+fork": "paged + group fork (CoW)",
    "paged+fork+apc": "fork + prefix cache",
}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "font.size": 9.5,
    }
)


def load(name: str) -> dict:
    return json.loads((RES / f"{name}.json").read_text())


def _barh(ax, modes, values, fmt, title, xlabel):
    y = range(len(modes))
    ax.barh(y, values, color=[COLOR[m] for m in modes], height=0.62, edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(list(y), [LABEL[m] for m in modes])
    ax.invert_yaxis()
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    top = max(values)
    for i, v in enumerate(values):
        ax.text(v + top * 0.015, i, fmt(v), va="center", color=INK, fontsize=8.5)
    ax.set_xlim(0, top * 1.22)


def fig_main() -> None:
    runs = load("main")["runs"]
    modes = ["static", "contiguous", "paged", "paged+apc", "paged+apc-eager", "paged+fork"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), constrained_layout=True)
    _barh(axes[0, 0], modes, [runs[m]["est_gpu_tok_per_s"] for m in modes], lambda v: f"{v:,.0f}",
          "Modeled: 8B model on one H100", "generated tokens / s (roofline replay of the same steps)")
    _barh(axes[0, 1], modes, [runs[m]["generated_tok_per_s"] for m in modes], lambda v: f"{v:,.0f}",
          "Measured: this repo's 3.2M model, 1 CPU thread", "generated tokens / s")
    ax = axes[1, 0]
    held = [runs[m]["peak_kv_tokens"] / 1000 for m in modes]
    live = [runs[m]["live_at_peak"] / 1000 for m in modes]
    y = range(len(modes))
    ax.barh(y, held, color=[COLOR[m] for m in modes], alpha=0.35, height=0.62, edgecolor=SURFACE, linewidth=2)
    ax.barh(y, live, color=[COLOR[m] for m in modes], height=0.62, edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(list(y), [LABEL[m] for m in modes])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    top = max(held)
    for i, (h, lv) in enumerate(zip(held, live)):
        ax.text(h + top * 0.015, i, f"{h:.1f}k held / {lv:.1f}k live", va="center", color=INK, fontsize=8.5)
    ax.set_xlim(0, top * 1.35)
    ax.set_title("Peak KV slots: held (light), holding a real token (dark)", loc="left")
    ax.set_xlabel("thousands of token slots (pool = 32.8k)")
    ax = axes[1, 1]
    real = [runs[m]["prompt_tokens_computed"] / 1000 for m in modes]
    # static batching also runs left padding through the model; its prefill steps cover rows x longest prompt
    total = [sum(w[2] for w in runs[m]["work"]) / 1000 if m == "static" else v for m, v in zip(modes, real)]
    y = range(len(modes))
    ax.barh(y, total, color=[COLOR[m] for m in modes], alpha=0.35, height=0.62, edgecolor=SURFACE, linewidth=2)
    ax.barh(y, real, color=[COLOR[m] for m in modes], height=0.62, edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(list(y), [LABEL[m] for m in modes])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    top = max(total)
    for i, (t, v) in enumerate(zip(total, real)):
        label = f"{v:.1f}k + {t - v:.1f}k padding" if t > v else f"{v:.1f}k"
        ax.text(t + top * 0.015, i, label, va="center", color=INK, fontsize=8.5)
    ax.set_xlim(0, top * 1.45)
    ax.set_title("Prompt tokens run through the model (light: padding)", loc="left")
    ax.set_xlabel("thousands of tokens")
    for ax in axes[:, 1]:
        ax.set_yticklabels([])
    fig.savefig(FIG / "main.png", dpi=160)
    plt.close(fig)


def fig_timeline() -> None:
    runs = load("main")["runs"]
    modes = ["static", "contiguous", "paged", "paged+fork"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    for m in modes:
        tr = runs[m]["trace"]
        steps = range(len(tr))
        axes[0].plot(steps, [p[1] for p in tr], color=COLOR[m], label=LABEL[m], linewidth=1.6)
        axes[1].plot(steps, [p[2] / 1000 for p in tr], color=COLOR[m], label=LABEL[m], linewidth=1.6)
    axes[0].set_title("Sequences still generating", loc="left")
    axes[0].set_ylabel("running sequences")
    axes[1].set_title("KV slots held (allocated or reserved)", loc="left")
    axes[1].set_ylabel("thousands of token slots")
    axes[1].axhline(32.768, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    axes[1].text(len(runs["static"]["trace"]) * 0.6, 32.768 * 1.02, "pool size", color=INK2, fontsize=8.5, va="bottom")
    for ax in axes:
        ax.set_xlabel("engine step")
        ax.set_xscale("log")
    axes[0].legend(loc="upper right")
    fig.savefig(FIG / "timeline.png", dpi=160)
    plt.close(fig)


def fig_group_sweep() -> None:
    runs = load("group_sweep")["runs"]
    gs = sorted(runs, key=int)
    x = [int(g) for g in gs]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    completions = load("group_sweep")["workload"]["completions"]
    for m in ("paged", "paged+fork"):
        axes[0].plot(x, [runs[g][m]["prompt_tokens_computed"] / completions for g in gs], marker=MARKER[m], color=COLOR[m], label=LABEL[m])
        axes[1].plot(x, [runs[g][m]["peak_kv_tokens"] / 1000 for g in gs], marker=MARKER[m], color=COLOR[m], label=LABEL[m])
    est = [runs[g]["paged+fork"]["est_gpu_tok_per_s"] / runs[g]["paged"]["est_gpu_tok_per_s"] for g in gs]
    cpu = [runs[g]["paged+fork"]["generated_tok_per_s"] / runs[g]["paged"]["generated_tok_per_s"] for g in gs]
    axes[2].plot(x, est, marker="o", color=COLOR["paged+fork"], label="modeled, 8B on H100")
    axes[2].plot(x, cpu, marker="o", color=INK2, linestyle=(0, (4, 3)), label="measured, CPU")
    axes[2].axhline(1.0, color=GRID, linewidth=1.2)
    axes[0].set_title("Prompt tokens computed per completion", loc="left")
    axes[1].set_title("Peak KV slots held", loc="left")
    axes[1].set_ylabel("thousands of token slots")
    axes[2].set_title("Fork speedup over plain paged", loc="left")
    axes[2].set_ylabel("throughput ratio")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, [str(v) for v in x])
        ax.set_xlabel("completions per prompt (G)")
    axes[0].legend()
    axes[2].legend()
    fig.savefig(FIG / "group_sweep.png", dpi=160)
    plt.close(fig)


def fig_memory_sweep() -> None:
    runs = load("memory_sweep")["runs"]
    pools = sorted(runs, key=int)
    x = [int(p) // 1024 for p in pools]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    for m in ("static", "contiguous", "paged", "paged+fork", "paged+fork+apc"):
        if m not in runs[pools[0]]:
            continue
        axes[0].plot(x, [runs[p][m]["est_gpu_tok_per_s"] for p in pools], marker=MARKER[m], color=COLOR[m], label=LABEL[m])
        axes[1].plot(x, [runs[p][m]["mean_running"] for p in pools], marker=MARKER[m], color=COLOR[m], label=LABEL[m])
    axes[0].set_title("Modeled throughput, 8B on H100", loc="left")
    axes[0].set_ylabel("generated tokens / s")
    axes[1].set_title("Mean sequences per step", loc="left")
    axes[1].set_ylabel("running sequences")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, [f"{v:g}k" for v in x])
        ax.set_xlabel("KV pool size (token slots)")
    axes[0].legend()
    fig.savefig(FIG / "memory_sweep.png", dpi=160)
    plt.close(fig)


def fig_dispersion() -> None:
    runs = load("dispersion")["runs"]
    sig = sorted(runs, key=float)
    x = [float(s) for s in sig]
    fig, ax = plt.subplots(figsize=(5.6, 3.5), constrained_layout=True)
    est = [runs[s]["paged"]["est_gpu_tok_per_s"] / runs[s]["static"]["est_gpu_tok_per_s"] for s in sig]
    cpu = [runs[s]["paged"]["generated_tok_per_s"] / runs[s]["static"]["generated_tok_per_s"] for s in sig]
    ax.plot(x, est, marker="o", color=COLOR["paged"], label="modeled, 8B on H100")
    ax.plot(x, cpu, marker="o", color=INK2, linestyle=(0, (4, 3)), label="measured, CPU")
    ax.axhline(1.0, color=GRID, linewidth=1.2)
    ax.set_title("Paged continuous batching vs static batching", loc="left")
    ax.set_xlabel("output-length spread (lognormal sigma)")
    ax.set_ylabel("throughput ratio")
    ax.set_xticks(x)
    ax.legend()
    fig.savefig(FIG / "dispersion.png", dpi=160)
    plt.close(fig)


def fig_poisson() -> None:
    data = load("poisson")["runs"]
    loads = [k for k in data if k[0].isdigit()]
    modes = ["static", "contiguous", "paged", "paged+fork"]
    fig, axes = plt.subplots(1, len(loads), figsize=(11, 3.4), constrained_layout=True, sharey=True)
    w = 0.38
    for ax, ld in zip(axes, loads):
        for i, m in enumerate(modes):
            r = data[ld][m]
            ax.bar(i - w / 2, r["group_latency_p50"], width=w, color=COLOR[m], edgecolor=SURFACE, linewidth=2)
            ax.bar(i + w / 2, r["group_latency_p90"], width=w, color=COLOR[m], alpha=0.45, edgecolor=SURFACE, linewidth=2)
            ax.text(i - w / 2, r["group_latency_p50"], f"{r['group_latency_p50']:.1f}", ha="center", va="bottom", fontsize=8, color=INK,
                    bbox=dict(boxstyle="square,pad=0.05", facecolor=SURFACE, edgecolor="none"))
            ax.text(i + w / 2, r["group_latency_p90"], f"{r['group_latency_p90']:.1f}", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_xticks(range(len(modes)), [LABEL[m].replace(", ", ",\n") for m in modes], fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Arrivals at {float(ld):.0%} of capacity  (solid p50, light p90)", loc="left")
        if "straggler_alone_p50" in data:
            ax.axhline(data["straggler_alone_p50"], color=INK2, linewidth=1, linestyle=(0, (4, 3)))
            ax.axhline(data["straggler_alone_p90"], color=INK2, alpha=0.5, linewidth=1, linestyle=(0, (2, 3)))
            ax.text(0.98, 0.9, "dashed: each group's longest completion\nrun alone on the GPU (dark p50, light p90)",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK2)
    axes[0].set_ylabel("modeled seconds, arrival to group done")
    fig.savefig(FIG / "poisson.png", dpi=160)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    for name, fn in [("main", fig_main), ("main", fig_timeline), ("group_sweep", fig_group_sweep),
                     ("memory_sweep", fig_memory_sweep), ("dispersion", fig_dispersion), ("poisson", fig_poisson)]:
        if (RES / f"{name}.json").exists():
            fn()
            print("figure for", name)


if __name__ == "__main__":
    main()
