"""Render results/*.json into markdown tables and splice them into README.md
between <!-- BEGIN:name --> / <!-- END:name --> markers."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

NAMES = {
    "static": "static batching",
    "contiguous": "continuous, contiguous KV",
    "paged": "continuous, paged KV",
    "paged+apc": "paged + prefix cache",
    "paged+apc-eager": "paged + prefix cache, eager publish",
    "paged+fork": "paged + group fork",
    "paged+fork+apc": "fork + prefix cache",
}


def load(name: str) -> dict | None:
    p = RES / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---:" if i else ":---" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def k(v: float) -> str:
    return f"{v / 1000:.1f}k"


def prompt_padding(r: dict) -> int:
    """Left-pad prompt positions a static-batching run computed: its prefill
    steps cover batch rows x longest prompt, but it counts only real tokens."""
    return sum(w[2] for w in r.get("work", [])) - r["prompt_tokens_computed"]


def main_table(d: dict) -> str:
    runs = d["runs"]
    base_gpu = runs["static"]["est_gpu_tok_per_s"]
    base_cpu = runs["static"]["generated_tok_per_s"]
    rows = []
    for m in ["static", "contiguous", "paged", "paged+apc", "paged+apc-eager", "paged+fork"]:
        if m not in runs:
            continue
        r = runs[m]
        rows.append([
            NAMES[m],
            f"{r['est_gpu_tok_per_s']:,.0f} ({r['est_gpu_tok_per_s'] / base_gpu:.2f}x)",
            f"{r['generated_tok_per_s']:,.0f} ({r['generated_tok_per_s'] / base_cpu:.2f}x)",
            f"{r['mean_running']:.0f}",
            f"{k(r['peak_kv_tokens'])} / {k(r['live_at_peak'])}",
            k(r["prompt_tokens_computed"]) + (f" + {k(prompt_padding(r))} padding" if m == "static" and "work" in r else ""),
            f"{r['computed_per_generated']:.2f}",
            str(r["preemptions"]),
        ])
    return table(
        ["engine", "modeled tok/s, 8B on H100", "measured tok/s, CPU", "mean running", "peak KV held / live",
         "prompt tokens computed", "computed per generated", "preemptions"],
        rows,
    )


def group_table(d: dict) -> str:
    runs, n = d["runs"], d["workload"]["completions"]
    rows = []
    for g in sorted(runs, key=int):
        p, f = runs[g]["paged"], runs[g]["paged+fork"]
        rows.append([
            g,
            f"{p['prompt_tokens_computed'] / n:.0f} → {f['prompt_tokens_computed'] / n:.0f}",
            f"{k(p['peak_kv_tokens'])} → {k(f['peak_kv_tokens'])}",
            f"{p['mean_running']:.0f} → {f['mean_running']:.0f}",
            f"{f['est_gpu_tok_per_s'] / p['est_gpu_tok_per_s']:.2f}x",
            f"{f['generated_tok_per_s'] / p['generated_tok_per_s']:.2f}x",
        ])
    return table(["G", "prompt tokens per completion", "peak KV held", "mean running", "modeled speedup", "CPU speedup"], rows)


MEMORY_COLUMNS = {
    "static": "static",
    "contiguous": "contiguous",
    "paged": "paged",
    "paged+fork": "paged + fork",
    "paged+fork+apc": "fork + prefix cache",
}


def memory_table(d: dict) -> str:
    runs = d["runs"]
    pools = sorted(runs, key=int)
    modes = [m for m in MEMORY_COLUMNS if all(m in runs[p] for p in pools)]
    rows = []
    for pool in pools:
        r = runs[pool]
        rows.append([f"{int(pool) // 1024}k"] + [
            f"{r[m]['est_gpu_tok_per_s']:,.0f} ({r[m]['mean_running']:.0f}, {r[m]['preemptions']})" for m in modes
        ])
    return table(["KV pool"] + [MEMORY_COLUMNS[m] for m in modes], rows)


def dispersion_table(d: dict) -> str:
    runs = d["runs"]
    rows = []
    for s in sorted(runs, key=float):
        st, c, p = runs[s]["static"], runs[s]["contiguous"], runs[s]["paged"]
        waste = st["padded_token_slots"] / st["tokens_computed"]
        rows.append([
            s,
            f"{waste:.0%}",
            f"{c['est_gpu_tok_per_s'] / st['est_gpu_tok_per_s']:.2f}x",
            f"{p['est_gpu_tok_per_s'] / st['est_gpu_tok_per_s']:.2f}x",
            f"{p['generated_tok_per_s'] / st['generated_tok_per_s']:.2f}x",
        ])
    return table(["sigma", "static: share of compute on padding or finished rows", "contiguous vs static (modeled)",
                  "paged vs static (modeled)", "paged vs static (CPU)"], rows)


def gather_table(d: dict) -> str:
    runs = d["runs"]
    base = runs["None"]["gathered_blocks"]
    rows = []
    for slack, r in runs.items():
        label = "none (pad to longest)" if slack == "None" else slack
        rows.append([label, f"{r['gathered_blocks'] / 1e6:.2f}M", f"{r['gathered_blocks'] / base:.2f}",
                     f"{r['generated_tok_per_s']:,.0f}"])
    return table(["bucket slack", "KV blocks gathered (per layer)", "relative", "measured tok/s, CPU"], rows)


def poisson_table(d: dict) -> str:
    runs = d["runs"]
    rows = []
    for ld in [x for x in runs if x[0].isdigit()]:
        for m in ("static", "contiguous", "paged", "paged+fork"):
            r = runs[ld][m]
            rows.append([f"{float(ld):.0%}", NAMES[m], f"{r['ttft_p50'] * 1000:.0f} ms",
                         f"{r['group_latency_p50']:.2f} s", f"{r['group_latency_p90']:.2f} s"])
    if "straggler_alone_p50" in runs:
        rows.append(["any", "longest completion of each group, run alone", "", f"{runs['straggler_alone_p50']:.2f} s",
                     f"{runs['straggler_alone_p90']:.2f} s"])
    return table(["load", "engine", "first token p50", "group done p50", "group done p90"], rows)


def main() -> None:
    blocks = {}
    for name, fn in [("main", main_table), ("gather", gather_table), ("group_sweep", group_table), ("memory_sweep", memory_table),
                     ("dispersion", dispersion_table), ("poisson", poisson_table)]:
        d = load(name)
        if d is not None:
            blocks[name] = fn(d)
    (RES / "tables.md").write_text("\n\n".join(f"## {n}\n\n{t}" for n, t in blocks.items()) + "\n")
    readme = ROOT / "README.md"
    if readme.exists():
        text = readme.read_text()
        for name, t in blocks.items():
            text = re.sub(
                rf"<!-- BEGIN:{name} -->.*?<!-- END:{name} -->",
                lambda _: f"<!-- BEGIN:{name} -->\n{t}\n<!-- END:{name} -->",
                text,
                flags=re.S,
            )
        readme.write_text(text)
    print("\n\n".join(blocks.values()))


if __name__ == "__main__":
    main()
