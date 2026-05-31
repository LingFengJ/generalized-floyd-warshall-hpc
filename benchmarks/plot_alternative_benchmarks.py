from pathlib import Path
import argparse
import re

import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = REPO_ROOT / "benchmarks" / "results" / "alternative_benchmark_cycles.txt"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "plots" / "alternative_benchmarks"
LINE_RE = re.compile(
    r"\[(?P<func>[^\]]+)\]\s+n\s*=\s*(?P<n>\d+),.*?:\s*"
    r"(?P<cycles>[\deE\+\.-]+)\s*cycles"
    r"(?:\s*\|\s*work:\s*(?P<work>[\deE\+\.-]+))?"
)


def opcount_sp(n):
    return 2 * n**3


def opcount_tc(n):
    return 2 * n**3


def opcount_bp(n):
    return 2 * n**3


OPCOUNTS = {
    "fw_sp_baseline": opcount_sp,
    "fw_sp_morton_avx2": opcount_sp,
    "fw_sp_tiled_bdl_avx2": opcount_sp,
    "bgl_sp_initialized": opcount_sp,
    "igraph_sp_floyd_warshall_original": opcount_sp,
    "fw_tc_baseline_unpacked": opcount_tc,
    "bgl_tc_initialized": opcount_tc,
    "fw_tc_baseline_packed": opcount_tc,
    "fw_tc_baseline_packed_row_block4": opcount_tc,
    "fw_bp_baseline": opcount_bp,
    "fw_bp_morton_avx2": opcount_bp,
    "fw_bp_tiled_bdl_avx2": opcount_bp,
    "bgl_bp_initialized": opcount_bp,
    "igraph_bp_widest_floyd_warshall": opcount_bp,
}


def performance(func, n, entry):
    cycles = entry["cycles"]
    if entry["work"] is not None:
        return entry["work"] / cycles
    if func not in OPCOUNTS:
        return None
    value = OPCOUNTS[func](n) / cycles
    if func in {"fw_tc_baseline_packed", "fw_tc_baseline_packed_row_block4"}:
        value /= 64.0
    return value


def graph_work_rate(func, entry):
    if func != "bgl_tc_transitive_closure" or entry["work"] is None:
        return None
    return entry["work"] / entry["cycles"]


def tc_plot_performance(func, n, entry):
    if func == "bgl_tc_transitive_closure":
        return graph_work_rate(func, entry)
    return performance(func, n, entry)


LABELS = {
    "fw_sp_baseline": "our SP baseline",
    "fw_sp_morton_avx2": "our SP Morton AVX2",
    "fw_sp_tiled_bdl_avx2": "our SP BDL AVX2",
    "bgl_sp_initialized": "BGL SP",
    "igraph_sp_floyd_warshall_original": "igraph SP Floyd-Warshall",
    "fw_tc_baseline_unpacked": "our TC unpacked baseline",
    "fw_tc_baseline_packed": "our TC packed baseline",
    "fw_tc_baseline_packed_row_block4": "our TC packed row-block4",
    "bgl_tc_initialized": "BGL TC via Floyd-Warshall",
    "bgl_tc_transitive_closure": "BGL transitive_closure (graph work)",
    "igraph_tc_transitive_closure": "igraph TC",
    "fw_bp_baseline": "our BP baseline",
    "fw_bp_morton_avx2": "our BP Morton AVX2",
    "fw_bp_tiled_bdl_avx2": "our BP BDL AVX2",
    "bgl_bp_initialized": "BGL BP",
    "igraph_bp_widest_floyd_warshall": "igraph BP widest FW",
}

COLORS = [
    "#e65a22",
    "#1f77b4",
    "#528e21",
    "#9467bd",
    "#d62728",
    "#17becf",
    "#7f7f7f",
]


def read_data(path):
    data = {}
    with path.open() as file:
        for line in file:
            match = LINE_RE.search(line)
            if not match:
                continue
            func = match.group("func")
            n = int(match.group("n"))
            cycles = float(match.group("cycles"))
            work_text = match.group("work")
            work = float(work_text) if work_text is not None else None
            data.setdefault(func, {})[n] = {"cycles": cycles, "work": work}
    return data


def style_axes(ax):
    ax.set_facecolor("#ededed")
    ax.grid(True, color="white", linewidth=1.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=11)


def save_figure(fig, output_dir, output_name):
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / output_name
    fig.savefig(output_path, bbox_inches="tight", dpi=200)
    print(f"Saved {output_path}")


def plot_group(data, title, funcs, output_dir, output_name, peak_lines=None):
    present_funcs = [func for func in funcs if func in data]
    missing_funcs = [func for func in funcs if func not in data]
    if missing_funcs:
        print(f"Skipping missing series for {title}: {', '.join(missing_funcs)}")
    if not present_funcs:
        print(f"No data available for {title}")
        return

    fig, ax = plt.subplots(figsize=(11, 6.5))
    fig.patch.set_facecolor("white")
    style_axes(ax)

    max_y = 0.0
    for idx, func in enumerate(present_funcs):
        n_vals = sorted(data[func])
        points = [
            (n, performance(func, n, data[func][n])) for n in n_vals
        ]
        points = [(n, y) for n, y in points if y is not None]
        if not points:
            print(f"Skipping {func} in {title}: no work model available")
            continue
        n_vals = [n for n, _ in points]
        perf = [y for _, y in points]
        max_y = max(max_y, max(perf))
        ax.plot(
            n_vals,
            perf,
            marker="o",
            linewidth=2.2,
            markersize=6,
            color=COLORS[idx % len(COLORS)],
            label=LABELS.get(func, func),
        )

    for idx, (label, value) in enumerate(peak_lines or []):
        max_y = max(max_y, value)
        ax.axhline(
            value,
            color="#222222" if idx == 0 else "#7f2704",
            linestyle="--",
            linewidth=2,
            label=label,
        )

    ax.set_title(title, fontsize=18, fontweight="bold", pad=18)
    ax.set_xlabel("Input size n", fontsize=13)
    ax.annotate(
        "Work units/cycle" if "TC" in title else "Performance (operations/cycle)",
        xy=(0, 1.01),
        xycoords=("axes fraction", "axes fraction"),
        ha="left",
        va="bottom",
        fontsize=13,
    )
    ax.set_ylim(bottom=0, top=max_y * 1.12)
    ax.legend(fontsize=11, bbox_to_anchor=(1.02, 1), loc="upper left")
    save_figure(fig, output_dir, output_name)


def plot_tc_group(data, output_dir, output_name):
    funcs = [
        "fw_tc_baseline_unpacked",
        "fw_tc_baseline_packed",
        "fw_tc_baseline_packed_row_block4",
        "bgl_tc_initialized",
        "bgl_tc_transitive_closure",
    ]
    present_funcs = [func for func in funcs if func in data]
    missing = [func for func in funcs if func not in data]
    if missing:
        print(f"Skipping missing series for TC Comparison: {', '.join(missing)}")
    if not present_funcs:
        print("No data available for TC Comparison")
        return

    fig, ax = plt.subplots(figsize=(11, 6.5))
    fig.patch.set_facecolor("white")
    style_axes(ax)

    max_y = 0.0
    for idx, func in enumerate(present_funcs):
        n_vals = sorted(data[func])
        points = [
            (n, tc_plot_performance(func, n, data[func][n]))
            for n in n_vals
        ]
        points = [(n, y) for n, y in points if y is not None]
        if not points:
            print(f"Skipping {func} in TC Comparison: no work model")
            continue
        n_vals = [n for n, _ in points]
        perf = [y for _, y in points]
        max_y = max(max_y, max(perf))
        linestyle = ":" if func == "bgl_tc_transitive_closure" else "-"
        marker = "s" if func == "bgl_tc_transitive_closure" else "o"
        color = "#d62728" if func == "bgl_tc_transitive_closure" else COLORS[
            idx % len(COLORS)]
        ax.plot(
            n_vals,
            perf,
            marker=marker,
            linewidth=2.2,
            markersize=6,
            linestyle=linestyle,
            color=color,
            label=LABELS.get(func, func),
        )

    peak = 4.0
    max_y = max(max_y, peak)
    ax.axhline(
        peak,
        color="#222222",
        linestyle="--",
        linewidth=2,
        label="single-core scalar integer peak (4 ops/cycle)",
    )

    ax.set_title("TC Comparison", fontsize=18, fontweight="bold", pad=18)
    ax.set_xlabel("Input size n", fontsize=13)
    ax.annotate(
        "Algorithm-specific work / cycle",
        xy=(0, 1.01),
        xycoords=("axes fraction", "axes fraction"),
        ha="left",
        va="bottom",
        fontsize=13,
    )
    ax.set_ylim(bottom=0, top=max_y * 1.12)
    ax.legend(fontsize=11, bbox_to_anchor=(1.02, 1), loc="upper left")
    save_figure(fig, output_dir, output_name)


def plot_tc_graph_work_group(data, output_dir, output_name):
    graph_funcs = [
        "bgl_tc_transitive_closure",
        "igraph_tc_transitive_closure",
    ]
    present_funcs = [func for func in graph_funcs if func in data]
    if not present_funcs:
        return

    fig, ax = plt.subplots(figsize=(11, 6.5))
    fig.patch.set_facecolor("white")
    style_axes(ax)

    max_y = 0.0
    for idx, func in enumerate(present_funcs):
        n_vals = sorted(data[func])
        points = [(n, graph_work_rate(func, data[func][n])) for n in n_vals]
        points = [(n, y) for n, y in points if y is not None]
        if not points:
            print(f"Skipping {func} in TC graph-work plot: no work field")
            continue
        n_vals = [n for n, _ in points]
        perf = [y for _, y in points]
        max_y = max(max_y, max(perf))
        ax.plot(
            n_vals,
            perf,
            marker="s",
            linewidth=2.2,
            markersize=6,
            color=COLORS[idx % len(COLORS)],
            label=LABELS.get(func, func),
        )

    ax.set_title("BGL Graph TC Work Rate", fontsize=18, fontweight="bold", pad=18)
    ax.set_xlabel("Input size n", fontsize=13)
    ax.annotate(
        "Graph work units / cycle",
        xy=(0, 1.01),
        xycoords=("axes fraction", "axes fraction"),
        ha="left",
        va="bottom",
        fontsize=13,
    )
    if max_y > 0:
        ax.set_ylim(bottom=0, top=max_y * 1.12)
    ax.legend(fontsize=11, bbox_to_anchor=(1.02, 1), loc="upper left")
    save_figure(fig, output_dir, output_name)


def plot_cycles_group(data, title, funcs, output_dir, output_name):
    present_funcs = [func for func in funcs if func in data]
    if not present_funcs:
        print(f"No data available for {title}")
        return

    fig, ax = plt.subplots(figsize=(11, 6.5))
    fig.patch.set_facecolor("white")
    style_axes(ax)

    for idx, func in enumerate(present_funcs):
        n_vals = sorted(data[func])
        cycles = [data[func][n]["cycles"] for n in n_vals]
        ax.plot(
            n_vals,
            cycles,
            marker="o",
            linewidth=2.2,
            markersize=6,
            color=COLORS[idx % len(COLORS)],
            label=LABELS.get(func, func),
        )

    ax.set_title(title, fontsize=18, fontweight="bold", pad=18)
    ax.set_xlabel("Input size n", fontsize=13)
    ax.annotate(
        "Cycles",
        xy=(0, 1.01),
        xycoords=("axes fraction", "axes fraction"),
        ha="left",
        va="bottom",
        fontsize=13,
    )
    ax.set_yscale("log")
    ax.legend(fontsize=11, bbox_to_anchor=(1.02, 1), loc="upper left")
    save_figure(fig, output_dir, output_name)


def main():
    parser = argparse.ArgumentParser(
        description="Plot optional BGL/igraph benchmark comparisons."
    )
    parser.add_argument(
        "-p",
        "--path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the benchmark cycles file.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated comparison plots.",
    )
    args = parser.parse_args()

    data = read_data(args.path)
    sp_funcs = [
        "fw_sp_baseline",
        "fw_sp_morton_avx2",
        "fw_sp_tiled_bdl_avx2",
        "bgl_sp_initialized",
        "igraph_sp_floyd_warshall_original",
    ]
    tc_perf_funcs = [
        "fw_tc_baseline_unpacked",
        "fw_tc_baseline_packed",
        "fw_tc_baseline_packed_row_block4",
        "bgl_tc_initialized",
        "bgl_tc_transitive_closure",
        "igraph_tc_transitive_closure",
    ]
    tc_cycle_funcs = [
        "fw_tc_baseline_unpacked",
        "fw_tc_baseline_packed",
        "fw_tc_baseline_packed_row_block4",
        "bgl_tc_initialized",
        "bgl_tc_transitive_closure",
        "igraph_tc_transitive_closure",
    ]
    bp_funcs = [
        "fw_bp_baseline",
        "fw_bp_morton_avx2",
        "fw_bp_tiled_bdl_avx2",
        "bgl_bp_initialized",
        "igraph_bp_widest_floyd_warshall",
    ]
    plot_group(
        data,
        "SP Comparison",
        sp_funcs,
        args.output_dir,
        "plot0a_sp_comparison.png",
        [
            ("single-core scalar peak (4 ops/cycle)", 4.0),
            ("single-core AVX2 peak (16 ops/cycle)", 16.0),
        ],
    )
    plot_cycles_group(
        data,
        "SP Runtime Comparison",
        sp_funcs,
        args.output_dir,
        "plot0a_sp_cycles.png",
    )
    plot_tc_group(data, args.output_dir, "plot0b_tc_comparison.png")
    plot_tc_graph_work_group(
        data, args.output_dir, "plot0b_tc_graph_work.png")
    plot_cycles_group(
        data,
        "TC Runtime Comparison",
        tc_cycle_funcs,
        args.output_dir,
        "plot0b_tc_cycles.png",
    )
    plot_group(
        data,
        "BP Comparison",
        bp_funcs,
        args.output_dir,
        "plot0c_bp_comparison.png",
        [
            ("single-core scalar peak (4 ops/cycle)", 4.0),
            ("single-core AVX2 peak (16 ops/cycle)", 16.0),
        ],
    )
    plot_cycles_group(
        data,
        "BP Runtime Comparison",
        bp_funcs,
        args.output_dir,
        "plot0c_bp_cycles.png",
    )


if __name__ == "__main__":
    main()
