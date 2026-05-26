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
)


def opcount_sp(n):
    return 2 * n**3


def opcount_tc(n):
    return 2 * n**3


def opcount_bp(n):
    return 2 * n**3


OPCOUNTS = {
    "fw_sp_baseline": opcount_sp,
    "bgl_sp_initialized": opcount_sp,
    "igraph_sp_floyd_warshall_original": opcount_sp,
    "fw_tc_baseline_unpacked": opcount_tc,
    "bgl_tc_initialized": opcount_tc,
    "fw_tc_baseline_packed": opcount_tc,
    "fw_tc_baseline_packed_row_block4": opcount_tc,
    "fw_bp_baseline": opcount_bp,
    "bgl_bp_initialized": opcount_bp,
    "igraph_bp_widest_floyd_warshall": opcount_bp,
}


def performance(func, n, cycles):
    value = OPCOUNTS[func](n) / cycles
    if func in {"fw_tc_baseline_packed", "fw_tc_baseline_packed_row_block4"}:
        value /= 64.0
    return value

LABELS = {
    "fw_sp_baseline": "our SP baseline",
    "bgl_sp_initialized": "BGL SP",
    "igraph_sp_floyd_warshall_original": "igraph SP Floyd-Warshall",
    "fw_tc_baseline_unpacked": "our TC unpacked baseline",
    "fw_tc_baseline_packed": "our TC packed baseline",
    "fw_tc_baseline_packed_row_block4": "our TC packed row-block4",
    "bgl_tc_initialized": "BGL TC via Floyd-Warshall",
    "bgl_tc_transitive_closure": "BGL transitive_closure",
    "igraph_tc_transitive_closure": "igraph TC",
    "fw_bp_baseline": "our BP baseline",
    "bgl_bp_initialized": "BGL BP",
    "igraph_bp_widest_floyd_warshall": "igraph BP widest FW",
}

COLORS = [
    "#e65a22",
    "#1f77b4",
    "#528e21",
    "#9467bd",
    "#d62728",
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
            data.setdefault(func, {})[n] = cycles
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
        perf = [performance(func, n, data[func][n]) for n in n_vals]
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
        "Integer operations/cycle" if "TC" in title else "Performance (operations/cycle)",
        xy=(0, 1.01),
        xycoords=("axes fraction", "axes fraction"),
        ha="left",
        va="bottom",
        fontsize=13,
    )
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
        cycles = [data[func][n] for n in n_vals]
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
        "bgl_sp_initialized",
        "igraph_sp_floyd_warshall_original",
    ]
    tc_perf_funcs = [
        "fw_tc_baseline_unpacked",
        "fw_tc_baseline_packed",
        "fw_tc_baseline_packed_row_block4",
        "bgl_tc_initialized",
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
        "bgl_bp_initialized",
        "igraph_bp_widest_floyd_warshall",
    ]
    plot_group(
        data,
        "SP Comparison",
        sp_funcs,
        args.output_dir,
        "plot0a_sp_comparison.png",
        [("single-core scalar peak (4 ops/cycle)", 4.0)],
    )
    plot_cycles_group(
        data,
        "SP Runtime Comparison",
        sp_funcs,
        args.output_dir,
        "plot0a_sp_cycles.png",
    )
    plot_group(
        data,
        "TC Comparison",
        tc_perf_funcs,
        args.output_dir,
        "plot0b_tc_comparison.png",
        [("single-core scalar integer peak (4 ops/cycle)", 4.0)],
    )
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
        [("single-core scalar peak (4 ops/cycle)", 4.0)],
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
