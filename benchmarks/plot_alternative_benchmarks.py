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
    "fw_tc_baseline": opcount_tc,
    "bgl_tc_initialized": opcount_tc,
    "fw_tc_bitpacked_baseline": opcount_tc,
    "igraph_tc_transitive_closure": opcount_tc,
    "fw_bp_baseline": opcount_bp,
    "bgl_bp_initialized": opcount_bp,
    "igraph_bp_widest_floyd_warshall": opcount_bp,
}


def performance(func, n, cycles):
    value = OPCOUNTS[func](n) / cycles
    if func == "fw_tc_bitpacked_baseline":
        value /= 64.0
    return value

LABELS = {
    "fw_sp_baseline": "our SP baseline",
    "bgl_sp_initialized": "BGL SP",
    "igraph_sp_floyd_warshall_original": "igraph SP Floyd-Warshall",
    "fw_tc_baseline": "our TC baseline",
    "fw_tc_bitpacked_baseline": "our TC bit-packed",
    "bgl_tc_initialized": "BGL TC",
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


def plot_group(data, title, funcs, output_dir, output_name):
    present_funcs = [func for func in funcs if func in data]
    missing_funcs = [func for func in funcs if func not in data]
    if missing_funcs:
        print(f"Skipping missing series for {title}: {', '.join(missing_funcs)}")
    if not present_funcs:
        print(f"No data available for {title}")
        return

    fig, ax = plt.subplots(figsize=(11, 6.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#ededed")

    for idx, func in enumerate(present_funcs):
        n_vals = sorted(data[func])
        perf = [performance(func, n, data[func][n]) for n in n_vals]
        ax.plot(
            n_vals,
            perf,
            marker="o",
            linewidth=2.2,
            markersize=6,
            color=COLORS[idx % len(COLORS)],
            label=LABELS.get(func, func),
        )

    ax.set_title(title, fontsize=18, fontweight="bold", pad=18)
    ax.set_xlabel("Input size n", fontsize=13)
    ax.annotate(
        "Performance (integer operations/cycle)" if "TC" in title else "Performance (operations/cycle)",
        xy=(0, 1.01),
        xycoords=("axes fraction", "axes fraction"),
        ha="left",
        va="bottom",
        fontsize=13,
    )
    ax.set_yscale("log")
    ax.grid(True, color="white", linewidth=1.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=11)
    ax.tick_params(axis="both", labelsize=11)
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / output_name
    fig.savefig(output_path, bbox_inches="tight", dpi=200)
    print(f"Saved {output_path}")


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
    plot_group(
        data,
        "SP Comparison",
        ["fw_sp_baseline", "bgl_sp_initialized", "igraph_sp_floyd_warshall_original"],
        args.output_dir,
        "plot0a_sp_comparison.png",
    )
    plot_group(
        data,
        "TC Comparison",
        [
            "fw_tc_baseline",
            "fw_tc_bitpacked_baseline",
            "bgl_tc_initialized",
            "igraph_tc_transitive_closure",
        ],
        args.output_dir,
        "plot0b_tc_comparison.png",
    )
    plot_group(
        data,
        "BP Comparison",
        ["fw_bp_baseline", "bgl_bp_initialized", "igraph_bp_widest_floyd_warshall"],
        args.output_dir,
        "plot0c_bp_comparison.png",
    )


if __name__ == "__main__":
    main()
