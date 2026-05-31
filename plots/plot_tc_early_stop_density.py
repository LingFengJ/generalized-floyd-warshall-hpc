#!/usr/bin/env python3

import argparse
import os
import re

import matplotlib.pyplot as plt


LINE_RE = re.compile(
    r"\[(?P<func>[^\]]+)\]\s+density\s*=\s*(?P<density>[\deE+\.-]+),"
    r"\s*n\s*=\s*(?P<n>\d+),.*?"
    r"(?P<cycles>[\deE+\.-]+)\s*cycles"
)

PAIRS = [
    (
        "scalar row-block4 early stop",
        "fw_tc_baseline_packed_row_block4",
        "fw_tc_baseline_packed_row_block4_early_stop",
    ),
    (
        "AVX512 row-block8 early stop",
        "fw_tc_avx512_packed_row_block8_basic",
        "fw_tc_avx512_packed_row_block8_early_stop",
    ),
]

AUTOTUNED_REFERENCE_NAMES = [
    "fw_tc_avx512_packed_row_block8_reference_early_stop",
    "fw_tc_avx512_packed_row_block8_early_stop_previous",
]

AUTOTUNED_NAME = "fw_tc_avx512_packed_row_block16_tuned_early_stop"

LABELS = {
    "fw_tc_avx512_packed_row_block8_basic": "AVX512 row-block8",
    "fw_tc_avx512_packed_row_block8_reference_early_stop":
        "AVX512 early stop block8",
    "fw_tc_avx512_packed_row_block8_early_stop_previous":
        "AVX512 early stop block8",
    "fw_tc_avx512_packed_row_block16_tuned_early_stop":
        "AVX512 early stop block16 tuned",
}


def parse_results(path):
    data = {}
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            match = LINE_RE.search(line)
            if not match:
                continue
            func = match.group("func")
            density = float(match.group("density"))
            n = int(match.group("n"))
            cycles = float(match.group("cycles"))
            data.setdefault(n, {}).setdefault(density, {})[func] = cycles
    return data


def parse_size_results(path):
    line_re = re.compile(
        r"\[(?P<func>[^\]]+)\]\s+n\s*=\s*(?P<n>\d+),.*?"
        r"(?P<cycles>[\deE+\.-]+)\s*cycles"
    )
    data = {}
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            match = line_re.search(line)
            if not match:
                continue
            func = match.group("func")
            n = int(match.group("n"))
            cycles = float(match.group("cycles"))
            data.setdefault(n, {})[func] = cycles
    return data


def configure_axis(ax, ylabel, title):
    ax.set_facecolor("#ededed")
    ax.set_xlabel("Input density", fontsize=16)
    ax.annotate(
        ylabel,
        xy=(0, 1.01),
        xycoords=("axes fraction", "axes fraction"),
        ha="left",
        va="bottom",
        fontsize=16,
    )
    ax.set_title(title, fontsize=20, fontweight="bold", pad=30)
    ax.grid(True, axis="y", color="white", alpha=0.9, linewidth=2)
    ax.set_axisbelow(True)


def save_plot(output_dir, filename):
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), bbox_inches="tight", dpi=200)
    plt.close()


def select_pairs(data, n):
    available = set()
    for rows in data[n].values():
        available.update(rows)
    for reference_name in AUTOTUNED_REFERENCE_NAMES:
        if reference_name in available and AUTOTUNED_NAME in available:
            return [
                (
                    "AVX512 early stop block8",
                    "fw_tc_avx512_packed_row_block8_basic",
                    reference_name,
                ),
                (
                    "AVX512 early stop block16 tuned",
                    "fw_tc_avx512_packed_row_block8_basic",
                    AUTOTUNED_NAME,
                ),
            ]
    return PAIRS


def plot_speedups(data, n, output_dir):
    densities = sorted(data[n])
    pairs = select_pairs(data, n)

    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor("#ffffff")

    colors = ["#4c78a8", "#59a14f"]
    label_offsets = [(-8, -24), (8, 14)]
    for pair_index, (label, baseline, early_stop) in enumerate(pairs):
        speedups = []
        for density in densities:
            rows = data[n][density]
            speedups.append(rows[baseline] / rows[early_stop])

        ax.plot(
            densities,
            speedups,
            marker="o",
            linewidth=2.5,
            markersize=7,
            color=colors[pair_index % len(colors)],
            label=label,
        )
        for density, speedup in zip(densities, speedups):
            ax.annotate(
                f"{speedup:.1f}x",
                (density, speedup),
                textcoords="offset points",
                xytext=label_offsets[pair_index % len(label_offsets)],
                ha="center",
                fontsize=10,
                color=colors[pair_index % len(colors)],
                bbox={
                    "boxstyle": "round,pad=0.12",
                    "facecolor": "#ededed",
                    "edgecolor": "none",
                    "alpha": 0.82,
                },
            )

    ax.set_xticks(densities)
    ax.set_xticklabels([f"{density:.0%}" for density in densities], fontsize=13)
    configure_axis(ax, "Runtime speedup vs non-early-stop variant",
                   f"Packed TC Early Stop Speedup vs Density, n = {n}")
    ax.margins(x=0.04, y=0.16)
    ax.legend(fontsize=12)
    save_plot(output_dir, f"tc_packed_early_stop_density_n{n}_speedup.png")


def plot_cycles(data, n, output_dir):
    densities = sorted(data[n])
    pairs = select_pairs(data, n)

    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor("#ffffff")

    funcs = []
    for _, baseline, early_stop in pairs:
        for func in [baseline, early_stop]:
            if func not in funcs:
                funcs.append(func)

    for func in funcs:
        y_vals = [data[n][density][func] for density in densities]
        ax.plot(densities, y_vals, marker="o", linewidth=2,
                label=LABELS.get(func, func))

    configure_axis(ax, "Cycles",
                   f"Packed TC Early Stop Runtime vs Density, n = {n}")
    ax.set_yscale("log")
    ax.legend(fontsize=12, bbox_to_anchor=(1.02, 1), loc="upper left")
    save_plot(output_dir, f"tc_packed_early_stop_density_n{n}_cycles.png")


def plot_best_vs_compiler(data, compiler_data, n, density, output_dir):
    density_rows = data[n][density]
    compiler_rows = compiler_data[n]
    labels = [
        "compiler autovec\npacked baseline",
        "our AVX512\nrow-block8",
        "our AVX512 row-block8\n+ early stop",
    ]
    values = [
        compiler_rows["fw_tc_baseline_packed_local"],
        density_rows["fw_tc_avx512_packed_row_block8_basic"],
        density_rows["fw_tc_avx512_packed_row_block8_early_stop"],
    ]

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("#ffffff")
    ax.bar(labels, values, color=["#4c78a8", "#f58518", "#54a24b"])
    configure_axis(
        ax,
        "Cycles",
        f"Packed TC Best Runtime vs Compiler Autovec, n = {n}, density = {density:.0%}",
    )
    ax.set_yscale("log")
    ax.tick_params(axis="x", labelsize=12)
    save_plot(output_dir, f"tc_packed_best_vs_compiler_n{n}_d{density:g}_cycles.png")


def main():
    parser = argparse.ArgumentParser(
        description="Plot packed TC early-stop density experiments.")
    parser.add_argument("--input",
                        default="benchmarks/results/tc_early_stop_density_n4096.txt")
    parser.add_argument("--output-dir", default="plots/tc_packed/early_stop")
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--compiler-input",
                        help="Optional size-based compiler-vectorization result file.")
    parser.add_argument("--compare-density", type=float, default=0.50)
    args = parser.parse_args()

    data = parse_results(args.input)
    if args.n not in data:
        available = ", ".join(str(n) for n in sorted(data))
        raise SystemExit(
            f"No measurements for n = {args.n}. Available sizes: {available}")

    os.makedirs(args.output_dir, exist_ok=True)
    plot_speedups(data, args.n, args.output_dir)
    plot_cycles(data, args.n, args.output_dir)
    if args.compiler_input:
        compiler_data = parse_size_results(args.compiler_input)
        plot_best_vs_compiler(
            data, compiler_data, args.n, args.compare_density, args.output_dir)


if __name__ == "__main__":
    main()
