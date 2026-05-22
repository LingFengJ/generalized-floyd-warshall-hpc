#!/usr/bin/env python3

import argparse
import os
import re

import matplotlib.pyplot as plt


LINE_RE = re.compile(
    r"\[(?P<func>[^\]]+)\]\s+density\s*=\s*(?P<density>[\deE+\.-]+),"
    r"\s*n\s*=\s*(?P<n>\d+),.*?"
    r"(?P<cycles>[\deE+\.-]+)\s*cycles\s*"
    r"(?:\|\s*L1_DCM:\s*(?P<l1>[\deE+\.-]+)\s*)?"
    r"(?:\|\s*L2_DCM:\s*(?P<l2>[\deE+\.-]+)\s*)?"
    r"(?:\|\s*L3_TCM:\s*(?P<l3>[\deE+\.-]+)\s*)?"
    r"(?:\|\s*closure_density:\s*(?P<closure_density>[\deE+\.-]+))?"
)


def parse_results(path):
    data = {}
    closure_density = {}
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            match = LINE_RE.search(line)
            if not match:
                continue

            func = match.group("func")
            density = float(match.group("density"))
            n = int(match.group("n"))
            data.setdefault(density, {}).setdefault(func, {})[n] = {
                "cycles": float(match.group("cycles")),
                "l1": float(match.group("l1")) if match.group("l1") else None,
                "l2": float(match.group("l2")) if match.group("l2") else None,
                "l3": float(match.group("l3")) if match.group("l3") else None,
            }
            if match.group("closure_density"):
                closure_density.setdefault(density, {})[n] = float(
                    match.group("closure_density"))

    return data, closure_density


def is_packed_variant(func):
    return func.endswith("_packed") or "_packed_" in func


def is_unpacked_variant(func):
    return func.endswith("_unpacked") or "_unpacked_" in func


def filter_kind(data, kind):
    if kind == "packed":
        return {func: values for func, values in data.items()
                if is_packed_variant(func)}
    if kind == "unpacked":
        return {func: values for func, values in data.items()
                if is_unpacked_variant(func)}
    return data


def density_tag(density):
    return f"{density:g}".replace(".", "p")


def tc_dense_ops(n):
    return 2 * n**3


def tc_integer_performance(n, cycles, func):
    performance = tc_dense_ops(n) / cycles
    if is_packed_variant(func):
        performance /= 64.0
    return performance


def plot_metric(data, density, kind, metric, ylabel, output_dir, log_y=False):
    selected = filter_kind(data[density], kind)
    if not selected:
        return

    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ededed")

    for func in sorted(selected):
        n_vals = sorted(selected[func])
        y_vals = []
        plotted_n = []
        for n in n_vals:
            entry = selected[func][n]
            if metric == "performance":
                y = tc_integer_performance(n, entry["cycles"], func)
            else:
                y = entry[metric]
                if y is None:
                    continue
            plotted_n.append(n)
            y_vals.append(y)

        if y_vals:
            ax.plot(plotted_n, y_vals, marker="o", linewidth=2, label=func)

    ax.set_xlabel("Input Size n", fontsize=16)
    ax.annotate(ylabel, xy=(0, 1.01), xycoords=("axes fraction", "axes fraction"),
                ha="left", va="bottom", fontsize=16)
    ax.set_title(f"TC Sparse Layouts, Input Density {density:g} ({kind})",
                 fontsize=20, fontweight="bold", pad=30)
    if log_y:
        ax.set_yscale("log")
    ax.grid(True, which="major", color="white", alpha=0.9, linewidth=2)
    ax.grid(True, which="minor", color="white", alpha=0.5, linewidth=1,
            linestyle="--")
    ax.legend(fontsize=12, bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()

    filename = (f"tc_sparse_density_d{density_tag(density)}_{kind}_"
                f"{metric}.png")
    plt.savefig(os.path.join(output_dir, filename), bbox_inches="tight",
                dpi=200)
    plt.close()


def plot_closure_density(closure_density, output_dir):
    if not closure_density:
        return

    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ededed")

    for density in sorted(closure_density):
        n_vals = sorted(closure_density[density])
        y_vals = [closure_density[density][n] for n in n_vals]
        ax.plot(n_vals, y_vals, marker="o", linewidth=2,
                label=f"input density {density:g}")

    ax.set_xlabel("Input Size n", fontsize=16)
    ax.annotate("Closure density", xy=(0, 1.01),
                xycoords=("axes fraction", "axes fraction"),
                ha="left", va="bottom", fontsize=16)
    ax.set_ylim(0, 1.05)
    ax.set_title("TC Closure Density After Floyd-Warshall",
                 fontsize=20, fontweight="bold", pad=30)
    ax.grid(True, which="major", color="white", alpha=0.9, linewidth=2)
    ax.legend(fontsize=12, bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "tc_sparse_density_closure_density.png"),
                bbox_inches="tight", dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Plot density-aware TC sparse-layout benchmark results.")
    parser.add_argument("--input",
                        default="benchmarks/results/tc_sparse_density.txt")
    parser.add_argument("--output-dir", default="plots/tc_sparse/density/by_size")
    parser.add_argument("--kind", choices=["packed", "unpacked"],
                        default="unpacked")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    data, closure_density = parse_results(args.input)

    for density in sorted(data):
        plot_metric(data, density, args.kind, "cycles", "Cycles",
                    args.output_dir, log_y=True)
        plot_metric(data, density, args.kind, "performance",
                    "Integer operations / cycle", args.output_dir)
        plot_metric(data, density, args.kind, "l1", "L1 data cache misses",
                    args.output_dir, log_y=True)
        plot_metric(data, density, args.kind, "l2", "L2 data cache misses",
                    args.output_dir, log_y=True)
        plot_metric(data, density, args.kind, "l3", "L3 total cache misses",
                    args.output_dir, log_y=True)

    plot_closure_density(closure_density, args.output_dir)


if __name__ == "__main__":
    main()
