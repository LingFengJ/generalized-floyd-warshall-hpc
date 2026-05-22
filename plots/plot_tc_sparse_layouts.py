#!/usr/bin/env python3

import argparse
import os
import re

import matplotlib.pyplot as plt


LINE_RE = re.compile(
    r"\[(?P<func>[^\]]+)\]\s+n\s*=\s*(?P<n>\d+),.*?"
    r"(?P<cycles>[\deE+\.-]+)\s*cycles\s*"
    r"(?:\|\s*L1_DCM:\s*(?P<l1>[\deE+\.-]+)\s*)?"
    r"(?:\|\s*L2_DCM:\s*(?P<l2>[\deE+\.-]+)\s*)?"
    r"(?:\|\s*L3_TCM:\s*(?P<l3>[\deE+\.-]+))?"
)


def parse_results(path):
    data = {}
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            match = LINE_RE.search(line)
            if not match:
                continue

            func = match.group("func")
            n = int(match.group("n"))
            data.setdefault(func, {})[n] = {
                "cycles": float(match.group("cycles")),
                "l1": float(match.group("l1")) if match.group("l1") else None,
                "l2": float(match.group("l2")) if match.group("l2") else None,
                "l3": float(match.group("l3")) if match.group("l3") else None,
            }
    return data


def is_packed_variant(func):
    return func.endswith("_packed") or "_packed_" in func


def is_unpacked_variant(func):
    return func.endswith("_unpacked") or "_unpacked_" in func


def is_vector_variant(func):
    return "avx" in func or "neon" in func


def filter_data(data, kind, include_avx, only_patterns, exclude_patterns):
    filtered = data

    if kind == "packed":
        filtered = {func: values for func, values in filtered.items()
                    if is_packed_variant(func)}
    elif kind == "unpacked":
        filtered = {func: values for func, values in filtered.items()
                    if is_unpacked_variant(func)}

    if not include_avx:
        filtered = {func: values for func, values in filtered.items()
                    if not is_vector_variant(func)}

    if only_patterns:
        compiled = [re.compile(pattern) for pattern in only_patterns]
        filtered = {
            func: values for func, values in filtered.items()
            if any(pattern.search(func) for pattern in compiled)
        }

    if exclude_patterns:
        compiled = [re.compile(pattern) for pattern in exclude_patterns]
        filtered = {
            func: values for func, values in filtered.items()
            if not any(pattern.search(func) for pattern in compiled)
        }

    return filtered


def tc_dense_ops(n):
    return 2 * n**3


def tc_integer_performance(n, cycles, func):
    performance = tc_dense_ops(n) / cycles
    if is_packed_variant(func):
        performance /= 64.0
    return performance


def parse_peak_lines(values):
    peak_lines = []
    for value in values:
        if ":" not in value:
            raise SystemExit(
                f"Invalid --peak-line '{value}'. Use 'label:value'.")
        label, number = value.rsplit(":", 1)
        peak_lines.append((label.strip(), float(number)))
    return peak_lines


def plot_metric(data, metric, ylabel, output_path, title, log_y=False,
                peak_lines=None):
    plt.figure(figsize=(13, 8))
    ax = plt.gca()
    ax.set_facecolor("#ededed")

    has_data = False
    max_y = 0.0
    for func in sorted(data):
        n_vals = sorted(data[func])
        y_vals = []
        plotted_n = []
        for n in n_vals:
            entry = data[func][n]
            if metric == "performance":
                y = tc_integer_performance(n, entry["cycles"], func)
            else:
                y = entry[metric]
                if y is None:
                    continue
            plotted_n.append(n)
            y_vals.append(y)

        if y_vals:
            has_data = True
            max_y = max(max_y, max(y_vals))
            ax.plot(plotted_n, y_vals, marker="o", linewidth=2, label=func)

    if not has_data and not (metric == "performance" and peak_lines):
        plt.close()
        return

    if metric == "performance" and peak_lines:
        colors = ["#222222", "#8c2d04", "#54278f", "#005a32"]
        for index, (label, peak) in enumerate(peak_lines):
            ax.axhline(peak, color=colors[index % len(colors)],
                       linestyle="--", linewidth=2, label=label)
            max_y = max(max_y, peak)

    ax.set_xlabel("Input Size n", fontsize=16)
    ax.annotate(ylabel, xy=(0, 1.01), xycoords=("axes fraction", "axes fraction"),
                ha="left", va="bottom", fontsize=16)
    ax.set_title(title, fontsize=20, fontweight="bold", pad=30)
    if log_y:
        ax.set_yscale("log")
    elif metric == "performance" and max_y > 0:
        ax.set_ylim(bottom=0, top=max_y * 1.12)
    ax.grid(True, which="major", color="white", alpha=0.9, linewidth=2)
    ax.grid(True, which="minor", color="white", alpha=0.5, linewidth=1,
            linestyle="--")
    ax.legend(fontsize=12, bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Plot TC sparse-layout benchmark results.")
    parser.add_argument("--input", default="benchmarks/results/tc_sparse_layouts.txt")
    parser.add_argument("--output-dir", default="plots/tc_sparse/layouts/by_size")
    parser.add_argument("--kind", choices=["all", "packed", "unpacked"],
                        default="all",
                        help="Choose which TC variants to plot.")
    parser.add_argument("--include-avx", action="store_true",
                        help="Also include AVX/NEON variants in the plots.")
    parser.add_argument("--only", action="append", default=[],
                        help="Only plot functions matching this regex. Can be repeated.")
    parser.add_argument("--exclude", action="append", default=[],
                        help="Drop functions matching this regex. Can be repeated.")
    parser.add_argument("--output-prefix",
                        help="Filename prefix for generated plots.")
    parser.add_argument("--title",
                        help="Custom plot title.")
    parser.add_argument("--unpacked-peak", type=float, default=4.0)
    parser.add_argument("--packed-peak", type=float, default=4.0)
    parser.add_argument("--unpacked-vector-peak", type=float, default=128.0)
    parser.add_argument("--packed-vector-peak", type=float, default=32.0)
    parser.add_argument("--vector-peak", action="store_true",
                        help="Add a default vector integer peak line.")
    parser.add_argument("--peak-line", action="append", default=[],
                        help="Add a custom peak line as 'label:value'. Can be repeated.")
    parser.add_argument("--no-peak", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    data = filter_data(parse_results(args.input), args.kind, args.include_avx,
                       args.only, args.exclude)
    if not data:
        raise SystemExit("No matching benchmark rows found for the selected filters.")
    suffix = "" if args.kind == "all" else f"_{args.kind}"
    title_suffix = "" if args.kind == "all" else f" ({args.kind})"
    output_prefix = args.output_prefix or f"tc_sparse_layouts{suffix}"
    title = args.title or f"Transitive Closure Sparse-Layout Comparison{title_suffix}"
    peak_lines = []
    if not args.no_peak:
        if args.kind == "unpacked":
            peak_lines.append(
                (f"single-core scalar integer peak ({args.unpacked_peak:g} ops/cycle)",
                 args.unpacked_peak))
            if args.vector_peak:
                peak_lines.append(
                    (f"single-core vector integer peak ({args.unpacked_vector_peak:g} ops/cycle)",
                     args.unpacked_vector_peak))
        elif args.kind == "packed":
            peak_lines.append(
                (f"single-core scalar packed integer peak ({args.packed_peak:g} ops/cycle)",
                 args.packed_peak))
            if args.vector_peak:
                peak_lines.append(
                    (f"single-core AVX512 packed integer peak ({args.packed_vector_peak:g} ops/cycle)",
                     args.packed_vector_peak))
    peak_lines.extend(parse_peak_lines(args.peak_line))

    plot_metric(data, "cycles", "Cycles",
                os.path.join(args.output_dir,
                             f"{output_prefix}_cycles.png"),
                title,
                log_y=True)
    plot_metric(data, "performance", "Integer operations / cycle",
                os.path.join(args.output_dir,
                             f"{output_prefix}_performance.png"),
                title,
                peak_lines=peak_lines)
    plot_metric(data, "l1", "L1 data cache misses",
                os.path.join(args.output_dir,
                             f"{output_prefix}_l1_misses.png"),
                title,
                log_y=True)
    plot_metric(data, "l2", "L2 data cache misses",
                os.path.join(args.output_dir,
                             f"{output_prefix}_l2_misses.png"),
                title,
                log_y=True)
    plot_metric(data, "l3", "L3 total cache misses",
                os.path.join(args.output_dir,
                             f"{output_prefix}_l3_misses.png"),
                title,
                log_y=True)


if __name__ == "__main__":
    main()
