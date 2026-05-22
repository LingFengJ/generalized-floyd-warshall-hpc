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
            data.setdefault(n, {}).setdefault(func, {})[density] = {
                "cycles": float(match.group("cycles")),
                "l1": float(match.group("l1")) if match.group("l1") else None,
                "l2": float(match.group("l2")) if match.group("l2") else None,
                "l3": float(match.group("l3")) if match.group("l3") else None,
            }

            if match.group("closure_density"):
                closure_density.setdefault(n, {})[density] = float(
                    match.group("closure_density")
                )

    return data, closure_density


def is_packed_variant(func):
    return func.endswith("_packed") or "_packed_" in func


def is_unpacked_variant(func):
    return func.endswith("_unpacked") or "_unpacked_" in func


def filter_kind(data, kind):
    if kind == "packed":
        return {
            func: values
            for func, values in data.items()
            if is_packed_variant(func)
        }
    if kind == "unpacked":
        return {
            func: values
            for func, values in data.items()
            if is_unpacked_variant(func)
        }
    return data


def tc_dense_ops(n):
    return 2 * n**3


def tc_integer_performance(n, cycles, func):
    performance = tc_dense_ops(n) / cycles
    if is_packed_variant(func):
        performance /= 64.0
    return performance


def expected_nonempty(total_groups, entries_per_group, density):
    return total_groups * (1.0 - (1.0 - density) ** entries_per_group)


def memory_estimates(n, density, kind, vector_header_bytes):
    dense_unpacked = n * n
    dense_packed = n * (n // 64) * 8
    vector_headers = n * vector_header_bytes
    nnz = density * n * n

    if kind == "unpacked":
        blocks_per_row = n // 8
        nonempty_blocks = expected_nonempty(n * blocks_per_row, 8, density)
        return {
            "fw_tc_baseline_unpacked": dense_unpacked,
            "fw_tc_unpacked_csr": dense_unpacked + vector_headers + nnz * 4,
            "fw_tc_unpacked_bcsr": (
                dense_unpacked
                + n * blocks_per_row
                + vector_headers
                + nonempty_blocks * 4
            ),
        }

    words_per_row = n // 64
    nonempty_words = expected_nonempty(n * words_per_row, 64, density)
    return {
        "fw_tc_baseline_packed": dense_packed,
        "fw_tc_packed_csr": dense_packed + vector_headers + nnz * 4,
        "fw_tc_packed_bcsr": dense_packed + vector_headers + nonempty_words * 4,
    }


def configure_axis(ax, title, ylabel, log_x=False):
    ax.set_facecolor("#ededed")
    ax.set_xlabel("Input density", fontsize=16)
    if log_x:
        ax.set_xscale("log")
    ax.annotate(
        ylabel,
        xy=(0, 1.01),
        xycoords=("axes fraction", "axes fraction"),
        ha="left",
        va="bottom",
        fontsize=16,
    )
    ax.set_title(title, fontsize=20, fontweight="bold", pad=30)
    ax.grid(True, which="major", color="white", alpha=0.9, linewidth=2)
    ax.grid(
        True,
        which="minor",
        color="white",
        alpha=0.5,
        linewidth=1,
        linestyle="--",
    )


def save_plot(output_dir, filename):
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), bbox_inches="tight", dpi=200)
    plt.close()


def plot_performance(data, n, kind, output_dir, peak, log_x, min_density):
    selected = filter_kind(data[n], kind)
    if not selected:
        return

    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor("#ffffff")

    max_y = 0.0
    for func in sorted(selected):
        densities = [
            density for density in sorted(selected[func])
            if density >= min_density
        ]
        if not densities:
            continue
        y_vals = [tc_integer_performance(
            n, selected[func][density]["cycles"], func)
                  for density in densities]
        max_y = max(max_y, max(y_vals))
        ax.plot(densities, y_vals, marker="o", linewidth=2, label=func)

    if peak is not None:
        ax.axhline(
            peak,
            color="#222222",
            linestyle="--",
            linewidth=2,
            label=f"single-core integer peak ({peak:g} ops/cycle)",
        )
        max_y = max(max_y, peak)

    configure_axis(
        ax,
        f"TC Sparse Layout Performance vs Input Density, n = {n} ({kind})",
        "Integer operations / cycle",
        log_x,
    )
    ax.set_ylim(bottom=0, top=max_y * 1.12 if max_y > 0 else None)
    ax.legend(fontsize=12, bbox_to_anchor=(1.02, 1), loc="upper left")
    save_plot(output_dir, f"tc_sparse_density_sweep_n{n}_{kind}_performance.png")


def plot_memory(densities, closure_density, n, kind, output_dir,
                vector_header_bytes, log_x):
    for state, state_label, density_source in [
        ("input", "Estimated input memory (MiB)", densities),
        ("closure", "Estimated final closure memory (MiB)", closure_density),
    ]:
        if not density_source:
            continue

        rows_by_variant = {}
        for input_density in densities:
            if state == "input":
                estimate_density = input_density
            else:
                estimate_density = density_source.get(input_density)
                if estimate_density is None:
                    continue

            estimates = memory_estimates(
                n, estimate_density, kind, vector_header_bytes)
            for variant, bytes_used in estimates.items():
                rows_by_variant.setdefault(variant, []).append(
                    (input_density, bytes_used / (1024 * 1024))
                )

        if not rows_by_variant:
            continue

        fig, ax = plt.subplots(figsize=(13, 8))
        fig.patch.set_facecolor("#ffffff")
        for variant in sorted(rows_by_variant):
            points = sorted(rows_by_variant[variant])
            ax.plot(
                [point[0] for point in points],
                [point[1] for point in points],
                marker="o",
                linewidth=2,
                label=variant,
            )

        configure_axis(
            ax,
            f"TC Sparse Layout Memory vs Input Density, n = {n} ({kind})",
            state_label,
            log_x,
        )
        ax.legend(fontsize=12, bbox_to_anchor=(1.02, 1), loc="upper left")
        save_plot(
            output_dir,
            f"tc_sparse_density_sweep_n{n}_{kind}_memory_{state}.png",
        )


def plot_closure_density(closure_density, n, output_dir, log_x, min_density):
    if not closure_density:
        return

    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor("#ffffff")
    points = [
        point for point in sorted(closure_density.items())
        if point[0] >= min_density
    ]
    if not points:
        return
    ax.plot(
        [point[0] for point in points],
        [point[1] for point in points],
        marker="o",
        linewidth=2,
        label="measured closure density",
    )
    configure_axis(
        ax,
        f"TC Closure Density vs Input Density, n = {n}",
        "Closure density",
        log_x,
    )
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=12, bbox_to_anchor=(1.02, 1), loc="upper left")
    save_plot(output_dir, f"tc_sparse_density_sweep_n{n}_closure_density.png")


def main():
    parser = argparse.ArgumentParser(
        description="Plot fixed-size TC sparse-layout sweeps over input density."
    )
    parser.add_argument(
        "--input", default="benchmarks/results/tc_sparse_density_n512.txt")
    parser.add_argument("--output-dir", default="plots/tc_sparse/density/sweep_n512")
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--kind", choices=["packed", "unpacked"],
                        default="unpacked")
    parser.add_argument("--unpacked-peak", type=float, default=4.0)
    parser.add_argument("--packed-peak", type=float, default=4.0)
    parser.add_argument("--no-peak", action="store_true")
    parser.add_argument("--log-x", action="store_true",
                        help="Use a logarithmic input-density axis.")
    parser.add_argument("--min-density", type=float, default=0.0,
                        help="Ignore measurements below this input density.")
    parser.add_argument("--vector-header-bytes", type=int, default=24)
    args = parser.parse_args()

    data, closure_density = parse_results(args.input)
    if args.n not in data:
        available = ", ".join(str(n) for n in sorted(data))
        raise SystemExit(
            f"No measurements for n = {args.n}. Available sizes: {available}")

    os.makedirs(args.output_dir, exist_ok=True)
    selected = filter_kind(data[args.n], args.kind)
    densities = sorted({
        density for values in selected.values() for density in values
        if density >= args.min_density
    })
    peak = None
    if not args.no_peak:
        peak = args.unpacked_peak if args.kind == "unpacked" else args.packed_peak

    plot_performance(data, args.n, args.kind, args.output_dir, peak, args.log_x,
                     args.min_density)
    plot_memory(
        densities,
        closure_density.get(args.n, {}),
        args.n,
        args.kind,
        args.output_dir,
        args.vector_header_bytes,
        args.log_x,
    )
    plot_closure_density(
        closure_density.get(args.n, {}), args.n, args.output_dir, args.log_x,
        args.min_density)


if __name__ == "__main__":
    main()
