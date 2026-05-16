#!/usr/bin/env python3

import argparse
import csv
import os

import matplotlib.pyplot as plt


def parse_sizes(text):
    return [int(item) for item in text.split(",") if item.strip()]


def expected_nonempty(total_groups, entries_per_group, density):
    return total_groups * (1.0 - (1.0 - density) ** entries_per_group)


def memory_estimates(n, density, vector_header_bytes):
    dense_unpacked = n * n
    dense_packed = n * (n // 64) * 8
    vector_headers = n * vector_header_bytes

    initial_nnz = density * n * n
    dense_nnz = n * n

    unpacked_blocks_per_row = n // 8
    initial_unpacked_blocks = expected_nonempty(
        n * unpacked_blocks_per_row, 8, density)
    dense_unpacked_blocks = n * unpacked_blocks_per_row

    packed_words_per_row = n // 64
    initial_packed_words = expected_nonempty(
        n * packed_words_per_row, 64, density)
    dense_packed_words = n * packed_words_per_row

    return {
        "fw_tc_baseline_unpacked": {
            "input": dense_unpacked,
            "closure_peak": dense_unpacked,
        },
        "fw_tc_unpacked_csr": {
            "input": dense_unpacked + vector_headers + initial_nnz * 4,
            "closure_peak": dense_unpacked + vector_headers + dense_nnz * 4,
        },
        "fw_tc_unpacked_bcsr": {
            "input": (dense_unpacked + n * unpacked_blocks_per_row +
                      vector_headers + initial_unpacked_blocks * 4),
            "closure_peak": (dense_unpacked + n * unpacked_blocks_per_row +
                             vector_headers + dense_unpacked_blocks * 4),
        },
        "fw_tc_baseline_packed": {
            "input": dense_packed,
            "closure_peak": dense_packed,
        },
        "fw_tc_packed_csr": {
            "input": dense_packed + vector_headers + initial_nnz * 4,
            "closure_peak": dense_packed + vector_headers + dense_nnz * 4,
        },
        "fw_tc_packed_bcsr": {
            "input": dense_packed + vector_headers + initial_packed_words * 4,
            "closure_peak": dense_packed + vector_headers + dense_packed_words * 4,
        },
    }


def is_packed_variant(variant):
    return variant.endswith("_packed") or "_packed_" in variant


def is_unpacked_variant(variant):
    return variant.endswith("_unpacked") or "_unpacked_" in variant


def filter_rows(rows, kind):
    if kind == "packed":
        return [row for row in rows if is_packed_variant(row["variant"])]
    if kind == "unpacked":
        return [row for row in rows if is_unpacked_variant(row["variant"])]
    return rows


def write_csv(rows, output_path):
    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["n", "variant", "input_bytes",
                              "closure_peak_bytes"])
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, state, output_path, title):
    plt.figure(figsize=(13, 8))
    ax = plt.gca()
    ax.set_facecolor("#ededed")

    variants = sorted({row["variant"] for row in rows})
    for variant in variants:
        variant_rows = sorted(
            (row for row in rows if row["variant"] == variant),
            key=lambda row: row["n"])
        n_vals = [row["n"] for row in variant_rows]
        mib_vals = [row[f"{state}_bytes"] / (1024 * 1024)
                    for row in variant_rows]
        ax.plot(n_vals, mib_vals, marker="o", linewidth=2, label=variant)

    ax.set_xlabel("Input Size n", fontsize=16)
    ax.annotate("Estimated memory footprint (MiB)",
                xy=(0, 1.01), xycoords=("axes fraction", "axes fraction"),
                ha="left", va="bottom", fontsize=16)
    ax.set_title(title, fontsize=20, fontweight="bold", pad=30)
    ax.set_yscale("log")
    ax.grid(True, which="major", color="white", alpha=0.9, linewidth=2)
    ax.grid(True, which="minor", color="white", alpha=0.5, linewidth=1,
            linestyle="--")
    ax.legend(fontsize=12, bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Estimate memory footprint for TC CSR/BCSR layouts.")
    parser.add_argument("--sizes",
                        default="64,128,192,256,320,384,448,512,640,768,896,1024")
    parser.add_argument("--density", type=float, default=0.5,
                        help="Initial edge density used for sparse estimates.")
    parser.add_argument("--vector-header-bytes", type=int, default=24,
                        help="sizeof(std::vector<uint32_t>) on common 64-bit libstdc++ builds.")
    parser.add_argument("--kind", choices=["all", "packed", "unpacked"],
                        default="all")
    parser.add_argument("--output-dir", default="plots/tc_sparse/memory/by_size")
    parser.add_argument("--csv", default="benchmarks/results/tc_sparse_memory.csv")
    args = parser.parse_args()

    rows = []
    for n in parse_sizes(args.sizes):
        estimates = memory_estimates(n, args.density, args.vector_header_bytes)
        for variant, values in estimates.items():
            rows.append({
                "n": n,
                "variant": variant,
                "input_bytes": int(values["input"]),
                "closure_peak_bytes": int(values["closure_peak"]),
            })

    rows = filter_rows(rows, args.kind)
    if not rows:
        raise SystemExit("No memory rows selected.")
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.csv), exist_ok=True)
    write_csv(rows, args.csv)

    suffix = "" if args.kind == "all" else f"_{args.kind}"
    title_suffix = "" if args.kind == "all" else f" ({args.kind})"
    density_tag = str(args.density).replace(".", "p")
    plot(rows, "input",
         os.path.join(args.output_dir,
                      f"tc_sparse_memory{suffix}_input_density_{density_tag}.png"),
         f"TC Sparse-Layout Memory, Input Density {args.density:g}{title_suffix}")
    plot(rows, "closure_peak",
         os.path.join(args.output_dir,
                      f"tc_sparse_memory{suffix}_closure_peak.png"),
         f"TC Sparse-Layout Memory, Closure Peak{title_suffix}")


if __name__ == "__main__":
    main()
