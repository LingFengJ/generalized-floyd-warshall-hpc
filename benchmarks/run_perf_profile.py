#!/usr/bin/env python3

import argparse
import os
import subprocess
import sys


VARIANT_TO_FUNC = {
    "sp": "fw_perf_sp",
    "bp": "fw_perf_bp",
    "tc_unpacked": "fw_perf_tc_unpacked",
    "tc_packed": "fw_perf_tc_packed",
}

VARIANT_TO_GROUP = {
    "sp": "sp",
    "bp": "bp",
    "tc_unpacked": "tc",
    "tc_packed": "tc",
}


def parse_sizes(sizes):
    return [int(size) for size in sizes.split(",") if size]


def estimate_peak_perf():
    try:
        result = subprocess.run(
            ["lscpu"], check=True, capture_output=True, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return 8.0

    flags = result.stdout.lower()
    if "avx512f" in flags:
        return 8.0
    if "avx2" in flags:
        return 4.0
    return 1.0


def parse_perf_csv(stderr):
    counters = {}
    for line in stderr.splitlines():
        fields = line.split(",")
        if len(fields) < 3:
            continue

        value = fields[0].strip()
        event = fields[2].strip()
        if not value or value == "<not counted>" or value == "<not supported>":
            continue

        try:
            counters[event] = int(value)
        except ValueError:
            continue

    return counters


def run_perf(executable, variant, size):
    command = [
        "perf", "stat", "-x,", "-e",
        "cycles,L1-dcache-load-misses,LLC-load-misses",
        executable, "-n", str(size), "-v", variant,
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise RuntimeError(f"perf failed for {variant} at n = {size}")

    counters = parse_perf_csv(result.stderr)
    return counters


def format_line(variant, size, counters):
    cycles = counters.get("cycles")
    l1 = counters.get("L1-dcache-load-misses")
    llc = counters.get("LLC-load-misses")

    if cycles is None:
        raise RuntimeError(f"perf did not report cycles for n = {size}")

    line = f"[{VARIANT_TO_FUNC[variant]}] n = {size}, perf stat: {cycles} cycles"
    if l1 is not None:
        line += f" | L1_DCM: {l1}"
    if llc is not None:
        line += f" | L3_TCM: {llc}"
    return line


def write_lines(lines, output_path):
    if output_path is None:
        for line in lines:
            print(line)
        return

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        for line in lines:
            file.write(line + "\n")


def maybe_plot(args, output_path):
    if not args.plot:
        return
    if output_path is None:
        raise RuntimeError("--plot requires --output so make_plot.py has a file")

    peak_perf = estimate_peak_perf() if args.peak_perf == "auto" else float(args.peak_perf)
    command = [
        sys.executable, "plots/make_plot.py",
        "-p", output_path,
        "-f", VARIANT_TO_GROUP[args.variant],
        "--peak-perf", str(peak_perf),
        "--mem-bw", str(args.mem_bw),
        "-s",
    ]
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(
        description="Run perf stat for one fw_profiling variant over several sizes.")
    parser.add_argument("-v", "--variant", required=True,
                        choices=sorted(VARIANT_TO_FUNC),
                        help="fw_profiling variant to run")
    parser.add_argument("-s", "--sizes", default="64,128,256,512",
                        help="Comma-separated input sizes")
    parser.add_argument("-e", "--executable", default="build/fw_profiling",
                        help="Path to fw_profiling")
    parser.add_argument("-o", "--output",
                        help="Output file in make_plot.py-compatible format")
    parser.add_argument("--plot", action="store_true",
                        help="Generate plots with plots/make_plot.py")
    parser.add_argument("--peak-perf", default="auto",
                        help="Roofline peak ops/cycle, or 'auto'")
    parser.add_argument("--mem-bw", type=float, default=16.0,
                        help="Roofline memory bandwidth in bytes/cycle")
    args = parser.parse_args()

    lines = []
    for size in parse_sizes(args.sizes):
        counters = run_perf(args.executable, args.variant, size)
        lines.append(format_line(args.variant, size, counters))

    write_lines(lines, args.output)
    maybe_plot(args, args.output)


if __name__ == "__main__":
    main()
