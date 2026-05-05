## Usage Instructions for `make_plot.py`

This script plots performance data from a measured cycles file. It currently assumes 2n^3 flops for all variants.

You can run it from the command line as follows:

### Basic Usage

```bash
uv run make_plot.py -p <path_to_measured_cycles.txt> -f <which_plot> -s
```

- `-p`, `--path`: Path to the measured cycles file (default: `measured_cycles.txt` in the same folder)
- `-f`, `--func`: Which plot to show. Options:
    - `all`: Show all groups (default)
    - `sp`: Shortest Paths
    - `tc`: Transitive Closures
    - `bp`: Bottleneck Paths
- `-s`, `--save`: Save the plot(s) as PNG images in the current `plots` directory (instead of showing them). Remove it
  if you only want to show but not save the plot(s).

#### Example:

```bash
uv run make_plot.py -p measured_cycles.txt -f tc -s
```

This will plot the performance for Transitive Closures using the data in `measured_cycles.txt` and save the plot as an
image in the `plots` directory.

### Assumptions about the input file

The input file must be a plain text file where each line contains the results for a specific function and input size,
following this format:

```
[<function_name>] n = <input_size>, ...: <cycles> cycles
```

It is expected that all function names contain `sp`, `bp`, or `tc` to allow grouping the data. Other text between the
input size and cycles count is allowed, but will be ignored. Each function can have multiple lines for different input
sizes. The script will parse all valid lines and ignore lines that do not match the expected pattern. The order of the
lines does not matter. They are automatically sorted based on variant and input size.

#### Example lines:

```
[fw_sp_baseline] n = 100, x86_64 TSC (median): 14531 cycles
[fw_tc_2] n = 500, aarch64 PMU (median): 13863 cycles
[fw_bp_3] n = 1000, x86_64 TSC (median): 7736 cycles
```

