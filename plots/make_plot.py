import matplotlib.pyplot as plt
import argparse
import re

# Functions computing the cost for each group
def opcount_sp(n):
	return 2 * (n ** 3) # number of flops, counting min as 1 flop

def opcount_tc(n):
	return 2 * (n ** 3) # scalar boolean operations: one AND and one OR

def opcount_bp(n):
	return 2 * (n ** 3) # one min and one max operation

def opcount_tc_bitpacked(n):
	bytes_per_row = (n + 7) // 8
	# Byte-level dense/worst-case work model for the current implementation:
	# one reachability-bit test for every (i,k), then one byte-wise OR per row byte
	# when the test is true. The generated graphs are dense enough that this is the
	# right conservative model for presentation plots; exact counts are data-dependent.
	return (n ** 2) * (1 + bytes_per_row)

# Map group to opcount function
opcount_func_map = {
	'sp': opcount_sp,
	'tc': opcount_tc,
	'bp': opcount_bp
}

opcount_func_overrides = {
	'fw_tc_bitpacked_baseline': opcount_tc_bitpacked
}

def opcount_for_func(group, func, n):
	if func in opcount_func_overrides:
		return opcount_func_overrides[func](n)
	return opcount_func_map.get(group)(n)

# Parse command-line arguments
parser = argparse.ArgumentParser(description="Plot performance from measured cycles file.")
parser.add_argument('-p', '--path', type=str, default='measured_cycles.txt', help='Path to measured cycles file')
parser.add_argument('-f', '--func', type=str, default='all', choices=['all', 'sp', 'tc', 'bp'], help='Which plot to show: all, sp, tc, bp')
parser.add_argument('-s', '--save', action='store_true', help='Save plots as images instead of showing them')
args = parser.parse_args()

# Data structure: { function_name: { n: cycles, ... }, ... }
cycles_data = {}


# Regex to match lines like: [fw_sp_baseline] n = 100, x86_64 TSC (median): 1.20123e+06 cycles (supports scientific notation)
line_re = re.compile(
	r"\[(?P<func>[^\]]+)\]\s+n\s*=\s*(?P<n>\d+),.*?(?P<cycles>[\deE\+\.-]+)\s*cycles\s*"
	r"(?:\|\s*IPC:\s*(?P<ipc>[\deE\+\.-]+)\s*)?"
	r"(?:\|\s*L1_DCM:\s*(?P<l1>[\deE\+\.-]+)\s*)?"
	r"(?:\|\s*L2_DCM:\s*(?P<l2>[\deE\+\.-]+))?"
)

with open(args.path, 'r') as file:
	for line in file:
		m = line_re.search(line)
		if m:
			func = m.group('func')
			n = int(m.group('n'))
			cycles = float(m.group('cycles'))
			l1_miss = float(m.group('l1')) if m.group('l1') else None
			l2_miss = float(m.group('l2')) if m.group('l2') else None

			if func not in cycles_data:
				cycles_data[func] = {}

			cycles_data[func][n] = {
				'cycles': cycles,
				'l1': l1_miss,
				'l2': l2_miss
			}


# Set font
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Liberation Sans', 'DejaVu Sans', 'Noto Sans', 'Ubuntu']

# Group function names by sp, tc, bp
groups = {'sp': [], 'tc': [], 'bp': []}
for func in cycles_data:
	if 'sp' in func:
		groups['sp'].append(func)
	elif 'tc' in func:
		groups['tc'].append(func)
	elif 'bp' in func:
		groups['bp'].append(func)

group_titles = {'sp': 'Shortest Paths', 'tc': 'Transitive Closures', 'bp': 'Bottleneck Paths'}
colors = ['#e65a22', '#528e21', '#1f77b4', '#d62728', '#9467bd', '#8c564b']

for group, funcs in groups.items():
	# Only plot selected group(s)
	if args.func != 'all' and group != args.func:
		continue
	if not funcs:
		continue

	metrics = [
		('Performance', 'Performance (modeled operations/cycle)', 'plot_{group}_perf.png'),
		('L1 Cache Misses', 'Absolute Misses', 'plot_{group}_l1.png'),
		('L2 Cache Misses', 'Absolute Misses', 'plot_{group}_l2.png')
	]

	for metric_name, y_label, file_template in metrics:
		fig, ax = plt.subplots(figsize=(13, 8))  # Change values to change size of the picture
		fig.patch.set_facecolor("#ffffff")  # background color
		ax.set_facecolor("#ededed")  # background color inside

		all_n_vals = []
		all_y_vals = []
		valid_plot = False

		for idx, func in enumerate(sorted(funcs)):
			# get data for plotting
			n_vals = sorted(cycles_data[func].keys())

			y_vals = []
			for n in n_vals:
				data = cycles_data[func][n]

				if metric_name == 'Performance':
					y_vals.append(opcount_for_func(group, func, n) / data['cycles'])
				elif metric_name == 'L1 Cache Misses' and data['l1'] is not None:
					y_vals.append(data['l1'])
				elif metric_name == 'L2 Cache Misses' and data['l2'] is not None:
					y_vals.append(data['l2'])

			if not y_vals:
				continue

			valid_plot = True
			all_n_vals.extend(n_vals)
			all_y_vals.extend(y_vals)
			ax.plot(n_vals, y_vals, marker='o', linewidth=2, markersize=6, color=colors[idx % len(colors)], label=func)

		if not valid_plot:
			plt.close(fig)
			continue

		ax.set_xlabel('Input Size n', fontsize=16)
		ax.set_title(f'{metric_name}: {group_titles.get(group)}', fontsize=20, fontweight='bold', pad=30)
		ax.annotate(y_label, xy=(0, 1.01), xycoords=('axes fraction', 'axes fraction'), ha='left', va='bottom', fontsize=16, rotation=0)

		# Dynamic axis limits
		ax.set_xlim(0, max(all_n_vals) * 1.05)
		ax.set_ylim(0, max(all_y_vals) * 1.05)

		# Per i grafici dei Cache Misses, una scala logaritmica su Y aiuta a vedere bene la differenza enorme tra Baseline e Tiled
		if metric_name in ['L1 Cache Misses', 'L2 Cache Misses']:
			ax.set_yscale('log')

		ax.set_axisbelow(True)
		ax.grid(True, color='white', alpha=0.8, zorder=0, linewidth=2)
		ax.legend(fontsize=14)
		plt.xticks(sorted(set(all_n_vals)), rotation=45, fontsize=14)
		plt.yticks(fontsize=14)
		plt.tight_layout(rect=[0, 0, 1, 0.92])

		# Save plot as image
		if args.save:
			import os
			script_dir = os.path.dirname(os.path.abspath(__file__))
			img_name = file_template.format(group=group)
			img_path = os.path.join(script_dir, img_name)
			plt.savefig(img_path, bbox_inches='tight', dpi=200)
			print(f"Saved {metric_name} plot to {img_path}")
		else:
			plt.show()
