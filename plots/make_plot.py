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
	words_per_row = (n + 63) // 64
	# Word-level dense/worst-case work model for the current implementation:
	# one reachability-bit test for every (i,k), then one word-wise OR per row word
	# when the test is true. The generated graphs are dense enough that this is the
	# right conservative model for presentation plots; exact counts are data-dependent.
	return (n ** 2) * (1 + words_per_row)

# Map group to opcount function
opcount_func_map = {
	'sp': opcount_sp,
	'tc': opcount_tc,
	'bp': opcount_bp
}

opcount_func_overrides = {
	'fw_tc_baseline_packed': opcount_tc_bitpacked,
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
line_re = re.compile(r"\[(?P<func>[^\]]+)\]\s+n\s*=\s*(?P<n>\d+),.*?:\s*(?P<cycles>[\deE\+\.-]+)\s*cycles")

with open(args.path, 'r') as file:
	for line in file:
		m = line_re.search(line)
		if m:
			func = m.group('func')
			n = int(m.group('n'))
			cycles = float(m.group('cycles'))
			if func not in cycles_data:
				cycles_data[func] = {}
			cycles_data[func][n] = cycles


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
	fig, ax = plt.subplots(figsize=(13, 8))  # Change values to change size of the picture
	fig.patch.set_facecolor("#ffffff")  # background color
	ax.set_facecolor("#ededed")  # background color inside
	all_n_vals = []
	all_perf_vals = []

	for idx, func in enumerate(sorted(funcs)):
		# get data for plotting
		n_vals = sorted(cycles_data[func].keys())
		# Compute performance using the respective opcount function
		perf_vals = [opcount_for_func(group, func, n) / cycles_data[func][n] for n in n_vals]
		# add data to group list (to find max later)
		all_n_vals.extend(n_vals)
		all_perf_vals.extend(perf_vals)
		# Plot the performance curve for this function
		ax.plot(n_vals, perf_vals, marker='o', linewidth=2, markersize=6, color=colors[idx % len(colors)], label=func)
	
	ax.set_xlabel('Input Size n', fontsize=16)
	ax.set_title(f'Performance Plot: {group_titles.get(group)}', fontsize=20, fontweight='bold', pad=30)
	ax.annotate('Performance (operations/cycle)', xy=(0, 1.01), xycoords=('axes fraction', 'axes fraction'), ha='left', va='bottom', fontsize=16, rotation=0, fontweight='normal')

	# Dynamic axis limits
	x_max = max(all_n_vals)
	ax.set_xlim(0, x_max * 1.05)
	y_max = max(all_perf_vals)
	ax.set_ylim(0, y_max * 1.05)

	ax.set_axisbelow(True) 
	ax.grid(True, color='white', alpha=0.8, zorder=0, linewidth=2)
	ax.legend(fontsize=14)
	if all_n_vals:
		plt.xticks(sorted(set(all_n_vals)), rotation=45, fontsize=14)  # Set x-ticks to all unique input sizes
	plt.yticks(fontsize=14)
	plt.tight_layout(rect=[0, 0, 1, 0.92])

	# Save plot as image
	if args.save:
		import os
		script_dir = os.path.dirname(os.path.abspath(__file__))
		img_name = f"plot_{group}.png"
		img_path = os.path.join(script_dir, img_name)
		plt.savefig(img_path, bbox_inches='tight', dpi=200)
		print(f"Saved plot to {img_path}")
	if not args.save:
		plt.show()
