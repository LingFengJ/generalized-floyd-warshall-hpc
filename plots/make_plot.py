import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
import argparse
import re

# Parse command-line arguments
parser = argparse.ArgumentParser(description="Plot performance from measured cycles file.")
parser.add_argument('-p', '--path', type=str, default='measured_cycles.txt', help='Path to measured cycles file')
parser.add_argument('-f', '--func', type=str, default='all', choices=['all', 'sp', 'tc', 'bp'], help='Which plot to show: all, sp, tc, bp')
args = parser.parse_args()

# Data structure: { function_name: { n: cycles, ... }, ... }
cycles_data = {}

# Regex to match lines like: [fw_sp_baseline] n = 100, x86_64 TSC (median): 14531 cycles
line_re = re.compile(r"\[(?P<func>[^\]]+)\]\s+n\s*=\s*(?P<n>\d+),.*?:\s*(?P<cycles>\d+)\s*cycles")

with open(args.path, 'r') as f:
	for line in f:
		m = line_re.search(line)
		if m:
			func = m.group('func')
			n = int(m.group('n'))
			cycles = int(m.group('cycles'))
			if func not in cycles_data:
				cycles_data[func] = {}
			cycles_data[func][n] = cycles

# Calculate performance: performance = flops / cycles, flops = 2 * n^3
performance_data = {}
for func, n_cycles in cycles_data.items():
	performance_data[func] = {}
	for n, cycles in n_cycles.items():
		flops = 2 * (n ** 3)
		performance = flops / cycles if cycles > 0 else 0
		performance_data[func][n] = performance


# Set attractive sans-serif font
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Liberation Sans', 'DejaVu Sans', 'Noto Sans', 'Ubuntu']

# Group function names by prefix (sp, tc, bp)
groups = {'sp': [], 'tc': [], 'bp': []}
for func in performance_data:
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
	fig, ax = plt.subplots(figsize=(13, 8))  # Create a new figure and axes for the plot
	fig.patch.set_facecolor("#ffffff")  # Set the background color of the figure
	ax.set_facecolor("#ededed")  # Set the background color of the axes
	all_n_vals = []  # List to collect all input sizes for this group
	all_perf_vals = []  # List to collect all performance values for this group
	for idx, func in enumerate(sorted(funcs)):
		# get data for plotting
		n_vals = sorted(performance_data[func].keys())
		perf_vals = [performance_data[func][n] for n in n_vals]
		# add datat to group list (to find max later)
		all_n_vals.extend(n_vals)
		all_perf_vals.extend(perf_vals)
		# Plot the performance curve for this function
		ax.plot(n_vals, perf_vals, marker='o', linewidth=2, markersize=6, color=colors[idx % len(colors)], label=func)  
	ax.set_xlabel('Input Size n', fontsize=16)  # Set the x-axis label
	ax.set_title(f'Performance Plot: {group_titles.get(group, group)}', fontsize=20, fontweight='bold', pad=30)  # Set the plot title
	ax.annotate('Performance (FLOPs/cycle)', xy=(0, 1.01), xycoords=('axes fraction', 'axes fraction'), ha='left', va='bottom', fontsize=16, rotation=0, fontweight='normal')  # Add a horizontal y-label above the y-axis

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
	plt.show()