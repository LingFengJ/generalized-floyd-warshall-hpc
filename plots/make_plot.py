import matplotlib.pyplot as plt
import argparse
import re
import os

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
	'fw_tc_avx512_packed': opcount_tc_bitpacked,
	'fw_tc_bitpacked_baseline': opcount_tc_bitpacked
}

def opcount_for_func(group, func, n):
	if func in opcount_func_overrides:
		return opcount_func_overrides[func](n)
	return opcount_func_map.get(group)(n)

# Parse command-line arguments
parser = argparse.ArgumentParser(description="Plot performance and hardware metrics from measured cycles file.")
parser.add_argument('-p', '--path', type=str, default='measured_cycles.txt', help='Path to measured cycles file')
parser.add_argument('-f', '--func', type=str, default='all', choices=['all', 'sp', 'tc', 'bp'], help='Which plot to show: all, sp, tc, bp')
parser.add_argument('-s', '--save', action='store_true', help='Save plots as images instead of showing them')
parser.add_argument('--peak-perf', type=float, default=8.0, help='Peak computational performance (Ops/Cycle)')
parser.add_argument('--mem-bw', type=float, default=16.0, help='Peak memory bandwidth (Bytes/Cycle)')
parser.add_argument('--cache-line', type=int, default=64, help='Size of the cache line in bytes (default: 64)')
args = parser.parse_args()

# Data structure: { function_name: { n: cycles, ... }, ... }
cycles_data = {}

line_re = re.compile(
	r"\[(?P<func>[^\]]+)\]\s+n\s*=\s*(?P<n>\d+),.*?(?P<cycles>[\deE\+\.-]+)\s*cycles\s*"
	r"(?:\|\s*L1_DCM:\s*(?P<l1>[\deE\+\.-]+)\s*)?"
	r"(?:\|\s*L2_DCM:\s*(?P<l2>[\deE\+\.-]+)\s*)?"
	r"(?:\|\s*L3_TCM:\s*(?P<l3>[\deE\+\.-]+))?"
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
			l3_miss = float(m.group('l3')) if m.group('l3') else None

			if func not in cycles_data:
				cycles_data[func] = {}

			cycles_data[func][n] = {
				'cycles': cycles,
				'l1': l1_miss,
				'l2': l2_miss,
				'l3': l3_miss
			}

# Set font
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Liberation Sans', 'DejaVu Sans', 'Noto Sans', 'Ubuntu']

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

script_dir = os.path.dirname(os.path.abspath(__file__))

for group, funcs in groups.items():
	# Only plot selected group(s)
	if args.func != 'all' and group != args.func:
		continue
	if not funcs:
		continue

	# Standard graphs (performance, L1 misses, L2 misses)
	metrics = [
		('Performance', 'Performance (operations/cycle)', 'plot_{group}_perf.png'),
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
		ax.annotate(y_label, xy=(0, 1.01), xycoords=('axes fraction', 'axes fraction'), ha='left', va='bottom', fontsize=16)

		# Dynamic axis limits
		ax.set_xlim(0, max(all_n_vals) * 1.05)
		if metric_name in ['L1 Cache Misses', 'L2 Cache Misses']:
			ax.set_yscale('log')
		else:
			ax.set_ylim(0, max(all_y_vals) * 1.05)

		ax.set_axisbelow(True)
		ax.grid(True, color='white', alpha=0.8, linewidth=2)
		ax.legend(fontsize=14)
		plt.xticks(sorted(set(all_n_vals)), rotation=45, fontsize=14)
		plt.yticks(fontsize=14)
		plt.tight_layout(rect=[0, 0, 1, 0.92])

		if args.save:
			plt.savefig(os.path.join(script_dir, file_template.format(group=group)), bbox_inches='tight', dpi=200)
			plt.close(fig)
		else:
			plt.show()

	# Roofline plot
	fig_rf, ax_rf = plt.subplots(figsize=(13, 8))
	fig_rf.patch.set_facecolor("#ffffff")
	ax_rf.set_facecolor("#ededed")

	all_I = []
	all_P = []
	valid_roofline = False

	for idx, func in enumerate(sorted(funcs)):
		n_vals = sorted(cycles_data[func].keys())
		I_vals = []
		P_vals = []

		for n in n_vals:
			data = cycles_data[func][n]
			if data['l3'] is not None and data['l3'] > 0:
				work = opcount_for_func(group, func, n)
				data_movement = data['l3'] * args.cache_line

				intensity = work / data_movement
				performance = work / data['cycles']

				I_vals.append(intensity)
				P_vals.append(performance)

		if I_vals:
			valid_roofline = True
			all_I.extend(I_vals)
			all_P.extend(P_vals)
			ax_rf.plot(I_vals, P_vals, marker='o', linestyle='-', linewidth=2, markersize=8, color=colors[idx % len(colors)], label=func)

	if valid_roofline:
		peak_perf = args.peak_perf
		mem_bw = args.mem_bw
		ridge_point = peak_perf / mem_bw

		min_I = min(all_I) * 0.5
		max_I = max(max(all_I) * 2.0, ridge_point * 5.0)

		I_line = [min_I, ridge_point, max_I]
		P_line = [min_I * mem_bw, peak_perf, peak_perf]

		ax_rf.plot(I_line, P_line, color='black', linewidth=4, linestyle='-', label='Hardware Ceilings', zorder=1)

		ax_rf.text(max_I * 0.8, peak_perf * 1.1, f"Peak: {peak_perf} Ops/cyc", ha='right', va='bottom', fontsize=14, fontweight='bold')
		ax_rf.text(min_I * 1.2, (min_I * 1.2) * mem_bw * 1.3, f"BW: {mem_bw} B/cyc", rotation=40, fontsize=14, fontweight='bold')

		ax_rf.set_xscale('log', base=2)
		ax_rf.set_yscale('log', base=2)

		ax_rf.set_xlabel('Operational Intensity (Ops / Byte)', fontsize=16)
		ax_rf.set_ylabel('Performance (Ops / Cycle)', fontsize=16)
		ax_rf.set_title(f'Roofline Plot: {group_titles.get(group)}', fontsize=20, fontweight='bold', pad=30)

		ax_rf.set_xlim(min_I, max_I)
		ax_rf.set_ylim(min(all_P) * 0.5, peak_perf * 2.0)

		ax_rf.set_axisbelow(True)
		ax_rf.grid(True, which="major", color='white', alpha=0.9, linewidth=2)
		ax_rf.grid(True, which="minor", color='white', alpha=0.5, linewidth=1, linestyle='--')
		ax_rf.legend(fontsize=14, loc='lower right')

		plt.tight_layout(rect=[0, 0, 1, 0.92])

		if args.save:
			plt.savefig(os.path.join(script_dir, f"plot_{group}_roofline.png"), bbox_inches='tight', dpi=200)
			plt.close(fig_rf)
		else:
			plt.show()
	else:
		plt.close(fig_rf)
