import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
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

# Map group to opcount function
opcount_func_map = {
	'sp': opcount_sp,
	'tc': opcount_tc,
	'bp': opcount_bp
}

def opcount_for_func(group, func, n):
	return opcount_func_map.get(group)(n)

def performance_for_func(group, func, n, cycles):
	performance = opcount_for_func(group, func, n) / cycles
	if group == 'tc' and ('packed' in func or 'bitpacked' in func):
		performance /= 64.0
	return performance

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

	perf_label = 'Performance (integer operations/cycle)' if group == 'tc' else 'Performance (operations/cycle)'
	metrics = [
		('Performance', perf_label, 'plot_{group}_perf.png'),
		('L1 Cache Misses', 'Absolute Misses', 'plot_{group}_l1.png'),
		('L2 Cache Misses', 'Absolute Misses', 'plot_{group}_l2.png')
	]

	for metric_name, y_label, file_template in metrics:
		fig, ax = plt.subplots(figsize=(13, 8))
		fig.patch.set_facecolor("#ffffff")
		ax.set_facecolor("#ededed")

		all_n_vals = []
		all_y_vals = []
		valid_plot = False

		for idx, func in enumerate(sorted(funcs)):
			n_vals = sorted(cycles_data[func].keys())
			y_vals = []

			for n in n_vals:
				data = cycles_data[func][n]
				if metric_name == 'Performance':
					y_vals.append(performance_for_func(group, func, n, data['cycles']))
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

		ax.set_xlim(0, max(all_n_vals) * 1.05)

		if metric_name in ['L1 Cache Misses', 'L2 Cache Misses']:
			ax.set_yscale('log')
			ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, subs=(1.0,), numticks=20))
		else:
			ax.set_ylim(0, max(all_y_vals) * 1.05)

		ax.set_axisbelow(True)
		ax.grid(True, which="major", color='white', alpha=0.9, linewidth=2)
		ax.grid(True, which="minor", color='white', alpha=0.5, linewidth=1, linestyle='--')
		ax.legend(fontsize=14, bbox_to_anchor=(1.02, 1), loc='upper left')

		plt.xticks(sorted(set(all_n_vals)), rotation=45, fontsize=14)
		plt.yticks(fontsize=14)
		plt.tight_layout()

		if args.save:
			plt.savefig(os.path.join(script_dir, file_template.format(group=group)), bbox_inches='tight', dpi=200)
			plt.close(fig)
		else:
			plt.show()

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
				if group == 'tc' and ('packed' in func or 'bitpacked' in func):
					work /= 64.0
				data_movement = data['l3'] * args.cache_line

				intensity = work / data_movement
				performance = work / data['cycles']

				I_vals.append(intensity)
				P_vals.append(performance)

		if I_vals:
			valid_roofline = True
			all_I.extend(I_vals)
			all_P.extend(P_vals)

			curr_color = colors[idx % len(colors)]
			ax_rf.plot(I_vals, P_vals, marker='o', linestyle='-', linewidth=2, markersize=8, color=curr_color, label=func)

			for i in range(len(I_vals) - 1):
				ax_rf.annotate('', xy=(I_vals[i+1], P_vals[i+1]), xytext=(I_vals[i], P_vals[i]),
				               arrowprops=dict(arrowstyle="->", color=curr_color, lw=2, shrinkA=8, shrinkB=8))

	if valid_roofline:
		peak_perf = 4.0 if group == 'tc' and args.peak_perf == 8.0 else args.peak_perf
		mem_bw = args.mem_bw
		ridge_point = peak_perf / mem_bw

		min_I = min(min(all_I) * 0.5, ridge_point * 0.5)
		max_I = max(max(all_I) * 2.0, ridge_point * 5.0)

		I_line = [min_I, ridge_point, max_I]
		P_line = [min_I * mem_bw, peak_perf, peak_perf]

		ax_rf.plot(I_line, P_line, color='black', linewidth=4, linestyle='-', label='Hardware Ceilings', zorder=3)

		ax_rf.text(max_I * 0.8, peak_perf * 1.15, f"Peak: {peak_perf} Ops/cyc", ha='right', va='bottom', fontsize=14, fontweight='bold')
		ax_rf.text(min_I * 1.2, (min_I * 1.2) * mem_bw * 1.4, f"BW: {mem_bw} B/cyc", rotation=35, fontsize=14, fontweight='bold')

		ax_rf.set_xscale('log', base=2)
		ax_rf.set_yscale('log', base=2)
		ax_rf.xaxis.set_major_locator(ticker.LogLocator(base=2.0, subs=(1.0,), numticks=40))
		ax_rf.yaxis.set_major_locator(ticker.LogLocator(base=2.0, subs=(1.0,), numticks=40))

		intensity_label = 'Integer Operational Intensity (Ops / Byte)' if group == 'tc' else 'Operational Intensity (Ops / Byte)'
		performance_label = 'Performance (Integer Ops / Cycle)' if group == 'tc' else 'Performance (Ops / Cycle)'
		ax_rf.set_xlabel(intensity_label, fontsize=16)
		ax_rf.set_title(f'Roofline Plot: {group_titles.get(group)}', fontsize=20, fontweight='bold', pad=30)

		ax_rf.annotate(performance_label, xy=(0, 1.01), xycoords=('axes fraction', 'axes fraction'), ha='left', va='bottom', fontsize=16)

		min_P = min(all_P)
		y_bottom_limit = max(min_P * 0.2, 1e-4)

		ax_rf.set_xlim(min_I, max_I)
		ax_rf.set_ylim(y_bottom_limit, peak_perf * 3.0)

		ax_rf.set_axisbelow(True)
		ax_rf.grid(True, which="major", color='white', alpha=0.9, linewidth=2)
		ax_rf.grid(True, which="minor", color='white', alpha=0.5, linewidth=1, linestyle='--')

		ax_rf.legend(fontsize=14, bbox_to_anchor=(1.02, 1), loc='upper left')

		plt.tight_layout()

		if args.save:
			plt.savefig(os.path.join(script_dir, f"plot_{group}_roofline.png"), bbox_inches='tight', dpi=200)
			plt.close(fig_rf)
		else:
			plt.show()
	else:
		plt.close(fig_rf)
