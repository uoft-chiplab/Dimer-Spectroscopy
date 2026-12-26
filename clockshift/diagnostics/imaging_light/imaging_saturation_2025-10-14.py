# -*- coding: utf-8 -*-
"""
Imaging saturation calibration from 2025-10-14_F, a scan of the imaging light (K AM) at
fixed atom number. The apparent OD falls with light as OD_0/(1 + I/I_sat), so atom
numbers are corrected by (1 + I/I_sat). I_sat is in camera counts.

This uses the python (pythermometry) output of the run, which is not corrected for
saturation. Do not use 2025-10-14_F_e.dat for this: its ROIsum already includes a correction
of about 1 + (roi.ref_mean - roi.bg_mean)/4500.
"""

import numpy as np
import pandas as pd
import os
import sys
# shared modules are in the repo root
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if root not in sys.path:
	sys.path.append(root)
from library import styles, colors, plt_settings
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

plt.rcParams.update(plt_settings)

# This turns on (True) and off (False) saving the plot
Save = False

data_path = os.path.join(root, 'clockshift', 'data', 'imaging_saturation')
file = '2025-10-14_F_KAM_scan_imaging_sat_factor_e_data.csv'

# cycle 6 has about 25% less signal than the other shots at its K AM
exclude_cycles = [6]
# Only fit shots with more light than this. The OD drops again at the lowest light
fit_min_counts = 1000
# the fit is repeated for these minimum counts, to see how much I_sat depends on the choice
fit_min_scan = [0, 500, 1000, 1500, 2000]
# measures of the atom signal. The fits to the cloud failed for over half of the shots
measures = {'ROIsum':'ROI sum', 'roi.OD_max':'Max OD', 'Li.nfit':'Fitted N', 'G.nfit':'Gaussian fit N'}
# measures shown in the plot of I_sat vs. minimum counts
plot_measures = ['ROIsum', 'Li.nfit']
# signal shown in the plot vs. light. It is proportional to ROIsum, so it has the same I_sat
main_measure = 'roi.OD_mean'

def Scott(x, A, B):
	return A/(1+x/B)

def fit_Scott(df, name, min_counts):
	fit_df = df.loc[(df.light > min_counts) & df[name].notna()]
	popt, pcov = curve_fit(Scott, fit_df['light'], fit_df[name], p0=[fit_df[name].max(), 5000])
	return popt, np.sqrt(np.diag(pcov)), len(fit_df)

df = pd.read_csv(os.path.join(data_path, file))
df = df.loc[~df.cycle.isin(exclude_cycles)]
# this run was eigencleaned, so roi.ref_mean already has the dark image (about 653 counts)
# subtracted, and roi.bg_mean should not be subtracted again
df['light'] = df['roi.ref_mean']

print(f'{file}: {len(df)} shots')
results = {}
for name, label in measures.items():
	results[name] = [fit_Scott(df, name, m) for m in fit_min_scan]
	popt, perr, n = fit_Scott(df, name, fit_min_counts)
	print(f'{label}: I_sat = {popt[1]:.0f}({perr[1]:.0f}) from {n} shots above {fit_min_counts} counts, '
		  f'correction at 2000 counts = {1 + 2000/popt[1]:.2f}')
	print('   min counts: I_sat = ' + ', '.join(f'{m}: {p[1]:.0f}({e[1]:.0f})' 
									for m, (p, e, _) in zip(fit_min_scan, results[name])))

popt, perr, _ = fit_Scott(df, main_measure, fit_min_counts)
groups = df.groupby('K AM')[['light', main_measure]]
mean, sem = groups.mean(), groups.sem()

fig, axs = plt.subplots(1, 2, figsize=(10, 4.5))
xs = np.linspace(0, df.light.max(), 200)

# signal vs light
ax = axs[0]
ax.errorbar(mean['light'], mean[main_measure], yerr=sem[main_measure], **styles[0])
ax.plot(xs, Scott(xs, *popt), '--', marker='', color=colors[0], label=r'$I_{\mathrm{sat},c}$ = ' + f'{popt[1]:.0f}({perr[1]:.0f})')
ax.axvline(fit_min_counts, color='gray', linestyle=':', marker='')
ax.set(xlabel=r'Mean ref $I_{c,ref}$ [counts]', ylabel='Mean OD', ylim=[0.01, 0.03])
ax.legend(loc='lower left')

# dependence on the points used in the fit
ax = axs[1]
for i, name in enumerate(plot_measures):
	ax.errorbar(np.array(fit_min_scan) + 40*(i-0.5), [p[1] for p, e, _ in results[name]],
			 yerr=[e[1] for p, e, _ in results[name]], label=measures[name], **styles[i])
ax.set(xlabel='Fit minimum threshold', ylabel=r'$I_{\mathrm{sat},c}$ [counts]')
ax.legend()

fig.tight_layout()
if Save:
	fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'imaging_saturation_2025-10-14.pdf'))

plt.show()
