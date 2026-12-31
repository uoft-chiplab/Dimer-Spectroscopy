# -*- coding: utf-8 -*-
"""
Imaging saturation calibration
"""
from thesis_common import img_path, okabe_ito, fig_width, make_styles, save_fig
from scipy.optimize import curve_fit
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

# imaging saturation, as in diagnostics/imaging_light/imaging_saturation_2025-10-14.py. This is
# the python output of the run, since ROIsum in the _e.dat is already corrected for saturation
img_file = '2025-10-14_F_KAM_scan_imaging_sat_factor_e_data.csv'
img_exclude_cycles = [6] # about 25% less signal than the other shots at its K AM
img_min_counts = 1000 # only fit shots with more light than this
img_min_scan = [0, 500, 1000, 1500, 2000] # thresholds for the plot of I_sat vs. threshold
img_measures = {'ROIsum':'ROI sum', 'Li.nfit':'Fitted N'}

img_colors = [okabe_ito['blue'], okabe_ito['orange']]

def imaging_saturation(x, A, Isat):
	return A/(1+x/Isat)

df = pd.read_csv(os.path.join(img_path, img_file))
df = df[~df['cycle'].isin(img_exclude_cycles)]
# this run was eigencleaned, so roi.ref_mean already has the dark image subtracted
df['light'] = df['roi.ref_mean']

def fit_imaging(name, min_counts):
	fit_df = df[(df['light'] > min_counts) & df[name].notna()] # some cloud fits failed
	popt, pcov = curve_fit(imaging_saturation, fit_df['light'], fit_df[name], p0=[fit_df[name].max(), 5000])
	return popt, np.sqrt(np.diag(pcov))

img_styles = make_styles(img_colors)
print('\nImaging saturation')
fig_img, axs = plt.subplots(1, 2, figsize=(2*fig_width, 7/10*fig_width))
Isat_label = r'$I_{\mathrm{sat},c}$'

# mean OD vs. light. It is proportional to ROIsum, so it has the same I_sat
ax = axs[0]
popt, perr = fit_imaging('roi.OD_mean', img_min_counts)
groups = df.groupby('K AM')[['light', 'roi.OD_mean']]
mean, sem = groups.mean(), groups.sem()
xx = np.linspace(0, df['light'].max(), 200)
ax.errorbar(mean['light'], mean['roi.OD_mean'], yerr=sem['roi.OD_mean'], ms=4, **img_styles[0])
ax.plot(xx, imaging_saturation(xx, *popt), '--', color=img_colors[0],
		label=Isat_label + f' = {popt[1]:.0f}({perr[1]:.0f})')
ax.axvline(img_min_counts, color='gray', linestyle=':', linewidth=0.5, zorder=0)
ax.set(xlabel=r'Mean ref $I_{c,ref}$ [counts]', ylabel='Mean OD', ylim=[0.01, 0.03])
ax.legend(frameon=False, loc='lower left')

# dependence on the points used in the fit, with the two measures offset for clarity
ax = axs[1]
for i, (name, label) in enumerate(img_measures.items()):
	fits = [fit_imaging(name, m) for m in img_min_scan]
	Isats, e_Isats = [p[1] for p, e in fits], [e[1] for p, e in fits]
	print(f'  {label}: ' + ', '.join(f'>{m}: {I:.0f}({e:.0f})' for m, I, e in zip(img_min_scan, Isats, e_Isats)))
	ax.errorbar(np.array(img_min_scan) + 40*(i-0.5), Isats, yerr=e_Isats, label=label, ms=4, **img_styles[i])
ax.set(xlabel='Fit minimum threshold', ylabel=Isat_label + ' [counts]')
ax.legend(frameon=False, loc='upper right')
save_fig(fig_img, 'imaging_saturation', Save)

plt.show()
