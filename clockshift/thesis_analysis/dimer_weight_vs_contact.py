# -*- coding: utf-8 -*-
"""
Dimer spectral weight vs. contact, remade from panel (b) of the manuscript Fig. 3 (Figures/Fig3.py). The settings
for the thermometry, errors, bins and colors are in thesis_contact.py, since contact_vs_temperature.py uses them too
"""
from thesis_common import okabe_ito, fig_width, save_fig
from thesis_contact import (a13, contact_label, e_ac_loss, e_sys_C, fig3_bins, fig3_errors, fig3_rc,
							fig3_suffix, fig3_weight_bins, plot_points, points_C, runs, sty_y,
							weight_points)
import numpy as np
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

# dimer spectral weight. Theory lines are Id/(kF a13) = C ell_d/(pi a13), with ell_d = 160 a0 for the
# square well and 32 pi a0 for coupled channels, and C/pi times the open channel fraction for zero range.
# Each has its slope, line style, color, and the contact where its label starts
weight_theory = {'z.r.':(0.93/np.pi, ':', 'black', 1.1),
				 'SqW':(160/(np.pi*a13), '--', okabe_ito['blue'], 1.4),
				 'CC':(32/a13, '-', okabe_ito['purple'], 2.72)}
# Systematic error of the slope, shared by all runs: the dimer saturation and Rabi frequency, and the
# contact errors except EF, which cancels since both axes go as 1/kF. Drawn as a band around CC
e_sys_slope = np.sqrt((runs['e_sat_scale_dimer']/runs['sat_scale_dimer']).mean()**2
					  + (runs['e_OmegaR_dimer_kHz2']/runs['OmegaR_dimer_kHz2']).mean()**2
					  + e_sys_C**2 - (np.hypot(0.02, 0.01)/2)**2 + e_ac_loss(runs['ToTF_original']).mean()**2)

# dimer length from a line through the origin, fitted to every run with errors in both axes
slope = 0.15
e_fit = 'e_pooled_' if fig3_errors == 'SD' else 'e_tot_' # the SD of a few runs is too uncertain for weights
for _ in range(20): # the weights depend on the slope
	w = 1/(runs[e_fit+'y']**2 + (slope*runs[e_fit+'C'])**2)
	slope = (w*runs['C']*runs['y']).sum()/(w*runs['C']**2).sum()
e_slope = 1/np.sqrt((w*runs['C']**2).sum())
print(f'  ell_d = {np.pi*a13*slope:.0f} +/- {np.pi*a13*e_slope:.0f} (stat) +/- {np.pi*a13*slope*e_sys_slope:.0f} (sys) a0, '
	  f'with a systematic error of {100*e_sys_slope:.1f}%')

with plt.rc_context(fig3_rc):
	fig_weight, ax = plt.subplots(figsize=(fig_width, 5/10*fig_width))
	xx = np.array([0, 1.15*runs['C'].max()])
	ax.set(xlabel=contact_label, ylabel=r'$I_d/k_Fa_{13}$', xlim=[0, xx[1]], ylim=[0, 0.5])
	slope, _, color, _ = weight_theory['CC']
	ax.fill_between(xx, slope*xx*(1 - e_sys_slope), slope*xx*(1 + e_sys_slope), color=color, alpha=0.25, lw=0)
	for label, (slope, ls, color, x_text) in weight_theory.items():
		ax.plot(xx, slope*xx, ls, color=color)
		y_text = slope*x_text*(1 + e_sys_slope if label == 'CC' else 1) + 0.008 # above the band for CC
		ax.text(x_text, y_text, label, color=color, ha='left', va='bottom', rotation_mode='anchor',
				rotation=np.degrees(np.arctan(slope)), transform_rotates_text=True)
	plot_points(ax, weight_points, points_C, sty_y, 'upper left')
	ax.tick_params(axis='y', which='both', right=False)
	mean_a13kF = runs['a13kF'].mean() # the right axis is only exact for the mean kF
	ax_Id = ax.secondary_yaxis('right', functions=(lambda y: y*mean_a13kF, lambda y: y/mean_a13kF))
	ax_Id.set_ylabel(r'Dimer weight $I_d$')
	ax_Id.set_yticks([0, 0.02, 0.04])
weight_suffix = '_ToTF_bins' if fig3_bins == 'manuscript' and fig3_weight_bins == 'ToTF' else ''
save_fig(fig_weight, 'dimer_weight_vs_contact' + fig3_suffix + weight_suffix, Save)

plt.show()
