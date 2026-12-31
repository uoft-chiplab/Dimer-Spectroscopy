# -*- coding: utf-8 -*-
"""
a+c p-wave inelastic spin loss vs. hold time, fit to exponential decays
"""
from thesis_common import ac_path, okabe_ito, fig_width, font_size, linestyles, format_error, make_styles, save_fig
from data_class import Data
from scipy.optimize import curve_fit
import numpy as np
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

# a+c p-wave loss runs. T/TF are the means measured in UShots: for the normal setting on
# 2025-03-24 (0.531) and 03-27 (0.525), since there were none on the day, and for the colder
# setting on the same day (2025-03-26_D, 0.286)
ac_runs = [{'file':'2025-03-26_E_e.dat', 'ToTF':0.53},
		   {'file':'2025-03-26_F_e.dat', 'ToTF':0.29}]
ac_prep_time = 26 # ms, marked with a vertical line

ac_colors = [okabe_ito['orange'], okabe_ito['black']]

def exp_decay(t, A, tau, C):
	return A*np.exp(-t/tau) + C

# initial state is a+c, so c9 counts a and c5 counts c. Colors show T/TF, markers the state
ac_labels = {'c9':r'$|1\rangle$', 'c5':r'$|3\rangle$'}
ac_markers = {'c9':'s', 'c5':'o'}

ac_styles = make_styles(ac_colors)
print('\na+c p-wave loss')
fig_ac, ax = plt.subplots(figsize=(fig_width, 8/10*fig_width))
for run, sty, color, ls in zip(ac_runs, ac_styles, ac_colors, linestyles):
	df = Data(path=ac_path, filename=run['file']).data
	for spin in ac_labels:
		# fit every shot with equal weight, as in ac_p-wave_loss.py
		t, y = df['time'].to_numpy(), df[spin].to_numpy()
		popt, pcov = curve_fit(exp_decay, t, y, p0=[y.max()-y.min(), 50, y.min()])
		perr = np.sqrt(np.diag(pcov))
		# N(0) is the fit at t=0. It is a common scale, so its error is not on the points
		N0 = popt[0] + popt[2]
		print(f"  {run['file']}, {spin}: N(0) = {N0:.0f}, tau = {popt[1]:.1f} +/- {perr[1]:.1f} ms, "
			  f"C/N(0) = {popt[2]/N0:.2f} +/- {perr[2]/N0:.2f}")

		# plot the mean at each time, with errors from the pooled shot-to-shot scatter
		groups = df.groupby('time')[spin]
		mean, n = groups.mean(), groups.size()
		em = np.sqrt((groups.var()*(n-1)).sum()/(n-1).sum()/n)
		# a barely decays, so its tau is not well determined. Only label c, with its tau
		label = None
		if spin == 'c5':
			label = f"$T/T_F={run['ToTF']:.2f}$, " + r'$\tau_3=$' + format_error(popt[1], perr[1]) + ' ms'
		ax.errorbar(mean.index, mean/N0, yerr=em/N0, ms=4, **{**sty, 'marker':ac_markers[spin]})
		tt = np.linspace(0, t.max(), 500)
		ax.plot(tt, exp_decay(tt, *popt)/N0, color=color, linestyle=ls if spin == 'c5' else '-',
				label=label)
ax.axvline(ac_prep_time, color='gray', linestyle='--', linewidth=0.5, zorder=0)
ax.text(ac_prep_time + 1.5, 0.03, 'State preparation time', rotation=90, ha='left', va='bottom',
		color='gray', fontsize=font_size)
ax.set(xlabel='Hold time [ms]', ylabel='$N/N(0)$', ylim=[0, 1.1])
# one legend in the gap between the states, with T/TF from the lines and the state from the markers
handles, labels = ax.get_legend_handles_labels()
for spin in ac_labels:
	handles += ax.plot([], [], marker=ac_markers[spin], color='gray', mfc='white', ms=4, linestyle='')
	labels.append(ac_labels[spin])
ax.legend(handles, labels, frameon=False, loc='upper right', bbox_to_anchor=(1, 0.835),
		  labelspacing=0.15)
save_fig(fig_ac, 'ac_pwave_loss', Save)

plt.show()
