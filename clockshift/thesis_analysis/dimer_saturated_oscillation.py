# -*- coding: utf-8 -*-
"""
Saturated dimer oscillation, fit to an exponentially decaying sinusoid
"""
from thesis_common import (okabe_ito, fig_width, spins, linestyles, add_headroom, format_error, load_loss,
						   make_styles, print_fit, save_fig, yaxis_labels, yaxis_signs)
from scipy.optimize import curve_fit
import numpy as np
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

osc_file = '2023-10-04_E_e.dat'
osc_bg_time = 0.7 # bg shots, taken at the end of the run
osc_tmax = 0.2 # only fit and plot pulse lengths up to and including this

# y axis:
#	'loss': negative signal (N-N_bg)/N_bg, labelled Dimer loss
#	'transfer': positive signal (N_bg-N)/N_bg, labelled Dimer transfer alpha_d
osc_yaxis = 'loss'

# None fits and plots the loss (or transfer) of both c9 and c5. Set to 'sum95', 'c9' or
# 'c5' to fit and plot those raw counts alone, in which case osc_yaxis is not used.
osc_raw_counts = 'sum95'
# with raw counts, include the bg shots in the fit and plot as if they were taken at t=0
osc_bg_at_zero = True
# plot those raw counts as the total fractional loss N/N(0) - 1, where N(0) is the t=0 point
osc_normalize = True
# use the pooled scatter for every point of the oscillation. With 4-5 shots per point, some
# sems are tiny by chance and would dominate the fit
osc_pooled_errors = True

osc_colors = [okabe_ito['green'], okabe_ito['purple']]

def decaying_sin(t, A, f, phi, tau, C):
	return A*np.exp(-t/tau)*np.sin(2*np.pi*f*t - phi) + C

# initial state is a+b, so c9 counts a and c5 counts b
osc_labels = {'c9':r'$a$', 'c5':r'$b$'}

osc_styles = make_styles(osc_colors)
fig_osc, ax = plt.subplots(figsize=(fig_width, 6/10*fig_width))
data = load_loss('dimer_sat_osc', osc_file, 'time (ms)', lambda x: x == osc_bg_time,
				 pool_all=osc_pooled_errors)
if osc_raw_counts is not None and osc_bg_at_zero:
	data['time (ms)'] = data['time (ms)'].replace(osc_bg_time, 0)
	data = data.sort_values('time (ms)')
else:
	data = data[data['time (ms)'] != osc_bg_time]
data = data[data['time (ms)'] <= osc_tmax + 1e-6]
t = data['time (ms)'].to_numpy()
tt = np.linspace(t.min(), t.max(), 1000)

if osc_raw_counts is None:
	sign = yaxis_signs[osc_yaxis]
	osc_ylabel = yaxis_labels[osc_yaxis]
	osc_series = [(osc_labels[spin], sign*data['loss_'+spin], data['em_loss_'+spin]) for spin in spins]
	osc_name = 'dimer_saturated_oscillation'
else:
	sign = 1
	raw_label = {'sum95':r'$a+b$', **osc_labels}[osc_raw_counts]
	osc_ylabel = f'Counts ({osc_raw_counts})'
	y, yerr = data[osc_raw_counts], data['em_'+osc_raw_counts]
	if osc_normalize:
		if not osc_bg_at_zero:
			raise ValueError('osc_normalize needs the t=0 point, so set osc_bg_at_zero = True')
		# N0 is a common scale, so its error is shown on the t=0 point only. Adding it to
		# every point would treat it as independent scatter in the fit.
		N0, em_N0 = y.iloc[0], yerr.iloc[0]
		y, yerr = y/N0 - 1, yerr/N0
		osc_ylabel = r'Fractional loss $N/N(0) - 1$'
	osc_series = [(raw_label, y, yerr)]
	osc_name = 'dimer_saturated_oscillation_' + osc_raw_counts

for (name, y, yerr), sty, color, ls in zip(osc_series, osc_styles, osc_colors, linestyles):
	y, yerr = y.to_numpy(), yerr.to_numpy()
	# fit in units of the mean so that loss and raw counts can share guesses and bounds
	scale = sign*np.abs(y.mean())
	y_fit, yerr_fit = y/scale, yerr/np.abs(scale)

	# the fit has local minima in f, so scan guesses up to the 50 kHz Nyquist limit
	best = None
	for f0 in np.arange(2, 50, 2):
		for tau0 in [0.03, 0.1]:
			try:
				popt, pcov = curve_fit(decaying_sin, t, y_fit, sigma=yerr_fit,
					p0=[0.2, f0, 0, tau0, y_fit.mean()],
					bounds=([0, 0, -2*np.pi, 0.005, -5], [5, 50, 2*np.pi, 5, 5]))
			except RuntimeError:
				continue
			chi2 = np.sum(((y_fit - decaying_sin(t, *popt))/yerr_fit)**2)
			if best is None or chi2 < best[2]:
				best = (popt, pcov, chi2)
	popt, pcov, chi2 = best
	units = np.array([np.abs(scale), 1, 1, 1, np.abs(scale)]) # A and C back to units of y
	popt, perr = popt*units, np.sqrt(np.diag(pcov))*units
	print_fit(name, ['A', 'f [kHz]', 'phi', 'tau [ms]', 'C'], popt, perr, chi2, len(t)-len(popt))
	if osc_raw_counts is not None and osc_normalize:
		# here the error of N0 does matter
		print(f'  total fractional loss -C = {-popt[4]:.3f} +/- {np.hypot(perr[4], (1+popt[4])*em_N0/N0):.2g}')

	label = r'$\tau=$' + format_error(popt[3]*1e3, perr[3]*1e3) + r' $\mu$s'
	ax.errorbar(t, y, yerr=yerr, label=label, ms=4, **sty)
	ax.plot(tt, np.sign(scale)*decaying_sin(tt, *popt), color=color, linestyle=ls)
if osc_raw_counts is None or osc_normalize: # not for raw counts, which are far from 0
	ax.axhline(0, color='grey', linestyle='--', linewidth=0.5, zorder=0)
ax.set(xlabel='Dimer pulse length [ms]', ylabel=osc_ylabel, ylim = [-0.5, 0.0])
ax.locator_params(axis='x', nbins=5)
legend_side = 'bottom' if osc_raw_counts is None and osc_yaxis == 'loss' else 'top'
add_headroom(ax, legend_side)
ax.legend(frameon=False, loc='lower right' if legend_side == 'bottom' else 'upper right')
save_fig(fig_osc, osc_name, Save)

plt.show()
