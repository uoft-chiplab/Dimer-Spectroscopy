# -*- coding: utf-8 -*-
"""
Dimer loss plots for thesis:
	1. b+c to ac dimer projection spectra
	2. saturated dimer oscillation, fit to an exponentially decaying sinusoid
	3. dimer sample loss spectrum, with Gaussian guides to the eye

Data is in clockshift/thesis_data/
"""
# paths
import os
import sys

proj_path = os.path.dirname(os.path.realpath(__file__))
root = os.path.dirname(proj_path)
ana_path = os.path.dirname(root)
if ana_path not in sys.path:
	sys.path.insert(0, ana_path)
if root not in sys.path:
	sys.path.insert(0, root)

data_path = os.path.join(root, 'thesis_data')
fig_path = os.path.join(proj_path, 'figures')

from data_class import Data
from scipy.optimize import curve_fit
from library import generate_plt_styles, paper_settings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

Save = False

### analysis options
# These runs have no VVA=0 shots, so bg shots are selected from the scanned variable.
# Frequencies in MHz, times in ms.
bc_file = '2023-10-03_E_e.dat'
bc_resonance = [48.8025, 48.8415] # shots outside of this range are bg

osc_file = '2023-10-04_E_e.dat'
osc_bg_time = 0.7 # bg shots, taken at the end of the run
osc_tmax = 0.2 # only fit and plot pulse lengths up to and including this

spec_file = '2024-07-17_J_e.dat'
spec_resonance = [43.214, 43.249] # shots outside of this range are bg

# bin width in MHz for the sample spectrum; None plots every frequency separately.
# Bins start at spec_bin_start. If binning, line the edges up with spec_resonance so that
# no bin mixes bg and signal shots, and keep bins well below the ~0.02 MHz wide feature.
spec_bin_width = None
spec_bin_start = 43.186

# y axis of each plot:
#	'loss': negative signal (N-N_bg)/N_bg, labelled Dimer loss
#	'transfer': positive signal (N_bg-N)/N_bg, labelled Dimer transfer alpha_d
bc_yaxis = 'loss'
osc_yaxis = 'loss'
spec_yaxis = 'loss'

# None fits and plots the loss (or transfer) of both c9 and c5. Set to 'sum95', 'c9' or
# 'c5' to fit and plot those raw counts alone, in which case osc_yaxis is not used.
osc_raw_counts = 'sum95'
# with raw counts, include the bg shots in the fit and plot as if they were taken at t=0
osc_bg_at_zero = True
# plot those raw counts as the total fractional loss N/N(0) - 1, where N(0) is the t=0 point
osc_normalize = True

# x points (or bins) with fewer shots than this use the pooled scatter to get their sem
min_shots_for_sem = 3
# use the pooled scatter for every point of the oscillation. With 4-5 shots per point, some
# sems are tiny by chance and would dominate the fit
osc_pooled_errors = True
# same for the sample spectrum, which has mostly 3-4 shots per point
spec_pooled_errors = True

### plot settings
plt.rcdefaults()
plt.rcParams.update(paper_settings) # from library.py
font_size = paper_settings['legend.fontsize']
fig_width = 3.4 # One-column PRL figure size in inches

spins = ['c9', 'c5']
linestyles = [':', '--']

# Okabe-Ito colorblind-safe colors
okabe_ito = {'black':'#000000', 'orange':'#E69F00', 'sky blue':'#56B4E9',
			 'green':'#009E73', 'yellow':'#F0E442', 'blue':'#0072B2',
			 'vermillion':'#D55E00', 'purple':'#CC79A7'}
colors = [okabe_ito['vermillion'], okabe_ito['blue']] # b+c to ac and sample spectrum
osc_colors = [okabe_ito['green'], okabe_ito['purple']] # saturated oscillation

def make_styles(colors):
	""" edges and error bars in the exact color, with faces blended 60% towards white """
	return [{**sty, 'color':color, 'mec':color, 'mfc':0.4*np.array(to_rgb(color)) + 0.6}
			for sty, color in zip(generate_plt_styles(colors), colors)]

styles = make_styles(colors)
osc_styles = make_styles(osc_colors)


def gaussian(x, A, x0, sigma):
	return A*np.exp(-(x-x0)**2/(2*sigma**2))

def decaying_sin(t, A, f, phi, tau, C):
	return A*np.exp(-t/tau)*np.sin(2*np.pi*f*t - phi) + C

def outside(x, limits):
	return (x < limits[0]) | (x > limits[1])

yaxis_signs = {'loss':-1, 'transfer':1}
yaxis_labels = {'loss':'Fractional loss', 'transfer':r'Dimer transfer $\alpha_d$'}

def add_headroom(ax, side, frac=0.35):
	""" extend the y axis at the 'top' or 'bottom' to make room for a legend """
	low, high = ax.get_ylim()
	if side == 'top':
		ax.set_ylim(top=high + frac*(high-low))
	else:
		ax.set_ylim(bottom=low - frac*(high-low))

def format_error(val, err):
	""" value(uncertainty in last digit), e.g. 0.123(4) """
	if not np.isfinite(err) or err <= 0:
		return f'{val:.3g}(?)'
	digits = max(0, -int(np.floor(np.log10(err))))
	return f'{val:.{digits}f}({err*10**digits:.0f})'

def load_loss(folder, file, xname, is_bg, bin_width=None, bin_start=None, pool_all=False):
	"""
	Average counts at each xname and compute loss = (bg - signal)/bg for each spin.
	is_bg takes the array of x values and returns a mask selecting bg shots.
	If bin_width is given, shots are averaged in bins of xname instead, with the errors
	calculated from all of the shots in a bin and x being their mean.
	If pool_all, every point uses the pooled scatter, not just those with few shots.
	Returns the averaged dataframe with loss_{spin} and em_loss_{spin} columns, and with
	the em_ columns of the counts corrected for points with few shots.
	"""
	run = Data(path=os.path.join(data_path, folder), filename=file)
	bg_df = run.data[is_bg(run.data[xname])]
	if bin_width is None:
		group_name = xname
	else:
		group_name = 'bin'
		run.data['bin'] = np.floor((run.data[xname] - bin_start)/bin_width).astype(int)
	run.group_by_mean(group_name)
	data = run.avg_data
	groups = run.data.groupby(group_name)
	n = groups.size().to_numpy()

	print(f'\nAnalyzing {file}: {len(run.data)} shots, {len(bg_df)} bg shots, {len(n)} points')
	for name in spins + ['sum95']:
		# sem is undefined for one shot and unreliable for two, so use the
		# shot-to-shot std pooled over all points for these
		pooled_std = np.sqrt((groups[name].var()*(n-1)).sum()/(n-1).sum())
		data['em_'+name] = np.where(pool_all | (n < min_shots_for_sem), pooled_std/np.sqrt(n), data['em_'+name])

	for spin in spins:
		bg, em_bg = bg_df[spin].mean(), bg_df[spin].sem()
		data['loss_'+spin] = (bg - data[spin])/bg
		data['em_loss_'+spin] = np.sqrt((data['em_'+spin]/bg)**2 + (data[spin]*em_bg/bg**2)**2)
		print(f'{spin} bg = {bg:.0f} +/- {em_bg:.0f}')
	return data

def print_fit(name, params, popt, perr, chi2, dof):
	print(f'{name} fit, reduced chi2 = {chi2/dof:.2f}')
	for p, val, err in zip(params, popt, perr):
		print(f'  {p} = {val:.4g} +/- {err:.2g}')

def save_fig(fig, name):
	fig.tight_layout()
	if Save:
		os.makedirs(fig_path, exist_ok=True)
		fig.savefig(os.path.join(fig_path, name + '.pdf'))


###
### b+c to ac projection
###
# initial state is b+c, so c9 counts b and c5 counts c
bc_labels = {'c9':r'$|2\rangle$', 'c5':r'$|3\rangle$'}
bc_scale = {'c9':1, 'c5':1} # multiplies the fractional loss of each state

sign = yaxis_signs[bc_yaxis]
fig_bc, ax = plt.subplots(figsize=(fig_width, 7/10*fig_width))
data = load_loss('bc_to_ac', bc_file, 'freq', lambda x: outside(x, bc_resonance))
for spin, sty in zip(spins, styles):
	ax.errorbar(data['freq'], sign*bc_scale[spin]*data['loss_'+spin],
			 yerr=bc_scale[spin]*data['em_loss_'+spin],
			 label=bc_labels[spin], ms=4, **sty)
ax.axhline(0, color='gray', linestyle='--', linewidth=0.5)
ax.set(xlabel='Frequency [MHz]', ylabel=yaxis_labels[bc_yaxis])
ax.legend(frameon=False, loc='lower right' if bc_yaxis == 'loss' else 'upper right')
save_fig(fig_bc, 'bc_to_ac_loss')


###
### saturated dimer oscillation
###
# initial state is a+b, so c9 counts a and c5 counts b
osc_labels = {'c9':r'$a$', 'c5':r'$b$'}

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
save_fig(fig_osc, osc_name)


###
### dimer sample loss spectrum
###
# As in HFT_dimer_bg_analysis.py, dimer transfer alpha is the fractional loss, with
# state 2 (c5) halved since two state 2 atoms are lost per dimer. No saturation scaling.
alpha_scale = {'c9':1, 'c5':1/2}
alpha_labels = {'c9':r'$\alpha_{d,1}$', 'c5':r'$\alpha_{d,2}$'}

sign = yaxis_signs[spec_yaxis]
fig_spec, ax = plt.subplots(figsize=(fig_width, 7/10*fig_width))
data = load_loss('dimer_sample_spec', spec_file, 'freq',
				 lambda x: outside(x, spec_resonance), spec_bin_width, spec_bin_start,
				 pool_all=spec_pooled_errors)
x = data['freq'].to_numpy()
xx = np.linspace(x.min(), x.max(), 500)

for spin, sty, color, ls in zip(spins, styles, colors, linestyles):
	y = data['loss_'+spin].to_numpy()*alpha_scale[spin]
	yerr = data['em_loss_'+spin].to_numpy()*alpha_scale[spin]
	# no offset, since the bg comes from the wings of this same scan
	popt, pcov = curve_fit(gaussian, x, y, sigma=yerr, p0=[y.max(), x[np.argmax(y)], 0.007])
	perr = np.sqrt(np.diag(pcov))
	chi2 = np.sum(((y - gaussian(x, *popt))/yerr)**2)
	print_fit(alpha_labels[spin], ['A', 'x0 [MHz]', 'sigma [MHz]'], popt, perr, chi2, len(x)-len(popt))

	ax.errorbar(x, sign*y, yerr=yerr, label=alpha_labels[spin], ms=4, **sty)
	#ax.plot(xx, sign*gaussian(xx, *popt), color=color, linestyle=ls)
ax.axhline(0, color='gray', linestyle='--', linewidth=0.5)
ax.set(xlabel='Frequency [MHz]', ylabel=yaxis_labels[spec_yaxis])
ax.set_xticks(np.arange(43.20, 43.27, 0.02))
ax.legend(frameon=False, loc='lower right' if spec_yaxis == 'loss' else 'upper left')
save_fig(fig_spec, 'dimer_sample_loss_spectrum')

plt.show()
