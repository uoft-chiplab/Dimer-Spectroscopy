# -*- coding: utf-8 -*-
"""
Dimer loss plots for thesis:
	1. b+c to ac dimer projection spectra
	2. saturated dimer oscillation, fit to an exponentially decaying sinusoid
	3. dimer sample loss spectrum, with Gaussian guides to the eye
	4. dimer saturation curves, with their linear response
	5. HFT saturation curves, with their linear response
	6. a+c p-wave inelastic spin loss vs. hold time, fit to exponential decays
	7. imaging saturation calibration
	8. dimer spectrum in scaled units, fit to a Fermi-Dirac lineshape
	9. chi^2 of that lineshape fit vs. the Gaussian width in the convolution
	10. the Fermi-Dirac lineshape by itself, without the convolution
	11. dimer spectra for a long and a short pulse, and spectral weight vs. pulse time, remade
		from panels (b) and (c) of the manuscript Fig. 2 (Figures/Fig2.py)
	12. contact vs. temperature, remade from panel (a) of the manuscript Fig. 3 (Figures/Fig3.py)
	13. dimer spectral weight vs. contact, remade from panel (b) of the same figure

Data is in clockshift/thesis_data/, except for the saturation curves, which are the saved
fits in clockshift/rf_saturation_analysis/saturation_data/, the a+c loss, which is in
clockshift/data/ac_loss/, the imaging saturation, in clockshift/data/imaging_saturation/, and
the remade manuscript figures, which use the saved results in Figures/data/Fig2/ and Fig3/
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
sat_path = os.path.join(root, 'rf_saturation_analysis', 'saturation_data')
ac_path = os.path.join(root, 'data', 'ac_loss')
img_path = os.path.join(root, 'data', 'imaging_saturation')
fig2_path = os.path.join(ana_path, 'Figures', 'data', 'Fig2')
fig3_path = os.path.join(ana_path, 'Figures', 'data', 'Fig3')
fig_path = os.path.join(proj_path, 'figures')

from data_class import Data
from clockshift.pwave_fd_interp import distRAv, TTFs # Fermi-Dirac distributions, Ben Olsen
from Figures.plot_settings import bin_data
from Summary.General.contact_interpolation import contact_interpolation # trap-averaged contact vs. T/TF
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import brentq, curve_fit
from library import a0, ChipBlackman, generate_plt_styles, paper_settings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, to_hex, LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import ConnectionPatch, Rectangle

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

# dimer saturation curves to plot. 2025-03-06_C_e.dat (0.95 T_F) is left out, since its
# transfer is only about 0.03
dimer_sat_files = ['2025-02-13_J_e.dat', '2025-02-13_S_e.dat', '2025-02-14_C_e.dat']
# all HFT saturation curves at this detuning in kHz are plotted
HFT_sat_detuning = 100
# region shown in the zoomed-in versions of the HFT plot
HFT_zoom_xlim = [0, 600]
HFT_zoom_ylim = [0, 0.25]

# a+c p-wave loss runs. T/TF are the means measured in UShots: for the normal setting on
# 2025-03-24 (0.531) and 03-27 (0.525), since there were none on the day, and for the colder
# setting on the same day (2025-03-26_D, 0.286)
ac_runs = [{'file':'2025-03-26_E_e.dat', 'ToTF':0.53},
		   {'file':'2025-03-26_F_e.dat', 'ToTF':0.29}]
ac_prep_time = 26 # ms, marked with a vertical line

# imaging saturation, as in diagnostics/imaging_light/imaging_saturation_2025-10-14.py. This is
# the python output of the run, since ROIsum in the _e.dat is already corrected for saturation
img_file = '2025-10-14_F_KAM_scan_imaging_sat_factor_e_data.csv'
img_exclude_cycles = [6] # about 25% less signal than the other shots at its K AM
img_min_counts = 1000 # only fit shots with more light than this
img_min_scan = [0, 500, 1000, 1500, 2000] # thresholds for the plot of I_sat vs. threshold
img_measures = {'ROIsum':'ROI sum', 'Li.nfit':'Fitted N'}

# scaled dimer spectrum, from the same run as the sample spectrum (spec_file). The gas parameters
# are in dimer_metadata_file.xlsx, and agree with the UShots taken just before (2024-07-17_G:
# EF = 13.27(4) kHz, T/TF = 0.337(2), T = 4.47(4) kHz)
ls_EF = 13.3 # kHz
ls_ToTF = 0.34 # so T = 4.5 kHz
ls_res_freq = 47.2227 # MHz, 12-resonance at 202.14 G
ls_trf = 640e-6 # s
ls_VVA = 1.45
ls_RabiperVpp = 14.44/0.656 # kHz/Vpp, 43 MHz calibration from 2024-09-25
ls_sigma = 0.25 # EF, standard deviation of the Gaussian in the convolution. Was 0.4 with 'original'
# How the tabulated P(q), where q = |k1-k2|/2 in kF for two atoms at the same position, is turned
# into a spectrum at detuning -E:
#	'original': E = q^2 and P(q), as in acdimer_lineshape_fit_pulseconvolve_FDgauss.py
#	'pair energy': E = hbar^2 q^2/m = 2q^2 in EF, with P(q) dq converted to P(E) dE
# 'original' is wrong, and is only kept for comparison. See FD_lineshape_note.md
ls_FD_type = 'pair energy'
ls_sigma_scan = np.arange(0, 1.01, 0.2) # EF, widths for the plot of chi^2 vs. width

# remade manuscript Fig. 2 (b) and (c)
fig2_EF = {640:0.0133, 10:0.0182} # MHz, for each pulse length in us
fig2_text_size = 9.5 # labels in the plots. The legend is 1 smaller
fig2_n_avg = 4 # Id is the mean of this many points, starting from the shortest pulse

# remade manuscript Fig. 3. Thermometry of the runs, from the UShots before and after each:
#	'original': as in the saved results
#	'reanalyzed': T/TF and EF from fig3_metadata_file. Figures are saved under a separate name
fig3_thermometry = 'reanalyzed'
fig3_metadata_file = 'dimer_metadata_2026-12-29.xlsx' # in thesis_data
# Values that replace those in fig3_metadata_file. UShots N on 2024-11-04 belongs to two runs, since the
# evaporation was changed during it: the first 20 shots to run M (after) and the rest to run O (before).
# The reanalysis only has the later, colder shots, so this is an estimate for run M: its original values
# (0.5096(86), 16.37(10) kHz) times the reanalyzed/original ratio at that T/TF. The ratio is from a linear
# fit vs. T/TF to that day's other UShots (L, P, Q, S, and the later shots of N): 0.790 for T/TF, 1.024 for EF
fig3_metadata_fixes = {'2024-11-04_M_e':{'ToTF_f':0.4028, 'ToTF_f_sem':0.0074, 'EF_f':16.77, 'EF_f_sem':0.11}}
# Errors of the binned points:
#	'Paule-Mandel': the scatter of all runs about fig3_trend, beyond their own errors, is added to the
#		error of each run in quadrature
#	'pooled SD': the relative standard deviation of the runs in a T/TF bin, pooled over the bins with
#		more than one run, is the error of every run. It replaces their own errors
#	'SD': the standard deviation of the runs in each plotted bin is the error of its runs, so a point has
#		SD/sqrt(n). Bins with a single run have no SD, and use the pooled SD
#	'manuscript': only the errors within each run. Always uses the 'manuscript' bins
fig3_errors = 'pooled SD'
# temperature dependence that the Paule-Mandel scatter is measured about: 'quadratic' in T/TF, or
# 'theory' for the shape of the trap-averaged contact with a free amplitude 
fig3_trend = 'theory'
# Bins:
#	'manuscript': fig3_nbins bins of equal width in the x variable of each plot. Empty ones are skipped
#	'ToTF groups': runs with T/TF within fig3_bin_width of each other, the same groups in both plots
fig3_bins = 'manuscript'
fig3_nbins = 16
# variable that the 'manuscript' bins of the dimer weight plot are in: 'contact' as in the manuscript, or
# 'ToTF' for the same bins as the contact plot, so that each point is the same runs in both plots. With
# 'ToTF' the figure is saved under a separate name. Not available with 'manuscript' errors
fig3_weight_bins = 'ToTF'
fig3_bin_width = 0.02 # largest difference in T/TF between any two runs in a group. 0 plots every run
# color the points by ff, the correction to the c9 counts of each run. The bins and errors of the runs do
# not change, but a bin with several values of ff is split into one point for each. The figures are saved
# under a separate name. Not available with 'manuscript' errors
fig3_color_by_ff = False
fig3_font_change = -1 # points, relative to the other plots

# signal purity: detuning needed for a purity R, vs. pulse time
purity_EF = 15 # kHz
purity_C = 2 # dimensionless contact, C/(N kF)
purity_R = np.arange(1, 21) # one line for each
purity_R_solid = 10 # drawn solid, and the others dotted
purity_trf = [1, 1000] # us, range of pulse times
purity_omegaa = 2000 # kHz, upper dashed line

# square and Blackman pulses and their spectra. See pulse_spectra.md
pulse_length = 10 # us, full length of both pulses
pulse_FT_normalized = True # divide each spectrum by its peak. False: both for the same peak amplitude, in us^2
pulse_FT_log = True # log scale for the spectra, to show the sidelobes
pulse_nu_max = 600 # kHz, range of the spectra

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
ac_colors = [okabe_ito['orange'], okabe_ito['black']] # a+c loss
img_colors = [okabe_ito['blue'], okabe_ito['orange']] # imaging saturation
ls_color = '#7F7F7F' # scaled dimer spectrum
ls_gauss_color = okabe_ito['orange'] # Gaussian fit to it
ls_FD_color = okabe_ito['blue'] # Fermi-Dirac lineshape without the convolution
pulse_colors = [okabe_ito['blue'], okabe_ito['vermillion']] # square, Blackman
fig2_colors = [okabe_ito['blue'], '#C1272D', '#8D6E63'] # 640 us, 10 us, other pulses
fig3_colors = [okabe_ito['vermillion'], okabe_ito['green']] # contact, spectral weight
fig3_ff_colors = [okabe_ito['sky blue'], okabe_ito['black'], okabe_ito['orange']] # from lowest to highest ff
# saturation curves are colored by temperature, with the same scale in both plots. The
# palest 15% of inferno is cut off, since it is hard to see on white
sat_cmap = LinearSegmentedColormap.from_list('inferno_cut', plt.get_cmap('inferno')(np.linspace(0, 0.85, 256)))
sat_norm = Normalize(0.3, 0.65) # T/TF

def make_styles(colors):
	""" edges and error bars in the exact color, with faces blended 60% towards white """
	return [{**sty, 'color':color, 'mec':color, 'mfc':0.4*np.array(to_rgb(color)) + 0.6}
			for sty, color in zip(generate_plt_styles(colors), colors)]

styles = make_styles(colors)
osc_styles = make_styles(osc_colors)
ac_styles = make_styles(ac_colors)
img_styles = make_styles(img_colors)


def gaussian(x, A, x0, sigma):
	return A*np.exp(-(x-x0)**2/(2*sigma**2))

def decaying_sin(t, A, f, phi, tau, C):
	return A*np.exp(-t/tau)*np.sin(2*np.pi*f*t - phi) + C

def saturation(x, A, x0):
	return A*(1-np.exp(-x/x0))

def exp_decay(t, A, tau, C):
	return A*np.exp(-t/tau) + C

def imaging_saturation(x, A, Isat):
	return A/(1+x/Isat)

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


###
### saturation curves and their linear response
###
def plot_saturation(ax, fits, yname, talk=True):
	"""
	Plot transfer vs. rf power for each row of fits, with the saved saturation fit (solid)
	and its low power limit, i.e. the linear response (dashed). Colors show T/TF.
	"""
	sat_colors = [to_hex(sat_cmap(sat_norm(ToTF))) for ToTF in fits['ToTF']]
	for (_, fit), sty, color in zip(fits.iterrows(), make_styles(sat_colors), sat_colors):
		A, x0 = fit['popt']
		e_A, e_x0 = np.sqrt(np.diag(fit['pcov']))
		if talk:
			print(f"  {fit['file']}, T/TF = {fit['ToTF']:.3f}: A = {A:.3f} +/- {e_A:.3f}, x0 = {x0:.0f} +/- {e_x0:.0f} kHz^2")
		df = fit['df']
		xx = np.linspace(0, df['OmegaR2'].max(), 500)
		ax.errorbar(df['OmegaR2'], df[yname], yerr=df['em_'+yname], ms=3, **sty)
		ax.plot(xx, saturation(xx, A, x0), '-', color=color)
		ax.plot(xx, A/x0*xx, '--', color=color)

def add_T_colorbar(fig, **kwargs):
	fig.colorbar(ScalarMappable(sat_norm, sat_cmap), label='$T/T_F$', **kwargs)

sat_xlabel = r'$\Omega_{23}^2/(2\pi)^2$ [kHz$^2$]'

# dimer. Transfer is half of the fractional state 2 (c5) loss, as for alpha_d,2 above
fits = pd.DataFrame(pd.read_pickle(os.path.join(sat_path, 'dimer_saturation_curves.pkl')))
fits = fits[fits['file'].isin(dimer_sat_files)].sort_values('ToTF')
fits = fits.assign(popt=fits['popt_b'], pcov=fits['pcov_b'])
print('\nDimer saturation curves')
fig_dimer_sat, ax = plt.subplots(figsize=(fig_width, 6/10*fig_width))
plot_saturation(ax, fits, 'c5_transfer')
add_T_colorbar(fig_dimer_sat, ax=ax)
ax.set(xlabel=sat_xlabel, ylabel=yaxis_labels['transfer'], ylim=[-0.01, 0.25],
	   xlim=[-300, 14000])
save_fig(fig_dimer_sat, 'dimer_saturation_curves')

# HFT
fits = pd.DataFrame(pd.read_pickle(os.path.join(sat_path, '100kHz_saturation_curves.pkl'))
					+ pd.read_pickle(os.path.join(sat_path, 'various_ToTF_saturation_curves.pkl')))
fits = fits[fits['detuning'] == HFT_sat_detuning].sort_values('ToTF')
print(f'\nHFT saturation curves at {HFT_sat_detuning} kHz detuning')
fig_HFT_sat, ax = plt.subplots(figsize=(fig_width, 6/10*fig_width))
HFT_ylabel = r'HFT transfer $\alpha_{\mathrm{HFT}}$'
plot_saturation(ax, fits, 'transfer')
add_T_colorbar(fig_HFT_sat, ax=ax)
ax.set(xlabel=sat_xlabel, ylabel=HFT_ylabel, ylim=[-0.02, 0.9],
	   xlim=[-50, 2500])
save_fig(fig_HFT_sat, 'HFT_saturation_curves')

# alternate version: zoom-in as an inset. The y axis is extended below 0 to make room for it
fig_HFT_inset, ax = plt.subplots(figsize=(1.2*fig_width, 0.8*fig_width))
plot_saturation(ax, fits, 'transfer', talk=False)
add_T_colorbar(fig_HFT_inset, ax=ax, pad=0.02)
ax.set(xlabel=sat_xlabel, ylabel=HFT_ylabel, xlim=[-50, 2500], ylim=[0, 0.9])
ax.set_yticks(np.arange(0, 0.9, 0.2))
# ax.axhline(0, color='black', linestyle='-', linewidth=0.5, zorder=1)
zoom_ax = ax.inset_axes([0.52, 0.08, 0.4, 0.25])
zoom_ax.yaxis.tick_right() # keeps the tick labels clear of the connecting lines
zoom_ax.yaxis.set_ticks_position('both')
zoom_ax.tick_params(labelleft=False, labelright=True)
plot_saturation(zoom_ax, fits, 'transfer', talk=False)
zoom_ax.set(xlim=HFT_zoom_xlim, ylim=HFT_zoom_ylim, yticks=np.arange(0, 0.25,0.1))
# mark_zoom(fig_HFT_inset, ax, zoom_ax, 'right')
save_fig(fig_HFT_inset, 'HFT_saturation_curves_inset')


###
### a+c p-wave inelastic spin loss
###
# initial state is a+c, so c9 counts a and c5 counts c. Colors show T/TF, markers the state
ac_labels = {'c9':r'$|1\rangle$', 'c5':r'$|3\rangle$'}
ac_markers = {'c9':'s', 'c5':'o'}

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
save_fig(fig_ac, 'ac_pwave_loss')


###
### imaging saturation
###
df = pd.read_csv(os.path.join(img_path, img_file))
df = df[~df['cycle'].isin(img_exclude_cycles)]
# this run was eigencleaned, so roi.ref_mean already has the dark image subtracted
df['light'] = df['roi.ref_mean']

def fit_imaging(name, min_counts):
	fit_df = df[(df['light'] > min_counts) & df[name].notna()] # some cloud fits failed
	popt, pcov = curve_fit(imaging_saturation, fit_df['light'], fit_df[name], p0=[fit_df[name].max(), 5000])
	return popt, np.sqrt(np.diag(pcov))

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
save_fig(fig_img, 'imaging_saturation')


###
### dimer spectrum in scaled units, fit to a Fermi-Dirac lineshape
###
def FD_spectrum(x, ToTF, FD_type=ls_FD_type):
	"""
	Spectrum of a trapped 3D Fermi gas vs. detuning x in EF from the dimer resonance, not
	normalized. See ls_FD_type for the two definitions. Interpolated between the tabulated T/TF.
	"""
	i = np.clip(np.searchsorted(TTFs, ToTF), 1, len(TTFs)-1)
	w = (ToTF - TTFs[i-1])/(TTFs[i] - TTFs[i-1])
	E = np.clip(-x, 0, None)
	if FD_type == 'original':
		q = np.sqrt(E)
		P = lambda dist: dist(q)
	elif FD_type == 'pair energy':
		# P(E) is proportional to P(q)/q. P(q)/q^2 is interpolated since it is flat at small q,
		# where interpolating P(q) itself would give a false step at threshold
		q = np.sqrt(E/2)
		P = lambda dist: q*np.interp(q, dist.x[1:], dist.y[1:]/dist.x[1:]**2)
	else:
		raise ValueError("ls_FD_type must be 'original' or 'pair energy'")
	return (1-w)*P(distRAv[i-1]) + w*P(distRAv[i])

def MB_spectrum(x, ToTF):
	"""
	High temperature limit of the 'pair energy' FD_spectrum, for a Maxwell-Boltzmann gas. Same
	as lsMB_fixedEb in acdimer_lineshape_fit_working.py, with its width set to the temperature.
	"""
	E = np.clip(-x, 0, None)
	return np.sqrt(E)*np.exp(-E/ToTF)

def convolved_lineshape(ToTF, sigma, spectrum=FD_spectrum, xmax=8, dx=0.005):
	"""
	Area-normalized convolution of a spectrum with a Gaussian, as a function of x in EF.
	sigma = 0 gives the spectrum alone.
	"""
	n = int(round(xmax/dx))
	x = np.arange(-n, n+1)*dx
	conv = spectrum(x, ToTF)
	conv = conv/(conv.sum()*dx)
	if sigma > 0:
		gauss = gaussian(x, 1, 0, sigma)
		conv = np.convolve(conv, gauss/(gauss.sum()*dx), 'same')*dx
	return lambda xs: np.interp(xs, x, conv)

def fit_lineshape(x, y, yerr, sigma, spectrum=FD_spectrum):
	""" fit amplitude and center for a fixed Gaussian width. Returns the function, popt, perr, chi2 """
	lineshape = convolved_lineshape(ls_ToTF, sigma, spectrum)
	func = lambda x, A, x0: A*lineshape(x-x0)
	best = None
	# narrow lineshapes have local minima in x0, so scan guesses around the highest point
	for x0 in x[np.argmax(y)] + np.arange(-0.5, 1.51, 0.25):
		popt, pcov = curve_fit(func, x, y, sigma=yerr, p0=[y.max(), x0])
		chi2 = np.sum(((y - func(x, *popt))/yerr)**2)
		if best is None or chi2 < best[3]:
			best = func, popt, np.sqrt(np.diag(pcov)), chi2
	return best

# Rabi frequency in rad/s
cal = pd.read_csv(os.path.join(root, 'data', 'VVAtoVpp_square_43p2MHz.txt'), sep='\t', skiprows=1,
				  names=['VVA', 'Vpp'])
ls_OmegaR = 2*np.pi*1e3*ls_RabiperVpp*np.interp(ls_VVA, cal['VVA'], cal['Vpp'])

# transfer is half of the fractional state 2 (c5) loss, as for alpha_d,2 above. Scaled transfer
# is EF*alpha/(hbar*pi*OmegaR^2*trf), as in GammaTilde in HFT_dimer_bg_analysis.py. Plotted x 10^3
data = load_loss('dimer_sample_spec', spec_file, 'freq', lambda x: outside(x, spec_resonance),
				 pool_all=spec_pooled_errors)
to_scaled = 1e3 * alpha_scale['c5'] * 2*ls_EF*1e3/(ls_OmegaR**2*ls_trf)
x = (data['freq'].to_numpy() - ls_res_freq)*1e3/ls_EF
y = data['loss_c5'].to_numpy()*to_scaled
yerr = data['em_loss_c5'].to_numpy()*to_scaled

scaled_lineshape, popt, perr, chi2 = fit_lineshape(x, y, yerr, ls_sigma)
residuals = y - scaled_lineshape(x, *popt)
print(f'OmegaR/2pi = {ls_OmegaR/(2*np.pi*1e3):.2f} kHz')
print_fit('Scaled dimer spectrum', ['A [1e-3 EF]', 'x0 [EF]'], popt, perr, chi2, len(x)-len(popt))
print(f'  x0 = {popt[1]*ls_EF/1e3:.4f} +/- {perr[1]*ls_EF/1e3:.4f} MHz')
# dimer spectral weight as a fraction of 1. The 2 is there because the scaled transfer of the
# full spectrum integrates to 1/2. A is the area of the lineshape, in units of 1e-3 EF
print(f'  Id = 2A = {2e-3*popt[0]:.4f} +/- {2e-3*perr[0]:.4f} (fit error only)')

# high temperature lineshape for comparison (printed, not plotted), with the same T/TF and Gaussian width
_, popt_MB, perr_MB, chi2_MB = fit_lineshape(x, y, yerr, ls_sigma, MB_spectrum)
print_fit('Maxwell-Boltzmann', ['A [1e-3 EF]', 'x0 [EF]'], popt_MB, perr_MB, chi2_MB, len(x)-len(popt_MB))
print(f'  x0 = {popt_MB[1]*ls_EF/1e3:.4f} +/- {perr_MB[1]*ls_EF/1e3:.4f} MHz')

# generic Gaussian for comparison, with a free width. To use it, uncomment this and its line in the plot
#popt_g, pcov_g = curve_fit(gaussian, x, y, sigma=yerr, p0=[y.max(), x[np.argmax(y)], 0.5])
#print_fit('Gaussian', ['A [1e-3]', 'x0 [EF]', 'sigma [EF]'], popt_g, np.sqrt(np.diag(pcov_g)),
#		  np.sum(((y - gaussian(x, *popt_g))/yerr)**2), len(x)-len(popt_g))

ls_style = make_styles([ls_color])[0]
fig_ls, ax = plt.subplots(figsize=(fig_width, 8/10*fig_width))
xx = np.linspace(x.min()-0.3, x.max()+0.3, 500)
ax.errorbar(x, y, yerr=yerr, ms=4, **ls_style)
# same area and threshold as the fit, but without the convolution
ax.plot(xx, popt[0]*convolved_lineshape(ls_ToTF, 0)(xx-popt[1]), '-.', color=ls_FD_color, zorder=4, label='FD')
#ax.plot(xx, gaussian(xx, *popt_g), '--', color=ls_gauss_color, zorder=5, label='Gaussian')
ax.plot(xx, scaled_lineshape(xx, *popt), '-', color='black', zorder=6, label='FD conv.')
ax.axhline(0, color='gray', linestyle='--', linewidth=0.5, zorder=0)
ax.set(xlabel=r'Detuning from 12-resonance $\tilde{\omega}$ [$E_F$]',
	   ylabel=r'Scaled transfer $\widetilde{\Gamma} \times 10^3$', xlim=[xx[0], xx[-1]], ylim=[-5, 16])
ax.tick_params(axis='x', which='both', top=False) # the top axis has its own ticks
ax_MHz = ax.secondary_xaxis('top', functions=(lambda x: x*ls_EF/1e3, lambda x: x*1e3/ls_EF))
ax_MHz.set_xlabel(r'Detuning $\omega$ [MHz]')
ax_MHz.set_xticks(np.arange(-4.02, -3.95, 0.02))

ax_res = ax.inset_axes([0.1, 0.6, 0.3, 0.27])
ax_res.errorbar(x, residuals, yerr=yerr, **{**ls_style, 'ms':2, 'elinewidth':0.5, 'capsize':0, 'mew':0.5})
ax_res.axhline(0, color='black', linestyle='-', linewidth=0.5)
ax_res.tick_params(labelsize=font_size-2)
ax_res.set_title('Residuals', fontsize=font_size-1, pad=3)
ax.legend(frameon=False, loc='upper right')
save_fig(fig_ls, 'dimer_scaled_spectrum')

# chi^2 vs. the Gaussian width in the convolution, refitting amplitude and center each time
# print('Lineshape fit vs. Gaussian width')
# chi2s = []
# for sigma in ls_sigma_scan:
# 	_, popt, perr, chi2 = fit_lineshape(x, y, yerr, sigma)
# 	chi2s.append(chi2/(len(x)-len(popt)))
# 	print(f'  sigma = {sigma:.1f} EF: reduced chi2 = {chi2s[-1]:.2f}, x0 = {popt[1]:.2f} +/- {perr[1]:.2f} EF')
# fig_ls_chi2, ax = plt.subplots(figsize=(fig_width, 6/10*fig_width))
# ax.plot(ls_sigma_scan, chi2s, ms=5, **ls_style)
# ax.set(xlabel=r'Gaussian width $\sigma$ [$E_F$]', ylabel=r'Reduced $\chi^2$')
# save_fig(fig_ls_chi2, 'dimer_scaled_spectrum_chi2')

# lineshape by itself, without the convolution, for both definitions
# FD_labels = {'original':'Original', 'pair energy':'Corrected'}
# fig_FD, ax = plt.subplots(figsize=(fig_width, 6/10*fig_width))
# xx = np.linspace(-3, 0.5, 3501)
# for FD_type, ls, color in zip(['original', 'pair energy'], ['-', '--'], ['black', ls_FD_color]):
# 	yy = FD_spectrum(xx, ls_ToTF, FD_type)
# 	yy = yy/np.trapezoid(yy, xx)
# 	print(f'FD lineshape, {FD_type}: peak at {xx[np.argmax(yy)]:.2f} EF, mean {np.trapezoid(xx*yy, xx):.2f} EF')
# 	ax.plot(xx, yy, ls, color=color, label=FD_labels[FD_type])
# ax.set(xlabel=r'Detuning from threshold $\tilde{\omega} - \tilde{\omega}_0$ [$E_F$]',
# 	   ylabel='FD lineshape [$1/E_F$]', xlim=[xx[0], xx[-1]], ylim=[0, None])
# ax.legend(frameon=False, loc='upper left')
# save_fig(fig_FD, 'dimer_FD_lineshape')

###
### dimer spectra for two pulse lengths and spectral weight vs. pulse time
###
# From panels (b) and (c) of the manuscript Fig. 2, with the same saved data, which is already
# corrected for saturation. The 10 us fit is the saved one, and the 640 us data is refitted
sty_640, sty_10, sty_Id = make_styles(fig2_colors)
sty_10 = {**sty_10, 'marker':'s'}
fig_Id, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(2*fig_width, 7/10*fig_width),
									width_ratios=[1, 2])

def load_fig2_spectrum(file, bins):
	""" binned spectrum and saved fit in MHz and 1e-3 scaled transfer, with the fit offset subtracted """
	df = pd.read_csv(os.path.join(fig2_path, file)).sort_values('detuning')
	fit = pd.read_csv(os.path.join(fig2_path, 'fit_'+file))
	x, y, yerr = bin_data(df['detuning'], 1e3*df['c5_scaledtransfer'], 1e3*df['em_c5_scaledtransfer'], bins)
	offset = 1e3*fit['ys'].min()
	return x, y - offset, yerr, fit['xs']/1e6, 1e3*fit['ys'] - offset

# (a) spectra
x_640, y_640, yerr_640, _, _ = load_fig2_spectrum('2024-07-17_J_e.dat_sat_corr.csv',
	[-4.05, -4.03, -4.02, -4.01, -4.005, -4, -3.995, -3.990, -3.985, -3.98, -3.97, -3.96, -3.94])
x_10, y_10, yerr_10, xx_10, yy_10 = load_fig2_spectrum('2024-09-27_B_e.dat_sat_corr.csv',
	[-4.25, -4.15, -4.1, -4.05, -4.025, -4, -3.975, -3.95, -3.9, -3.85, -3.8, -3.75, -3.7])

# the 640 us fit uses the same lineshape as the scaled spectrum above, not the one saved for the
# manuscript, which is from the 'original' ls_FD_type with a width of 0.4 EF
fig2_conv = convolved_lineshape(ls_ToTF, ls_sigma)
fig2_lineshape = lambda x, A, x0: A*fig2_conv((x-x0)/fig2_EF[640])
popt, pcov = curve_fit(fig2_lineshape, x_640, y_640, sigma=yerr_640, p0=[10, -3.985])
print()
print_fit('640 us spectrum', ['A [1e-3 EF]', 'x0 [MHz]'], popt, np.sqrt(np.diag(pcov)),
		  np.sum(((y_640 - fig2_lineshape(x_640, *popt))/yerr_640)**2), len(x_640)-len(popt))
print(f'  x0 = {popt[1]:.4f} +/- {np.sqrt(pcov[1, 1]):.4f} MHz')
xx_640 = np.linspace(-4.3, -3.7, 1000)
yy_640 = fig2_lineshape(xx_640, *popt)

ax_a.errorbar(x_640, y_640, yerr=yerr_640, ms=4, **sty_640)
ax_a.plot(xx_640, yy_640, '-', color=fig2_colors[0])
ax_a.errorbar(x_10, y_10, yerr=yerr_10, ms=4, **sty_10)
ax_a.plot(xx_10, yy_10, '-', color=fig2_colors[1])
ax_a.set(xlabel=r'$\omega$ [MHz]', ylabel=r'$\widetilde{\Gamma} \times 10^3$', xlim=[-4.15, -3.85],
		 xticks=[-4.1, -4.0, -3.9], yticks=[0, 2, 4, 6, 8])
# the manuscript has << for the 640 us pulse, but tau_F is only 12 us
ax_a.text(0.25, 0.8, r'$t_\mathrm{rf} \gg \tau_F$', color=fig2_colors[0], transform=ax_a.transAxes, fontsize=fig2_text_size)
ax_a.text(0.05, 0.21, r'$t_\mathrm{rf} \approx \tau_F$', color=fig2_colors[1], transform=ax_a.transAxes, fontsize=fig2_text_size)

# (b) spectral weight in 1e-2 vs. tau_F/t_rf. For the two spectra it is from the peak of the
# fit, Id = 2 Gamma/(t_rf EF), with the relative errors used in the manuscript
def spectrum_Id(peak, trf, rel_err):
	EF = fig2_EF[trf]
	Id = 1e2 * 2*1e-3*peak/(trf*EF)
	return 1/(2*np.pi*EF*trf), Id, rel_err*Id

Id_640 = spectrum_Id(yy_640.max(), 640, 0.06)
Id_10 = spectrum_Id(yy_10.max(), 10, 0.08)

df = pd.read_csv(os.path.join(fig2_path, 'veryshort_df.csv'))
df = df[df['time'] > 0.0031] # in ms. The 3 us points are not used, as in the manuscript
# average runs with the same pulse length
Id_df = df.groupby('time').agg(x=('scaledtime', lambda s: 1/s.iloc[0]), Id=('Id', lambda s: 1e2*s.mean()),
							   em_Id=('em_Id', lambda s: 1e2*np.sqrt((s**2).sum())/len(s)))

# mean of the shortest pulses, where Id no longer depends on pulse length
all_Id = np.array([*Id_df[['x', 'Id', 'em_Id']].to_numpy(), Id_640, Id_10])
shortest = all_Id[np.argsort(all_Id[:, 0])][-fig2_n_avg:]
mean_Id, em_Id = shortest[:, 1].mean(), np.sqrt((shortest[:, 2]**2).sum())/fig2_n_avg
print(f'\nSpectral weight: Id = {mean_Id:.2f} +/- {em_Id:.2f} [1e-2], for tau_F/t_rf >= {shortest[0, 0]:.2f}')

# # Expected dependence on x = tau_F/trf, as in time_scaling_estimate.py but with the corrected
# lineshape: the peak of the 640 us lineshape convolved with the sinc^2 spectrum of the pulse,
# relative to a very short pulse. Id is the value for short pulses. The shift x0 along x is
# empirical, and the curve is zero below it
E = np.linspace(-8, 8, 3201) # EF
centers = np.linspace(-1.5, 0.5, 201)
shape_x = np.geomspace(0.01, 5, 101)
shape_y = [np.trapezoid(fig2_conv(E)*np.sinc((centers[:, None]-E)/(2*np.pi*x))**2, E).max() for x in shape_x]
def Id_vs_time(x, Id, x0=0):
	return Id*np.interp(x - x0, [0, *shape_x], [0, *shape_y])

# fit only the other pulses, without the 640 us and 10 us points from the spectra in (a)
popt_Id, pcov_Id = curve_fit(Id_vs_time, Id_df['x'], Id_df['Id'], sigma=Id_df['em_Id'], p0=[2, 0.1], absolute_sigma=True)
print_fit('Id vs. pulse time', ['Id [1e-2]', 'x0'], popt_Id, np.sqrt(np.diag(pcov_Id)),
		  np.sum(((Id_df['Id'] - Id_vs_time(Id_df['x'], *popt_Id))/Id_df['em_Id'])**2), len(Id_df)-len(popt_Id))

x_max = all_Id[:, 0].max()
ax_b.fill_between([0, x_max], mean_Id - em_Id, mean_Id + em_Id, color=fig2_colors[2], alpha=0.3, lw=0, zorder=0)
ax_b.plot([0, x_max], [mean_Id, mean_Id], '--', color=fig2_colors[2], zorder=1)
xx = np.linspace(0, 2.1, 1000)
# the same curve scaled to mean_Id instead of fitted, to show the expected rise qualitatively
ax_b.plot(xx, Id_vs_time(xx, mean_Id), '-', color=fig2_colors[0], zorder=1, label='Expected dependence')
xx = np.linspace(popt_Id[1], 2.1, 1000) # the fit is only drawn above the shift x0
ax_b.plot(xx, Id_vs_time(xx, *popt_Id), '-', color=fig2_colors[2], zorder=1, label='Free fit with shift')
# arrow from 0 to x0, where the two curves start, so its length is the shift
ax_b.annotate('', xy=(popt_Id[1], 0), xytext=(0, 0), zorder=2,
			  arrowprops=dict(arrowstyle='->', color='black', lw=0.8, mutation_scale=7, shrinkA=0, shrinkB=0))
ax_b.errorbar(Id_df['x'], Id_df['Id'], yerr=Id_df['em_Id'], ms=5, **sty_Id)
for (x, y, yerr), sty in zip([Id_640, Id_10], [sty_640, sty_10]):
	ax_b.errorbar([x], [y], yerr=[yerr], ms=5, **sty)
ax_b.text(0.04, mean_Id + em_Id + 0.05, r'$I_d$', color=fig2_colors[2], fontsize=fig2_text_size)
ax_b.set(xlabel=r'$\tau_F/t_\mathrm{rf}$', ylabel=r'$4\alpha/\Omega_{23}^2 t_\mathrm{rf}^2 \times 10^2$',
		 xlim=[-0.1, 2.1], ylim=[-0.1, 2.5], xticks=[0, 0.5, 1, 1.5, 2])
ax_b.legend(frameon=False, loc='lower right', fontsize=fig2_text_size-1)
for ax, label in zip([ax_a, ax_b], ['(a)', '(b)']):
	ax.text(0, 1.03, label, transform=ax.transAxes, ha='left', va='bottom', fontsize=fig2_text_size)
save_fig(fig_Id, 'dimer_spectral_weight')

###
### contact vs. temperature and dimer spectral weight vs. contact
###
# From the manuscript Fig. 3, with the same saved results. Each row is one run, with errors from
# the scatter of its shots (and for C, from the errors in bg and EF)
B_field = 202.14 # G
a13 = 167.6*(1 - 7.2/(B_field - 224.2)) # a0, ac scattering length

runs = pd.read_csv(os.path.join(fig3_path, '4shot_results_testing.csv')).sort_values('ToTF', ignore_index=True)
runs['ToTF_original'] = runs['ToTF']
if fig3_thermometry == 'reanalyzed':
	meta = pd.read_excel(os.path.join(data_path, fig3_metadata_file)).set_index('filename')
	for run, values in fig3_metadata_fixes.items():
		meta.loc[run, list(values)] = list(values.values())
	meta = meta.loc[runs['Run'].str.replace('.dat', '', regex=False)].reset_index() # in the order of runs
	# mean and errors as in HFT_dimer_bg_analysis.py, with 68% of half the change over the run
	runs['ToTF'] = (meta['ToTF_i'] + meta['ToTF_f'])/2
	runs['e_ToTF'] = np.hypot((meta['ToTF_i_sem'] + meta['ToTF_f_sem'])/2, 0.68*(meta['ToTF_f'] - meta['ToTF_i'])/2)
	EF_ratio = (meta['EF_i'] + meta['EF_f'])/2/1e3/runs['EF'] # kHz to MHz
	runs['EF'] *= EF_ratio
	runs['kF'] *= np.sqrt(EF_ratio)
	# C goes as EF*EF^(-3/2). The final state correction and SW_c5 do not depend on EF. The ac loss
	# correction in C is kept, since its calibration is in terms of the original T/TF
	runs[['C', 'e_C']] = runs[['C', 'e_C']].div(np.sqrt(EF_ratio), axis=0)
	runs = runs.sort_values('ToTF', ignore_index=True)
elif fig3_thermometry != 'original':
	raise ValueError("fig3_thermometry must be 'original' or 'reanalyzed'")
fig3_suffix = '_reanalyzed' if fig3_thermometry == 'reanalyzed' else ''
if fig3_color_by_ff:
	if fig3_errors == 'manuscript':
		raise ValueError("fig3_color_by_ff does not work with fig3_errors = 'manuscript'")
	fig3_suffix += '_ff'
runs['a13kF'] = runs['kF']*a13*a0
# the 2 makes Id a fraction of 1, as in the spectral weight above
runs['y'] = 2*runs['SW_c5']/runs['a13kF']
runs['e_y'] = 2*runs['e_SW_c5'].abs()/runs['a13kF']

# bin of each run, in temperature and in contact
if fig3_bins == 'manuscript':
	bins_ToTF, bins_C = [np.digitize(runs[x], np.histogram_bin_edges(runs[x], fig3_nbins)[1:-1])
						 for x in ['ToTF', 'C']]
	if fig3_weight_bins == 'ToTF':
		if fig3_errors == 'manuscript':
			raise ValueError("fig3_weight_bins = 'ToTF' does not work with fig3_errors = 'manuscript'")
		bins_C = bins_ToTF
	elif fig3_weight_bins != 'contact':
		raise ValueError("fig3_weight_bins must be 'contact' or 'ToTF'")
elif fig3_bins == 'ToTF groups':
	# complete linkage merges the closest runs first, and limits the full range of T/TF in a group
	bins_ToTF = bins_C = fcluster(linkage(runs[['ToTF']], 'complete'), fig3_bin_width, 'distance')
else:
	raise ValueError("fig3_bins must be 'manuscript' or 'ToTF groups'")

def excess_scatter(y, e_y, terms):
	"""
	Paule-Mandel method, for a fit and with a relative scatter: the fractional run-to-run scatter about
	a linear combination of terms (one per column) that has to be added in quadrature to e_y to get a
	reduced chi^2 of 1. Returns it, the fit, and the reduced chi^2 without it
	"""
	y, e_y = np.asarray(y), np.asarray(e_y)
	def fit(s):
		yfit = y
		for _ in range(50): # the errors depend weakly on the fit
			err = np.hypot(e_y, s*yfit)
			coeffs = np.linalg.lstsq(terms/err[:, None], y/err, rcond=None)[0]
			yfit = terms @ coeffs
		return yfit, (((y - yfit)/err)**2).sum()/(len(y) - terms.shape[1])
	s = brentq(lambda s: fit(s)[1] - 1, 0, 2) if fit(0)[1] > 1 else 0
	return s, fit(s)[0], fit(0)[1]

def pooled_SD(y, bins):
	"""
	Relative standard deviation in a bin, pooled over the bins with more than one run. Returns it, the
	mean of the bin of each run, and the number of degrees of freedom
	"""
	groups = y.groupby(bins)
	rel_var, dof = groups.var()/groups.mean()**2, groups.size() - 1
	if dof.sum() == 0:
		raise ValueError("fig3_errors = 'pooled SD' needs bins with more than one run")
	return np.sqrt((rel_var*dof).sum()/dof.sum()), groups.transform('mean'), dof.sum()

# total error of each run, including the scatter of both quantities at fixed temperature
ToTF = runs['ToTF'].to_numpy()
trend_terms = {'quadratic':np.vander(ToTF, 3), 'theory':contact_interpolation(ToTF)[:, None]}[fig3_trend]
print(f'\nContact and dimer spectral weight, with {fig3_thermometry} thermometry and {fig3_errors} errors')
for name in ['C', 'y']:
	if fig3_errors == 'Paule-Mandel':
		scatter, fit, chi2 = excess_scatter(runs[name], runs['e_'+name], trend_terms)
		runs['e_tot_'+name] = np.hypot(runs['e_'+name], scatter*fit)
		print(f'  {name}: {100*scatter:.1f}% scatter about the {fig3_trend} trend, reduced chi2 without it = {chi2:.1f}, '
			  f'median error of a run {100*(runs["e_"+name]/runs[name]).median():.1f}%')
	elif fig3_errors in ['pooled SD', 'SD']:
		scatter, bin_mean, dof = pooled_SD(runs[name], bins_ToTF)
		runs['e_tot_'+name] = runs['e_pooled_'+name] = scatter*bin_mean
		print(f'  {name}: {100*scatter:.1f}% pooled SD, from {dof} degrees of freedom')
		if fig3_errors == 'SD':
			groups = runs[name].groupby({'C':bins_ToTF, 'y':bins_C}[name]) # the bins it is plotted in
			runs['e_tot_'+name] = groups.transform('std').fillna(runs['e_pooled_'+name])
			print(f'  {name}: SD of each bin ' + ', '.join(f'{100*sd:.1f}%' for sd in (groups.std()/groups.mean()).dropna())
				  + f', and the pooled SD for the {(groups.size() == 1).sum()} bins with a single run')
	elif fig3_errors == 'manuscript':
		runs['e_tot_'+name] = runs['e_'+name]
	else:
		raise ValueError("fig3_errors must be 'Paule-Mandel', 'pooled SD', 'SD' or 'manuscript'")

if fig3_errors != 'manuscript':
	def average_runs(bins, x, e_x, y, e_y):
		""" weighted means of x and y in each bin. T/TF is weighted like C """
		points = []
		for name, e_name in [(x, e_x), (y, e_y)]:
			w = 1/runs['e_tot_C' if name in ['ToTF', 'C'] else e_y]**2
			if fig3_errors == 'SD': # equal weights, since the SD of a few runs can be small by chance
				w[:] = 1
			w = w/w.groupby(bins).transform('sum')
			points += [(w*runs[name]).groupby(bins).sum().to_numpy(),
					   np.sqrt(((w*runs[e_name])**2).groupby(bins).sum()).to_numpy()]
		return points

	# runs averaged into each point: those in a bin, or those in a bin with the same ff
	points_ToTF, points_C = bins_ToTF, bins_C
	if fig3_color_by_ff:
		points_ToTF, points_C = [runs.groupby([bins, 'ff']).ngroup().to_numpy() for bins in [bins_ToTF, bins_C]]
	contact_points = average_runs(points_ToTF, 'ToTF', 'e_ToTF', 'C', 'e_tot_C')
	# the T/TF error of a point is the plain mean of the errors of its runs, as in the manuscript
	contact_points[1] = runs['e_ToTF'].groupby(points_ToTF).mean().to_numpy()
	weight_points = average_runs(points_C, 'C', 'e_tot_C', 'y', 'e_tot_y')
	for name, bins in [('T/TF', points_ToTF), ('C', points_C)]:
		counts = runs.groupby(bins).size().tolist()
		print(f'  {name} plot: {len(counts)} points, with {counts} runs')
else:
	x, y, yerr, xerr = bin_data(runs['ToTF'], runs['C'], runs['e_C'], fig3_nbins, xerr=runs['e_ToTF'])
	contact_points = [x, xerr, y, yerr]
	x, y, yerr, xerr = bin_data(runs['C'], runs['y'], runs['e_y'], fig3_nbins, xerr=runs['e_C'])
	weight_points = [x, xerr, y, yerr]
	points_ToTF = points_C = None # only needed for the colors

# contact. The band is the systematic error of the measured contact, drawn on the theory: HFT
# saturation, Rabi frequency, c9 count calibration, EF (2% from barnu, 1% from imaging, C ~ EF^-1/2),
# and the ac loss correction
sty_C, sty_y = make_styles(fig3_colors)
sty_C, sty_y = {**sty_C, 'marker':'s'}, {**sty_y, 'marker':'o'} # HFT squares, dimer circles
fig3_rc = {key:paper_settings[key] + fig3_font_change for key in
		   ['font.size', 'axes.labelsize', 'xtick.labelsize', 'ytick.labelsize']}
e_sys_C = np.sqrt((runs['e_sat_scale_HFT']/runs['sat_scale_HFT']).mean()**2
				  + (runs['e_OmegaR_HFT_kHz2']/runs['OmegaR_HFT_kHz2']).mean()**2
				  + runs['e_ff'].mean()**2 + (np.hypot(0.02, 0.01)/2)**2)
xx = np.linspace(0.9*runs['ToTF'].min(), 1.1*runs['ToTF'].max(), 100)
yy = contact_interpolation(xx)
def e_ac_loss(ToTF):
	return np.interp(ToTF, [0.26, 0.36, 0.6, 1.1], [0.05, 0.06, 0.08, 0.08])
e_yy = yy*np.hypot(e_sys_C, e_ac_loss(xx))

def plot_points(ax, points, bins, sty, legend_loc):
	""" plot binned points in one color, or in a color for each ff with a legend """
	x, xerr, y, yerr = points
	if not fig3_color_by_ff:
		ax.errorbar(x, y, xerr=xerr, yerr=yerr, ms=4, **sty)
		return
	point_ff = runs['ff'].groupby(bins).first().to_numpy() # the same for all runs in a point
	ff_values = np.unique(runs['ff'])
	if len(ff_values) > len(fig3_ff_colors):
		raise ValueError(f'fig3_ff_colors needs {len(ff_values)} colors')
	for ff, sty_ff in zip(ff_values, make_styles(fig3_ff_colors)):
		i = point_ff == ff
		ax.errorbar(x[i], y[i], xerr=xerr[i], yerr=yerr[i], ms=4, label=f'{ff:.2f}', **{**sty_ff, 'marker':sty['marker']})
	ax.legend(title=r'$\mathit{ff}$', loc=legend_loc, frameon=False, fontsize=fig3_rc['xtick.labelsize'] - 1,
			  title_fontsize=fig3_rc['xtick.labelsize'] - 1, labelspacing=0.2, handletextpad=0.2, borderaxespad=0.2)

contact_label = r'Contact $C/Nk_F$'
with plt.rc_context(fig3_rc):
	fig_contact, ax = plt.subplots(figsize=(fig_width, 5/10*fig_width))
	ax.fill_between(xx, yy - e_yy, yy + e_yy, color=fig3_colors[0], alpha=0.3, lw=0)
	ax.plot(xx, yy, '--', color=fig3_colors[0]) # trap-averaged theory
	# label on the side of the band without points, along the slope of the theory around it
	above = fig3_thermometry == 'reanalyzed'
	x_text, dx = 0.52 if above else 0.42, 0.09
	slope = (contact_interpolation(x_text + dx) - contact_interpolation(x_text - dx))/(2*dx)
	ax.text(x_text, np.interp(x_text, xx, yy + e_yy) + 0.06 if above else np.interp(x_text, xx, yy - e_yy) - 0.06,
			'Trap-averaged pred.', color=fig3_colors[0],
			ha='center', va='bottom' if above else 'top', rotation_mode='anchor', rotation=np.degrees(np.arctan(slope)),
			transform_rotates_text=True)
	plot_points(ax, contact_points, points_ToTF, sty_C, 'lower left')
	ax.set(xlabel=r'Temperature $T/T_F$', ylabel=contact_label, xlim=[0.2, 0.60 if above else 0.85])
save_fig(fig_contact, 'contact_vs_temperature' + fig3_suffix)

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
save_fig(fig_weight, 'dimer_weight_vs_contact' + fig3_suffix + weight_suffix)

###
### signal purity: detuning vs. pulse time
###
def purity_detuning(trf, R):
	""" detuning omega/2pi in kHz for a pulse time in us: omega/EF = 2 pi^2 (tau_F/trf)^2 (R/C)^2 """
	tau_F = 1e3/(2*np.pi*purity_EF) # us, hbar/EF
	return purity_EF*2*np.pi**2*(tau_F/trf)**2*(R/purity_C)**2

fig_purity, ax = plt.subplots(figsize=(fig_width, 6/10*fig_width))
xx = np.geomspace(*purity_trf, 200)
purity_norm = Normalize(purity_R.min(), purity_R.max())
for R in purity_R:
	ax.plot(xx, purity_detuning(xx, R), '-' if R == purity_R_solid else ':', color=sat_cmap(purity_norm(R)))
for y, label in [(purity_EF, '$E_F$'), (purity_omegaa, r'$\omega_a$')]:
	ax.axhline(y, ls='--', color='black', lw=1)
	ax.text(0.98*purity_trf[1], 1.1*y, label, ha='right', va='bottom')
ax.set(xscale='log', yscale='log', xlim=purity_trf, ylim=[1, 1e4],
	   xlabel=r'Pulse time $t_\mathrm{rf}$ [$\mu$s]', ylabel=r'Detuning $\omega$ [kHz]')
fig_purity.colorbar(ScalarMappable(purity_norm, sat_cmap), ax=ax, label='$R$', 
                    #ticks=[1, 4, 7, 10]
					)
save_fig(fig_purity, 'signal_purity')

###
### square and Blackman pulses, and their Fourier transforms
###
def square_FT(nu, T):
	""" Fourier transform of a square pulse with unit amplitude and length T, centered at t = 0 """
	return T*np.sinc(nu*T)

def Blackman_FT(nu, T, a_n=ChipBlackman.__defaults__[0]):
	""" the same for ChipBlackman. Each cosine in the pulse gives two sincs, shifted by +/- n/T """
	return T*sum(a/2*(np.sinc(nu*T - n) + np.sinc(nu*T + n)) for n, a in enumerate(a_n))

fig_pulses, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(2*fig_width, 7/10*fig_width))
tt = np.linspace(-0.2, 1.2, 1401)*pulse_length # us
nu = np.linspace(-pulse_nu_max, pulse_nu_max, 4001) # kHz
for label, ls, color, pulse, FT in [('Square', '-', pulse_colors[0], lambda x: 1.0*((x >= 0) & (x <= 1)), square_FT),
									('Blackman', '--', pulse_colors[1], ChipBlackman, Blackman_FT)]:
	ax_t.plot(tt, pulse(tt/pulse_length), ls, color=color, label=label)
	FT2 = FT(nu/1e3, pulse_length)**2 # us^2, with nu in MHz
	if pulse_FT_normalized:
		FT2 /= FT(0, pulse_length)**2
	ax_f.plot(nu, FT2, ls, color=color)
ax_t.set(xlabel=r'Time $t$ [$\mu$s]', ylabel=r'Amplitude $\Omega(t)/\Omega_0$', xlim=[tt[0], tt[-1]], ylim=[-0.05, 1.35])
ax_t.legend(frameon=False, loc='upper center', ncol=2)
FT_peak = 1 if pulse_FT_normalized else pulse_length**2
ax_f.set(xlabel=r'Frequency $\nu$ [kHz]', xlim=[-pulse_nu_max, pulse_nu_max],
		 ylabel=r'$|F(\nu)|^2/|F(0)|^2$' if pulse_FT_normalized else r'$|F(\nu)|^2$ [$\mu$s$^2$]')
if pulse_FT_log:
	ax_f.set(yscale='log', ylim=[1e-8*FT_peak, 3*FT_peak])
else:
	ax_f.set_ylim(-0.03*FT_peak, 1.08*FT_peak)
for ax, label in zip([ax_t, ax_f], ['(a)', '(b)']):
	ax.text(0, 1.03, label, transform=ax.transAxes, ha='left', va='bottom')
save_fig(fig_pulses, 'pulse_spectra' + ('' if pulse_FT_normalized else '_unnormalized'))

plt.show()
