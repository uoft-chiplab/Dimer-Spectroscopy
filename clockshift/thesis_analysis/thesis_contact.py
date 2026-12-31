# -*- coding: utf-8 -*-
"""
Contact and dimer spectral weight of the runs in the manuscript Fig. 3, with their errors and bins. Shared by
contact_vs_temperature.py and dimer_weight_vs_contact.py, so that both use the same settings. It does not
make any plots. See contact_dimer_weight_errors.md
"""
from thesis_common import data_path, fig3_path, okabe_ito, make_styles
from Figures.plot_settings import bin_data
from Summary.General.contact_interpolation import contact_interpolation # trap-averaged contact vs. T/TF
from library import a0, paper_settings
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import brentq
import os
import numpy as np
import pandas as pd

### settings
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

fig3_colors = [okabe_ito['vermillion'], okabe_ito['green']] # contact, spectral weight
fig3_ff_colors = [okabe_ito['sky blue'], okabe_ito['black'], okabe_ito['orange']] # from lowest to highest ff

### analysis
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

# Systematic error of the measured contact, for the bands in the plots: HFT
# saturation, Rabi frequency, c9 count calibration, EF (2% from barnu, 1% from imaging, C ~ EF^-1/2),
# and the ac loss correction
sty_C, sty_y = make_styles(fig3_colors)
sty_C, sty_y = {**sty_C, 'marker':'s'}, {**sty_y, 'marker':'o'} # HFT squares, dimer circles
fig3_rc = {key:paper_settings[key] + fig3_font_change for key in
		   ['font.size', 'axes.labelsize', 'xtick.labelsize', 'ytick.labelsize']}
e_sys_C = np.sqrt((runs['e_sat_scale_HFT']/runs['sat_scale_HFT']).mean()**2
				  + (runs['e_OmegaR_HFT_kHz2']/runs['OmegaR_HFT_kHz2']).mean()**2
				  + runs['e_ff'].mean()**2 + (np.hypot(0.02, 0.01)/2)**2)
def e_ac_loss(ToTF):
	return np.interp(ToTF, [0.26, 0.36, 0.6, 1.1], [0.05, 0.06, 0.08, 0.08])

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
