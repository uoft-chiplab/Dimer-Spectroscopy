# -*- coding: utf-8 -*-
"""
Paths, plot style and functions shared by the thesis plot scripts in this folder. Import this before
anything else from the repo, since it sets up the paths. It does not make any plots.
"""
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
from library import generate_plt_styles, paper_settings, a0, hbar, h, mK
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, LinearSegmentedColormap, Normalize

### settings used by several plots
# The loss runs have no VVA=0 shots, so bg shots are selected from the scanned variable.
# Frequencies in MHz, times in ms.

# dimer sample spectrum, also used for the scaled spectrum
spec_file = '2024-07-17_J_e.dat'
spec_resonance = [43.214, 43.249] # shots outside of this range are bg
# use the pooled scatter for every point, since most have 3-4 shots
spec_pooled_errors = True

# x points (or bins) with fewer shots than this use the pooled scatter to get their sem
min_shots_for_sem = 3

# As in HFT_dimer_bg_analysis.py, dimer transfer alpha is the fractional loss, with
# state 2 (c5) halved since two state 2 atoms are lost per dimer. No saturation scaling.
alpha_scale = {'c9':1, 'c5':1/2}

# Detuning where the HFT rolls over from -3/2 to -5/2, in the zero-range limit: hbar omega_a = hbar^2/(m a13^2)
a13_m = 167.6*(1 - 7.2/(202.14 - 224.2))*a0 # m, 13 scattering length at 202.14 G, as in thesis_contact.py
nu_a = hbar**2/(mK*a13_m**2)/h/1e3 # kHz, omega_a/2pi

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
# saturation curves are colored by temperature, with the same scale in both plots. The
# palest 15% of inferno is cut off, since it is hard to see on white
sat_cmap = LinearSegmentedColormap.from_list('inferno_cut', plt.get_cmap('inferno')(np.linspace(0, 0.85, 256)))
sat_norm = Normalize(0.3, 0.65) # T/TF

def make_styles(colors):
	""" edges and error bars in the exact color, with faces blended 60% towards white """
	return [{**sty, 'color':color, 'mec':color, 'mfc':0.4*np.array(to_rgb(color)) + 0.6}
			for sty, color in zip(generate_plt_styles(colors), colors)]

def gaussian(x, A, x0, sigma):
	return A*np.exp(-(x-x0)**2/(2*sigma**2))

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

def save_fig(fig, name, Save):
	""" tight layout, and save as a pdf in figures/ if Save is True """
	fig.tight_layout()
	if Save:
		os.makedirs(fig_path, exist_ok=True)
		fig.savefig(os.path.join(fig_path, name + '.pdf'))
