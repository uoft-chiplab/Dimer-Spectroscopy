# -*- coding: utf-8 -*-
"""
Created on Fri Nov  8 19:04:10 2024

@author: Chip Lab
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
	
data_path = os.path.join(proj_path, 'manuscript_data')

from data_class import Data
from scipy.optimize import curve_fit
from library import generate_plt_styles, paper_settings
import numpy as np
import matplotlib.pyplot as plt
from clockshift.MonteCarloSpectraIntegration import MonteCarlo_estimate_std_from_function

def expdecay(t, A, tau, C):
	return A*np.exp(-t/tau)+C


def expdecayfixed(t, A, tau):
	return A*np.exp(-t/tau)+0.5

def decay_from_one(t, tau):
	return np.exp(-t/np.abs(tau))

Save = True

# create file names
filenames = ['2024-11-21_H_e.dat',
			 '2025-03-04_U_e.dat',
			 '2026-12-23_E_e.csv']

linestyles = [':','--', '-']

ffs = [1.2, 0.88, 1.02]

# ToTFs = [0.58, 0.32, 0.37]
# e_ToTFs = [0.02, 0.01, 0.01]

# These ToTFs were reanalyzed in 2026 Dec by KX using MW's fixes to the unitary analysis code.
ToTFs = [0.50, 0.28, 0.37]
e_ToTFs = [0.02, 0.01, 0.01]

# plotting
# colors = [
# 	# '#1b9e77','#d95f02',
# 		  '#7570b3','#e7298a','#66a61e']
colors = ["#E69F00", "#56B4E9", "#009E73", "#F0E442",
             "#0072B2", "#D55E00", "#CC79A7", "#000000"] #Okabe-Ito

styles = generate_plt_styles(colors, ts=0.6)
styles = [styles[1], styles[0], styles[2]]
colors = [colors[1], colors[0], colors[2]]

### plot settings
plt.rcdefaults()
plt.rcParams.update(paper_settings) # from library.py
font_size = paper_settings['legend.fontsize']
fig_width = 3.4 # One-column PRL figure size in inches
subplotlabel_font = 10

fig, axes = plt.subplots(1,1, figsize=(fig_width, 7/10*fig_width))
# axs = axes.flatten()
if Save:
	fig_m, ax_m = plt.subplots(figsize=(fig_width, 3/5*fig_width))

# loop over files
for j, file in enumerate(filenames):
	if j==2: 
		break
	ff = ffs[j]
	sty = styles[j]
	ToTF = ToTFs[j]
	e_ToTF = e_ToTFs[j]
	
	print('Analyzing ', file)
	print('ToTF = ', ToTF)
	
	run = Data(path=data_path, filename=file)
	run.data['time'] = run.data['time'] + 0.025 # middle of dimer pulse (10us) to middle of pi pulse (40 us)
	run.data['c9'] = run.data['c9']*ff
	run.data['a'] = run.data['c9']
	run.data['b'] = run.data['c5']
	bg_df = run.data.loc[run.data['VVA']==0]
	bg_a = bg_df['a'].mean()
	bg_b = bg_df['b'].mean()
	bg_c5= bg_df['c5'].mean()
	bg_c9 = bg_df['c9'].mean()
	# standard error of the mean background, needed to propagate bg uncertainty into loss
	em_bg_a = bg_df['a'].sem()
	em_bg_b = bg_df['b'].sem()
	em_bg_c5 = bg_df['c5'].sem()
	em_bg_c9 = bg_df['c9'].sem()

	run.data = run.data.query('VVA > 0')
	# drop non-numeric columns (e.g. 'times', 'imgfiles', 'setfiles' in newer data
	# files) so group_by_mean's mean/sem/std don't choke on strings
	run.data = run.data.select_dtypes(include=[np.number])
	run.data['loss_a'] = (bg_a - run.data['a'])
	run.data['loss_b'] = bg_b - run.data['b']
	run.data['loss_a'] = (bg_a - run.data['a'])/bg_a 
	run.data['loss_b'] = (bg_b - run.data['b'])/bg_b 
	run.data['loss_b/loss_a'] = run.data['loss_b']/run.data['loss_a']
	run.data['loss_a/loss_b'] = run.data['loss_a']/run.data['loss_b']
	run.data['loss_c5'] = (bg_c5 - run.data['c5'])/bg_c5
	run.data['loss_c9'] = (bg_c9 - run.data['c9'])/bg_c9
	run.data['loss_c5/loss_c9'] = run.data['loss_c5']/run.data['loss_c9']
	#run.data = run.data.drop(run.data['loss_b/loss_a'].argmax()) # bad point
	# run.data = run.data[run.data['loss_c5/loss_c9'] < 3] # some really bad points
	run.data['b/a'] = run.data['b']/run.data['a']
	
	run.group_by_mean('time')
	data = run.avg_data

	# correctly propagate uncertainty for loss = (bg - signal)/bg, i.e.
	# d(loss)/d(signal) = -1/bg and d(loss)/d(bg) = signal/bg**2, added in quadrature.
	# group_by_mean's em_loss_* only captures the signal (shot noise) term, since
	# loss_* was computed per-shot using a single fixed bg value; it is missing the
	# contribution from the uncertainty of the background mean itself (em_bg_*).
	data['em_loss_a'] = np.sqrt((data['em_a']/bg_a)**2 + (data['a']*em_bg_a/bg_a**2)**2)
	data['em_loss_b'] = np.sqrt((data['em_b']/bg_b)**2 + (data['b']*em_bg_b/bg_b**2)**2)
	data['em_loss_c5'] = np.sqrt((data['em_c5']/bg_c5)**2 + (data['c5']*em_bg_c5/bg_c5**2)**2)
	data['em_loss_c9'] = np.sqrt((data['em_c9']/bg_c9)**2 + (data['c9']*em_bg_c9/bg_c9**2)**2)

	# propagate loss errors into the loss ratios (assuming loss_a, loss_b independent)
	data['em_loss_b/loss_a'] = np.abs(data['loss_b/loss_a']) * np.sqrt(
		(data['em_loss_b']/data['loss_b'])**2 + (data['em_loss_a']/data['loss_a'])**2)
	data['em_loss_a/loss_b'] = np.abs(data['loss_a/loss_b']) * np.sqrt(
		(data['em_loss_a']/data['loss_a'])**2 + (data['em_loss_b']/data['loss_b'])**2)
	data['em_loss_c5/loss_c9'] = np.abs(data['loss_c5/loss_c9']) * np.sqrt(
		(data['em_loss_c5']/data['loss_c5'])**2 + (data['em_loss_c9']/data['loss_c9'])**2)

	x = data['time']
	y = data['fraction95']
	yerr = data['em_fraction95']
	xlims=[0, 5.6]
	ylims = [0.48,0.52]
	ynames=[
		# 'b/a', 'loss_b', 'loss_a',
		  'loss_b/loss_a', ]

	x = data['time']

	# hard-coded cutoff: hold times at or beyond this are still plotted, but
	# excluded from the exponential fit
	fit_tmax = 11 #ms
	# hard-coded cutoff: hold times at or beyond this are excluded from the plot
	plot_tmax = 11 #ms

	# for loss_b/loss_a
	fit_func = expdecay
	y = data['loss_b/loss_a']
	yerr = data['em_loss_b/loss_a']
	# time points with only a single shot have an undefined (NaN) sem; drop them
	# since curve_fit can't use a NaN sigma. Also apply the fit_tmax cutoff.
	fit_mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(yerr) & (x < fit_tmax)
	popt, pcov = curve_fit(fit_func, x[fit_mask], y[fit_mask], sigma=yerr[fit_mask])
	perr = np.sqrt(np.diag(pcov))

	print('loss_b/loss_a fit')
	print(f'popt={popt}')
	print(f'perr={perr}')
	y0 = fit_func(0, *popt)
	y100 = fit_func(100, *popt)
	print(f'y0 = {y0}')
	print(f'y100 = {y100}')
	tau_print = r"$\tau=${:.1f}({:.0f}) ms".format(popt[1], perr[1]*10)
	print(r"Loss rate is "+tau_print)

	# legend label combining temperature and fitted decay time
	label = r"{:.2f}({:.0f}) $T_F$, ".format(ToTF, e_ToTF*100) + tau_print

	# points beyond plot_tmax are dropped from the plot (but not from the fit above)
	plot_mask = x < plot_tmax
	x_plot = x[plot_mask]

	# loop over axs
	for i in range(len(ynames)):
		ax = axes#axs[i]
		yname = ynames[i]

		ax.set(xlabel='hold time [ms]', ylabel=yname)

		y = data[yname][plot_mask]
		yerr = data['em_' + yname][plot_mask]
		ax.errorbar(x_plot, y, yerr=yerr, label=label, **sty)
		if Save:
			if yname=='loss_b/loss_a':
				ax_m.set(xlabel=r'Time until swap $t_\pi$ [ms]', ylabel=r'Imaged loss ratio $\delta N_2/\delta N_1$')
				y=data[yname][plot_mask]
				yerr=data['em_' + yname][plot_mask]
				ax_m.errorbar(x_plot, y, yerr=yerr, label=label, **sty)
				ax_m.legend(frameon=False)
		
	# estimate error in dimer population
	# t_spec_to_img = 26.6  # ms
	# dimer_pop, e_dimer_pop = MonteCarlo_estimate_std_from_function( \
	# 	   decay_from_one, [t_spec_to_img, popt[1]], [0, perr[1]], num=100)
		
	# print("Remaining dimer pop fraction before imaging {:.9f}({:.0f})".format(\
	# 									   dimer_pop, e_dimer_pop*1e9))
	
	xmax = x.max()
	xmax = 9.025
	tt = np.linspace(x.min(), xmax, 100)
	ax.plot(tt, fit_func(tt, *popt), color=colors[j], 
		 linestyle=linestyles[j], label=tau_print)
	if Save:
		ax_m.plot(tt, fit_func(tt, *popt), #label=tau_print, 
			color=colors[j], linestyle=linestyles[j])
	
# out of loop, final plot options
# for ax in ax:
# 	ax.legend()
# plt.xscale('log')

# horizontal line marking equal loss in both states, with label above it
axes.axhline(1.0, color='gray', linestyle='--', linewidth=1)
axes.text(0.5, 1.0, 'Balanced loss', transform=axes.get_yaxis_transform(),
	va='bottom', ha='left', color='gray', fontsize=font_size)
if Save:
	ax_m.axhline(1.0, color='gray', linestyle='--', linewidth=1)
	ax_m.text(0.5, 1.0, 'Balanced loss', transform=ax_m.get_yaxis_transform(),
		va='bottom', ha='left', color='gray', fontsize=font_size)

fig.tight_layout()
# plt.autoscale()

if Save:
	manuscript_folder = proj_path
	data.to_pickle(manuscript_folder + '\\manuscript_data\\dimer_loss_timeconstant_reanalysis_20261223.pkl',
			  )
	ax_m.legend(frameon=False)
	fig_m.tight_layout()
	plt.savefig(manuscript_folder + '\\manuscript_figures\\dimer_loss_timeconstant_20261223.pdf')