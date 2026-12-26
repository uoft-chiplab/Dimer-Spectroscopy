# -*- coding: utf-8 -*-
"""
Created on Fri Apr 11 15:14:49 2025

@author: Chip lab
"""

import numpy as np
# shared modules are in the repo root
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from data_class import Data
from library import styles, colors
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

import pandas as pd

# runs are in clockshift/data/imaging_saturation
data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
						 'data', 'imaging_saturation')

# only fit points with more light than this. Below it, the ~29 counts left in both images
# with no light (not subtracted here) lower the OD by over 10%
fit_min_counts = 750
# the fit is repeated for these minimum counts, to see how much I_0 depends on the choice
fit_min_scan = [500, 750, 1000]
# only fit and plot I_0 for TOFs longer than this, in ms
fit_min_TOF = 1

def Scott(x, A, B):
	return A/(1+x/B)

group_name = 'TOF'

file1 = "2025-04-11_J_e.dat"

run1 = Data(file1, path=data_path)
df1 = run1.data

extra_files = ["2025-04-11_L_e.dat",
			   "2025-04-11_M_e.dat"]

extra_TOFs = [0.52, 0.021]
extra_Zwires = [1.1, 1.5]

new_dfs = []

for file, TOF, Zwire in zip(extra_files, extra_TOFs, extra_Zwires):
	run = Data(file, path=data_path)
	new_df = run.data
	new_df['TOF'] = TOF
	new_df["Z wire"] = Zwire
	new_dfs.append(new_df)

df = pd.concat([df1, *new_dfs])

fig, axes = plt.subplots(2,2, figsize=(8,8))
axs = axes.flatten()

axs[0].set(xlabel="refmean", ylabel="ODmean")
axs[1].set(xlabel="ref - at", ylabel="ODmean")
axs[2].set(xlabel="refmean", ylabel="ODmax")
axs[3].set(xlabel="-ln(ref/at)", ylabel="ref - at", ylim=[5, 70], xlim=[-0.032, -0.01])

fig.suptitle(file1)

TOFs = np.sort(df.TOF.unique())

for i, TOF in enumerate(TOFs):
	sub_df = df.loc[df.TOF==TOF]
	
	ODmax = sub_df.loc[sub_df.refmean>1000].ODmax.mean()
	
	ax = axs[0]
	label = 'ODmax={:.2f}'.format(ODmax)
	ax.plot(sub_df['refmean'], sub_df['ODmean'], **styles[i], label=label)
	
	ax = axs[1]
	label = 'TOF='+str(TOF)+'ms'
	ax.plot(sub_df['refmean'] - sub_df['atmean'], sub_df['ODmean'], **styles[i], label=label)
	
	ax = axs[2]
	ax.plot(sub_df['refmean'], sub_df['ODmax'], **styles[i])
	
	ax = axs[3]
	ax.plot(-np.log(sub_df['refmean']/sub_df['atmean']), 
		 sub_df['refmean'] - sub_df['atmean'], **styles[i])

for ax in axs[:-1]:
	ax.legend()
fig.tight_layout()


###
### I_0 for each TOF
###
def fit_Scott(sub_df, min_counts):
	fit_df = sub_df.loc[sub_df.refmean > min_counts]
	popt, pcov = curve_fit(Scott, fit_df['refmean'], fit_df['ODmean'], p0=[0.03, 7000])
	return popt, np.sqrt(np.diag(pcov))

fig, axs = plt.subplots(1, 2, figsize=(10,4.5))
print('\nI_0 for each TOF')
for i, TOF in enumerate(TOFs):
	if TOF <= fit_min_TOF: continue
	sub_df = df.loc[df.TOF==TOF]
	popt, perr = fit_Scott(sub_df, fit_min_counts)
	# the same correction straight from the data, without assuming a saturation curve
	low = sub_df.loc[sub_df.refmean.between(250, 1000), 'ODmean']
	mid = sub_df.loc[sub_df.refmean.between(1700, 2300), 'ODmean']
	ratio = low.mean()/mid.mean()
	e_ratio = ratio*np.hypot(low.sem()/low.mean(), mid.sem()/mid.mean())
	print(f'TOF={TOF} ms: OD_0 = {popt[0]:.4f}({perr[0]:.4f}), I_0 = {popt[1]:.0f}({perr[1]:.0f}), '
		  f'OD_0/OD(2000) = {Scott(0, *popt)/Scott(2000, *popt):.2f}, measured '
		  f'OD(250-1000)/OD(1700-2300) = {ratio:.2f}({e_ratio:.2f})')
	
	ax = axs[0]
	ax.plot(sub_df['refmean'], sub_df['ODmean'], **styles[i], 
		 label=f'TOF={TOF} ms, $I_0$={popt[1]:.0f}({perr[1]:.0f})')
	xs = np.linspace(0, sub_df.refmean.max(), 100)
	ax.plot(xs, Scott(xs, *popt), '--', marker='', color=colors[i])
	
	scan = [fit_Scott(sub_df, m) for m in fit_min_scan]
	axs[1].errorbar(fit_min_scan, [p[1] for p, e in scan], yerr=[e[1] for p, e in scan], **styles[i])

axs[0].axvline(fit_min_counts, color='gray', linestyle=':', marker='')
axs[0].set(xlabel='refmean', ylabel='ODmean', ylim=[0.01, None])
axs[0].legend(loc='upper right')
axs[1].set(xlabel='minimum counts used in fit', ylabel='$I_0$ [counts]', yscale='log')
fig.suptitle(file1)
fig.tight_layout()

plt.show()
