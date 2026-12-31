# -*- coding: utf-8 -*-
"""
Dimer sample loss spectrum, with Gaussian fits (printed, not plotted). The run and its bg range are in
thesis_common.py, since the scaled spectrum uses them too
"""
from thesis_common import (okabe_ito, spec_file, spec_resonance, spec_pooled_errors, alpha_scale, fig_width,
						   spins, linestyles, gaussian, load_loss, make_styles, outside, print_fit, save_fig,
						   yaxis_labels, yaxis_signs)
from scipy.optimize import curve_fit
import numpy as np
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

# bin width in MHz for the sample spectrum; None plots every frequency separately.
# Bins start at spec_bin_start. If binning, line the edges up with spec_resonance so that
# no bin mixes bg and signal shots, and keep bins well below the ~0.02 MHz wide feature.
spec_bin_width = None
spec_bin_start = 43.186

# y axis:
#	'loss': negative signal (N-N_bg)/N_bg, labelled Dimer loss
#	'transfer': positive signal (N_bg-N)/N_bg, labelled Dimer transfer alpha_d
spec_yaxis = 'loss'

colors = [okabe_ito['vermillion'], okabe_ito['blue']]

alpha_labels = {'c9':r'$\alpha_{d,1}$', 'c5':r'$\alpha_{d,2}$'}

styles = make_styles(colors)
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
save_fig(fig_spec, 'dimer_sample_loss_spectrum', Save)

plt.show()
