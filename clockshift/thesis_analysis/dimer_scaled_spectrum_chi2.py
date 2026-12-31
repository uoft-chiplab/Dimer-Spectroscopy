# -*- coding: utf-8 -*-
"""
Reduced chi^2 of the lineshape fit in dimer_scaled_spectrum.py vs. the Gaussian width in the convolution
"""
from thesis_common import fig_width, make_styles, save_fig
from thesis_lineshape import fit_lineshape, load_scaled_spectrum
import numpy as np
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

ls_sigma_scan = np.arange(0, 1.01, 0.2) # EF, widths for the plot of chi^2 vs. width
ls_color = '#7F7F7F'

x, y, yerr = load_scaled_spectrum()
ls_style = make_styles([ls_color])[0]

# chi^2 vs. the Gaussian width in the convolution, refitting amplitude and center each time
print('Lineshape fit vs. Gaussian width')
chi2s = []
for sigma in ls_sigma_scan:
	_, popt, perr, chi2 = fit_lineshape(x, y, yerr, sigma)
	chi2s.append(chi2/(len(x)-len(popt)))
	print(f'  sigma = {sigma:.1f} EF: reduced chi2 = {chi2s[-1]:.2f}, x0 = {popt[1]:.2f} +/- {perr[1]:.2f} EF')
fig_ls_chi2, ax = plt.subplots(figsize=(fig_width, 6/10*fig_width))
ax.plot(ls_sigma_scan, chi2s, ms=5, **ls_style)
ax.set(xlabel=r'Gaussian width $\sigma$ [$E_F$]', ylabel=r'Reduced $\chi^2$')
save_fig(fig_ls_chi2, 'dimer_scaled_spectrum_chi2', Save)

plt.show()
