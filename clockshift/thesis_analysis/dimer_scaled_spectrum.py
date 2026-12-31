# -*- coding: utf-8 -*-
"""
Dimer spectrum in scaled units, fit to a Fermi-Dirac lineshape convolved with a Gaussian. The settings for the
spectrum and the lineshape are in thesis_lineshape.py
"""
from thesis_common import okabe_ito, fig_width, font_size, gaussian, make_styles, print_fit, save_fig
from thesis_lineshape import (MB_spectrum, convolved_lineshape, fit_lineshape, load_scaled_spectrum, ls_EF,
							  ls_sigma, ls_ToTF)
from scipy.optimize import curve_fit # for the Gaussian
import numpy as np
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

ls_color = '#7F7F7F' # data
ls_gauss_color = okabe_ito['orange'] # Gaussian fit to it
ls_FD_color = okabe_ito['blue'] # Fermi-Dirac lineshape without the convolution

x, y, yerr = load_scaled_spectrum()
scaled_lineshape, popt, perr, chi2 = fit_lineshape(x, y, yerr, ls_sigma)
residuals = y - scaled_lineshape(x, *popt)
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
save_fig(fig_ls, 'dimer_scaled_spectrum', Save)

plt.show()
