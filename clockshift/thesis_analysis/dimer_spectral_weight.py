# -*- coding: utf-8 -*-
"""
Dimer spectra for a long and a short pulse, and spectral weight vs. pulse time, remade from panels (b) and (c)
of the manuscript Fig. 2 (Figures/Fig2.py). The lineshape settings are in thesis_lineshape.py
"""
from thesis_common import fig2_path, okabe_ito, fig_width, make_styles, print_fit, save_fig
from thesis_lineshape import convolved_lineshape, ls_sigma, ls_ToTF
from Figures.plot_settings import bin_data
from scipy.optimize import curve_fit
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

# remade manuscript Fig. 2 (b) and (c)
fig2_EF = {640:0.0133, 10:0.0182} # MHz, for each pulse length in us
fig2_text_size = 9.5 # labels in the plots. The legend is 1 smaller
fig2_n_avg = 4 # Id is the mean of this many points, starting from the shortest pulse
fig2_colors = [okabe_ito['blue'], '#C1272D', '#8D6E63'] # 640 us, 10 us, other pulses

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

# the 640 us fit uses the same lineshape as dimer_scaled_spectrum.py, not the one saved for the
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

# Expected dependence on x = tau_F/trf, as in time_scaling_estimate.py but with the corrected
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
save_fig(fig_Id, 'dimer_spectral_weight', Save)

plt.show()
