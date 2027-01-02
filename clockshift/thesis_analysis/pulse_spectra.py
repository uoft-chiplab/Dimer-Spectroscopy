# -*- coding: utf-8 -*-
"""
Square and Blackman pulses, their squared Fourier transforms, and their effect on a spectrum with a
high frequency tail (HFT). See pulse_spectra.md. The functions are in thesis_pulses.py
"""
from thesis_common import okabe_ito, fig_width, nu_a, save_fig
from thesis_pulses import (Blackman_types, Blackman_FT, Gaussian_FT, Hamming_FT, HFT, Kaiser_FT, convolve_pulse,
						   join_detuning, nu_conv, resonant, signal_purity, square_FT)
from library import ChipBlackman
from functools import partial
import numpy as np
import matplotlib.pyplot as plt

Save = False # save the figures in figures/

pulse_length = 10 # us, full length of both pulses
# 'exact': the exact Blackman made by the lab's pulse script (ChipBlackman). 'common': the textbook one
pulse_Blackman = 'exact'
pulse_FT_normalized = False # divide each spectrum by its peak. False: both for the same peak amplitude, in us^2
pulse_FT_log = True # log scale for the spectra, to show the sidelobes
pulse_nu_max = 1000 # kHz, range of the spectra
pulse_colors = [okabe_ito['blue'], okabe_ito['vermillion']] # square, Blackman

# artificial spectrum: a Lorentzian at zero detuning, and above it a tail that goes from nu^(-3/2)
# to nu^(-5/2) around omega_a
spec_EF = 15 # kHz, FWHM of the Lorentzian
spec_omegaa = nu_a # kHz, 1.83 MHz from a13 in thesis_common.py. np.inf: only nu^(-3/2)
spec_C = 1.8 # contact, C/(N kF), for the size of the tail. 1.8 meets the Lorentzian without a step
spec_lengths = [10, 200] # us, pulse lengths for the convolved spectrum and signal purity
spec_linestyles = ['-', '--'] # for each pulse length
spec_range = [-100, 500] # kHz, plotted range
purity_range = [0, 1000] # kHz, plotted range of the signal purity
# The resonant part of the purity is the Lorentzian below the join, so that the resonant part and the
# tail add up to the spectrum. False: the whole Lorentzian, including its own wing under the tail
purity_cut_Lorentzian = True

# signal purity for more envelopes, all with length pulse_length
gauss_sigma = 1/6 # of the truncated Gaussian, in units of the pulse length. 1/6: cut at +/- 3 sigma
kaiser_beta = 3
# square, Blackman, Gaussian, Kaiser, Hamming
env_colors = pulse_colors + [okabe_ito['green'], okabe_ito['purple'], okabe_ito['black']]
table_nu = np.arange(50, 501, 50) # kHz, detunings in the printed LaTeX table

Blackman_coeffs = Blackman_types[pulse_Blackman]
name_end = '' if pulse_Blackman == 'exact' else '_common_Blackman' # of the saved files

def Blackman(x):
	""" pulse with unit amplitude, for x = t/T """
	return ChipBlackman(x, Blackman_coeffs)

# functions with the settings above
Blackman_FT = partial(Blackman_FT, a_n=Blackman_coeffs)
Gaussian_FT = partial(Gaussian_FT, sigma=gauss_sigma)
Kaiser_FT = partial(Kaiser_FT, beta=kaiser_beta)
HFT = partial(HFT, EF=spec_EF, omegaa=spec_omegaa, C=spec_C)
resonant = partial(resonant, EF=spec_EF, omegaa=spec_omegaa)
signal_purity = partial(signal_purity, EF=spec_EF, omegaa=spec_omegaa, C=spec_C, cut=purity_cut_Lorentzian)
nu_join = join_detuning(spec_EF, spec_omegaa)

def latex_number(x):
	""" 3 significant figures, in scientific notation from 10^3 """
	if x < 999.5:
		return f'{x:.{max(0, 2 - int(np.floor(np.log10(x))))}f}'
	mantissa, exponent = f'{x:.2e}'.split('e')
	return rf'{mantissa}\times10^{{{int(exponent)}}}'

### (a) pulses and (b) their squared Fourier transforms
fig_pulses, ((ax_t, ax_f), (ax_s, ax_r)) = plt.subplots(2, 2, figsize=(2*fig_width, 15/10*fig_width))
tt = np.linspace(-0.2, 1.2, 1401)*pulse_length # us
nu = np.linspace(-pulse_nu_max, pulse_nu_max, 4001) # kHz
for label, ls, color, pulse, FT in [('Square', '-', pulse_colors[0], lambda x: 1.0*((x >= 0) & (x <= 1)), square_FT),
									('Blackman', '-', pulse_colors[1], Blackman, Blackman_FT)]:
	ax_t.plot(tt, pulse(tt/pulse_length), ls, color=color, label=label)
	FT2 = FT(nu/1e3, pulse_length)**2 # us^2, with nu in MHz
	if pulse_FT_normalized:
		FT2 /= FT(0, pulse_length)**2
	ax_f.plot(nu, FT2, ls, color=color)
ax_t.set(xlabel=r'Time $t$ [$\mu$s]', ylabel=r'Amplitude', xlim=[tt[0], tt[-1]], ylim=[-0.05, 1.35])
ax_t.legend(frameon=False, loc='upper center', ncol=2)
FT_peak = 1 if pulse_FT_normalized else pulse_length**2
ax_f.set(xlabel=r'Frequency $\nu$ [kHz]', xlim=[-pulse_nu_max, pulse_nu_max],
		 ylabel=r'$|W(\nu)|^2/|W(0)|^2$' if pulse_FT_normalized else r'$|W(\nu)|^2$ [$\mu$s$^2$]')
if pulse_FT_log:
	ax_f.set(yscale='log', ylim=[1e-10*FT_peak, 3*FT_peak])
else:
	ax_f.set_ylim(-0.03*FT_peak, 1.08*FT_peak)

### (c) spectrum convolved with the pulses, and signal purity
fig_R, ax_R = plt.subplots(figsize=(fig_width, 7/10*fig_width))
spectrum = resonant(nu_conv, cut=True) + HFT(nu_conv)
ax_s.plot(nu_conv, spectrum, ':', color='black', label='No pulse')
print(f'omega_a/2pi = {spec_omegaa:.0f} kHz')
print(f'Tail starts at {nu_join:.1f} kHz')
shown = (nu_conv >= purity_range[0]) & (nu_conv <= purity_range[1])
for T, ls in zip(spec_lengths, spec_linestyles):
	for name, color, FT in [('Square', pulse_colors[0], square_FT), ('Blackman', pulse_colors[1], Blackman_FT)]:
		label = rf'{name}, {T} $\mu$s'
		ax_s.plot(nu_conv, convolve_pulse(spectrum, FT, T), ls, color=color, label=label)
		purity = signal_purity(FT, T)
		ax_R.plot(nu_conv[shown], purity[shown], ls, color=color, label=label)
		print(f'{name} {T} us signal purity: ' + ', '.join(f'{np.interp(x, nu_conv, purity):.3g} at {x} kHz' for x in [50, 100, 200, 400, 1000]))
ax_s.set(xlabel=r'Detuning $\nu$ [kHz]', ylabel='Spectral response [arb.]', xlim=spec_range, yscale='log', ylim=[5e-4, 2])
ax_s.axvline(spec_EF, ls='--', color='gray', lw=1)
ax_s.text(spec_EF - 25, 1, 'Res.', ha='right', va='center')
ax_s.text(spec_EF + 10, 1, 'HFT', ha='left', va='center')
ax_s.legend(frameon=False)

### (d) ratio of the pulse spectra
# The ratio diverges at the first two zeros of the square pulse, 1/T and 2/T. These points are in
# between the zeros, which the two pulses share from 3/T on
nu_ratio = (np.arange(20000) + 0.5)/20000*pulse_nu_max # kHz
ax_r.plot(nu_ratio, (Blackman_FT(nu_ratio/1e3, pulse_length)/square_FT(nu_ratio/1e3, pulse_length))**2, '-', color='black')
ax_r.axhline(1, ls=':', color='gray', lw=1)
# zeros that only the Blackman has: 3.5 and 4.5 for the exact one. See pulse_spectra.md
c0, c1, c2 = Blackman_coeffs
zeros = np.sqrt(np.roots([c0 - c1 + c2 if pulse_Blackman == 'exact' else 0, 4*c1 - 5*c0 - c2, 4*c0]))
for y in sorted(zeros):
	ax_r.axvline(1e3*y/pulse_length, ls='--', color='gray', lw=1)
ax_r.set(xlabel=r'Frequency $\nu$ [kHz]', ylabel=r'$|W_\mathrm{B}(\nu)|^2/|W_\mathrm{sq}(\nu)|^2$', xlim=[0, pulse_nu_max],
		 yscale='log', ylim=[1e-8, 1e2])
ax_T = ax_r.secondary_xaxis('top', functions=(lambda nu: nu*pulse_length/1e3, lambda y: 1e3*y/pulse_length))
ax_T.set_xlabel(r'$\nu T$')
ax_r.tick_params(axis='x', which='both', top=False)
for ax, label in zip([ax_t, ax_f, ax_s, ax_r], ['(a)', '(b)', '(c)', '(d)']):
	ax.text(-0.04, 1.04, label, transform=ax.transAxes, ha='right', va='bottom')
save_fig(fig_pulses, 'pulse_spectra' + ('' if pulse_FT_normalized else '_unnormalized') + name_end, Save)

### signal purity
ax_R.set(xlabel=r'Detuning $\nu$ [kHz]', ylabel='Signal purity $R$', xlim=purity_range)
if purity_cut_Lorentzian:
	ax_R.set_yscale('log')
	ax_R.set_ylim(bottom=5e-4) # room for the legend
else:
	ax_R.set_ylim(0, 6)
ax_R.legend(frameon=False, loc='lower right' if purity_cut_Lorentzian else 'upper right', ncol=2, columnspacing=1, handlelength=1.5)
save_fig(fig_R, 'pulse_signal_purity' + ('' if purity_cut_Lorentzian else '_full_Lorentzian') + name_end, Save)

### signal purity for more envelopes, as a plot and a LaTeX table
fig_env, ax_e = plt.subplots(figsize=(fig_width, 7/10*fig_width))
env_purity = {}
for (name, FT), color in zip([('Square', square_FT), ('Blackman', Blackman_FT), ('Gaussian', Gaussian_FT),
							  ('Kaiser', Kaiser_FT), ('Hamming', Hamming_FT)], env_colors):
	purity = signal_purity(FT, pulse_length)
	ax_e.plot(nu_conv[shown], purity[shown], '-', color=color, label=name)
	env_purity[name] = np.interp(table_nu, nu_conv, purity)
ax_e.set(xlabel=r'Detuning $\nu$ [kHz]', ylabel='Signal purity $R$', xlim=purity_range)
if purity_cut_Lorentzian:
	ax_e.set_yscale('log')
	ax_e.set_ylim(bottom=2e-4) # room for the legend
else:
	ax_e.set_ylim(0, 6)
ax_e.legend(frameon=False, loc='lower right' if purity_cut_Lorentzian else 'upper right', ncol=2, columnspacing=1, handlelength=1.5)
save_fig(fig_env, 'envelope_signal_purity' + ('' if purity_cut_Lorentzian else '_full_Lorentzian') + name_end, Save)

print(f'\nSignal purity for {pulse_length} us pulses:\n')
print(r'\begin{tabular}{' + 'c'*(1 + len(env_purity)) + '}')
print(r'$\nu$ [kHz] & ' + ' & '.join(env_purity) + r' \\ \hline')
for i, x in enumerate(table_nu):
	print(f'{x} & ' + ' & '.join(f'${latex_number(R[i])}$' for R in env_purity.values()) + r' \\')
print(r'\end{tabular}')

plt.show()
