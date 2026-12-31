# -*- coding: utf-8 -*-
"""
Square and Blackman pulses, and their squared Fourier transforms. See pulse_spectra.md
"""
from thesis_common import okabe_ito, fig_width, save_fig
from library import ChipBlackman
import numpy as np
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

pulse_length = 10 # us, full length of both pulses
pulse_FT_normalized = False # divide each spectrum by its peak. False: both for the same peak amplitude, in us^2
pulse_FT_log = True # log scale for the spectra, to show the sidelobes
pulse_nu_max = 1000 # kHz, range of the spectra
pulse_colors = [okabe_ito['blue'], okabe_ito['vermillion']] # square, Blackman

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
ax_t.set(xlabel=r'Time $t$ [$\mu$s]', ylabel=r'Amplitude', xlim=[tt[0], tt[-1]], ylim=[-0.05, 1.35])
ax_t.legend(frameon=False, loc='upper center', ncol=2)
FT_peak = 1 if pulse_FT_normalized else pulse_length**2
ax_f.set(xlabel=r'Frequency $\nu$ [kHz]', xlim=[-pulse_nu_max, pulse_nu_max],
		 ylabel=r'$|W(\nu)|^2/|W(0)|^2$' if pulse_FT_normalized else r'$|W(\nu)|^2$ [$\mu$s$^2$]')
if pulse_FT_log:
	ax_f.set(yscale='log', ylim=[1e-10*FT_peak, 3*FT_peak])
else:
	ax_f.set_ylim(-0.03*FT_peak, 1.08*FT_peak)
for ax, label in zip([ax_t, ax_f], ['(a)', '(b)']):
	ax.text(0, 1.03, label, transform=ax.transAxes, ha='left', va='bottom')
save_fig(fig_pulses, 'pulse_spectra' + ('' if pulse_FT_normalized else '_unnormalized'), Save)

plt.show()
