# -*- coding: utf-8 -*-
"""
Pulse envelopes, the artificial spectrum with a high frequency tail (HFT), and the signal purity R, used by
pulse_spectra.py. The math is in pulse_spectra.md. It does not make any plots. To find the detuning for a purity:

	from thesis_pulses import purity_detuning
	purity_detuning(10, 100, 'Blackman') # 10 us, R = 100, gives kHz
	purity_detuning(10, 100, 'Blackman', rescaled=True) # in units of EF
"""
from thesis_common import nu_a
from library import ChipBlackman, ChipKaiser
from scipy.ndimage import minimum_filter1d
from scipy.optimize import brentq
from scipy.signal import fftconvolve
from scipy.special import i0, wofz
import numpy as np

### Fourier transforms of pulses with unit peak amplitude and length T, centered at t = 0.
# nu*T has to be dimensionless, e.g. MHz and us

# 'exact': the exact Blackman made by the lab's pulse script (ChipBlackman). 'common': the textbook one
Blackman_types = {'exact':ChipBlackman.__defaults__[0], 'common':[0.42, 0.5, 0.08]}

def square_FT(nu, T):
	return T*np.sinc(nu*T)

def Blackman_FT(nu, T, a_n=Blackman_types['exact']):
	""" Each cosine in the pulse gives two sincs, shifted by +/- n/T """
	return T*sum(a/2*(np.sinc(nu*T - n) + np.sinc(nu*T + n)) for n, a in enumerate(a_n))

def Gaussian_FT(nu, T, sigma=1/6):
	""" exp(-t^2/(2 (sigma T)^2)) cut at t = +/- T/2. This is the transform of the full Gaussian times
	Re[erf(a + ib)], written with the Faddeeva function wofz since erf overflows at large b """
	s = sigma*T
	a, b = T/(2*np.sqrt(2)*s), np.sqrt(2)*np.pi*s*nu
	return s*np.sqrt(2*np.pi)*(np.exp(-b**2) - np.exp(-a**2)*(np.exp(-2j*a*b)*wofz(-b + 1j*a)).real)

def Kaiser_FT(nu, T, beta=3):
	""" I0(beta sqrt(1 - (2t/T)^2))/I0(beta). The square root is imaginary in the central peak, where
	the sinc becomes sinh(x)/x """
	return T/i0(beta)*np.sinc(np.sqrt((nu*T)**2 - (beta/np.pi)**2 + 0j)).real

def Hamming_FT(nu, T):
	""" 0.54 - 0.46 cos(2 pi t/T), which is the pulse called ChipKaiser in library.py """
	c0 = ChipKaiser.__defaults__[0][0]
	return Blackman_FT(nu, T, [c0, 1 - c0])

pulse_FTs = {'square':square_FT, 'blackman':Blackman_FT,
			 'common blackman':lambda nu, T: Blackman_FT(nu, T, Blackman_types['common']),
			 'gaussian':Gaussian_FT, 'kaiser':Kaiser_FT, 'hamming':Hamming_FT}

### artificial spectrum. All detunings are omega/2pi in kHz, and EF is in kHz
def Lorentzian(nu, EF):
	""" peak of 1 and FWHM of EF """
	return 1/(1 + (2*nu/EF)**2)

def join_detuning(EF, omegaa):
	""" The tail starts where it has the same log slope as the Lorentzian, -dln(S)/dln(nu), close to sqrt(3)/2*EF.
	The values are also the same there for a contact of 1.80. Otherwise the tail starts with a step """
	return brentq(lambda nu: 2*(2*nu/EF)**2/(1 + (2*nu/EF)**2) - 3/2 - nu/(nu + omegaa), EF/2, 2*EF)

def HFT(nu, EF, omegaa, C):
	""" The tail for a contact C, C/(2 sqrt(2) pi^2) (nu/EF)^(-3/2)/(1 + nu/omegaa) for a Lorentzian with an area
	of 1/2 in nu/EF. This is divided by that Lorentzian's peak, 1/pi. Zero below the join """
	nu = np.asarray(nu, dtype=float)
	nu_join = join_detuning(EF, omegaa)
	x = np.maximum(nu, nu_join)
	return np.where(nu > nu_join, C/(2*np.sqrt(2)*np.pi)*(x/EF)**(-3/2)/(1 + x/omegaa), 0)

def resonant(nu, EF, omegaa, cut):
	""" the Lorentzian, up to the join if cut """
	return np.where(cut & (nu > join_detuning(EF, omegaa)), 0, Lorentzian(nu, EF))

### convolution with the pulses, and signal purity
# Much wider than the plots, since the tail and the square pulse sidelobes fall slowly
nu_conv = np.arange(-200000, 200001)*0.1 # kHz

def convolve_pulse(y, FT, T):
	""" convolve y(nu_conv) with |W|^2 divided by its area, so that a flat spectrum is unchanged. T in us """
	W2 = FT(nu_conv/1e3, T)**2
	return fftconvolve(y, W2/W2.sum(), mode='same')

def signal_purity(FT, T, EF, omegaa, C, cut):
	""" R vs. nu_conv, the transfer from the tail over the transfer from the resonant part """
	return (convolve_pulse(HFT(nu_conv, EF, omegaa, C), FT, T)
			/convolve_pulse(resonant(nu_conv, EF, omegaa, cut), FT, T))

purity_nu_max = 10000 # kHz, largest detuning that purity_detuning looks at

def purity_detuning(trf, R, pulse, EF=15, omegaa=nu_a, C=1.8, cut=True, rescaled=False):
	"""
	Lowest detuning omega/2pi in kHz with a signal purity of R, for a pulse time trf in us. If rescaled,
	it is hbar omega/EF instead. R can be an array, which is much faster than one call for each.
	R oscillates with the sidelobes of the pulse. To not depend on where in the oscillation the detuning
	is, R has to stay above the given value for a full period, 1/trf, from the returned detuning.
	pulse is 'square', 'Blackman' (the exact one), 'common Blackman', 'Gaussian' (cut at +/- 3 sigma),
	'Kaiser' (beta = 3) or 'Hamming'. EF and omegaa are in kHz, and C is the contact.
	See signal_purity for cut.
	Gives nan if R is not reached below purity_nu_max. R has a maximum, since the tail falls faster
	than the sidelobes above omegaa.
	"""
	if pulse.lower() not in pulse_FTs:
		raise ValueError(f'pulse is {pulse!r}, but has to be one of {list(pulse_FTs)}')
	if not (1 <= trf <= 1000):
		raise ValueError('trf has to be between 1 and 1000 us, for the range and step of nu_conv')
	purity = signal_purity(pulse_FTs[pulse.lower()], trf, EF, omegaa, C, cut)
	period = int(np.ceil(1e3/trf/(nu_conv[1] - nu_conv[0]))) + 1 # points
	lowest = minimum_filter1d(purity, period, origin=-(period//2)) # over the period starting at each point
	shown = (nu_conv >= 0) & (nu_conv <= purity_nu_max)
	nu, highest = nu_conv[shown], np.maximum.accumulate(lowest[shown])
	# index of the first detuning that reaches each R
	i = np.searchsorted(highest, R)
	detuning = np.where(i < len(nu), np.round(nu[np.minimum(i, len(nu) - 1)], 1), np.nan) # the step is 0.1 kHz
	if rescaled:
		detuning = detuning/EF
	return detuning if np.ndim(R) else float(detuning)
