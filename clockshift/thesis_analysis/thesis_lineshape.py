# -*- coding: utf-8 -*-
"""
Fermi-Dirac lineshape of the dimer spectrum, and the scaled spectrum of the 640 us run it is fitted to.
Shared by the lineshape and spectral weight plots. It does not make any plots. See
FD_lineshape_calculation.md and FD_lineshape_note.md
"""
from thesis_common import (root, spec_file, spec_resonance, spec_pooled_errors, alpha_scale, gaussian,
						   load_loss, outside)
from clockshift.pwave_fd_interp import distRAv, TTFs # Fermi-Dirac distributions, Ben Olsen
from scipy.optimize import curve_fit
import os
import numpy as np
import pandas as pd

# scaled dimer spectrum, from the same run as the sample spectrum (spec_file). The gas parameters
# are in dimer_metadata_file.xlsx, and agree with the UShots taken just before (2024-07-17_G:
# EF = 13.27(4) kHz, T/TF = 0.337(2), T = 4.47(4) kHz)
ls_EF = 13.3 # kHz
ls_ToTF = 0.34 # so T = 4.5 kHz
ls_res_freq = 47.2227 # MHz, 12-resonance at 202.14 G
ls_trf = 640e-6 # s
ls_VVA = 1.45
ls_RabiperVpp = 14.44/0.656 # kHz/Vpp, 43 MHz calibration from 2024-09-25
ls_sigma = 0.25 # EF, standard deviation of the Gaussian in the convolution. Was 0.4 with 'original'
# How the tabulated P(q), where q = |k1-k2|/2 in kF for two atoms at the same position, is turned
# into a spectrum at detuning -E:
#	'original': E = q^2 and P(q), as in acdimer_lineshape_fit_pulseconvolve_FDgauss.py
#	'pair energy': E = hbar^2 q^2/m = 2q^2 in EF, with P(q) dq converted to P(E) dE
# 'original' is wrong, and is only kept for comparison. See FD_lineshape_note.md
ls_FD_type = 'pair energy'

def FD_spectrum(x, ToTF, FD_type=ls_FD_type):
	"""
	Spectrum of a trapped 3D Fermi gas vs. detuning x in EF from the dimer resonance, not
	normalized. See ls_FD_type for the two definitions. Interpolated between the tabulated T/TF.
	"""
	i = np.clip(np.searchsorted(TTFs, ToTF), 1, len(TTFs)-1)
	w = (ToTF - TTFs[i-1])/(TTFs[i] - TTFs[i-1])
	E = np.clip(-x, 0, None)
	if FD_type == 'original':
		q = np.sqrt(E)
		P = lambda dist: dist(q)
	elif FD_type == 'pair energy':
		# P(E) is proportional to P(q)/q. P(q)/q^2 is interpolated since it is flat at small q,
		# where interpolating P(q) itself would give a false step at threshold
		q = np.sqrt(E/2)
		P = lambda dist: q*np.interp(q, dist.x[1:], dist.y[1:]/dist.x[1:]**2)
	else:
		raise ValueError("ls_FD_type must be 'original' or 'pair energy'")
	return (1-w)*P(distRAv[i-1]) + w*P(distRAv[i])

def MB_spectrum(x, ToTF):
	"""
	High temperature limit of the 'pair energy' FD_spectrum, for a Maxwell-Boltzmann gas. Same
	as lsMB_fixedEb in acdimer_lineshape_fit_working.py, with its width set to the temperature.
	"""
	E = np.clip(-x, 0, None)
	return np.sqrt(E)*np.exp(-E/ToTF)

def convolved_lineshape(ToTF, sigma, spectrum=FD_spectrum, xmax=8, dx=0.005):
	"""
	Area-normalized convolution of a spectrum with a Gaussian, as a function of x in EF.
	sigma = 0 gives the spectrum alone.
	"""
	n = int(round(xmax/dx))
	x = np.arange(-n, n+1)*dx
	conv = spectrum(x, ToTF)
	conv = conv/(conv.sum()*dx)
	if sigma > 0:
		gauss = gaussian(x, 1, 0, sigma)
		conv = np.convolve(conv, gauss/(gauss.sum()*dx), 'same')*dx
	return lambda xs: np.interp(xs, x, conv)

def fit_lineshape(x, y, yerr, sigma, spectrum=FD_spectrum):
	""" fit amplitude and center for a fixed Gaussian width. Returns the function, popt, perr, chi2 """
	lineshape = convolved_lineshape(ls_ToTF, sigma, spectrum)
	func = lambda x, A, x0: A*lineshape(x-x0)
	best = None
	# narrow lineshapes have local minima in x0, so scan guesses around the highest point
	for x0 in x[np.argmax(y)] + np.arange(-0.5, 1.51, 0.25):
		popt, pcov = curve_fit(func, x, y, sigma=yerr, p0=[y.max(), x0])
		chi2 = np.sum(((y - func(x, *popt))/yerr)**2)
		if best is None or chi2 < best[3]:
			best = func, popt, np.sqrt(np.diag(pcov)), chi2
	return best

def load_scaled_spectrum():
	"""
	Scaled spectrum of spec_file: detuning in EF, and scaled transfer and its error in 1e-3
	"""
	# Rabi frequency in rad/s
	cal = pd.read_csv(os.path.join(root, 'data', 'VVAtoVpp_square_43p2MHz.txt'), sep='\t', skiprows=1,
					  names=['VVA', 'Vpp'])
	ls_OmegaR = 2*np.pi*1e3*ls_RabiperVpp*np.interp(ls_VVA, cal['VVA'], cal['Vpp'])

	# transfer is half of the fractional state 2 (c5) loss, as in alpha_scale. Scaled transfer
	# is EF*alpha/(hbar*pi*OmegaR^2*trf), as in GammaTilde in HFT_dimer_bg_analysis.py. Plotted x 10^3
	data = load_loss('dimer_sample_spec', spec_file, 'freq', lambda x: outside(x, spec_resonance),
					 pool_all=spec_pooled_errors)
	to_scaled = 1e3 * alpha_scale['c5'] * 2*ls_EF*1e3/(ls_OmegaR**2*ls_trf)
	x = (data['freq'].to_numpy() - ls_res_freq)*1e3/ls_EF
	y = data['loss_c5'].to_numpy()*to_scaled
	yerr = data['em_loss_c5'].to_numpy()*to_scaled
	print(f'OmegaR/2pi = {ls_OmegaR/(2*np.pi*1e3):.2f} kHz')
	return x, y, yerr
