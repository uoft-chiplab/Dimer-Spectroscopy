# -*- coding: utf-8 -*-
"""
Estimate of the dimer spectral weight measured on resonance vs. pulse time, for Fig. 2(c) of the
manuscript. dimer_spectral_weight.py does the same calculation itself, with the corrected lineshape, and does
not use these files.

The 640 us lineshape is convolved with the sinc^2 spectrum of a square pulse of length trf, and
the peak of the result is divided by trf*EF. This is the area of the lineshape for short pulses,
and less for long pulses, which do not cover the whole line.

This is the calculation from Plot 8 of create_manuscript_figures_v2-2025-06-25.py (in the old
analysis repo), which made time_scaling_estimate_avg.xlsx and time_scaling_estimate_avg_rescaled.xlsx,
with twice as many pulse times. The lineshape is the one saved for the manuscript.

Outputs, in Figures/data/Fig2/, with columns ftimes (tau_F/trf) and peaks:
	time_scaling_estimate_avg_2x.csv: without rescaling. Uses the fitted area of the 640 us
		spectrum, and does not have the factor of 2 in Id = 2*area. It is 10% higher than the old
		time_scaling_estimate_avg.xlsx at every pulse time, since the saved data gives an area of
		0.0083 and not 0.0075. Why the old area was lower is not known
	time_scaling_estimate_avg_rescaled_2x.csv: scaled so that short pulses give the measured Id
"""
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
if root not in sys.path:
	sys.path.insert(0, root)
fig2_path = os.path.join(root, 'Figures', 'data', 'Fig2')

from Figures.plot_settings import bin_data
from scipy.optimize import curve_fit
import numpy as np
import pandas as pd

Save = False

EF = 0.0133 # MHz
# pulse times in us used for the existing files, plus the geometric mean of each neighbouring pair
old_trfs = np.array([3, 4, 5, 6, 7, 8, 9, 10, 11, 12.5, 14, 15, 17.5, 19, 20, 25, 30, 35, 40, 50,
					 75, 100, 250, 500, 640, 800])
trfs = np.sort(np.concatenate([old_trfs, np.sqrt(old_trfs[1:]*old_trfs[:-1])]))

# mean Id of the four shortest pulses in Fig. 2(c). The rescaled estimate is set to this at the
# shortest pulse time, so its agreement with those points is by construction
measured_Id = 2*0.00994107

# fit the saved lineshape to the binned 640 us spectrum, as in Fig. 2(b)
lineshape = pd.read_json(os.path.join(fig2_path, 'lineshape_2024-07-17_J_e_backup.json')).sort_values('x')
def fit_func(x, A, x0):
	return A*np.interp((x-x0)/EF, lineshape['x'], lineshape['y'], left=0, right=0)

data = pd.read_csv(os.path.join(fig2_path, '2024-07-17_J_e.dat_sat_corr.csv')).sort_values('detuning')
bins = [-4.05, -4.03, -4.02, -4.01, -4.005, -4, -3.995, -3.990, -3.985, -3.98, -3.97, -3.96, -3.94]
x, y, yerr = bin_data(data['detuning'], 1e3*data['c5_scaledtransfer'], 1e3*data['em_c5_scaledtransfer'], bins)
y = y - 1e3*pd.read_csv(os.path.join(fig2_path, 'fit_2024-07-17_J_e.dat_sat_corr.csv'))['ys'].min()
popt, _ = curve_fit(fit_func, x, y, sigma=yerr, p0=[8, -3.98])

def peak_estimate(trf, E, L):
	"""
	Peak of lineshape L(E), with E in EF, convolved with an area-normalized sinc^2 and divided by
	trf*EF, for trf in us. The sinc^2 has a height of trf*EF, which cancels
	"""
	centers = np.linspace(-2, 1, 601)
	return max(np.trapezoid(L*np.sinc((c-E)*trf*EF)**2, E) for c in centers)

E = np.linspace(-8, 8, 16001) # EF from x0
L = 1e-3*fit_func(E*EF, popt[0], 0)

estimate = pd.DataFrame({'ftimes':1/(2*np.pi*EF*trfs), 'peaks':[peak_estimate(trf, E, L) for trf in trfs]})
rescaled = estimate.assign(peaks=estimate['peaks']/estimate['peaks'].iloc[0]*measured_Id)

if __name__ == '__main__':
	print(f'{len(trfs)} pulse times, {trfs.min():g} to {trfs.max():g} us. Area = {np.trapezoid(L, E):.5f}')
	old = pd.read_csv(os.path.join(fig2_path, 'time_scaling_estimate_avg_rescaled.csv'))
	new = np.interp(old['ftimes'], *rescaled.sort_values('ftimes')[['ftimes', 'peaks']].to_numpy().T)
	print(f'largest relative difference from the existing rescaled file: {np.abs(new/old["peaks"]-1).max():.1e}')
	if Save:
		estimate.to_csv(os.path.join(fig2_path, 'time_scaling_estimate_avg_2x.csv'), index=False)
		rescaled.to_csv(os.path.join(fig2_path, 'time_scaling_estimate_avg_rescaled_2x.csv'), index=False)
