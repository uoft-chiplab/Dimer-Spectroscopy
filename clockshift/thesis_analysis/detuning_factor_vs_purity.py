# -*- coding: utf-8 -*-
"""
Peak rf power (Omega^2) for the HFT with a Blackman pulse, relative to the dimer with a square pulse, for the same
transfer: kF ell_d omega~^(3/2) (1 + omega/omega_a)/(sqrt(2) A_B^2), with trf = tau_F for both pulses. It is vs. signal
purity R, where omega(R) is the lowest detuning with a purity R, from purity_detuning in thesis_pulses.py
"""
from thesis_common import okabe_ito, fig_width, nu_a, save_fig
from thesis_pulses import purity_detuning
from library import a0, h, hbar, mK
import numpy as np
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

factor_EF = 15 # kHz
factor_ell_d = 102*a0 # m
factor_A_B = np.sqrt(0.308) # Blackman pulse area correction
factor_trf = 10 # us, pulse time for omega(R)
factor_R = [1, 1e4] # plotted range

kF = np.sqrt(2*mK*h*factor_EF*1e3)/hbar # 1/m

def detuning_factor(R):
	nu = purity_detuning(factor_trf, R, 'Blackman', EF=factor_EF) # kHz
	return kF*factor_ell_d*(nu/factor_EF)**(3/2)*(1 + nu/nu_a)/(factor_A_B**2*np.sqrt(2))

fig_factor, ax = plt.subplots(figsize=(fig_width, 5/10*fig_width))
xx = np.geomspace(*factor_R, 300)
ax.plot(xx, detuning_factor(xx), '-', color=okabe_ito['vermillion'])
ax.set(xscale='log', xlim=factor_R, ylim=[0, None], xlabel='Signal purity $R$',
	   ylabel=r'$\frac{\Omega_{23,\mathrm{HFT, Blackman}}^2}{\Omega_{23, \mathrm{d, Square}}^2}$')
save_fig(fig_factor, 'detuning_factor_vs_purity', Save)

print(f'kF = {kF:.4g} 1/m, kF ell_d = {kF*factor_ell_d:.4f}')
for R in [1, 10, 100, 1000, 10000]:
	print(f'R = {R}: omega/2pi = {purity_detuning(factor_trf, R, "Blackman", EF=factor_EF):.1f} kHz, factor = {detuning_factor(R):.3g}')

plt.show()
