# -*- coding: utf-8 -*-
"""
Signal purity: detuning needed for a purity R vs. pulse time
"""
from thesis_common import fig_width, nu_a, sat_cmap, save_fig
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

# signal purity: detuning needed for a purity R, vs. pulse time
purity_EF = 15 # kHz
purity_C = 2 # dimensionless contact, C/(N kF)
purity_R = np.arange(1, 21) # one line for each
purity_R_solid = 10 # drawn solid, and the others dotted
purity_trf = [1, 1000] # us, range of pulse times
purity_omegaa = nu_a # kHz, upper dashed line. HFT rollover, 1.83 MHz

def purity_detuning(trf, R):
	""" detuning omega/2pi in kHz for a pulse time in us: omega/EF = 2 pi^2 (tau_F/trf)^2 (R/C)^2 """
	tau_F = 1e3/(2*np.pi*purity_EF) # us, hbar/EF
	return purity_EF*2*np.pi**2*(tau_F/trf)**2*(R/purity_C)**2

fig_purity, ax = plt.subplots(figsize=(fig_width, 6/10*fig_width))
xx = np.geomspace(*purity_trf, 200)
purity_norm = Normalize(purity_R.min(), purity_R.max())
for R in purity_R:
	ax.plot(xx, purity_detuning(xx, R), '-' if R == purity_R_solid else ':', color=sat_cmap(purity_norm(R)))
for y, label in [(purity_EF, '$E_F$'), (purity_omegaa, r'$\omega_a$')]:
	ax.axhline(y, ls='--', color='black', lw=1)
	ax.text(0.98*purity_trf[1], 1.1*y, label, ha='right', va='bottom')
ax.set(xscale='log', yscale='log', xlim=purity_trf, ylim=[1, 1e4],
	   xlabel=r'Pulse time $t_\mathrm{rf}$ [$\mu$s]', ylabel=r'Detuning $\omega$ [kHz]')
fig_purity.colorbar(ScalarMappable(purity_norm, sat_cmap), ax=ax, label='$R$', 
                    #ticks=[1, 4, 7, 10]
					)
save_fig(fig_purity, 'signal_purity', Save)

plt.show()
