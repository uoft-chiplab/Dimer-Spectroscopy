# -*- coding: utf-8 -*-
"""
Functions shared by the dimer and HFT saturation curve plots. It does not make any plots.
"""
from thesis_common import sat_path, sat_cmap, sat_norm, make_styles
import os
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import to_hex

# all HFT saturation curves at this detuning in kHz are plotted
HFT_sat_detuning = 100

def saturation(x, A, x0):
	return A*(1-np.exp(-x/x0))

def plot_saturation(ax, fits, yname, talk=True):
	"""
	Plot transfer vs. rf power for each row of fits, with the saved saturation fit (solid)
	and its low power limit, i.e. the linear response (dashed). Colors show T/TF.
	"""
	sat_colors = [to_hex(sat_cmap(sat_norm(ToTF))) for ToTF in fits['ToTF']]
	for (_, fit), sty, color in zip(fits.iterrows(), make_styles(sat_colors), sat_colors):
		A, x0 = fit['popt']
		e_A, e_x0 = np.sqrt(np.diag(fit['pcov']))
		if talk:
			print(f"  {fit['file']}, T/TF = {fit['ToTF']:.3f}: A = {A:.3f} +/- {e_A:.3f}, x0 = {x0:.0f} +/- {e_x0:.0f} kHz^2")
		df = fit['df']
		xx = np.linspace(0, df['OmegaR2'].max(), 500)
		ax.errorbar(df['OmegaR2'], df[yname], yerr=df['em_'+yname], ms=3, **sty)
		ax.plot(xx, saturation(xx, A, x0), '-', color=color)
		ax.plot(xx, A/x0*xx, '--', color=color)

def add_T_colorbar(fig, **kwargs):
	fig.colorbar(ScalarMappable(sat_norm, sat_cmap), label='$T/T_F$', **kwargs)

sat_xlabel = r'$\Omega_{23}^2/(2\pi)^2$ [kHz$^2$]'
HFT_ylabel = r'HFT transfer $\alpha_{\mathrm{HFT}}$'

def load_HFT_fits():
	""" saved HFT saturation fits at HFT_sat_detuning, from low to high T/TF """
	fits = pd.DataFrame(pd.read_pickle(os.path.join(sat_path, '100kHz_saturation_curves.pkl'))
						+ pd.read_pickle(os.path.join(sat_path, 'various_ToTF_saturation_curves.pkl')))
	return fits[fits['detuning'] == HFT_sat_detuning].sort_values('ToTF')
