# -*- coding: utf-8 -*-
"""
HFT saturation curves, with their linear response
"""
from thesis_common import fig_width, save_fig
from thesis_saturation import (HFT_sat_detuning, HFT_ylabel, add_T_colorbar, load_HFT_fits, plot_saturation,
							   sat_xlabel)
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

fits = load_HFT_fits()
print(f'\nHFT saturation curves at {HFT_sat_detuning} kHz detuning')
fig_HFT_sat, ax = plt.subplots(figsize=(fig_width, 6/10*fig_width))
plot_saturation(ax, fits, 'transfer')
add_T_colorbar(fig_HFT_sat, ax=ax)
ax.set(xlabel=sat_xlabel, ylabel=HFT_ylabel, ylim=[-0.02, 0.9],
	   xlim=[-50, 2500])
save_fig(fig_HFT_sat, 'HFT_saturation_curves', Save)

plt.show()
