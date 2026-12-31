# -*- coding: utf-8 -*-
"""
Dimer saturation curves, with their linear response
"""
from thesis_common import sat_path, fig_width, save_fig, yaxis_labels
from thesis_saturation import add_T_colorbar, plot_saturation, sat_xlabel
import os
import pandas as pd
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

# dimer saturation curves to plot. 2025-03-06_C_e.dat (0.95 T_F) is left out, since its
# transfer is only about 0.03
dimer_sat_files = ['2025-02-13_J_e.dat', '2025-02-13_S_e.dat', '2025-02-14_C_e.dat']

# dimer. Transfer is half of the fractional state 2 (c5) loss, as in alpha_scale in thesis_common.py
fits = pd.DataFrame(pd.read_pickle(os.path.join(sat_path, 'dimer_saturation_curves.pkl')))
fits = fits[fits['file'].isin(dimer_sat_files)].sort_values('ToTF')
fits = fits.assign(popt=fits['popt_b'], pcov=fits['pcov_b'])
print('\nDimer saturation curves')
fig_dimer_sat, ax = plt.subplots(figsize=(fig_width, 6/10*fig_width))
plot_saturation(ax, fits, 'c5_transfer')
add_T_colorbar(fig_dimer_sat, ax=ax)
ax.set(xlabel=sat_xlabel, ylabel=yaxis_labels['transfer'], ylim=[-0.01, 0.25],
	   xlim=[-300, 14000])
save_fig(fig_dimer_sat, 'dimer_saturation_curves', Save)

plt.show()
