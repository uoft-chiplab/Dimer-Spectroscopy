# -*- coding: utf-8 -*-
"""
HFT saturation curves, as in HFT_saturation_curves.py, with a zoom-in as an inset
"""
from thesis_common import fig_width, save_fig
from thesis_saturation import HFT_ylabel, add_T_colorbar, load_HFT_fits, plot_saturation, sat_xlabel
import numpy as np
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

# region shown in the inset
HFT_zoom_xlim = [0, 600]
HFT_zoom_ylim = [0, 0.25]

fits = load_HFT_fits()
fig_HFT_inset, ax = plt.subplots(figsize=(1.2*fig_width, 0.8*fig_width))
plot_saturation(ax, fits, 'transfer', talk=False)
add_T_colorbar(fig_HFT_inset, ax=ax, pad=0.02)
ax.set(xlabel=sat_xlabel, ylabel=HFT_ylabel, xlim=[-50, 2500], ylim=[0, 0.9])
ax.set_yticks(np.arange(0, 0.9, 0.2))
# ax.axhline(0, color='black', linestyle='-', linewidth=0.5, zorder=1)
zoom_ax = ax.inset_axes([0.52, 0.08, 0.4, 0.25])
zoom_ax.yaxis.tick_right() # keeps the tick labels clear of the connecting lines
zoom_ax.yaxis.set_ticks_position('both')
zoom_ax.tick_params(labelleft=False, labelright=True)
plot_saturation(zoom_ax, fits, 'transfer', talk=False)
zoom_ax.set(xlim=HFT_zoom_xlim, ylim=HFT_zoom_ylim, yticks=np.arange(0, 0.25,0.1))
# mark_zoom(fig_HFT_inset, ax, zoom_ax, 'right')
save_fig(fig_HFT_inset, 'HFT_saturation_curves_inset', Save)

plt.show()
