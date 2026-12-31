# -*- coding: utf-8 -*-
"""
b+c to ac dimer projection spectra
"""
from thesis_common import (okabe_ito, fig_width, spins, load_loss, make_styles, outside, save_fig,
						   yaxis_labels, yaxis_signs)
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

bc_file = '2023-10-03_E_e.dat'
bc_resonance = [48.8025, 48.8415] # shots outside of this range are bg

# y axis:
#	'loss': negative signal (N-N_bg)/N_bg, labelled Dimer loss
#	'transfer': positive signal (N_bg-N)/N_bg, labelled Dimer transfer alpha_d
bc_yaxis = 'loss'

colors = [okabe_ito['vermillion'], okabe_ito['blue']]

# initial state is b+c, so c9 counts b and c5 counts c
bc_labels = {'c9':r'$|2\rangle$', 'c5':r'$|3\rangle$'}
bc_scale = {'c9':1, 'c5':1} # multiplies the fractional loss of each state

styles = make_styles(colors)
sign = yaxis_signs[bc_yaxis]
fig_bc, ax = plt.subplots(figsize=(fig_width, 7/10*fig_width))
data = load_loss('bc_to_ac', bc_file, 'freq', lambda x: outside(x, bc_resonance))
for spin, sty in zip(spins, styles):
	ax.errorbar(data['freq'], sign*bc_scale[spin]*data['loss_'+spin],
			 yerr=bc_scale[spin]*data['em_loss_'+spin],
			 label=bc_labels[spin], ms=4, **sty)
ax.axhline(0, color='gray', linestyle='--', linewidth=0.5)
ax.set(xlabel='Frequency [MHz]', ylabel=yaxis_labels[bc_yaxis])
ax.legend(frameon=False, loc='lower right' if bc_yaxis == 'loss' else 'upper right')
save_fig(fig_bc, 'bc_to_ac_loss', Save)

plt.show()
