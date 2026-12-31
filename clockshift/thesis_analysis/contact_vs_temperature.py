# -*- coding: utf-8 -*-
"""
Contact vs. temperature, remade from panel (a) of the manuscript Fig. 3 (Figures/Fig3.py). The settings for the
thermometry, errors, bins and colors are in thesis_contact.py, since dimer_weight_vs_contact.py uses them too
"""
from thesis_common import fig_width, save_fig
from thesis_contact import (contact_interpolation, contact_label, contact_points, e_ac_loss, e_sys_C,
							fig3_colors, fig3_rc, fig3_suffix, fig3_thermometry, plot_points, points_ToTF,
							runs, sty_C)
import numpy as np
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

# theory, with the systematic error of the measured contact as a band
xx = np.linspace(0.9*runs['ToTF'].min(), 1.1*runs['ToTF'].max(), 100)
yy = contact_interpolation(xx)
e_yy = yy*np.hypot(e_sys_C, e_ac_loss(xx))

with plt.rc_context(fig3_rc):
	fig_contact, ax = plt.subplots(figsize=(fig_width, 5/10*fig_width))
	ax.fill_between(xx, yy - e_yy, yy + e_yy, color=fig3_colors[0], alpha=0.3, lw=0)
	ax.plot(xx, yy, '--', color=fig3_colors[0]) # trap-averaged theory
	# label on the side of the band without points, along the slope of the theory around it
	above = fig3_thermometry == 'reanalyzed'
	x_text, dx = 0.52 if above else 0.42, 0.09
	slope = (contact_interpolation(x_text + dx) - contact_interpolation(x_text - dx))/(2*dx)
	ax.text(x_text, np.interp(x_text, xx, yy + e_yy) + 0.06 if above else np.interp(x_text, xx, yy - e_yy) - 0.06,
			'Trap-averaged pred.', color=fig3_colors[0],
			ha='center', va='bottom' if above else 'top', rotation_mode='anchor', rotation=np.degrees(np.arctan(slope)),
			transform_rotates_text=True)
	plot_points(ax, contact_points, points_ToTF, sty_C, 'lower left')
	ax.set(xlabel=r'Temperature $T/T_F$', ylabel=contact_label, xlim=[0.2, 0.60 if above else 0.85])
save_fig(fig_contact, 'contact_vs_temperature' + fig3_suffix, Save)

plt.show()
