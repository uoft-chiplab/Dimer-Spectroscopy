# -*- coding: utf-8 -*-
"""
The Fermi-Dirac lineshape by itself, without the convolution, for both definitions of ls_FD_type
"""
from thesis_common import okabe_ito, fig_width, save_fig
from thesis_lineshape import FD_spectrum, ls_ToTF
import numpy as np
import matplotlib.pyplot as plt

Save = False # save the figure in figures/

ls_FD_color = okabe_ito['blue'] # corrected lineshape

# lineshape by itself, without the convolution, for both definitions
FD_labels = {'original':'Original', 'pair energy':'Corrected'}
fig_FD, ax = plt.subplots(figsize=(fig_width, 6/10*fig_width))
xx = np.linspace(-3, 0.5, 3501)
for FD_type, ls, color in zip(['original', 'pair energy'], ['-', '--'], ['black', ls_FD_color]):
	yy = FD_spectrum(xx, ls_ToTF, FD_type)
	yy = yy/np.trapezoid(yy, xx)
	print(f'FD lineshape, {FD_type}: peak at {xx[np.argmax(yy)]:.2f} EF, mean {np.trapezoid(xx*yy, xx):.2f} EF')
	ax.plot(xx, yy, ls, color=color, label=FD_labels[FD_type])
ax.set(xlabel=r'Detuning from threshold $\tilde{\omega} - \tilde{\omega}_0$ [$E_F$]',
	   ylabel='FD lineshape [$1/E_F$]', xlim=[xx[0], xx[-1]], ylim=[0, None])
ax.legend(frameon=False, loc='upper left')
save_fig(fig_FD, 'dimer_FD_lineshape', Save)

plt.show()
