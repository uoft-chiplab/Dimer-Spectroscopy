# How the Fermi-Dirac dimer lineshape is calculated

This describes the lineshape fitted to the scaled dimer spectrum in `thesis_plots.py`
(`FD_spectrum`, `convolved_lineshape` and `fit_lineshape`). See `FD_lineshape_note.md` for the
error in the older `lsFD` version.

## Idea

The rf pulse turns a pair of free atoms into a dimer. A pair with relative kinetic energy $E$ has
that much more energy than a pair at rest, so it needs a photon with $E$ less energy. The spectrum
is then the distribution of pair energies in the gas, reversed and starting at a threshold
$\tilde\omega_0$, where the pair has no relative motion.

Energies are in $E_F$, momenta in $k_F$, and temperature is $t = T/T_F$.

## 1. Relative momentum of pairs in the trap

For an ideal Fermi gas in a harmonic trap, with position $r$ in Thomas-Fermi radii,

$$f(k, r) = \frac{1}{e^{(k^2 + r^2 - \mu)/t} + 1}, \qquad
3\int_0^\infty \frac{\epsilon^2 \, d\epsilon}{e^{(\epsilon-\mu)/t} + 1} = 1,$$

where the second equation sets $\mu$. For two atoms at the same position, with total momentum
$\mathbf{K}$ and relative momentum $\mathbf{q} = (\mathbf{k}_1 - \mathbf{k}_2)/2$,

$$P(q) \propto q^2 \int r^2 dr \int d^3K \;
f\left(\left|\tfrac{\mathbf{K}}{2} + \mathbf{q}\right|, r\right)
f\left(\left|\tfrac{\mathbf{K}}{2} - \mathbf{q}\right|, r\right).$$

The code does not compute this. It uses the tables of $P(q)$ in `clockshift/pwave_fd_interp.py`
(`distRAv`, from Ben Olsen). A Monte Carlo of the expression above reproduces them. For
$T/T_F = 0.34$, the spectra from the 0.30 and 0.40 tables are averaged with weights 0.6 and 0.4.

## 2. Convert momentum to energy

With reduced mass $m/2$, the pair energy is $\hbar^2q^2/m = 2q^2$ in $E_F$. Using
$P(q)\,dq = P(E)\,dE$ and $dE \propto q\,dq$,

$$S(-E) \propto \frac{P(q)}{q}, \qquad q = \sqrt{E/2}.$$

$S$ is zero above threshold, rises as $\sqrt{E}$ just below it, and has a long tail to lower
frequency. At $T/T_F = 0.34$ it peaks at $-0.24\,E_F$ and has a mean of about $-0.65\,E_F$.

## 3. Convolve with a Gaussian

$S$ is normalized to unit area and convolved numerically with a unit-area Gaussian:

$$L(x) = \int S(x') \, \frac{e^{-(x-x')^2/2\sigma^2}}{\sqrt{2\pi}\,\sigma} \, dx',
\qquad \sigma = 0.25\,E_F.$$

The grid runs over $\pm 8\,E_F$ in steps of $0.005\,E_F$. The Gaussian stands in for all other
broadening. Its width is empirical: it is the best fit to this data, not calculated.

## 4. Fit

$$\widetilde\Gamma(\tilde\omega) = A \, L(\tilde\omega - \tilde\omega_0)$$

Only $A$ and $\tilde\omega_0$ are free. $A$ is the area of the spectrum, and $\tilde\omega_0$ is the
threshold, not the peak. For 2024-07-17_J, $A = 13.1(6) \times 10^{-3}\,E_F$ and
$\tilde\omega_0 = -299.58(3)\,E_F$, or $-3.9844(4)$ MHz.

## High temperature limit

At high temperature the Fermi-Dirac distribution becomes Maxwell-Boltzmann (MB), and step 2 gives

$$S_{MB}(-E) \propto \sqrt{E}\,e^{-E/t}.$$

This is `lsMB_fixedEb` in `clockshift/acdimer_lineshape_fit_working.py`, with its width set to the
temperature. It is fitted for comparison (`MB_spectrum`) with the same $t = 0.34$ and $\sigma$.

| Lineshape | Mean pair energy ($E_F$) | $\tilde\omega_0$ (MHz) | Reduced chi^2 |
|---|---|---|---|
| Fermi-Dirac | 0.65 | -3.9844(4) | 0.60 |
| Maxwell-Boltzmann | 0.51 | -3.9858(3) | 0.58 |

The MB mean is lower because it leaves out the extra energy from Pauli blocking.

## Assumptions

- The atoms are non-interacting. The gas is strongly interacting at 202.14 G, so this is the
  weakest assumption.
- The rf coupling does not depend on the pair energy.
- The two spin states have the same density and temperature.
- The two atoms are at the same position, so pairs are weighted by density squared.
