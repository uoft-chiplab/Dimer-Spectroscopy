# How the Fermi-Dirac dimer lineshape is calculated

This describes the lineshape fitted to the scaled dimer spectrum in `dimer_scaled_spectrum.py`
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

where the second equation sets $\mu$.

This is the usual $1/(e^{(E-\mu)/k_BT} + 1)$. In a trap, the energy of an atom is kinetic plus
potential,

$$E = \frac{\hbar^2k^2}{2m} + \frac{1}{2}m\omega^2r^2.$$

Dividing by $E_F = \hbar^2k_F^2/2m = \frac{1}{2}m\omega^2R_{TF}^2$, which defines both $k_F$ and the
Thomas-Fermi radius $R_{TF}$, gives

$$\frac{E}{E_F} = \left(\frac{k}{k_F}\right)^2 + \left(\frac{r}{R_{TF}}\right)^2
\;\rightarrow\; k^2 + r^2, \qquad \frac{k_BT}{E_F} = t,$$

so $(E-\mu)/k_BT = (k^2 + r^2 - \mu)/t$, with $\mu$ also in $E_F$. If the trap frequencies differ,
each axis is scaled by its own $R_{TF}$ and the result is the same.

Treating $k$ and $r$ as independent is the local density approximation, valid when
$E_F \gg \hbar\omega$. Grouping the terms as $k^2 - (\mu - r^2)$ shows what it means: at each
position the gas is a uniform Fermi gas with local chemical potential $\mu(r) = \mu - r^2$, highest
at the trap centre.

The equation for $\mu$ says that the atoms add up to $N$ per spin state. The $\epsilon^2$ is the
density of states of a 3D harmonic trap, $\epsilon^2/2(\hbar\omega)^3$, and the 3 comes from
$E_F = (6N)^{1/3}\hbar\omega$.

For two atoms at the same position, with total momentum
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

## Why it has this shape

**The distribution itself.** Two identical fermions cannot share a state, so $f$ can never exceed 1.
At $T = 0$ the atoms fill every state up to the Fermi energy and none above it, so $f$ is a step.
Temperature can only move atoms within about $t$ of the step, because deeper atoms have no empty
states nearby. The step becomes a smooth edge of width about $t$. Far above the edge $f \ll 1$, the
exclusion no longer matters, and $f \to e^{-(\epsilon-\mu)/t}$, the Maxwell-Boltzmann result.

At $T/T_F = 0.34$ we are in between. From the equation in step 1, $\mu = 0.63\,E_F$, so at the trap
centre $f = 0.86$ at $k = 0$ and $0.25$ at $k = k_F$. The states are still nearly full at low
momentum, but the edge is very smooth.

**The spectrum.** Each feature of $S$ comes from a different part of this:

- **Sharp edge at threshold.** Pair energy cannot be negative, so there is nothing above threshold.
- **$\sqrt{E}$ rise.** The number of relative momentum states near $q$ grows as $q^2 dq$, which is
  $\sqrt{E}\,dE$. This is only phase space and is the same for any gas. Few pairs are nearly at rest,
  so the spectrum starts from zero even though low momentum states are the fullest.
- **Peak at $-0.24\,E_F$.** This is where the growing number of states is balanced by the falling
  occupation.
- **Tail to low frequency.** Fast pairs need atoms from the thermal edge of $f$. Well past the edge,
  $S \to \sqrt{E}\,e^{-E/t}$. At moderate $E$ the tail falls more slowly than this (as about
  $\sqrt{E}\,e^{-2.2E}$ for $E$ between 0.5 and 1, against $e^{-2.9E}$ for MB), because the filled
  states at low momentum push atoms to higher momentum.
- **No visible Fermi edge.** Even at $T = 0$ the step in $f$ would not give a step in $S$. Pairs have
  many combinations of $\mathbf{k}_1$ and $\mathbf{k}_2$ for the same $q$, and the local Fermi
  momentum falls from the centre of the trap to its edge. Both smear the step out.

**The mean energy.** At $T = 0$, exclusion alone gives a mean pair energy of $0.44\,E_F$, where a
classical gas would have zero. At $T/T_F = 0.34$ the mean is $0.65\,E_F$, compared with the classical
$\tfrac{3}{2}t = 0.51\,E_F$. The difference is the extra energy from Pauli exclusion, and it is why
the Fermi-Dirac spectrum is wider than the Maxwell-Boltzmann one.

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

## Spectral weight

The dimer spectral weight, as a fraction of the total, is twice the area of the spectrum:

$$I_d = 2\int \widetilde\Gamma \, d\tilde\omega = 2A.$$

The 2 is there because $\widetilde\Gamma$ of the full spectrum integrates to 1/2 (`sum_rule` in
`clockshift/HFT_dimer_bg_analysis.py`). For 2024-07-17_J this gives $I_d = 0.026(1)$. The error is
from the fit only. There is no saturation correction, and the value depends on the background used
for $\widetilde\Gamma$, which here is the off-resonant shots of the same run.

For a short square pulse on resonance, the pulse sets the linewidth. The spectrum is then a sinc^2
with area $\widetilde\Gamma/(t_{rf} E_F/h)$, where $\widetilde\Gamma$ is the peak value, so

$$I_d = \frac{2\,\widetilde\Gamma}{t_{rf} E_F/h} = \frac{4\alpha}{\Omega_{23}^2 t_{rf}^2}.$$

This is the form in `HFT_dimer_bg_analysis.py` and `Figures/Fig2.py`. It should not be used for this
640 us pulse, where the motion of the atoms sets the linewidth. It would give about 0.003.
`clockshift/spectralweight_vs_pulsetime.py` leaves out the 2, so its `spectral_weight` is $I_d/2$.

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
