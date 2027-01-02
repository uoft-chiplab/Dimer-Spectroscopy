# Square and Blackman pulse spectra

This is about the figures made by `pulse_spectra.py`: `pulse_spectra_unnormalized` (or `pulse_spectra`, with
normalized spectra), which has four panels, `pulse_signal_purity`, and `envelope_signal_purity`. Panels (a) and (b) compare a square and a Blackman pulse with
the same length $T = 10\ \mu$s and the same peak amplitude: (a) the amplitude vs. time, and (b) the squared
Fourier transform vs. frequency.

## Summary

- The square pulse has the narrower peak, but large sidelobes. The highest is 4.7% of the peak.
- The Blackman pulse has a peak about 1.8 times wider, with almost no sidelobes. The highest is
  $1.5\times10^{-7}$ of the peak.
- For the same peak amplitude and length, the Blackman has 18% of the peak $|W|^2$ of the square pulse, and 31%
  of its total.

## Pulses

For $0 \le t \le T$, and zero outside:

$$\Omega_\mathrm{sq}(t) = \Omega_0, \qquad
\Omega_\mathrm{B}(t) = \Omega_0\left[a_0 - a_1\cos\left(\frac{2\pi t}{T}\right) + a_2\cos\left(\frac{4\pi t}{T}\right)\right]$$

$t$ and $T$ are both in seconds, so the arguments of the cosines have no units. The two cosines go through one
and two periods during the pulse, so their frequencies are $1/T$ and $2/T$. $\Omega$ has the units of $\Omega_0$, rad/s.

The coefficients are $a_0 = 0.42659$, $a_1 = 0.49656$ and $a_2 = 0.076849$, from `ChipBlackman` in `library.py`.
This is the pulse that the lab's pulse generation script makes. It is slightly different from the common
Blackman (0.42, 0.5, 0.08). In particular it starts and ends at 0.7% of the peak and not at zero.

$T$ is the full length of both pulses, from start to end. It is the same as the
pulse time $t_\mathrm{rf}$. The Blackman is only above half of its peak for part of that.

## Fourier transforms

The amplitude is the envelope of the rf, without the carrier, so $\nu$ is the detuning from the carrier in
ordinary frequency, $\nu = \omega/2\pi$. For unit peak amplitude,

$$W(\nu) = \int_0^T \frac{\Omega(t)}{\Omega_0}\,e^{-2\pi i \nu t}\,dt$$

The limits are 0 and $T$ because the pulse is zero outside. The integral is over $t$ in seconds, so $W$ has units
of time.

With $\mathrm{sinc}(x) = \sin(\pi x)/(\pi x)$, and leaving out a phase $e^{-i\pi\nu T}$ that does not affect $|W|^2$:

$$W_\mathrm{sq}(\nu) = T\,\mathrm{sinc}(\nu T)$$

$$W_\mathrm{B}(\nu) = T\left\{a_0\,\mathrm{sinc}(\nu T)
+ \frac{a_1}{2}\left[\mathrm{sinc}(\nu T-1) + \mathrm{sinc}(\nu T+1)\right]
+ \frac{a_2}{2}\left[\mathrm{sinc}(\nu T-2) + \mathrm{sinc}(\nu T+2)\right]\right\}$$

The phase is there because the pulse is centered at $t = T/2$ and not at $t = 0$. This is also why $a_1$ has a minus
sign in the pulse but a plus sign here: measured from the center, with $t = T/2 + t'$, the first cosine is
$-a_1\cos(2\pi t/T) = +a_1\cos(2\pi t'/T)$. The second cosine keeps its sign.

Each cosine adds two copies of the sinc, shifted by $\pm n/T$ in $\nu$, where $n/T$ is the frequency of the cosine.
For example, $\mathrm{sinc}(\nu T - 1) = \mathrm{sinc}[(\nu - 1/T)\,T]$ is centered at $\nu = 1/T$. Their sidelobes nearly cancel those of the first
term, which is why the Blackman sidelobes are so small. The cost is a wider peak.

The Blackman formula was checked against a numerical integral of `ChipBlackman`. It also agrees with
`BlackmanFourier2` in `library.py`, which is $|W_\mathrm{B}|^2/2\pi$ for $T = 1$, as a function of $\omega T$.

## Comparison

| | Square | Blackman | Square, 10 us | Blackman, 10 us |
|---|---|---|---|---|
| Peak, $\lvert W(0)\rvert^2$ | $T^2$ | $0.182\,T^2$ | 100 us^2 | 18.2 us^2 |
| Full width at half maximum of $\lvert W\rvert^2$ | $0.886/T$ | $1.609/T$ | 89 kHz | 161 kHz |
| First zero | $1/T$ | $3/T$ | 100 kHz | 300 kHz |
| Highest sidelobe / peak | 0.047 (-13 dB) | $1.5\times10^{-7}$ (-68 dB) | | |
| Total, $\int\lvert W\rvert^2 d\nu$ | $T$ | $0.308\,T$ | 10 us | 3.08 us |
| Fraction of the total between the first zeros | 90.3% | 99.9998% | | |

All frequencies go as $1/T$, so a 200 us Blackman, as in the HFT data, has a width of 8 kHz.

## Zeros and sidelobes

Every sinc in $W_\mathrm{B}$ is shifted by a whole number, so they share a factor $\sin(\pi\nu T)$. With $y = \nu T$,

$$W_\mathrm{B} = T\,\frac{\sin(\pi y)}{\pi}\,
\frac{4a_0 + (4a_1 - 5a_0 - a_2)\,y^2 + (a_0 - a_1 + a_2)\,y^4}{y\,(y^2-1)(y^2-4)}$$

- The sine is zero at every whole number, as for the square pulse. The denominator cancels the zeros at $y = 0$,
  $\pm1$ and $\pm2$, which leaves the wide central peak.
- The numerator is quadratic in $y^2$, and adds two more zeros on each side, at $y = 3.50$ and $4.50$.

The Blackman therefore has two sidelobes for one of the square pulse between $y = 3$ and 5 (300 to 500 kHz for
10 us), and one for one after that. The extra zeros are where the first two sidelobes would be about highest, which
is how these coefficients keep them small.

The common Blackman (0.42, 0.5, 0.08) has $a_0 - a_1 + a_2 = 0$, so it has only one extra zero, at $y = 3.06$. This is
almost on top of the one at 3, so there is no visible doubling, and its first sidelobes are higher.

The two Blackmans can be swapped with `pulse_Blackman`:

| | Exact (lab pulse) | Common |
|---|---|---|
| $a_0, a_1, a_2$ | 0.42659, 0.49656, 0.076849 | 0.42, 0.5, 0.08 |
| Peak, $\lvert W(0)\rvert^2$ | $0.182\,T^2$ | $0.176\,T^2$ |
| Full width at half maximum | $1.609/T$ | $1.644/T$ |
| Highest sidelobe / peak | $1.5\times10^{-7}$ (-68 dB) | $1.5\times10^{-6}$ (-58 dB) |
| Total, $\int\lvert W\rvert^2 d\nu$ | $0.308\,T$ | $0.305\,T$ |
| Sidelobes far away | $1/\nu^2$ | $1/\nu^6$ |
| Signal purity at 400 kHz (cut, 10 us) | $7\times10^6$ | $7\times10^4$ |
| Signal purity at 1000 kHz (cut, 10 us) | $1\times10^5$ | $1\times10^6$ |

The common one falls faster because it starts and ends at zero. All other numbers in this note are for the exact one.

## Relation to the transfer

For weak pulses, the transfer of a single narrow transition at detuning $\nu$ is

$$P(\nu) = \frac{\Omega_0^2}{4}\,|W(\nu)|^2$$

with $\Omega_0$ in rad/s. This is only for $P \ll 1$. Stronger pulses need the full Rabi solution.

The pulse length is inside $W$, which is proportional to $T$. Written out for the square pulse,

$$P_\mathrm{sq}(\nu) = \frac{(\Omega_0 T)^2}{4}\,\mathrm{sinc}^2(\nu T)$$

and for the Blackman the sinc is replaced by the curly bracket in $W_\mathrm{B}$, so on resonance
$P_\mathrm{B}(0) = a_0^2\,(\Omega_0 T)^2/4$. $\Omega_0 T$ is the area of the square pulse in radians, so $P$ has no units.
The time $t$ does not appear because it is integrated over: $P$ is the transfer after the whole pulse.

For a spectrum that is broad compared to $1/T$, the transfer depends on $\int|W|^2 d\nu$ instead. This is
proportional to $T$, so the transfer goes as $\Omega_0^2 T$ and not $\Omega_0^2 T^2$. This is why the scaled transfer
$\widetilde\Gamma$ is divided by only one factor of the pulse time.

The two ratios between the pulses are the pulse area corrections used elsewhere (`data_class.py`):

- **Narrow transition** (compared to $1/T$): the transfer depends on the peak, $a_0^2 = 0.182$. The effective
  Rabi frequency is $a_0 = 0.43$ times the peak one, the "0.42 if short".
- **Broad spectrum** (compared to $1/T$): all of $|W|^2$ contributes, so the transfer depends on the total,
  $\int(\Omega/\Omega_0)^2 dt/T = a_0^2 + a_1^2/2 + a_2^2/2 = 0.308$. The effective Rabi frequency is
  $\sqrt{0.308} = 0.56$ times the peak one, the "sqrt(0.31) if long".

The sidelobes matter when a weak signal is measured far from a strong resonance. Those of the square pulse only
fall as $1/\nu^2$, with an average of $1/(2\pi^2 \nu^2T^2)$ of the peak. At 600 kHz that is still about
$1.4\times10^{-3}$ for 10 us.

## Effect on a spectrum with a high frequency tail

Panel (c) shows an artificial spectrum before and after convolution with 10 us and
200 us pulses:

$$S(\nu) = \frac{1}{1 + (2\nu/E_F)^2}\ \ (\nu \le \nu_0), \qquad S(\nu) = A\,\frac{\nu^{-3/2}}{1 + \nu/\nu_a}\ \ (\nu > \nu_0)$$

The tail goes as $\nu^{-3/2}$ well below $\nu_a$ and as $\nu^{-5/2}$ well above it, from the final state
interactions. This is the same form as in `HFT_analysis.py`. The rollover is at the zero-range binding energy of
the 13 dimer,

$$\hbar\omega_a = \frac{\hbar^2}{m a_{13}^2}$$

with $a_{13} = 167.6\,a_0\,[1 - 7.2/(B - 224.2)] = 222.3\,a_0$ at $B = 202.14$ G, as in `thesis_contact.py`. This gives
$\nu_a = \omega_a/2\pi = 1.83$ MHz. The effective range is left out. The measured binding energy is 3.98 MHz, and `HFT_analysis.py`
uses that (`Eb`) for its rollover. With 1.83 MHz the tail is already 18% lower at 400 kHz and 35% lower at 1 MHz.

The Lorentzian has a full width at half maximum of $E_F = 15$ kHz. If its area is 1/2, as for $\widetilde\Gamma$, the tail for a
contact $\widetilde{C}$ is $\widetilde{C}/(2\sqrt{2}\,\pi^2)\,\tilde\omega^{-3/2}/(1 + \nu/\nu_a)$, which sets $A$. The contact is
$\widetilde{C} = 1.8$. The tail starts at $\nu_0 = 13.1$ kHz (close to $\sqrt{3}E_F/2$), where it has the same log slope as the
Lorentzian. With $\widetilde{C} = 1.80$ the values are also the same. For any other contact there is a step, e.g. 11% for 2.0. $R$ with the
cut Lorentzian is proportional to $\widetilde{C}$.

The convolution uses $|W|^2$ divided by its area, so the pulses are compared for the same transfer from a flat
spectrum. A 200 us pulse is narrow compared to $E_F$ (4.4 kHz for the square, 8.0 kHz for the Blackman), so those
curves almost follow the original spectrum. Panel (d) is the ratio of $|W|^2$ for the same peak amplitude, not normalized. It diverges at 100 and
200 kHz, where the square pulse has zeros and the Blackman does not. Far away it approaches
$(a_0 - a_1 + a_2)^2 = 4.7\times10^{-5}$, from the small step at the ends of the Blackman. The dashed
lines are the zeros that only the Blackman has, at $\nu T = 3.5$ and 4.5 (3.06 for the common one). The dashed line in
panel (c) is at $E_F$, close to $\nu_0$, and separates the resonant part ("Res.") from the tail ("HFT").

`pulse_signal_purity` is the transfer from the tail divided by the transfer from the resonant part, each convolved:

$$R(\nu) = \frac{(S_\mathrm{HFT} * |W|^2)(\nu)}{(S_\mathrm{res} * |W|^2)(\nu)}$$

$S_\mathrm{HFT}$ is the tail above $\nu_0$, and $S_\mathrm{res}$ is the Lorentzian below $\nu_0$ ("cut"). They add up to
$S$, and far above $\nu_0$ the resonant part is only there because of the pulse. This choice matters. With
`purity_cut_Lorentzian = False`, $S_\mathrm{res}$ is the whole Lorentzian ("full"). It has its own $1/\nu^2$ wing, which
is there without any pulse and limits $R$ for the Blackman:

| Pulse | $R$ at | Square, cut | Blackman, cut | Square, full | Blackman, full |
|---|---|---|---|---|---|
| 10 us | 50 kHz | 0.49 | 0.30 | 0.35 | 0.24 |
| 10 us | 100 kHz | 9.0 | 0.53 | 1.4 | 0.38 |
| 10 us | 200 kHz | 9.7 | 6.5 | 1.8 | 1.6 |
| 10 us | 400 kHz | 11 | $6.6\times10^{6}$ | 2.2 | 3.4 |
| 10 us | 1000 kHz | 12 | $1.2\times10^{5}$ | 2.7 | 4.3 |
| 200 us | 50 kHz | 18 | $2.2\times10^{5}$ | 1.4 | 1.5 |
| 200 us | 100 kHz | 24 | $1.8\times10^{5}$ | 1.8 | 2.0 |
| 200 us | 200 kHz | 32 | $2.1\times10^{5}$ | 2.4 | 2.7 |
| 200 us | 400 kHz | 40 | $2.6\times10^{5}$ | 3.1 | 3.4 |
| 200 us | 1000 kHz | 49 | $3.2\times10^{5}$ | 3.9 | 4.3 |

The 10 us square pulse values are at the peaks of an oscillation, since its zeros are at multiples of 100 kHz, except at
50 kHz. For 200 us the zeros are 5 kHz apart, and the resonance is wide enough to average over them.

The formula in `signal_purity.py` is for a square pulse with its average sidelobe, a narrow resonance with an area of
1/2, and a tail that is not broadened. With $\widetilde{C} = 1.8$ it gives $R = 2.1$ at 450 kHz. The cut version here
gives 2.9 without the rollover (averages over 400 to 500 kHz). It is higher because the cut Lorentzian has 17% less area, and because the strong part of the tail near
$\nu_0$ has sidelobes too, which count as signal.

## Other envelopes: truncated Gaussian, Kaiser and Hamming

`envelope_signal_purity` is the signal purity for five envelopes, all with $T = 10\ \mu$s. Here
$t' = t - T/2$ is the time from the center of the pulse, $|t'| \le T/2$, and the peak amplitude is 1.

**Truncated Gaussian**

$$\frac{\Omega_\mathrm{G}(t')}{\Omega_0} = e^{-t'^2/2\sigma^2}$$

with $\sigma = T/6$, so it is cut at $\pm3\sigma$. Its transform is that of the full Gaussian times a correction for the cut:

$$W_\mathrm{G}(\nu) = \sqrt{2\pi}\,\sigma\,e^{-2\pi^2\sigma^2\nu^2}\,
\mathrm{Re}\left[\mathrm{erf}\left(\frac{T}{2\sqrt{2}\,\sigma} + i\sqrt{2}\,\pi\sigma\nu\right)\right]$$

The script uses an equivalent form with the Faddeeva function, because the erf overflows at large $\nu$.

**Kaiser**

$$\frac{\Omega_\mathrm{K}(t')}{\Omega_0} = \frac{I_0\left(\beta\sqrt{1 - (2t'/T)^2}\right)}{I_0(\beta)}$$

with $\beta = 3$. $I_0$ is the modified Bessel function of the first kind. Its transform is

$$W_\mathrm{K}(\nu) = \frac{T}{I_0(\beta)}\,\frac{\sin\sqrt{(\pi\nu T)^2 - \beta^2}}{\sqrt{(\pi\nu T)^2 - \beta^2}}$$

For $\pi\nu T < \beta$ the square root is imaginary, and the fraction is $\sinh(x)/x$ with $x = \sqrt{\beta^2 - (\pi\nu T)^2}$.
The zeros are at $\nu T = \sqrt{n^2 + (\beta/\pi)^2}$, so 1.38, 2.22, 3.15, ... For $\beta = 0$ it is the square pulse.

**Hamming**

$$\frac{\Omega_\mathrm{H}(t)}{\Omega_0} = c_0 - c_1\cos\left(\frac{2\pi t}{T}\right)$$

with $c_0 = 0.54$ and $c_1 = 0.46$. This is the pulse called `ChipKaiser` in `library.py`, which is not a Kaiser. Like the
Blackman, but with only one cosine,

$$W_\mathrm{H}(\nu) = T\left\{c_0\,\mathrm{sinc}(\nu T)
+ \frac{c_1}{2}\left[\mathrm{sinc}(\nu T-1) + \mathrm{sinc}(\nu T+1)\right]\right\}$$

It has one extra zero, at $\nu T = \sqrt{c_0/(c_0 - c_1)} = 2.60$.

| | Square | Blackman | Gaussian | Kaiser | Hamming |
|---|---|---|---|---|---|
| Peak, $\lvert W(0)\rvert^2/T^2$ | 1 | 0.182 | 0.174 | 0.468 | 0.292 |
| Full width at half maximum of $\lvert W\rvert^2$, times $T$ | 0.886 | 1.609 | 1.604 | 1.094 | 1.303 |
| First zero, $\nu T$ | 1 | 3 | 3.48 | 1.38 | 2 |
| Highest sidelobe / peak | -13 dB | -68 dB | -56 dB | -24 dB | -43 dB |
| Total, $\int\lvert W\rvert^2 d\nu/T$ | 1 | 0.308 | 0.295 | 0.532 | 0.397 |
| Amplitude at the ends | 1 | 0.007 | 0.011 | 0.205 | 0.080 |

Far from resonance the sidelobes come from the step at the ends of the pulse. For a step of height $s$, $|W|^2$ averages to
$s^2/(2\pi^2\nu^2)$, compared to the total $\int|W|^2 d\nu$. This is why the order of $R$ at large detuning follows
the last row of the table.

$R$ with the cut Lorentzian:

| $\nu$ [kHz] | Square | Blackman | Gaussian | Kaiser | Hamming |
|---|---|---|---|---|---|
| 50 | $0.492$ | $0.296$ | $0.296$ | $0.376$ | $0.328$ |
| 100 | $8.97$ | $0.527$ | $0.524$ | $1.77$ | $0.819$ |
| 150 | $0.937$ | $1.29$ | $1.21$ | $23.1$ | $5.31$ |
| 200 | $9.73$ | $6.50$ | $4.45$ | $19.7$ | $1.49\times10^{3}$ |
| 250 | $1.13$ | $137$ | $27.6$ | $14.9$ | $3.96\times10^{3}$ |
| 300 | $10.3$ | $1.73\times10^{5}$ | $289$ | $44.8$ | $3.35\times10^{3}$ |
| 350 | $1.26$ | $3.55\times10^{6}$ | $2.87\times10^{4}$ | $15.0$ | $288$ |
| 400 | $10.7$ | $6.63\times10^{6}$ | $1.41\times10^{4}$ | $69.4$ | $1.32\times10^{3}$ |
| 450 | $1.35$ | $4.22\times10^{6}$ | $5.15\times10^{3}$ | $15.6$ | $151$ |
| 500 | $11.1$ | $1.41\times10^{6}$ | $1.22\times10^{4}$ | $89.2$ | $982$ |

$R$ oscillates, with peaks near the zeros of $|W|^2$. Those of the square pulse are at multiples of 100 kHz, so
its column alternates between the peaks and the minima. The other columns also depend on where the detuning is in the
oscillation. The Gaussian depends strongly on $\sigma$: a smaller one gives lower sidelobes but a wider peak.

## RF power needed for the HFT with a Blackman pulse

$\Omega$ is the peak Rabi frequency in rad/s, $\alpha$ the fraction transferred from the tail, $t_\mathrm{rf} = T$,
$\tau_F = \hbar/E_F$ and $\tilde\omega = \omega\tau_F$, with $\omega = 2\pi\nu$ in rad/s. Everything here is for the exact Blackman and for $\alpha \ll 1$.

**For a given pulse time.** The scaled transfer is $\widetilde\Gamma = E_F\,\alpha/(\hbar\pi\int\Omega^2(t)\,dt)$, and for the Blackman
$\int\Omega^2(t)\,dt = \kappa_B\Omega^2 t_\mathrm{rf}$ with $\kappa_B = a_0^2 + a_1^2/2 + a_2^2/2 = 0.308$. The tail is

$$\widetilde\Gamma = \frac{\widetilde{C}}{2\sqrt{2}\,\pi^2}\,\frac{\tilde\omega^{-3/2}}{1 + \omega/\omega_a}$$

Solving for $\Omega^2/\alpha$,

$$\frac{\Omega^2}{\alpha} = \frac{2\sqrt{2}\,\pi}{\kappa_B}\,\frac{\tilde\omega^{3/2}}{\widetilde{C}\,\tau_F\,t_\mathrm{rf}}\left(1+\frac{\omega}{\omega_a}\right)
\approx 28.8\,\frac{\tilde\omega^{3/2}}{\widetilde{C}\,\tau_F\,t_\mathrm{rf}}\left(1+\frac{\omega}{\omega_a}\right)$$

For the average power over the pulse, multiply by $\kappa_B$. The result is then the same as for a square pulse.

**With the signal purity.** $R$ is not independent of the other variables. For a narrow resonance, the resonant transfer is
$\alpha_\mathrm{res} = \Omega^2|W_\mathrm{B}(\nu)|^2/4$, and $R = \alpha/\alpha_\mathrm{res}$, so

$$\frac{\Omega^2}{\alpha} = \frac{4}{R\,|W_\mathrm{B}(\nu)|^2}$$

For the total transfer, $\alpha + \alpha_\mathrm{res}$, multiply by $R/(1+R)$. Setting this equal to the first formula gives the
purity,

$$R = \frac{\kappa_B}{\sqrt{2}\,\pi^2}\,\frac{\widetilde{C}}{\sqrt{\tilde\omega}\,(1+\omega/\omega_a)}\,\frac{1}{y\,w(y)},
\qquad y = \nu t_\mathrm{rf}, \qquad w(y) = \frac{|W_\mathrm{B}|^2}{t_\mathrm{rf}^2}$$

**For a given purity.** The shortest pulse with a purity $R$ is $t_\mathrm{rf} = 2\pi y_R/\omega$, where $y_R$ is the solution between about 1 and 3 of

$$y_R\,w(y_R) = \frac{\kappa_B}{\sqrt{2}\,\pi^2\,q}, \qquad q = \frac{R\sqrt{\tilde\omega}}{\widetilde{C}}\left(1+\frac{\omega}{\omega_a}\right)$$

| $q$ | 1 | 10 | 100 | 1000 | $10^4$ |
|---|---|---|---|---|---|
| $y_R$ | 1.49 | 2.06 | 2.40 | 2.64 | 2.81 |

Putting this pulse time in the first formula,

$$\frac{\Omega^2}{\alpha} = \frac{\sqrt{2}}{\kappa_B\,y_R}\,\frac{\tilde\omega^{5/2}}{\widetilde{C}\,\tau_F^2}\left(1+\frac{\omega}{\omega_a}\right)
\approx \frac{4.59}{y_R}\,\frac{\tilde\omega^{5/2}}{\widetilde{C}\,\tau_F^2}\left(1+\frac{\omega}{\omega_a}\right)$$

- $y_R$ depends only weakly on $R$. From $R = 10$ to 1000 the pulse only gets 20 to 30% longer, and a longer pulse needs less power.
- At a fixed purity the power goes as $\tilde\omega^{5/2}$ and not $\tilde\omega^{3/2}$, since the shortest pulse also gets shorter with detuning.

**Comparison with the full convolution**, for $E_F = 15$ kHz and $\widetilde{C} = 1.8$:

- First formula: within 1% for 200 us from 50 kHz. For 10 us the full result is lower by 11% at 300 kHz, 4% at 500 kHz and 1% at 1 MHz.
  The 10 us formula should not be used below about 300 kHz, where it is off by 30 to 40% (100 to 200 kHz).
- Given purity, for $R = 10$ to $10^4$ and 100 kHz to 1 MHz: the pulse time is within about 6%. $\Omega^2/\alpha$ is 15 to 36% too high, because
  the broadening of the tail adds signal for such short pulses. At 50 kHz the pulse time is up to 17% too short, since the
  resonance is not narrow compared to the detuning.

| $R = 100$ at | Shortest pulse | $\Omega^2/\alpha$, formula | $\Omega^2/\alpha$, full convolution |
|---|---|---|---|
| 100 kHz | 25 us | 1.1 us^-2 | 0.92 us^-2 |
| 300 kHz | 8.4 us | 19 us^-2 | 15.5 us^-2 |
| 1000 kHz | 2.6 us | 487 us^-2 | 396 us^-2 |

## Detuning for a given purity

`purity_detuning(trf, R, pulse)` in `thesis_pulses.py` gives the lowest detuning with a purity $R$, for a pulse time in us. The
detuning is $\omega/2\pi$ in kHz, or $\tilde\omega = \hbar\omega/E_F$ with `rescaled=True`:

```python
from thesis_pulses import purity_detuning
purity_detuning(10, 100, 'Blackman') # 246.1
purity_detuning(10, 100, 'Blackman', rescaled=True) # 16.41, in units of EF
```

`pulse` is `'square'`, `'Blackman'`, `'common Blackman'`, `'Gaussian'`, `'Kaiser'` or `'Hamming'`. It uses the full convolution
with the artificial spectrum and the cut Lorentzian, and not the formulas above. $R$ oscillates with the sidelobes, so it has to
stay above the given value for a full period $1/t_\mathrm{rf}$ from the returned detuning. The defaults are `EF=15` kHz and a contact
of `C=1.8`. Since $R$ oscillates, the result can jump when $R$ is close to a minimum, as for the 10 us square pulse at $R = 1$
(155 kHz for $\widetilde{C} = 1.8$, but 66 kHz for 2.0).

It returns `nan` if $R$ is never reached. Because of the rollover, the tail falls faster than the sidelobes above $\omega_a$, so each
pulse has a maximum $R$. For 10 us:

| $R$ | 1 | 10 | 100 | 1000 | $10^4$ |
|---|---|---|---|---|---|
| Square | 155 kHz | | | | |
| Kaiser | 87 kHz | 184 kHz | | | |
| Hamming | 108 kHz | 160 kHz | 184 kHz | | |
| Gaussian | 140 kHz | 224 kHz | 280 kHz | 318 kHz | |
| Blackman | 138 kHz | 209 kHz | 246 kHz | 270 kHz | 286 kHz |

The formula in `signal_purity.py` does not have the rollover, and uses the average sidelobe.

## Settings in `pulse_spectra.py`

| Setting | Meaning |
|---|---|
| `pulse_length` | $T$ of both pulses, in us |
| `pulse_Blackman` | `'exact'` for the lab pulse, `'common'` for the textbook one. Saved with `_common_Blackman` in the name if `'common'` |
| `pulse_FT_normalized` | `True`: each spectrum is divided by its own peak, to compare the shapes. `False`: $\lvert W\rvert^2$ in us^2 for the same peak amplitude, to compare the sizes. Saved with `_unnormalized` in the name |
| `pulse_FT_log` | Log or linear scale for the spectra. The Blackman sidelobes are only visible on the log scale |
| `pulse_nu_max` | Frequency range, in kHz |
| `spec_EF`, `spec_range` | Width of the Lorentzian and plotted range of the artificial spectrum, in kHz |
| `spec_omegaa` | Rollover of the tail, $\omega_a/2\pi$ in kHz, from `nu_a` in `thesis_common.py`, which `signal_purity.py` uses too. `np.inf` for only $\nu^{-3/2}$ |
| `spec_C` | Contact $\widetilde{C}$, for the size of the tail |
| `spec_lengths`, `spec_linestyles` | Pulse lengths for the convolved spectrum and the signal purity, in us, and their line styles |
| `purity_range` | Plotted range of the signal purity, in kHz |
| `purity_cut_Lorentzian` | Resonant part of $R$: `True` for only the part of the Lorentzian below the tail, `False` for all of it. Saved with `_full_Lorentzian` in the name if `False` |
| `gauss_sigma`, `kaiser_beta` | $\sigma/T$ of the truncated Gaussian, and $\beta$ of the Kaiser pulse |
| `env_colors`, `table_nu` | Colors for the five envelopes, and detunings in the printed LaTeX table, in kHz |

On the log scale the zeros should go to minus infinity. How deep they look depends only on the plotted points.

## Error in `clockshift/Blackman_envelope.py`

`Blackman_Fourier` in this older script has `c0*x**3` as the last term of its denominator, where it should be
`c2*x**5` as in `BlackmanFourier2`. The spectrum it plots is therefore wrong. It has not been changed, and it is
not used here.
