# Square and Blackman pulse spectra

This is about `pulse_spectra_unnormalized.pdf` (and `pulse_spectra.pdf`, with normalized spectra), made by
`pulse_spectra.py`. It compares a square and a Blackman pulse with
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

## Settings in `pulse_spectra.py`

| Setting | Meaning |
|---|---|
| `pulse_length` | $T$ of both pulses, in us |
| `pulse_FT_normalized` | `True`: each spectrum is divided by its own peak, to compare the shapes. `False`: $\lvert W\rvert^2$ in us^2 for the same peak amplitude, to compare the sizes. Saved with `_unnormalized` in the name |
| `pulse_FT_log` | Log or linear scale for the spectra. The Blackman sidelobes are only visible on the log scale |
| `pulse_nu_max` | Frequency range, in kHz |

On the log scale the zeros should go to minus infinity. How deep they look depends only on the plotted points.

## Error in `clockshift/Blackman_envelope.py`

`Blackman_Fourier` in this older script has `c0*x**3` as the last term of its denominator, where it should be
`c2*x**5` as in `BlackmanFourier2`. The spectrum it plots is therefore wrong. It has not been changed, and it is
not used here.
