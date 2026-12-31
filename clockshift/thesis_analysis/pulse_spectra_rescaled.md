# Square and Blackman pulse spectra, in rescaled time

The same content as `pulse_spectra.md`, but with time in units of the pulse length $t_\mathrm{rf}$ (called $T$
there). Everything with a tilde, and $g$ and $G$, has no units. Units only come back in the last step.

## Variables

| Symbol | Definition | Units |
|---|---|---|
| $t$ | time from the start of the pulse | s |
| $t_\mathrm{rf}$ | full length of the pulse | s |
| $\tilde t = t/t_\mathrm{rf}$ | rescaled time, 0 to 1 during the pulse | none |
| $\nu$ | detuning from the carrier, $\omega/2\pi$ | Hz |
| $\tilde\nu = \nu\,t_\mathrm{rf}$ | rescaled frequency, in cycles per pulse length | none |
| $\Omega_0$ | peak Rabi frequency | rad/s |
| $g(\tilde t) = \Omega(t)/\Omega_0$ | pulse shape, with a peak of 1 | none |
| $G(\tilde\nu)$ | Fourier transform of $g$ | none |
| $F(\nu)$ | Fourier transform of $\Omega(t)/\Omega_0$ over real time | s |

This $\tilde\nu$ is rescaled by the pulse length. It is not the $\tilde\omega$ of the spectra, which is rescaled
by $E_F$.

## Pulse shapes

For $0 \le \tilde t \le 1$, and zero outside:

$$g_\mathrm{sq}(\tilde t) = 1$$

$$g_\mathrm{B}(\tilde t) = a_0 - a_1\cos(2\pi\tilde t) + a_2\cos(4\pi\tilde t)$$

The coefficients $a_0 = 0.42659$, $a_1 = 0.49656$, $a_2 = 0.076849$ are plain numbers, from `ChipBlackman` in
`library.py`. That function already takes $\tilde t$, not $t$: the plot calls it as `ChipBlackman(t/pulse_length)`.

In real time, $\cos(2\pi\tilde t) = \cos(2\pi t/t_\mathrm{rf})$ goes through one period during the pulse, and
$\cos(4\pi\tilde t)$ through two.

| $\tilde t$ | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| $t$ for $t_\mathrm{rf}$ = 10 us | 0 | 2.5 us | 5 us | 7.5 us | 10 us |
| $g_\mathrm{B}$ | 0.007 | 0.350 | 1.000 | 0.350 | 0.007 |

## Rescaled Fourier transform

$$G(\tilde\nu) = \int_0^1 g(\tilde t)\,e^{-2\pi i\tilde\nu\tilde t}\,d\tilde t$$

With $\mathrm{sinc}(x) = \sin(\pi x)/(\pi x)$, and up to a phase that does not affect $|G|^2$:

$$G_\mathrm{sq}(\tilde\nu) = \mathrm{sinc}(\tilde\nu)$$

$$G_\mathrm{B}(\tilde\nu) = a_0\,\mathrm{sinc}(\tilde\nu)
+ \frac{a_1}{2}\left[\mathrm{sinc}(\tilde\nu-1) + \mathrm{sinc}(\tilde\nu+1)\right]
+ \frac{a_2}{2}\left[\mathrm{sinc}(\tilde\nu-2) + \mathrm{sinc}(\tilde\nu+2)\right]$$

At $\tilde\nu = 0$ this is the area under $g$: 1 for the square pulse, and $a_0 = 0.427$ for the Blackman.

These do not depend on the pulse length, so one table covers every pulse:

| | Square | Blackman |
|---|---|---|
| Peak, $\lvert G(0)\rvert^2$ | 1 | 0.182 |
| Full width at half maximum of $\lvert G\rvert^2$, in $\tilde\nu$ | 0.886 | 1.609 |
| First zero, in $\tilde\nu$ | 1 | 3 |
| Highest sidelobe / peak | 0.047 | $1.5\times10^{-7}$ |
| Total, $\int\lvert G\rvert^2 d\tilde\nu = \int_0^1 g^2\,d\tilde t$ | 1 | 0.308 |

## Back to real units

Substituting $t = t_\mathrm{rf}\,\tilde t$ in the transform over real time gives $dt = t_\mathrm{rf}\,d\tilde t$ and
$\nu t = \tilde\nu\,\tilde t$, so

$$F(\nu) = \int \frac{\Omega(t)}{\Omega_0}\,e^{-2\pi i \nu t}\,dt = t_\mathrm{rf}\,G(\nu\,t_\mathrm{rf})$$

This is where the units of the plot come from. $\Omega/\Omega_0$ has no units, and the integral over $t$ adds one
unit of time, so $F$ is in us and $|F|^2$ in us$^2$.

| To get | Do this | Square, 10 us | Blackman, 10 us |
|---|---|---|---|
| Frequency | $\tilde\nu/t_\mathrm{rf}$ | first zero 100 kHz | first zero 300 kHz |
| Width | (width in $\tilde\nu$)$/t_\mathrm{rf}$ | 89 kHz | 161 kHz |
| $\lvert F\rvert^2$ | $t_\mathrm{rf}^2\,\lvert G\rvert^2$ | peak 100 us$^2$ | peak 18.2 us$^2$ |

A handy conversion: $\tilde\nu = 1$ is $1/t_\mathrm{rf}$, which is 100 kHz for 10 us and 5 kHz for 200 us.

In `pulse_spectra.py`, `pulse_FT_normalized = True` plots $|F(\nu)|^2/|F(0)|^2 = |G(\tilde\nu)|^2/|G(0)|^2$, where
$t_\mathrm{rf}^2$ cancels. `False` plots $|F|^2 = t_\mathrm{rf}^2\,|G|^2$ in us$^2$. The frequency axis is $\nu$ in kHz
in both cases.

## Transfer

For weak pulses, the transfer of a single narrow transition is

$$P(\nu) = \frac{(\Omega_0 t_\mathrm{rf})^2}{4}\,\left|G(\nu\,t_\mathrm{rf})\right|^2, \qquad P \ll 1$$

$\Omega_0 t_\mathrm{rf}$ is an angle in radians, the pulse area of a square pulse, so $P$ has no units. If the Rabi
frequency is given in kHz as $\Omega_0/2\pi$, multiply it by $2\pi$ first.

Example: $\Omega_0/2\pi$ = 10 kHz and $t_\mathrm{rf}$ = 10 us give $\Omega_0 t_\mathrm{rf} = 2\pi\times0.1 = 0.63$. On
resonance, $P = 0.099$ for the square pulse and $0.099\times0.182 = 0.018$ for the Blackman.
