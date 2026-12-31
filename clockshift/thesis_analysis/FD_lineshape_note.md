# Error in the Fermi-Dirac dimer lineshape (`lsFD`)

2026-12-27. Applies to the scaled dimer spectrum in `dimer_scaled_spectrum.py`.

## Summary

The Fermi-Dirac (FD) tables in `clockshift/pwave_fd_interp.py` are correct, but `lsFD` turns them
into a spectrum incorrectly. There are two errors: the pair energy is too small by a factor of 2,
and the distribution is not converted from momentum to energy. `thesis_lineshape.py` now uses the
corrected version, with a Gaussian width of 0.25 EF instead of 0.4 EF.

## What the tables are

`distRAv` holds P(q), normalized so that the integral of P(q) dq is 1. Here q = |k1 - k2|/2, in
units of kF, for two atoms at the same position in a harmonic trap. This was checked with a Monte
Carlo of an ideal trapped Fermi gas at T/TF = 0.05, 0.3 and 0.4, with positions weighted by
density squared. It agrees with the tables to within 0.015, where the peak of P is 1.7 to 2.1.

## The errors

The original code uses, at a detuning -E from threshold (E in EF):

    S(-E) = P(sqrt(E))

1. **Energy scale.** The relative kinetic energy of the pair is hbar^2 q^2/m. Since
   EF = hbar^2 kF^2/(2m), this is E = 2 q^2 in EF, not q^2. So q = sqrt(E/2).
2. **Conversion to energy.** The spectrum is a distribution over energy, so P(q) dq = P(E) dE is
   needed. Since dE is proportional to q dq, this divides P(q) by q.

## The fix

    q = sqrt(E/2)
    S(-E) ~ P(q)/q

The result is then normalized to unit area. In the code, P(q)/q^2 is interpolated instead of P(q),
because linear interpolation of P(q) below the first table point gives a false step at threshold.
The tables are also interpolated to T/TF = 0.34, where the original used the 0.30 table.

This is `ls_FD_type = 'pair energy'` in `thesis_lineshape.py`. `'original'` is kept for comparison.

## Effect on the 2024-07-17_J fit

With each fix applied separately, and the Gaussian width fixed at 0.4 EF:

| Version | FD peak (EF) | FD mean (EF) | x0 (MHz) | Reduced chi^2 | Width if free (EF) |
|---|---|---|---|---|---|
| Original | -0.25 | -0.42 | -3.9860 | 0.53 | 0.35(4) |
| Energy scale only | -0.50 | -0.85 | -3.9818 | 0.97 | 0.15(8) |
| Conversion only | -0.12 | -0.32 | -3.9873 | 0.51 | 0.37(4) |
| Both (corrected) | -0.24 | -0.65 | -3.9841 | 0.80 | 0.25(5) |

The energy scale matters most. The two errors partly cancel, so fixing only the energy scale puts
x0 further from the corrected value than fixing neither.

The width of 0.25 EF was chosen because it is the best fit with the corrected lineshape:

| | Original, 0.4 EF | Corrected, 0.25 EF |
|---|---|---|
| x0 (MHz) | -3.9860(4) | -3.9844(4) |
| x0 (EF) | -299.70(3) | -299.58(3) |
| Reduced chi^2 | 0.53 | 0.60 |

## Limits

- The fit quality does not show which version is right. A plain Gaussian fits as well as either
  (reduced chi^2 0.52). The correction rests on the definition of the tables.
- The corrected lineshape still assumes non-interacting atoms and an rf coupling that does not
  depend on energy. The gas is strongly interacting at 202.14 G, so the true shape may differ.

## Not fixed

These scripts still use the original `lsFD`:

- `clockshift/acdimer_lineshape_fit_pulseconvolve.py`
- `clockshift/acdimer_lineshape_fit_pulseconvolve_bgfit.py`
- `clockshift/acdimer_lineshape_fit_working.py`
- `clockshift/createconvolutions.py`
- `clockshift/manuscript/acdimer_lineshape_fit_pulseconvolve_FDgauss.py`
- `Summary/AC_Dimer_Lineshape/acdimer_lineshape_fit_pulseconvolve_FDgauss.py`

Lineshapes saved by them (`lineshape*.json`, `convolutions*.pkl`) have the same error. The one used
in `Figures/Fig2.py` was checked: it matches the original definition at T/TF = 0.30 and 0.4 EF.
