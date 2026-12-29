# Errors in the contact and dimer weight plots

This is about `contact_vs_temperature.pdf` and `dimer_weight_vs_contact.pdf`, made by `thesis_plots.py`
from the results used in the manuscript Fig. 3 (`Figures/data/Fig3/4shot_results_testing.csv`, 21 runs).

## Summary

- The manuscript error bars only include the errors within each run. Runs at the same temperature
  differ by much more than that, about 13% in contact.
- The thesis plots add this run-to-run scatter to the error of each run. The bins are the same.
- The contact scatter is not random. It follows `ff`, the correction to the c9 counts, which also
  changed between 2024 and 2025. **This should be understood before the contact values are used.**

## Error of each run

From `clockshift/HFT_dimer_bg_analysis.py`:

| Quantity | Error |
|---|---|
| Contact, `e_C` | sem of the shots, plus the errors in bg c5 and E_F from a Monte Carlo, in quadrature |
| Dimer weight, `e_SW_c5` | sems of the signal and bg shots |
| Temperature, `e_ToTF` | sem of T/T_F, plus 0.68 times half the change in T/T_F over the run, in quadrature |

Typical values are 1.7% for contact and 8% for dimer weight.

## Manuscript method

`Figures/Fig3.py` puts the runs in 16 bins of equal width and plots the weighted mean, with error
$1/\sqrt{\sum 1/\sigma_i^2}$. This is only right if the runs in a bin agree within their errors. They
do not. About the shape of the theory curve, the reduced chi^2 is 97 for contact and 2.8 for dimer weight. Two consequences:

- The errors are too small. Five runs near T/T_F = 0.33 have contacts from 1.76 to 2.55, and are
  plotted as 1.94(1).
- One run with a small error can dominate a bin. In that bin it is 2024-10-17_S, with 1.76(2).

Also, 9 of the 13 filled temperature bins have a single run, so there is little averaging.

## Method used here: Paule-Mandel

This is the default, `fig3_errors = 'Paule-Mandel'`. It finds how much extra scatter is needed to explain
why the runs disagree.

1. Fit $f(T) = A\,C_{th}(T)$ to all 21 runs, separately for contact and for $I_d/k_Fa_{13}$. $C_{th}$ is
   the trap-averaged contact at the T/T_F of each run. This takes out the temperature dependence. Only
   the shape of the theory matters, since $A$ is free. For dimer weight it assumes $I_d \propto C$.
2. Find the fractional scatter $s$ that gives a reduced chi^2 of 1 (20 degrees of freedom) when added
   to each error. The fit is repeated with the new errors.

$$\sigma_{i,\mathrm{tot}}^2 = \sigma_i^2 + (s\,f(T_i))^2$$

3. Average the runs in each bin with weights $1/\sigma_{i,\mathrm{tot}}^2$. The error is
   $1/\sqrt{\sum 1/\sigma_{i,\mathrm{tot}}^2}$. Points are at the weighted mean x of their runs.
   The T/T_F error of a point is the plain mean of the errors of its runs, as in the manuscript, so it
   does not shrink with more runs. It does not include the spread of T/T_F in the bin.

| Quantity | Scatter $s$, theory shape | With a quadratic in T/T_F instead |
|---|---|---|
| Contact | 13.4% | 13.8% |
| Dimer weight | 8.6% | 8.7% |

The last column (`fig3_trend = 'quadratic'`) does not use the theory. The two agree, so the scatter does
not depend on assuming the theory shape.

The scatter is pooled over all runs because most bins have only 1 to 3, too few to measure it bin by
bin. The point near 0.33 becomes 2.24(13).

The contact error bars are mostly this scatter, so they show how well runs repeat and not how
precisely each one was measured. This should be said in the caption.

The bins are 16 of equal width in the x variable of each plot, as in the manuscript, with empty ones
skipped. This leaves 13 and 12 points. Other options are set by `fig3_bins` and `fig3_errors`.
`fig3_errors = 'manuscript'` reproduces the manuscript points.

The shaded band in the contact plot is the systematic error of the *measured* contact, drawn on the
theory: HFT saturation, Rabi frequency, `ff`, E_F, and the ac loss correction. It is not an error of
the theory, and it is not in the error bars.

## Alternative: pooled standard deviation

Set `fig3_errors = 'pooled SD'`. This takes the relative standard deviation of the runs in each T/T_F bin,
pools it over the bins with more than one run (weighted by degrees of freedom), and uses it as the error
of every run. No curve or iteration is needed. The standard deviation of each bin by itself is not used,
since 9 of the 13 contact points are a single run, and with 2 runs it is uncertain by about 70%.

| Quantity | Pooled SD (8 degrees of freedom) | Paule-Mandel scatter | Error of a run (median) |
|---|---|---|---|
| Contact | 14.0% | 13.4% | 1.7% |
| Dimer weight | 9.6% | 8.6% | 8.2% |

The pooled SD already includes the error of each run, and the Paule-Mandel scatter is added to it. For
contact the two methods agree. For dimer weight the pooled SD gives smaller error bars, because it
ignores that some runs are noisier than others. The point at the lowest contact gets 0.010, less than
the 0.016 from its own shots, so Paule-Mandel is better there. Both give the same dimer length.

## References

- R. C. Paule and J. Mandel, "Consensus Values and Weighting Factors", J. Res. Natl. Bur. Stand. 87, 377
  (1982). The original method, for a mean of results from different labs.
- "Consensus Values, Regressions, and Weighting Factors", J. Res. Natl. Inst. Stand. Technol. 94 (1989).
  Extends it to fits, as used here.
- M. Thompson and S. L. R. Ellison, "Dark uncertainty", Accred. Qual. Assur. 16, 483 (2011). On scatter
  beyond the quoted errors.

Using a scatter proportional to the fitted value, instead of a constant, is a change made here. The papers
were found by a search and not read in full, so check them before citing.

## Systematic error of the dimer weight plot

Systematic errors move all points together, so they are not in the error bars, where they would seem to
average down. The plot tests the slope, so their total is drawn as a $\pm 7.6\%$ band around the coupled
channels (CC) line. As in the contact plot, it is the error of the measurement and not of the theory.

| Source | Error in the slope |
|---|---|
| ac loss correction of the contact (5-8%, mean over the runs) | 6.6% |
| Dimer Rabi frequency, $\Omega^2$ | 2.3% |
| `ff` | 2.0% |
| HFT Rabi frequency, $\Omega^2$ | 1.8% |
| Dimer saturation correction | 1.0% |
| HFT saturation correction | 0.9% |
| **Total, in quadrature** | **7.6%** |

$E_F$ is left out because both axes go as $1/k_F$, so it cancels in the slope.

A line through the origin, $I_d/k_Fa_{13} = \ell_d\,C/(\pi a_{13})$, fitted to all 21 runs with errors in
both axes, gives

$$\ell_d = 102 \pm 4\,(\mathrm{stat}) \pm 8\,(\mathrm{sys})\ a_0.$$

The theory values are 100.5 (CC), 160 (square well) and 207 (zero range). Fitted separately, the runs
with `ff` = 0.83, 0.88 and 1.13 give 95, 104 and 122. All are well below the square well, but the close
agreement with CC partly depends on averaging these groups. See the first concern.

## Concerns

### 1. The contact depends on `ff`

`ff` multiplies the c9 counts. The HFT transfer is about c5/(c5 + c9), so contact goes roughly as 1/`ff`.

| `ff` | Runs | Dates | Contact / theory | Same, with `ff` roughly undone |
|---|---|---|---|---|
| 0.83 | 10 | Feb 2025 | 1.39 | 1.16 |
| 0.88 | 4 | Feb-Mar 2025 | 1.21 | 1.06 |
| 1.13 | 7 | Oct-Nov 2024 | 1.07 | 1.21 |

- Undoing `ff` (multiplying the contact by it, which is approximate) brings the groups closer, and
  the excess scatter drops from 13% to 8%. This suggests that `ff` causes much of the scatter.
- It is not proof. `ff` changed with the date, so anything else that changed between 2024 and 2025
  would look the same.
- The assumed error of `ff` is 0.02, or about 2% in contact. It is already in the shaded bands, where it
  changes the contact band from 5.5-8.3% to 5.9-8.6%. It is much less than the 30% difference in contact
  between the 0.83 and 1.13 groups.
- This error is shared by all runs with the same `ff`, so averaging does not reduce it. Bins with
  several runs probably still have error bars that are too small.
- It also decides how well the data agrees with theory: within about 7% for the 2024 runs, but 39%
  above it for `ff` = 0.83.

The contact from c9 loss (`C_loss` in the same file) is a partial check, since `ff` cancels in it:

| `ff` | Contact / theory from transfer | From c9 loss |
|---|---|---|
| 0.83 | 1.39 | 0.60(4) |
| 0.88 | 1.21 | 0.6(3) |
| 1.13 | 1.07 | 0.86(11) |

The errors are the scatter of the runs over $\sqrt{n}$. The loss does not show a higher contact for the
`ff` = 0.83 runs, so it does not support the higher value from transfer. But it is noisy, and is well
below the transfer contact in every group, which is also not understood. It cannot settle which is right.

Still to check: how each `ff` was determined, whether it should apply to the HFT shots, and why loss
and transfer disagree.

### 2. The errors in the dimer weight plot are correlated

- Both axes use the same $k_F$ for each run, so their errors are not independent.
- The runs are binned in contact, which is the noisier quantity, so the scatter in contact affects
  which runs are averaged. `fig3_bins = 'ToTF groups'` avoids this. The points follow the coupled
  channels line either way.
- The scatter in contact moves points sideways. A systematic error in contact from `ff` would change
  the slope, and so the comparison with the three theory lines.

### 3. Old saturation value

These results were calculated with the old dimer saturation value of 5211, not 5462 (see the README).
The effect is about 1%.

### 4. The scatter is an estimate

It comes from 21 runs, assumes the same fractional scatter at all temperatures, and treats it as
random. Because of concern 1, the last assumption is probably wrong for contact.
