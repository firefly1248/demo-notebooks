# demo-notebooks

Self-contained notebooks backing posts and articles. One notebook per topic, each pulling its data
from public URLs and runnable end to end in Colab.

## Panel data

| Notebook | Topic | Colab |
|---|---|---|
| [panel_merf_gpboost_variance](notebooks/panel/panel_merf_gpboost_variance.ipynb) | Where MERF and GPBoost get their noise variance from, and what their 90% interval actually covers | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/panel/panel_merf_gpboost_variance.ipynb) |
| [panel_pymc_hierarchical](notebooks/panel/panel_pymc_hierarchical.ipynb) | Where a hierarchical Bayesian model gets its noise scale from, and why 90% coverage does not settle it | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/panel/panel_pymc_hierarchical.ipynb) |
| [panel_irregular_kernel](notebooks/panel/panel_irregular_kernel.ipynb) | Which random effect an irregular panel needs, what each route to it costs, and why the interval needs a horizon term | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/panel/panel_irregular_kernel.ipynb) |
| [panel_informative_arrival](notebooks/panel/panel_informative_arrival.ipynb) | What an arrival process that depends on the outcome costs a predictive model, which deployment target it costs it on, and how to measure that with two averages | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/panel/panel_informative_arrival.ipynb) |
| [panel_sequence_models](notebooks/panel/panel_sequence_models.ipynb) | That the decay sequence models use for irregular observation times is part 6's kernel, and that a Gaussian head on it widens with the gap but loses its nominal coverage as the gap grows | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/panel/panel_sequence_models.ipynb) |
| [panel_coverage_by_gap](notebooks/panel/panel_coverage_by_gap.ipynb) | Why one coverage number hides where a panel interval fails, and which calibration rows make split conformal hold | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/panel/panel_coverage_by_gap.ipynb) |

### panel_merf_gpboost_variance

MERF and GPBoost both fit a nonlinear fixed part with trees and a random intercept per unit, and
both return a variance decomposition. Both also estimate the noise variance from residuals on rows
the fixed part was trained on, so the number tracks how hard the trees are fitted. On a synthetic
panel where the group variance and the noise variance are both 1.0, the group variance comes back
at 0.92 while the noise variance reads 0.58 for GPBoost at the setting a validation split picks,
and 0.71, 0.38 and 0.054 for MERF at 50, 100 and 400 base learner trees.

GPBoost's own 90% interval inherits that, covering 73% of held-out rows on seen units. Across the
20 settings in the tuning grid its coverage runs from 7% to 87%, and the 87% comes from underfitted
settings that the validation split rejects. Algorithm 2 of Sigrist (2022), which estimates the covariance parameters
from held-out residuals, brings coverage to 90% at the same accuracy.

![reported variance and actual coverage](figures/panel/panel_merf_gpboost_variance.png)

About half an hour on a laptop CPU.

### panel_pymc_hierarchical

The panel from `panel_merf_gpboost_variance`, with the same known scales, fitted as a hierarchical
Bayesian model instead. The posterior predictive integrates over the parameters, so its interval
carries the error of the fitted mean, which is the term the tree methods there had no room for.

Both PyMC models cover 90.0% of held-out rows on seen units against GPBoost's 73%, and only one of
them recovers the noise scale. A linear mean cannot fit a nonlinear truth, so its residual scale
reads 1.39 against a true 1.0 and the interval widens to match. `pymc_bart.BART` in the mean slot
reads 1.00 to 1.04 over five seeds and beats the tuned GPBoost on accuracy at the same time, at 15
seconds a fit against 37 for GPBoost's whole 20-setting grid.

It also measures what a zeroed intercept costs on an unseen unit, what a frozen BART node returns
after `pm.set_data`, and which of the two standard hierarchical precautions matter on this panel.

![coverage against accuracy, and the two estimated scales](figures/panel/panel_pymc_hierarchical.png)

About five minutes on a laptop CPU.

### panel_irregular_kernel

Rows arrive as a Poisson process per unit, so the distance from a unit's last training row to a
held-out row is a distribution rather than a fixed lead time, and the unit level process is
Ornstein-Uhlenbeck in real time. Every quantity has a known truth, and a closed-form oracle gives the
predictive distribution a correctly specified model would produce.

The question is which random effect such a panel needs and what each route to it costs. A random
intercept assumes a unit's rows are exchangeable, so it issues one interval width for every horizon:
its mean width lands within 1.5% of what the true covariance requires while being 13% too wide at a
gap of 1 and 7% too narrow at a gap of 4. Replacing it with an exponential kernel over observation
time recovers the unit variance at 3.995 against a true 4.0 and the range at 2.60 against 3.0, and
supplies 15 of the 21 points of width growth the truth requires.

Three things the notebook measures that decide whether to bother. The two errors are asymmetric: the
kernel nests the intercept, so fitting it on a panel whose unit effect never drifts costs nothing
measurable, while fitting the intercept on a drifting panel costs 0.07 to 0.31 RMSE in every cell of
a six-setting sweep, 5.5 points of coverage and the whole horizon term. Before paying for either,
the semivariogram of within-unit residual pairs against elapsed separation climbs steeply when the
effect drifts and stays flat when it is a permanent level, at the price of one pooled fit. And the
horizon-aware interval does not need the library: a pooled booster, then an exponential covariance
fitted to out-of-fold residuals and applied in closed form, costs an order of magnitude less time
and supplies 12 of those 21 points against the joint fit's 15, at 0.12 RMSE. It reads its noise
variance at 2.3 against a true 1.0, since it fits the covariance to residuals that carry more of the
mean function's own error, which is what widens its interval and flattens its horizon response.

What the fits cannot tell you. A kernel-only range is not persistence once any part of the unit
effect is permanent: on a half-permanent panel it reads 4.0 to 12.1 against a true 3.0 on all five
seeds while accuracy and coverage look fine. A fitted noise variance is the model's residual scale
rather than the data's noise. Estimating covariance parameters in-sample collapses the noise variance
to 0.0007. Elapsed time handed to the trees as an ordinary feature, with the interval from quantile
fits, reaches nominal coverage at none of four settings. And a two-seed six-setting sweep separates
what survives tuning from what does not, while a regular-grid control shows the defect belongs to the
covariance assumption rather than to irregular arrival.

![interval width against forecast horizon, and what the wrong covariance costs each way](figures/panel/panel_irregular_kernel.png)

About forty minutes on an Apple-silicon laptop, most of it inside GPBoost, and longer on
Colab's two free cores.

### panel_informative_arrival

Drops part 6's assumption that arrival times are ignorable: the intensity now depends on the unit
effect itself, so a unit contributes more rows in the periods when its outcome runs high. The tilt
this puts on the training set has a closed form, `g * variance`, measured at 1.364 [1.299, 1.453]
against 1.40 predicted.

The point of the notebook is that the damage is a property of the deployment target rather than of
the model. One pooled booster, scored twice: mean residual +0.089 on the rows the arrival process
hands you after the cut, and -1.296 on every unit on a grid over the same period. A held-out set is
drawn from the first population, so it reports the smaller of the two. The sharpest form of that is
what it does to the reference model: on arriving rows the oracle, fitted to the complete latent
panel, has the worst RMSE of the six rungs in both settings where arrival is informative, while on
the grid it has the smallest absolute bias of the six.

The diagnostic costs two averages. Subtracting the unit-weighted from the row-weighted mean
out-of-fold residual reads 0.008 when arrival is ignorable and -0.011 when it depends on the outcome
only through a feature the model already uses, against 0.644 when it depends on the unit effect. It
measures who shows up and not when, and the share of the tilt it sees has a closed form, the
variance share of a unit's average over the window: 0.377 predicted against 0.375 measured at a
range of 2, and 0.947 against 0.887 at 48, for a window of 8.

Five rungs and an oracle, on three settings. Two history columns remove 0.842 [0.705, 1.095] of the
grid bias on every seed. A random intercept on top of them adds nothing measurable while the unit
effect drifts and removes another 0.191 [0.134, 0.241] once it nearly stands still. Inverse-intensity
weights, given the true intensity, cost an effective sample size of 0.628 against the closed-form
`exp(-g^2 variance)` of 0.613, and their correction disappears as capacity grows, from -0.216 at two
leaves to -1.191 at 31 leaves and 1000 rounds, where the unweighted model already sat. That collapse
does not need the features to carry the unit: with independent draws per row the leakage of the unit
effect into the features is zero and the correction still goes, while features that never move
within a unit maximise the leakage and collapse no less: the correction left at 31 leaves and 1000
rounds is about 0.1 in all three regimes.

![the same model scored on two targets, and what the diagnostic can see](figures/panel/panel_informative_arrival.png)

About twenty minutes on an Apple-silicon laptop, longer on Colab's two free cores.

### panel_sequence_models

GRU-D's input decay is `gamma * x_last + (1 - gamma) * xbar` with `gamma = exp(-max(0, W d + b))`.
That is the Ornstein-Uhlenbeck conditional mean part 6 arrived at, with the range fitted by gradient
descent instead of by likelihood, and the notebook computes both expressions rather than restating
one: they agree to 2.2e-16 over eight gaps. Mozer et al. (2017), cited by Rubanova et al. (2019,
section 3.1), make a related point from the other side, that a hidden state decaying to zero solves
a linear ODE.

What a Gaussian head on that mechanism does is measured rather than assumed, with GRU-D implemented
as published apart from equation 4's observed branch, which here would hand a row its own outcome:
`delta` is an input channel, the input decay acts on the last observed residual per equations 4 and
5, a full matrix decays the hidden state over `[step, delta]` per equation 6, and the mask goes into
the cell. The interval is not flat. Its width opens 10% from the shortest gap bin to the longest
with no path memory in the truth and 30% with it, against 29% and 22% for part 6's closed form and
35% for the true covariance. The six gap bins are equal-count, about 3,100 target rows each.

What fails is the level, and it fails in the gap. Coverage of a nominal 90% band runs 0.874 to 0.800
across the bins with no path memory and 0.850 to 0.800 with it, lower at the far end on all ten
panels though strictly monotone on only one, while the closed form holds 0.900 to 0.897 and the true
covariance 0.894 to 0.895. The multiplier the head's sd needs for 90% coverage rises with the gap:
on the target rows 1.06, 1.14, 1.22, 1.21, 1.25, 1.31 across the six bins, with bands that resample
whole units, while the closed form's stays within a few per cent of one in every bin. Rescaling by
the best single factor the target rows admit hits 90% on average and still runs 0.936 to 0.872 by
bin, so the failure is a slope and one number cannot straighten it.

The aggregate contrast between what the head needs on the training rows of held-out units (1.026)
and on the target rows (1.201) is largely a difference in gap mix rather than a difference between
seen and unseen rows, and the notebook decomposes it: putting the target rows' per-bin multipliers
on the training rows' gap distribution accounts for 74% of the contrast with no path memory and 36%
with it, leaving +0.046 and +0.123. So the head is miscalibrated both because a row is far and
because it is unseen, in a share that depends on the truth.

Three alternative explanations are ruled out rather than argued away. Undertraining: on a 3000-step
budget the validation loss bottoms at step 75 and is 1.1 worse at the ceiling, and the scored fits
stopped between 25 and 100 of their 400 steps. Capacity: refitting the same arm with a hidden state
five times wider leaves the slope where it was, 0.880 to 0.797 with no path memory and 0.837 to
0.758 with it, and costs accuracy rather than buying it, closing 45% and 15% against the narrow
arm's 54% and 23%. And crediting the wrong mechanism: the fitted `W` lands in the flat part of
`max(0, .)` in 8 of the 20 fits, leaving the gate at exactly 1, so there the published input decay
contributed nothing and the hidden-state decay carried the gap alone, which is why every fit's
initialisation varies with its panel's seed rather than starting from the same weights.

The closed form's variance is not fitted at any gap, and it survives the wrong covariance family.
With the unit effect drawn from a Matern 3/2 the exponential fit reports a range of 6.98
[6.41, 7.27] where that truth's own correlation falls to 1/e by 5.05, and its coverage still runs
0.905 to 0.878; from a sum of two exponentials with ranges 1 and 16 it reports 2.99 and runs 0.898
to 0.916. The exponential control on its own draw reports 4.04 against a 1/e distance of 4.10 and
runs 0.903 to 0.897. The interval also stops growing: it settles at the marginal sd and is 99% of
the way there by about 2.2 ranges past the unit's last row.

What one number in place of that curve costs is priced over the gaps the panel actually produces
rather than a hand-picked grid, using the oracle's own conditional sd: it runs 0.604 to 1.106 over
18,971 target rows, a factor of 1.83, and a constant half-width of 1.60 that averages 90% delivers
0.956, 0.921, 0.899, 0.884, 0.873, 0.865 by bin.

On the mean the arms trade places. Where the truth is a Gauss-Markov unit effect, part 6's two
closed-form stages close 75% of the distance to the oracle and GRU-D 54%, while three guessed
exponential averages of the covariate path are worse than not having them at -10%. Where the truth
also carries a nonlinear functional of that path, which no covariance over observation times can
express, GRU-D closes 23% against the closed form's 13%, the guessed columns 36%, and the columns
with the closed form on their residuals 50%, which is the best arm here on both the mean and the
interval. In RMSE that is 1.056 for GRU-D against 1.021 with no path memory, 1.531 against 1.602
with it, and 1.337 for the two together. Fitting the columns and the kernel jointly in GPBoost
instead gives the same mean, 1.340, and a broken interval: its noise variance goes to zero and it
covers 0.782, against 0.901 for the two stages on out-of-fold residuals.

Guessing that path memory is forgiving in both of its parameters. A single exponential average
closes 0.261 at a rate of 0.422 and 0.365 at 2.371 against a true rate of 1, which itself closes
0.369, and two columns at 0.4 and 2.5 close 0.370. Replacing the nonlinearity the truth averages
with a quadratic basis closes 0.363 against that 0.370, though that basis contains `x2**2`, one of
the two terms of the truth's `beta`, so it measures the price of a spanning set rather than of a
basis blind to the truth. The scan is asymmetric: a rate 30x too slow closes -0.036 and a rate 30x
too fast still closes 0.213, so guess high. And the same straddling pair on panels with no path
memory at all closes -7%.

The two-stage covariance fit holds down to thirty units, recovering a mean unit-effect variance of
1.05 and a mean range of 3.09 against a truth of 1.0 and 4.0, though one seed puts the range at
1.59, so the small-panel failure is a biased range rather than a divergence. Given path memory it
attributes it to the unit effect instead: the fitted variance comes back 2.27x its
path-memory-off value and the fitted range 0.42x, which against the truth is 2.30x and 0.40x.
Coverage stays at 90%, so no calibration table gives that away.

The sequence arm runs in a separate process. `lightgbm` and `torch` each ship their own OpenMP
runtime and on macOS whichever initialises first owns it, so importing `torch` before the first
`lightgbm` call kills the interpreter with no traceback.

![what the decay reaches, and what it does not](figures/panel/panel_sequence_models.png)

About eight minutes on an Apple-silicon laptop, longer on Colab's shared cores plus the torch
install: the thirty GRU-D fits run one after another in a single-threaded subprocess, so more cores
do not help.

### panel_coverage_by_gap

Split conformal on the panel from `panel_sequence_models` with its path memory off, one model
throughout, changing only the rows the 90% interval is calibrated on. Calibrated on a backtest, one
width covers 0.906 in total and runs from 0.955 on rows just after the cut to 0.873 on the farthest.
Calibrated on random training rows it covers 0.772, because those rows sit a median 0.41 from a
training row of their own unit against 2.45 for the rows scored. A width per gap bin holds 0.902 to
0.914 in every bin, averaged over five seeds; on a single panel it flattens the slope rather than
removing it. A width scaled by the kernel's sd is flat about a point under nominal, because the
quantile is taken on the calibration model and spent on the deployed one, whose reported sd shrinks
by more than its errors do.

Rows of one unit are not independent calibration draws: 159 rows from 10 units spread like about 61
independent rows.

![coverage by gap, and what a calibration unit is worth](figures/panel/panel_coverage_by_gap.png)

Under a minute on a laptop CPU.

## CatBoost

| Notebook | Topic | Colab |
|---|---|---|
| [catboost_rmsewithuncertainty_conformal](notebooks/catboost/catboost_rmsewithuncertainty_conformal.ipynb) | Turning the CatBoost `RMSEWithUncertainty` sigma into a calibrated 90% interval, and which held-out diagnostic predicts a lopsided one | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/catboost/catboost_rmsewithuncertainty_conformal.ipynb) |
| [catboost_sglb_knowledge_uncertainty](notebooks/catboost/catboost_sglb_knowledge_uncertainty.ipynb) | Checking CatBoost's SGLB knowledge uncertainty against the actual error on a known function | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/catboost/catboost_sglb_knowledge_uncertainty.ipynb) |
| [catboost_quantile_multiquantile_cqr](notebooks/catboost/catboost_quantile_multiquantile_cqr.ipynb) | What a CatBoost quantile band actually covers, when `MultiQuantile` is enough and when it needs conformalizing | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/catboost/catboost_quantile_multiquantile_cqr.ipynb) |
| [catboost_boost_from_average](notebooks/catboost/catboost_boost_from_average.ipynb) | What CatBoost's `boost_from_average` fixes in a model tuned on a ranking metric, and what it leaves | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/catboost/catboost_boost_from_average.ipynb) |
| [catboost_interventional_shap](notebooks/catboost/catboost_interventional_shap.ipynb) | What interventional SHAP says about a model, which predictions it averages, and what CatBoost's `Exact` computes | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/catboost/catboost_interventional_shap.ipynb) |

### catboost_rmsewithuncertainty_conformal

Builds a 90% interval from the `RMSEWithUncertainty` head three ways (raw, sigma-normalized
conformal, CQR at nominal 5/95 and 10/90) on one synthetic and two public datasets, measuring
coverage, width and where the misses land.

It also tests which held-out diagnostic predicts a lopsided interval. Skewness of the normalized
residuals does not: on diamonds it ranges 0.38 to 5.58 across four hyperparameter settings while
the miss imbalance stays between 0.4 and 0.8 points. Bowley skew and the ratio of the 5th and 95th
percentiles do.

![coverage split](figures/catboost/catboost_rmsewithuncertainty_conformal.png)

About five minutes on a free Colab CPU.

### catboost_sglb_knowledge_uncertainty

`posterior_sampling=True` plus `virtual_ensembles_predict` reports knowledge uncertainty from a
single model. This notebook measures that signal against the truth: the data comes from a known and
bounded 2D function, so every test point has both a reported uncertainty and a real error, and no
region is intrinsically harder to predict than another.

Both uncertainty columns are variances, so the notebook square-roots them before comparing them
with an error in the units of the target. In a gap cut out of the training data the model is 8.2x
more wrong than on covered data while the reported uncertainty is 1.1x. Past the edge of the range
the error is 20x, the signal is one constant across all 800 test points, and the total uncertainty
comes to 0.66x, below the covered level on all ten runs. A nearest-neighbour distance to the
training set ranks the error at 0.78 against 0.00 for knowledge uncertainty.

![knowledge uncertainty against error](figures/catboost/catboost_sglb_knowledge_uncertainty.png)

About a minute on a free Colab CPU.

### catboost_quantile_multiquantile_cqr

The same 90% band built three ways (two separate `Quantile` models, `MultiQuantile` on the outer
pair, and `MultiQuantile` on ten levels) across the three datasets from the conformalized quantile
regression paper, at three hyperparameter settings and eight seeds.

None of the 27 seed-averaged raw bands reached the level it claimed; they run from 55.6% to 89.8%.
How hard the trees are fitted lowers coverage on every arm, and the ten-level arm falls furthest:
on concrete at the hardest setting the gap between arms is wider than the gap between settings.
Conformalizing centres every dataset on 90% and holds there across a training sweep where the raw
band climbs from 61% at a 500-row pool to 86% at 36,584.

Asking one model for ten levels ran about 3x faster than fitting ten and crossed far less often, on
4% to 74% of rows against 24% to 97%. It is still not the best answer to crossing: sorting each row
of predictions removes crossings outright and lands the individual levels closer than the joint
model as fitted in all nine settings, and closer than the joint model sorted too in eight. A
synthetic case separates where the shared structure shows from where it costs: at the light setting
the arms are within 0.001 of each other on pinball loss, and only once the fit is hard does sharing
cost, about 2% for the pair and 7% for ten levels.

![raw and conformalized coverage against training size](figures/catboost/catboost_quantile_multiquantile_cqr.png)

About fifteen minutes on a laptop CPU.

### catboost_boost_from_average

CatBoost starts `Logloss` and `MultiClass` from uniform probabilities, where XGBoost 3.2 and
LightGBM 4.6 start from the class prior (LightGBM's docs list its `boost_from_average` for binary and
`multiclassova` only, but 4.6 applies it to softmax multiclass too). `boost_from_average=True` fixes
that on binary data only;
on multiclass data a baseline passed through `Pool` does it, and prediction has to pass it again.

The notebook refits the ten worst-calibrated CatBoost datasets of a small-data benchmark tuned on
PR AUC with the hyperparameters that tuning chose, once from each start. The prior start takes the
confidence gap on thyroid from -0.274 to -0.030 and on appendicitis from -0.233 to +0.005, and
leaves `led7digit`, whose prior is nearly uniform, as underconfident as it was. Over 108 datasets
it improves Brier on 51 of the 78 imbalanced ones (p = 0.0005), changes nothing on average on the
30 nearly balanced ones (p = 0.72) and does not move PR AUC (p = 0.53). Where all three boosters
got a small training budget, it brings CatBoost's gap from -0.096 to -0.025, level with XGBoost
(-0.038) and LightGBM (-0.034). What it cannot fix is the small budget itself, which a ranking
metric does not penalise.

![Brier score from each start](figures/catboost/catboost_boost_from_average_brier.png)
![Confidence gap from each start](figures/catboost/catboost_boost_from_average_gap.png)
![ECE from each start](figures/catboost/catboost_boost_from_average_ece.png)

Under a minute of compute on a laptop CPU; a free Colab CPU is several times slower.

### catboost_interventional_shap

Three quantities share the name SHAP: interventional, observational and path-dependent TreeSHAP.
On Gaussian data with a known truth and a correlated non-cause `x2`, the notebook computes all
three on the same CatBoost fits. Interventional credit for `x2` follows the fit: 0.03 when the model
barely splits on it, 0.10 when `rsm` forces it to, and exactly zero when `x2` is ignored. An
observational oracle gives it about 0.7 in all three cases, because the information is in the data
whether or not anyone reads it. Path-dependent sits between the two, closer to interventional.

The interventional number is an average of predictions on hybrid rows. At correlation 0.9, of the
hybrids that swap `x2` alone two fifths lie beyond a Mahalanobis distance that 3% of real rows
reach and an eighth beyond the farthest training row; over all of them the error against the
truth is twice that on real rows, and in the farthest bin the fits disagree with each other most.
In the middle distance bin a hybrid is predicted better than a real row: real rows get that far through a thin tail of the data, hybrids with ordinary coordinates off the correlation ridge. What separates them is where they sit.
The background is part of the definition: it sets the base value, what a row is explained relative
to, and a sampling error that falls as `1 / sqrt(n)` because the attribution is linear in the
background.

CatBoost's `shap_calc_type="Exact"` turns out to be the interventional value with the training set
as background, read off the leaf weights of its symmetric trees: it matches `reference_data` on
the training set to floating-point error, with no subsampling error and in a fraction of the time.
The background is the weighted training set if the fit was weighted, and `init_model`, CTR splits
on categorical features and `model_output="Probability"` are its exceptions. The shap library's
interventional path for CatBoost is an order of magnitude slower than the native call on one
thread and more against CatBoost's default threading, drops the model's bias from its base value,
and fails on trees without a split and on non-symmetric trees. On a categorical model the native
value is not the interventional value of the raw inputs until `max_ctr_complexity` is set to one,
because CatBoost's default CTRs on feature combinations couple the inputs.

A last cell shows that an interventional attribution is not a causal effect: with the confounder hidden from the model, the slope of the attribution to `x2` is +1.29 against a true effect of -0.5, and -0.41 when the confounder is visible.

![where the hybrids take the model, and three numbers for x2](figures/catboost/catboost_interventional_shap.png)

Under a minute on a laptop CPU, several times that on a free Colab CPU.

## Model comparison

| Notebook | Topic | Colab |
|---|---|---|
| [model_comparison_paired_cv](notebooks/model_comparison/model_comparison_paired_cv.ipynb) | Why a t-test over cross-validation folds reports a difference that is not there, what pairing is actually worth, and which standard error survives a redraw | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/model_comparison/model_comparison_paired_cv.ipynb) |
| [model_comparison_decision](notebooks/model_comparison/model_comparison_decision.ipynb) | Turning a paired comparison over many datasets into a decision: the margin set first, equivalence as a verdict, and the three things that move it without touching the data | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/model_comparison/model_comparison_decision.ipynb) |
| [model_comparison_proportion_bounds](notebooks/model_comparison/model_comparison_proportion_bounds.ipynb) | Reading one test set: whether a model's share clears a threshold, which interval and confidence level that takes, and whether B beats A on the same rows | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/model_comparison/model_comparison_proportion_bounds.ipynb) |
| [model_comparison_run_noise](notebooks/model_comparison/model_comparison_run_noise.ipynb) | Run noise on real data: how far the seed moves accuracy, how often two seeds of one procedure test as different, and how far a hyperparameter search's winner reads above its true accuracy | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/model_comparison/model_comparison_run_noise.ipynb) |

### model_comparison_paired_cv

RandomForest against ExtraTrees on `breast_cancer`, Brier score per fold, 10 x 10 repeated stratified
CV, with a seed of its own for every forest fit. The two models' fold scores correlate 0.96, so
pairing the folds cuts the standard error 4.35x; against a linear model, where the correlation is
0.70, it cuts it 1.80x.

Dividing the spread of the fold differences by the square root of the fold count treats 100
overlapping training sets as 100 independent measurements. The Nadeau and Bengio (2003) factor
`1/J + n_test/n_train` inflates that standard error 3.48x at this design, which moves the forests'
difference from p = 1.6e-8 to p = 0.08 and leaves the linear model's at p = 0.0037. Repeats do not
help: each repeat is a complete pass over the same rows, and the spread between the 10 repeat means
is 0.00088 where independent folds would give 0.00143. Sharing a `random_state` between two models is
not pairing either, with correlations of -0.01 and -0.11 on a shared seed against -0.12 and +0.05 on
independent ones, on a standard error of about 0.10.

Which standard error is right is settled by redrawing: one population cut into 40 samples of 600
rows, the whole comparison rerun on each. The difference moves between samples with an sd of 0.00208,
which is 1.81x the naive standard error and 0.67x the corrected one. The naive 95% interval holds the
average of those samples 80% of the time, the corrected one 100%, so the correction bounds the
uncertainty rather than pricing it.

![the same folds under four standard errors](figures/model_comparison/model_comparison_paired_cv.png)

About five minutes on a laptop CPU, longer on Colab's shared cores: nearly all of it is the 2900
model fits, which run at `n_jobs=2`.

### model_comparison_decision

CatBoost tuned from a uniform start against the same model re-tuned from the class prior, one paired
difference per dataset over 108 datasets of a small-data benchmark, read as a decision rather than as
a p-value. The quantity settles the answer first: on the 30 balanced datasets the signed confidence
gap gives p = 0.015 and the absolute gap, computed from the same two columns, gives p = 0.14.

With the margin fixed before the run (0.005 for PR AUC, 0.01 for the absolute gap) the same
comparison splits three ways. PR AUC over every dataset is equivalent, its interval -0.0024 to 0.0017
sitting at half the band, where its Wilcoxon p of 0.31 on its own says nothing. PR AUC on 15 datasets
is unclear, with an interval twice the band. The absolute gap over every dataset is better, -0.0283
to -0.0111, and on the balanced subset alone it is unclear.

Three things then move a verdict without touching the data. Of 2000 random subsets of 15 datasets,
78% are unclear; at 60 the equivalent verdict is reached by 96% of subsets of these datasets but only
81% of resamples standing in for a fresh comparison of that size. Moving the margin to 0.0125 turns
the calibration verdict from better to unclear, and shrinking the PR AUC margin to 0.002 does the
same to equivalence. Merging sibling datasets into 95 families, which is a lower bound on the
clustering because it only catches variants that differ by a trailing token, moves the calibration
interval to -0.0258 to -0.0086 and flips it to unclear, by moving the mean rather than by widening
the interval.

![the same pair under four readings](figures/model_comparison/model_comparison_decision.png)

Seconds on any CPU: it reads one published table and does arithmetic.

### model_comparison_proportion_bounds

Two questions about one labelled test set, answered from counts alone. Does the true share clear a
threshold of 0.90? At 29 of 30 the one-sided 95% Wald bound says yes and Wilson's says no; at 30 of
30 Wald's interval has zero width. Summing exact binomial probabilities shows how often each bound
lies above the truth at n = 30: Wald's miss rate climbs towards one as the true share does, Wilson's
stays near nominal and turns cautious at the top. The library trap is the confidence level:
`proportion_confint(alpha=0.05)` is a one-sided 97.5% bound at its lower end.

A bar on the lower bound is stricter than the same bar on the observed share, and lowering the
confidence level to reach it raises the chance of passing a model that sits exactly on the
threshold. The second question is paired: two models scored on the same 1000 rows, where an
unpaired test overstates the variance of the difference and McNemar's test finds it significant.
Against a margin of one accuracy point set in advance, the same difference is still unclear.

![how often a one-sided 95% lower bound lies above the truth](figures/model_comparison/model_comparison_proportion_bounds.png)

Seconds on any CPU: it does arithmetic on counts.

### model_comparison_run_noise

Real datasets and real models, nothing simulated: 108 SmallDataBenchmarks datasets and 9 large
binary OpenML datasets, each of the large ones trained on 5000 rows. Four families: CatBoost with
default parameters, CatBoost with Bernoulli row and feature sampling, LightGBM with bagging and a
small MLP, 40 seeds each with the training rows fixed. On the three datasets checked, the same seed
reproduced every prediction bit for bit on CPU. For the tree ensembles no shift of the population
accuracy by the seed is detectable at the median; the SD across seeds on a test set comes from which
few unstable rows flip. On the large datasets two tree runs disagree on so few rows that McNemar's
test on them stays below its nominal 5% at the median, from 200 to 1000 test rows, and reaches it
for LightGBM at 5000. The MLP, whose seed does shift its accuracy on the large datasets, passes
nominal once the test set is large. Welch's test on five seeds against five stays near nominal.

A CatBoost search with Optuna, TPE and Random, 200 trials repeated ten times on each of 8 datasets,
with a 20 000-row holdout the search never sees: the winner's validation score runs further ahead
of its holdout accuracy the more trials there are, and from 50 to 200 trials the reported score
moves several times more than the winner's real accuracy. Re-running the top five with fresh seeds
on fresh rows lowers the loss against the best trial by 0.04 to 0.19 points at the median over the 8
datasets, not on every dataset and not clearly at the smallest budgets, for 25 more fits and two
more validation sets.

![false alarms between seeds, and the search winner's inflation](figures/model_comparison/model_comparison_run_noise.png)

Seconds on a laptop CPU: the notebook reads 2.5 MB of cached results. The experiments behind the cache,
`scripts/run_noise_experiment.py`, took about 6 hours on 7 CPU cores.

## Uncertainty

| Notebook | Topic | Colab |
|---|---|---|
| [uncertainty_attribution_shap](notebooks/uncertainty/uncertainty_attribution_shap.ipynb) | Whether attributing a prediction interval's width with SHAP recovers the features that actually drive the uncertainty | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/uncertainty/uncertainty_attribution_shap.ipynb) |
| [score_sensitivity_venn_abers](notebooks/uncertainty/score_sensitivity_venn_abers.ipynb) | How large a week-over-week move in a propensity score has to be before it means anything, and whether a Venn-Abers interval tells you | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/uncertainty/score_sensitivity_venn_abers.ipynb) |

### uncertainty_attribution_shap

There is no library for asking which features make a row uncertain, so the common recipe is to take
the interval width as a target, fit a second model to it and read that model's SHAP values. This
notebook runs that recipe on data where the answer is known in advance: six features, one job each,
with the noise scale driven by one of them and a slice of another's range cut out of the training
data.

The recipe does rank the two real sources above the three features that drive no uncertainty, 35%
and 29% against about 8% each. It does not separate them. The interval width is dominated by the
data variance, which runs about 740x the knowledge variance here, so attributing the width
attributes the noise; reading the knowledge column instead gives the hole feature less credit than
the width already gave it. Attributing the true noise function, where the correct answer is not in
doubt, still sends a quarter of the credit to a copy correlated 0.985 with the real driver.

Distance to the nearest training row puts the hole feature first on all twelve seeds, at 48%
against about 10% for everything else.

![attribution of five uncertainty targets](figures/uncertainty/uncertainty_attribution_shap.png)

Two interventions follow. Putting rows back into the hole cuts the error there by a factor of eight,
three quarters of it from the first 5% of rows, but the interval width falls and then drifts back up
to slightly above the width outside: the excess from thin coverage goes away and a floor remains.

![putting the hole's rows back](figures/uncertainty/uncertainty_fill_sweep.png)

Withholding columns turns the same design into the case where the driver of the spread was never
recorded. Hide it and leave its correlated copy, and the copy takes 48% of the credit where
renormalisation alone would give 20.5%, a confident answer naming a feature that causes nothing.
Hide both and the width goes on varying and the surrogate goes on ranking, while the correlation
between that width and the true noise level falls from 0.71 to zero.

![what happens when the driver is withheld](figures/uncertainty/uncertainty_hidden_cause.png)

About three minutes on a laptop CPU.

### score_sensitivity_venn_abers

The companion to `uncertainty_attribution_shap`, asking the same question from the other end: not
what makes an interval wide, but how large a week-over-week move has to be before it is worth
explaining. A week here is one refit on a training window that has rolled forward, with the seed
held fixed, so every bit of movement comes from the data rather than from the fitting routine.

Over twenty-four pairs of weeks the median customer's score moves 0.042 with nothing about them
changed, and 43% move at least the five points the exercise set out to explain. The mean Venn-Abers
width across the same customers is 0.008, and the 95th percentile of the noise is eighteen times it.
That is not a defect in Venn-Abers: it describes the mapping from score to probability, not how far
the score itself moves when the model is refit, and the fitted model is an input to it.

![the week-over-week move with nothing changed](figures/uncertainty/score_noise_floor.png)

Three levers, each scored on the floor and on what it buys at a fixed five percent false alarm rate.
Carrying over 98% of last week's window still leaves a floor of 0.127. Sixty-four times the training
data takes detection from 13% to 63%. Averaging ten customers reaches 59% for nothing, and fifty
reach 99%, until the whole book drifting together, 0.007 here, puts a floor under that too.

![what moves the floor](figures/uncertainty/score_noise_levers.png)

Whether the floor can be spent unevenly is the last question, and it needs a per-row predictor of
how much a customer moves. Conditioning on the score is what makes the test able to fail: `p(1 - p)`
scores 0.28 overall and 0.01 inside bands of the score, against a permutation chance level of 0.08.
The Venn-Abers width clears nothing either way. The distance to the nearest training row is the only
production-available candidate above its own chance level once the score is held fixed, 0.12 against
0.07, and over only the driving features 0.13. That is real, and far too weak to carry a threshold: on
held-out weeks no per-row rule beats one global threshold.

![what predicts which customers move](figures/uncertainty/score_noise_predictors.png)

About three minutes on a laptop CPU.


## LightGBM

| Notebook | Topic | Colab |
|---|---|---|
| [lightgbm_linear_tree_regularizers](notebooks/lightgbm/lightgbm_linear_tree_regularizers.ipynb) | Which LightGBM regularizers keep exact TreeSHAP and monotone constraints, and what `linear_tree` loses | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/lightgbm/lightgbm_linear_tree_regularizers.ipynb) |
| [lightgbm_dart_slice_plot](notebooks/lightgbm/lightgbm_dart_slice_plot.ipynb) | Why DART can look better than `gbdt` and `goss` on an Optuna slice plot: the step `learning_rate / (1 + k)`, what a learning-rate range that starts at 0.1 does to it, and how much of the picture is the search itself | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/lightgbm/lightgbm_dart_slice_plot.ipynb) |

### lightgbm_linear_tree_regularizers

LightGBM's regularizers shape trees whose leaves are constants; `linear_tree` fits a linear model in
each leaf. On a toy that increases in `x0`, the notebook runs two checks over three seeds for each
configuration: whether `pred_contrib` sums to the raw score, and whether an increasing constraint
on `x0` holds along a sweep of 200 rows.

`reg_lambda`, `path_smooth`, `min_child_samples`, `max_depth`, row and column subsampling,
`extra_trees`, `dart` and `goss` all pass both: the sum matches to below 1e-13 and no row ever
steps down. With `linear_tree` LightGBM and `shap.TreeExplainer` refuse to compute TreeSHAP, every
sampled row steps down somewhere, and a large share of all grid steps go down. `linear_lambda=10`
cuts that share but does not remove it. Most of the down steps happen with the row in the same leaves,
where the summed leaf coefficients on `x0` turn negative; the largest drops come where the row changes
leaf and the leaf models on the two sides do not meet.

![one row along x0, constant leaves vs linear_tree](figures/lightgbm/lightgbm_linear_tree_monotone.png)

Under a minute on a laptop CPU, several times that on a free Colab CPU.

### lightgbm_dart_slice_plot

LightGBM 4.6.0 adds each new DART tree with weight `learning_rate / (1 + k)`, where `k` is the number
of trees dropped that round, so DART's step shrinks as training goes on. The notebook asks whether
that is why DART trials sit lower than `gbdt` and `goss` trials on an Optuna slice plot when the
learning rate is searched on [0.1, 1]. The setup is a common one: `boosting_type` as a categorical
parameter in one TPE study, 50 to 300 trees, no early stopping, selection on validation log loss. The
data are Bank Marketing, six more OpenML datasets and a synthetic generator with label noise from 0
to 0.4, over three seeds.

At a fixed number of trees the step is real. DART's best learning rate in a sweep is a median 3.1
times `gbdt`'s, where the weights predict 3.6, and it is higher on all seven real datasets. On the
synthetic data DART leads `gbdt` on [0.1, 1] by an amount that grows with the label noise, and is
level on [0.001, 1]. In the Optuna studies the range does change who looks better: DART's best trial
beats `gbdt`'s in 14 of 18 studies on [0.1, 1] and in 2 of 18 on [0.001, 1]. But in 35 of 36 studies
DART wins exactly when TPE gave it the most trials, and with one study per mode on Bank Marketing its
lead on [0.1, 1] is no longer distinguishable from zero. Of the three predictions written before the
run, one fails in the studies and holds in the sweeps: that DART's lead on [0.1, 1] grows with the
noise. The notebook shows a mechanism, not how often it decides a real search; for DART on 131 small
datasets with nested cross-validation see
[SmallDataBenchmarks](https://github.com/firefly1248/SmallDataBenchmarks/blob/master/Findings_notes.md#dart-buys-nothing-over-tuned-lightgbm-or-xgboost).

![best learning rate and DART's gap to gbdt against label noise](figures/lightgbm/lightgbm_dart_slice_plot.png)

Written for lightgbm 4.6.0, optuna 4.7.0 and scikit-learn 1.7.2. The full run took about 5.5 hours on
14 CPU cores, plus about 20 minutes for the one-study-per-mode control. The notebook reads the
cached results in `results/lightgbm/dart_slice_plot/` and runs in under a minute in a clone, in about
two minutes from the pinned copy on GitHub; in a clone, deleting a CSV recomputes that step.


## Gradient boosting defaults

| Notebook | Topic | Colab |
|---|---|---|
| [gbdt_defaults](notebooks/gbdt/gbdt_defaults.ipynb) | What XGBoost, LightGBM and CatBoost run with when called with no arguments, read from fitted models and checked against the docs of the installed versions | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/gbdt/gbdt_defaults.ipynb) |

### gbdt_defaults

XGBoost 3.4.1, LightGBM 4.7.0 and CatBoost 1.2.10 with no arguments. XGBoost and LightGBM build 100
trees at a fixed learning rate of 0.3 and 0.1, and `xgb.train` builds 10 rounds. CatBoost builds 1000
trees at a rate it computes from the rows and the iterations, 0.008 on 500 rows and 0.099 on 200 000
rows at 1000 iterations, and it computes the rate differently once an `eval_set` is passed: on
`phoneme` 0.017 without it and 0.042 with it. On CPU CatBoost boosts in `Plain` mode at every size;
the switch to `Ordered` below 50 000 rows applies on GPU only, and only from 500 iterations.
XGBoost's `min_child_weight=1` means at least `1 / (p (1 - p))` rows per leaf on the first tree
only, and LightGBM's `min_data_in_leaf=20`
is not a row count after the first tree on binary data. With defaults XGBoost and LightGBM give the
same predictions for every seed; CatBoost does only with both `bootstrap_type="No"` and
`random_strength=0`. On 500 to 10 000 rows of `adult` all three overfit with their defaults, XGBoost
the most and CatBoost the least; at a matched learning rate of 0.1 LightGBM overfits more than XGBoost,
so the order of the defaults comes from the learning rate, not the growth policy. Over five splits of
`phoneme` the three defaults differ by 0.010 in mean test log loss and the best library changes with
the split; an `eval_set` moves CatBoost's test log loss by about as much, and the sign depends on the
split.

![test log loss against the number of trees, default parameters](figures/gbdt/gbdt_defaults_curves.png)

About three minutes on a laptop CPU, also when limited to two cores. A free Colab CPU is slower.


## Causal inference

| Notebook | Topic | Colab |
|---|---|---|
| [twfe_dml_demo_with_tuning](notebooks/causal/twfe_dml_demo_with_tuning.ipynb) | What two-way fixed effects removes from a panel, what it leaves, and how DML with a random forest and Optuna-tuned nuisance models handles the rest | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/causal/twfe_dml_demo_with_tuning.ipynb) |

### twfe_dml_demo_with_tuning

A synthetic panel of 20,000 entities over 12 periods with a true effect of 1.0, an unobserved
entity-level confounder and observed covariates that enter selection and outcome through their
squares. Naive OLS gives 2.31 and TWFE with linear controls 2.49: demeaning removes the
unobserved confounder, but the quadratic terms stay. TWFE with DML on raw demeaned covariates gives
1.82. Adding the squares computed before demeaning gives 1.002, with a 95% interval that covers 1.0.
Tuning the random forest with Optuna on R-loss or on the variance of the orthogonal score picks the
same hyperparameters and gives 1.003.

About four and a half hours on a 14-core laptop CPU; random-forest cross-fitting on 240,000 rows
dominates. Lower `N_ENTITIES` for a quick run on Colab.

## Classification metrics

| Notebook | Topic | Colab |
|---|---|---|
| [classification_metrics_by_decision](notebooks/classification_metrics/classification_metrics_by_decision.ipynb) | Which classification metric answers which decision: expected value, a working point, a fixed review capacity, a cap on one error, review zones, uplift and ranking over the whole list | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/classification_metrics/classification_metrics_by_decision.ipynb) |

### classification_metrics_by_decision

Each section takes one decision made from a classifier's output and shows which metric answers it
and which one misleads. The running example is card fraud with analyst review: 100,000 transactions
a day, 0.5% of them fraud, a stopped fraud worth 200 and a review costing 5. Scores follow an
equal-variance binormal model, so TPR, FPR, precision and profit at a threshold have closed forms;
the notebook computes them analytically and checks them against a simulated day.

A fraud model with ROC AUC 0.97 earns the most, 61,479 a day, by reviewing 2,972 transactions at
precision 0.128 and F1 0.22; its best-F1 point earns 39,886. The same model trained as if the classes
were balanced keeps ROC AUC and PR AUC, reviews 52,131 transactions at the same threshold and loses
160,992, while at its equivalent threshold it selects exactly the same transactions. Two models with
ROC AUC 0.95 catch 423 and 165 frauds with 450 reviews a day, and which of them is better flips
between a 0.1% cap on blocked legitimate transactions and a 95% floor on recall. Keeping the error
rate of automatic decisions under 0.1% takes sending 4.1% of transactions to an analyst. A retention
example shows a perfectly calibrated churn model saving nobody with 1,000 calls where ranking by the
effect of the call saves 300.

![which metric answers which decision](figures/classification_metrics/classification_metrics_summary_table.png)

The table is a judgment that sums up the sections, not a computed result.

Written for numpy 2.4, scipy 1.18, scikit-learn 1.9, pandas 3.0 and matplotlib 3.11. Seconds on any
CPU.

## Imputation

| Notebook | Topic | Colab |
|---|---|---|
| [tensor_double_decomposition](notebooks/imputation/tensor_double_decomposition.ipynb) | What the two-stage Tucker completion summarized in an MDPI review reduces to, whether its Table 3 gains carry over to electricity load, and whether a fourth mode over channels beats a regression on them | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/imputation/tensor_double_decomposition.ipynb) |
| [tensor_ablations](notebooks/imputation/tensor_ablations.ipynb) | Which stage of the two-stage Tucker completion gives its gain, what the two offset corrections cost against simple baselines, where the reduction to matrix models breaks, whether the results hold at 15 minutes and on absolute error, whether the double decomposition beats the authors' own single one, and whether the 4-D tensor's loss to ridge depends on its ranks | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/imputation/tensor_ablations.ipynb) |

### tensor_double_decomposition

Marti-Puig et al. (Water 2019, 11, 1023; Water 2020, 12, 80), summarized by Caiafa et al. (Appl. Sci.
2020, 10, 8481), fill bursts in a cyclic sensor series with Tucker(4,6,1) followed by Tucker(4,7,7).
Once the ranks are capped at what the tensor can carry, the first stage is a rank-4 hour x day matrix
scaled by one number per week and the second is a rank-4 SVD of the hour x (day, week) unfolding, and
the tensor and matrix forms agree to 5e-9 of the frame mean on all 768 frames. tensorly 0.10.0 accepts
rank (4,7,7) on a 3-week tensor and returns a decomposition with relative error 1.0 instead of raising,
and its stopping rule ends early where two singular values are close, so every Tucker fit here runs a
fixed 1000 iterations.

On hourly load of 48 clients of UCI dataset 321, with 8 h and 17 h bursts in 7-week frames, the double
decomposition beats stage 2 alone from the same linear fill by 48% and 80% in median per-burst MSE, and
by 54% and 62% on the review's measure, the ratio of mean MSE, against its 30% and 24%; likely because
stage 2 alone keeps much of its linear starting fill. The review's single decomposition is a different
one, and the double decomposition does not beat it (tensor_ablations, part 6). Against a forward-and-backward AR(24) predictor and
a weekly profile with a local level, the gain is not established at any of the four frame and burst
sizes, and on 3-week frames with 17 h bursts the double decomposition's error is 31% above the
profile's. Dropping the final offset correction, a declared variant whose comparison with the
baselines was added after the run, lowers the mean error everywhere and turns one of those verdicts into
a gain. With 5 of 24 channels out for the same day and 20% of their history left, a 4-D Tucker fit over
channels at its declared ranks (4,7,7,4) is 15% worse in MAE than a ridge regression on the visible
channels (13% with 90% left), although it beats a per-channel 3-D fit by 38%; at ranks tuned on the same
draws it comes level with ridge (tensor_ablations, part 7).

![double decomposition vs stage 2 alone and the baselines, and the 4-D tensor vs a regression on channels](figures/imputation/tensor_double_decomposition.png)

Written for tensorly 0.10.0, numpy 2.5, pandas 3.1, scikit-learn 1.9 and matplotlib 3.11. About 11
minutes on a laptop CPU; a free Colab CPU is slower.

### tensor_ablations

The same 192 bursts as tensor_double_decomposition, with the scheme taken apart. Stage 1 alone comes
within 7% of both stages, and with stage 1 replaced by a rank-4 mean week times one number per week the
median per-burst error matches both stages' to 0.3%; that the tensor form plays no part is the first
notebook's identity check. So the gain over stage 2 alone likely comes from the constrained
first stage; applying stage 2 alone twice lowers its error by 12% at 8 hours. By the declared
rule this explanation is not resolved on MSE at either burst length, and confirmed at 17 h on MAE. The
two offset corrections cost about the same. After Holm over 32 contrasts, dropping the final one or both
gives a gain over the AR(24) predictor in one cell, on MSE only (both comparisons were added after the
first notebook's run, so they are leads), and never over the weekly profile; the source's exact correction formula
changes none of 38 verdicts. A later post hoc check suggests that the second fit lowers the error of stage 1 by 4% to 12%,
and that on 7-week frames its final correction takes that back (+19% at 8 h, +9% at 17 h); 6 of its 8
intervals are undetermined. Stage 2 stops being a matrix model on the 11- to 21-week frames tried if its
rank is read as (4,7,7), and stays one up to 21 weeks if read as (4,7,W). Of the tolerances tried,
tensorly needs `tol` 1e-14 for the two forms to agree to 1e-5 of the frame mean; at its default 1e-4,
even with 1000 iterations, they differ by up to 28%. At the native 15-minute step the signs hold; the
median 8 h gain of the double decomposition over stage 2 alone halves, and on the review's measure it
shrinks from 54% to 37%. On MAE the double decomposition still beats stage 2 alone, by 31% at 8 h.

Two later parts. Against the authors' own single decomposition, a forward-and-backward predictor fill
then Tucker(3,3,1), the double decomposition gains in no cell: on 7-week frames it is 12% and 20% worse
in median MSE at 8 h and 17 h, undetermined after Holm, and on 3-week frames with 17 h bursts it loses
by 54%. The 48-80% above comes from the weaker linear start. Varying all four ranks of the 4-D tensor
(27 combinations), the declared (4,7,7,4) loses to ridge, but with channel rank 8 and day and week ranks
2 or 3 the tensor's median MAE is 5% to 10% below ridge's, undetermined against the 5% band; those ranks
were picked on the same draws, so a tuned tensor comes level with ridge rather than beating it.

Per-burst contrasts: [results_ablations.csv](results/imputation/tensor_ablations/results_ablations.csv).
Written for tensorly 0.10.0, numpy 2.5, pandas 3.1, scikit-learn 1.9 and joblib 1.6. About an hour and
a half of CPU time, spread over all cores.

## Feature selection

| Notebook | Topic | Colab |
|---|---|---|
| [standalone_tests_feature_selection](notebooks/feature_selection/standalone_tests_feature_selection.ipynb) | Why a test that scores one feature at a time misses features that act only together with another, which selectors keep them, and where model-based importances fail too | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/feature_selection/standalone_tests_feature_selection.ipynb) |
| [catboost_select_features](notebooks/feature_selection/catboost_select_features.ipynb) | What CatBoost's `select_features` does, checked against its source: the removal schedule, a step that removes every remaining column, and which `loss_graph` points are measured | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/feature_selection/catboost_select_features.ipynb) |
| [selector_characterization](notebooks/feature_selection/selector_characterization.ipynb) | Where feature selectors work and where they break, in a factorial design over noise columns, many-level categories, correlated copies and the outcome type | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/feature_selection/selector_characterization.ipynb) |
| [redundant_features](notebooks/feature_selection/redundant_features.ipynb) | What a univariate test keeps that the model does not need, which selectors drop it, and what the extra columns cost under a shift | [open](https://colab.research.google.com/github/firefly1248/demo-notebooks/blob/main/notebooks/feature_selection/redundant_features.ipynb) |

### standalone_tests_feature_selection

Correlation, mutual information, the F test, information value and single-feature AUC score one column
at a time, so a feature whose effect needs a partner is invisible to them; Part 2 shows this on three
small simulations (city and price, hour x distance, a linear suppressor). In the city and price case at
weak joint effects, random forest impurity and CatBoost's default importance (PredictionValuesChange)
rank city last in every seed, while permutation importance, LossFunctionChange and drop-column keep it
in the top 2: split-based scores favor the column with more distinct values. On a pool of 196 columns
(14 useful, 4 of them acting only in pairs, and 182 noise) a shadow-feature cutoff keeps all 14 useful
features and about one noise column per run. Part 7 adds pair scans and cutoffs that state their error
in advance (null importances, knockoffs, stability selection).

![a feature's skill alone against its skill in the model](notebooks/feature_selection/standalone_tests_gap.png)

About 4 hours 35 minutes on an Apple M4 Pro with 14 cores, most of it in Part 4. `QUICK=1` gives a
short check run.

### catboost_select_features

Checked against the catboost 1.2.10 source. The number of columns removed per step shrinks
geometrically. When the schedule has a step that removes nothing, PredictionValuesChange and
LossFunctionChange remove every remaining column instead; ShapValues is not affected. One column per
step triggers it whenever the first step removes 2 or more columns. The `loss_graph` points between
refits are estimates, off by up to about 0.007 in log loss. `eval_metric` can change the removal order
through the best iteration, a text column the selection removes still gets a share of the final
model's importance, and a tag cost set through `Pool(feature_tags=...)` does not change the selection
by tags.

About 8 minutes on an Apple M4 Pro with 14 cores.

### selector_characterization

The pool of standalone_tests_feature_selection at interaction strength 0.25, in a full 2^4 factorial
design with 3 seeds per cell: the number of noise columns, the number of levels of the categorical
noise columns, correlated copies of two useful features, and the outcome type. Two public tables
(Default of Credit Card Clients, Diabetes 130-US) and relabeled category codes are added. Model-X
knockoffs and CPSS keep no noise column in any of the 48 runs. The shadow cutoff and PIMP keep about
one noise column per run, and also 3 to 5 of the 5 copies of distance_km: they test a column against
noise, so nothing in them rejects a copy the model uses. ShapRFECV breaks at 1,000 levels; with the
binary outcome it keeps every categorical noise column. L1 drops from 131 to 14 noise columns of 182
at 1,000 levels with the binary outcome, which is one step of its 10-value penalty grid. A CatBoost
refit on the kept columns hides most of these differences.

![how each factor moves the noise columns and interaction-only features each rule keeps](notebooks/feature_selection/selector_characterization_effects.png)

About 20 hours on an Apple M4 Pro with 14 cores; every run is saved, so an interrupted execution
resumes. `QUICK=1` gives a short check run.

### redundant_features

Three copies of a small causal graph plus 50 noise columns, in a 2 x 2 design: how strongly an
upstream cause or a proxy tracks a direct cause, and whether the direct causes are measured with
noise. Twelve selection rules and rankers are applied to every run, and CatBoost is refitted on each
kept set and scored on a fresh draw and under six shifts.

Nine columns depend on the outcome only through a direct cause: three causes one step upstream,
three two steps upstream, and three proxies. The F test keeps all of them. With exact readings, a
null built by shuffling (shadow features, PIMP) keeps about 8 of the 9 at the stronger link, against
at most 1 on average for model-X knockoffs, and for CPSS when it is told how many columns to keep.
There these columns gain nothing and cost under a shift at the stronger link. With noisy readings 6
of the 9 join the Markov blanket (the smallest set of columns given which the rest say nothing more
about the outcome), so any rule that finds the blanket gains accuracy now and loses more when the
link to an upstream cause or a proxy breaks, and the data cannot say which way to go.

![accuracy on a fresh draw against the extra cost under a shift](notebooks/feature_selection/redundant_features_shift.png)

Under two hours on an Apple M4 Pro with 4 threads (`N_JOBS=4`), on a machine shared with another
job; Part 2 takes most of it. `QUICK=1` gives a short check run.
