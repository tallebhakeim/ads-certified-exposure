# Certified bounds on the interval between pain and burn at 95 GHz

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22028656.svg)](https://doi.org/10.5281/zenodo.22028656)

Source code for the manuscript *Certified bounds on the interval between pain
and burn in 95 GHz millimetre-wave skin exposure* (H. Talleb, submitted to
*Health Physics*). Every number and every figure in that manuscript is produced
by the scripts in this repository.

This is a **safety and injury-risk dosimetry study**. All device parameters are
taken from the open literature. It provides no means of increasing the harmful
effect of any system.

## What it computes

A chain from an incident plane wave at 95 GHz to thermal damage in skin:

    plane wave -> absorbed power density -> transient Pennes bioheat
               -> Arrhenius damage integral -> pain and burn times

with a **guaranteed two-sided bracket** on the spatial discretisation error at
every time step. The coarse space is the exact Galerkin projection of an
enriched space, so the residual is orthogonal to it; the backward-Euler error
recursion then telescopes against a time-invariant adjoint sequence, and one
discrete convolution gives the bracket at every step. Monotonicity of the
Arrhenius integrand carries the temperature enclosure into the endpoints.

## Main results

* The bracket contains an independent reference at every mesh and converges at
  second order, from 1.43 to 0.0125 per cent.
* Run at the fluence of the human-volunteer experiment of Walters et al.
  (*Health Phys* 78:259-267; 2000) with **no fitted parameter**, the model
  reproduces the measured temperature rise to 7.6 per cent.
* The ratio of burn time to pain time stays between 4.56 and 5.33
  over a sixfold change in incident power density. A closed form,
  `R = (dT_burn / dT_pain)^(1/alpha)` with `alpha = 0.613`, reproduces it to
  5.6 per cent on average with alpha fitted from one trajectory.
* The absolute escape window scales as `S^-1.47`: doubling the power
  density divides the available time by 2.8, not by two.
* Against ICNIRP (2020) and IEEE C95.1-2019 above 6 GHz, at 1 W/cm2:

| S (W/cm2) | public RL (s) | occup. RL (s) | +5 deg C (s) | pain (s) | burn (s) |
|---|---|---|---|---|---|
| 0.5 | 0.119 | 0.851 | 3.92 | 10.21 | 46.60 |
| 1.0 | 0.055 | 0.352 | 1.32 | 3.20 | 16.71 |
| 2.0 | 0.026 | 0.154 | 0.50 | 1.10 | 5.89 |
| 3.0 | 0.017 | 0.097 | 0.29 | 0.62 | 3.25 |

  The restrictions are passed before the exposure is felt. At the
  200 W/m2 that ICNIRP associates with its
  5 deg C operational threshold, this model gives
  3.74 deg C, so the anchor of the restrictions is the more
  conservative of the two.

## Layout

    helmholtz1d.py    1D lossy Helmholtz solver with an exact transfer-matrix reference
    ads_phantom.py    95 GHz layered skin phantom and absorbed power density
    ads_transient.py  certified transient Pennes solver and Arrhenius damage
    ads_run.py        validation, verification, endpoints, sensitivity, bursts, scaling
    ads_torso.py      certified exposure map on a trunk and the critical escape speed
    ads_threshold.py  power density above which the escape window stops protecting (R1)
    make_figures_hpj.py  journal versions of the figures (no titles, 600 dpi TIFF)
    ads_limits.py     comparison with the ICNIRP and IEEE restrictions
    make_figures.py   the eleven manuscript figures
    results/          the json output that the manuscript reads
    figures/          the generated figures
    tools/            reference verification and manuscript checks

## Reproducing

    pip install -r requirements.txt
    python3 ads_run.py        # writes results/results.json         (~50 s)
    python3 ads_torso.py      # writes results/results_torso.json
    python3 ads_threshold.py  # writes results/results_threshold.json
    python3 ads_limits.py     # writes results/results_limits.json
    python3 make_figures.py   # writes the figures

`tools/verify_refs.py` resolves every reference of the manuscript against
Crossref and PubMed and is self-contained. `tools/check_manuscript.py` and
`tools/dump_equations.py` take the submitted `.docx` as their input.

## Licence

MIT, see `LICENSE`.
