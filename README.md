# pyGaiafits

Publicly released alongside the manuscript "A Joint Study of Epoch Astrometry and Radial Velocities of Gaia-4b" by Kanodia et al. (accepted for publication in AAS journals, arXiv:2611.15537)


[![DOI](https://zenodo.org/badge/1378793383.svg)](https://doi.org/10.5281/zenodo.23902098)

# Overview

`xo_Astrometry.py` fits Gaia DR4 epoch astrometry (the per-CCD along-scan (AL)
abscissae) for a single source, optionally jointly with radial velocities,
using PyMC3 and `exoplanet`. It always fits a 5-parameter single-star model
first, then any of the other models you ask for: a proper-motion acceleration,
a Keplerian photocentre orbit, both, and either orbit model fitted jointly with
radial velocities. Each is started from the single-star MAP solution,
MAP-optimized, then sampled with NUTS, and compared with the single-star model
by PSIS-LOO. In the joint fits the RV semi-amplitude is by default derived from
the astrometric photocentre amplitude, so one orbit describes both datasets
self-consistently.

Only the along-scan direction enters the likelihood; the across-scan
measurements are not used. These are typically only relevant for bright stars for Gaia
(G < 13).

The script reads the Gaia DR4 epoch astrometry as the archive's `.fits` files
or as `.h5` files from Bhumi, and the DR4 pre-release VOTable used in the
paper. `Code/BatchRuns/` runs the same fits for many stars on a SLURM cluster;
see its README.


# Setup

## Environment

Follow the steps below to create a [virtual environment](https://uoa-eresearch.github.io/eresearch-cookbook/recipe/2014/11/20/conda/), and then activate it.

```
module load anaconda3
conda create -p=~/work/[INSERT VENV NAME HERE] python=3.9
conda activate ~/work/[INSERT VENV NAME HERE]
which python # This should point to the path above
```
Install the packages with versions as shown below - 

## Requirements (last tested on)
```
numpy==1.20.3
scipy==1.8.1
pandas==1.1.4 # Suggestion
matplotlib==3.2.2
arviz==0.11.1
theano==1.0.5
pymc3==3.9.3
exoplanet==0.4.4
astropy==4.2

pymc3-ext==0.0.2
corner==2.2.1
celerite2==0.1.0

```

Then you will follow the instructions below and clone this GitHub repository. See tips [here](https://www.narenvadapalli.com/blog/github-login-using-access-token-via-cmdline/) and [here](https://stackoverflow.com/questions/2505096/clone-a-private-repository-github).

## Directory Structure
You need to have a `DataParentDirectory` with a separate directory for each star (e.g. `Gaia4`, etc.), and then point to this path in 
`Code/Config.py`. Each star's directory holds its config file, which names the star's astrometry and RV files
(see [Input data](#input-data)). I suggest keeping the data files in the star's directory too, but they can be anywhere.

```
pyGaiafits
|   Code
|   |   BatchRuns                 # batch runs over many stars (SLURM), see its README


DataParentDirectory # Point to this path in Code/Config.py
|   Star1Name   
|   |   Star1Name_config.txt      # data files, stellar mass, priors
|   |   EPOCH_ASTROMETRY_Gaia_DR4_<source_id>.fits
|   |   RV_timeseries.csv
|   Star2Name
....
```

# Usage

Run from the repository root (or anywhere — the script puts its own directory
on `sys.path`):

```
# 5-parameter single-star fit (the default)
python Code/xo_Astrometry.py --StarName Gaia4 --RunName SingleStarFit

# single star, then single star + acceleration
python Code/xo_Astrometry.py --StarName Gaia4 --RunName AccelFit --Analysis Accel

# single star, then astrometric orbit without and with an acceleration
python Code/xo_Astrometry.py --StarName Gaia4 --RunName OrbitFits --Analysis Binary,AccelBinary

# single star, then the orbit fit jointly with radial velocities (RV file named in the config)
python Code/xo_Astrometry.py --StarName Gaia4 --RunName BinaryStarAstroRVFit --Analysis BinaryRV

# the same with the RV semi-amplitude sampled on its own, as a consistency check
python Code/xo_Astrometry.py --StarName Gaia4 --RunName JointFitFreeK --Analysis BinaryRV --DeriveKfromA0 False
```

| Argument | Default | Description |
| --- | --- | --- |
| `--StarName` | `Gaia4` | Star directory in `DataParentDirectory`; its config is `<StarName>/<StarName>_config.txt`. |
| `--RunName` | `TestBinaryFit` | Name of the run, part of the result directory's name. |
| `--Analysis` | `Single` | The models to fit besides `Single`, which always runs first, comma-separated (no spaces, or quote the list): any of `Accel`, `Binary`, `BinaryRV`, `AccelBinary`, `AccelBinaryRV` (`Binary+RV` is read as `BinaryRV`). `Single` fits the single-star model only. |
| `--GuessOrbit` | `True` | `True` starts the orbit from the Thiele-Innes grid search in `xo_utils.scan_orbit_init`; `False` from default values. The priors are the same either way. |
| `--DeriveKfromA0` | `True` | `True` derives the RV semi-amplitude from the photocentre orbit; `False` samples it on its own. Only used by the RV models. |
| `--MaxMassRatio` | `1` | Largest companion mass allowed, in stellar masses. Sets the upper edge of the default `a0` prior (see "Companion mass limit"). Use a larger value for neutron stars or black holes, `0` for no limit. |

The defaults are set near the top of the script.

## Models

| Model | Single star + |
| --- | --- |
| `Single` | — |
| `Accel` | acceleration |
| `Binary` | photocentre orbit |
| `BinaryRV` | photocentre orbit + radial velocities |
| `AccelBinary` | acceleration + photocentre orbit |
| `AccelBinaryRV` | acceleration + photocentre orbit + radial velocities |

The models run in this order whatever order they are listed in.

- **Single star** — position offsets (`dRA`, `dDec`), proper motions (`PMRA`,
  `PMDec`), parallax, and an excess along-scan jitter term. The perspective
  acceleration follows from the systemic RV (`st_radv`) in the config.
- **Acceleration** — a constant proper-motion acceleration (`AccRA`, `AccDec`,
  mas/yr²), as in Gaia's 7-parameter solutions: the signature of a companion
  with a period much longer than the data.
- **Photocentre orbit** — Campbell elements (P, a0, e, omega, Omega, i,
  T_peri), with the Thiele-Innes constants (A, B, F, G) recorded as derived
  quantities. The orbit is seeded by default from the Thiele-Innes grid search
  in `xo_utils.scan_orbit_init`, which sets only the starting values, never the
  priors. An orbit much longer than the data mimics an acceleration, so in the
  `AccelBinary` models the default period prior and the grid search stop at one
  observing baseline (`AccelBinaryMaxPeriodBaselines`), and the grid search
  runs on the astrometry with a least-squares acceleration taken out.
- **Radial velocities** — an RV model sharing (P, T_peri, e, omega) with the
  astrometric orbit. By default the RV semi-amplitude is *derived* from that
  same orbit as `K = 2 pi a0 sin(i) / (P sqrt(1 - e^2))`, with a0 converted
  from mas to au by the parallax, so a single Keplerian describes both datasets
  and the companion mass follows from one orbit rather than from two
  separately-measured amplitudes. `--DeriveKfromA0 False` samples K
  independently instead, leaving the astrometric and spectroscopic amplitudes
  free to be compared. A per-instrument offset and jitter and a shared systemic
  trend (none, linear or quadratic, `rvtrenddegree` in the config) are fit
  alongside in both cases.

Deriving K from a0 assumes the photocentre traces the primary's orbit
(a0 = a1, i.e. a flux ratio beta = 0), which holds for a dark companion. The
suggested sequence is therefore to fit once with `--DeriveKfromA0 False` and
confirm that the independently-fit astrometric and spectroscopic amplitudes
agree, then with `--DeriveKfromA0 True` for the final self-consistent
parameters. The photocentre semi-major axis is reported in both mas (`a0_mas`)
and au (`a0_au`).

## Companion mass limit

Without a `pl_orba0` prior in the config, `a0` is uniform in log from 1e-5 mas
up to the `a0` of a dark companion of `MaxMassRatio` stellar masses:

    a0_max = parallax * (m_star * P^2)^(1/3) * q / (1 + q)^(2/3),   q = MaxMassRatio

with `P` in years and `m_star` in solar masses, evaluated at the sampled
period, parallax and stellar mass. Light from the companion only makes `a0`
smaller, so no companion up to that mass is excluded. The default, 1, stops at
a companion as massive as the star. This keeps the fit away from short
periods that would need an impossibly heavy companion.

To search for more massive companions, such as neutron stars or black holes:

```
python Code/xo_Astrometry.py --StarName Gaia4 --RunName HeavyCompanion --Analysis Binary --MaxMassRatio 100
python Code/xo_Astrometry.py --StarName Gaia4 --RunName NoLimit --Analysis Binary --MaxMassRatio 0
```

`--MaxMassRatio 0` gives the earlier prior, `a0` up to 1000 mas. A `pl_orba0`
prior in the config replaces the limit as well. Because the upper edge moves
with the period, the prior on `a0` is narrower at short periods than at long
ones.

The limit uses the stellar mass in the config, through its cube root, so it is
not sensitive to it: a mass 2 times too high loosens the limit by 26%. A mass
that is too high (a young star or an unresolved pair, both brighter than a
main-sequence star of their mass, or a placeholder of 1 Msun for an M dwarf)
only loosens it. A mass that is too low (for example a subdwarf) tightens it
and could exclude a real companion: use `--MaxMassRatio 0` for such stars.

## Leaving out transits

Repeated observations (same transit, time and position) are always removed.
To leave out whole transits, list their `transit_id` values in the config:

```
[Astrometry]
drop_transits = 69266602255218026, 71234567890123456
```

Each run prints the five transits furthest from a single-star least-squares
fit, with their `transit_id`; none of them is removed unless listed.
`ChainSummary` has a `mode` column next to `median` (centre of the fullest of
50 histogram bins of the samples).

## Angle convention

`omega_deg` and `Omega_deg` are the photocentre's argument of periastron and
longitude of ascending node, on the convention used by the Gaia NSS tables.

The astrometry alone cannot determine them. The along-scan model is invariant
under (omega, Omega) → (omega + 180°, Omega + 180°), which traces an identical
path on the sky and reverses only the line-of-sight motion — so `Binary` and
`AccelBinary` constrain the pair only up to that flip, while in the RV models
the radial velocities break it (their MAP optimization starts from both and
keeps the better one).

# Input data

`DataParentDirectory` in `Code/Config.py` can point anywhere. Each star has a
directory `DataParentDirectory/<StarName>/`, which must exist (only the run
subdirectory inside it is created) and holds the config file
`<StarName>_config.txt`. The config names the astrometry and RV files
(relative to the star's directory unless given as absolute paths) and holds the
stellar mass, the systemic RV and any priors. Every setting, with its default,
is listed in `Data/Gaia4/Gaia4_config.txt`; the config is read and checked
before any fit, and an unknown option in `[Planet]` or `[Acceleration]` stops the run.

```
[Stellar]       st_mass, st_masserr1 (required); st_radv (optional)
[Astrometry]    astrometry_filepath (required); source_id (pre-release VOTable only)
[RV]            rv_filepath, rvtrenddegree (required for the RV models)
[Planet]        optional priors on the orbit (Normal or Uniform), e.g. a period range
[Acceleration]  optional priors on AccRA, AccDec
```

The astrometry file can be

- a Gaia DR4 archive epoch-astrometry `.fits` file or a Bhumi `.h5` file, one
  per source; or
- the DR4 pre-release VOTable (BINARY2) holding every source, one row per
  field-of-view transit with per-CCD quantities stored as variable-length
  arrays, read with `astropy` when available and with a dependency-free
  BINARY2 reader otherwise. The config must then also give the star's
  `source_id`.

## RV file format

One csv holding every instrument, one row per measurement:

| column | meaning |
| --- | --- |
| `bjd` | time, BJD |
| `rv` | radial velocity, m/s |
| `e_rv` | RV uncertainty, m/s |
| `inst` | instrument label (lower case column name) |
| `Use` | optional; rows whose value is falsy are dropped |

Per-instrument offsets and jitters are fit for each distinct `inst` value.

## Example data

`Data/` in this repository is a working example, not a required location: the
pre-release VOTable holds 12 sources, and `Data/Gaia4/Gaia4b_GummiHARPSN_HPF2026.csv`
holds 44 RVs of Gaia-4 from four instruments (HARPS-N, HPF, NEID, FIES).
`Data/Gaia4/Gaia4_config.txt` names the Gaia DR4 archive file
`EPOCH_ASTROMETRY_Gaia_DR4_1457486023639239296.fits`, which is not included;
to use the VOTable instead, set in the config

```
[Astrometry]
astrometry_filepath = ../GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml
source_id = 1457486023639239296
```

Point `DataParentDirectory` at `Data/` to reproduce the published fit.

# Outputs

Written to `<DataParentDirectory>/<StarName>/<Prefix>_<RunName>_<StarName>/`,
where `Prefix` is `NSS_wRV_` with an RV model, else `NSS_` with an orbit, else
`SSAccel_` with `Accel`, else `SS_`. Below, `<Run>` is that directory's name.

| File | Contents |
| --- | --- |
| `<StarName>_config_<Run>.txt` | copy of the config used |
| `xo_Astrometry_<Run>.py` | copy of the script as run |
| `Plots_<Run>.pdf` | for each model: orbit-grid initialization (once per grid search), MCMC along-scan and sky plots, posterior summary table, trace plot, and the RV figures when RVs are fit |
| `LOO_<Run>.csv` | PSIS-LOO of every model and likelihood term (and per transit for the astrometry), with the per-point values, for comparing models on the same data |
| `ChainSummary_<Model>_<Run>.csv` | posterior summary table of each model |
| `MCMC_Samples_<Model>.csv` | posterior samples of each model's parameters |
| `CornerPlot_<Model>.png` | corner plot of each model |

Re-running with the same `RunName` reuses the directory and overwrites
these files.

# Settings not exposed on the command line

Edit these near the top of `xo_Astrometry.py`:

| Name | Default | Effect |
| --- | --- | --- |
| `Nchains` | `3` | NUTS chains, and the number of cores requested. |
| `MaxEccentricity` | `0.99` | Upper limit on the eccentricity (`exoplanet`'s Kepler solver fails at e = 1). |
| `AccelBinaryMaxPeriodBaselines` | `1.0` | In the `AccelBinary` models, without a Uniform `pl_orbper` prior in the config, the period prior and the grid search stop at this many observing baselines. |
| `AccelerationPriorSd` | `10.0` | Width (mas/yr²) of the default Normal priors on `AccRA` and `AccDec`, centred on 0. |

Sampling uses `tune=3000`, `draws=2000` per chain and dominates the runtime.


# Citation

If you use `pyGaiafits` in your work, please cite "A Joint Study of Epoch Astrometry
and Radial Velocities of Gaia-4b" by Kanodia et al. (accepted for publication in AAS journals, arXiv:2611.15537), along with the software it is built on:

**Orbit modelling and inference**

- [`exoplanet` v0.4.4](https://doi.org/10.5281/zenodo.4469745) and the
  [`exoplanet` JOSS article](https://doi.org/10.21105/joss.03285)
- [PyMC3](https://peerj.com/articles/cs-55/)
- [`pymc3-ext`](https://github.com/exoplanet-dev/pymc-ext) — pinned here at
  v0.0.2; the repository has since been renamed `pymc-ext` and now targets PyMC ≥ 4
- [Theano](https://arxiv.org/abs/1605.02688)
- [ArviZ](https://doi.org/10.21105/joss.01143)

**Plotting and scientific Python**

- [corner.py](https://doi.org/10.21105/joss.00024)
- [NumPy](https://doi.org/10.1038/s41586-020-2649-2)
- [Matplotlib](https://doi.org/10.1109/MCSE.2007.55)
- [pandas v1.1.4](https://doi.org/10.5281/zenodo.4161697)
- Astropy: [2013](https://doi.org/10.1051/0004-6361/201322068),
  [2018](https://doi.org/10.3847/1538-3881/aabc4f) and
  [2022](https://doi.org/10.3847/1538-4357/ac7c74) — used for unit conversion
  in `xo_Astrometry.py`, and by the astropy VOTable reader in `xo_utils.py`,
  which falls back to a dependency-free BINARY2 parser
