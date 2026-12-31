"""
xo_Astrometry.py -- Bayesian fits to Gaia DR4 epoch (along-scan) astrometry for
one source, optionally jointly with radial velocities, with PyMC3 / exoplanet.

Models
------
Single always runs first. --Analysis lists the other models to fit,
comma-separated; without it, or with --Analysis Single, only Single is fitted.
Every model is Single plus any of three parts:

    Single         position offsets (dRA, dDec), proper motions (PMRA, PMDec),
                   parallax and an along-scan (AL) jitter
    Accel          + constant proper-motion acceleration
    Binary         + photocentre orbit
    BinaryRV       + photocentre orbit + joint RV model
    AccelBinary    + acceleration + photocentre orbit
    AccelBinaryRV  + acceleration + photocentre orbit + joint RV model

The models run in this order whatever order they are listed in, so the Accel
MAP can start AccelBinary; Binary+RV is read as BinaryRV. Each model is
MAP-optimized from the Single MAP, sampled with NUTS and summarized. Each adds
its pages to the one PDF and its rows to the one LOO file, and writes its own
ChainSummary, samples csv and corner plot.

Acceleration
    AccRA, AccDec (mas/yr^2), as in Gaia's 7-parameter solutions: the position
    gains 1/2 (AccRA, AccDec) dt^2, the signature of a companion with a period
    much longer than the data. Starts from a weighted least-squares fit of the
    7-parameter linear model, or from the Accel MAP.
Orbit
    Campbell elements (P, a0, e, omega, Omega, i, T_peri), with the
    Thiele-Innes constants (A, B, F, G) as derived quantities. With GuessOrbit
    it starts from the Thiele-Innes grid search in xo_utils.scan_orbit_init,
    which sets only the starting values, never the priors. An orbit much longer
    than the data mimics an acceleration, so in the AccelBinary models the
    default period prior and the grid search stop at
    AccelBinaryMaxPeriodBaselines observing baselines, and the grid search
    runs on the astrometry with the least-squares acceleration taken out.
RV
    Shares (P, T_peri, e, omega) with the orbit, with one offset and jitter per
    instrument and an optional shared trend. K follows from a0, i, P and e
    (DeriveKfromA0 True; assumes a dark companion, a0 = a1) or is sampled on
    its own (False) as a consistency check.

Companion mass limit
    The default a0 prior is uniform in log a0 from 1e-5 mas up to the a0 of a
    dark companion of MaxMassRatio stellar masses (default 1) at the sampled
    period, parallax and stellar mass. To search for more massive companions
    (neutron stars, black holes) run with a larger --MaxMassRatio, or
    --MaxMassRatio 0 for no limit; a pl_orba0 prior in the config also
    replaces it.

Transits
    Repeated observations are removed. Transits listed in the config as
    [Astrometry] drop_transits (transit_id values) are left out, and the five
    transits furthest from a single-star least-squares fit are printed.

Only the AL direction enters the likelihood; the across-scan measurements are
not used.

Conventions
-----------
AL model
    Following GAIA-C3-TN-LU-LL-061 (public DPAC documents,
    https://www.cosmos.esa.int/web/gaia/public-dpac-documents). Theta is the
    scan position angle in radians and the AL unit vector is
    (sin Theta, cos Theta) in (alpha*, delta), so

        w = sin(Theta) * (dRA  + PMRA  * (dt - r dt^2))      East
          + cos(Theta) * (dDec + PMDec * (dt - r dt^2))      North
          + Parallax * (1 - r dt) * ParallaxFactorAl   [+ acceleration, orbit]

    with r = v_r / d the perspective-acceleration rate from the config's
    st_radv (r = 0 without it): the star's changing distance makes the proper
    motion move it by mu (dt - r dt^2) and scales the parallax by (1 - r dt).
Epochs and units
    dt is Julian years since J2017.5, the DR4 reference epoch; the period,
    tperi and the orbit grid live on that axis, and RV times (BJD) are mapped
    onto it with (t - JD_REF_DR4) / 365.25. Gaia times are TCB, which differs
    from TDB by ~24 s, growing linearly. Parallax, offsets, a0 and the
    Thiele-Innes constants are in mas, proper motions in mas/yr, the
    acceleration in mas/yr^2, RVs, K, offsets and jitters in m/s, and the RV
    trend in m/s/yr and m/s/yr^2.
The photocentre orbit
    Built as xo.orbits.KeplerianOrbit(..., a=-a0_mas). exoplanet places a
    companion at minus the semi-major axis, so get_planet_position returns
    the photocentre's displacement of +a0, as (x, y) = (North, East); hence
    w_orb = y sin(Theta) + x cos(Theta). exoplanet reads a and the period as
    R_sun and days and derives a negative total mass, which cancels: with no
    m_planet, a_planet = -a * m_star / m_total = +a0 exactly. Passing
    m_planet would break this.
Angle degeneracy
    The sky orbit is unchanged under (omega, Omega) -> (omega + 180 deg,
    Omega + 180 deg), which only reverses the line-of-sight motion, so the
    astrometry alone fixes the two angles only up to that flip. The RVs break
    it; the RV models run the MAP from both and keep the better one.
    omega_deg and Omega_deg are the photocentre's elements (the primary's,
    for a dark companion), as in the Gaia NSS tables; they sit 180 deg from
    the sampled omega and Omega because of the sign used in the RV model.

Usage
-----
    python xo_Astrometry.py --StarName Gaia4 --RunName SingleStarFit
    python xo_Astrometry.py --StarName Gaia4 --RunName AllFour --Analysis Accel,Binary,AccelBinary
    python xo_Astrometry.py --StarName Gaia4 --RunName JointFit --Analysis BinaryRV --DeriveKfromA0 False
    python xo_Astrometry.py --StarName Gaia4 --RunName NoGrid --Analysis Binary --GuessOrbit False

Arguments left out take the defaults set near the top of the script.

Config
------
<DataParentDirectory>/<StarName>/<StarName>_config.txt (DataParentDirectory
is set in Config.py) names the data files and holds the stellar mass, the
systemic RV and any priors. Every setting, with its default, is listed in
Data/Gaia4/Gaia4_config.txt. The config is read and checked before any fit.

Outputs
-------
In <DataParentDirectory>/<StarName>/<Prefix>_<RunName>_<StarName>/, where
Prefix is NSS_wRV_ with an RV model, else NSS_ with an orbit, else SSAccel_
with Accel, else SS_ (below, <RunName> is this full name):

    <StarName>_config_<RunName>.txt         copy of the config used
    xo_Astrometry_<RunName>.py              copy of this script as run
    Plots_<RunName>.pdf                     for each model: the orbit-grid search
                                            (once per search), MCMC along-scan and
                                            sky plots, summary table, trace plot and,
                                            with RVs, the RV figures
    LOO_<RunName>.csv                       PSIS-LOO per model and likelihood term
                                            (and per transit for the astrometry),
                                            with the per-point values
    ChainSummary_<Model>_<RunName>.csv      posterior summary of each model
    MCMC_Samples_<Model>.csv                posterior samples of each model
    CornerPlot_<Model>.png                  corner plot of each model
"""

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import os, sys
import numpy as np
import pandas as pd

import exoplanet as xo
import pymc3 as pm
import theano.tensor as tt
import pymc3_ext as pmx
import arviz as az
import corner

import datetime
import argparse
import configparser
import shutil

import astropy.units as u
import astropy.constants as ac

try:
	pwd = os.path.dirname(os.path.abspath(__file__))
except:
    # Do not need to modify if running as a script
	pwd = r'/home/skanodia/resgroupdir/pyGaiafits/Code'

print(pwd)
sys.path.append(pwd)

from xo_utils import FilterRVData, load_dr4prerelease_epoch_astrometry, load_dr4_epoch_astrometry, scan_orbit_init, posterior_mode, print_largest_transit_residuals
from xo_ResultPlots import PlotRVCurve, PlotPhaseFoldedRV_MCMC, PlotAstroAL, PlotAstroSky
from Config import DataParentDirectory

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
DR4_DESIGN_MATRIX_REF_JYEAR = 2017.5
JD_J2000 = 2451545.0
JD_REF_DR4 = JD_J2000 + (DR4_DESIGN_MATRIX_REF_JYEAR - 2000.0) * 365.25
AuPerYearInMetresPerSecond = (1.0 * u.au / u.yr).to_value(u.m / u.s)
# Perspective-acceleration rate r = v_r / d in 1/yr, per (km/s x mas of parallax)
PerspectiveRatePerKmsPerMas = ((u.km / u.s) * u.mas.to(u.rad) / u.au).to_value(1 / u.yr)
# Fixed-point iterations for the companion masses; each contracts the error by at most 2/3
CompanionMassIterations = 50
# Upper limit on the eccentricity: exoplanet's Kepler solver fails at e = 1,
# which |ecs|^2 reaches in floating point at the edge of the unit disk, so
# ecc = MaxEccentricity * |ecs|^2
MaxEccentricity = 0.99
# In the AccelBinary models, without a Uniform pl_orbper prior in the config,
# the period prior and the orbit grid search stop at this many observing
# baselines: a much longer orbit is indistinguishable from the acceleration
AccelBinaryMaxPeriodBaselines = 1.0
# Default prior width of AccRA and AccDec (mas/yr^2), Normal centred on 0
AccelerationPriorSd = 10.0
# The models, in the order they are fitted
ModelOrder = ['Single', 'Accel', 'Binary', 'BinaryRV', 'AccelBinary', 'AccelBinaryRV']
# Prior labels the config may hold, by section
PriorLabels = {'Planet': ['pl_orbper', 'pl_orba0', 'pl_orbincl', 'pl_orbeccen', 'pl_orblper',
                          'pl_orblan', 'pl_orbtper', 'pl_orbphase'],
               'Acceleration': ['AccRA', 'AccDec']}

# ----------------------------------------------------------------------
# Defaults, each overridden by its command-line argument (python
# xo_Astrometry.py --help). The data files, the stellar mass, the RV trend
# degree, st_radv and any priors come from the star's config file.
#   Analysis      : the models to fit besides Single, comma-separated;
#                   'Single' fits Single only.
#   GuessOrbit    : start the orbit from scan_orbit_init's grid search (True)
#                   or from default values (False). The priors are the same
#                   either way.
#   DeriveKfromA0 : True derives the RV semi-amplitude from the photocentre
#                   orbit, K = 2 pi a0 sin(i) / (P sqrt(1 - e^2)), assuming a
#                   dark companion (a0 = a1); False samples K on its own, to
#                   compare the two amplitudes. Only used by the RV models.
#   MaxMassRatio  : largest companion mass allowed, in units of the stellar
#                   mass. It sets the upper edge of the default a0 prior to
#                   the a0 of a dark companion of that mass,
#                       a0_max = parallax (m_star P^2)^(1/3) q / (1 + q)^(2/3),
#                   with q = MaxMassRatio, P in years, m_star in Msun, at the
#                   sampled period, parallax and stellar mass. Light from the
#                   companion only lowers a0, so no companion up to that mass
#                   is excluded. 1 (default) stops at an equal-mass companion.
#                   For a neutron star or black hole use a larger value, e.g.
#                   --MaxMassRatio 100; 0 removes the limit (a0 up to 1000
#                   mas, as before). Not applied when the config sets its own
#                   pl_orba0 prior.
# ----------------------------------------------------------------------
StarName = 'Gaia4'
RunName = 'TestBinaryFit'
Analysis = 'Single'
GuessOrbit = True
DeriveKfromA0 = True
MaxMassRatio = 1.0
Nchains = 3

parser = argparse.ArgumentParser(description="Run Astrometric Fit")
parser.add_argument("--StarName", default=StarName, help="Star folder in DataParentDirectory")
parser.add_argument("--RunName", default=RunName, help="Name of this run, part of the result folder name")
parser.add_argument("--Analysis", default=Analysis,
                    help="Models to fit besides Single, which always runs, comma-separated: " + ", ".join(ModelOrder[1:])
                         + " (Binary+RV = BinaryRV); the default, Single, fits Single only")
parser.add_argument("--GuessOrbit", choices=["True", "False"], default=str(GuessOrbit),
                    help="Start the orbit from the Thiele-Innes grid search (True) or from default values (False)")
parser.add_argument("--DeriveKfromA0", choices=["True", "False"], default=str(DeriveKfromA0),
                    help="Derive the RV semi-amplitude from a0 (True) or sample it on its own (False)")
parser.add_argument("--MaxMassRatio", type=float, default=MaxMassRatio,
                    help="Largest companion mass in stellar masses, as the upper edge of the default a0 prior; "
                         "raise it for neutron stars or black holes, 0 for no limit")
Arguments = parser.parse_args()
StarName, RunName, Analysis = Arguments.StarName, Arguments.RunName, Arguments.Analysis
GuessOrbit = Arguments.GuessOrbit == 'True'
DeriveKfromA0 = Arguments.DeriveKfromA0 == 'True'
MaxMassRatio = Arguments.MaxMassRatio

# Single, then the models named in Analysis, in ModelOrder
RequestedModels = [Name.strip().replace('Binary+RV', 'BinaryRV') for Name in Analysis.split(',') if Name.strip()]
UnknownModels = [Name for Name in RequestedModels if Name not in ModelOrder]
if UnknownModels:
    sys.exit("Unknown model(s) in --Analysis: {}; use {}".format(", ".join(UnknownModels), ", ".join(ModelOrder)))
ModelsToRun = [Name for Name in ModelOrder if Name == 'Single' or Name in RequestedModels]
print("Models to fit: " + ", ".join(ModelsToRun))
# Whether any model fitted has an acceleration, an orbit or RVs
FitAccel = any(Name.startswith('Accel') for Name in ModelsToRun)
FitBinary = any('Binary' in Name for Name in ModelsToRun)
FitRV = any(Name.endswith('RV') for Name in ModelsToRun)

if FitRV:
    Prefix = 'NSS_wRV_'
elif FitBinary:
    Prefix = 'NSS_'
elif FitAccel:
    Prefix = 'SSAccel_'
else:
    Prefix = 'SS_'

RunName = RunName + '_' + StarName
print("RunName = ", RunName)

# ----------------------------------------------------------------------
# Result folder and config. os.mkdir creates only the last level, so
# <DataParentDirectory>/<StarName>/ must exist. An existing result folder is
# reused, and files of an earlier run with the same RunName are overwritten.
# ----------------------------------------------------------------------
DataDirectory = os.path.join(DataParentDirectory, StarName)
ResultDirectory = os.path.join(DataDirectory, RunName)
ConfigFilePath = os.path.join(DataDirectory, StarName + '_config.txt')
if not os.path.isfile(ConfigFilePath):
	sys.exit("No config file: " + ConfigFilePath)
if os.path.exists(ResultDirectory):
	print(ResultDirectory + " already exists")
else:
	os.mkdir(ResultDirectory)
shutil.copy(ConfigFilePath, os.path.join(ResultDirectory, '{}_config_{}.txt'.format(StarName, RunName)))
shutil.copy(os.path.join(pwd, 'xo_Astrometry.py'), os.path.join(ResultDirectory, 'xo_Astrometry_{}.py'.format(RunName)))

TargetConfig = configparser.ConfigParser()
TargetConfig.read(ConfigFilePath)

M_star = float(TargetConfig['Stellar']['st_mass']), float(TargetConfig['Stellar']['st_masserr1'])
# Systemic RV (km/s) for the perspective acceleration; 0 (left out) if not given
RadialVelocityKms = float(TargetConfig['Stellar'].get('st_radv', fallback='0'))
print("Perspective acceleration with st_radv = {} km/s".format(RadialVelocityKms))

# Data files are in Data/<StarName>/ unless given as absolute paths
AstrometryFilePath = os.path.join(DataDirectory, TargetConfig['Astrometry']['astrometry_filepath'])
if FitRV:
	RVFilePath = os.path.join(DataDirectory, TargetConfig['RV']['rv_filepath'])
	RVTrendDegree = int(TargetConfig['RV']['rvtrenddegree'])
	if RVTrendDegree not in (0, 1, 2):
		sys.exit("rvtrenddegree must be 0, 1 or 2, not {}".format(RVTrendDegree))

# Priors given in the config, checked here before any fitting:
# ConfigPriors[Label] = (PriorType, Value1, Value2, Testval), Testval None
# when not given. configparser lowercases the option names.
ConfigPriors = {}
for Section, Labels in PriorLabels.items():
    if not TargetConfig.has_section(Section):
        continue
    LowerCaseLabels = [Label.lower() for Label in Labels]
    for Option in TargetConfig[Section]:
        Label, _, Suffix = Option.rpartition('_')
        if Label not in LowerCaseLabels or Suffix not in ('priortype', '1', '2', 'testval'):
            sys.exit("Unknown option '{}' in [{}] of {}; the labels are {}".format(Option, Section, ConfigFilePath, ", ".join(Labels)))
    for Label in Labels:
        if not TargetConfig.has_option(Section, Label + '_priortype'):
            continue
        PriorType = TargetConfig[Section][Label + '_priortype'].strip()
        if PriorType not in ('Normal', 'Uniform'):
            sys.exit("{}_priortype must be Normal or Uniform, not {}".format(Label, PriorType))
        Testval = None
        TestvalText = TargetConfig[Section].get(Label + '_testval', 'None').strip()
        if TestvalText != 'None':
            Testval = float(TestvalText)
        ConfigPriors[Label] = (PriorType, float(TargetConfig[Section][Label + '_1']), float(TargetConfig[Section][Label + '_2']), Testval)
if 'pl_orbeccen' in ConfigPriors:
    PriorType, _, EccentricityUpper, _ = ConfigPriors['pl_orbeccen']
    if PriorType == 'Uniform' and EccentricityUpper > MaxEccentricity:
        sys.exit("pl_orbeccen_2 must be <= MaxEccentricity = {}".format(MaxEccentricity))
if 'pl_orbtper' in ConfigPriors and 'pl_orbphase' in ConfigPriors:
    sys.exit("Give a prior on pl_orbtper or pl_orbphase, not both")


def PriorStartValue(GuessValue, Lower, Upper, DefaultValue, Label):
    """
    Starting value (testval) for one prior: the orbit-grid guess when there
    is one, else DefaultValue. A guess outside the prior's support is moved
    just inside it (1e-6 of the range from the edge), because a start on or
    beyond a bound has zero prior probability. Lower or Upper None means
    unbounded on that side. For a prior uniform in a log, pass the logs.

    Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 7
    """
    if GuessValue is None:
        return DefaultValue
    StartValue = GuessValue
    if (Lower is not None) and (Upper is not None):
        Margin = 1e-6 * (Upper - Lower)
        StartValue = min(max(StartValue, Lower + Margin), Upper - Margin)
    elif Lower is not None:
        StartValue = max(StartValue, Lower + 1e-6 * max(abs(Lower), 1.0))
    elif Upper is not None:
        StartValue = min(StartValue, Upper - 1e-6 * max(abs(Upper), 1.0))
    if StartValue != GuessValue:
        print("Start for {}: orbit-grid guess {:.6g} is outside the prior; moved to {:.6g}".format(Label, GuessValue, StartValue))
    return StartValue


def ConfigPrior(Label, Lower=None, Upper=None, GuessTestval=None, IsAngleDeg=False):
    """
    The config's prior on one parameter (from ConfigPriors), as a PyMC3
    variable named Label; call inside a pm.Model. None when the config has
    no prior on it.

    The starting value is, in order: the config's <Label>_testval; else
    GuessTestval (the orbit-grid guess or another fit's MAP, in the units of
    Label, moved inside the prior's support if needed); else the Normal mean
    or the middle of the Uniform range. For an angle (IsAngleDeg True) the
    guess is first wrapped by multiples of 360 deg to within 180 deg of the
    prior's centre, so a guess of 350 deg starts at -10 deg in a -180 to 180
    deg prior. Lower and Upper bound a Normal prior to the physical range
    (e.g. 0 to MaxEccentricity for the eccentricity).

    Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 7; reads ConfigPriors 2026 December 28
    """
    if Label not in ConfigPriors:
        return None
    PriorType, Value1, Value2, Testval = ConfigPriors[Label]
    if IsAngleDeg and (GuessTestval is not None):
        PriorCentreDeg = Value1 if PriorType == 'Normal' else 0.5 * (Value1 + Value2)
        GuessTestval = PriorCentreDeg + ((GuessTestval - PriorCentreDeg + 180.0) % 360.0 - 180.0)

    if PriorType == 'Normal':
        if Testval is None:
            Testval = PriorStartValue(GuessTestval, Lower, Upper, Value1, Label)
        print("Prior {}: Normal(mu={}, sd={}), testval {}".format(Label, Value1, Value2, Testval))
        if Lower is None and Upper is None:
            return pm.Normal(Label, mu=Value1, sd=Value2, testval=Testval)
        return pm.Bound(pm.Normal, lower=Lower, upper=Upper)(Label, mu=Value1, sd=Value2, testval=Testval)

    if Testval is None:
        Testval = PriorStartValue(GuessTestval, Value1, Value2, 0.5 * (Value1 + Value2), Label)
    print("Prior {}: Uniform({}, {}), testval {}".format(Label, Value1, Value2, Testval))
    return pm.Uniform(Label, lower=Value1, upper=Value2, testval=Testval)


# ----------------------------------------------------------------------
# Astrometry: the archive's DR4 .fits or a Bhumi .h5; a DR4 pre-release
# VOTable (.xml) also needs the star's source_id in [Astrometry].
# ----------------------------------------------------------------------
if AstrometryFilePath.endswith('.xml'):
    AstroDataset = load_dr4prerelease_epoch_astrometry(xml_path=AstrometryFilePath,
                                                       source_id=int(TargetConfig['Astrometry']['source_id']),
                                                       only_used_by_agis=True)
else:
    AstroDataset = load_dr4_epoch_astrometry(AstrometryFilePath, only_used_by_agis=True)
# Repeated observations are always removed. Transits named in the config's optional
# drop_transits (transit_id values, comma separated) are removed too.
Repeated = AstroDataset.duplicated(subset=['transit_id', 't_jyear', 'w']).values
DropTransits = [int(x) for x in TargetConfig['Astrometry'].get('drop_transits', '').replace(',', ' ').split()]
Dropped = AstroDataset['transit_id'].isin(DropTransits).values & ~Repeated
print("Removed {} repeated observations and {} observations of {} transits in drop_transits".format(
    Repeated.sum(), Dropped.sum(), AstroDataset['transit_id'][Dropped].nunique()))
AstroDataset = AstroDataset[~(Repeated | Dropped)]
print_largest_transit_residuals(AstroDataset)
# Sorting by dt is load-bearing: PlotAstroAL pairs model and data element-wise
# in its residual panel and is only correct for a time-ordered table.
# reset_index() without drop=True keeps the loader's row number as 'index'.
AstroDataset = AstroDataset.sort_values("dt").reset_index()

Theta = AstroDataset['Theta'].values
dt = AstroDataset['dt'].values
HalfDtSquared = 0.5 * dt**2
ParallaxFactorAl = AstroDataset['ParallaxFactorAl'].values
BaselineDays = np.ptp(dt) * 365.25
# Parallax factors rotated from (AL, AC) into (RA, Dec), for inspection only
# (all NaN without parallax_factor_ac); the fit uses ParallaxFactorAl
ParallaxFactorRA = ParallaxFactorAl * np.sin(Theta) + AstroDataset['ParallaxFactorAc'].values * np.cos(Theta)
ParallaxFactorDec = ParallaxFactorAl * np.cos(Theta) - AstroDataset['ParallaxFactorAc'].values * np.sin(Theta)

# Starting acceleration for the Accel models (mas/yr^2): weighted least
# squares of the 7-parameter linear model, without the perspective term
if FitAccel:
    DesignMatrix = np.column_stack([np.sin(Theta), np.cos(Theta), ParallaxFactorAl, dt * np.sin(Theta), dt * np.cos(Theta),
                                    HalfDtSquared * np.sin(Theta), HalfDtSquared * np.cos(Theta)])
    Weights = 1.0 / AstroDataset['w_err'].values
    LeastSquaresAccRA, LeastSquaresAccDec = np.linalg.lstsq(DesignMatrix * Weights[:, None], AstroDataset['w'].values * Weights, rcond=None)[0][5:]
    print("Least-squares acceleration: AccRA {:.4g}, AccDec {:.4g} mas/yr^2".format(LeastSquaresAccRA, LeastSquaresAccDec))

# ----------------------------------------------------------------------
# Orbit starting values from the Thiele-Innes grid search over period,
# eccentricity and periastron time. They only start the sampler, never set
# the priors, so the data are not used twice. The period range searched is
# a Uniform pl_orbper prior's when the config has one, else scan_orbit_init's
# default (10 d to twice the baseline). The AccelBinary models get their own
# search, on the astrometry with the least-squares acceleration taken out
# and, without a Uniform pl_orbper prior, up to AccelBinaryMaxPeriodBaselines
# baselines. OrbitGuesses[HasAccel] = (guess, figure).
# ----------------------------------------------------------------------
OrbitGuesses = {}
if FitBinary and GuessOrbit:
    ScanPeriodMinDays, ScanPeriodMaxDays = None, None
    if 'pl_orbper' in ConfigPriors and ConfigPriors['pl_orbper'][0] == 'Uniform':
        _, ScanPeriodMinDays, ScanPeriodMaxDays, _ = ConfigPriors['pl_orbper']
        print("Period scan limited to the config's pl_orbper prior: {} - {} d".format(ScanPeriodMinDays, ScanPeriodMaxDays))
    if 'Binary' in ModelsToRun or 'BinaryRV' in ModelsToRun:
        OrbitGuesses[False] = scan_orbit_init(data=AstroDataset, map_soln=None, P_min=ScanPeriodMinDays, P_max=ScanPeriodMaxDays,
                                              oversample=10.0, top_k=5, MakePlot=True)
    if 'AccelBinary' in ModelsToRun or 'AccelBinaryRV' in ModelsToRun:
        AccelScanMaxDays = ScanPeriodMaxDays
        if AccelScanMaxDays is None:
            AccelScanMaxDays = AccelBinaryMaxPeriodBaselines * BaselineDays
        print("AccelBinary period scan up to {:.0f} d, with the least-squares acceleration taken out".format(AccelScanMaxDays))
        LeastSquaresAcceleration = (LeastSquaresAccRA * np.sin(Theta) + LeastSquaresAccDec * np.cos(Theta)) * HalfDtSquared
        AccelRemovedDataset = AstroDataset.assign(w=AstroDataset['w'].values - LeastSquaresAcceleration)
        OrbitGuesses[True] = scan_orbit_init(data=AccelRemovedDataset, map_soln=None, P_min=ScanPeriodMinDays, P_max=AccelScanMaxDays,
                                             oversample=10.0, top_k=5, MakePlot=True)
        OrbitGuesses[True][1].axes[0].set_title("Epoch Astrometry Period Guess for the AccelBinary models "
                                                "(least-squares acceleration taken out)", fontsize=10)

# Each grid guess in the units of the config labels (the reported omega_deg
# and Omega_deg, pl_orblper and pl_orblan, are 180 deg from the sampled
# omega and Omega) and of the model's own variables for the default priors
OrbitStarts = {}
for HasAccel, (Guess, _) in OrbitGuesses.items():
    OrbitStarts[HasAccel] = dict(
        pl_orbper=Guess['P_days'], pl_orba0=Guess['a0'], pl_orbincl=np.degrees(np.arccos(Guess['cosi'])),
        pl_orbeccen=Guess['e'], pl_orblper=np.degrees(Guess['omega']) + 180.0, pl_orblan=np.degrees(Guess['Omega']) + 180.0,
        pl_orbtper=JD_REF_DR4 + Guess['phase'] / (2.0 * np.pi) * Guess['P_days'], pl_orbphase=np.degrees(Guess['phase']),
        logperiod_years=np.log(Guess['P_days'] / 365.25), loga0=np.log(Guess['a0']), cosi=Guess['cosi'],
        omega_sampled=Guess['omega'], Omega=Guess['Omega'], phase=Guess['phase'])

# ----------------------------------------------------------------------
# RVs: one csv for every instrument (column inst), sorted by time;
# InstID is each RV's index in RVInstruments.
# ----------------------------------------------------------------------
if FitRV:
    print("Reading in RVs from " + RVFilePath)
    AllRVData = FilterRVData(RVFilePath)
    if 'inst' not in AllRVData.columns:
        sys.exit("RV csv must have an 'inst' column identifying the instrument per row")
    AllRVData = AllRVData.sort_values('bjd')
    RVInstruments = sorted(AllRVData['inst'].unique())
    X_RVs = AllRVData['bjd'].to_numpy(dtype=float)
    Y_RVs = AllRVData['rv'].to_numpy(dtype=float)        # m/s
    Yerr_RVs = AllRVData['e_rv'].to_numpy(dtype=float)
    InstID = np.array([RVInstruments.index(Instrument) for Instrument in AllRVData['inst']])
    # Fine BJD grid, 10 days beyond the RVs either side, for plotting the RV model
    t_rv = np.linspace(X_RVs.min() - 10, X_RVs.max() + 10, 5000)
    RVDict = dict(X_RVs=X_RVs, Y_RVs=Y_RVs, Yerr_RVs=Yerr_RVs, InstID=InstID, RVInstruments=RVInstruments, t_rv=t_rv)
    for Index, Instrument in enumerate(RVInstruments):
        RVDict['x_rv_' + Instrument] = X_RVs[InstID == Index]
        RVDict['y_rv_' + Instrument] = Y_RVs[InstID == Index]
        RVDict['yerr_rv_' + Instrument] = Yerr_RVs[InstID == Index]
    # Reference epoch of the RV trend (BJD): the mean RV time, which reduces
    # the correlation between the trend and the per-instrument offsets
    X_RVs_Ref = np.mean(X_RVs)
    print("RV instruments found: " + ", ".join("%s (n=%d)" % (Instrument, np.sum(InstID == Index)) for Index, Instrument in enumerate(RVInstruments)))

LooFilePath = os.path.join(ResultDirectory, 'LOO_{}.csv'.format(RunName))
AllLooRows = []      # PSIS-LOO rows of every model fitted so far
PdfFigures = []      # figures for the PDF, in page order


def LooRow(ModelName, Term, Loo, NPoints):
    """
    One row of the LOO table from an arviz loo result (pointwise=True),
    whose key names differ between arviz versions (loo -> elpd_loo,
    loo_se -> se).

    Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 28
    """
    ElpdKey, SeKey = ("elpd_loo", "se") if "elpd_loo" in Loo else ("loo", "loo_se")
    return dict(Model=ModelName, Term=Term, elpd_loo=float(Loo[ElpdKey]), elpd_loo_se=float(Loo[SeKey]),
                p_loo=float(Loo["p_loo"]), n_points=NPoints,
                n_pareto_k_above_0p7=int(np.sum(np.asarray(Loo["pareto_k"]) > 0.7)),
                elpd_loo_pointwise=" ".join("{:.6f}".format(Value) for Value in np.asarray(Loo["loo_i"]).ravel()))


def SampleAndSummarise(model, MapSolution, ModelName, TraceVarNames, SummaryOnlyVarNames, EarlierLooText=""):
    """
    NUTS-sample one model from its MAP solution, add its PSIS-LOO to the LOO
    file, and write its posterior outputs.

    Sampling is via pymc3_ext, started at the MAP solution. target_accept
    is high because the orbital parameters are strongly correlated; raise
    tune/draws for poorly constrained orbits.

    PSIS-LOO cross-validation (Vehtari, Gelman & Gabry 2017) is computed
    for each likelihood term of the model (astrometry, and the RVs when
    they are fit) and, with more than one term, their sum. Every CCD
    observation (and every RV) is one left-out point. elpd_loo is higher
    for better out-of-sample prediction, and models can only be compared
    on the same data, e.g. the astrometry rows of Single, Accel and Binary.
    Points with Pareto k > 0.7 make that term's estimate unreliable. The
    per-point values (elpd_loo_pointwise, space separated, in data order)
    are saved so two models of the same points can be compared with the
    paired standard error, sqrt(N * var(elpd_i,A - elpd_i,B)). The rows,
    tagged with ModelName, are appended to AllLooRows and the LOO file is
    rewritten, so it holds every model finished so far. The astrometry
    term also gets a leave-one-transit-out row, Term <ObservedName>_per_transit:
    each draw's log-likelihood is summed over a transit's CCD points, so
    PSIS leaves out one whole transit at a time (n_points = transits).

    Writes MCMC_Samples_<ModelName>.csv, CornerPlot_<ModelName>.png and
    ChainSummary_<ModelName>_<RunName>.csv into ResultDirectory; the trace
    plot goes into the PDF only.

    Parameters
    ----------
    model : pymc3.Model
    MapSolution : dict
        MAP solution of the model, the sampler's starting point.
    ModelName : str
        One of ModelOrder.
    TraceVarNames : list of str
        Variables in the trace plot, samples csv, corner plot and summary.
    SummaryOnlyVarNames : list of str
        Further (derived) variables in the summary table only.
    EarlierLooText : str, optional
        The LOO lines of every model fitted before this one, in order,
        shown above this model's in the summary-table title.

    Returns
    -------
    trace : pymc3.MultiTrace
    LooText : str
        One line per likelihood term, for figure titles.
    TracesSummary : matplotlib.figure.Figure
        The summary table as a figure.
    TraceFigure : matplotlib.figure.Figure
        The trace plot.

    Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 9
    """
    print(f"{'='*29}\nStarting Posterior Estimation: {ModelName}\n{'='*29}")
    with model:
        trace = pmx.sample(
            tune=3000, # 3000
            draws=2000, # 1500
            start=MapSolution,
            cores=Nchains,
            chains=Nchains,
            initial_accept=0.85,
            target_accept=0.95,
        )
        InferenceData = az.from_pymc3(trace=trace, model=model)
    print(datetime.datetime.now())
    print(f"{'='*29}\nFinished Posterior Estimation: {ModelName}\n{'='*29}")

    LooRows = []
    for ObservedName in InferenceData.log_likelihood.data_vars:
        Loo = az.loo(InferenceData, var_name=ObservedName, pointwise=True)
        LooRows.append(LooRow(ModelName, ObservedName, Loo, np.asarray(Loo["loo_i"]).size))
    if len(LooRows) > 1:
        # elpd_loo is a sum over points, so the joint value is the sum of the terms;
        # its standard error is computed the way arviz does, from all points together
        AllPointwise = np.concatenate([np.array(Row["elpd_loo_pointwise"].split(), dtype=float) for Row in LooRows])
        LooRows.append(dict(Model=ModelName, Term="Total",
                            elpd_loo=float(np.sum(AllPointwise)),
                            elpd_loo_se=float(np.sqrt(len(AllPointwise) * np.var(AllPointwise))),
                            p_loo=float(sum(Row["p_loo"] for Row in LooRows)),
                            n_points=len(AllPointwise),
                            n_pareto_k_above_0p7=int(sum(Row["n_pareto_k_above_0p7"] for Row in LooRows)),
                            elpd_loo_pointwise=" ".join("{:.6f}".format(Value) for Value in AllPointwise)))
    for ObservedName in InferenceData.log_likelihood.data_vars:
        if ObservedName.endswith("AstrometryObs"):
            LogLikelihood = InferenceData.log_likelihood[ObservedName]
            LogLikelihoodPerTransit = LogLikelihood.assign_coords(
                transit=(LogLikelihood.dims[-1], AstroDataset['transit_id'].values)).groupby("transit").sum()
            TransitLoo = az.loo(az.InferenceData(posterior=InferenceData.posterior,
                                                 log_likelihood=LogLikelihoodPerTransit.to_dataset(name=ObservedName)),
                                var_name=ObservedName, pointwise=True)
            LooRows.append(LooRow(ModelName, ObservedName + "_per_transit", TransitLoo, LogLikelihoodPerTransit.sizes["transit"]))
    AllLooRows.extend(LooRows)
    LooTable = pd.DataFrame(AllLooRows)
    LooTable.to_csv(LooFilePath, index=False)
    print(f"{'='*16}\nPSIS-LOO results\n{'='*16}")
    print(LooTable.drop(columns="elpd_loo_pointwise").to_string(index=False))

    # One line per term for the MCMC figure titles and the summary table
    LooText = "\n".join("{} {} elpd_loo = {:.1f} ± {:.1f}{}".format(
        ModelName, Row["Term"], Row["elpd_loo"], Row["elpd_loo_se"],
        ", {} pts Pareto k > 0.7".format(Row["n_pareto_k_above_0p7"]) if Row["n_pareto_k_above_0p7"] else "")
        for Row in LooRows)

    with model:
        TracePlot = pm.traceplot(trace, var_names=TraceVarNames)
        TraceFigure = TracePlot[0][0].get_figure()
        samples = pm.trace_to_dataframe(trace, varnames=TraceVarNames)
    samples.to_csv(os.path.join(ResultDirectory, 'MCMC_Samples_{}.csv'.format(ModelName)), index=False)
    print(f"{'='*29}\nFinished Saving Trace Results\n{'='*29}")

    try:
        CornerPlot = corner.corner(samples, quantiles=[0.16, 0.5, 0.84],
                show_titles=True, title_kwargs={"fontsize": 12}, use_math_text=True)
        CornerPlot.savefig(os.path.join(ResultDirectory, 'CornerPlot_{}.png'.format(ModelName)), dpi=360)
        print(f"{'='*27}\nFinished Saving Corner Plot\n{'='*27}")
    except Exception as e:
        print(e)
        print("Could not save corner plot")

    with model:
        df = pm.summary(trace, var_names=TraceVarNames + SummaryOnlyVarNames,
                        stat_funcs={"median": np.median, "mode": posterior_mode}, round_to="none")
    df.reset_index(inplace=True)
    df = df.rename(columns={'index': 'Parameter'})
    df.to_csv(os.path.join(ResultDirectory, 'ChainSummary_{}_{}.csv'.format(ModelName, RunName)), index=False)

    # The summary DataFrame as a table figure, for the PDF
    TracesSummary, ax = plt.subplots(figsize=(12,10))
    ax.axis('tight')
    ax.axis('off')
    SummaryTitle = '{} model: summary from {} chains\n'.format(ModelName, trace.nchains)
    if EarlierLooText:
        SummaryTitle += EarlierLooText + '\n'
    SummaryTitle += LooText
    # Small font, the axes top lowered by about one 9 pt line per title line,
    # and the table hung from the top of the axes, so a long title (the LOO
    # lines of every model so far) never runs into it
    TracesSummary.subplots_adjust(top=0.97 - 0.016 * SummaryTitle.count('\n'), bottom=0.02)
    ax.set_title(SummaryTitle, fontsize=9)
    the_table = ax.table(cellText=df.applymap(lambda Value: "{:.4g}".format(Value) if isinstance(Value, float) else Value).values,
                         colLabels=df.columns, loc='upper center')
    the_table.auto_set_font_size(False)

    return trace, LooText, TracesSummary, TraceFigure


# ----------------------------------------------------------------------
# The models, in ModelsToRun order: the single-star astrometry plus any of
# the acceleration (models named Accel...), the photocentre orbit
# (...Binary...) and the joint RV model (...RV). The Single MAP starts the
# shared astrometric parameters of every other model, and the Accel MAP,
# when Accel is fitted, starts the acceleration of the AccelBinary models.
#
# The astrometry likelihood is a zero-mean Normal on the residuals, with
# the jitter exp(logAstroJitter) (mas) added in quadrature to w_err. It is
# named SSAstrometryObs (Single), AccelAstrometryObs (Accel) or
# BSAstrometryObs (every model with an orbit). The proper-motion track (with
# the acceleration, without the orbit) is stored under the suffix SS, or
# Accel for the Accel models (w_<suffix>Model, RA_model_<suffix>, ...), and
# the orbit under w_orb, w_BSModel, RA_model_BS, ...
# ----------------------------------------------------------------------
SingleVarNames = ['PMRA', 'PMDec', 'dRA', 'dDec', 'logAstroJitter', 'Parallax']
# Figure labels of each model
ModelLabels = {'Single': 'Single Star', 'Accel': 'Acceleration', 'Binary': 'Non Single Star', 'BinaryRV': 'Non Single Star',
               'AccelBinary': 'Acceleration + Non Single Star', 'AccelBinaryRV': 'Acceleration + Non Single Star'}
MapSolutions, LooTexts = {}, {}

for ModelName in ModelsToRun:
    HasAccel = ModelName.startswith('Accel')
    HasOrbit = 'Binary' in ModelName
    HasRV = ModelName.endswith('RV')
    if HasAccel:
        TrackSuffix, TrackLabel = 'Accel', 'Acceleration'
    else:
        TrackSuffix, TrackLabel = 'SS', 'Single Star'
    if HasOrbit:
        ObservedName = 'BSAstrometryObs'
    elif HasAccel:
        ObservedName = 'AccelAstrometryObs'
    else:
        ObservedName = 'SSAstrometryObs'
    # Single starts from default values, every other model from the Single MAP
    AstrometricStart = MapSolutions.get('Single', {})
    # The orbit starts from its grid guess; empty without GuessOrbit
    OrbitStart = OrbitStarts.get(HasAccel, {})
    print(f"{'='*29}\nModel {ModelName}\n{'='*29}")

    with pm.Model() as Model:

        if HasOrbit:
            # Stellar mass (Msun) from the config; it only sets the companion masses
            BoundedNormal = pm.Bound(pm.Normal, lower=0, upper=1.5)
            m_star = BoundedNormal("m_star", mu=M_star[0], sd=M_star[1], testval=M_star[0])

        Parallax = pm.Uniform("Parallax", lower=1e-3, upper=1000, testval=AstrometricStart.get('Parallax', 10.0)) # mas
        PMRA = pm.Normal("PMRA", mu=0.0, sd=500.0, testval=AstrometricStart.get('PMRA', 0.0))    # mu_alpha*, mas/yr
        PMDec = pm.Normal("PMDec", mu=0.0, sd=500.0, testval=AstrometricStart.get('PMDec', 0.0))
        dRA = pm.Normal("dRA", mu=0.0, sd=10.0, testval=AstrometricStart.get('dRA', 0.0))        # great-circle offset, mas
        dDec = pm.Normal("dDec", mu=0.0, sd=10.0, testval=AstrometricStart.get('dDec', 0.0))
        logAstroJitter = pm.Normal("logAstroJitter", mu=0.0, sigma=1.0, testval=AstrometricStart.get('logAstroJitter', 0.0))
        AstrometricVars = [Parallax, PMRA, PMDec, dRA, dDec, logAstroJitter]

        # Proper-motion track on the sky (mas), with the perspective acceleration
        PerspectiveRate = RadialVelocityKms * Parallax * PerspectiveRatePerKmsPerMas   # r = v_r / d, 1/yr
        PMTime = dt - PerspectiveRate * dt**2
        RA_Track = dRA + PMRA * PMTime
        Dec_Track = dDec + PMDec * PMTime

        if HasAccel:
            # Priors from the config's [Acceleration], else Normal(0,
            # AccelerationPriorSd); started from the Accel MAP when Accel
            # has been fitted, else from the least-squares acceleration
            AccelStart = MapSolutions.get('Accel', {'AccRA': LeastSquaresAccRA, 'AccDec': LeastSquaresAccDec})
            AccRA = ConfigPrior('AccRA', GuessTestval=float(AccelStart['AccRA']))
            if AccRA is None:
                AccRA = pm.Normal("AccRA", mu=0.0, sd=AccelerationPriorSd, testval=float(AccelStart['AccRA']))
            AccDec = ConfigPrior('AccDec', GuessTestval=float(AccelStart['AccDec']))
            if AccDec is None:
                AccDec = pm.Normal("AccDec", mu=0.0, sd=AccelerationPriorSd, testval=float(AccelStart['AccDec']))
            AstrometricVars += [AccRA, AccDec]
            RA_Track = RA_Track + AccRA * HalfDtSquared
            Dec_Track = Dec_Track + AccDec * HalfDtSquared

        # The track projected onto the scan direction, plus the parallax
        w_Track = pm.Deterministic("w_{}Model".format(TrackSuffix),
                                   np.sin(Theta) * RA_Track + np.cos(Theta) * Dec_Track
                                   + Parallax * (1.0 - PerspectiveRate * dt) * ParallaxFactorAl)
        Residuals = AstroDataset['w'].values - w_Track

        # For plotting: the track, and the observations reconstructed onto it
        # by projecting each AL residual back along its own scan direction
        # (only AL is measured, so these are a visualization, not 2D positions)
        RA_Track = pm.Deterministic("RA_model_" + TrackSuffix, RA_Track)
        Dec_Track = pm.Deterministic("Dec_model_" + TrackSuffix, Dec_Track)
        pm.Deterministic("RA_data_" + TrackSuffix, RA_Track + Residuals * np.sin(Theta))
        pm.Deterministic("Dec_data_" + TrackSuffix, Dec_Track + Residuals * np.cos(Theta))

        if HasOrbit:
            # ----------------------------------------------------------
            # Photocentre orbit. A parameter with a prior in the config's
            # [Planet] (archive labels and units, see ConfigPrior) is sampled
            # in those units; the others keep the broad default priors,
            # sampled in the model's own variables (logperiod_years, loga0,
            # cosi, ecs, Omega, phase). OrbitStart only sets starting values.
            # ----------------------------------------------------------
            # Period (days)
            period_days = ConfigPrior('pl_orbper', Lower=0, GuessTestval=OrbitStart.get('pl_orbper'))
            if period_days is None:
                MaxPeriodDays = 1e4
                if HasAccel:
                    MaxPeriodDays = AccelBinaryMaxPeriodBaselines * BaselineDays
                    print("Default period prior for {}: 10 - {:.0f} d".format(ModelName, MaxPeriodDays))
                LogPeriodRangeYears = (np.log(10.0 / 365.25), np.log(MaxPeriodDays / 365.25))
                DefaultLogPeriodYears = np.log(min(1e3, 0.5 * MaxPeriodDays) / 365.25)
                StartLogPeriodYears = PriorStartValue(OrbitStart.get('logperiod_years'), *LogPeriodRangeYears, DefaultLogPeriodYears, 'logperiod_years')
                logperiod_years = pm.Uniform('logperiod_years', lower=LogPeriodRangeYears[0], upper=LogPeriodRangeYears[1],
                                             testval=StartLogPeriodYears)
            else:
                logperiod_years = pm.Deterministic('logperiod_years', tt.log(period_days / 365.25))

            # Photocentre semi-major axis a0 (mas). With a config prior, a0_mas is
            # that prior until it is redefined below as exp(loga0), the same value.
            a0_mas = ConfigPrior('pl_orba0', Lower=0, GuessTestval=OrbitStart.get('pl_orba0'))
            if a0_mas is None:
                # Upper limit: a0 of a dark companion of MaxMassRatio stellar masses at the
                # sampled period, parallax and stellar mass; 1000 mas with MaxMassRatio 0
                MinLoga0, MaxLoga0 = np.log(1e-5), np.log(1000.0)
                if MaxMassRatio > 0:
                    MaxLoga0 = (tt.log(Parallax) + tt.log(m_star * tt.exp(2 * logperiod_years)) / 3
                                + np.log(MaxMassRatio / (1 + MaxMassRatio)**(2 / 3)))
                StartLoga0 = PriorStartValue(OrbitStart.get('loga0'), MinLoga0, float(getattr(MaxLoga0, 'tag', MaxLoga0).test_value
                                             if MaxMassRatio > 0 else MaxLoga0), np.log(1e-2), 'loga0')
                loga0 = pm.Uniform('loga0', lower=MinLoga0, upper=MaxLoga0, testval=StartLoga0)
            else:
                loga0 = pm.Deterministic('loga0', tt.log(a0_mas))

            # Inclination (deg); the default is isotropic, uniform in cos i
            incl_deg = ConfigPrior('pl_orbincl', Lower=0, Upper=180, GuessTestval=OrbitStart.get('pl_orbincl'))
            if incl_deg is None:
                cosi = pm.Uniform('cosi', lower=-1., upper=1., testval=PriorStartValue(OrbitStart.get('cosi'), -1.0, 1.0, 0.0, 'cosi'))
            else:
                cosi = pm.Deterministic('cosi', tt.cos(incl_deg * np.pi / 180.0))

            # Eccentricity e and argument of periastron omega. By default both
            # come from ecs = sqrt(e / MaxEccentricity) (cos omega, sin omega),
            # uniform in the unit disk (uniform e and omega), which avoids the
            # e-omega degeneracy at low e. pl_orblper is the reported omega_deg,
            # 180 deg from the sampled omega.
            e = ConfigPrior('pl_orbeccen', Lower=0, Upper=MaxEccentricity, GuessTestval=OrbitStart.get('pl_orbeccen'))
            omega_deg = ConfigPrior('pl_orblper', IsAngleDeg=True, GuessTestval=OrbitStart.get('pl_orblper'))
            if (e is None) and (omega_deg is None):
                if 'pl_orbeccen' in OrbitStart:
                    # A circular guess is nudged off the disk centre, where omega
                    # is undefined; a guess at or above MaxEccentricity is pulled inside
                    EcsRadius = 0.05
                    if OrbitStart['pl_orbeccen'] > 0:
                        EcsRadius = min(np.sqrt(OrbitStart['pl_orbeccen'] / MaxEccentricity), 0.99)
                    EcsStart = EcsRadius * np.array([np.cos(OrbitStart['omega_sampled']), np.sin(OrbitStart['omega_sampled'])])
                else:
                    EcsStart = np.array([0.5, 0.5])
                ecs = pmx.UnitDisk("ecs", testval=EcsStart)
            else:
                # The one not given keeps its default: uniform e, or uniform omega
                if e is None:
                    StartEccentricity = PriorStartValue(OrbitStart.get('pl_orbeccen'), 0.0, MaxEccentricity, 0.5, 'pl_orbeccen')
                    e = pm.Uniform('pl_orbeccen', lower=0., upper=MaxEccentricity, testval=StartEccentricity)
                if omega_deg is None:
                    omega_sampled = pmx.Angle("omega_sampled", testval=OrbitStart.get('omega_sampled', 45 * np.pi / 180))
                else:
                    omega_sampled = omega_deg * np.pi / 180.0 - np.pi
                ecs = pm.Deterministic("ecs", tt.sqrt(e / MaxEccentricity) * tt.stack([tt.cos(omega_sampled), tt.sin(omega_sampled)]))

            # Longitude of the ascending node Omega; pl_orblan is the reported
            # Omega_deg, 180 deg from the sampled Omega
            Omega_deg = ConfigPrior('pl_orblan', IsAngleDeg=True, GuessTestval=OrbitStart.get('pl_orblan'))
            if Omega_deg is None:
                Omega = pmx.Angle("Omega", testval=OrbitStart.get('Omega', 60 * np.pi / 180))
            else:
                Omega = pm.Deterministic("Omega", Omega_deg * np.pi / 180.0 - np.pi)

            # Periastron timing: the time of periastron (BJD_TDB) or the phase
            # (deg), 360 deg times the fraction of a period from J2017.5 to
            # periastron; the config can hold one of the two
            tperi_bjd = ConfigPrior('pl_orbtper', GuessTestval=OrbitStart.get('pl_orbtper'))
            phase_deg = ConfigPrior('pl_orbphase', IsAngleDeg=True, GuessTestval=OrbitStart.get('pl_orbphase'))
            if tperi_bjd is not None:
                phase = pm.Deterministic("phase", 2.0 * np.pi * ((tperi_bjd - JD_REF_DR4) / 365.25) / tt.exp(logperiod_years))
            elif phase_deg is not None:
                phase = pm.Deterministic("phase", phase_deg * np.pi / 180.0)
            else:
                phase = pmx.Angle("phase", testval=OrbitStart.get('phase', 60 * np.pi / 180))

            # Derived Campbell elements; tperi in years since J2017.5, on the dt axis
            period_years = pm.Deterministic('period_years', tt.exp(logperiod_years))
            period = pm.Deterministic('period', period_years * 365.25)
            a0_mas = pm.Deterministic("a0_mas", tt.exp(loga0))     # mas
            a0_au = pm.Deterministic("a0_au", a0_mas / Parallax)   # au
            incl = pm.Deterministic('incl', tt.arccos(cosi))
            pm.Deterministic("incl_deg", incl * 180.0 / np.pi)
            ecc = pm.Deterministic("ecc", MaxEccentricity * tt.sum(ecs ** 2))
            omega = pm.Deterministic("omega", tt.arctan2(ecs[1], ecs[0]))
            pm.Deterministic("omega_deg", ((omega + np.pi) * 180.0 / np.pi) % 360.0) # argument of periastron
            pm.Deterministic("Omega_deg", ((Omega + np.pi) * 180.0 / np.pi) % 360.0) # longitude of the ascending node
            tperi = pm.Deterministic("tperi", period_years * phase / (2.0 * np.pi))

            # Astrometric companion mass (Msun, Mjup) from a0, for a dark
            # companion, by fixed-point iteration as in ConvertMassFunction_to_Masses.py:
            #     m2 <- a0_au (m_star + m2)^(2/3) / (G Msun P^2 / (4 pi^2))^(1/3)
            KeplerPeriodTerm = (ac.G * u.Msun * u.yr**2 / (4.0 * np.pi**2 * u.au**3)).decompose().value * period_years**2
            CompanionMassAstrometric = a0_au * m_star**(2.0/3.0) / KeplerPeriodTerm**(1.0/3.0)
            for _ in range(CompanionMassIterations):
                CompanionMassAstrometric = a0_au * (m_star + CompanionMassAstrometric)**(2.0/3.0) / KeplerPeriodTerm**(1.0/3.0)
            m2_astro = pm.Deterministic("m2_astro", CompanionMassAstrometric)
            pm.Deterministic("m2_astro_mjup", m2_astro * u.Msun.to(u.Mjup))

            # Thiele-Innes constants (mas), invariant under the (omega, Omega)
            # + 180 deg flip, so well defined even where those angles are not
            cw, sw = tt.cos(omega), tt.sin(omega)
            cO, sO = tt.cos(Omega), tt.sin(Omega)
            pm.Deterministic("A_TI", a0_mas * (cw * cO - sw * sO * cosi))
            pm.Deterministic("B_TI", a0_mas * (cw * sO + sw * cO * cosi))
            pm.Deterministic("F_TI", -a0_mas * (sw * cO + cw * sO * cosi))
            pm.Deterministic("G_TI", -a0_mas * (sw * sO - cw * cO * cosi))

            # a = -a0_mas: see "The photocentre orbit" in the module docstring.
            # Only the angular orbit enters; no stellar mass or distance.
            orbit = xo.orbits.KeplerianOrbit(period=period_years, a=-a0_mas, t_periastron=tperi,
                                             incl=incl, Omega=Omega, ecc=ecc, omega=omega)
            # exoplanet's reference (conjunction) time in BJD; not used downstream
            pm.Deterministic("t0", orbit.t0 * 365.25 + JD_REF_DR4)

            # x = North, y = East, projected onto the scan direction as the track is
            x_orb, y_orb, _ = orbit.get_planet_position(dt)
            w_orb = pm.Deterministic("w_orb", y_orb * tt.sin(Theta) + x_orb * tt.cos(Theta))
            w_BSModel = pm.Deterministic("w_BSModel", w_Track + w_orb)
            Residuals = AstroDataset['w'].values - w_BSModel

            # For plotting: track + orbit, the observations reconstructed onto
            # it, and one full orbit sampled uniformly in time from tperi
            RA_model_BS = pm.Deterministic("RA_model_BS", RA_Track + y_orb)
            Dec_model_BS = pm.Deterministic("Dec_model_BS", Dec_Track + x_orb)
            pm.Deterministic("RA_data_BS", RA_model_BS + Residuals * tt.sin(Theta))
            pm.Deterministic("Dec_data_BS", Dec_model_BS + Residuals * tt.cos(Theta))
            t_orbit_grid = tperi + np.linspace(0.0, 2.0 * np.pi, 300) * period_years / (2.0 * np.pi)
            x_orb_grid, y_orb_grid, _ = orbit.get_planet_position(t_orbit_grid)
            pm.Deterministic("RA_orbit_grid", y_orb_grid)
            pm.Deterministic("Dec_orbit_grid", x_orb_grid)

        if HasRV:
            # ----------------------------------------------------------
            # Joint RVs, sharing (period, tperi, ecc, omega) with the orbit:
            # get_radial_velocity depends on those and not on a, so reusing
            # `orbit` (built with a = -a0) is safe.
            # ----------------------------------------------------------
            if DeriveKfromA0:
                # K = 2 pi a0 sin(i) / (P sqrt(1 - e^2)), assuming a0 = a1 (a
                # dark companion); fit with DeriveKfromA0 False first to check
                # that the two amplitudes agree
                K_RV = pm.Deterministic("K_RV", 2.0 * np.pi * a0_au * tt.sin(incl) / (period_years * tt.sqrt(1.0 - ecc ** 2))
                                        * AuPerYearInMetresPerSecond)
            else:
                logK_RV = pm.Uniform("logK_RV", lower=np.log(1e-2), upper=np.log(1e6), testval=np.log(500.0))  # m/s
                K_RV = pm.Deterministic("K_RV", tt.exp(logK_RV))
            pm.Deterministic("K0", tt.reshape(K_RV, (1,)))

            # Spectroscopic companion mass (Msun, Mjup) from the mass function
            # f = P K^3 (1 - e^2)^1.5 / (2 pi G), by fixed-point iteration as in
            # ConvertMassFunction_to_Masses.py: m2 <- [f (m_star + m2)^2 / sin^3(i)]^(1/3).
            # With DeriveKfromA0 True it equals m2_astro.
            MassFunction = (u.day * (u.m / u.s)**3 / (2.0 * np.pi * ac.G)).to_value(u.Msun) * period * K_RV**3 * (1.0 - ecc**2)**1.5
            SinInclinationCubed = tt.sin(incl)**3
            CompanionMassSpectroscopic = (MassFunction * m_star**2 / SinInclinationCubed)**(1.0/3.0)
            for _ in range(CompanionMassIterations):
                CompanionMassSpectroscopic = (MassFunction * (m_star + CompanionMassSpectroscopic)**2 / SinInclinationCubed)**(1.0/3.0)
            m2_spec = pm.Deterministic("m2_spec", CompanionMassSpectroscopic)
            pm.Deterministic("m2_spec_mjup", m2_spec * u.Msun.to(u.Mjup))
            pm.Deterministic("m2sini_mjup", m2_spec * tt.sin(incl) * u.Msun.to(u.Mjup))

            # Shared RV trend in years from X_RVs_Ref (m/s/yr, m/s/yr^2), of
            # degree rvtrenddegree: 0 none, 1 linear, 2 linear + quadratic
            if RVTrendDegree == 1:
                RVTrend = pm.Normal("RVTrend", mu=0.0, sd=100.0, shape=1, testval=0.0)
            elif RVTrendDegree == 2:
                RVTrend = pm.Normal("RVTrend", mu=0.0, sd=100.0, shape=2, testval=np.array([0.0, 0.0]))

            # One offset (prior centred on the instrument's median RV) and one
            # jitter (HalfNormal, 50 m/s scale) per instrument, scattered onto
            # the RVs via InstID; RVDiag is the variance, error^2 + jitter^2
            RVOffset = pm.Normal("RVOffset", mu=np.array([np.median(Y_RVs[InstID == i]) for i in range(len(RVInstruments))]),
                                 sigma=2500., shape=len(RVInstruments))
            RVJitter = pm.HalfNormal("RVJitter", sigma=50, shape=len(RVInstruments))
            RVMean = tt.zeros(len(X_RVs))
            RVDiag = tt.zeros(len(X_RVs))
            for i in range(len(RVInstruments)):
                RVMean += RVOffset[i] * (InstID == i)
                RVDiag += (Yerr_RVs ** 2 + RVJitter[i] ** 2) * (InstID == i)
            pm.Deterministic("RVMean", RVMean)
            pm.Deterministic("RVDiag", RVDiag)
            OffsetSubtracted = Y_RVs - RVMean
            t_ref = (X_RVs_Ref - JD_REF_DR4) / 365.25

            def get_rv_model(t, name=''):
                '''RV model at times t (years since J2017.5, as for the orbit).

                Sign convention: with a = -a0_mas, get_radial_velocity(K) is the
                photocentre's velocity, so the minus sign puts the sampled
                (omega, Omega) 180 deg from the photocentre's: the mirror
                solution with the same sky path and reversed line-of-sight
                motion. That is the parameterisation the MAP converges from
                reliably, and the flip leaves the Thiele-Innes constants and
                every other parameter unchanged. omega_deg and Omega_deg add
                the 180 deg back, so the reported angles are the photocentre's.
                '''
                vrad = - orbit.get_radial_velocity(t, K=K_RV)
                pm.Deterministic("vrad" + name, vrad)
                if RVTrendDegree == 0:
                    bkg = pm.Deterministic("bkg" + name, tt.zeros(len(t)))
                elif RVTrendDegree == 1:
                    bkg = pm.Deterministic("bkg" + name, RVTrend[0] * (t - t_ref))
                else:
                    bkg = pm.Deterministic("bkg" + name, RVTrend[0] * (t - t_ref) + RVTrend[1] * ((t - t_ref)**2))
                return pm.Deterministic("rv_model" + name, vrad + bkg)

            rv_model = get_rv_model((X_RVs - JD_REF_DR4) / 365.25)
            get_rv_model((t_rv - JD_REF_DR4) / 365.25, name="_pred")    # fine grid, for plotting
            pm.Normal("rv_obs", mu=rv_model, sd=tt.sqrt(RVDiag), observed=OffsetSubtracted)

        pm.Normal(ObservedName, mu=0, sd=tt.sqrt(tt.exp(logAstroJitter)**2 + AstroDataset['w_err'].values**2), observed=Residuals)

        # Double check that everything looks good - we shouldn't see any NaNs!
        print(Model.check_test_point())
        print(f"{'='*25}\nStarting MAP optimization\n{'='*25}")
        if HasOrbit:
            # Two-stage MAP: the astrometric parameters (and the acceleration)
            # first with the orbit held at its start, then everything; far more
            # robust than optimizing all of them from the grid start at once.
            # RV models: (omega, Omega) + 180 deg leaves the astrometry unchanged
            # and flips only the RVs, and the MAP cannot cross between the two,
            # so also start from the flipped copy (negating the free value of an
            # Angle or of ecs adds pi) and keep the better MAP. Skipped when
            # omega or Omega has a config prior.
            StartPoints = [Model.test_point]
            if "omega_sampled" in Model.named_vars:
                FlipNames = ["omega_sampled", "Omega"]
            else:
                FlipNames = ["ecs", "Omega"]
            FlipNames = [Name for Name in FlipNames if hasattr(Model.named_vars[Name], "transformed")]
            if HasRV and len(FlipNames) == 2:
                FreeNames = [Model.named_vars[Name].transformed.name for Name in FlipNames]
                StartPoints.append({**Model.test_point, **{Name: -Model.test_point[Name] for Name in FreeNames}})
            MapCandidates = [pmx.optimize(pmx.optimize(StartPoint, vars=AstrometricVars)) for StartPoint in StartPoints]
            print("MAP log-probability from each start (grid, flipped):", [float(Model.logp(Solution)) for Solution in MapCandidates])
            MapSolution = max(MapCandidates, key=Model.logp)
        else:
            MapSolution = pmx.optimize(Model.test_point)
        print(f"{'='*25}\nFinished MAP optimization\n{'='*25}")

    print("Finished {} MAP".format(ModelName))
    print(Model.logp(MapSolution))
    for k, v in sorted(MapSolution.items()):
        if not k.endswith("__") and np.ndim(v) == 0:
            print("  %-14s % .6g" % (k, float(v)))
    MapSolutions[ModelName] = MapSolution

    # Variables in the trace plot, samples csv and corner plot, and the
    # derived ones in the summary table only; pm.summary raises on a
    # variable that is not in the trace, so these follow the model
    TraceVarNames = list(SingleVarNames)
    SummaryOnlyVarNames = []
    if HasAccel:
        TraceVarNames += ['AccRA', 'AccDec']
    if HasOrbit:
        TraceVarNames += ["logperiod_years", "loga0", "tperi", "ecc", "phase", "omega_deg", "Omega_deg", "cosi"]
        SummaryOnlyVarNames += ["period", "period_years", "a0_mas", "a0_au", "incl_deg", "A_TI", "B_TI", "F_TI", "G_TI",
                                "m_star", "m2_astro", "m2_astro_mjup"]
        # The orbit-grid search comes first in the model's pages, once per search
        if GuessOrbit and all(Figure is not OrbitGuesses[HasAccel][1] for Figure in PdfFigures):
            PdfFigures.append(OrbitGuesses[HasAccel][1])
    if HasRV:
        TraceVarNames += ["K_RV"]
        if RVTrendDegree > 0:
            TraceVarNames += ["RVTrend"]
        TraceVarNames += ["RVOffset", "RVJitter"]
        SummaryOnlyVarNames += ["m2_spec", "m2_spec_mjup", "m2sini_mjup"]

    # The LOO lines of every model fitted before this one, in the order fitted
    EarlierLooText = "\n".join(LooTexts.values())
    Trace, LooText, SummaryFigure, TraceFigure = SampleAndSummarise(Model, MapSolution, ModelName, TraceVarNames, SummaryOnlyVarNames,
                                                                    EarlierLooText=EarlierLooText)
    LooTexts[ModelName] = LooText

    # Figures: MCMC along-scan and sky plots, summary table, trace plot; the
    # along-scan plot of a model with an orbit shows the orbit on its own
    if HasOrbit:
        ModelKey, OrbitKey = 'w_BSModel', 'w_orb'
    else:
        ModelKey, OrbitKey = 'w_{}Model'.format(TrackSuffix), None
    if ModelName == 'Single':
        SkyTitle = "Single Star MCMC Fit for {}\n{}".format(StarName, LooText)
    else:
        SkyTitle = "{} MCMC Fit for {}\n{}\n{}".format(ModelName, StarName, EarlierLooText, LooText)
    PdfFigures += [
        PlotAstroAL(AstroDataset, soln=None, trace=Trace, outdir=ResultDirectory, label=ModelLabels[ModelName],
                    ModelKey=ModelKey, OrbitKey=OrbitKey, Title="{} MCMC\n{}".format(ModelLabels[ModelName], LooText)),
        PlotAstroSky(AstroDataset, soln=None, trace=Trace, outdir=ResultDirectory, label=StarName,
                     ModelSuffix=TrackSuffix, ModelLabel=TrackLabel, Title=SkyTitle),
        SummaryFigure, TraceFigure]
    if HasRV:
        PdfFigures.append(PlotRVCurve(RVDict=RVDict, RV_GP=False, trace=Trace, MakePlots=False, Title='MCMC\n' + LooText, NPlanets=1))
        # One phase-folded page per planet
        PdfFigures += list(PlotPhaseFoldedRV_MCMC(RVDict=RVDict, RV_GP=False, trace=Trace, MakePlots=False, NPlanets=1))

# ----------------------------------------------------------------------
# One multi-page PDF with every model's pages, in the order fitted. The MAP
# solutions only start the sampler and are not plotted.
# ----------------------------------------------------------------------
pp = PdfPages(os.path.join(ResultDirectory, 'Plots_{}.pdf'.format(RunName)))
for Figure in PdfFigures:
    pp.savefig(Figure)
pp.close()
print(f"{'='*9}\nAll Done!\n{'='*9}")
