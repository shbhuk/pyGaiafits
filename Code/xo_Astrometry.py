"""
xo_Astrometry.py -- Bayesian fits to Gaia DR4 pre-release epoch (along-scan)
astrometry for one source, optionally jointly with radial velocities.

Overview
--------
The script reads the per-CCD along-scan (AL) abscissae for one ``source_id``
from the Gaia DR4 pre-release epoch-astrometry VOTable and fits them with
PyMC3 / exoplanet. It always fits the 5-parameter single-star model first,
then the other models listed in ``--Analysis``, each seeded from the
single-star MAP solution. Every model is MAP-optimized, sampled with NUTS
and summarized; all of them share one multi-page PDF and one PSIS-LOO file,
plus csv and png outputs per model.

Models
------
Every model is the single-star model plus any of three parts: a constant
proper-motion acceleration (``Accel`` in the name), a photocentre orbit
(``Binary``) and, with the orbit, a joint RV model (``RV``). All of them are
built by the same code. ``--Analysis`` lists the models to fit besides
Single, comma-separated; Single always runs, first, and the others run in
the order below whatever order they are listed in (so Accel, if listed,
starts AccelBinary):

    ``Single``         position offsets (dRA, dDec), proper motions
                       (PMRA, PMDec), parallax and an along-scan jitter term
    ``Accel``          Single plus AccRA, AccDec (mas/yr^2), as in Gaia's
                       7-parameter acceleration solutions: the signature of
                       a companion with a period much longer than the baseline
    ``Binary``         Single plus a photocentre orbit
    ``BinaryRV``       Binary plus the joint RV model
    ``AccelBinary``    Single plus the acceleration and an orbit: a shorter
                       orbit on top of the pull of a wide companion
    ``AccelBinaryRV``  AccelBinary plus the joint RV model

Without ``--Analysis``, or with ``--Analysis Single``, only Single is
fitted; ``--Analysis Accel`` fits Single and Accel, and ``--Analysis
Accel,Binary,AccelBinary`` fits all four astrometry-only models.
``Binary+RV`` is read as BinaryRV. Each model fitted adds its pages to the
one PDF and its rows to the one LOO file, and writes its own ChainSummary,
samples csv and corner plot (see Outputs).

The parts:

Acceleration
    The position gains 1/2 (AccRA, AccDec) dt^2. The priors are Normal(0,
    10 mas/yr^2), or those in the config's [Acceleration] section. The
    sampler starts from a weighted least-squares fit of the 7-parameter
    linear model, or from the Accel MAP for the AccelBinary models.
Orbit
    A photocentre orbit in Campbell elements (P, a0, e, omega, Omega, i,
    T_peri), with the Thiele-Innes constants (A, B, F, G) recorded as
    derived quantities. The priors are broad defaults, or those given in the
    config. By default the sampler starts from the Thiele-Innes grid search
    in ``xo_utils.scan_orbit_init``, which sets only the starting values,
    not the priors. An orbit much longer than the data mimics an
    acceleration, so in the AccelBinary models the default period prior and
    the grid search stop at AccelBinaryMaxPeriodBaselines times the
    observing baseline (a Uniform pl_orbper prior in the config overrides
    this), and the grid search runs on the astrometry with the
    least-squares acceleration taken out.
RV
    A joint RV model sharing (P, T_peri, e, omega) with the astrometric
    orbit. The RV semi-amplitude is by default derived from a0, i, P and e
    so a single orbit fits both datasets (DeriveKfromA0=True); set
    DeriveKfromA0=False to sample K independently as a consistency check.

Only the AL direction enters the likelihood; the across-scan (AC)
measurements are not used.

Conventions
-----------
Scan geometry
    ``Theta`` is the Gaia scan position angle in radians. The AL unit
    vector is ``(sin Theta, cos Theta)`` in (alpha*, delta), so the modelled
    abscissa is

        w = sin(Theta) * (dRA  + PMRA  * (dt - r dt^2))     <- East  term
          + cos(Theta) * (dDec + PMDec * (dt - r dt^2))     <- North term
          + Parallax * (1 - r dt) * ParallaxFactorAl  [+ orbit projected onto AL]

    with r = v_r / d the perspective-acceleration rate (PerspectiveRate),
    from the systemic RV st_radv in the config (r = 0 without it).

Epochs
    ``dt`` is Julian years since J2017.5, the DR4 design-matrix reference
    epoch. The astrometric period, ``tperi`` and the orbit grid all live on
    that axis. RV times are BJD and are mapped onto it on the fly with
    ``(t - JD_REF_DR4) / 365.25``.

Units
    Parallax, position offsets, a0 and the Thiele-Innes constants in mas;
    proper motions in mas/yr; the period in years internally (``period`` is
    reported in days); RVs, K, offsets and jitters in m/s; the RV trend
    terms in m/s/yr and m/s/yr^2.

The photocentre orbit
    The orbit is built as ``xo.orbits.KeplerianOrbit(..., a=-a0_mas)``.
    exoplanet places a companion at minus the semi-major axis, so the
    negative sign makes ``get_planet_position`` return a displacement of
    +a0 -- the photocentre, which for a faint companion moves with the
    primary. It returns ``(x, y, z)`` with x = North (Dec offset) and
    y = East (RA offset), which is why ``w_orb = y*sin(Theta) +
    x*cos(Theta)``. exoplanet reads ``a`` as R_sun and ``period`` as days
    and derives a total mass from them, which is negative here and has no
    physical meaning. It cancels rather than being ignored: exoplanet forms
    the orbit as ``a_planet = -a * m_star / m_total``, and with no mass
    passed ``m_planet`` is zero, so that ratio is exactly 1 and
    ``a_planet = +a0``. Supplying ``m_planet`` would break the cancellation
    and let the negative mass through.

Angle degeneracy
    The sky orbit is unchanged under (omega, Omega) -> (omega + 180 deg,
    Omega + 180 deg): the Thiele-Innes constants are exactly invariant, so
    the flip traces an identical path on the sky and reverses only the
    line-of-sight motion. In ``Binary`` mode the two angles are therefore
    defined only up to that flip, and the RVs break it in ``Binary+RV``,
    where the MAP is run from both and the better one starts the sampler.

    ``omega_deg`` and ``Omega_deg`` are the photocentre's elements --
    for a dark companion, the primary's -- on the convention used by the
    Gaia NSS tables and the double-star literature. They sit 180 deg from
    the sampled ``omega`` and ``Omega`` because of the sign used at the RV
    model; see the note there.


Command-line usage
------------------
    python xo_Astrometry.py --StarName Gaia4 --RunName SingleStarFit --Analysis Single

    python xo_Astrometry.py --StarName Gaia4 --RunName AccelFit --Analysis Accel

    python xo_Astrometry.py --StarName Gaia4 --RunName BinaryStarFit --Analysis Binary \\
                            --GuessOrbit False

    python xo_Astrometry.py --StarName Gaia4 --RunName AllFour --Analysis Accel,Binary,AccelBinary

    python xo_Astrometry.py --StarName Gaia4 --RunName BinaryStarAstroRVFit --Analysis BinaryRV \\
                            --DeriveKfromA0 False

Any argument left out falls back to the defaults set near the top of the
script. The data files are named in the star's config file, not on the
command line.

Inputs
------
``<DataParentDirectory>/<StarName>/<StarName>_config.txt``
    Required; the run stops without it. ``DataParentDirectory`` is set in
    the local ``Config`` module. Read with configparser, as in pyexofits:

        [Stellar]
        # Stellar Mass (Sol Mass)
        st_mass = 0.64
        st_masserr1 = 0.02
        # Optional: systemic RV (km/s) for the perspective acceleration
        st_radv = -12.3

        [Astrometry]
        # Gaia DR4 epoch astrometry: the archive's .fits or a Bhumi .h5,
        # assumed to be in Data/<StarName>/ unless given as an absolute path.
        # For the DR4 pre-release VOTable (.xml) also give source_id.
        astrometry_filepath = EPOCH_ASTROMETRY_Gaia_DR4_1457486023639239296.fits

        [RV]
        # Only read when an RV model is fitted. One csv for all instruments,
        # columns bjd, rv [m/s], e_rv [m/s], inst (optional boolean Use),
        # assumed to be in Data/<StarName>/ unless given as an absolute path.
        rv_filepath = Gaia4_RVs.csv
        # Systemic RV trend shared by all instruments: 0 = none (only the
        # per-instrument offsets), 1 = linear, 2 = linear + quadratic
        rvtrenddegree = 1

        [Planet]
        # Optional, used with or without --GuessOrbit. For each parameter
        # <x>: <x>_priortype = Normal or Uniform; <x>_1, <x>_2 = mean and sd
        # (Normal) or lower and upper bound (Uniform); <x>_testval = None
        # or a starting value. The start is <x>_testval when it is a number
        # (it wins over the orbit-grid guess), else the orbit-grid guess
        # (GuessOrbit True), else the mean or the middle of the range.
        # Parameters left out keep the broad default priors (listed,
        # commented out, in Data/Gaia4/Gaia4_config.txt).
        #   pl_orbper   period (days)
        #   pl_orba0    photocentre semi-major axis (mas)      [not an archive label]
        #   pl_orbincl  inclination (deg)
        #   pl_orbeccen eccentricity
        #   pl_orblper  argument of periastron, small omega, = omega_deg (deg)
        #   pl_orblan   longitude of ascending node, big Omega, = Omega_deg (deg)  [not an archive label]
        #   pl_orbtper  time of periastron (BJD_TDB), or instead
        #   pl_orbphase phase of periastron (deg): 360 x the fraction of a period
        #               from J2017.5 to periastron   [not an archive label]
        pl_orbper_priortype = Uniform
        pl_orbper_1 = 10
        pl_orbper_2 = 3000
        pl_orbper_testval = None

        [Acceleration]
        # Optional, for the Accel models: priors on AccRA and AccDec
        # (mas/yr^2) in the same form as [Planet]; left out, each is
        # Normal(0, 10)
        AccRA_priortype = Normal
        AccRA_1 = 0
        AccRA_2 = 10
        AccRA_testval = None

Outputs
-------
Written to ``<DataParentDirectory>/<StarName>/<RunName>/``, 

    ``<StarName>_config_<RunName>.txt``  copy of the config file used
    ``xo_Astrometry_<RunName>.py``       copy of this script as run

    ``Plots_<RunName>.pdf``        for each model fitted: MCMC along-scan
                                   and sky plots, the posterior summary
                                   table and the trace plot; the binary
                                   pages also hold the orbit-grid
                                   initialization and, with RVs, the RV
                                   posterior figures
    ``LOO_<RunName>.csv``          PSIS-LOO cross-validation (elpd_loo, its
                                   standard error, p_loo, number of points,
                                   number with Pareto k > 0.7, and the
                                   per-point elpd values) for each model
                                   (column Model) and likelihood term and,
                                   with RVs, their total

    and for each model <Model> fitted (Single, Accel, Binary, BinaryRV,
    AccelBinary or AccelBinaryRV):

    ``ChainSummary_<Model>_<RunName>.csv``  the summary table as csv
    ``MCMC_Samples_<Model>.csv``            posterior samples of the trace variables
    ``CornerPlot_<Model>.png``              corner plot

Dependencies
------------
Third-party: numpy, matplotlib, pymc3, pymc3_ext, exoplanet, theano, corner,
astropy, and arviz (used by ``pm.summary`` / ``pm.traceplot``). 

Local modules shipped alongside this file: ``xo_utils`` (data loading, the
orbit-grid initializer, RV reading), ``xo_ResultPlots`` (all figures), and
``Config`` (defines ``DataParentDirectory``).

References
----------
The single-star along-scan model follows GAIA-C3-TN-LU-LL-061, available
from the public DPAC documents page:
https://www.cosmos.esa.int/web/gaia/public-dpac-documents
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
AuPerYearInMetresPerSecond = (1.0 * u.au / u.yr).to_value(u.m / u.s)
# Fixed-point iterations for the companion masses; each contracts the error by at most 2/3
CompanionMassIterations = 50
# Upper limit on the binary eccentricity. exoplanet's Kepler solver fails at
# e = 1, which |ecs|^2 reaches in floating point at the edge of the unit disk,
# so ecc = MaxEccentricity * |ecs|^2
MaxEccentricity = 0.99
# In the AccelBinary models, without a Uniform pl_orbper prior in the config,
# the period prior and the orbit grid search stop at this many observing
# baselines: a much longer orbit is indistinguishable from the acceleration
AccelBinaryMaxPeriodBaselines = 1.0
# Default prior width of AccRA and AccDec (mas/yr^2), Normal centred on 0
AccelerationPriorSd = 10.0

try:
	pwd = os.path.dirname(os.path.abspath(__file__))
except:
    # Do not need to modify if running as a script
	pwd = r'/home/skanodia/resgroupdir/pyGaiafits/Code'

print(pwd)
sys.path.append(pwd)

from xo_utils import FilterRVData, load_dr4prerelease_epoch_astrometry, load_dr4_epoch_astrometry, scan_orbit_init
from xo_ResultPlots import PlotRVCurve, PlotPhaseFoldedRV_MCMC, PlotAstroAL, PlotAstroSky
from Config import DataParentDirectory


DR4_DESIGN_MATRIX_REF_JYEAR = 2017.5
JD_J2000 = 2451545.0
JD_REF_DR4 = JD_J2000 + (DR4_DESIGN_MATRIX_REF_JYEAR - 2000.0) * 365.25

##############################
# Note that Gaia time values are in TCB standard (Barycentric Coordinate Time), which is different from TDB.
# The difference between the two is ~ 24 seconds and is linearly increasing.

def PerspectiveRate(Parallax, RadialVelocity):
    """
    Perspective-acceleration rate r = v_r / d, in 1/yr.

    A star moving radially changes distance, so to first order in r*t its
    proper motion and parallax evolve as mu(t) = mu (1 - 2 r t) and
    parallax(t) = parallax (1 - r t). Integrating the proper motion moves
    the position by mu (t - r t^2) instead of mu t.

    Parameters
    ----------
    Parallax : float or theano tensor
        Parallax, mas.
    RadialVelocity : float
        Systemic radial velocity, km/s (positive receding).

    Returns
    -------
    r : float or theano tensor
        v_r / d in 1/yr.

    Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 4
    """
    return RadialVelocity * Parallax * ((u.km / u.s) * u.mas.to(u.rad) / u.au).to_value(1 / u.yr)


def SingleStarAstrometry(Data, dt, dRA, dDec, PMRA, PMDec, Parallax, RadialVelocity=0.0):
    """
    Modelled along-scan (AL) abscissa for a 5-parameter single-star solution.

    Equations based on 
    GAIA-C3-TN-LU-LL-061 available at `Public DPAC documents <https://www.cosmos.esa.int/web/gaia/public-dpac-documents>`__.

    The AL direction is the unit vector (sin Theta, cos Theta) in
    (alpha*, delta), so the East (RA) terms are projected with sin(Theta)
    and the North (Dec) terms with cos(Theta).

    Parameters
    ----------
    Data : pandas.DataFrame
        Epoch astrometry from load_dr4prerelease_epoch_astrometry or
        load_dr4_epoch_astrometry. Only the Theta
        (scan position angle, radians) and ParallaxFactorAl columns are
        read here.
    dt : array_like
        Epoch times in Julian years relative to J2017.5 -- normally the
        'dt' column of the same table. Passed separately so the model can
        be evaluated on a different time grid.
    dRA, dDec : float or theano tensor
        Offsets from the catalogue reference position, mas. dRA is the
        great-circle offset, i.e. already multiplied by cos(dec).
    PMRA, PMDec : float or theano tensor
        Proper motions, mas/yr; PMRA is mu_alpha* = mu_alpha cos(dec).
    Parallax : float or theano tensor
        Parallax, mas.
    RadialVelocity : float, optional
        Systemic radial velocity, km/s, for the perspective acceleration
        (see PerspectiveRate). 0 leaves it out.

    Returns
    -------
    w : array_like or theano tensor
        Modelled AL abscissa in mas, one entry per row of Data. Symbolic
        when the parameters are PyMC3 variables, a plain array for floats.
    """
    
    Theta = Data['Theta'].values

    # Perspective acceleration: the proper motion moves the star by
    # mu (t - r t^2) and the parallax scales by (1 - r t)
    Rate = PerspectiveRate(Parallax, RadialVelocity)
    PMTime = dt - Rate * dt**2

    # Along scan coordinate
    w = np.sin(Theta)*(dRA + PMRA*PMTime) + np.cos(Theta)*(dDec + PMDec*PMTime) + Parallax*(1.0 - Rate*dt)*Data['ParallaxFactorAl'].values
    #       ^ East term                      ^ North term    

    return w




# ----------------------------------------------------------------------
# Defaults. StarName, RunName, Analysis, GuessOrbit and DeriveKfromA0 are
# overridden by the command-line arguments below whenever those are given.
# The data files, the stellar mass, the RV trend degree, st_radv and any
# priors come from the star's config file.
#   Analysis   : the models to fit besides Single, comma-separated (see
#                Models in the module docstring); 'Single', the default,
#                fits Single only.
#   GuessOrbit : start the sampler from scan_orbit_init's Thiele-Innes grid
#                search (True) or from default starting values (False). The
#                priors are the same either way.
#   Nchains    : parallel NUTS chains, also the number of cores used.
#   DeriveKfromA0 : True derives the RV semi-amplitude from the astrometric
#                photocentre amplitude, so one orbit fits both datasets.
#                This assumes a0 = a1 (beta = 0, a dark companion). False
#                samples K independently, leaving the astrometric and
#                spectroscopic amplitudes free to be compared as a
#                consistency check. Only used by the RV models.
# ----------------------------------------------------------------------

StarName = 'Gaia4'
RunName = 'TestBinaryFit'
Analysis = 'Single'

GuessOrbit = True
DeriveKfromA0 = True
Nchains = 3



# ----------------------------------------------------------------------
# Command-line interface. Every argument is optional and overrides the
# default above. GuessOrbit and DeriveKfromA0 take True or False.
# ----------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Run Astrometric Fit")
parser.add_argument("--StarName", required=False, type=str, default=None, help="StarName")
parser.add_argument("--RunName", required=False, type=str, default=None, help="RunName")
parser.add_argument("--Analysis", default=None,
	help="Models to fit besides Single, which always runs, comma-separated: Accel, Binary, BinaryRV, AccelBinary, "
	     "AccelBinaryRV (Binary+RV = BinaryRV); 'Single', the default, fits Single only")
parser.add_argument("--GuessOrbit", choices=["True", "False"], default=None,
	help="Start the orbit from the Thiele-Innes grid search (True) or from default values (False); the priors are the same either way")
parser.add_argument("--DeriveKfromA0", choices=["True", "False"], default=None,
	help="Derive the RV semi-amplitude from a0 (True) or sample it independently (False)")
args = vars(parser.parse_args())

if args['StarName'] is not None:
	StarName = args['StarName']

if args['RunName'] is not None:
    RunName = args['RunName']

if args['Analysis'] is not None:
    Analysis = args['Analysis']

# Models fitted, in this order: Single always, then those listed in
# Analysis. Each model gets its own MAP fit and NUTS sampling and writes its
# own files; all of them go into the one PDF and the one LOO file.
ModelOrder = ['Single', 'Accel', 'Binary', 'BinaryRV', 'AccelBinary', 'AccelBinaryRV']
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

if args['GuessOrbit'] is not None:
	GuessOrbit = args['GuessOrbit'] == 'True'

if args['DeriveKfromA0'] is not None:
	DeriveKfromA0 = args['DeriveKfromA0'] == 'True'


########################################
########################################
if FitRV: Prefix = 'NSS_wRV_'
elif FitBinary: Prefix = 'NSS_'
elif FitAccel: Prefix = 'SSAccel_'
else: Prefix = 'SS_'

RunName = Prefix + '_' + RunName + '_' +  StarName

print("RunName = ", RunName)


# Create a new ResultDirectory in DataDirectory based on the RunName.
# os.mkdir creates only the final level, so
# <DataParentDirectory>/<StarName>/ must already exist or this
# raises FileNotFoundError. An existing directory is reused, and files
# from an earlier run with the same RunName are overwritten.
DataDirectory = os.path.join(DataParentDirectory, StarName)
ResultDirectory = os.path.join(DataDirectory, RunName)

# Star config file, as in pyexofits. Checked before the result directory is
# made, so a missing config leaves nothing behind.
ConfigFilePath = os.path.join(DataDirectory, StarName+'_config.txt')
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

####################################################################
M_star = float(TargetConfig['Stellar']['st_mass']), float(TargetConfig['Stellar']['st_masserr1'])
# Systemic RV (km/s) for the perspective acceleration; left out (0) if not given
RadialVelocityKms = float(TargetConfig['Stellar'].get('st_radv', fallback='0'))
print("Perspective acceleration with st_radv = {} km/s".format(RadialVelocityKms))

# Data files are assumed to be in Data/<StarName>/; os.path.join keeps an
# absolute path as it is
AstrometryFilePath = os.path.join(DataDirectory, TargetConfig['Astrometry']['astrometry_filepath'])
if FitRV:
	RVFilePath = os.path.join(DataDirectory, TargetConfig['RV']['rv_filepath'])
	# Systemic RV trend: 0 = none (only the per-instrument offsets), 1 = linear, 2 = linear + quadratic
	RVTrendDegree = int(TargetConfig['RV']['rvtrenddegree'])
	if RVTrendDegree not in (0, 1, 2):
		sys.exit("rvtrenddegree must be 0, 1 or 2, not {}".format(RVTrendDegree))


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


def ConfigPrior(Label, Lower=None, Upper=None, GuessTestval=None, IsAngleDeg=False, Section='Planet'):
    """
    Prior for one parameter from the config's Section ([Planet] for the
    orbit, [Acceleration] for AccRA and AccDec), to be called inside a
    pm.Model. For a parameter <x> the section holds

        <x>_priortype = Normal or Uniform
        <x>_1 = mean (Normal) or lower bound (Uniform)
        <x>_2 = sd (Normal) or upper bound (Uniform)
        <x>_testval = None, or a starting value

    The starting value is, in order: <x>_testval when it is a number; else
    GuessTestval (the orbit-grid guess, in the units of <x>, moved inside
    the prior's support if needed); else the Normal mean or the middle of
    the Uniform range. For an angle (IsAngleDeg True) the guess is first
    wrapped by multiples of 360 deg to within 180 deg of the prior's centre,
    so e.g. a guess of 350 deg starts at -10 deg in a -180 to 180 deg prior.
    Lower and Upper bound a Normal prior to the physical range (e.g. 0 to 1
    for the eccentricity). Returns the PyMC3 variable, named <x>, or None
    when <x>_priortype is not in the config.

    Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 7; Section added 2026 December 28
    """
    if not TargetConfig.has_option(Section, Label + '_priortype'):
        return None
    PriorType = TargetConfig[Section][Label + '_priortype'].strip()
    Value1 = float(TargetConfig[Section][Label + '_1'])
    Value2 = float(TargetConfig[Section][Label + '_2'])
    TestvalString = TargetConfig[Section].get(Label + '_testval', 'None').strip()
    if IsAngleDeg and (GuessTestval is not None):
        PriorCentreDeg = Value1 if PriorType == 'Normal' else 0.5 * (Value1 + Value2)
        GuessTestval = PriorCentreDeg + ((GuessTestval - PriorCentreDeg + 180.0) % 360.0 - 180.0)

    if PriorType == 'Normal':
        if TestvalString != 'None':
            Testval = float(TestvalString)
        else:
            Testval = PriorStartValue(GuessTestval, Lower, Upper, Value1, Label)
        print("Prior {}: Normal(mu={}, sd={}), testval {}".format(Label, Value1, Value2, Testval))
        if Lower is None and Upper is None:
            return pm.Normal(Label, mu=Value1, sd=Value2, testval=Testval)
        return pm.Bound(pm.Normal, lower=Lower, upper=Upper)(Label, mu=Value1, sd=Value2, testval=Testval)
    elif PriorType == 'Uniform':
        if TestvalString != 'None':
            Testval = float(TestvalString)
        else:
            Testval = PriorStartValue(GuessTestval, Value1, Value2, 0.5 * (Value1 + Value2), Label)
        print("Prior {}: Uniform({}, {}), testval {}".format(Label, Value1, Value2, Testval))
        return pm.Uniform(Label, lower=Value1, upper=Value2, testval=Testval)
    sys.exit("{}_priortype must be Normal or Uniform, not {}".format(Label, PriorType))

########################################
########################################

# The archive's DR4 .fits or a Bhumi .h5; a DR4 pre-release VOTable (.xml)
# also needs the star's source_id in the [Astrometry] section
if AstrometryFilePath.endswith('.xml'):
    AstroDataset = load_dr4prerelease_epoch_astrometry(xml_path=AstrometryFilePath,
                                                       source_id=int(TargetConfig['Astrometry']['source_id']),
                                                       only_used_by_agis=True)
else:
    AstroDataset = load_dr4_epoch_astrometry(AstrometryFilePath, only_used_by_agis=True)
# Sorting by dt is load-bearing, not cosmetic: PlotAstroAL pairs model
# and data element-wise in its residual panel and is only correct for a
# time-ordered table (see its docstring). reset_index() without drop=True
# also keeps the loader's original row number as an 'index' column.
AstroDataset = AstroDataset.sort_values("dt").reset_index()

Theta = AstroDataset['Theta'].values
# Parallax factors rotated from (AL, AC) into (RA, Dec). Kept for
# inspection; the fit itself uses ParallaxFactorAl directly and never
# reads these. They are all NaN if the input table has no
# parallax_factor_ac column.
ParallaxFactorRA = AstroDataset['ParallaxFactorAl'].values * np.sin(Theta) + AstroDataset['ParallaxFactorAc'].values * np.cos(Theta)
ParallaxFactorDec = AstroDataset['ParallaxFactorAl'].values * np.cos(Theta) - AstroDataset['ParallaxFactorAc'].values * np.sin(Theta)    

BaselineDays = np.ptp(AstroDataset['dt'].values) * 365.25
HalfDtSquared = 0.5 * AstroDataset['dt'].values**2

# Starting acceleration for the Accel models: weighted least squares of the
# 7-parameter linear model (offsets, parallax, proper motions, AccRA,
# AccDec; the perspective term is left out here), in mas/yr^2
if FitAccel:
    DesignMatrix = np.column_stack([np.sin(Theta), np.cos(Theta), AstroDataset['ParallaxFactorAl'].values,
                                    AstroDataset['dt'].values * np.sin(Theta), AstroDataset['dt'].values * np.cos(Theta),
                                    HalfDtSquared * np.sin(Theta), HalfDtSquared * np.cos(Theta)])
    Weights = 1.0 / AstroDataset['w_err'].values
    LeastSquaresAccRA, LeastSquaresAccDec = np.linalg.lstsq(DesignMatrix * Weights[:, None], AstroDataset['w'].values * Weights, rcond=None)[0][5:]
    print("Least-squares acceleration: AccRA {:.4g}, AccDec {:.4g} mas/yr^2".format(LeastSquaresAccRA, LeastSquaresAccDec))

# Thiele-Innes grid search over trial periods, eccentricities and
# periastron times. Returns Campbell elements (P_days, a0, e, omega, Omega,
# cosi, phase) and a diagnostic figure for the PDF. They are used only as
# the sampler's starting point, never in the priors, so the data are not
# used twice. The period range searched is that of a Uniform pl_orbper prior
# in the config's [Planet] section when there is one; otherwise
# P_min=None / P_max=None select its defaults: 10 days and twice the
# observing baseline. The AccelBinary models get their own search, on the
# astrometry with the least-squares acceleration taken out and, without a
# Uniform pl_orbper prior, up to AccelBinaryMaxPeriodBaselines baselines.
# OrbitGuesses[HasAccel] = (guess, figure) for the models with an orbit.
OrbitGuesses = {}
if FitBinary & GuessOrbit:
    ScanPeriodMinDays, ScanPeriodMaxDays = None, None
    if TargetConfig.has_option('Planet', 'pl_orbper_priortype') and TargetConfig['Planet']['pl_orbper_priortype'].strip() == 'Uniform':
        ScanPeriodMinDays = float(TargetConfig['Planet']['pl_orbper_1'])
        ScanPeriodMaxDays = float(TargetConfig['Planet']['pl_orbper_2'])
        print("Period scan limited to the config's pl_orbper prior: {} - {} d".format(ScanPeriodMinDays, ScanPeriodMaxDays))
    if any(Name in ModelsToRun for Name in ('Binary', 'BinaryRV')):
        OrbitGuesses[False] = scan_orbit_init(data=AstroDataset, map_soln=None, P_min=ScanPeriodMinDays, P_max=ScanPeriodMaxDays, oversample=10.0, top_k=5, MakePlot=True)
    if any(Name in ModelsToRun for Name in ('AccelBinary', 'AccelBinaryRV')):
        AccelScanMaxDays = ScanPeriodMaxDays if ScanPeriodMaxDays is not None else AccelBinaryMaxPeriodBaselines * BaselineDays
        print("AccelBinary period scan up to {:.0f} d, with the least-squares acceleration taken out".format(AccelScanMaxDays))
        AccelRemovedDataset = AstroDataset.assign(w=AstroDataset['w'].values - (LeastSquaresAccRA * np.sin(Theta) + LeastSquaresAccDec * np.cos(Theta)) * HalfDtSquared)
        OrbitGuesses[True] = scan_orbit_init(data=AccelRemovedDataset, map_soln=None, P_min=ScanPeriodMinDays, P_max=AccelScanMaxDays, oversample=10.0, top_k=5, MakePlot=True)
        OrbitGuesses[True][1].axes[0].set_title("Epoch Astrometry Period Guess for the AccelBinary models (least-squares acceleration taken out)", fontsize=10)

########################################################################
########################################################################
# Read in RVs, one instrument at a time, keyed off the 'inst' column.
# Julian year J2017.5 in JD, matching the DR4_DESIGN_MATRIX_REF_JYEAR convention
# used for tperi/Period elsewhere in this script (dt = years since this epoch).


if FitRV:

    print("Reading in RVs from " + RVFilePath)
    AllRVData = FilterRVData(RVFilePath)
    if 'inst' not in AllRVData.columns:
        sys.exit("RV csv must have an 'inst' column identifying the instrument per row")
    
    RVDict = {}
    RVInstruments = []
    
    X_RVs = []
    Y_RVs = []
    Yerr_RVs = []
    InstID = []
    InstIndex = 0    

    RVInstruments = sorted(AllRVData['inst'].unique())
    for RVInst in RVInstruments:
        print("Reading in RV Instrument " + RVInst)
        RVData = AllRVData[AllRVData['inst'] == RVInst]
        # Time, RV, Error in RV
        x_rv = np.array(RVData.bjd)
        y_rv = np.array(RVData.rv) # m/s
        yerr_rv = np.array(RVData.e_rv)
        
        RVDict['x_rv_'+RVInst] = x_rv
        RVDict['y_rv_'+RVInst] = y_rv
        RVDict['yerr_rv_'+RVInst] = yerr_rv
    
        X_RVs.append(x_rv)
        Y_RVs.append(y_rv)
        Yerr_RVs.append(yerr_rv)
        InstID.append(np.repeat(InstIndex, len(x_rv)))
        
        # Increment the Instrument Index
        InstIndex += 1
    
    ## Sort and clean the RV arrays
    X_RVs = np.concatenate(X_RVs)
    Y_RVs = np.concatenate(Y_RVs)
    Yerr_RVs = np.concatenate(Yerr_RVs)
    InstID = np.concatenate(InstID)
    
    inds = np.argsort(X_RVs)
    X_RVs =  np.ascontiguousarray(X_RVs[inds], dtype=float)
    Y_RVs =  np.ascontiguousarray(Y_RVs[inds], dtype=float)
    Yerr_RVs =  np.ascontiguousarray(Yerr_RVs[inds], dtype=float)
    InstID =  np.ascontiguousarray(InstID[inds], dtype=int)
    
    RVDict['X_RVs'] = X_RVs
    RVDict['Y_RVs'] = Y_RVs
    RVDict['Yerr_RVs'] = Yerr_RVs
    RVDict['InstID'] = InstID
    RVDict['RVInstruments'] = RVInstruments
            
    # Fine BJD grid spanning the RVs plus 10 days either side, on which the
    # RV model is evaluated for plotting only.
    t_rv = np.linspace(X_RVs.min()-10, X_RVs.max()+10, 5000)
    RVDict['t_rv'] = t_rv

    # Reference epoch for the RV background trend (linear + quadratic), in BJD,
    # anchored at the mean RV time across all instruments to reduce the
    # correlation between the trend terms and the per-instrument offsets.
    X_RVs_Ref = np.mean(X_RVs)
    print("RV instruments found: " + ", ".join("%s (n=%d)" % (i, len(RVDict['x_rv_' + i])) for i in RVInstruments))

########################################################################
########################################################################

LooFilePath = os.path.join(ResultDirectory, 'LOO_{}.csv'.format(RunName))
AllLooRows = []      # PSIS-LOO rows of every model fitted so far
PdfFigures = []      # figures for the PDF, in page order


def SampleAndSummarise(model, MapSolution, ModelName, TraceVarNames, SummaryOnlyVarNames, ReferenceLooText=""):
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
        One of ModelOrder: Single, Accel, Binary, BinaryRV, AccelBinary or AccelBinaryRV.
    TraceVarNames : list of str
        Variables in the trace plot, samples csv, corner plot and summary.
    SummaryOnlyVarNames : list of str
        Further (derived) variables in the summary table only.
    ReferenceLooText : str, optional
        Another model's LOO lines, shown above this model's in the
        summary-table title (the Single model's, for every other model).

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
    LooPointwise = []
    for ObservedName in InferenceData.log_likelihood.data_vars:
        Loo = az.loo(InferenceData, var_name=ObservedName, pointwise=True)
        # arviz renamed loo -> elpd_loo and loo_se -> se in later versions
        LooPointwise.append(np.asarray(Loo["loo_i"]).ravel())
        LooRows.append(dict(Model=ModelName, Term=ObservedName,
                            elpd_loo=float(Loo["elpd_loo"] if "elpd_loo" in Loo else Loo["loo"]),
                            elpd_loo_se=float(Loo["se"] if "se" in Loo else Loo["loo_se"]),
                            p_loo=float(Loo["p_loo"]),
                            n_points=len(LooPointwise[-1]),
                            n_pareto_k_above_0p7=int(np.sum(np.asarray(Loo["pareto_k"]) > 0.7)),
                            elpd_loo_pointwise=" ".join("{:.6f}".format(Value) for Value in LooPointwise[-1])))
    if len(LooRows) > 1:
        # elpd_loo is a sum over points, so the joint value is the sum of the terms;
        # its standard error is computed the way arviz does, from all points together
        AllPointwise = np.concatenate(LooPointwise)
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
            LooRows.append(dict(Model=ModelName, Term=ObservedName + "_per_transit",
                                elpd_loo=float(TransitLoo["elpd_loo"] if "elpd_loo" in TransitLoo else TransitLoo["loo"]),
                                elpd_loo_se=float(TransitLoo["se"] if "se" in TransitLoo else TransitLoo["loo_se"]),
                                p_loo=float(TransitLoo["p_loo"]),
                                n_points=LogLikelihoodPerTransit.sizes["transit"],
                                n_pareto_k_above_0p7=int(np.sum(np.asarray(TransitLoo["pareto_k"]) > 0.7)),
                                elpd_loo_pointwise=" ".join("{:.6f}".format(Value) for Value in np.asarray(TransitLoo["loo_i"]).ravel())))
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
                        stat_funcs={"median": np.median}, round_to="none")
    df.reset_index(inplace=True)
    df = df.rename(columns={'index': 'Parameter'})
    df.to_csv(os.path.join(ResultDirectory, 'ChainSummary_{}_{}.csv'.format(ModelName, RunName)), index=False)

    # The summary DataFrame as a table figure, for the PDF
    TracesSummary, ax = plt.subplots(figsize=(12,10))
    ax.axis('tight')
    ax.axis('off')
    # Small font and a lower axes top: the title holds up to seven lines for BinaryRV
    TracesSummary.subplots_adjust(top=0.85)
    ax.set_title('{} model: summary from {} chains\n{}{}'.format(ModelName, trace.nchains, ReferenceLooText + "\n" if ReferenceLooText else "", LooText),
                 fontsize=9)
    the_table = ax.table(cellText=df.applymap(lambda Value: "{:.4g}".format(Value) if isinstance(Value, float) else Value).values,
                         colLabels=df.columns, loc='center')
    the_table.auto_set_font_size(False)

    return trace, LooText, TracesSummary, TraceFigure


# ----------------------------------------------------------------------
# The models, in ModelsToRun order. Each is the single-star astrometry plus
# any of its parts: the acceleration (models named Accel...), the
# photocentre orbit (...Binary...) and the joint RV model (...RV). Single
# runs first; its MAP solution starts the shared astrometric parameters of
# every other model, and the Accel MAP, when Accel is fitted, starts the
# acceleration of the AccelBinary models.
#
# The likelihood is a zero-mean Normal on the residuals, equivalent to a
# Normal on w but letting the jitter enter the width directly.
# exp(logAstroJitter) is an excess AL scatter in mas, added in quadrature
# to w_err. The astrometry likelihood is named SSAstrometryObs (Single),
# AccelAstrometryObs (Accel) or BSAstrometryObs (every model with an orbit),
# as before. The proper-motion track (with the acceleration, without the
# orbit) is stored under the suffix SS, or Accel for the Accel models:
# w_<suffix>Model, RA_model_<suffix>, Dec_model_<suffix>, RA_data_<suffix>,
# Dec_data_<suffix>; the orbit under w_orb, w_BSModel, RA_model_BS, ...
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
    TrackSuffix = 'Accel' if HasAccel else 'SS'
    ObservedName = 'BSAstrometryObs' if HasOrbit else ('AccelAstrometryObs' if HasAccel else 'SSAstrometryObs')
    # Single starts from the default values, every other model from Single's MAP
    Start = MapSolutions.get('Single', {})
    print(f"{'='*29}\nModel {ModelName}\n{'='*29}")

    with pm.Model() as Model:

        if HasOrbit:
            # Stellar mass (Msun) from the config, as in pyexofits. Its prior is
            # all it has: it only enters the companion masses (m2_astro, m2_spec).
            BoundedNormal = pm.Bound(pm.Normal, lower=0, upper=1.5)
            m_star = BoundedNormal("m_star", mu=M_star[0], sd=M_star[1], testval=M_star[0])

        Parallax = pm.Uniform("Parallax", lower=1e-3, upper=1000, testval=Start.get('Parallax', 10.0)) # mas

        # Stellar proper motion
        PMRA = pm.Normal("PMRA", mu=0.0, sd=500.0, testval=Start.get('PMRA', 0.0)) # ra*cos(dec), mas/yr
        PMDec = pm.Normal("PMDec", mu=0.0, sd=500.0, testval=Start.get('PMDec', 0.0))

        # Stellar position offset
        dRA = pm.Normal("dRA", mu=0.0, sd=10.0, testval=Start.get('dRA', 0.0)) # ra*cos(dec), mas
        dDec = pm.Normal("dDec", mu=0.0, sd=10.0, testval=Start.get('dDec', 0.0))

        logAstroJitter = pm.Normal("logAstroJitter", mu=0.0, sigma=1.0, testval=Start.get('logAstroJitter', 0.0))
        AstrometricVars = [Parallax, PMRA, PMDec, dRA, dDec, logAstroJitter]

        # Proper-motion track: the single-star model along scan, and on the
        # sky (parallax deliberately left out) for plotting
        w_Track = SingleStarAstrometry(AstroDataset, AstroDataset['dt'].values, dRA, dDec, PMRA, PMDec, Parallax, RadialVelocityKms)
        PMTime = AstroDataset['dt'].values - PerspectiveRate(Parallax, RadialVelocityKms) * AstroDataset['dt'].values**2
        RA_Track = dRA + PMRA * PMTime
        Dec_Track = dDec + PMDec * PMTime

        if HasAccel:
            # Constant proper-motion acceleration, mas/yr^2: AccRA = d(PMRA)/dt,
            # AccDec = d(PMDec)/dt, as in Gaia's 7-parameter solutions. A
            # companion with a period much longer than the observing baseline
            # shows up as this curvature rather than as a closed orbit. The
            # position gains 1/2 (AccRA, AccDec) dt^2, with dt in years from
            # J2017.5; this is separate from the perspective acceleration,
            # which is fixed by st_radv and already in SingleStarAstrometry.
            # Priors from the config's [Acceleration] section, else Normal(0,
            # AccelerationPriorSd); started from the Accel MAP when Accel has
            # been fitted, else from the least-squares acceleration.
            AccelStart = MapSolutions.get('Accel', {'AccRA': LeastSquaresAccRA, 'AccDec': LeastSquaresAccDec})
            AccRA = ConfigPrior('AccRA', GuessTestval=float(AccelStart['AccRA']), Section='Acceleration')
            if AccRA is None:
                AccRA = pm.Normal("AccRA", mu=0.0, sd=AccelerationPriorSd, testval=float(AccelStart['AccRA']))
            AccDec = ConfigPrior('AccDec', GuessTestval=float(AccelStart['AccDec']), Section='Acceleration')
            if AccDec is None:
                AccDec = pm.Normal("AccDec", mu=0.0, sd=AccelerationPriorSd, testval=float(AccelStart['AccDec']))
            AstrometricVars += [AccRA, AccDec]
            # Projected onto the scan direction (East with sin(Theta), North with cos(Theta))
            w_Track = w_Track + (AccRA * np.sin(Theta) + AccDec * np.cos(Theta)) * HalfDtSquared
            RA_Track = RA_Track + AccRA * HalfDtSquared
            Dec_Track = Dec_Track + AccDec * HalfDtSquared

        w_Track = pm.Deterministic("w_{}Model".format(TrackSuffix), w_Track)
        Residuals = AstroDataset['w'].values - w_Track

        #### Things needed for plotting ####
        # The observations reconstructed onto the track by projecting each AL
        # residual back along its own scan direction. Only the AL component
        # is measured, so these points are a visualization, not 2D positions.
        RA_Track = pm.Deterministic("RA_model_" + TrackSuffix, RA_Track)
        Dec_Track = pm.Deterministic("Dec_model_" + TrackSuffix, Dec_Track)
        pm.Deterministic("RA_data_" + TrackSuffix, RA_Track + Residuals * np.sin(Theta))
        pm.Deterministic("Dec_data_" + TrackSuffix, Dec_Track + Residuals * np.cos(Theta))

        if HasOrbit:
            # ------------------------------------------------------------------
            # Photocentre orbit. Priors: each parameter given in the [Planet]
            # section of the config (NASA Exoplanet Archive labels and units,
            # see ConfigPrior) is sampled in those units; any parameter not
            # given keeps the broad default prior. The model's own variables
            # (logperiod_years, loga0, cosi, ecs, Omega, phase) then follow from
            # them. The priors are the same with or without GuessOrbit;
            # GuessOrbit only sets the starting values, from the orbit-grid
            # guess converted to each parameter's units (ConfigPrior and
            # PriorStartValue move a guess outside a prior's support just
            # inside it). The AccelBinary models use their own grid guess and,
            # by default, a period prior that stops at
            # AccelBinaryMaxPeriodBaselines baselines.
            # ------------------------------------------------------------------
            if GuessOrbit:
                OrbitGuess = OrbitGuesses[HasAccel][0]
                GuessPeriodDays = OrbitGuess['P_days']
                GuessPhotocentreSemiMajorAxisMas = OrbitGuess['a0']
                GuessCosInclination = OrbitGuess['cosi']
                GuessEccentricity = OrbitGuess['e']
                # The grid returns the sampled omega and Omega; the config's
                # pl_orblper and pl_orblan are the reported omega_deg and
                # Omega_deg, 180 deg from them
                GuessSampledOmega = OrbitGuess['omega']
                GuessSampledBigOmega = OrbitGuess['Omega']
                GuessPhase = OrbitGuess['phase']    # rad
            else:
                GuessPeriodDays = GuessPhotocentreSemiMajorAxisMas = GuessCosInclination = None
                GuessEccentricity = GuessSampledOmega = GuessSampledBigOmega = GuessPhase = None

            # Period (days)
            period_days = ConfigPrior('pl_orbper', Lower=0, GuessTestval=GuessPeriodDays)
            if period_days is None:
                MaxPeriodDays = AccelBinaryMaxPeriodBaselines * BaselineDays if HasAccel else 1e4
                LogPeriodRangeYears = (np.log(10.0/365.25), np.log(MaxPeriodDays/365.25))
                if HasAccel:
                    print("Default period prior for {}: 10 - {:.0f} d".format(ModelName, MaxPeriodDays))
                logperiod_years = pm.Uniform('logperiod_years', lower=LogPeriodRangeYears[0], upper=LogPeriodRangeYears[1],
                                             testval=PriorStartValue(None if GuessPeriodDays is None else np.log(GuessPeriodDays/365.25),
                                                                     *LogPeriodRangeYears, np.log(min(1e3, 0.5 * MaxPeriodDays)/365.25), 'logperiod_years')) # years
            else:
                logperiod_years = pm.Deterministic('logperiod_years', tt.log(period_days / 365.25))

            # Photocentre semi-major axis a0 (mas); not an archive label. With a
            # config prior a0_mas is that prior until it is redefined below as
            # the Deterministic exp(loga0), the same value under the name a0_mas.
            a0_mas = ConfigPrior('pl_orba0', Lower=0, GuessTestval=GuessPhotocentreSemiMajorAxisMas)
            if a0_mas is None:
                LogPhotocentreRangeMas = (np.log(1e-5), np.log(1000.0))
                loga0 = pm.Uniform('loga0', lower=LogPhotocentreRangeMas[0], upper=LogPhotocentreRangeMas[1],
                                   testval=PriorStartValue(None if GuessPhotocentreSemiMajorAxisMas is None else np.log(GuessPhotocentreSemiMajorAxisMas),
                                                           *LogPhotocentreRangeMas, np.log(1e2), 'loga0')) # mas
            else:
                loga0 = pm.Deterministic('loga0', tt.log(a0_mas))

            # Inclination (deg)
            incl_deg = ConfigPrior('pl_orbincl', Lower=0, Upper=180,
                                   GuessTestval=None if GuessCosInclination is None else np.degrees(np.arccos(GuessCosInclination)))
            if incl_deg is None:
                cosi = pm.Uniform('cosi', lower=-1., upper=1., testval=PriorStartValue(GuessCosInclination, -1.0, 1.0, 0.0, 'cos i'))
            else:
                cosi = pm.Deterministic('cosi', tt.cos(incl_deg * np.pi / 180.0))

            # Eccentricity e and argument of periastron (small omega, deg). pl_orblper is the
            # photocentre's omega, i.e. the reported omega_deg; the sampled
            # omega is 180 deg from it (see the sign note at the RV model).
            if (TargetConfig.get('Planet', 'pl_orbeccen_priortype', fallback='').strip() == 'Uniform'
                    and float(TargetConfig['Planet']['pl_orbeccen_2']) > MaxEccentricity):
                sys.exit("pl_orbeccen_2 must be <= MaxEccentricity = {}".format(MaxEccentricity))
            e = ConfigPrior('pl_orbeccen', Lower=0, Upper=MaxEccentricity, GuessTestval=GuessEccentricity)
            omega_deg = ConfigPrior('pl_orblper', IsAngleDeg=True,
                                    GuessTestval=None if GuessSampledOmega is None else np.degrees(GuessSampledOmega) + 180.0)
            if (e is None) and (omega_deg is None):
                # sqrt(e/MaxEccentricity)*cos(omega), sqrt(e/MaxEccentricity)*sin(omega).
                # A circular guess is nudged to |ecs| = 0.05 so the sampler does
                # not start at the disk centre, where omega is undefined, and a
                # guess at or above MaxEccentricity is pulled inside the disk.
                if GuessEccentricity is None:
                    ecs = pmx.UnitDisk("ecs", testval=np.array([0.5, 0.5]))
                else:
                    GuessEcsRadius = min(np.sqrt(GuessEccentricity / MaxEccentricity), 0.99) if GuessEccentricity > 0 else 0.05
                    ecs = pmx.UnitDisk("ecs", testval=np.array(
                        [GuessEcsRadius * np.cos(GuessSampledOmega), GuessEcsRadius * np.sin(GuessSampledOmega)]))
            else:
                # Defaults for the one not given match the unit disk: uniform e and omega
                if e is None:
                    e = pm.Uniform('pl_orbeccen', lower=0., upper=MaxEccentricity,
                                   testval=PriorStartValue(GuessEccentricity, 0.0, MaxEccentricity, 0.5, 'pl_orbeccen'))
                if omega_deg is None:
                    omega_sampled = pmx.Angle("omega_sampled", testval=GuessSampledOmega if GuessSampledOmega is not None else 45*np.pi/180)
                else:
                    omega_sampled = omega_deg * np.pi / 180.0 - np.pi
                ecs = pm.Deterministic("ecs", tt.sqrt(e / MaxEccentricity) * tt.stack([tt.cos(omega_sampled), tt.sin(omega_sampled)]))

            # Longitude of the ascending node (big Omega, deg); not an archive label. As for
            # omega, pl_orblan is the reported Omega_deg, 180 deg from the sampled Omega.
            Omega_deg = ConfigPrior('pl_orblan', IsAngleDeg=True,
                                    GuessTestval=None if GuessSampledBigOmega is None else np.degrees(GuessSampledBigOmega) + 180.0)
            if Omega_deg is None:
                Omega = pmx.Angle("Omega", testval=GuessSampledBigOmega if GuessSampledBigOmega is not None else 60*np.pi/180)
            else:
                Omega = pm.Deterministic("Omega", Omega_deg * np.pi / 180.0 - np.pi)

            # Periastron timing: either the time of periastron (BJD_TDB) or the
            # phase (deg), not both. tperi = period_years * phase / (2 pi), in
            # years since J2017.5, so phase is 360 deg times the fraction of a
            # period from J2017.5 to periastron.
            tperi_bjd = ConfigPrior('pl_orbtper',
                                    GuessTestval=None if GuessPhase is None else JD_REF_DR4 + GuessPhase / (2.0 * np.pi) * GuessPeriodDays)
            phase_deg = ConfigPrior('pl_orbphase', IsAngleDeg=True, GuessTestval=None if GuessPhase is None else np.degrees(GuessPhase))
            if (tperi_bjd is not None) and (phase_deg is not None):
                sys.exit("Give a prior on pl_orbtper or pl_orbphase, not both")
            if tperi_bjd is not None:
                phase = pm.Deterministic("phase", 2.0 * np.pi * ((tperi_bjd - JD_REF_DR4) / 365.25) / tt.exp(logperiod_years))
            elif phase_deg is not None:
                phase = pm.Deterministic("phase", phase_deg * np.pi / 180.0)
            else:
                phase = pmx.Angle("phase", testval=GuessPhase if GuessPhase is not None else 60*np.pi/180)

            # Derived Campbell elements. ecc = MaxEccentricity * |ecs|^2 and
            # omega = atan2(ecs_y, ecs_x); sampling in the unit disk avoids the
            # e-omega degeneracy at low e. tperi is in years since J2017.5, on
            # the same axis as dt.
            period_years = pm.Deterministic('period_years', tt.exp(logperiod_years))
            period = pm.Deterministic('period', period_years * 365.25)
            a0_mas = pm.Deterministic("a0_mas", tt.exp(loga0))     # mas
            a0_au = pm.Deterministic("a0_au", a0_mas / Parallax)   # AU

            incl = pm.Deterministic('incl', tt.arccos(cosi))
            pm.Deterministic("incl_deg", incl * 180.0 / np.pi)

            ecc = pm.Deterministic("ecc", MaxEccentricity * tt.sum(ecs ** 2))
            omega = pm.Deterministic("omega", tt.arctan2(ecs[1], ecs[0]))
            pm.Deterministic("omega_deg", ((omega + np.pi) * 180.0 / np.pi) % 360.0) # Argument of periastron
            pm.Deterministic("Omega_deg", ((Omega + np.pi) * 180.0 / np.pi) % 360.0) # Longitude of Ascending Node
            tperi = pm.Deterministic("tperi", period_years * phase / (2.0 * np.pi))  # yr, J2017.5

            # Astrometric companion mass, from the photocentre amplitude, solved
            # by fixed-point iteration as in ConvertMassFunction_to_Masses.py:
            #     m2 <- a0_au * (m_star + m2)^(2/3) / (G Msun / (4 pi^2) * P^2)^(1/3)
            # with a0 in au, masses in Msun and P in years. Assumes a dark
            # companion (photocentre = primary). In Msun and Mjup.
            KeplerPeriodTerm = (ac.G * u.Msun * u.yr**2 / (4.0 * np.pi**2 * u.au**3)).decompose().value * period_years**2
            CompanionMassAstrometric = a0_au * m_star**(2.0/3.0) / KeplerPeriodTerm**(1.0/3.0)
            for _ in range(CompanionMassIterations):
                CompanionMassAstrometric = a0_au * (m_star + CompanionMassAstrometric)**(2.0/3.0) / KeplerPeriodTerm**(1.0/3.0)
            m2_astro = pm.Deterministic("m2_astro", CompanionMassAstrometric)
            pm.Deterministic("m2_astro_mjup", m2_astro * u.Msun.to(u.Mjup))

            # Thiele-Innes constants in mas, tracked for comparison with
            # catalogue-style (A, B, F, G) solutions. They are invariant under
            # the joint (omega, Omega) + 180 deg flip described in the module
            # docstring, so they are well defined even where those two angles
            # are not.
            cw, sw = tt.cos(omega), tt.sin(omega)
            cO, sO = tt.cos(Omega), tt.sin(Omega)
            pm.Deterministic("A_TI", a0_mas * (cw * cO - sw * sO * cosi))
            pm.Deterministic("B_TI", a0_mas * (cw * sO + sw * cO * cosi))
            pm.Deterministic("F_TI", -a0_mas * (sw * cO + cw * sO * cosi))
            pm.Deterministic("G_TI", -a0_mas * (sw * sO - cw * cO * cosi))

            # Define the orbit. a = -a0_mas: exoplanet places the companion at
            # minus the semi-major axis. Working in mas means no stellar mass or
            # distance enters -- AL astrometry constrains only the angular orbit.
            orbit = xo.orbits.KeplerianOrbit(period=period_years, a=-a0_mas,
                                             t_periastron=tperi,
                                             incl=incl, Omega=Omega,
                                             ecc=ecc, omega=omega, )

            # exoplanet's reference (conjunction) time, converted to BJD. Not
            # used anywhere downstream or included in the summary.
            pm.Deterministic("t0", orbit.t0*365.25 + JD_REF_DR4)

            x_orb, y_orb, _ = orbit.get_planet_position(AstroDataset['dt'].values)
            # x = North (Dec offset)
            # y = East (RA offset)

            # Project onto the scan direction, matching SingleStarAstrometry:
            # East (y) with sin(Theta), North (x) with cos(Theta).
            w_orb = pm.Deterministic("w_orb", y_orb * tt.sin(Theta) + x_orb * tt.cos(Theta))
            w_BSModel = pm.Deterministic("w_BSModel", w_Track + w_orb)
            Residuals = AstroDataset['w'].values - w_BSModel

            #### Things needed for plotting (binary) ####
            RA_model_BS = pm.Deterministic("RA_model_BS", RA_Track + y_orb)
            Dec_model_BS = pm.Deterministic("Dec_model_BS", Dec_Track + x_orb)
            pm.Deterministic("RA_data_BS", RA_model_BS + Residuals * tt.sin(Theta))
            pm.Deterministic("Dec_data_BS", Dec_model_BS + Residuals * tt.cos(Theta))

            # One full orbit sampled uniformly in time from tperi, for drawing
            # the relative orbit on the sky plot.
            PhaseGrid = np.linspace(0.0, 2.0 * np.pi, 300)
            t_orbit_grid = tperi + PhaseGrid * period_years / (2.0 * np.pi)
            x_orb_grid, y_orb_grid, _ = orbit.get_planet_position(t_orbit_grid)
            pm.Deterministic("RA_orbit_grid", y_orb_grid)
            pm.Deterministic("Dec_orbit_grid", x_orb_grid)

        if HasRV:
            ############################################
            # Joint RV fit: shares (Period, tperi, ecc, omega) with the
            # astrometric orbit above. get_true_anomaly only depends on
            # those four (not on 'a'), so it's safe to reuse `orbit` here
            # even though its 'a' was set to -a0 for the astrometric fit
            # -- only its angular elements are used here.
            if DeriveKfromA0:
                # Self-consistent amplitude: K is not free but follows from
                # the astrometric orbit,
                #     K = 2 pi a0 sin(i) / (P sqrt(1 - e^2)).
                # This assumes the photocentre traces the primary's orbit
                # (a0 = a1, beta = 0). Run with DeriveKfromA0 = False
                # first to confirm the two amplitudes agree before
                # imposing it.
                K_RV = pm.Deterministic("K_RV",
                    2.0 * np.pi * a0_au * tt.sin(incl)
                    / (period_years * tt.sqrt(1.0 - ecc ** 2))
                    * AuPerYearInMetresPerSecond)
            else:
                # K_RV is its own free parameter, not derived from a0.
                logK_RV = pm.Uniform("logK_RV", lower=np.log(1e-2), upper=np.log(1e6),
                    testval=np.log(500.0))  # m/s
                K_RV = pm.Deterministic("K_RV", tt.exp(logK_RV))

            pm.Deterministic("K0", tt.reshape(K_RV, (1,)))

            # Spectroscopic companion mass from the mass function, solved by
            # fixed-point iteration as in ConvertMassFunction_to_Masses.py:
            #     m2 <- [f (m_star + m2)^2 / sin^3(i)]^(1/3)
            # In Msun and Mjup. With DeriveKfromA0 = True, K follows from a0,
            # so this equals m2_astro.
            # f = P K^3 (1 - e^2)^1.5 / (2 pi G), with P in days and K in m/s, in Msun
            MassFunction = (u.day * (u.m / u.s)**3 / (2.0 * np.pi * ac.G)).to_value(u.Msun) * period * K_RV**3 * (1.0 - ecc**2)**1.5
            SinInclinationCubed = tt.sin(incl)**3
            CompanionMassSpectroscopic = (MassFunction * m_star**2 / SinInclinationCubed)**(1.0/3.0)
            for _ in range(CompanionMassIterations):
                CompanionMassSpectroscopic = (MassFunction * (m_star + CompanionMassSpectroscopic)**2 / SinInclinationCubed)**(1.0/3.0)
            m2_spec = pm.Deterministic("m2_spec", CompanionMassSpectroscopic)
            pm.Deterministic("m2_spec_mjup", m2_spec * u.Msun.to(u.Mjup))
            pm.Deterministic("m2sini_mjup", m2_spec * tt.sin(incl) * u.Msun.to(u.Mjup))

            # Shared systemic RV trend: linear + quadratic in years, relative to
            # X_RVs_Ref (mean RV time, in BJD), in m/s/year and m/s/year^2;
            # rvtrenddegree from the config: 0 = no trend term, 1 = linear, 2 = linear + quadratic
            if RVTrendDegree == 1: RVTrend = pm.Normal("RVTrend", mu=0.0, sd=100.0, shape=1, testval=0.0)
            elif RVTrendDegree == 2: RVTrend = pm.Normal("RVTrend", mu=0.0, sd=100.0, shape=2, testval=np.array([0.0, 0.0]))

            # Per instrument parameters
            # One systemic offset and one jitter per instrument. Each
            # offset prior is centred on that instrument's median RV;
            # the jitter is HalfNormal with a 50 m/s scale.
            RVOffset = pm.Normal(
                "RVOffset",
                mu=np.array([np.median(Y_RVs[InstID == i]) for i in range(len(RVInstruments))]),
                sigma=2500.,
                shape=len(RVInstruments),
            )
            RVJitter = pm.HalfNormal("RVJitter", sigma=50, shape=len(RVInstruments))

            # Scatter each instrument's offset and total variance onto the
            # measurements via InstID. RVDiag is a variance -- formal error
            # squared plus that instrument's jitter squared.
            RVMean = tt.zeros(len(X_RVs))
            RVDiag = tt.zeros(len(X_RVs))
            for i in range(len(RVInstruments)):
                RVMean += RVOffset[i] * (InstID == i)
                RVDiag += (Yerr_RVs ** 2 + RVJitter[i] ** 2) * (InstID == i)
            pm.Deterministic("RVMean", RVMean)
            pm.Deterministic("RVDiag", RVDiag)
            OffsetSubtracted = Y_RVs - RVMean

            t_ref = (X_RVs_Ref- JD_REF_DR4)/365.25

            # And a function for computing the full RV model
            def get_rv_model(t, name=''):
                ''' time t is expected in the same units as that passed for the orbit '''

                # Sign convention -- read before interpreting omega/Omega.
                # With a = -a0_mas, exoplanet sets a_planet = +a0 and
                # a_star = 0, so get_planet_position returns the photocentre
                # and get_radial_velocity(K) = +K[cos(f+w) + e cos w] is the
                # velocity of that same body. The minus sign below therefore
                # puts the sampled (omega, Omega) 180 deg from the
                # photocentre's -- not at the companion's elements, which
                # would be (omega + 180 deg, Omega), but at the mirror
                # solution that traces the same path on the sky with the
                # line-of-sight motion reversed. That is deliberate: it is
                # the parameterisation the MAP converges from reliably, and
                # the joint flip leaves the Thiele-Innes constants and every
                # other parameter exactly unchanged. omega_deg and Omega_deg
                # add the 180 deg back, so the reported angles are the
                # photocentre's.
                vrad = - orbit.get_radial_velocity(t, K=K_RV)
                pm.Deterministic("vrad" + name, vrad)

                if RVTrendDegree == 0: bkg = pm.Deterministic("bkg" + name, tt.zeros(len(t)))
                elif RVTrendDegree == 1: bkg = pm.Deterministic("bkg" + name, RVTrend[0]*(t-t_ref))
                else: bkg = pm.Deterministic("bkg" + name, RVTrend[0]*(t-t_ref)  + RVTrend[1]*((t-t_ref)**2))

                return pm.Deterministic("rv_model" + name, vrad + bkg)

            # Define the RVs at the observed times
            rv_model = get_rv_model((X_RVs - JD_REF_DR4)/365.25)

            # Also define the model on a fine grid as computed above (for plotting)
            get_rv_model((t_rv - JD_REF_DR4)/365.25, name="_pred")

            # RV likelihood on the offset-subtracted velocities, with each
            # point's width including its instrument's jitter.
            pm.Normal("rv_obs", mu=rv_model, sd=tt.sqrt(RVDiag), observed=OffsetSubtracted)

        pm.Normal(ObservedName,
            mu=0,
            sd=tt.sqrt(tt.exp(logAstroJitter)**2 + AstroDataset['w_err'].values**2),
            observed=Residuals)

        # Double check that everything looks good - we shouldn't see any NaNs!
        print(Model.check_test_point())
        print(f"{'='*25}\nStarting MAP optimization\n{'='*25}")
        if not HasOrbit:
            MapSolution = pmx.optimize(Model.test_point)
        else:
            # Two-stage MAP: move only the astrometric parameters (and the
            # acceleration) with the orbit held at its starting values, then
            # release everything. Far more robust than optimizing the full set
            # from the grid-search start in one go.
            # Joint fits: (omega, Omega) + 180 deg leaves the astrometry unchanged and
            # only flips the sign of the RVs, and the MAP cannot cross between the two.
            # So also start from the flipped copy (negating the free value of an Angle
            # or of ecs adds pi) and keep the better MAP. Skipped if omega or Omega
            # has a config prior.
            StartPoints = [Model.test_point]
            FlipNames = [Name for Name in ("omega_sampled" if "omega_sampled" in Model.named_vars else "ecs", "Omega")
                         if hasattr(Model.named_vars[Name], "transformed")]
            if HasRV and len(FlipNames) == 2:
                FreeNames = [Model.named_vars[Name].transformed.name for Name in FlipNames]
                StartPoints.append({**Model.test_point, **{Name: -Model.test_point[Name] for Name in FreeNames}})
            MapCandidates = [pmx.optimize(pmx.optimize(StartPoint, vars=AstrometricVars)) for StartPoint in StartPoints]
            print("MAP log-probability from each start (grid, flipped):", [float(Model.logp(Solution)) for Solution in MapCandidates])
            MapSolution = max(MapCandidates, key=Model.logp)
        print(f"{'='*25}\nFinished MAP optimization\n{'='*25}")

    print("Finished {} MAP".format(ModelName))
    print(Model.logp(MapSolution))
    for k, v in sorted(MapSolution.items()):
        if not k.endswith("__") and np.ndim(v) == 0:
            print("  %-14s % .6g" % (k, float(v)))
    MapSolutions[ModelName] = MapSolution

    # Variables in the trace plot, samples csv and corner plot, and the
    # derived ones reported in the summary table only. Built to match the
    # model actually fit -- pm.summary raises on a variable that is not in
    # the trace.
    TraceVarNames = SingleVarNames + (['AccRA', 'AccDec'] if HasAccel else [])
    SummaryOnlyVarNames = []
    if HasOrbit:
        TraceVarNames += ["logperiod_years", "loga0", "tperi", "ecc", "phase", "omega_deg", "Omega_deg", "cosi"]
        SummaryOnlyVarNames += ["period", "period_years", "a0_mas", "a0_au", "incl_deg",
                                "A_TI", "B_TI", "F_TI", "G_TI",
                                # Companion masses: in the summary table only, not the trace or corner plots
                                "m_star", "m2_astro", "m2_astro_mjup"]
        # The orbit-grid initialization comes first in the model's pages of the PDF (once per grid search)
        if GuessOrbit and all(Figure is not OrbitGuesses[HasAccel][1] for Figure in PdfFigures):
            PdfFigures.append(OrbitGuesses[HasAccel][1])
    if HasRV:
        TraceVarNames += ["K_RV"] + (["RVTrend"] if RVTrendDegree > 0 else []) + ["RVOffset", "RVJitter"]
        SummaryOnlyVarNames += ["m2_spec", "m2_spec_mjup", "m2sini_mjup"]

    Trace, LooText, SummaryFigure, TraceFigure = SampleAndSummarise(
        Model, MapSolution, ModelName, TraceVarNames, SummaryOnlyVarNames, LooTexts['Single'] if ModelName != 'Single' else "")
    LooTexts[ModelName] = LooText

    # Figures: MCMC along-scan and sky plots, summary table, trace plot; the
    # AL plots of the models with an orbit show the orbit signal on its own (OrbitKey)
    SkyTitle = ("Single Star MCMC Fit for {}\n{}".format(StarName, LooText) if ModelName == 'Single'
                else "{} MCMC Fit for {}\n{}\n{}".format(ModelName, StarName, LooTexts['Single'], LooText))
    PdfFigures += [
        PlotAstroAL(AstroDataset, soln=None, trace=Trace, outdir=ResultDirectory, label=ModelLabels[ModelName],
                    ModelKey='w_BSModel' if HasOrbit else 'w_{}Model'.format(TrackSuffix), OrbitKey='w_orb' if HasOrbit else None,
                    Title="{} MCMC\n{}".format(ModelLabels[ModelName], LooText)),
        PlotAstroSky(AstroDataset, soln=None, trace=Trace, outdir=ResultDirectory, label=StarName,
                     ModelSuffix=TrackSuffix, ModelLabel=ModelLabels['Accel' if HasAccel else 'Single'], Title=SkyTitle),
        SummaryFigure, TraceFigure]

    if HasRV:
        PdfFigures.append(PlotRVCurve(RVDict=RVDict, RV_GP=False,
                                      trace=Trace, MakePlots=False, Title='MCMC\n' + LooText, NPlanets=1))
        # One phase-folded page per planet
        PdfFigures += list(PlotPhaseFoldedRV_MCMC(RVDict=RVDict, RV_GP=False,
                                                  trace=Trace, MakePlots=False, NPlanets=1))

########################################################################
########################################################################
# ----------------------------------------------------------------------
# One multi-page PDF with every model's pages, in the order fitted:
# for each model the MCMC along-scan and sky plots, the summary table and
# the trace plot; the pages of the models with an orbit start with their
# orbit-grid initialization (once per grid search) and, for the RV models,
# end with the RV posterior and phase-folded RVs. The MAP solutions only start the sampler and are not
# plotted.
# ----------------------------------------------------------------------
pp = PdfPages(os.path.join(ResultDirectory, 'Plots_{}.pdf'.format(RunName)))
for Figure in PdfFigures:
    pp.savefig(Figure)
pp.close()
print(f"{'='*9}\nAll Done!\n{'='*9}")
