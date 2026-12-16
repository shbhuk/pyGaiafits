"""
Settings and helpers shared by the batch scripts. Settings that change from
run to run (star list, analysis, SimJobs) are in Runs/<RunName>.ini; the
ones here are the same for every run.

Workflow (in Code/BatchRuns, see README.md):
    python PrepareRun.py <RunName> [--write]    configs and star list
    python SubmitRun.py <RunName>               one SLURM job per star (BatchFit.sh)
    python CompileRun.py <RunName> [--pdfs]     status, master csv and PDFs

Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 15
"""

import os, re, sys
import configparser

# Config.py (DataParentDirectory) is in Code/, one level up from BatchRuns/
pwd = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(pwd))
from Config import DataParentDirectory

RunsDirectory = os.path.join(pwd, 'Runs')
# pyGaiafits/Results/<RunName>/: star list, preparation table, master csv, PDFs
ResultsParentDirectory = os.path.join(os.path.dirname(os.path.dirname(pwd)), 'Results')
XoAstrometryPath = os.path.join(os.path.dirname(pwd), 'xo_Astrometry.py')

# ---------------------------------------------------------------- inputs for new configs
MasterCsvPath = '/home/skanodia/resgroupdir/GEMS_GaiaDR4/Data/gems_gaiadr4_20261204_55pc.csv'
StellarMassColumn = 'st_mass_Mann2019'          # Msun
RadialVelocityColumn = 'radial_velocity'        # km/s, written as st_radv for the perspective acceleration
FractionalStellarMassError = 0.05
# Bhumi .h5 files, gaia_dr4_<source_id>.h5; new configs point here, and a
# job downloads a star's file here when it is missing
H5Directory = '/home/skanodia/resgroupdir/GaiaDR4/BhumiH5'

# Written into new configs when the master csv has no value, labelled FILLER
# in the config and in the preparation table. With a filler mass the
# companion masses of the fit are not meaningful. st_radv = 0 leaves out the
# perspective acceleration.
FillerStellarMass = 1.000      # Msun
FillerStellarMassError = 0.001 # Msun
FillerRadialVelocity = 0.000   # km/s

# RV bank (RVBank in a run's .ini): instruments with fewer RVs than this are
# dropped (one RV only sets its own offset); [RV] rvtrenddegree written
# (0 = per-instrument offsets only, 1 = linear, 2 = linear + quadratic);
# stars that get no RVs, with the reason
MinimumRVsPerInstrument = 2
RVTrendDegree = 0
ExcludedFromRVFits = {'2603090003484152064': 'GJ 876: several known planets; the model fits one orbit'}

# Result-folder prefix -> last model fitted, whose ChainSummary marks a finished star
FinalModelOfPrefix = {'SS_': 'Single', 'SSAccel_': 'Accel', 'NSS_': 'Binary', 'NSS_wRV_': 'BinaryRV'}


def ReadRun(RunName):
    """
    The settings of Runs/<RunName>.ini, the run's source_ids (the last run of
    digits on each line of its StarIdFile, text after # ignored, repeats kept
    once) and its output paths in Results/<RunName>/.

    Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 15
    """
    RunFile = os.path.join(RunsDirectory, RunName + '.ini')
    if not os.path.isfile(RunFile):
        sys.exit("No run file {}".format(RunFile))
    RunConfig = configparser.ConfigParser(inline_comment_prefixes='#')
    RunConfig.optionxform = str          # keep the case of the keys
    RunConfig.read(RunFile)
    Run = dict(RunConfig['Run'])
    Run['RunName'] = RunName
    Run['SimJobs'] = int(Run['SimJobs'])
    # optional RV bank folder, absolute or relative to DataParentDirectory
    Run['RVBank'] = os.path.join(DataParentDirectory, Run['RVBank']) if Run.get('RVBank') else ''
    if Run['Analysis'] not in ('Single', 'Accel', 'Binary', 'Binary+RV', 'Auto'):
        sys.exit("Analysis in {} must be Single, Accel, Binary, Binary+RV or Auto".format(RunFile))
    with open(os.path.join(RunsDirectory, Run['StarIdFile'])) as IdFile:
        SourceIds = [re.findall(r'\d+', Line.split('#')[0])[-1] for Line in IdFile if re.findall(r'\d+', Line.split('#')[0])]
    Run['SourceIds'] = list(dict.fromkeys(SourceIds))
    Run['RunDirectory'] = os.path.join(ResultsParentDirectory, RunName)
    Run['StarListFile'] = os.path.join(Run['RunDirectory'], 'StarList_{}.txt'.format(RunName))
    Run['PreparationCsv'] = os.path.join(Run['RunDirectory'], 'Preparation_{}.csv'.format(RunName))
    return Run


def ReadDontRunAccel():
    """
    The value of DontRunAccel set in xo_Astrometry.py (one line
    "DontRunAccel = True" or "... = False"; stops otherwise).

    Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 15
    """
    with open(XoAstrometryPath) as ScriptFile:
        Values = re.findall(r'^DontRunAccel\s*=\s*(True|False)\b', ScriptFile.read(), flags=re.MULTILINE)
    if len(Values) != 1:
        sys.exit("Expected one line 'DontRunAccel = True/False' in {}, found {}".format(XoAstrometryPath, len(Values)))
    return Values[0] == 'True'


def ResultPrefix(Analysis, DontRunAccel):
    """
    Prefix of the result folder <Prefix>_<RunName>_<StarName> that
    xo_Astrometry.py makes for --Analysis Analysis, as it decides it.

    Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 15
    """
    if Analysis == 'Binary+RV':
        return 'NSS_wRV_'
    if Analysis == 'Binary':
        return 'NSS_'
    return 'SSAccel_' if (Analysis == 'Accel' and not DontRunAccel) else 'SS_'


def ReadFillerFlags(ConfigText):
    """
    Whether a config's mass and systemic RV are fillers, from the comments
    PrepareRun.py writes above them: the mass is a filler when FILLER or
    "placeholder" appears in the [Stellar] section above the st_mass line,
    st_radv when FILLER appears between the st_masserr1 and st_radv lines.
    Returns (MassIsFiller, RadialVelocityIsFiller).

    Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 11
    """
    StellarText = ConfigText.split('[Astrometry]')[0]
    MassLine = re.search(r'^st_mass\s*=', StellarText, flags=re.MULTILINE)
    MassErrorLine = re.search(r'^st_masserr1\s*=', StellarText, flags=re.MULTILINE)
    RadialVelocityLine = re.search(r'^st_radv\s*=', StellarText, flags=re.MULTILINE)
    MassIsFiller = bool(MassLine) and any(Word in StellarText[:MassLine.start()] for Word in ('FILLER', 'placeholder'))
    RadialVelocityIsFiller = (bool(MassErrorLine) and bool(RadialVelocityLine)
                              and 'FILLER' in StellarText[MassErrorLine.end():RadialVelocityLine.start()])
    return MassIsFiller, RadialVelocityIsFiller
