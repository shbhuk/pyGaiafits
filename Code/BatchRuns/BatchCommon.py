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
import pandas as pd

# Config.py (DataParentDirectory) is in Code/, one level up from BatchRuns/
pwd = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(pwd))
from Config import DataParentDirectory

RunsDirectory = os.path.join(pwd, 'Runs')
# pyGaiafits/Results/<RunName>/: star list, preparation table, master csv, PDFs
ResultsParentDirectory = os.path.join(os.path.dirname(os.path.dirname(pwd)), 'Results')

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

# Result-folder prefixes of xo_Astrometry.py (see ResultPrefix)
ResultPrefixes = ('SS_', 'SSAccel_', 'NSS_', 'NSS_wRV_')
# The models xo_Astrometry.py can fit, in the order it fits them (its ModelOrder)
ModelOrder = ['Single', 'Accel', 'Binary', 'BinaryRV', 'AccelBinary', 'AccelBinaryRV']


def ReadRun(RunName):
    """
    The settings of Runs/<RunName>.ini, the run's source_ids (the last run of
    digits on each line of its StarIdFile, text after # ignored, repeats kept
    once) and its output paths in Results/<RunName>/. DeriveKfromA0 is 'True'
    unless the .ini says False. PeriodPriors, optional, names a csv (relative
    to Runs/ or absolute) with columns source_id, period_min and period_max
    (days); Run['PeriodPriors'] becomes {source_id: (period_min, period_max)}.

    Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 15; DeriveKfromA0 and PeriodPriors by Claude AI Opus 5.6 2026 December 28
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
    # Auto, or the models besides Single as a comma list without spaces (one
    # word in the star list); Single alone when there are none or no Analysis
    Run['Analysis'] = Run.get('Analysis', 'Single').strip()
    if Run['Analysis'] != 'Auto':
        Run['Analysis'] = ','.join(ModelsOfAnalysis(Run['Analysis'])[1:]) or 'Single'
    # --DeriveKfromA0 of xo_Astrometry.py, the same for every star of the run
    Run['DeriveKfromA0'] = Run.get('DeriveKfromA0', 'True').strip()
    if Run['DeriveKfromA0'] not in ('True', 'False'):
        sys.exit("DeriveKfromA0 must be True or False, not {}".format(Run['DeriveKfromA0']))
    # Uniform period priors (days) per star, written into the configs by PrepareRun.py
    Run['PeriodPriorsFile'] = Run.get('PeriodPriors', '').strip()
    Run['PeriodPriors'] = {}
    if Run['PeriodPriorsFile']:
        PeriodTable = pd.read_csv(os.path.join(RunsDirectory, Run['PeriodPriorsFile']), dtype={'source_id': str})
        for SourceId, PeriodMin, PeriodMax in PeriodTable[['source_id', 'period_min', 'period_max']].values:
            if SourceId in Run['PeriodPriors']:
                sys.exit("{} is in {} more than once".format(SourceId, Run['PeriodPriorsFile']))
            if not 0 < PeriodMin < PeriodMax:
                sys.exit("Period prior of {} must have 0 < period_min < period_max, not {} and {}".format(SourceId, PeriodMin, PeriodMax))
            Run['PeriodPriors'][SourceId] = (float(PeriodMin), float(PeriodMax))
    with open(os.path.join(RunsDirectory, Run['StarIdFile'])) as IdFile:
        SourceIds = [re.findall(r'\d+', Line.split('#')[0])[-1] for Line in IdFile if re.findall(r'\d+', Line.split('#')[0])]
    Run['SourceIds'] = list(dict.fromkeys(SourceIds))
    Run['RunDirectory'] = os.path.join(ResultsParentDirectory, RunName)
    Run['StarListFile'] = os.path.join(Run['RunDirectory'], 'StarList_{}.txt'.format(RunName))
    Run['PreparationCsv'] = os.path.join(Run['RunDirectory'], 'Preparation_{}.csv'.format(RunName))
    return Run


def ModelsOfAnalysis(Analysis):
    """
    The models xo_Astrometry.py fits for --Analysis Analysis, as it decides
    them: Single, then the comma-separated models named (Binary+RV read as
    BinaryRV), in ModelOrder. Stops on a name that is not in ModelOrder.

    Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 28
    """
    RequestedModels = [Name.strip().replace('Binary+RV', 'BinaryRV') for Name in Analysis.split(',') if Name.strip()]
    UnknownModels = [Name for Name in RequestedModels if Name not in ModelOrder]
    if UnknownModels:
        sys.exit("Unknown model(s) in Analysis: {}; use {}".format(", ".join(UnknownModels), ", ".join(ModelOrder)))
    return [Name for Name in ModelOrder if Name == 'Single' or Name in RequestedModels]


def ResultPrefix(Analysis):
    """
    Prefix of the result folder <Prefix>_<RunName>_<StarName> that
    xo_Astrometry.py makes for --Analysis Analysis, as it decides it: NSS_wRV_
    with an RV model, else NSS_ with an orbit, else SSAccel_ with Accel, else SS_.

    Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 15; models list 2026 December 28
    """
    Models = ModelsOfAnalysis(Analysis)
    if any(Name.endswith('RV') for Name in Models):
        return 'NSS_wRV_'
    if any('Binary' in Name for Name in Models):
        return 'NSS_'
    return 'SSAccel_' if any(Name.startswith('Accel') for Name in Models) else 'SS_'


def SetPeriodPrior(ConfigText, PeriodMin, PeriodMax, SourceName):
    """
    ConfigText with a Uniform(PeriodMin, PeriodMax) prior on pl_orbper (days)
    in its [Planet] section, which is added at the end if there is none. Any
    active pl_orbper lines are replaced, including pl_orbper_testval, which
    could lie outside the new range; every other line is kept.

    Written by Claude AI Opus 5.6 on prompting by SK on 2026 December 28
    """
    Comment = '# Period prior (day) written by PrepareRun.py'
    PriorLines = ['{} from {}'.format(Comment, SourceName), 'pl_orbper_priortype = Uniform',
                  'pl_orbper_1 = {:.6f}'.format(PeriodMin), 'pl_orbper_2 = {:.6f}'.format(PeriodMax)]
    Lines = [Line for Line in ConfigText.rstrip('\n').split('\n')
             if not Line.startswith(Comment) and not re.match(r'pl_orbper_(priortype|1|2|testval)\s*[=:]', Line.strip(), flags=re.IGNORECASE)]
    Headers = [Index for Index, Line in enumerate(Lines) if Line.strip() == '[Planet]']
    if Headers:
        Lines[Headers[0] + 1:Headers[0] + 1] = PriorLines
    else:
        Lines += ['', '#' * 75, '[Planet]'] + PriorLines
    return '\n'.join(Lines) + '\n'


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
