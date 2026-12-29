"""
Status and results of a batch run, one row per result folder
<Prefix>_<RunName>_<StarName>, into Results/<RunName>/.

Usage (in Code/BatchRuns; any time, also while the run goes on):
    python CompileRun.py <RunName>                     the stars of StarList_<RunName>.txt (PrepareRun.py)
    python CompileRun.py <RunName> --all-stars         every star folder with a result folder of this RunName
    python CompileRun.py <RunName> --stars <IdFile>    the source_ids in IdFile (one per line)
    add --pdfs to copy each result folder's Plots_<ResultFolder>.pdf into Results/<RunName>/Pdfs/
Writes Results/<RunName>/MasterResults_<RunName>.csv (MasterResults_<RunName>_<IdFile name>.csv
and Pdfs_<IdFile name>/ with --stars).

status of a row:
    finished          the folder's Plots_<ResultFolder>.pdf exists (xo_Astrometry.py writes it last,
                      after every model it was asked for)
    running, pending  a SLURM job named after the star is in squeue
    ended unfinished: <reason>   read from the star's latest log of this run in SLURMResults/
                      (time limit, out of memory, download failed, not in Bhumi, no astrometry
                      file, crashed (Traceback), or ended without a known reason)
    not started       no result folder and no log of this run
Other columns:
    StarName, source_id, ResultFolder, and with a star list the Preparation_<RunName>.csv
        columns Analysis, st_mass_source, st_radv_source, config (FILLER marks a filler value)
    <Model>_finished : the model's astrometry LOO row and ChainSummary both exist
    Delta_elpd_loo_<A>_minus_<B>, ..._se_... : astrometry elpd_loo of A minus B from the
        per-CCD-point values and its paired standard error; > 0 favours A
    Delta_elpd_loo_per_transit_<A>_minus_<B>, ..._se_... : the same, leave-one-transit-out
        (A any of Accel, Binary, BinaryRV, AccelBinary, AccelBinaryRV and B Single or Accel;
        also AccelBinary minus Binary and AccelBinaryRV minus BinaryRV)
    n_ccd_points, n_transits; <Model>_jitter_mas; <Binary>_jitter_variance_explained;
    <Binary>_m2_over_m_star; Delta_elpd_<Binary>_minus_Single_max_point,
        ..._without_top5_points, fraction_points_favouring_<Binary> (and per transit, top 3)
    <Model>_elpd_loo, _elpd_loo_se, _p_loo, _n_points, _n_pareto_k_above_0p7 (and _per_transit_...)
    <Model>_rv_... : the RV row of the LOO file (BinaryRV, AccelBinaryRV)
    <Model>_<Parameter>_<statistic> : every entry of the model's ChainSummary
<Binary> is each of Binary, BinaryRV, AccelBinary and AccelBinaryRV that the folder fitted.

Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 15; AccelBinary models 2026 December 28
"""

import os, re, sys, shutil, getpass, argparse
import subprocess
import numpy as np
import pandas as pd
import astropy.units as u

from BatchCommon import pwd, DataParentDirectory, ResultsParentDirectory, ResultPrefixes, ReadRun

Parser = argparse.ArgumentParser()
Parser.add_argument('RunName')
Parser.add_argument('--all-stars', action='store_true')
Parser.add_argument('--stars', default=None)
Parser.add_argument('--pdfs', action='store_true')
Arguments = Parser.parse_args()
RunName = Arguments.RunName
RunDirectory = os.path.join(ResultsParentDirectory, RunName)
Suffix = '_' + os.path.splitext(os.path.basename(Arguments.stars))[0] if Arguments.stars else ''

Preparation = None
if Arguments.all_stars:
    StarNames = sorted(Entry.name for Entry in os.scandir(DataParentDirectory) if Entry.is_dir() and any(
        os.path.isdir(os.path.join(Entry.path, '{}_{}_{}'.format(Prefix, RunName, Entry.name))) for Prefix in ResultPrefixes))
elif Arguments.stars:
    with open(Arguments.stars) as IdFile:
        StarNames = list(dict.fromkeys('GaiaDR4_' + re.findall(r'\d+', Line.split('#')[0])[-1]
                                       for Line in IdFile if re.findall(r'\d+', Line.split('#')[0])))
else:
    Run = ReadRun(RunName)
    with open(Run['StarListFile']) as StarList:
        StarNames = [Line.split()[0] for Line in StarList if Line.strip()]
    Preparation = pd.read_csv(Run['PreparationCsv'], dtype={'source_id': str}).set_index('StarName')
print("Run {}: {} stars".format(RunName, len(StarNames)))

AstrometryTerms = {'Single': 'SSAstrometryObs', 'Accel': 'AccelAstrometryObs', 'Binary': 'BSAstrometryObs', 'BinaryRV': 'BSAstrometryObs',
                   'AccelBinary': 'BSAstrometryObs', 'AccelBinaryRV': 'BSAstrometryObs'}
OrbitModels = ('Binary', 'BinaryRV', 'AccelBinary', 'AccelBinaryRV')
Comparisons = ([(A, B) for A in ('Accel',) + OrbitModels for B in ('Single', 'Accel') if A != B]
               + [('AccelBinary', 'Binary'), ('AccelBinaryRV', 'BinaryRV')])
LooColumns = ['elpd_loo', 'elpd_loo_se', 'p_loo', 'n_points', 'n_pareto_k_above_0p7']
MjupInMsun = (1.0 * u.M_jup).to_value(u.M_sun)

# SLURM state of this user's jobs (job name = star name), and the logs of each star, newest job first
QueueOutput = subprocess.run(['squeue', '-u', getpass.getuser(), '--noheader', '-o', '%j|%T'],
                             stdout=subprocess.PIPE, universal_newlines=True).stdout
JobStates = dict(Line.split('|', 1) for Line in QueueOutput.splitlines() if '|' in Line)
LogDirectory = os.path.join(pwd, 'SLURMResults')
OutputLogs = {}
for LogName in (os.listdir(LogDirectory) if os.path.isdir(LogDirectory) else []):
    Match = re.fullmatch(r'(.+)\.o(\d+)', LogName)
    if Match:
        OutputLogs.setdefault(Match.group(1), []).append((int(Match.group(2)), os.path.join(LogDirectory, LogName)))
EndReasons = [('DUE TO TIME LIMIT', 'time limit'), ('oom-kill', 'out of memory'), ('Out Of Memory', 'out of memory'),
              ('Giving up on', 'download failed'), ('HTTP 404', 'not in Bhumi'), ('No astrometry file', 'no astrometry file'),
              ('No config', 'no config'), ('Traceback', 'crashed (Traceback)')]


def EndReason(StarName):
    """
    Why the star's latest job of this run ended (BatchFit.sh prints "..., run <RunName>, ..."
    in its output log), from its output and error logs; None if it has no log of this run.

    Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 15
    """
    for _, OutputLog in sorted(OutputLogs.get(StarName, []), reverse=True):
        OutputText = open(OutputLog, errors='replace').read()
        if ', run {},'.format(RunName) in OutputText:
            ErrorLog = re.sub(r'\.o(\d+)$', r'.e\1', OutputLog)
            LogText = OutputText + (open(ErrorLog, errors='replace').read() if os.path.isfile(ErrorLog) else '')
            return next((Label for Text, Label in EndReasons if Text in LogText), 'ended without a known reason')
    return None


def PairedDifference(PointwiseA, PointwiseB):
    """
    Sum of the pointwise elpd differences A - B and its paired standard error
    sqrt(N * var(elpd_i,A - elpd_i,B)); NaN when the lengths differ.

    Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 11
    """
    if len(PointwiseA) != len(PointwiseB) or len(PointwiseA) == 0:
        return np.nan, np.nan
    Difference = PointwiseA - PointwiseB
    return np.sum(Difference), np.sqrt(len(Difference) * np.var(Difference))


Rows = []
for StarName in StarNames:
    StarDirectory = os.path.join(DataParentDirectory, StarName)
    ResultFolders = [(Prefix, '{}_{}_{}'.format(Prefix, RunName, StarName)) for Prefix in ResultPrefixes
                     if os.path.isdir(os.path.join(StarDirectory, '{}_{}_{}'.format(Prefix, RunName, StarName)))]
    for Prefix, ResultFolder in ResultFolders or [(None, '')]:
        Row = dict(StarName=StarName, source_id=StarName.replace('GaiaDR4_', ''), ResultFolder=ResultFolder, status='')
        if Preparation is not None and StarName in Preparation.index:
            for Column in ('Analysis', 'st_mass_source', 'st_radv_source', 'config'):
                Row[Column] = Preparation.loc[StarName, Column]
        ResultDirectory = os.path.join(StarDirectory, ResultFolder)
        if Prefix and os.path.isfile(os.path.join(ResultDirectory, 'Plots_{}.pdf'.format(ResultFolder))):
            Row['status'] = 'finished'
        elif StarName in JobStates:
            Row['status'] = JobStates[StarName].lower()
        else:
            Reason = EndReason(StarName)
            Row['status'] = 'ended unfinished: ' + Reason if Reason else ('not started' if not Prefix else 'ended unfinished: no log of this run')
        Rows.append(Row)
        if not Prefix:
            continue

        LooPath = os.path.join(ResultDirectory, 'LOO_{}.csv'.format(ResultFolder))
        LooTable = pd.read_csv(LooPath) if os.path.isfile(LooPath) else pd.DataFrame(columns=['Model', 'Term'])
        PointwiseElpd, TransitElpd, SummaryEntries = {}, {}, {}
        for Model in AstrometryTerms:
            SummaryPath = os.path.join(ResultDirectory, 'ChainSummary_{}_{}.csv'.format(Model, ResultFolder))
            ModelLoo = LooTable[LooTable['Model'] == Model]
            AstrometryLoo = ModelLoo[ModelLoo['Term'] == AstrometryTerms[Model]]
            if len(AstrometryLoo) == 0 or not os.path.isfile(SummaryPath):
                continue
            Row[Model + '_finished'] = True
            for Term, Label in ((AstrometryTerms[Model], Model), (AstrometryTerms[Model] + '_per_transit', Model + '_per_transit'),
                                ('rv_obs', Model + '_rv')):
                TermLoo = ModelLoo[ModelLoo['Term'] == Term]
                if len(TermLoo) > 0:
                    for Column in LooColumns:
                        Row['{}_{}'.format(Label, Column)] = TermLoo.iloc[0][Column]
                    if Term != 'rv_obs':
                        (PointwiseElpd if Label == Model else TransitElpd)[Model] = np.array(str(TermLoo.iloc[0]['elpd_loo_pointwise']).split(), dtype=float)
            ChainSummary = pd.read_csv(SummaryPath)
            for _, SummaryRow in ChainSummary.iterrows():
                for Statistic in ChainSummary.columns.drop('Parameter'):
                    SummaryEntries['{}_{}_{}'.format(Model, SummaryRow['Parameter'], Statistic)] = SummaryRow[Statistic]

        for ModelA, ModelB in Comparisons:
            for Kind, ElpdValues in (('', PointwiseElpd), ('per_transit_', TransitElpd)):
                if ModelA in ElpdValues and ModelB in ElpdValues:
                    (Row['Delta_elpd_loo_{}{}_minus_{}'.format(Kind, ModelA, ModelB)],
                     Row['Delta_elpd_loo_{}se_{}_minus_{}'.format(Kind, ModelA, ModelB)]) = PairedDifference(ElpdValues[ModelA], ElpdValues[ModelB])
        Row['n_ccd_points'] = len(PointwiseElpd['Single']) if 'Single' in PointwiseElpd else np.nan
        Row['n_transits'] = len(TransitElpd['Single']) if 'Single' in TransitElpd else np.nan

        # Fit quality (the ChainSummary entries go last in the row)
        for Model in AstrometryTerms:
            if '{}_logAstroJitter_median'.format(Model) in SummaryEntries:
                Row[Model + '_jitter_mas'] = np.exp(SummaryEntries['{}_logAstroJitter_median'.format(Model)])
        for BinaryModel in OrbitModels:
            if BinaryModel + '_jitter_mas' not in Row or 'Single_jitter_mas' not in Row:
                continue
            Row[BinaryModel + '_jitter_variance_explained'] = 1.0 - (Row[BinaryModel + '_jitter_mas'] / Row['Single_jitter_mas'])**2
            Row[BinaryModel + '_m2_over_m_star'] = (SummaryEntries.get(BinaryModel + '_m2_astro_mjup_median', np.nan) * MjupInMsun
                                                    / SummaryEntries.get(BinaryModel + '_m_star_median', np.nan))
            for Kind, ElpdValues, TopCount, Unit in (('point', PointwiseElpd, 5, 'points'), ('transit', TransitElpd, 3, 'transits')):
                if BinaryModel in ElpdValues and 'Single' in ElpdValues and len(ElpdValues[BinaryModel]) == len(ElpdValues['Single']):
                    Gain = ElpdValues[BinaryModel] - ElpdValues['Single']
                    SortedGain = np.sort(Gain)[::-1]
                    Row['Delta_elpd_{}_minus_Single_max_{}'.format(BinaryModel, Kind)] = SortedGain[0]
                    Row['Delta_elpd_{}_minus_Single_without_top{}_{}'.format(BinaryModel, TopCount, Unit)] = np.sum(SortedGain[TopCount:])
                    Row['fraction_{}_favouring_{}'.format(Unit, BinaryModel)] = np.mean(Gain > 0)
        Row.update(SummaryEntries)

MasterResults = pd.DataFrame(Rows)
for Column in [Column for Column in MasterResults.columns if Column.endswith('_finished')]:
    MasterResults[Column] = MasterResults[Column].fillna(False).astype(bool)
os.makedirs(RunDirectory, exist_ok=True)
MasterResultsCsv = os.path.join(RunDirectory, 'MasterResults_{}{}.csv'.format(RunName, Suffix))
MasterResults.to_csv(MasterResultsCsv, index=False)

print(MasterResults['status'].value_counts().to_string())
print(", ".join("{} {}".format(MasterResults[Column].sum(), Column) for Column in MasterResults.columns if Column.endswith('_finished')))
Unfinished = MasterResults[MasterResults['status'].str.startswith('ended unfinished')]
if len(Unfinished):
    print("\nEnded unfinished (rerun SubmitRun.py {} to retry them; logs in SLURMResults/<StarName>.o/.e<jobid>):".format(RunName))
    print(Unfinished[['StarName', 'status']].to_string(index=False))
print("Wrote " + MasterResultsCsv)

if Arguments.pdfs:
    PdfDirectory = os.path.join(RunDirectory, 'Pdfs' + Suffix)
    os.makedirs(PdfDirectory, exist_ok=True)
    Copied, Missing = 0, 0
    for StarName, ResultFolder in zip(MasterResults['StarName'], MasterResults['ResultFolder']):
        PdfPath = os.path.join(DataParentDirectory, StarName, ResultFolder, 'Plots_{}.pdf'.format(ResultFolder))
        if not ResultFolder or not os.path.isfile(PdfPath):
            Missing += 1
            continue
        CopyPath = os.path.join(PdfDirectory, os.path.basename(PdfPath))
        if not os.path.isfile(CopyPath) or os.path.getmtime(CopyPath) < os.path.getmtime(PdfPath):
            shutil.copy2(PdfPath, CopyPath)
            Copied += 1
    print("PDFs: {} copied (new or updated) into {}; {} rows without a PDF".format(Copied, PdfDirectory, Missing))
