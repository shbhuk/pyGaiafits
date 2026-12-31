"""
Prepare a batch run: a folder and config for every star of the run's
StarIdFile, the star list SubmitRun.py submits, and a preparation table.

Usage:  python PrepareRun.py <RunName>            print what would be done
        python PrepareRun.py <RunName> --write    write configs, star list and table

For each star (StarName GaiaDR4_<source_id>):
    1. An existing config is kept as it is, and checked for st_mass,
       st_masserr1 and astrometry_filepath.
    2. A star without a config gets one: st_mass from StellarMassColumn of the
       master csv (FractionalStellarMassError error) and st_radv from
       RadialVelocityColumn, else the FILLER values of BatchCommon.py, and
       astrometry_filepath H5Directory/gaia_dr4_<source_id>.h5.
    3. With RVBank set in the run's .ini (folder of BuildRvBank.py output,
       GaiaDR4_<source_id>.csv per star): a star with a bank file gets its RVs
       copied to its folder as <StarName>_RVs.csv, without the instruments
       that have fewer than MinimumRVsPerInstrument RVs, and its config's [RV]
       section (rv_filepath, rvtrenddegree = RVTrendDegree) is replaced, or
       added; the rest of an existing config is kept as it is. Stars in
       ExcludedFromRVFits and stars with no RVs left get none. A star without
       a bank file keeps any [RV] section its config already has.
    4. With PeriodPriors set in the run's .ini (csv with columns source_id,
       period_min, period_max in days): a star in the csv gets a Uniform
       pl_orbper prior in its config's [Planet] section, replacing the one it
       has. Each star has one config, so the prior also applies to later runs
       of that star, until it is changed. A star that is not in the csv keeps
       any pl_orbper prior its config has; the table's period_prior column
       says which stars those are.
    5. The analysis: the run's Analysis; with Auto, BinaryRV when the config
       has an [RV] section (rv_filepath, rvtrenddegree) whose RV file exists,
       else Binary. With an RV model (BinaryRV, AccelBinaryRV) in Analysis,
       stars without one are skipped.
    6. The astrometry file need not exist: BatchFit.sh downloads a missing
       Bhumi file. A config naming a missing file of another kind is skipped.
Configs and RV files are written only for stars that are not skipped.
Writes, in Results/<RunName>/:
    StarList_<RunName>.txt     one line per star: StarName Analysis ResultFolder FinalModel
                               (FinalModel: the last model fitted, whose ChainSummary marks a finished star)
    Preparation_<RunName>.csv  one row per star: values used, their sources, analysis, status

Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 15; RV bank added 2026 December 16; model lists 2026 December 28; period priors and DeriveKfromA0 by Claude AI Opus 5.6 2026 December 28
"""

import os, sys
import configparser
import numpy as np
import pandas as pd

from BatchCommon import (DataParentDirectory, MasterCsvPath, StellarMassColumn, RadialVelocityColumn,
                         FractionalStellarMassError, H5Directory, FillerStellarMass, FillerStellarMassError,
                         FillerRadialVelocity, ReadRun, ModelsOfAnalysis, ResultPrefix, ReadFillerFlags, SetPeriodPrior,
                         MinimumRVsPerInstrument, RVTrendDegree, ExcludedFromRVFits)

Run = ReadRun(sys.argv[1])
Write = '--write' in sys.argv
print("{} ids for run {}, Analysis {}, RV bank {}".format(len(Run['SourceIds']), Run['RunName'], Run['Analysis'], Run['RVBank'] or 'none'))
print("DeriveKfromA0 {}; period priors for {} stars{}".format(Run['DeriveKfromA0'], len(Run['PeriodPriors']),
                                                               ' from ' + Run['PeriodPriorsFile'] if Run['PeriodPriorsFile'] else ''))
NotInRun = [SourceId for SourceId in Run['PeriodPriors'] if SourceId not in Run['SourceIds']]
if NotInRun:
    print("In {} but not in this run, ignored: {}".format(Run['PeriodPriorsFile'], ", ".join(NotInRun)))

# source_id as text: 19-digit ids must not pass through float
MasterTable = pd.read_csv(MasterCsvPath, dtype={'source_id': str}, usecols=['source_id', StellarMassColumn, RadialVelocityColumn])
MasterTable = MasterTable.assign(source_id=MasterTable['source_id'].str.strip()).drop_duplicates('source_id').set_index('source_id')
MasterName = os.path.basename(MasterCsvPath)

# RVs per instrument of each bank star, from the bank's CombinedRV_index.csv; a bank file is read only to write it
BankCounts = {}
if Run['RVBank']:
    BankIndex = pd.read_csv(os.path.join(Run['RVBank'], 'CombinedRV_index.csv'), dtype={'source_id': str}, keep_default_na=False)
    for BankId, PerInstrument in BankIndex.loc[BankIndex['file'] != '', ['source_id', 'rvs_per_instrument']].values:
        BankCounts[BankId] = {Instrument: int(Count) for Instrument, Count in (Item.rsplit(': ', 1) for Item in PerInstrument.split('; '))}

Rows, StarListLines, ConfigWrites, RVWrites = [], [], {}, {}
for SourceId in Run['SourceIds']:
    StarName = 'GaiaDR4_' + SourceId
    StarDirectory = os.path.join(DataParentDirectory, StarName)
    ConfigPath = os.path.join(StarDirectory, StarName + '_config.txt')
    Row = dict(source_id=SourceId, StarName=StarName, config='', st_mass=np.nan, st_masserr1=np.nan, st_mass_source='',
               st_radv=np.nan, st_radv_source='', astrometry_filepath='', rv='', n_rv_bank=0, n_rv_kept=0, rv_instruments_dropped='',
               has_rv_file=False, period_prior='', period_min=np.nan, period_max=np.nan, DeriveKfromA0=Run['DeriveKfromA0'],
               Analysis='', status='')
    Rows.append(Row)

    if os.path.isfile(ConfigPath):
        Row['config'] = 'existing'
        with open(ConfigPath) as ConfigFile:
            ConfigText = ConfigFile.read()
        StarConfig = configparser.ConfigParser()
        StarConfig.read_string(ConfigText)
        Missing = [Section + '/' + Key for Section, Key in (('Stellar', 'st_mass'), ('Stellar', 'st_masserr1'),
                                                             ('Astrometry', 'astrometry_filepath'))
                   if not StarConfig.has_option(Section, Key)]
        if Missing:
            Row['status'] = 'skipped: config has no ' + ', '.join(Missing)
            continue
        MassIsFiller, RadialVelocityIsFiller = ReadFillerFlags(ConfigText)
        Row['st_mass'] = float(StarConfig['Stellar']['st_mass'])
        Row['st_masserr1'] = float(StarConfig['Stellar']['st_masserr1'])
        Row['st_mass_source'] = 'existing config' + (' (FILLER)' if MassIsFiller else '')
        Row['st_radv'] = float(StarConfig['Stellar'].get('st_radv', fallback='nan'))
        Row['st_radv_source'] = 'existing config' + (' (FILLER)' if RadialVelocityIsFiller else '') if np.isfinite(Row['st_radv']) else ''
        # As in xo_Astrometry.py: relative to the star folder unless absolute
        Row['astrometry_filepath'] = os.path.join(StarDirectory, StarConfig['Astrometry']['astrometry_filepath'])
        Row['has_rv_file'] = (StarConfig.has_option('RV', 'rv_filepath') and StarConfig.has_option('RV', 'rvtrenddegree')
                              and os.path.isfile(os.path.join(StarDirectory, StarConfig['RV']['rv_filepath'])))
        Row['rv'] = 'existing [RV] section' if Row['has_rv_file'] else ''
    else:
        Row['config'] = 'new'
        InMaster = SourceId in MasterTable.index
        MasterMass = MasterTable.loc[SourceId, StellarMassColumn] if InMaster else np.nan
        MasterRadialVelocity = MasterTable.loc[SourceId, RadialVelocityColumn] if InMaster else np.nan
        if np.isfinite(MasterMass) and MasterMass > 0:
            Row['st_mass'], Row['st_masserr1'] = MasterMass, FractionalStellarMassError * MasterMass
            Row['st_mass_source'] = '{} from {}'.format(StellarMassColumn, MasterName)
            MassComment = "# Stellar Mass (Sol Mass), {} from {}; error is {:.0%} of the mass\n".format(
                StellarMassColumn, MasterName, FractionalStellarMassError)
        else:
            Row['st_mass'], Row['st_masserr1'], Row['st_mass_source'] = FillerStellarMass, FillerStellarMassError, 'FILLER'
            MassComment = ("# Stellar Mass (Sol Mass): FILLER {:.3f} +- {:.3f}, no {} in {}.\n"
                           "# Companion masses from fits with this config are not meaningful.\n").format(
                FillerStellarMass, FillerStellarMassError, StellarMassColumn, MasterName)
        if np.isfinite(MasterRadialVelocity):
            Row['st_radv'], Row['st_radv_source'] = MasterRadialVelocity, '{} from {}'.format(RadialVelocityColumn, MasterName)
            RadialVelocityComment = "# Systemic RV (km/s), {} from {}, for the perspective acceleration\n".format(
                RadialVelocityColumn, MasterName)
        else:
            Row['st_radv'], Row['st_radv_source'] = FillerRadialVelocity, 'FILLER'
            RadialVelocityComment = ("# Systemic RV (km/s): FILLER {:.3f}, no {} in {}; 0 means no perspective "
                                     "acceleration\n").format(FillerRadialVelocity, RadialVelocityColumn, MasterName)
        Row['astrometry_filepath'] = os.path.join(H5Directory, 'gaia_dr4_{}.h5'.format(SourceId))
        ConfigText = (
            "[Stellar]\n\n{}st_mass = {:.4f}\nst_masserr1 = {:.4f}\n\n{}st_radv = {:.3f}\n\n"
            "###########################################################################\n"
            "[Astrometry]\n"
            "# Gaia DR4 epoch astrometry (Bhumi .h5), absolute path; BatchFit.sh downloads it if missing\n"
            "astrometry_filepath = {}\n").format(MassComment, Row['st_mass'], Row['st_masserr1'], RadialVelocityComment,
                                                 Row['st_radv'], Row['astrometry_filepath'])
        ConfigWrites[ConfigPath] = ConfigText

    if SourceId in BankCounts:
        Counts = BankCounts[SourceId]
        KeptInstruments = [Instrument for Instrument, Count in Counts.items() if Count >= MinimumRVsPerInstrument]
        Row['n_rv_bank'], Row['n_rv_kept'] = sum(Counts.values()), sum(Counts[Instrument] for Instrument in KeptInstruments)
        Row['rv_instruments_dropped'] = '; '.join(Instrument for Instrument in Counts if Instrument not in KeptInstruments)
        if SourceId in ExcludedFromRVFits:
            Row['rv'] = 'RV bank not used: ' + ExcludedFromRVFits[SourceId]
        elif Row['n_rv_kept'] == 0:
            Row['rv'] = 'RV bank not used: no instrument with {} RVs'.format(MinimumRVsPerInstrument)
        else:
            RVFileName = StarName + '_RVs.csv'
            RVWrites[os.path.join(StarDirectory, RVFileName)] = (os.path.join(Run['RVBank'], StarName + '.csv'), KeptInstruments)
            # replace the [RV] section, or add it: drop its header and lines up to the next section header,
            # with the ##### line just above either header, then trailing blank and ##### lines
            KeptLines, InRVSection, PendingSeparator = [], False, ''
            for Line in ConfigText.split('\n'):
                Stripped = Line.strip()
                if Stripped.startswith('[') and Stripped.endswith(']'):
                    InRVSection = Stripped == '[RV]'
                    if InRVSection and KeptLines and KeptLines[-1].strip().startswith('#####'):
                        KeptLines.pop()
                    elif not InRVSection and PendingSeparator:
                        KeptLines.append(PendingSeparator)
                    PendingSeparator = ''
                if not InRVSection:
                    KeptLines.append(Line)
                elif Stripped.startswith('#####'):
                    PendingSeparator = Line
                elif Stripped:
                    PendingSeparator = ''
            while KeptLines and (not KeptLines[-1].strip() or KeptLines[-1].strip().startswith('#####')):
                KeptLines.pop()
            ConfigText = '\n'.join(KeptLines)
            ConfigWrites[ConfigPath] = ConfigText + (
                "\n\n###########################################################################\n[RV]\n"
                "# From the RV bank {}; instruments with fewer than {} RVs dropped\n"
                "rv_filepath = {}\nrvtrenddegree = {}\n").format(Run['RVBank'], MinimumRVsPerInstrument, RVFileName, RVTrendDegree)
            Row['rv'] = 'from RV bank' + (' ([RV] section replaced)' if Row['has_rv_file'] else '')
            Row['has_rv_file'] = True

    # Period prior: from the run's csv, else whatever the config already has
    if SourceId in Run['PeriodPriors']:
        Row['period_min'], Row['period_max'] = Run['PeriodPriors'][SourceId]
        Row['period_prior'] = 'from ' + os.path.basename(Run['PeriodPriorsFile'])
        ConfigWrites[ConfigPath] = SetPeriodPrior(ConfigWrites.get(ConfigPath, ConfigText), Row['period_min'], Row['period_max'],
                                                  os.path.basename(Run['PeriodPriorsFile']))
    elif Row['config'] == 'existing' and StarConfig.has_option('Planet', 'pl_orbper_priortype'):
        Row['period_prior'] = 'existing config ({})'.format(StarConfig['Planet']['pl_orbper_priortype'].strip())
        if StarConfig['Planet']['pl_orbper_priortype'].strip() == 'Uniform':
            Row['period_min'], Row['period_max'] = float(StarConfig['Planet']['pl_orbper_1']), float(StarConfig['Planet']['pl_orbper_2'])

    if Run['Analysis'] == 'Auto':
        Row['Analysis'] = 'Accel,BinaryRV,AccelBinaryRV' if Row['has_rv_file'] else 'Accel,Binary,AccelBinary'
    elif any(Name.endswith('RV') for Name in ModelsOfAnalysis(Run['Analysis'])) and not Row['has_rv_file']:
        Row['status'] = 'skipped: Analysis {} but no RVs (no [RV] section with an existing RV file, nor usable RV bank RVs)'.format(Run['Analysis'])
        ConfigWrites.pop(ConfigPath, None)
        RVWrites.pop(os.path.join(StarDirectory, StarName + '_RVs.csv'), None)
        continue
    else:
        Row['Analysis'] = Run['Analysis']

    if os.path.isfile(Row['astrometry_filepath']):
        Row['status'] = 'ready'
    elif os.path.basename(Row['astrometry_filepath']) == 'gaia_dr4_{}.h5'.format(SourceId):
        Row['status'] = 'ready: .h5 to be downloaded by the job'
    else:
        Row['status'] = 'skipped: config names {}, which does not exist'.format(Row['astrometry_filepath'])
        ConfigWrites.pop(ConfigPath, None)
        RVWrites.pop(os.path.join(StarDirectory, StarName + '_RVs.csv'), None)
        continue
    StarListLines.append('{} {} {}_{}_{} {}'.format(StarName, Row['Analysis'], ResultPrefix(Row['Analysis']), Run['RunName'], StarName,
                                                    ModelsOfAnalysis(Row['Analysis'])[-1]))

Preparation = pd.DataFrame(Rows)
pd.set_option('display.width', 250)
pd.set_option('display.max_colwidth', 50)
pd.set_option('display.max_rows', 200)
if len(Preparation) <= 200:
    print(Preparation[['source_id', 'config', 'st_mass', 'st_mass_source', 'n_rv_kept', 'rv', 'period_prior', 'period_min', 'period_max', 'Analysis', 'status']].to_string(index=False))
NewCount = sum(not os.path.isfile(Path) for Path in ConfigWrites)
print("\n{} stars ready, {} skipped; configs: {} new, {} existing ({} of them rewritten: [RV] section or period prior)".format(
    len(StarListLines), len(Preparation) - len(StarListLines), NewCount, (Preparation['config'] == 'existing').sum(),
    len(ConfigWrites) - NewCount))
print("RVs: " + ", ".join("{} {}".format(Count, Name) for Name, Count in Preparation['rv'].replace('', 'none').str.split(':').str[0].value_counts().items()))
print("Period priors: " + ", ".join("{} {}".format(Count, Name) for Name, Count in Preparation['period_prior'].replace('', 'default').value_counts().items()))
print(Preparation['status'].str.split(':').str[0].value_counts().to_string())
print("Analysis: " + ", ".join("{} {}".format(Count, Name) for Name, Count in Preparation.loc[Preparation['status'].str.startswith('ready'), 'Analysis'].value_counts().items()))
Ready = Preparation['status'].str.startswith('ready')
print("Ready stars with FILLER mass: {}; with FILLER st_radv: {}".format(
    (Ready & Preparation['st_mass_source'].str.contains('FILLER')).sum(), (Ready & Preparation['st_radv_source'].str.contains('FILLER')).sum()))

if not Write:
    print("Nothing written. Rerun with --write to write the configs, RV files, {} and {}".format(Run['StarListFile'], Run['PreparationCsv']))
    sys.exit(0)
for ConfigPath, ConfigText in ConfigWrites.items():
    os.makedirs(os.path.dirname(ConfigPath), exist_ok=True)
    with open(ConfigPath, 'w') as ConfigFile:
        ConfigFile.write(ConfigText)
for RVPath, (BankFile, KeptInstruments) in RVWrites.items():
    BankRVs = pd.read_csv(BankFile)
    BankRVs[BankRVs['inst'].isin(KeptInstruments)].to_csv(RVPath, index=False, float_format='%.6f')
os.makedirs(Run['RunDirectory'], exist_ok=True)
with open(Run['StarListFile'], 'w') as StarList:
    StarList.write("\n".join(StarListLines) + "\n")
Preparation.to_csv(Run['PreparationCsv'], index=False)
print("Wrote {} configs ({} new), {} RV files, {} and {}".format(len(ConfigWrites), NewCount, len(RVWrites), Run['StarListFile'], Run['PreparationCsv']))
