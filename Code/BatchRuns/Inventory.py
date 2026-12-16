"""
Inventory of every star folder under DataParentDirectory: its config and its
result folders. Reads only; changes nothing.

Usage:  python Inventory.py     (in Code/BatchRuns)

Writes into DataParentDirectory:
    ConfigInventory_<YYYYMMDD>.csv, one row per star config:
        StarName, source_id, config_error, st_mass, st_masserr1, st_radv,
        mass_filler, radv_filler, astrometry_filepath, astrometry_file_exists,
        has_rv_section, rv_filepath, rv_file_exists, rvtrenddegree, n_rv,
        rv_instruments ("<inst> (<n>)"), has_planet_section,
        result_folders ("<folder> [<models finished>]; ...")
    ResultInventory_<YYYYMMDD>.csv, one row per result folder (one with
    result_folder empty for a star folder with none), as PackageResultPdfs.py reads it:
        StarName, source_id, has_config, result_folder, run_pattern (the folder
        name with the star name replaced by <StarName>), models_finished
        (models whose ChainSummary exists), last_modified (latest change to
        the folder or its ChainSummary files)
Paths are resolved as xo_Astrometry.py does: relative to the star folder unless absolute.

Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 15
"""

import os, re, datetime
import configparser
import numpy as np
import pandas as pd

from BatchCommon import DataParentDirectory, ReadFillerFlags

Today = datetime.date.today().strftime('%Y%m%d')
StarNames = sorted(Entry.name for Entry in os.scandir(DataParentDirectory) if Entry.is_dir())
print("{} star folders in {}".format(len(StarNames), DataParentDirectory))

ConfigRows, ResultRows = [], []
for StarNumber, StarName in enumerate(StarNames):
    StarDirectory = os.path.join(DataParentDirectory, StarName)
    SourceId = StarName[len('GaiaDR4_'):] if re.fullmatch(r'GaiaDR4_\d+', StarName) else ''
    ConfigPath = os.path.join(StarDirectory, StarName + '_config.txt')

    # Result folders and the models finished in each (ChainSummary_<Model>_<ResultFolder>.csv)
    FolderSummaries = []
    ResultFolders = sorted(Entry.name for Entry in os.scandir(StarDirectory) if Entry.is_dir())
    for ResultFolder in ResultFolders:
        ResultDirectory = os.path.join(StarDirectory, ResultFolder)
        Prefix, Suffix = 'ChainSummary_', '_{}.csv'.format(ResultFolder)
        SummaryNames = [Name for Name in os.listdir(ResultDirectory) if Name.startswith(Prefix) and Name.endswith(Suffix)]
        ModelsFinished = ', '.join(sorted(Name[len(Prefix):-len(Suffix)] for Name in SummaryNames))
        ModificationTime = max([os.path.getmtime(ResultDirectory)] + [os.path.getmtime(os.path.join(ResultDirectory, Name)) for Name in SummaryNames])
        FolderSummaries.append('{} [{}]'.format(ResultFolder, ModelsFinished))
        ResultRows.append(dict(StarName=StarName, source_id=SourceId, has_config=os.path.isfile(ConfigPath),
                               result_folder=ResultFolder, run_pattern=ResultFolder.replace(StarName, '<StarName>'),
                               models_finished=ModelsFinished,
                               last_modified=datetime.datetime.fromtimestamp(ModificationTime).strftime('%Y-%m-%d %H:%M')))
    if not ResultFolders:
        ResultRows.append(dict(StarName=StarName, source_id=SourceId, has_config=os.path.isfile(ConfigPath),
                               result_folder='', run_pattern='', models_finished='', last_modified=''))

    if os.path.isfile(ConfigPath):
        Row = dict(StarName=StarName, source_id=SourceId, config_error='', st_mass=np.nan, st_masserr1=np.nan, st_radv=np.nan,
                   mass_filler=False, radv_filler=False, astrometry_filepath='', astrometry_file_exists=False,
                   has_rv_section=False, rv_filepath='', rv_file_exists=False, rvtrenddegree=np.nan, n_rv=np.nan,
                   rv_instruments='', has_planet_section=False, result_folders='; '.join(FolderSummaries))
        try:
            with open(ConfigPath) as ConfigFile:
                ConfigText = ConfigFile.read()
            StarConfig = configparser.ConfigParser()
            StarConfig.read_string(ConfigText)
            for Key in ('st_mass', 'st_masserr1', 'st_radv'):
                Row[Key] = float(StarConfig.get('Stellar', Key, fallback='nan'))
            Row['mass_filler'], Row['radv_filler'] = ReadFillerFlags(ConfigText)
            if StarConfig.has_option('Astrometry', 'astrometry_filepath'):
                Row['astrometry_filepath'] = os.path.join(StarDirectory, StarConfig['Astrometry']['astrometry_filepath'])
                Row['astrometry_file_exists'] = os.path.isfile(Row['astrometry_filepath'])
            Row['has_rv_section'] = StarConfig.has_section('RV')
            if StarConfig.has_option('RV', 'rv_filepath'):
                Row['rv_filepath'] = os.path.join(StarDirectory, StarConfig['RV']['rv_filepath'])
                Row['rv_file_exists'] = os.path.isfile(Row['rv_filepath'])
                Row['rvtrenddegree'] = float(StarConfig.get('RV', 'rvtrenddegree', fallback='nan'))
                if Row['rv_file_exists']:
                    RVs = pd.read_csv(Row['rv_filepath'])
                    Row['n_rv'] = len(RVs)
                    if 'inst' in RVs.columns:
                        Row['rv_instruments'] = '; '.join('{} ({})'.format(Inst, Count) for Inst, Count in RVs['inst'].value_counts().items())
            Row['has_planet_section'] = StarConfig.has_section('Planet')
        except Exception as Error:
            Row['config_error'] = ' '.join(str(Error).split())[:200]
        ConfigRows.append(Row)
    if (StarNumber + 1) % 5000 == 0:
        print("  {} star folders read".format(StarNumber + 1), flush=True)

Configs = pd.DataFrame(ConfigRows)
Results = pd.DataFrame(ResultRows, columns=['StarName', 'source_id', 'has_config', 'result_folder', 'run_pattern', 'models_finished', 'last_modified'])
ConfigCsv = os.path.join(DataParentDirectory, 'ConfigInventory_{}.csv'.format(Today))
ResultCsv = os.path.join(DataParentDirectory, 'ResultInventory_{}.csv'.format(Today))
Configs.to_csv(ConfigCsv, index=False)
Results.to_csv(ResultCsv, index=False)

print("configs: {} ({} unreadable, {} without an astrometry file); star folders without a config: {}".format(
    len(Configs), (Configs['config_error'] != '').sum(), (~Configs['astrometry_file_exists']).sum(), len(StarNames) - len(Configs)))
print("FILLER mass: {}; FILLER st_radv: {}; no st_radv: {}".format(Configs['mass_filler'].sum(), Configs['radv_filler'].sum(), Configs['st_radv'].isna().sum()))
print("[RV] section: {}; RV file found: {}; [Planet] section: {}".format(
    Configs['has_rv_section'].sum(), Configs['rv_file_exists'].sum(), Configs['has_planet_section'].sum()))
HasResult = Results['result_folder'] != ''
print("result folders: {} ({} with no finished model); star folders with none: {}".format(
    HasResult.sum(), (HasResult & (Results['models_finished'] == '')).sum(), (~HasResult).sum()))
print("Stars per run_pattern ([models finished]: folders), first and last date:")
for RunPattern, RunRows in Results[HasResult].groupby('run_pattern'):
    print("  {}: {} stars; {}; {} to {}".format(
        RunPattern, RunRows['StarName'].nunique(),
        ', '.join('[{}]: {}'.format(Models, Count) for Models, Count in RunRows['models_finished'].value_counts().items()),
        RunRows['last_modified'].min(), RunRows['last_modified'].max()))
print("Wrote {} and {}".format(ConfigCsv, ResultCsv))
