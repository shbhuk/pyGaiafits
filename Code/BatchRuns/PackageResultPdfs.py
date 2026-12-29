"""
Copy the pyGaiafits result PDF of each star's most complete finished run into zip files for upload, so that rows and
decks can be added to the "MasterGaiaDR4 Candidate Planning" sheet.

Usage (on the cluster, in Code/BatchRuns, next to MakeCandidatePackage.py; any env with pandas):
    python PackageResultPdfs.py <star list csv> <ResultInventory csv> [MaxPartMegabytes, default 120]
e.g.
    python PackageResultPdfs.py tracker_not_in_planning_sheet_2026-12-12.csv ResultInventory_20261212.csv

<star list csv> needs a column gaia_dr4_id (Gaia DR4 source_id, read as text). Its columns name and verdict_rev611, if
there, are copied into the manifest.
<ResultInventory csv> has StarName, source_id, result_folder, run_pattern, models_finished, last_modified.

Which run, per star (finished runs only):
    1. a star-specific joint astrometry + RV rerun: result folder starting NSS_wRV__ but not NSS_wRV__DR4JointRV_
       (e.g. NSS_wRV__DR4_RVs_nochiron_), with BinaryRV in models_finished; the newest by last_modified if several
    2. the batch joint fit NSS_wRV__DR4JointRV_<StarName>, with BinaryRV finished
    3. the astrometry-only batch fit NSS__DR4Batch_<StarName>, with Binary finished
Any other run (NSS__DR4Test_, NonSingleStar_..., unfinished runs) is not used. Edit RunRank to change the order.
If the chosen run has no PDF, the next one in this order is used, and the manifest says so.

PDF path: <DataParentDirectory>/<StarName>/<result_folder>/Plots_<result_folder>.pdf (as in MakeCandidatePackage.py).

Output, in this folder:
    ResultPdfs_<YYYYMMDD>_part<N>.zip   the PDFs under their own names, split so that no zip passes MaxPartMegabytes;
                                        every part also holds ResultPdfs_<YYYYMMDD>_manifest.csv
    ResultPdfs_<YYYYMMDD>_manifest.csv  one row per star: source_id, name, verdict, chosen run folder, PDF file, zip part,
                                        the other finished runs, and a note (fallback used, no run, no PDF)

Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 8
"""

import os, sys, datetime, zipfile
import pandas as pd

# Config.py (DataParentDirectory) is in Code/, one level up from BatchRuns/
pwd = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(pwd))
from Config import DataParentDirectory

StarListPath, InventoryPath = sys.argv[1], sys.argv[2]
MaxPartMegabytes = float(sys.argv[3]) if len(sys.argv) > 3 else 120.0
PackageName = 'ResultPdfs_' + datetime.date.today().strftime('%Y%m%d')


def RunRank(ResultFolder, ModelsFinished):
    """
    Preference of one run (lower is better), or None if the run is not to be used: 1 star-specific joint RV rerun,
    2 batch joint RV fit, 3 astrometry-only batch fit, each only when its binary model finished.

    Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 8
    """
    Finished = str(ModelsFinished) if pd.notna(ModelsFinished) else ''
    if ResultFolder.startswith('NSS_wRV__') and 'BinaryRV' in Finished:
        return 2 if ResultFolder.startswith('NSS_wRV__DR4JointRV_') else 1
    if ResultFolder.startswith('NSS__DR4Batch_') and 'Binary' in Finished.replace('BinaryRV', ''):
        return 3
    return None


def PdfPath(StarName, ResultFolder):
    """Path of the run's Plots PDF. Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 8"""
    return os.path.join(DataParentDirectory, StarName, ResultFolder, 'Plots_{}.pdf'.format(ResultFolder))


StarList = pd.read_csv(StarListPath, dtype={'gaia_dr4_id': str})
StarList['gaia_dr4_id'] = StarList['gaia_dr4_id'].str.strip()
Inventory = pd.read_csv(InventoryPath, dtype=str, low_memory=False)
Inventory = Inventory[Inventory['source_id'].isin(set(StarList['gaia_dr4_id']))].copy()
Inventory['rank'] = [RunRank(Folder, Models) for Folder, Models in zip(Inventory['result_folder'], Inventory['models_finished'])]
print('{} stars in the list, {} with any run in the inventory'.format(len(StarList), Inventory['source_id'].nunique()))

# ---------------------------------------------------------------- choose one PDF per star
Rows, Chosen = [], []
for Star in StarList.itertuples():
    Runs = Inventory[(Inventory['source_id'] == Star.gaia_dr4_id) & Inventory['rank'].notna()]
    Runs = Runs.sort_values(['rank', 'last_modified'], ascending=[True, False])
    Row = {'source_id': Star.gaia_dr4_id, 'name': getattr(Star, 'name', ''), 'verdict': getattr(Star, 'verdict_rev611', ''),
           'chosen_run': '', 'pdf_file': '', 'zip_part': '', 'other_finished_runs': '', 'note': ''}
    if len(Runs) == 0:
        Row['note'] = 'no finished run in the inventory'
    for Position, Run in enumerate(Runs.itertuples()):
        Path = PdfPath(Run.StarName, Run.result_folder)
        if os.path.isfile(Path):
            Row.update({'chosen_run': Run.result_folder, 'pdf_file': os.path.basename(Path)})
            if Position > 0:
                Row['note'] = 'no PDF for {}; used the next run'.format(Runs['result_folder'].iloc[0])
            Chosen.append((len(Rows), Path))
            break
    else:
        if len(Runs) > 0:
            Row['note'] = 'no PDF found for any finished run (first looked for {})'.format(PdfPath(Runs['StarName'].iloc[0], Runs['result_folder'].iloc[0]))
    Row['other_finished_runs'] = '; '.join(Folder for Folder in Runs['result_folder'] if Folder != Row['chosen_run'])
    Rows.append(Row)

# ---------------------------------------------------------------- zip in parts of at most MaxPartMegabytes
Part, PartBytes, Parts = 1, 0, {}
for RowIndex, Path in Chosen:
    Size = os.path.getsize(Path)
    if PartBytes > 0 and PartBytes + Size > MaxPartMegabytes * 1e6:
        Part, PartBytes = Part + 1, 0
    Parts.setdefault(Part, []).append(Path)
    Rows[RowIndex]['zip_part'] = Part
    PartBytes += Size

Manifest = pd.DataFrame(Rows)
ManifestName = '{}_manifest.csv'.format(PackageName)
Manifest.to_csv(os.path.join(pwd, ManifestName), index=False)
for Part, Paths in Parts.items():
    ZipPath = os.path.join(pwd, '{}_part{}.zip'.format(PackageName, Part))
    with zipfile.ZipFile(ZipPath, 'w', compression=zipfile.ZIP_STORED) as Archive:      # PDFs are already compressed
        Archive.write(os.path.join(pwd, ManifestName), ManifestName)
        for Path in Paths:
            Archive.write(Path, os.path.basename(Path))
    print('Wrote {} ({} PDFs, {:.0f} MB)'.format(ZipPath, len(Paths), os.path.getsize(ZipPath) / 1e6))

print('{} stars: {} PDFs packed ({} from a joint RV fit), {} without a PDF'.format(
    len(Manifest), len(Chosen), int(Manifest['chosen_run'].str.startswith('NSS_wRV__').sum()), int((Manifest['pdf_file'] == '').sum())))
print(Manifest.loc[Manifest['note'] != '', ['source_id', 'name', 'note']].to_string(index=False))
