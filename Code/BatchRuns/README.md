# BatchRuns

Batch fits of `xo_Astrometry.py`, one SLURM job per star. Run everything from `Code/BatchRuns`.

## A run

A run is one file, `Runs/<RunName>.ini`, plus the list of ids it names:

```ini
[Run]
StarIdFile = DR4Test_ids.txt   # one Gaia DR4 source_id per line, relative to Runs/
Analysis = Auto                # models besides Single (which always runs), see below; or Auto
GuessOrbit = True
DeriveKfromA0 = True           # optional: False samples K on its own (RV models)
SimJobs = 500                  # stars run at once
RVBank = CombinedRVs           # optional: RV bank folder (BuildRvBank.py output), absolute or relative to Data/
PeriodPriors = DR4Test_periods.csv   # optional: period range per star, relative to Runs/
```

`Analysis` is the `--Analysis` of `xo_Astrometry.py`: the models to fit besides Single, comma-separated, from Accel,
Binary, BinaryRV, AccelBinary and AccelBinaryRV (Binary+RV is read as BinaryRV), e.g. `Accel,Binary,AccelBinary`;
`Single`, the default, fits Single alone. `Auto` gives BinaryRV to stars whose config has an RV file and Binary to the rest. With an
RV model in the list, stars without RVs are skipped. The star list and the jobs get it as one word without spaces.

With `RVBank`, `PrepareRun.py --write` also copies each star's bank RVs to `Data/<StarName>/<StarName>_RVs.csv`
(instruments with fewer than `MinimumRVsPerInstrument` RVs dropped) and replaces or adds the `[RV]` section of its config
(`rv_filepath`, `rvtrenddegree = RVTrendDegree`); the rest of the config is kept. The settings and the stars left out
(`ExcludedFromRVFits`, GJ 876) are in `BatchCommon.py`. Stars without a bank file keep any `[RV]` section they have.

With `PeriodPriors`, a csv with columns `source_id`, `period_min` and `period_max` (days, other columns ignored),
`PrepareRun.py --write` puts a Uniform `pl_orbper` prior in the `[Planet]` section of each listed star's config, replacing
the one there. It limits both the orbit-grid search and the fit. Each star has one config, so **the prior stays for later
runs of that star** until it is changed; the `period_prior` column of the preparation table shows every star that has one.

`DeriveKfromA0 = False` samples the RV amplitude on its own. The result folder does not record it, so use a separate run name.

```bash
python PrepareRun.py DR4Test            # check: prints what it would do
python PrepareRun.py DR4Test --write    # configs for new stars, RV files and [RV] sections, star list, preparation table
python SubmitRun.py DR4Test             # asks, then submits; rerun any time to retry unfinished stars
python CompileRun.py DR4Test            # status of every star + MasterResults_DR4Test.csv
python CompileRun.py DR4Test --pdfs     # ... and copies the PDFs
```

Everything a run writes, apart from the fits themselves, goes to `pyGaiafits/Results/<RunName>/`:
`StarList_<RunName>.txt`, `Preparation_<RunName>.csv`, `Submitted_<time>.txt`, `MasterResults_<RunName>.csv`, `Pdfs/`.
The fits go to `Data/<StarName>/<RunName>_<StarName>/`. Runs made before 2026 December 31 have a prefix (`NSS_`, `NSS_wRV_`, `SSAccel_`, `SS_`) in front; `CompileRun.py` finds both.

## Compiling any set of stars

```bash
python CompileRun.py DR4Batch --all-stars                # every star folder with a DR4Batch result folder (all 31k)
python CompileRun.py DR4Batch --stars Candidates.txt --pdfs   # just these ids -> MasterResults_DR4Batch_Candidates.csv, Pdfs_Candidates/
```

These two need no `Runs/<RunName>.ini`, so they also work for runs made before this cleanup.

## Files

| File | What it does |
|---|---|
| `BatchCommon.py` | Settings that are the same for every run (master csv, Bhumi folder, filler values) and shared helpers |
| `Runs/` | One `<RunName>.ini` and its id list per run |
| `PrepareRun.py` | Makes a config for each new star, attaches the RV bank's RVs (with `RVBank`), and the star list, which gives each star its analysis |
| `SubmitRun.py` | Submits the jobs. Finished stars and stars already in squeue are skipped |
| `BatchFit.sh` | One star: queues the next star, downloads the .h5 if missing, runs the fit |
| `DownloadOneBhumiH5.py` | Bhumi download for `BatchFit.sh` (unchanged) |
| `CompileRun.py` | Per-star status (finished = the folder's PDF exists / running / pending / ended unfinished with the reason from the log / not started), the master csv and the PDFs |
| `Inventory.py` | All star folders: `ConfigInventory_<date>.csv` and `ResultInventory_<date>.csv` |
| `PackageResultPdfs.py` | Zips the best PDF per star for the planning sheet, from a `ResultInventory` csv (unchanged) |

Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 15
