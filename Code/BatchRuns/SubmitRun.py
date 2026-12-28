"""
Submit a batch run: one SLURM job per star (BatchFit.sh, 3 CPUs for the 3
NUTS chains). Stars already finished or with a job in squeue are left out,
so this can be rerun at any time to retry the stars that ended unfinished.
The first SimJobs stars are submitted now and job k queues star k + SimJobs
behind itself, so at most SimJobs stars run at once.

Usage:  python SubmitRun.py <RunName>     (after PrepareRun.py --write; asks before submitting)

The stars submitted are written to Results/<RunName>/Submitted_<time>.txt,
which their jobs read, so a later submission never changes the list of jobs
already running. SLURM logs go to Code/BatchRuns/SLURMResults/.

Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 15; DeriveKfromA0 by Claude AI Opus 5.6 2026 December 28
"""

import os, sys, time, getpass
import subprocess

from BatchCommon import pwd, DataParentDirectory, ReadRun

Run = ReadRun(sys.argv[1])
if not os.path.isfile(Run['StarListFile']):
    sys.exit("No star list {}: run PrepareRun.py {} --write first".format(Run['StarListFile'], Run['RunName']))
with open(Run['StarListFile']) as StarList:
    StarLines = [Line.split() for Line in StarList if Line.strip()]

QueueOutput = subprocess.run(['squeue', '-u', getpass.getuser(), '--noheader', '-o', '%j'],
                             stdout=subprocess.PIPE, universal_newlines=True).stdout
QueuedStars = set(QueueOutput.split())
Finished = [Line for Line in StarLines if os.path.isfile(os.path.join(DataParentDirectory, Line[0], Line[2],
                                                                      'ChainSummary_{}_{}.csv'.format(Line[3], Line[2])))]
Queued = [Line for Line in StarLines if Line[0] in QueuedStars and Line not in Finished]
ToSubmit = [Line for Line in StarLines if Line not in Finished and Line not in Queued]

print("Run {}: {} stars; {} finished, {} in squeue, {} to submit".format(
    Run['RunName'], len(StarLines), len(Finished), len(Queued), len(ToSubmit)))
for Analysis in sorted({Line[1] for Line in ToSubmit}):
    print("  --Analysis {}: {} stars".format(Analysis, sum(Line[1] == Analysis for Line in ToSubmit)))
print("--GuessOrbit {} --DeriveKfromA0 {}".format(Run['GuessOrbit'], Run['DeriveKfromA0']))
JobsNow = min(Run['SimJobs'], len(ToSubmit))
if JobsNow == 0 or input("Submit {} jobs now, {} queued behind them? [y/N] ".format(JobsNow, len(ToSubmit) - JobsNow)).strip().lower() != 'y':
    sys.exit("Nothing submitted")

SubmitListFile = os.path.join(Run['RunDirectory'], 'Submitted_{}.txt'.format(time.strftime('%Y%m%d_%H%M%S')))
with open(SubmitListFile, 'w') as SubmitList:
    SubmitList.write("\n".join(" ".join(Line) for Line in ToSubmit) + "\n")
os.makedirs(os.path.join(pwd, 'SLURMResults'), exist_ok=True)
for StarIndex in range(JobsNow):
    subprocess.call(['sbatch', '--job-name=' + ToSubmit[StarIndex][0], 'BatchFit.sh', str(StarIndex), str(Run['SimJobs']),
                     SubmitListFile, Run['RunName'], Run['GuessOrbit'], Run['DeriveKfromA0']], cwd=pwd)
print("Submitted {} jobs; star list {}".format(JobsNow, SubmitListFile))
