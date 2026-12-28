#!/bin/bash
#SBATCH --job-name=GaiaDR4Fit                  ## Name (SubmitRun.py sets it to the star name)
#SBATCH --mail-type=NONE                  ## Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3                 ## One CPU per NUTS chain (Nchains = 3 in xo_Astrometry.py)
#SBATCH --mem-per-cpu=8G                 ## Memory per CPU
#SBATCH --time=12:00:00                  ## Max walltime, for all models of one star
#SBATCH --output ./SLURMResults/%x.o%j                  ## Output filename
#SBATCH --error ./SLURMResults/%x.e%j                   ## Error filename

## One star of a batch run: downloads its Bhumi .h5 file if the config names
## one that is missing (DownloadOneBhumiH5.py), then runs
## xo_Astrometry.py --Analysis <Analysis> for it (a comma list of models, no spaces).
## Submitted by SubmitRun.py from Code/BatchRuns (the next star is queued from
## there too); the fit runs in Code/. Arguments, all from SubmitRun.py:
##   $1 star index (0-based line of the star list)
##   $2 number of stars run at once (SimJobs)
##   $3 star list (Results/<RunName>/Submitted_<time>.txt), one line per star:
##      StarName Analysis ResultFolder FinalModel
##   $4 RunName
##   $5 GuessOrbit (True or False)
##   $6 DeriveKfromA0 (True or False); True when missing, as in jobs submitted before it was added
## Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 15; DeriveKfromA0 by Claude AI Opus 5.6 2026 December 28

StarIndex=$1
SimJobs=$2
StarListFile=$3
RunName=$4
GuessOrbit=$5
DeriveKfromA0=${6:-True}

time_start=`date '+%T%t%d_%h_06'`

# Queue the next star of this job's sequence (star index + SimJobs) first. It
# waits until this job ends, however it ends (finished, failed, out of time or
# memory), so one bad star does not stop the stars after it.
NextIndex=$((StarIndex + SimJobs))
MaxIndex=$(($(grep -c . $StarListFile) - 1))
if [[ $NextIndex -le $MaxIndex ]]
then
    NextStarName=$(sed -n "$((NextIndex + 1))p" $StarListFile | awk '{print $1}')
    sbatch --dependency=afterany:$SLURM_JOB_ID --job-name=$NextStarName BatchFit.sh $NextIndex $SimJobs $StarListFile $RunName $GuessOrbit $DeriveKfromA0
fi

read StarName Analysis ResultName FinalModel <<< "$(sed -n "$((StarIndex + 1))p" $StarListFile)"
SourceId=${StarName#GaiaDR4_}

echo ------------------------------------------------------
echo SBATCH: job name is $SLURM_JOB_NAME
echo SBATCH: job identifier is $SLURM_JOBID
echo SBATCH: sbatch is running on host $SLURM_SUBMIT_HOST
echo SBATCH: executing queue is $SLURM_JOB_PARTITION
echo SBATCH: working directory is $SLURM_SUBMIT_DIR
echo SBATCH: node list is $SLURM_JOB_NODELIST
echo Star $StarIndex of 0-$MaxIndex: $StarName, run $RunName, --Analysis $Analysis --DeriveKfromA0 $DeriveKfromA0
echo ------------------------------------------------------

module purge

source /home/skanodia/miniconda3/etc/profile.d/conda.sh
conda deactivate
conda deactivate
conda activate /home/skanodia/conda_env/xo2
cd /home/skanodia/resgroupdir/pyGaiafits/Code

echo "CONDA_PREFIX: $CONDA_PREFIX"
echo "Python executable: $(which python)"

# A theano compile directory per job: jobs sharing ~/.theano wait on each
# other's compile lock
TheanoCompileDirectory=/tmp/theano_$SLURM_JOB_ID
export THEANO_FLAGS="base_compiledir=$TheanoCompileDirectory"

# Star folder and config, from DataParentDirectory in Config.py
DataParentDirectory=$(python -c "from Config import DataParentDirectory; print(DataParentDirectory)")
StarDirectory=$DataParentDirectory/$StarName
ConfigFile=$StarDirectory/${StarName}_config.txt

# A star whose last model's ChainSummary already exists is skipped
if [[ -f $StarDirectory/$ResultName/ChainSummary_${FinalModel}_$ResultName.csv ]]
then
    echo Already done: $ResultName
elif [[ ! -f $ConfigFile ]]
then
    echo "No config $ConfigFile: run PrepareRun.py first; not fitted"
else
    # The astrometry file named in the config, relative to the star folder
    # unless absolute (as xo_Astrometry.py reads it)
    AstrometryFile=$(python -c "import configparser, os, sys; Config = configparser.ConfigParser(); Config.read(sys.argv[1]); print(os.path.join(sys.argv[2], Config['Astrometry']['astrometry_filepath']))" $ConfigFile $StarDirectory)
    if [[ ! -f $AstrometryFile && $(basename $AstrometryFile) == gaia_dr4_${SourceId}.h5 ]]
    then
        echo "Downloading $AstrometryFile from Bhumi"
        python BatchRuns/DownloadOneBhumiH5.py $SourceId $AstrometryFile
    fi
    if [[ -f $AstrometryFile ]]
    then
        python xo_Astrometry.py --StarName $StarName --RunName $RunName --Analysis $Analysis --GuessOrbit $GuessOrbit --DeriveKfromA0 $DeriveKfromA0
    else
        echo "No astrometry file $AstrometryFile: not fitted"
    fi
fi

rm -rf $TheanoCompileDirectory

time_end=`date '+%T%t%d_%h_06'`
echo ------------------------------------------------------
echo Started at: $time_start
echo Ended at: $time_end
seff $SLURM_JOBID
echo ------------------------------------------------------
echo Job ends
