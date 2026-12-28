#!/bin/bash
#SBATCH --job-name=astroG208_45                  ## Name
#SBATCH --mail-type=NONE                  ## Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --ntasks=3                       ## CPUs needed
#SBATCH --mem-per-cpu=32G                ## Memory per CPU
#SBATCH --time=12:00:00                  ## Max walltime allowed on open allocation
#SBATCH --mail-type=ALL
#SBATCH --mail-user=skanodia@carnegiescience.edu
#SBATCH --output ./SLURMResults/%x.o%j                  ## Output filename
#SBATCH --error ./SLURMResults/%x.e%j                   ## Error filename

## Need to load Python and Anaconda separately in RHEL 7. 


time_start=`date '+%T%t%d_%h_06'`
  

echo ------------------------------------------------------
echo SBATCH: job name is $SLURM_JOB_NAME
echo SBATCH: job identifier is $SLURM_JOBID
echo SBATCH: sbatch is running on host $SLURM_SUBMIT_HOST
echo SBATCH: executing queue is $SLURM_JOB_PARTITION
echo SBATCH: working directory is $SLURM_SUBMIT_DIR
echo SBATCH: node list is $SLURM_JOB_NODELIST
echo ------------------------------------------------------


module purge

source /home/skanodia/miniconda3/etc/profile.d/conda.sh 
conda deactivate
conda deactivate
conda activate /home/skanodia/conda_env/xo2
cd /home/skanodia/resgroupdir/pyGaiafits/Code

echo "CONDA_PREFIX: $CONDA_PREFIX"
echo "Python executable: $(which python)"
echo "Using $(srun -n1 hostname) for rank 0"

# --Analysis: the models to fit besides Single (which always runs first),
# comma-separated, no spaces: Accel, Binary, BinaryRV, AccelBinary,
# AccelBinaryRV. Left out (or Single), only Single is fitted. Examples:
#   --Analysis Accel                    Single, Accel
#   --Analysis Accel,Binary,AccelBinary Single, Accel, Binary, AccelBinary
#   --Analysis BinaryRV,AccelBinaryRV   Single, BinaryRV, AccelBinaryRV
# The astrometry and RV files are read from Data/<StarName>/<StarName>_config.txt
# (astrometry_filepath in [Astrometry], rv_filepath in [RV]), not from the command line.

#python xo_Astrometry.py --StarName "GaiaBH3" --Analysis "BinaryRV"

python xo_Astrometry.py --StarName Gaia4 --RunName TestDefault

#python xo_Astrometry.py --StarName GaiaDR4_1518564478676515712 --RunName v2_BinaryRV --Analysis BinaryRV

python xo_Astrometry.py --StarName GaiaDR4_2079073928612821760 --RunName RefactorTest --Analysis Accel,Binary,AccelBinary


time_end=`date '+%T%t%d_%h_06'`
echo ------------------------------------------------------
echo Started at: $time_start
echo Ended at: $time_end
seff $SLURM_JOBID
echo ------------------------------------------------------
echo Job ends

