#!/bin/bash
#
#SBATCH --job-name=jax_perf
#SBATCH -t 24:00:00
#SBATCH -p dgx
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH -n 1
#SBATCH --signal=B:USR1@600
##SBATCH -N 2

# set SLURM parameters above!
#   -p for the SLURM queue (cpu, gpu, dgx)
#   -t for the total runtime of the job
#   --gres=gpus:N to allocate N GPUs per node
#   -n for the total number of ranks/tasks
#   -N for the number of ranks/tasks per node


TMPDIR=/data/scratch/ac140677/$SLURM_JOBID

########################################################################
# Define functions of the SLURM script                                 #
########################################################################
#
# define the handler function
# note that this is not executed here, but rather when the associated signal USR1 is sent
backup_function()
{
    echo "Job time limited amlost exceeded, copying backup!"
    cp * $SLURM_SUBMIT_DIR
    cd $SLURM_SUBMIT_DIR
    rm -rf $TMPDIR   
    exit
}
############################################################################


# load all modules and set other requirements
# module purge
# module load cuda/11.7
# conda init
# conda activate apax
nvidia-smi

# setup scratch

# mkdir $TMPDIR
# cp -r * $TMPDIR
# cd $TMPDIR

# trap backup_function USR1

# execute your code

# python print_devices.py
dvc repro
dvc repro --keep-going
# time dvc repro | tee out &
# wait

# clean up scratch
# cp -r * $SLURM_SUBMIT_DIR
# cd $SLURM_SUBMIT_DIR
# rm -rf $TMPDIR

exit 0