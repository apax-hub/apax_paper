#!/bin/bash
#
#SBATCH --job-name=perfrormance
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#       --mail-user='your E-Mail address'
#SBATCH -n 48
#SBATCH --mem-per-cpu=3000M
#       --gres=scratch:1000
#SBATCH --time=10:00:00
#SBATCH --gres=gpu:1
#SBATCH --signal=B:USR1@600
#
########################################################################
# Define functions of the SLURM script                                 #
########################################################################
#
# define the handler function
# note that this is not executed here, but rather when the associated signal USR1 is sent
backup_function()
{
	echo "  "
	echo 'Walltime exceeded! All files will be copied back to the results folder...'
    echo " "
    echo "### Copying back tgz-archive of results to SLURM_SUBMIT_DIR ..."
    echo " "
    mkdir -vp "${SLURM_SUBMIT_DIR}" # if submit dir has been deleted or moved away
    echo "Creating result tgz-file '${SLURM_SUBMIT_DIR}/${JOB_WORK_DIR}.tgz' ..."
    cd "${TMP_BASE_DIR}"
    tar -zcvf "${SLURM_SUBMIT_DIR}/${JOB_WORK_DIR}.tgz" "${JOB_WORK_DIR}" \
    || { echo "ERROR: Failed to create tgz-file. Please cleanup TMP_WORK_DIR '$TMP_WORK_DIR' on host '$HOSTNAME' manually (if not done automatically by queueing system)."; exit 102; }
    echo "Backup of TMP_WORK_DIR was created at $(date)"
    echo "  "
	echo "  "
	echo "### Final cleanup: Remove TMP_WORK_DIR ..."
	echo "  "
    # Remove TMP_WORK_DIR ...
    rm -rvf "${TMP_WORK_DIR}"
    # Remove temporary work directory
    if test -z "$SLURM_JOB_NUM_NODES " -o "$SLURM_JOB_NUM_NODES" = "1"; then
      rm -rvf "${TMP_WORK_DIR}"
    fi
	echo "END_TIME             = `date +'%y-%m-%d %H:%M:%S %s'`"
	echo "  "
    exit
}
############################################################################


start=$(date +%s)

echo " "
echo "### Setting up shell environment and defaults for environment vars ..."
echo " "
# Reset all language and locale dependencies (write floats with a dot "."):
unset LANG; export LC_ALL="C"
# Disable all external multi-threading => MPI is in control
export MKL_NUM_THREADS=1; export OMP_NUM_THREADS=1
# Define fallbacks and "sanitize" important environment variables:
export USER="${USER:=`logname`}"
export SLURM_JOB_ID="${SLURM_JOB_ID:=`date +%s`}"
export SLURM_SUBMIT_DIR="${SLURM_SUBMIT_DIR:=`pwd`}"
export SLURM_JOB_NAME="${SLURM_JOB_NAME:=`basename "$0"`}"
export SLURM_JOB_NAME="${SLURM_JOB_NAME//[^a-zA-Z0-9._-]/_}"
export SLURM_JOB_NUM_NODES="${SLURM_JOB_NUM_NODES:=1}"
export SLURM_CPUS_ON_NODE="${SLURM_CPUS_ON_NODE:=1}"
export SLURM_NTASKS="${SLURM_NTASKS:=1}"
# Increase stack limit to 200M per MPI process (10M system default not sufficient):
ulimit -s 200000

echo " "
echo "### Printing basic job infos to stdout ..."
echo " "
echo "START_TIME             = `date +'%y-%m-%d %H:%M:%S %s'`"
echo "HOSTNAME               = ${HOSTNAME}"
echo "USER                   = ${USER}"
echo "SLURM_JOB_NAME         = ${SLURM_JOB_NAME}"
echo "SLURM_JOB_ID           = ${SLURM_JOB_ID}"
echo "SLURM_SUBMIT_DIR       = ${SLURM_SUBMIT_DIR}"
echo "SLURM_JOB_NUM_NODES    = ${SLURM_JOB_NUM_NODES}"
echo "SLURM_CPUS_ON_NODE     = ${SLURM_CPUS_ON_NODE}"
echo "SLURM_NTASKS           = ${SLURM_NTASKS}"
echo "SLURM_JOB_NODELIST     = ${SLURM_JOB_NODELIST}"
echo "---------------- ulimit -a -S ----------------"
ulimit -a -S
echo "---------------- ulimit -a -H ----------------"
ulimit -a -H
echo "----------------------------------------------"

echo " "
echo "### Creating TMP_WORK_DIR directory and changing to it ..."
echo " "
# Single-node jobs => use "${SCRATCH}" as base
# Multi-node jobs  => use "$SLURM_SUBMIT_DIR" (assuming that job has been
#                     submitted from within a workspace area)
# NEVER EVER calculate in your home directory.
if test -z "$SLURM_JOB_NUM_NODES" -o "$SLURM_JOB_NUM_NODES" = "1"; then
  if test -n "${SCRATCH}" -a -e "${SCRATCH}" -a -d "${SCRATCH}" -a "${SCRATCH}" != "/scratch" -a "${SCRATCH}" != "/tmp" -a "${SCRATCH}" != "/ramdisk"; then
    TMP_BASE_DIR="${SCRATCH:=/tmp/${USER}}"
  else
    TMP_BASE_DIR="${TMPDIR:=/tmp/${USER}}"
  fi
else
  # In case of 2 or more nodes, use a common scratch dir available on all nodes:
  TMP_BASE_DIR="$SLURM_SUBMIT_DIR"
fi
JOB_WORK_DIR="${SLURM_JOB_NAME}.${SLURM_JOB_ID%%.*}.$(date +%y%m%d_%H%M%S)"
TMP_WORK_DIR="${TMP_BASE_DIR}/${JOB_WORK_DIR}"
echo "TMP_BASE_DIR           = ${TMP_BASE_DIR}"
echo "JOB_WORK_DIR           = ${JOB_WORK_DIR}"
echo "TMP_WORK_DIR           = ${TMP_WORK_DIR}"
mkdir -vp "${TMP_WORK_DIR}"
cd "${TMP_WORK_DIR}"

echo " "
echo "### Loading software module:"
echo " "

source ~/.bashrc
conda activate ips-apax
module load chem/cp2k/7.1

echo " "
echo "### Copying input files to TMP_WORK_DIR:"
echo " "
cp -r -v ${SLURM_SUBMIT_DIR}/* .
cp -r -v ${SLURM_SUBMIT_DIR}/.git .
cp -r -v ${SLURM_SUBMIT_DIR}/.dvc .

echo " "
echo "### Running application ..."
echo "###Edit at will "

trap backup_function USR1
export IPSUITE_CP2K_SHELL="mpirun -n ${SLURM_NTASKS} cp2k_shell.psmp"

# time $MOLPRO_BIN_DIR/molpro.exe mol.inp | tee molpro.out &
# time dvc repro | tee test.out &
# time apax train config.yaml | tee out &
# git init
# dvc init
python main.py > out
time paraffin --max-workers 3 --max-retries 3 | tee out &
wait


echo " "
echo "### Cleaning up files ... removing unnecessary scratch files ..."
echo " "
sleep 10 # Sleep some time so potential stale nfs handles can disappear
# Remarks:
# * PLEASE remove all not required files in this script.

echo " "
echo "### Copying back tgz-archive of results to SLURM_SUBMIT_DIR ..."
echo " "
mkdir -vp "${SLURM_SUBMIT_DIR}" # if submit dir has been deleted or moved away
echo "Creating result tgz-file '${SLURM_SUBMIT_DIR}/${JOB_WORK_DIR}.tgz' ..."
cd "${TMP_BASE_DIR}"
tar -zcvf "${SLURM_SUBMIT_DIR}/${JOB_WORK_DIR}.tgz" "${JOB_WORK_DIR}" \
  || { echo "ERROR: Failed to create tgz-file. Please cleanup TMP_WORK_DIR '$TMP_WORK_DIR' on host '$HOSTNAME' manually (if not done automatically by queueing system)."; exit 102; }
# Remarks:
# * Please include only those result files that are really required
#   for further steps. Everything else is a waste of disk space.

echo " "
echo "### Final cleanup: Remove TMP_WORK_DIR ..."
echo " "
cd "${TMP_BASE_DIR}"
rm -rvf "${TMP_WORK_DIR}"
echo "END_TIME               = `date +'%y-%m-%d %H:%M:%S %s'`"

end=$(date +%s)
echo " "
echo "### Calculate duration ..."
echo " "
diff=$[end-start]
if [ $diff -lt 60 ]; then
   echo "Runtime (approx.): '$diff' secs"
elif [ $diff -ge 60 ]; then
   echo 'Runtime (approx.): '$[$diff / 60] 'min(s) '$[$diff % 60] 'secs'
fi

