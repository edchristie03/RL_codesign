#!/bin/bash
#PBS -l select=1:ncpus=8:mem=64gb
#PBS -l walltime=72:00:00
#PBS -N Scoop_BaseVSSurrogate
#PBS -j oe
#PBS -o ./Scoop_BaseVSSurrogate.log

# ==== 1. Load modules ====
module load Python/3.12.3-GCCcore-13.3.0
module load tools/prod
module load DMTCP/3.0.0-GCCcore-11.3.0

# ==== 2. Set DMTCP environment variables ====
export DMTCP_COORD_PORT=$(shuf -n 1 -i 20000-65535)
export DMTCP_COORD_HOST=$(hostname)
# Checkpoint every 115200 seconds = 32 hours
export DMTCP_CHECKPOINT_INTERVAL=115200
export DMTCP_CHECKPOINT_DIR=$PBS_O_WORKDIR/checkpoints
mkdir -p $DMTCP_CHECKPOINT_DIR

# ==== 3. Move to working directory ====
cd $PBS_O_WORKDIR
source .venv/bin/activate

cd pymunk_experiments_scoop/gripper2/discrete_control/Co-design/GA_direct_surrogate_NN

# ==== 4. Run with unbuffered Python output under DMTCP ====
dmtcp_launch python -u main.py

