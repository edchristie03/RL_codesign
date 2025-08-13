#!/bin/bash
#PBS -l select=10:ncpus=8:mem=64gb
#PBS -l walltime=72:00:00
#PBS -N Tunel_Random_Sizes

module load Python/3.12.3-GCCcore-13.3.0


cd $PBS_O_WORKDIR

# 2) Create & activate the venv **inside** your repo
#python -m venv .venv
source .venv/bin/activate

# 3) Install your pip requirements
#pip install --upgrade pip
#pip install -r requirements.txt

# 4) Finally run your experiment
#    Make sure this exactly matches the path/casing of your package



cd pymunk_experiments_tunnel_multilinks/gripper2/discrete_control/Co-design/GA_direct_surrogate_NN

python random_sample_size_performance.py
