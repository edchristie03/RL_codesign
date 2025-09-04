#!/bin/bash
#PBS -l select=1:ncpus=8:mem=64gb
#PBS -l walltime=72:00:00
#PBS -N Random_Sample_Reach_Large_Seed_46_103050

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

cd pymunk_experiments_tunnel_LARGE/Co-design/Other/Random_Sampling

python random_sample_size_performance.py --seed 46 --sample-sizes 10 30 50 --ID 25
