#!/bin/bash
#SBATCH --job-name=hermes_ensemble_ablation
#SBATCH --account=spe
#SBATCH --partition=gpu-a40
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=2-00:00:00
#SBATCH --mem=64G
#SBATCH --export=all
#SBATCH -e hermes_ensemble_ablation.err
#SBATCH -o hermes_ensemble_ablation.log

bash hermes_ensemble_ablation.sh
