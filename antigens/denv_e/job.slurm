#!/bin/bash
#SBATCH --job-name=proteinmpnn_all_sites
#SBATCH --account=spe
#SBATCH --partition=gpu-a40
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=23:00:00
#SBATCH --mem=64G
#SBATCH -e proteinmpnn_all_sites.err
#SBATCH -o proteinmpnn_all_sites.out

bash proteinmpnn_all_sites.sh
