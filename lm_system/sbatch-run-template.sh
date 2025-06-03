#!/bin/bash
#SBATCH --job-name=lm-sys-train
#SBATCH --gres=gpu:ampere:1
#SBATCH --mem=64g
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/log-lm-system-%j.log
#SBATCH --container-image=registry.webis.de/code-teaching/projects/project-lm-ss25:0.0.1

# TODO enter command to run
python3 cli.py ...