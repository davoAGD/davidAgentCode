#!/bin/bash
#SBATCH --job-name=qwen_agent
#SBATCH --output=resultado_%j.log
#SBATCH --error=errores_%j.log
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --qos=job_gratis
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --mem=32G
#SBATCH --gpus-per-node=rtx4090:1

# Activar tu entorno de trabajo
source activate env_repair

# Ejecutar el script
python -u pipeline_benchmark.py