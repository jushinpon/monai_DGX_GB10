#!/bin/bash
#SBATCH --job-name=monai_test
#SBATCH --partition=spark
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=monai.log
##SBATCH --error=monai.err
#SBATCH --export=ALL

set -euo pipefail

# -----------------------------
# Load conda and activate env
# -----------------------------
source /home/opt_arm/anaconda3/etc/profile.d/conda.sh
conda activate monai_sm121

# -----------------------------
# MONAI / CUDA environment
# -----------------------------
export ENV_DIR=/home/opt_arm/anaconda3/envs/monai_sm121
export BUILD_MONAI=1
export CUDA_HOME=/home/opt_arm/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$ENV_DIR/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="$ENV_DIR/lib:${LIBRARY_PATH:-}"

# Optional CPU threading control
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

# -----------------------------
# Debug info
# -----------------------------
echo "========== Job Info =========="
echo "HOSTNAME=$HOSTNAME"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
echo "ENV_DIR=$ENV_DIR"
echo "CUDA_HOME=$CUDA_HOME"
echo "BUILD_MONAI=$BUILD_MONAI"
echo "Python=$(which python)"
echo "nvcc=$(which nvcc || true)"
echo "=============================="

nvidia-smi || true

# -----------------------------
# Quick environment check
# -----------------------------
python - <<'PY'
import torch, monai
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
    print("arch_list:", torch.cuda.get_arch_list())
print("monai:", monai.__version__)
monai.config.print_config()
PY

# -----------------------------
# Run your MONAI script
# -----------------------------
python ./monai_synthetic_seg_example.py