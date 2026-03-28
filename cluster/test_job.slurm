#!/bin/bash
# =============================================================================
# Argus — Phase 0 SLURM Test Job
# cluster/test_job.slurm
#
# PURPOSE: Validate that the Purdue cluster can execute a job and return output.
#          This is a Phase 0 gate requirement — no actual training is done here.
#
# SUBMIT:
#   sbatch cluster/test_job.slurm
#
# CHECK:
#   squeue -u $USER
#   cat cluster/output/argus_phase0_test_<JOBID>.log
#
# SUCCESS CRITERIA:
#   The log file ends with "ARGUS PHASE 0 CLUSTER TEST: PASS"
# =============================================================================

#SBATCH --job-name=argus_phase0_test
#SBATCH --output=cluster/output/argus_phase0_test_%j.log
#SBATCH --error=cluster/output/argus_phase0_test_%j.err
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --partition=standby          # Use standby queue for short test jobs
# Uncomment and set your Purdue account if required:
# #SBATCH --account=your_allocation

echo "================================================================"
echo "ARGUS Phase 0 Cluster Validation Job"
echo "================================================================"
echo "Job ID:       $SLURM_JOB_ID"
echo "Node:         $(hostname)"
echo "Date:         $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "Working dir:  $(pwd)"
echo "================================================================"

# Python environment check
echo ""
echo "--- Python Environment ---"
python3 --version || { echo "FAIL: python3 not found"; exit 1; }

# Load modules if required by Purdue cluster (uncomment as needed)
# module load anaconda/2024.02
# module load cuda/12.1

# Activate virtual environment if it exists
if [ -d ".venv" ]; then
    source .venv/bin/activate
    echo "Virtual environment activated: $(which python3)"
else
    echo "No .venv found — using system Python"
fi

echo ""
echo "--- Package Availability Check ---"
python3 -c "
import sys
packages = ['duckdb', 'pandas', 'pyarrow', 'yaml', 'structlog']
for pkg in packages:
    try:
        mod = __import__(pkg)
        ver = getattr(mod, '__version__', '?')
        print(f'  OK: {pkg} ({ver})')
    except ImportError as e:
        print(f'  MISSING: {pkg} — {e}')
        sys.exit(1)
print('All packages available.')
"
PYTHON_STATUS=$?

echo ""
echo "--- File System Check ---"
if [ -d "data/raw/cold" ]; then
    echo "  OK: data/raw/cold directory exists"
else
    echo "  WARN: data/raw/cold not found — run scripts/init_storage.py first"
fi

if [ -f "config/budget.yaml" ]; then
    echo "  OK: config/budget.yaml exists"
else
    echo "  FAIL: config/budget.yaml missing"
    PYTHON_STATUS=1
fi

echo ""
echo "--- Compute Node Specs ---"
echo "CPU cores available: $(nproc)"
python3 -c "
import os
cpu_count = os.cpu_count()
print(f'os.cpu_count(): {cpu_count}')
try:
    import torch
    print(f'PyTorch: {torch.__version__}')
    print(f'CUDA available: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'GPU: {torch.cuda.get_device_name(0)}')
        print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
except ImportError:
    print('PyTorch not installed — install before training phase')
"

echo ""
echo "--- Memory ---"
free -h 2>/dev/null || vm_stat 2>/dev/null | head -5

echo ""
echo "================================================================"
if [ $PYTHON_STATUS -eq 0 ]; then
    echo "ARGUS PHASE 0 CLUSTER TEST: PASS"
    echo "Record this Job ID in Phase 0 gate documentation: $SLURM_JOB_ID"
else
    echo "ARGUS PHASE 0 CLUSTER TEST: FAIL (see errors above)"
    exit 1
fi
echo "================================================================"
