#!/usr/bin/env bash
#SBATCH --job-name=protgnn
#SBATCH --array=0-35%4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-protgnn-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

datasets=(bbbp MUTAG Graph-SST2 hiv BA_2Motifs BA_shapes)
models=(GCN GIN GAT)
variants=(Original ProtGNN)
tasks=()
for dataset in "${datasets[@]}"; do
    for model in "${models[@]}"; do
        for variant in "${variants[@]}"; do
            # before: skipped the BA-Shapes GIN and GAT ProtGNN tasks.
            tasks+=("$dataset $model $variant")  # after: both variants for every backbone
        done
    done
done

if [[ ${1:-} == --list ]]; then
    for i in "${!tasks[@]}"; do
        printf '%2s  %s\n' "$i" "${tasks[i]}"
    done
    exit 0
fi

task_id=${SLURM_ARRAY_TASK_ID:-${1:-}}
if [[ ! $task_id =~ ^(0|[1-9][0-9]*)$ ]] || (( task_id >= ${#tasks[@]} )); then
    printf 'Set a valid Slurm array index or use --list to view tasks.\n' >&2
    exit 2
fi

read -r dataset model variant <<< "${tasks[task_id]}"
data_dir=${PROTGNN_DATA_DIR:-"$PWD/datasets"}
results_dir=${PROTGNN_RESULTS_DIR:-"$PWD/Results_rosa"}
max_epochs=${PROTGNN_MAX_EPOCHS:-500}
if [[ ! -f "$data_dir/$dataset/processed/data.pt" ]]; then
    printf 'Missing data file: %s/%s/processed/data.pt\n' "$data_dir" "$dataset" >&2
    exit 1
fi

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
python_bin=${PROTGNN_PYTHON:-python}
if [[ ${PROTGNN_REQUIRE_CUDA:-0} == 1 ]]; then
    "$python_bin" -B -c 'import torch; assert torch.cuda.is_available(), "CUDA was requested but is unavailable"'
fi

exec "$python_bin" -B -u Results/run_experiments.py \
    --dataset "$dataset" --model "$model" --variants "$variant" \
    --seeds 1 2 3 --max-epochs "$max_epochs" \
    --data-dir "$data_dir" --results-dir "$results_dir"
