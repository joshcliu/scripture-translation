#!/usr/bin/env bash
# Run from the project root on four available GPUs with the chapter-safe backbone complete.
set -euo pipefail
export HF_HOME="$PWD/hf-cache" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
work=results/wording-decisions
backbone=runs/wording-01-common
checkpoint=$("$py" -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); s=json.loads((p/"run.json").read_text()); assert s["complete"]; print(p/s["best_checkpoint"])' "$backbone")

wait_for_workers() {
    local status=0 pid
    for pid in "$@"; do wait "$pid" || status=1; done
    return "$status"
}

continue_training() {
    local arm=$1 devices=$2 dest="runs/wording-01-$1"
    if [[ -e "$dest/run.json" ]]; then
        "$py" -c 'import json,sys; assert json.load(open(sys.argv[1]))["complete"]' "$dest/run.json"
    else
        CUDA_VISIBLE_DEVICES="$devices" "$py" -m torch.distributed.run --standalone --nproc-per-node=2 \
            scripts/train_full_sft.py --data "$work/data" --format marked-original --model "$checkpoint" \
            --paired-curriculum "$work/curriculum.json" --curriculum-arm "$arm" \
            --epochs 2 --lr 0.000004 --tokens-per-gpu 2400 --output "$dest" > "$work/train-$arm.log" 2>&1
    fi
    CUDA_VISIBLE_DEVICES="${devices%%,*}" "$py" scripts/wording_decisions.py qwen --run "$dest" --name "$arm" > "$work/infer-$arm.log" 2>&1
}

CUDA_VISIBLE_DEVICES=0 "$py" scripts/wording_decisions.py qwen --run "$backbone" --name common > "$work/draft.log" 2>&1
continue_training ordinary 0,1 &
pid1=$!
continue_training decisions 2,3 &
pid2=$!
wait_for_workers "$pid1" "$pid2"
editor_shard() {
    local stage=$1 shard=$2 device=$3
    CUDA_VISIBLE_DEVICES="$device" "$py" scripts/wording_decisions.py "$stage" --shard "$shard" > "$work/$stage-$shard.log" 2>&1
}

# The third continuation uses two devices while Gemma scores the choice prompts on the other two.
continue_training choices 0,1 &
pid3=$!
(editor_shard choice 0 2 && editor_shard choice 2 2) &
pid4=$!
(editor_shard choice 1 3 && editor_shard choice 3 3) &
pid5=$!
wait_for_workers "$pid3" "$pid4" "$pid5"
"$py" scripts/wording_decisions.py choice
pids=()
for gpu in 0 1 2 3; do
    editor_shard edit "$gpu" "$gpu" &
    pids+=("$!")
done
wait_for_workers "${pids[@]}"
"$py" scripts/wording_decisions.py edit

"$py" scripts/score_wording_decisions.py ballot
pids=()
for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$gpu" "$py" scripts/score_wording_decisions.py judge --shard "$gpu" > "$work/judge-$gpu.log" 2>&1 &
    pids+=("$!")
done
wait_for_workers "${pids[@]}"
"$py" scripts/score_wording_decisions.py judge
"$py" scripts/score_wording_decisions.py score
