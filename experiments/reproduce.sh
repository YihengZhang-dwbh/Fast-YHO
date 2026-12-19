#!/usr/bin/env bash
# Run sequentially on a single device. A fresh output directory is mandatory.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to one GPU}"
case "$CUDA_VISIBLE_DEVICES" in *,*) echo "Expose one GPU" >&2; exit 2;; esac
project=${1:?Choose tiny, qwen, qwen-grid, qwen-long or decoder}
out=${2:?Choose a new output directory}
data=${DATA_DIR:-data}
case "$project" in
    tiny|qwen|qwen-grid|qwen-long|decoder) ;;
    *) echo "Unknown recipe" >&2; exit 2;;
esac
if [[ "$project" != tiny && ! -s "$data/openwebtext-100k_train.bin" ]]; then
    echo "Prepare the training file with python -m experiments.prepare --data $data" >&2
    exit 2
fi
if [[ "$project" == qwen-long || "$project" == qwen-grid ]]; then
    scout=${3:?Pass the completed qwen run directory}
    test -s "$scout/scout/step-4900.pt"
fi
mkdir -p "$(dirname "$out")"
mkdir "$out"
export PYTHONUNBUFFERED=1
exec > >(tee "$out/console.log") 2>&1
python -m experiments.check --device cuda
train() { python -m experiments.run "$@" --data "$data" --full; }
compare() { python -m experiments.report --muon "$1" --yho "$2" | tee "$2/comparison.json"; }

case "$project" in
    tiny)
        for arm in muon yho; do
            train tiny --arm "$arm" --out "$out/$arm"
        done
        compare "$out/muon" "$out/yho"
        ;;
    qwen|qwen-grid)
        if [[ "$project" == qwen ]]; then
            train qwen --phase scout --out "$out/scout"
            scout=$out
            eps=(.025)
        else
            eps=(.001 .002 .005 .010)
        fi
        for step in 1325 1750 2125 2750 3625 4400 4900; do
            parent="$scout/scout/step-$step.pt"
            if [[ "$project" == qwen ]]; then
                train qwen --phase pair --parent "$parent" --arm muon --out "$out/$step/muon"
            fi
            for e in "${eps[@]}"; do
                train qwen --phase pair --parent "$parent" --arm yho --epsilon "$e" --out "$out/$step/yho-$e"
                compare "$scout/$step/muon" "$out/$step/yho-$e"
            done
        done
        ;;
    qwen-long)
        parent="$scout/scout/step-4900.pt"
        train qwen --phase long --parent "$parent" --arm muon --out "$out/muon"
        for e in .025 .001; do
            train qwen --phase long --parent "$parent" --arm yho --epsilon "$e" --out "$out/yho-$e"
            compare "$out/muon" "$out/yho-$e"
        done
        train qwen --phase long --parent "$parent" --arm yho --epsilon .001 \
            --refresh --fork "$out/yho-.001" --out "$out/refresh"
        compare "$out/muon" "$out/refresh"
        ;;
    decoder)
        for arm in muon yho; do
            train decoder --arm "$arm" --stage 1 --out "$out/$arm-1"
        done
        compare "$out/muon-1" "$out/yho-1"
        for arm in muon yho; do
            train decoder --arm "$arm" --stage 2 --parent "$out/$arm-1/final.pt" --out "$out/$arm-2"
        done
        python -m experiments.report --muon "$out/muon-1" "$out/muon-2" \
            --yho "$out/yho-1" "$out/yho-2" | tee "$out/comparison.json"
        ;;
esac
