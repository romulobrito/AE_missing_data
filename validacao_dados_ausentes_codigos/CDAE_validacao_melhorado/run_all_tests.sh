#!/bin/bash
# Legacy exploratory protocol (30/30/40% masking, random split).
# Not the publication protocol. Explicit opt-in and unique outputs only.
set -euo pipefail

if [[ "${ALLOW_LEGACY_EXPLORATORY:-0}" != "1" || "${PUBLICATION_STRICT:-0}" == "1" ]]; then
    echo "Legacy exploratory runner disabled. Use run_complete_pipeline.sh for publication." >&2
    exit 2
fi
: "${DATA_FILE:?Set DATA_FILE to an authorized dataset}"
: "${FEATURE_CONFIG:?Set FEATURE_CONFIG to a training-derived feature configuration}"
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$BASE_DIR/testes"
RUN_DIR="$(mktemp -d "$BASE_DIR/testes/legacy_exploratory_XXXXXX")"
echo "Exploratory results: $RUN_DIR"
for mechanism in MCAR MAR MNAR; do
    rate=0.3
    extra=()
    if [[ "$mechanism" == "MNAR" ]]; then
        rate=0.4
    elif [[ "$mechanism" == "MAR" ]]; then
        extra=(--downstream_experiment --downstream_missing_pct 0.3 --downstream_recall_target 0.8 --downstream_label_percentile 80.0)
    fi
    python "$BASE_DIR/teste_controlado_cdae_v2.py" \
        --data "$DATA_FILE" --feature_config "$FEATURE_CONFIG" \
        --mechanism "$mechanism" --missing_rate "$rate" \
        --epochs 15 --batch 128 --latent 16 --bootstrap_n 1000 \
        --output "$RUN_DIR/$mechanism" --seed 42 "${extra[@]}"
done
echo "Legacy exploratory runs completed: $RUN_DIR"
