#!/bin/bash
# After the validation sweep has frozen configs/transformer.yaml: retrained ablations (seed 13),
# then two extra seeds of the reference model.
cd "$(dirname "$0")/.." || exit 1
ENC=${ENCODER:-roberta-base}
for ABL in no_conditioning no_class_weighting frozen_encoder; do
  [ -f checkpoints/abl_$ABL/stratos_meta.json ] || \
  python3 train.py --config configs/ablations/$ABL.yaml --encoder "$ENC" --run-name abl_$ABL > logs/abl_$ABL.log 2>&1
done
for SEED in 42 7; do
  [ -f checkpoints/transformer_seed$SEED/stratos_meta.json ] || \
  python3 train.py --config configs/transformer.yaml --encoder "$ENC" --seed $SEED --run-name transformer_seed$SEED > logs/transformer_seed$SEED.log 2>&1
done
echo ALLDONE > logs/post_status
