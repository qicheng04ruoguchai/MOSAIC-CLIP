# Reproduction guide

All commands below run from the repository root. They use CIFAR-100 as the concrete example; replace `cifar100`, its config/protocol/split paths, data root, and `--test-rows 10000` with the ImageNet-R equivalents (`imagenet-r`, `6000`) when needed.

## 1. Build TEST-blind frozen development primitives

Run this once per experiment seed. It encodes only frozen CLIP states for FIT/VAL; AUDIT and Official TEST are excluded.

```bash
SEED=0
FEATURE_ROOT="runs/features/cifar100/seed_${SEED}"
python scripts/train_mainline.py development-memory \
  --config configs/mainline/cifar100.yaml \
  --protocol artifacts/protocols/cifar100_runtime_protocol.json \
  --split artifacts/splits/cifar100_fit_val_split.pt \
  --output "$FEATURE_ROOT" \
  --seed "$SEED" \
  --data-root "$MOSAIC_CLIP_DATA_ROOT" \
  --device cuda:0
```

This produces `session_01.pt` through `session_10.pt`, `frozen_text_keys.pt`, and a hash-bound `manifest.json`.

## 2. Train one frozen mainline seed on development data

```bash
RUN="runs/mainline/cifar100/seed_${SEED}"
python scripts/train_mainline.py pipeline \
  --dataset cifar100 \
  --candidate-id MOSAIC_CLIP_FINAL_CIFAR100 \
  --stage FORMAL_CONFIG_VAL \
  --seed "$SEED" \
  --seed-role formal \
  --config configs/mainline/cifar100.yaml \
  --protocol artifacts/protocols/cifar100_runtime_protocol.json \
  --split artifacts/splits/cifar100_fit_val_split.pt \
  --memory-root "$FEATURE_ROOT" \
  --text "$FEATURE_ROOT/frozen_text_keys.pt" \
  --vanilla-router configs/mainline/cifar100.router.json \
  --output "$RUN" \
  --ledger runs/TRIAL_LEDGER.csv \
  --device cuda:0
```

Repeat steps 1–2 for exactly `0,1,2,42,3407`. The pipeline trains owner assignment and EFB experts, creates only the requested VAL all-expert-logit cache, and trains the frozen Router configuration. It does not construct Official TEST.

## 3. Build the shared Official TEST primitive after freeze

Do this only after `configs/mainline/cifar100.freeze.json` is immutable. The gate executes before CUDA initialization or dataset construction.

```bash
python scripts/evaluate.py build-test-primitive \
  --config configs/mainline/cifar100.yaml \
  --freeze-gate configs/mainline/cifar100.freeze.json \
  --output runs/test_primitives/cifar100.pt \
  --data-root "$MOSAIC_CLIP_DATA_ROOT" \
  --device cuda:0
```

This reads Official TEST once through frozen CLIP and stores no raw images.

## 4. Build session-matched expert logits and evaluate one seed

Repeat this step for each formal seed. Set `SEED`, `FEATURE_ROOT`, and
`RUN` to the values used for that seed in steps 1–2.

```bash
python scripts/evaluate.py build-test-cache \
  --run "$RUN/carrier/expert_bank" \
  --output "$RUN/official_test_cache" \
  --freeze-gate configs/mainline/cifar100.freeze.json \
  --device cuda:0

python scripts/evaluate.py formal \
  --dataset cifar100 \
  --architecture vanilla \
  --seed "$SEED" \
  --evaluation-role mainline \
  --freeze configs/mainline/cifar100.freeze.json \
  --protocol artifacts/protocols/cifar100_runtime_protocol.json \
  --owner-map "$RUN/carrier/owner_assignment/owner_map.json" \
  --memory-root "$FEATURE_ROOT" \
  --text "$FEATURE_ROOT/frozen_text_keys.pt" \
  --development-cache "$RUN/development_cache_val_all_expert_v1" \
  --test-primitive runs/test_primitives/cifar100.pt \
  --test-cache "$RUN/official_test_cache" \
  --test-rows 10000 \
  --output "runs/formal/cifar100/seed_$SEED" \
  --device cuda:0
```

After all five formal seeds complete, aggregate the Official TEST result directory:

```bash
python scripts/run_ablation.py aggregate \
  --input runs/formal/cifar100 \
  --output runs/formal/cifar100/summary.json \
  --role mainline
```

The same aggregator is exposed by both `run_ablation.py` and `run_sensitivity.py`.
For the paper's main table, use `Acc_fin_mean` with `Acc_fin_std_ddof1` and
`Acc_AUC_mean` with `Acc_AUC_std_ddof1`. Round the full-precision summary
values directly to the displayed precision.

## 5. ImageNet-R substitutions

Use:

- config: `configs/mainline/imagenet-r.yaml`
- protocol: `artifacts/protocols/imagenetr_runtime_protocol.json`
- split: `artifacts/splits/imagenetr_fit_val_split.pt`
- candidate: `MOSAIC_CLIP_FINAL_IMAGENET_R`
- data root: `$MOSAIC_CLIP_IMAGENETR_ROOT`
- Official TEST rows: `6000`

Run `python scripts/prepare_data.py verify-imagenetr ...` first. The verifier checks fixed list hashes, row counts, label/WNID consistency, and zero train/TEST overlap.

## 6. Failure and resumption semantics

Completed artifacts are hash-validated and reused. A partial or identity-mismatched primitive/cache is never silently overwritten. Move the affected run-specific directory aside, preserve it for audit, and rerun the command. Do not edit a freeze file after Official TEST has been accessed.
