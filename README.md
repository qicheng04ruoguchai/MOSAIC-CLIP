# MOSAIC-CLIP

**Similar yet Better Apart: Learning Routable and Specialized CLIP Experts for General Continual Learning**  
QI Cheng, Kanglei Zhou, Hongwei Yan, and Liyuan Wang · AAAI 2027

MOSAIC-CLIP learns specialized CLIP experts from a stream in which classes can recur across sessions. It assigns each class a persistent expert owner using affinity and competition, adapts paired vision–language experts with an early-frozen basis (EFB), and routes each input to one expert without a task ID at inference. The release includes the CIFAR-100 and ImageNet-R Si-Blurry mainline, registered ablations and sensitivity runs.

![MOSAIC-CLIP architecture from Figure 3](assets/architecture.png)

## Main results

Continual-learning results are mean ± sample standard deviation over five formal Si-Blurry seeds. Parentheses show the gain in percentage points (pp) over the runner-up in Table 1 for each metric.

| Evaluation dataset | Final accuracy (%) | Stream-progress accuracy AUC (%) |
| --- | ---: | ---: |
| CIFAR-100 | 79.79 ± 0.42 (+2.25 pp) | 85.59 ± 0.34 (+4.24 pp) |
| ImageNet-R | 80.04 ± 0.43 (+3.03 pp) | 84.44 ± 0.48 (+1.33 pp) |

The runner-up is MG-CLIP on CIFAR-100 and CLAP4CLIP on ImageNet-R for both metrics.

## Zero-shot transfer

The baseline uses pretrained CLIP with its weights frozen. MOSAIC uses an offline ensemble of 20 experts trained on CIFAR-100. Both are evaluated zero-shot on the target datasets.

| Target dataset | Frozen CLIP accuracy (%) | MOSAIC ensemble accuracy (%) | Gain (pp) |
| --- | ---: | ---: | ---: |
| ImageNet-R | 72.10 | **74.17** | +2.07 |
| ImageNet-Sketch | 45.30 | **46.86** | +1.56 |

## Setup

Run the commands below from the repository root in a Bash shell. Training and evaluation require a CUDA-capable PyTorch installation. The recorded formal runs used Python 3.12.3 and PyTorch 2.13.0 with CUDA 13.0. The exact OpenAI CLIP commit and ViT-B/16 weight hash are listed in the [formal environment record](environment/formal_environment.json).

```bash
python3.12 -m venv "$HOME/.venvs/mosaic-clip"
source "$HOME/.venvs/mosaic-clip/bin/activate"
python -m pip install -r requirements-formal.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), "CUDA is unavailable"'
```

For an exact environment match, use the CUDA 13.0 PyTorch build recorded above. The [formal requirements](requirements-formal.txt) pin the direct packages, including OpenAI CLIP. The scripts load the local source tree directly.

## Data

**CIFAR-100.** The preparation script downloads or validates the standard dataset. Keep the dataset directory outside the repository.

```bash
export MOSAIC_CLIP_DATA_ROOT=/path/to/cifar100
python scripts/prepare_data.py cifar100 --data-root "$MOSAIC_CLIP_DATA_ROOT"
```

**ImageNet-R.** Point `MOSAIC_CLIP_IMAGENETR_ROOT` to the `clip_gcl` data root containing the images, `train_list.txt` (24,000 development rows), `val_list.txt` (6,000 Official TEST rows), and `imagenet_R_classes.txt`. Place images at the relative paths used in the lists. The release includes the fixed split identities and expected hashes. Obtain the matching original lists and class map separately.

```bash
export MOSAIC_CLIP_IMAGENETR_ROOT=/path/to/clip_gcl
python scripts/prepare_data.py verify-imagenetr --data-root "$MOSAIC_CLIP_IMAGENETR_ROOT"
```

See [data and artifact details](docs/artifacts.md). The release includes the fixed split tensors used by the training and evaluation commands. Images, model weights, trained checkpoints, and feature caches are obtained or generated during setup and runs.

## Reproduce the main results

The example below runs CIFAR-100. Training constructs frozen FIT/VAL features, assigns class owners, trains the paired experts, and fits the Router on development data. The Official TEST commands use the shipped freeze file and store their outputs separately.

```bash
set -e
DATASET=cifar100
DATA_ROOT=${MOSAIC_CLIP_DATA_ROOT:?Set MOSAIC_CLIP_DATA_ROOT first}
PROTOCOL=artifacts/protocols/cifar100_runtime_protocol.json
SPLIT=artifacts/splits/cifar100_fit_val_split.pt
CANDIDATE=MOSAIC_CLIP_FINAL_CIFAR100
TEST_ROWS=10000
CONFIG="configs/mainline/$DATASET.yaml"
FREEZE="configs/mainline/$DATASET.freeze.json"
ROUTER="configs/mainline/$DATASET.router.json"
TEST_PRIMITIVE="runs/test_primitives/$DATASET.pt"

for SEED in 0 1 2 42 3407; do
  FEATURE_ROOT="runs/features/$DATASET/seed_$SEED"
  RUN="runs/mainline/$DATASET/seed_$SEED"

  python scripts/train_mainline.py development-memory \
    --config "$CONFIG" --protocol "$PROTOCOL" --split "$SPLIT" \
    --output "$FEATURE_ROOT" --seed "$SEED" --data-root "$DATA_ROOT" --device cuda:0

  python scripts/train_mainline.py pipeline \
    --dataset "$DATASET" --candidate-id "$CANDIDATE" --stage FORMAL_CONFIG_VAL \
    --seed "$SEED" --seed-role formal --config "$CONFIG" --protocol "$PROTOCOL" \
    --split "$SPLIT" --memory-root "$FEATURE_ROOT" --text "$FEATURE_ROOT/frozen_text_keys.pt" \
    --vanilla-router "$ROUTER" --output "$RUN" --ledger runs/TRIAL_LEDGER.csv --device cuda:0
done

python scripts/evaluate.py build-test-primitive \
  --config "$CONFIG" --freeze-gate "$FREEZE" --output "$TEST_PRIMITIVE" \
  --data-root "$DATA_ROOT" --device cuda:0

for SEED in 0 1 2 42 3407; do
  FEATURE_ROOT="runs/features/$DATASET/seed_$SEED"
  RUN="runs/mainline/$DATASET/seed_$SEED"

  python scripts/evaluate.py build-test-cache \
    --run "$RUN/carrier/expert_bank" --output "$RUN/official_test_cache" \
    --freeze-gate "$FREEZE" --device cuda:0

  python scripts/evaluate.py formal \
    --dataset "$DATASET" --architecture vanilla --seed "$SEED" --evaluation-role mainline \
    --freeze "$FREEZE" --protocol "$PROTOCOL" --owner-map "$RUN/carrier/owner_assignment/owner_map.json" \
    --memory-root "$FEATURE_ROOT" --text "$FEATURE_ROOT/frozen_text_keys.pt" \
    --development-cache "$RUN/development_cache_val_all_expert_v1" \
    --test-primitive "$TEST_PRIMITIVE" --test-cache "$RUN/official_test_cache" \
    --test-rows "$TEST_ROWS" --output "runs/formal/$DATASET/seed_$SEED" --device cuda:0
done

python scripts/run_ablation.py aggregate --role mainline \
  --input "runs/formal/$DATASET" --output "runs/formal/$DATASET/summary.json"
```

For ImageNet-R, replace the first six dataset settings with the following and keep the rest of the commands. Both the dataset config and training subprocesses resolve the exported data-root variable.

```bash
DATASET=imagenet-r
DATA_ROOT=${MOSAIC_CLIP_IMAGENETR_ROOT:?Set MOSAIC_CLIP_IMAGENETR_ROOT first}
PROTOCOL=artifacts/protocols/imagenetr_runtime_protocol.json
SPLIT=artifacts/splits/imagenetr_fit_val_split.pt
CANDIDATE=MOSAIC_CLIP_FINAL_IMAGENET_R
TEST_ROWS=6000
```

The mainline uses seeds `0, 1, 2, 42, 3407`. Development, ablation, and sensitivity runs use `0, 1, 2`. Keep Official TEST reserved for reporting after the configuration is frozen. Pass only the formal-evaluation directory to the aggregator, which scans for result JSON files recursively.

## Result format and supplemental experiments

In the result JSON files, `Acc_fin` is final-session accuracy, `Acc_avg` is the arithmetic mean across sessions, and `Acc_AUC` is trapezoidal accuracy AUC normalized by the observed stream-progress span. The aggregator reports means and sample standard deviations (`*_std_ddof1`) for all three metrics. Use the `Acc_fin` and `Acc_AUC` summaries to reproduce the two columns above.

- [Reproduction details](docs/reproduction.md) describe each training and evaluation stage.
- [Experiment guide](docs/experiments.md) covers the registered ablations and sensitivity grids in [the experiment registry](configs/experiments.yaml).
- [Artifact policy](docs/artifacts.md) describes the split files, data identities, and what each run generates.

## Source validation and license

Run the static validator from a clean checkout or source export before creating run outputs. The validator needs PyYAML and runs without a GPU or datasets. It checks Python syntax, protocol and seed identities, and the hashed file inventory in `RELEASE_MANIFEST.json`.

```bash
python -B scripts/validate_release.py
```

Project-level license selection is pending. See [license status](LICENSE_SELECTION_REQUIRED.md).

## Citation

```bibtex
@inproceedings{cheng2027mosaic,
  author    = {Cheng, QI and Zhou, Kanglei and Yan, Hongwei and Wang, Liyuan},
  title     = {Similar yet Better Apart: Learning Routable and Specialized {CLIP} Experts for General Continual Learning},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
