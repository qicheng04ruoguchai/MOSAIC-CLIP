# Experiment registry

`configs/experiments.yaml` is the paper-facing registry. Any experiment not listed there is outside the release protocol.

## Mainline

The selected architecture is fixed for both datasets:

- 20 experts and paired vision/text LoRA experts with EFB.
- XM-CD class-to-owner assignment, `alpha=0.25`.
- Stable F/V/S evidence (`768 + 2C` dimensions).
- 512-wide `ClassMarginalRouter`.
- class-supervision weight `4`.
- hard exposed-class-to-owner deployment mapping.
- CIFAR-100: text LR scale `0.5`, expert capacity `5`.
- ImageNet-R: text LR scale `1.5`, expert capacity `10`.

Mainline formal evaluation uses exactly `0,1,2,42,3407`.

## Ablations

Ablations use the separate core seeds `0,1,2` and the shared mainline infrastructure.

- Upstream/expert: without EFB, unfrozen EFB, equal-LR paired experts, vision-only, text-only.
- Partition: similarity-only, random balanced, session expert, full XM-CD.
- Evidence/Router/supervision: F-only, V+S, linear Router, direct-owner Router, mapping marginalization, owner-only, class-only.
- Decision replay: registered D0–D4 policies.

List commands:

```bash
python scripts/run_ablation.py --help
```

Materialize a partition control before running the shared upstream pipeline:

```bash
python scripts/run_ablation.py partition \
  --dataset cifar100 \
  --variant RD \
  --config configs/mainline/cifar100.yaml \
  --router configs/mainline/cifar100.router.json \
  --protocol artifacts/protocols/cifar100_runtime_protocol.json \
  --seed 0 \
  --output runs/ablation/partition/cifar100/RD/seed_0
```

The materializer writes the resolved upstream config, Router config, any required external owner map, and a pre-TEST freeze.

Run Router ablations on VAL first. If supplemental Official TEST reporting is required, freeze the exact variant and candidate before TEST:

```bash
python scripts/run_ablation.py freeze \
  --dataset cifar100 \
  --variant F1 \
  --candidate configs/mainline/cifar100.router.json \
  --decision-mode marginalization \
  --output runs/ablation/freezes/cifar100_F1.json
```

Pass that file with `--freeze` to `run_ablation.py router --evaluation-split OFFICIAL_TEST`. The worker rejects TEST access when the freeze, candidate hash, dataset, or variant differs.

## Hyperparameter sensitivity

Sensitivity varies one axis at a time around the frozen mainline:

- expert count: `5,10,20,25,50`
- text LR scale: dataset-specific registered grid
- XM-CD alpha: `0,0.2,0.25,0.5,0.8,1`
- class-loss weight: `0,2,4,8,16`

Materialize a registered point without accessing TEST:

```bash
python scripts/run_sensitivity.py materialize \
  --dataset cifar100 \
  --axis xmcd_alpha \
  --value 0.5 \
  --seed 0
```

The materializer refuses off-grid values and seeds outside `0,1,2`, writes resolved upstream/Router configs, and records a pre-TEST freeze. Upstream axes run through `run_sensitivity.py upstream`; class-loss points reuse the shared upstream through `run_sensitivity.py router`.

## Aggregation

The aggregator reports sample standard deviations (`ddof=1`) for paper
tables and retains `Acc_avg_std_ddof0` for earlier summaries. It refuses
incomplete or substituted seed sets:

```bash
python scripts/run_sensitivity.py aggregate \
  --input runs/sensitivity/results \
  --output runs/sensitivity/summary.json \
  --role supplemental
```

`--role mainline` requires exactly five formal seeds; `--role supplemental` requires exactly `0,1,2`.
