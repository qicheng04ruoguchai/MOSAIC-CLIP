# Artifact and data policy

## Included immutable identities

- CIFAR-100 and ImageNet-R FIT/VAL split tensors.
- Seed-specific Si-Blurry runtime protocols, including the exact formal seeds.
- ImageNet-R fixed-list protocol metadata, audited list hashes, and identity tables.
- Mainline pre-TEST freeze registries.

These files are small enough for a supplementary source archive and contain no raw images.

## Deliberately excluded

- raw CIFAR-100 or ImageNet-R images
- CLIP weights
- expert or Router checkpoints
- feature caches and expert-logit caches
- per-sample predictions and experiment result files
- qualitative figures or plotting scripts
- unit/integration tests
- exploratory, HPO-controller, and retired-version directories

Generated artifacts belong under `runs/`, which is ignored by Git.

## Data identities

CIFAR-100 uses 50,000 training images with the frozen per-class FIT/VAL/AUDIT partition (`35,000/7,500/7,500`) and the standard 10,000-image test split. Development-memory construction encodes only FIT/VAL.

ImageNet-R uses the fixed `clip_gcl` list protocol: `train_list.txt` has 24,000 development rows and `val_list.txt` has 6,000 Official TEST rows. The repository records their SHA-256 identities and does not synthesize a random replacement split.

## TEST access

Official TEST primitives and expert caches are generated only after a valid immutable freeze gate. They may be used for final reporting, never training, early stopping, hyperparameter selection, normalization, prototype fitting, or calibration. Manifests record access counts and hashes.

## Third-party redistribution

Dataset and pretrained-model licenses are not inherited automatically by this source bundle. Do not redistribute raw data or CLIP weights without permission. A project-level `LICENSE` must be chosen before public release; see `LICENSE_SELECTION_REQUIRED.md`.

## Formal software environment

`requirements-formal.txt` pins the direct formal-run dependencies. `environment/formal_environment.json` records Python, CUDA, cuDNN, GPU, OpenAI CLIP commit/source hashes, and the ViT-B/16 weight hash. The looser `requirements.txt` remains available for compatible development environments.
