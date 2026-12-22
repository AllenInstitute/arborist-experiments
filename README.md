# Arborist experiments

## Train multimodal Arborist

With the [merge detection packs](src/arborist_experiments/tasks/merge_detection/README.md) available, run from the repository root:

```bash
uv run --python 3.11 train-multimodal-arborist --packs /data/packs --output /results/merge
```

This trains **one ResNet-3D + flat Arborist (256 µm, seed 0)**. It trains the two unimodal models first if needed. No other baselines or sweeps run by default.

[Prepare data, train fusion only, or reproduce the sparse IT2 evaluation →](src/arborist_experiments/tasks/merge_detection/README.md)
