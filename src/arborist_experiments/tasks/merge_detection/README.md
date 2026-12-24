# Merge detection

Train on curated merge and non-merge sites, then compare detectors on the held-out
sparse IT2 benchmark. Run the commands from the repository root with Python 3.11+
and [uv](https://docs.astral.sh/uv/). Training uses CUDA when available, otherwise CPU.

## Quick start: multimodal Arborist

If you already have staged packs, skip the first command. Otherwise, prepare the
[manifest](#stage-the-data) below and make sure you can read the cloud images.

```bash
uv run stage-merge --manifest manifest.json --packs packs --subgraph-radii 256
uv run train-merge --model multimodal --packs packs --output runs --seeds 0 1 2
uv run evaluate-merge --packs packs --runs runs --output results
```

The multimodal command first trains ResNet3D and Arborist, then initializes fusion
from the two best checkpoints **for the same seed**. This produces three runs per
seed. The default graph variant is `flat5` at 256 µm. Use `--arm subtree` for the
alternative pooling scheme. Both can use the same ResNet3D runs.

## Choose a model

| `train-merge --model` | Inputs | What is trained |
| --- | --- | --- |
| `multimodal` (default) | Image, mask and rooted tree | Both unimodal models, then fusion |
| `resnet3d` | Image and mask | 3D ResNet classifier |
| `arborist` | Rooted tree | Arborist and its classifier |
| `graphdino` | Rooted tree | GraphDINO encoder and classifier |
| `morphvae` | Rooted tree | MorphVAE encoder and classifier |
| `tmd` | Rooted tree | Classifier on fixed persistence images |

NEURD uses fixed rules. Run it with `evaluate-merge --neurd` instead of training it.

```bash
uv run train-merge --model graphdino --packs packs --output runs --seeds 0 1 2
uv run train-merge --model morphvae --packs packs --output runs --seeds 0 1 2
uv run train-merge --model tmd --packs packs --output runs --seeds 0 1 2
uv run evaluate-merge --packs packs --runs runs --neurd --output results
```

Supervised training defaults to a batch size of 16 and at most 120 epochs per
unimodal model or 60 for fusion. `--epochs` overrides the limit for each supervised
stage. Select checkpoints by validation F1 subject to `--enforced-recall` (default
0.95). IT2 labels never select the checkpoint or the validation threshold.

### Optional encoder pretraining

By default, GraphDINO and MorphVAE start supervised training from scratch. Add the
method-specific budget to pretrain first, using only trees from the seven training
brains. These examples use the original pretraining schedules:

```bash
uv run train-merge --model graphdino --pretrain-steps 100000 --packs packs --output runs
uv run train-merge --model morphvae --pretrain-epochs 150 --packs packs --output runs
```

GraphDINO self-distillation needs at least 64 training graphs with 200 or more nodes.
MorphVAE reconstructs root-to-tip walks. Both save an encoder checkpoint before
supervised fitting. The pretraining budget appears in the run directory and report
arm, so pretrained and supervised-only results stay separate. Use `--pretrain-steps 1`
or `--pretrain-epochs 1` with `--epochs 1` for a short check.

## Stage the data

Create `manifest.json` with one entry per pack. `directory` is a local path relative
to the manifest; `image` is the cloud array URI (GCS or S3). Replace the example
paths with your own. Use the image scale that matches the fragment coordinates.

```json
{
  "653159": {"directory": "curated/653159", "image": "gs://my-bucket/653159.zarr/0"},
  "715345": {"directory": "curated/715345", "image": "gs://my-bucket/715345.zarr/0"},
  "730902": {"directory": "curated/730902", "image": "gs://my-bucket/730902.zarr/0"},
  "750318": {"directory": "curated/750318", "image": "gs://my-bucket/750318.zarr/0"},
  "751473": {"directory": "curated/751473", "image": "gs://my-bucket/751473.zarr/0"},
  "794491": {"directory": "curated/794491", "image": "gs://my-bucket/794491.zarr/0"},
  "802449": {"directory": "curated/802449", "image": "gs://my-bucket/802449.zarr/0"},
  "789202": {"directory": "curated/789202", "image": "gs://my-bucket/789202.zarr/0"},
  "794495_unet_it2_sparse": {"directory": "it2", "image": "gs://my-bucket/794495.zarr/0"}
}
```

- **Curated:** each directory contains `fragments/world/`, `merge_sites/` and
  `nonmerge_sites/` with SWCs. The first seven IDs above are training brains;
  `789202` is validation. Staging targets four negatives per merge, except that
  `715345` uses annotations only. Training resamples from this pool each epoch.
- **IT2:** provide `solution.csv`, `data/gt_swcs/*.swc`,
  `data/pred_swcs/unique_swcs.zip` and `data/pred_swcs/neuron_to_swc_ids.json`
  (or per-neuron SWC directories). The CSV needs `neuron_id` and `xyz` in µm;
  `cell_id` and `xyz_um` are also accepted. The curated test ID `794495` is
  optional and does not substitute for the sparse IT2 pack.

Staging writes a site index, memory-mapped raw images and masks, and a tree pack
for each requested radius. Each `TreeSample` is rooted at one site in the fragment
graph. The graph modality reads `pack.trees`; multimodal merge batches pair `img`
with `tree_sample`. Allow about 3.57 MB per training site and 2.65 MB per
evaluation site for the patches alone. Graph-only runs do not open the image arrays.

The subgraph radius is the path length along the skeleton in µm, measured from
the candidate site. Use `--subgraph-radii 64 128 256` to stage several radii and
`--subgraph-radius 128` to train at one of them. The original flags `--depths`
and `--depth` still work. Existing pack and run filenames are unchanged.

**Match inference to training.** These experiments default to 256 µm, but
`neuron-proofreader` defaults to 100 µm. Set `MergeInferenceConfig.subgraph_radius`
to the radius used for training. For split inference, set
`SplitInferenceConfig.subgraph_radius` to the split model's radius, measured
from the proposal midpoint.

To restage only IT2:

```bash
uv run stage-merge --manifest manifest.json --packs packs --brains 794495_unet_it2_sparse
```

## Evaluate and interpret results

`--runs` discovers completed runs one directory below the training output root.
Use `--checkpoints` instead to select individual supervised checkpoints, not the
pretraining-only encoder weights. NEURD can run alone or alongside learned models;
its optional subgraph radius defaults to 256 µm.

```bash
uv run evaluate-merge --packs packs --checkpoints runs/resnet3d_flat5_d256_s0/best.pth --output single
uv run evaluate-merge --packs packs --neurd 256 --output rules
```

`it2.csv` contains per-run results and `summary.csv` groups them by model, arm,
subgraph radius and threshold tag. The CSV column and checkpoint metadata key
remain `depth` for compatibility. Use `val95` (or the configured recall floor) for
learned models and `rule` for NEURD's fixed decision. `reach95` and `reach96` use held-out
annotations to compare detectors at matched reachable recall, not to choose a
production cutoff. Recall counts all annotated merges; `reach_rec` counts only
merges within range of a candidate.

IT2 considers branch points within 10 µm of the reference tracing, matches them to
annotated merges within 25 µm and suppresses nearby detections within 8 µm. These
are independent of the subgraph radius. Reuse the same packs and annotation snapshot
when comparing methods.

A repeated training command reuses completed runs with matching settings. Use a new
output directory when changing settings or replacing the data at an existing path.
