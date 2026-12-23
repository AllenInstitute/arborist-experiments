# Merge detection

## Just train multimodal Arborist

From the repository root, with Python 3.11 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --python 3.11
uv run train-multimodal-arborist --packs /data/packs --output /results/merge
```

Use a CUDA-enabled PyTorch installation for real training. The CLI also runs on CPU for small checks. Use `AllenInstitute/arborist` with packed tree positions and a version of `AllenInstitute/neuron-proofreader` that includes `machine_learning.finetuning` and `merge_proofreading.merge_packs`. If you previously installed the old proofreader, refresh it with `uv sync --upgrade-package neuron-proofreader`. Keep your resolved environment and staged inputs fixed when comparing runs.

The default is **flat5, 256 µm, seed 0**. [train.py](train.py) trains ResNet-3D, then Arborist with a linear head, then `MergeModel` with a `MultimodalArborist` encoder from **neuron-proofreader**. It does not train the other models. The final checkpoint is `/results/merge/resnet3d_flat5_d256_s0/best.pth`.

**Already have the two pretrained models?** Skip their training entirely:

```bash
uv run train-multimodal-arborist --packs /data/packs --output /results/fusion \
  --vision-root /results/vision --arborist-root /results/morphology
```

These roots must contain `resnet3d_s0/best.pth` and `flat5_d256_s0/best.pth`, respectively. Each seed uses its matching weights. Supplying only one root trains the other model. Rerunning the same command reuses completed stages with matching settings. Interrupted stages restart from the beginning; use a fresh output directory when changing data or replacing checkpoints in place.

## Load the trained model for proofreading

The fused checkpoint contains the multimodal encoder and the merge head, including both auxiliary readouts. Only `neuron-proofreader` and its dependencies are needed for inference, not this repository or the two pretraining runs.

```python
from neuron_proofreader.models.proofreading_models import MergeModel

model = MergeModel.load("/results/merge/resnet3d_flat5_d256_s0/best.pth")
model = model.to("cuda").eval()
```

`model(batch)` expects `img` and `tree_sample` in the proofreader batch. `model(img, trees)` gives the same logits. Use the same input preparation as training: 96³ adaptive-asinh patches with the skeleton mask, and trees at the selected radius (default 256 µm). Loading weights does not change the pipeline's preprocessing or search settings.

## Where to make changes

| Concern | Source |
|---|---|
| Select the model, seed and pretrained checkpoints | [train.py](train.py) |
| Change the shared image and tree features | `neuron_proofreader.models.multimodal_arborist` |
| Change the merge readout or freezing behavior | `neuron_proofreader.models.proofreading_models` |
| Choose the data splits, model variants and epoch limits | [experiment.py](experiment.py) |
| Change the image encoder | `neuron_proofreader.models.vision_models` (`ResNet3D18` or `CNN3D`) |
| Load classifiers, warm-start fusion, set losses or select checkpoints | `neuron_proofreader.machine_learning.finetuning` |
| Change the optimizer, schedule or gradient update | `neuron_proofreader.machine_learning.train` |
| Stage the benchmark or curated sites | [stage.py](stage.py) |
| Store raw data and assemble minibatches | `neuron_proofreader.merge_proofreading.merge_packs` |
| Change spatial matching or reporting | [it2.py](it2.py), [evaluate.py](evaluate.py) |

The reference CLI uses `ResNet3D18` from **neuron-proofreader**. In Python, `MultimodalArborist(vision)` accepts any headless image encoder with a `feature_dim`, a serializable `config` and an output of shape `(batch, feature_dim)`. Use `MergeModel(encoder=MultimodalArborist(vision))` to attach the merge head. For a custom image backbone, pass `vision_factory` to `load_detector` to reconstruct it from that config. Existing ResNet and fused ResNet–Arborist checkpoints remain loadable.

The merge launcher calls `warm_start(MergeModel, vision, morphology)` and `StagedTrainer(..., enforced_recall=...)`. Split proofreading can use the same trainer with `SplitModel` and `enforced_precision` instead. The split head learns from proposal graphs and does not reuse merge logits.

**arborist-experiments** selects brains, seeds, model variants and checkpoints, launches each stage and scores IT2. **neuron-proofreader** handles data loading, augmentation, sampling, optimization, validation and checkpoint writing. The pack format stores raw windows, so changing augmentation does not require staging them again.

## Stage data once

The software does **not** include images, annotations, benchmark answers or pretrained weights. Use authorized copies of the original data. If you already have the aligned packs below, skip staging. Training does not require access to the test brain.

| Split | Pack names |
|---|---|
| Train | `653159`, `715345`, `730902`, `750318`, `751473`, `794491`, `802449` |
| Validation | `789202` |
| Sparse IT2 benchmark | `794495_unet_it2_sparse` |

Create `manifest.json` outside the repository, with one entry per brain. Each `directory` points **directly** at a segmentation directory or IT2 root. `image` points at the **scale-0 array** (not the pyramid root) of the original intensity Zarr v2 volume. `directory` is relative to the manifest. For `image`, use an `s3://` or `gs://` URI and replace `your-bucket` with your bucket name. Spatial axes are ZYX, with any leading time/channel indices set to zero. SWCs are in world XYZ microns; the XYZ voxel size is `(0.748, 0.748, 1.0)` µm.

```json
{
  "653159": {"directory": "curated/653159/segmentation", "image": "s3://your-bucket/images/653159.zarr/0"},
  "715345": {"directory": "curated/715345/segmentation", "image": "s3://your-bucket/images/715345.zarr/0"},
  "730902": {"directory": "curated/730902/segmentation", "image": "s3://your-bucket/images/730902.zarr/0"},
  "750318": {"directory": "curated/750318/segmentation", "image": "s3://your-bucket/images/750318.zarr/0"},
  "751473": {"directory": "curated/751473/segmentation", "image": "s3://your-bucket/images/751473.zarr/0"},
  "794491": {"directory": "curated/794491/segmentation", "image": "s3://your-bucket/images/794491.zarr/0"},
  "802449": {"directory": "curated/802449/segmentation", "image": "s3://your-bucket/images/802449.zarr/0"},
  "789202": {"directory": "curated/789202/segmentation", "image": "s3://your-bucket/images/789202.zarr/0"},
  "794495_unet_it2_sparse": {"directory": "it2", "image": "s3://your-bucket/images/794495.zarr/0"}
}
```

- **Curated:** each segmentation directory contains `fragments/world/`, `merge_sites/` and `nonmerge_sites/` with SWCs or SWC ZIPs. The proofreader snaps each annotation to a fragment, rejects distances over 10 µm and freezes a negative pool with the brain ID as seed. Target 5 negatives per positive for training, 4 for validation; `715345` uses annotations only. Fragment minimum length is 40 µm, node spacing 5 µm and pruning depth 20 µm.
- **IT2:** `it2/data/pred_swcs/unique_swcs.zip` contains the union of fragment SWCs. Under `it2/data/pred_swcs/`, provide either `<neuron_id>/*.swc` or `neuron_to_swc_ids.json` mapping neuron IDs to lists of SWC filename stems. `it2/data/gt_swcs/<neuron_id>.swc` contains each ground-truth tracing. `it2/solution.csv` has `neuron_id,xyz` (or `cell_id,xyz_um`), with quoted XYZ triples, e.g. `example,"(10, 20, 30)"`. Benchmark fragments use the 50 µm length cutoff.

```bash
uv run python -m arborist_experiments.tasks.merge_detection.stage \
  --manifest /data/manifest.json --packs /data/packs --depths 256
```

Pass `--depths 64 128 256` to stage a radius sweep in one pass, or `--brains 789202` to stage only one brain. A separate curated `794495` pack is optional and never used for fitting. Use an empty destination for a new dataset. Staging rewrites the requested packs.

Each brain has a site index (`<name>.json`), an uncompressed NumPy array (`<name>.npy`) and one tensor-only tree file per radius (`<name>_trees_d256.pt`). Each array row pairs a uint16 image with its boolean skeleton mask. Training reads the array through a read-only memory map, so only accessed pages need to be resident in RAM. Morphology-only runs skip the array entirely.

Budget **3.57 MB of local disk per 106³ training window** (about 35.7 GB per 10,000 sites) or **2.65 MB per 96³ evaluation window**, plus trees and metadata. Use local SSD storage. Staging streams the windows to disk rather than collecting the brain in RAM.

If you have compressed `.bin` packs, restage image and multimodal data in a fresh directory. The tree format is unchanged. Reuse tree files only with the same sites in the same order: reparsing SWCs can change site order and sampled negatives. Tree files with ZYX coordinates are checked against the index when loaded.

## Training protocol and controls

| Stage | Maximum epochs | Patience | Peak learning rate |
|---|---:|---:|---:|
| ResNet-3D | 120 | 35 | 0.0001 |
| Arborist | 120 | 50 | 0.0001 |
| Multimodal | 60 | 25 | 0.0001 fusion, 0.00001 backbones |

- Training uses balanced classes, up to 1,000 examples per brain per epoch, targeting 70% annotated negatives. Use batch size 16, AdamW, five warmup epochs, cosine decay and gradient clipping at 5. `--batch-size` and `--epochs` override defaults for smaller runs.
- The vision model sees two 96³ channels: raw microscopy transformed by `asinh((I − p50) / (4 × max(p90 − p50, 1)))` and a binary skeleton mask with a five-voxel kernel. Percentiles use positive intensities, **not** the mask. Training crops from 106³ windows. `neuron_proofreader.machine_learning.patch_transforms.PatchTransform` samples one spatial view for both channels and perturbs only image intensity. Evaluation uses a center crop without augmentation.
- Flat Arborist uses five graph layers. `--arm subtree` uses two local plus three global layers. Both use five nodes per curve token. `--depth` changes the tree radius, not the image size.
- Fusion starts at the mean of the two logits (epoch −1). Train only the residual fusion layers and mixing weights for eight epochs. Then fine-tune with an auxiliary BCE weight of 0.5 per branch. Modality dropout is 0.2 in the interaction branch.
- `--enforced-recall` sets one minimum validation recall for each newly trained stage (default `0.95`). Each epoch maximizes precision subject to that floor. The epoch with the best F1 at its cutoff wins. `best.pth` stores `enforced_recall` and a single `val_threshold` alongside the weights. Use a fresh output directory when changing the floor.
- `run_config.json`, `metrics.jsonl` and `done.json` record the run. Seeds control initialization, sampling and augmentation; GPU kernels and different library versions can still change numerical results.

```bash
# Three seeds for the default model; no other arms.
uv run train-multimodal-arborist --packs /data/packs --output /results/merge --seeds 0 1 2

# Choose a different validation recall floor for all three stages.
uv run train-multimodal-arborist --packs /data/packs --output /results/merge96 --enforced-recall 0.96

# Optional subtree comparison at a different radius. The vision run is reused.
uv run train-multimodal-arborist --packs /data/packs --output /results/merge \
  --arm subtree --depth 128 --seeds 0 1 2

# Individual controls: arborist or resnet3d.
uv run python -m arborist_experiments.tasks.merge_detection.train \
  --model arborist --packs /data/packs --output /results/merge --seeds 0 1 2
```

## Evaluate sparse IT2

```bash
uv run python -m arborist_experiments.tasks.merge_detection.evaluate \
  --packs /data/packs --checkpoints /results/merge/*/best.pth --output /results/it2
```

If an existing IT2 pack lacks per-neuron metadata, add `--benchmark-dir /data/it2` to reconstruct it from the raw benchmark. The evaluator checks SWC IDs and coordinates rounded to 0.01 µm before matching the rows.

Use just `/results/merge/resnet3d_flat5_d256_s*/best.pth` for the fused model alone. The evaluator writes `it2.csv` (per run and threshold) and `summary.csv` (mean and sample standard deviation across seeds). A one-seed standard deviation is undefined.

- Score each unique branch point within 15 µm of a tracing once; expand shared sites per neuron for ROC-AUC and PR-AUC (average precision). Match predictions independently per neuron after score-ordered 8 µm suppression. A GT merge is detected if any retained prediction is within 25 µm. Extra hits on the same GT are not false positives.
- `recall` uses **all** GT merges. `reach_rec` uses only merges reachable by any candidate before suppression. `f1` and `reach_f1` use the corresponding denominators. The reference IT2 input has 22 tracings, 5,190 unique candidates, 399 GT merges and 352 reachable merges. Check these totals before comparing results.
- **`val95`** is the validation cutoff for the default floor. Other floors get the corresponding tag (e.g. `val96` for `0.96`). Older checkpoints with two cutoffs still report both. **`reach95` and `reach96`** are separate retrospective, test-label-matched comparisons using ten binary-search steps; never deploy them as validation thresholds.

Run the focused tests with `uv run pytest -q tests/test_merge_detection.py`.
