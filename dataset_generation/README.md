# MiniVLA Dataset Generation (v0)

This folder contains a practical dataset generator for the spec in:

- `MiniVLA_Dataset_v0_Spec.md`

It is designed for Isaac Sim 5.1 and Nova Carter in `office.usd`.

## What this pipeline generates

Output root (default):

```text
MiniVLA/data/v0/
  dataset_meta.json
  targets.yaml
  templates_train.yaml
  templates_ood.yaml
  splits/
    train_id.txt
    val_id.txt
    test_id.txt
    test_ood_lang.txt
    test_ood_obj.txt
  episodes/
    ep_000001/
      meta.json
      actions_continuous.npy
      actions_tokens.npy
      poses.npy
      rgb_front/
      depth_front/
      seg_front/
```

## Files in this folder

- `generate_dataset_v0.py` — main generator script.
- `verify_dataset.py` — integrity checker + summary stats.

## Usage

Run from `MiniVLA` root with Isaac Sim Python:

```bash
cd /home/ali/isaacsim/MiniVLA
/home/ali/isaacsim/python.sh dataset_generation/generate_dataset_v0.py \
  --output-root data/v0 \
  --episodes 600 \
  --seed 42 \
  --headless 1
```

Then verify:

```bash
python3 dataset_generation/verify_dataset.py --dataset-root data/v0
```

## Important notes

1. **Target catalog required**
   The generator writes a starter `targets.yaml` if missing. You must update this file
   with real object prim paths and category names in your scene.

2. **Expert policy**
   The script implements a segmentation/depth-based expert controller with fallback
   search behavior when target is not visible.

3. **Collision policy**
   v0 strict collision mode is implemented. Collision is reported via contact sensor
   API when available; if unavailable, a conservative displacement check can be used.

4. **OOD splits**
   - `test_ood_lang`: uses held-out language templates.
   - `test_ood_obj`: uses held-out object categories.

5. **Performance**
   600 episodes with rendered RGB-D + segmentation can take a while. Start with
   `--episodes 10` to validate configuration.
