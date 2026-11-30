---
license: cc-by-4.0
task_categories:
  - robotics
  - visual-question-answering
language:
  - en
tags:
  - robotics
  - navigation
  - vla
  - isaac-sim
  - nova-carter
  - language-conditioned
  - embodied-ai
size_categories:
  - 1K<n<10K
---

# MiniVLA-Nav v1

**Language-conditioned navigation dataset for Visual Language Action (VLA) model training and evaluation**, generated entirely in NVIDIA Isaac Sim 5.1 with a Nova Carter differential-drive robot across four photo-realistic scenes.

---

## Demo

<div align="center">

<video controls autoplay loop muted playsinline width="720">
  <source src="https://huggingface.co/datasets/alibustami/miniVLA-Nav/resolve/main/assets/montage_all_scenes.mp4" type="video/mp4">
</video>

*2×2 montage — Office · Hospital · Warehouse (Full) · Warehouse (Shelves)*

<br><br>

<video controls autoplay loop muted playsinline width="720">
  <source src="https://huggingface.co/datasets/alibustami/miniVLA-Nav/resolve/main/assets/montage_office_categories.mp4" type="video/mp4">
</video>

*Office scene — diverse goal categories*

</div>

---

## Overview

| Property | Value |
|---|---|
| **Total episodes** | 1,174 |
| **Success rate** | 100 % (failed rollouts discarded) |
| **Scenes** | 4 (Office, Hospital, Full Warehouse, Warehouse Shelves) |
| **Robot** | NVIDIA Nova Carter (differential drive) |
| **Simulator** | Isaac Sim 5.1.0 |
| **Sensor** | 640×640 RGB + Depth + Instance Segmentation |
| **Action space** | Linear velocity *v* ∈ [0, 1] m/s · Angular velocity *ω* ∈ [−1.5, 1.5] rad/s |
| **Max steps / episode** | 1,000 |
| **Success radius** | 1.0 m |
| **License** | CC-BY 4.0 |

---

## Scenes & Episode Counts

| Scene | Episodes | Seen Categories | Held-out Categories |
|---|---|---|---|
| Office | 700 | chair, sofa, table, monitor, plant, trash_can | fire_extinguisher, whiteboard |
| Hospital | 52 | chair, trash_can | fire_extinguisher, whiteboard |
| Full Warehouse | 354 | shelf, rack | barrel |
| Warehouse (Shelves) | 68 | shelf, rack | barrel |

---

## Splits

| Split | Episodes | Description |
|---|---|---|
| `train_id` | 716 | In-distribution training |
| `val_id` | 114 | In-distribution validation |
| `test_id` | 121 | In-distribution test |
| `test_ood_lang` | 122 | Novel instruction templates (OOD language) |
| `test_ood_obj` | 101 | Novel object categories (OOD objects) |

---

## Spawn Tiers

| Tier | Range | Proportion |
|---|---|---|
| Near | 1.5 – 3.5 m | ~55 % |
| Mid | 3.5 – 7.0 m | ~44 % |
| Far | Global free points | ~1 % |

---

## Scene Previews

### Office
<table><tr>
<td><img src="assets/contact_sheets/contact_office.png" width="480"/></td>
</tr></table>

### Hospital
<table><tr>
<td><img src="assets/contact_sheets/contact_hospital.png" width="480"/></td>
</tr></table>

### Warehouse (Full)
<table><tr>
<td><img src="assets/contact_sheets/contact_full_warehouse.png" width="480"/></td>
</tr></table>

### Warehouse (Shelves)
<table><tr>
<td><img src="assets/contact_sheets/contact_warehouse_multiple_shelves.png" width="480"/></td>
</tr></table>

---

## Cinematic Captures (Multi-Camera)

Each demo episode is recorded simultaneously from **4 static camera angles** in addition to the robot's front camera.

| Scene | View | Video |
|---|---|---|
| Office | 4-up composite | [office/ep_000002/4up_cinematic.mp4](assets/cinematic/office/ep_000002/4up_cinematic.mp4) |
| Hospital | 4-up composite | [hospital/ep_000846/4up_cinematic.mp4](assets/cinematic/hospital/ep_000846/4up_cinematic.mp4) |
| Warehouse (Full) | 4-up composite | [full_warehouse/ep_000909/4up_cinematic.mp4](assets/cinematic/full_warehouse/ep_000909/4up_cinematic.mp4) |
| Warehouse (Shelves) | 4-up composite | [warehouse_shelves/ep_000399/4up_cinematic.mp4](assets/cinematic/warehouse_shelves/ep_000399/4up_cinematic.mp4) |

---

## Episode Structure

Each episode is stored under `data/v1/episodes/ep_XXXXXX/`:

```
ep_000001/
├── meta.json                # Full episode metadata
├── rgb_front/               # 640×640 RGB frames (PNG)
│   ├── 000000.png
│   └── ...
├── depth_front/             # 640×640 depth maps (float32 NPY, metres)
│   └── ...
├── seg_front/               # Instance segmentation masks (uint16 PNG)
│   └── ...
├── actions_continuous.npy   # (N, 2) — [v, ω] per step
├── actions_tokens.npy       # Tokenised action sequences
└── poses.npy                # (N, 7) — [x, y, z, qw, qx, qy, qz]
```

### `meta.json` fields

```json
{
  "episode_id": "ep_000001",
  "scene_id": "office.usd",
  "robot": { "name": "nova_carter", "prim_path": "/World/nova_carter" },
  "task": { "type": "language_conditioned_object_approach", "success_radius_m": 1.0 },
  "goal": { "target_category": "monitor", "goal_position_xyz_m": [...] },
  "instruction": { "text": "Move toward the monitor.", "split": "train_id" },
  "spawn": { "tier": "near", "spawn_to_target_dist_m": 1.662 },
  "rollout": {
    "num_steps": 58,
    "terminated_by": "success",
    "success": true,
    "collision_count": 0,
    "final_ne_m": 0.96,
    "trajectory_length_m": 0.70
  }
}
```

---

## Language Templates

**18 training templates** (e.g. `"Go to the {object}."`, `"Move toward the {color} {object}."`) and **12 OOD templates** (e.g. `"Make your way to the {object}."`, `"Park next to the {object}."`) covering a wide range of natural language phrasings.

---

## Action Space

Actions are continuous `[v, ω]` tuples discretised into a 7×7 token grid:
- **v** ∈ [0.0, 1.0] m/s (7 bins)
- **ω** ∈ [−1.5, 1.5] rad/s (7 bins)

---

## Quick-Load Example

```python
import json, numpy as np
from pathlib import Path

EP = Path("data/v1/episodes/ep_000001")
meta    = json.loads((EP / "meta.json").read_text())
actions = np.load(EP / "actions_continuous.npy")   # (N, 2)
poses   = np.load(EP / "poses.npy")                # (N, 7)

from PIL import Image
frame0 = Image.open(EP / "rgb_front" / "000000.png")

print(meta["instruction"]["text"])   # "Move toward the monitor."
print(actions.shape, poses.shape)    # (58, 2)  (58, 7)
```

---

## HuggingFace Dataset Card Assets

Publication-quality assets are in `assets/`:

| Path | Contents |
|---|---|
| `assets/videos/` | 18 trajectory videos (H.264, 15 fps) + 2 montage grids |
| `assets/cinematic/` | 60 multi-camera videos across 12 demo episodes |
| `assets/contact_sheets/` | 4 scene contact-sheet PNGs (4 rows × 5 key frames) |
| `assets/frames/` | 166 individual key-frame PNGs (RGB + RGB-D pairs, depth strips) |

---

## Related research

NavWitness is a follow-up evaluation project on three decisions that endpoint scores can miss. It tests which destinations remain reachable, which object a reference selects, and whether a cancelled goal draws the robot back after a verified switch. [Paper and demonstrations](https://alibustami.github.io/navwitness/) · [Scorer](https://github.com/alibustami/navwitness) · [Numerical evidence](https://huggingface.co/datasets/alibustami/navwitness)

## Citation

```bibtex
@dataset{albustami2026minivla,
  author    = {Albustami, Ali},
  title     = {{MiniVLA-Nav}: A Language-Conditioned Navigation Dataset
               for VLA Training in Isaac Sim},
  year      = {2026},
  publisher = {HuggingFace},
  url       = {https://huggingface.co/datasets/alibustami/miniVLA-Nav}
}
```

---

## License

[Creative Commons Attribution 4.0 International (CC-BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
