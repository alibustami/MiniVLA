# MiniVLA‑Nav Dataset v0 Specification (Isaac Sim)

**Document type:** Dataset specification (Markdown)  
**Dataset name:** `MiniVLA‑Nav v0`  
**Task:** Language‑Conditioned Object Approach (LCOA)  
**Last updated:** 2026‑03‑07  
**Owner:** Ali (project author)

---

## 0) Purpose and scope

This document defines **Dataset v0** for your MiniVLA thesis project. Dataset v0 is designed to be:

- **Small enough to iterate quickly** (debug sensors, expert, file format, training loop).
- **Structured enough to produce a thesis contribution**, not just a toy recording.
- **Directly aligned with your thesis IO**: **(front RGB‑D + instruction) → (navigation action)**.
- **Expandable** to a larger v1 dataset later (more scenes, more randomization, more episodes).

Dataset v0 is **imitation‑learning (behavior cloning) data**, meaning every timestep includes an expert action label.

---

## 1) Key terminology

### 1.1 Episode
An **episode** is one complete navigation trial:

1. **Reset** world + robot start pose  
2. **Sample** a target object and generate an instruction  
3. **Rollout** a trajectory for up to `max_steps`  
4. **Terminate** on success / collision / timeout  
5. **Save** all stepwise observations + actions + metadata

Dataset v0 is a collection of many such episodes.

### 1.2 Trajectory
A **trajectory** is the time‑ordered sequence of timesteps inside one episode:

- `obs[t]` (RGB‑D, etc.)
- `action[t]`
- `pose[t]`
- optional sensor logs (lidar, imu)

---

## 2) Task definition (locked for v0)

### 2.1 Task name
**Language‑Conditioned Object Approach (LCOA)**

### 2.2 Problem statement
Given:

- A short instruction (e.g., *“Drive to the red chair and stop.”*)
- A front RGB image and aligned depth image at each timestep

The robot must:

- Navigate toward the **instructed target object**
- **Stop** within a specified radius of the target
- Avoid collisions

### 2.3 What v0 is NOT trying to solve
Dataset v0 is **not** intended for:

- Long‑horizon multi‑step language (“go to kitchen, then…”)  
- Full map‑building or global planning benchmarks  
- Real‑world deployment (sim‑only data)  
- Multi‑agent navigation  

Those can be future v1/v2 extensions.

---

## 3) Inputs, outputs, and action conventions

### 3.1 Observations (model inputs)
**Per timestep `t`:**
- `rgb_front[t]`: RGB image (`uint8`, H×W×3)
- `depth_front[t]`: depth aligned to RGB (meters, `float32`, H×W)
- `instruction`: string constant for episode
- *(optional, log only)* robot pose and other sensor streams

### 3.2 Actions (model outputs)
Dataset v0 stores **expert actions** as:

- Continuous control: `action_continuous[t] = (v, ω)`
  - `v`: linear velocity in m/s
  - `ω`: angular velocity in rad/s

**Optional (recommended)** for VLA‑style training later:
- Tokenized control: `action_tokens[t] = (v_bin, ω_bin)` or packed `token_id`

### 3.3 Action limits and discretization (recommended defaults)
You must lock these values early to avoid mixing incompatible datasets.

**Continuous bounds:**
- `v ∈ [0.0, 1.0]` m/s
- `ω ∈ [‑1.5, 1.5]` rad/s

**Token grid (example):**
- `v_bins = 7` evenly spaced in `[0.0, 1.0]`
- `ω_bins = 7` evenly spaced in `[‑1.5, 1.5]`
- Total tokens: `49`

> Note: You can change these later, but v0 should lock them to keep training consistent.

---

## 4) Termination rules and success criteria

### 4.1 Termination conditions
An episode terminates when any condition below becomes true:

1) **SUCCESS**  
2) **FAIL_COLLISION**  
3) **FAIL_TIMEOUT**

### 4.2 Success definition (v0)
Success requires all of:

- Robot is **stopped** (see §4.3)
- Distance from robot to target (2D XY) is ≤ `R_success`
- No collision occurred during the episode

**Recommended default:** `R_success = 1.0 m`

### 4.3 “Stopped” definition (two options)
Pick one and use it everywhere:

**Option A — explicit STOP token**
- If you add a dedicated STOP action, episode ends when STOP is issued.

**Option B — stop‑hold rule (recommended for v0)**
Robot is considered stopped when:

- `|v| < v_eps` and `|ω| < ω_eps` for **K consecutive steps**

Recommended:
- `v_eps = 0.05 m/s`
- `ω_eps = 0.10 rad/s`
- `K = 5 steps`

### 4.4 Timeout
- `max_steps = 300` (recommended v0 default; adjustable)

### 4.5 Collision definition (strict)
Lock a collision definition now for reproducibility.

Recommended v0 setting:
- **Strict collision**: any meaningful collision event ends the episode
- Log `collision_count` and `collision_first_step`

If you implement displacement‑based collision:
- `collision_displacement_threshold_m = 0.10`

---

## 5) Metrics computed from the dataset

Dataset v0 must support these metrics:

### 5.1 Success Rate (SR)
`SR = (# successful episodes) / (total episodes)`

### 5.2 Navigation Error (NE)
`NE = distance(final_robot_xy, target_xy)` in meters

### 5.3 Trajectory Length (TL)
Sum of 2D step‑to‑step distances:

`TL = Σ ||pos_xy[t] − pos_xy[t−1]||`

### 5.4 Collision Rate (CR)
- Either: fraction of episodes with collision
- Or: average collisions per episode

### 5.5 SPL (optional for v0)
SPL requires a shortest‑path oracle distance; you can add SPL once you compute shortest paths using a navmesh/occupancy grid.

---

## 6) Dataset v0 size and splits (proposal)

### 6.1 Why v0 should be ~500–600 episodes
v0 exists to validate:
- Episode structure
- Expert controller quality
- Training pipeline end‑to‑end
- Generalization evaluation setup (OOD language + OOD objects)

### 6.2 Episode count (recommended)
**Dataset v0 total:** **600 episodes**

### 6.3 Splits (v0)
| Split | Purpose | Episodes |
|---|---:|---:|
| `train_id` | in‑distribution training | 360 |
| `val_id` | tuning / early stopping | 60 |
| `test_id` | in‑distribution evaluation | 60 |
| `test_ood_lang` | unseen templates + synonyms | 60 |
| `test_ood_obj` | held‑out object categories | 60 |
| **Total** |  | **600** |

### 6.4 Target categories (v0)
Select **8 object categories** that exist in the scene (examples):
- chair, sofa/couch, table, monitor/tv, plant, trash can, fire extinguisher, whiteboard

**Seen vs held‑out categories:**
- 6 categories in train/val/test_id  
- 2 categories reserved for `test_ood_obj`

> Important: “held‑out object categories” means the model never sees those categories in training, only at test time.

---

## 7) Scenes, robot, and sensors

### 7.1 Scene(s)
- **Primary v0 scene:** `office.usd` (Isaac Sim office environment)
- Optional: a simple empty room for debugging expert stability

### 7.2 Robot
- Differential‑drive platform: Nova Carter (current choice)
- Robot root prim path: `/World/nova_carter` (or your configured value)

### 7.3 Sensor suite (v0)
**Required streams (recorded every step):**
- `rgb_front` (PNG)
- `depth_front` (Numpy `.npy` float32, meters)
- `seg_front` (PNG: semantic or instance IDs)
- `pose` (position + quaternion)
- `action` continuous (+ optional token)

**Optional streams (log‑only):**
- lidar point cloud
- IMU
- additional cameras (left/right/back)

---

## 8) Instruction set design

### 8.1 Template pools (train vs OOD)
Define two pools:

- `templates_train` (12 templates)
- `templates_ood` (8 templates, held out for `test_ood_lang`)

Also define a synonym table for verbs like:
- go to, drive to, approach, head toward, navigate to, move toward
and stop words:
- stop, halt, come to a stop

### 8.2 Example templates

**Train templates (12):**
1. Go to the {object}.  
2. Drive to the {object} and stop.  
3. Approach the {object}.  
4. Move toward the {object}.  
5. Navigate to the {object}.  
6. Go to the {color} {object}.  
7. Drive to the {color} {object} and stop.  
8. Approach the {color} {object}.  
9. Head to the {object}.  
10. Move to the {object} and halt.  
11. Go to the {object} in front of you.  
12. Drive toward the {object} until you reach it.  

**OOD templates (8):**
1. Make your way to the {object}.  
2. Proceed to the {object}.  
3. Find the {object} and come to a stop.  
4. Roll over to the {color} {object}.  
5. Go straight to the {object}.  
6. Close in on the {object}.  
7. Reach the {object} and stop there.  
8. Move until you’re beside the {object}.  

---

## 9) Expert policy (how labels are produced)

### 9.1 Why an expert is required
This dataset is for imitation learning. To label actions automatically, you need an expert controller that can reliably reach targets using simulator ground truth.

### 9.2 Expert v0 logic (per step)
Inputs:
- segmentation mask (target instance/semantic ID)
- depth image
- optional obstacle proximity (lidar or depth thresholding)

Policy:
1) If target not visible → rotate slowly (search)  
2) If visible:
   - compute mask centroid `(cx, cy)`
   - compute pixel error from image center
   - set `ω` proportional to horizontal error
   - set `v` proportional to distance (from depth at centroid or median depth over mask)
3) If distance ≤ stop distance → output stop
4) Safety rule: if obstacle too close → slow or turn away

### 9.3 Expert acceptance gate (before generating full v0)
Before generating 600 episodes:
- Run **50 trials** in a simple environment
- Expert should reach **≥80% success**
- Log distance‑to‑goal curves to confirm stable behavior

If this gate fails, fix expert/sampling before mass generation.

---

## 10) Sampling strategy (start poses, goal selection, balancing)

### 10.1 Target selection
Per episode:
- sample a category (balanced)
- sample a target instance (prim path)
- optionally sample attributes (color) if available

### 10.2 Start pose selection (recommended v0 approach)
Use one of the following:

**Approach A (recommended): curated spawn points**
- Manually define 20–40 safe (x,y,yaw) spawn points
- Sample uniformly

**Approach B: random sample + rejection**
- sample pose within bounds
- teleport robot, step a few frames
- reject if collision/too close to obstacles

### 10.3 Balancing
To avoid bias:
- equal episodes per seen category in `train_id`
- equal per held‑out category in `test_ood_obj`
- balanced use of templates within each split
- avoid generating only “easy” episodes (target always close and centered)

---

## 11) Storage format (folders + schemas)

### 11.1 Root directory structure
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
        000000.png
        ...
      depth_front/
        000000.npy
        ...
      seg_front/
        000000.png
        ...
```

### 11.2 Episode `meta.json` (required fields)
```json
{
  "dataset_version": "v0.1",
  "episode_id": "ep_000001",
  "scene_id": "office.usd",
  "robot": {
    "name": "nova_carter",
    "prim_path": "/World/nova_carter"
  },
  "task": {
    "type": "language_conditioned_object_approach",
    "success_radius_m": 1.0,
    "max_steps": 300,
    "collision_mode": "strict",
    "collision_displacement_threshold_m": 0.10,
    "stop_rule": {
      "type": "stop_hold",
      "v_eps": 0.05,
      "w_eps": 0.10,
      "hold_steps": 5
    }
  },
  "goal": {
    "target_category": "chair",
    "target_id": "chair_03",
    "target_prim_path": "/World/.../Chair_03",
    "goal_position_xyz_m": [0.0, 0.0, 0.0]
  },
  "instruction": {
    "text": "Drive to the black chair and stop.",
    "template_id": "train_07",
    "split": "train_id"
  },
  "rollout": {
    "num_steps": 214,
    "terminated_by": "success",
    "success": true,
    "collision_count": 0,
    "final_ne_m": 0.63,
    "trajectory_length_m": 8.91
  },
  "sensors": {
    "rgb_front": {"resolution": [640, 640], "format": "png"},
    "depth_front": {"resolution": [640, 640], "units": "m", "format": "npy"},
    "seg_front": {"resolution": [640, 640], "type": "instance", "format": "png"}
  },
  "created_utc": "2026-03-07T00:00:00Z"
}
```

### 11.3 Arrays (required shapes)
- `actions_continuous.npy`: `(T, 2)` float32 → `[v, ω]`
- `actions_tokens.npy`: `(T, 2)` int16 → `[v_bin, ω_bin]` (or `(T,)` packed token)
- `poses.npy`: `(T, 7)` float32 → `[x, y, z, qw, qx, qy, qz]`

---

## 12) Dataset integrity and quality checks

### 12.1 Integrity checks (must pass)
Implement a verification script that checks:
- all modalities have identical `T`
- all frames exist and load
- depth finite and positive
- segmentation has target pixels sometimes
- actions within bounds
- `terminated_by` is valid

### 12.2 Summary stats report (must produce)
Generate a report with:
- episodes per split
- episodes per category
- average episode length
- SR per split
- collision rate distribution
- NE distribution

### 12.3 Visual spot checks (recommended)
Export:
- 10 success videos
- 10 failure videos (collision/timeout/target lost)
- overlay segmentation centroid on RGB for debugging

---

## 13) Reproducibility requirements

Store in `dataset_meta.json`:

- Isaac Sim version
- scene USD path and asset root
- robot USD reference path
- sensor resolutions and calibration (if available)
- physics timestep `dt`
- random seeds
- generator code git commit hash
- target list and templates used

---

## 14) Deliverables checklist (v0 is “done” when…)

### Must‑have
- [ ] `episodes/` contains ≥500 episodes (recommended 600)
- [ ] `targets.yaml` and both template YAML files exist
- [ ] `splits/*.txt` lists are present and correct
- [ ] `dataset_meta.json` exists
- [ ] `verify_dataset.py` passes on the full dataset
- [ ] Expert acceptance gate passed before full generation

### Nice‑to‑have (stronger thesis contribution)
- [ ] OOD language split using held‑out templates + synonyms
- [ ] OOD object split with held‑out categories
- [ ] Baseline BC training results reported per split (SR/NE/TL)

---

## 15) References (internal project docs)
This v0 specification is based on the goals and structure described in your uploaded project PDFs:
- **VLA Thesis.pdf** (task definition, expert policy concept, RGB‑D + instruction IO)
- **MiniVLA.pdf** (weekly plan and dataset v0/v1 sizing, evaluation focus)
- **VLNVerse.pdf** (navigation dataset/metric conventions including collisions)
- Additional Isaac Sim documentation is used for implementation details (MobilityGen, sensor annotations).

