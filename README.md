# FLOW_SceneFlow_NSFP

**Phase 2 item `SceneFlow_Estimation` - S-verification FAILED on KITTI tracking 0005 LiDAR pairs - challengers welcome**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| SceneFlow_Estimation | M01 perception.tracking_motion | self_supervised (run-time optimisation) | from_scratch | fail(not_converging) | no passing run |

## Method

Neural Scene Flow Prior: for each LiDAR pair an MLP (8 x 128) mapping a point to its flow is optimised at run time on the Chamfer distance between the warped source and the target. Ego motion is removed first with the OXTS poses; ground (z < -1.4 m) and points beyond 35 m are dropped; 8,192 points. Value = 1 - Chamfer(source + flow, target) / Chamfer(ego-compensated source, target).

Paper: Li et al., Neural Scene Flow Prior (arXiv:2111.01253)

## Results (KITTI tracking sequence 0005, frames 0-99 (left colour camera, Velodyne, OXTS), every 10th frame held out; pairs (t, t+1) for t = 0, 10, ..., 90)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| w4_sflow | 777 | fail(not_converging) | chamfer_improvement | 0.215 | 0.367 -> 0.309 | 0.07 | peak_vram_gb=0.860 |
| w4_sflow_s778 | 778 | fail(not_converging) | chamfer_improvement | 0.212 | 0.374 -> 0.312 | 0.07 | peak_vram_gb=0.860 |
| w4_sflow_s779 | 779 | fail(not_converging) | chamfer_improvement | 0.210 | 0.375 -> 0.314 | 0.07 | peak_vram_gb=0.860 |
| w4_sflow_s780 | 780 | fail(not_converging) | chamfer_improvement | 0.211 | 0.373 -> 0.312 | 0.07 | peak_vram_gb=0.860 |
| w4_sflow_s781 | 781 | fail(not_converging) | chamfer_improvement | 0.211 | 0.366 -> 0.309 | 0.07 | peak_vram_gb=0.860 |
| w4_sflow_s782 | 782 | fail(not_converging) | chamfer_improvement | 0.224 | 0.369 -> 0.308 | 0.07 | peak_vram_gb=0.860 |

## Known failures - challengers welcome

**This method did not pass the S rule here (seed 777).** They are kept as they are: no tuning was done after the failure. The mean in the Status table uses the passing runs only, so read it together with this table. The verdict, the reason and the full logs (`results/<run>/result.json`, `loss.jsonl`) are published so that the failure can be checked.

| run | seed | S verdict | reason / value |
|---|---|---|---|
| w4_sflow | 777 | fail(not_converging) | last10/first10=0.841 > 0.8 |
| w4_sflow_s778 | 778 | fail(not_converging) | last10/first10=0.836 > 0.8 |
| w4_sflow_s779 | 779 | fail(not_converging) | last10/first10=0.837 > 0.8 |
| w4_sflow_s780 | 780 | fail(not_converging) | last10/first10=0.835 > 0.8 |
| w4_sflow_s781 | 781 | fail(not_converging) | last10/first10=0.845 > 0.8 |
| w4_sflow_s782 | 782 | fail(not_converging) | last10/first10=0.834 > 0.8 |

**Looking for challengers.** If you can make this method converge or pass on the same data and budget - a fix, a better setting, a bug report in `code/` - please open an Issue or a Pull Request with your change and the resulting `results/<run>/` files. The S rule above is the bar; a run that meets it will be added to this table with credit.

Why it fails the S rule: the flow does improve the Chamfer distance by about 21 % on every seed (value 0.21, minimum 0.10), but the loss rule asks the last 10 % of the iterations to be <= 0.8 x the first 10 %. Two LiDAR sweeps never sample the same surface points, so the Chamfer distance has a floor well above zero and the relative drop stays near 0.8. The rule was not changed for this item. Ideas for a challenger: a loss measured above the sampling floor (for example against a resampled copy of the target), more points, or a supervised scene-flow model with ground truth.

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

No trained weights: the public pretrained weights named under Method are downloaded at run time and are not redistributed here.

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python p2_w4.py --method sflow --name w4_sflow
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. The FL36 generator comes from the OD repository cloned above; the other data are named in the Results heading.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
