# Policy_Hierarchical_SubgoalFlow

**Phase 2 item `HierarchicalPolicy` - S-verification (works + converges on simple data) on LeRobot PushT**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| HierarchicalPolicy | M08 control.action_policy | imitation | from_scratch | pass | 0.773 mean over 8 seeds (range 0.743 - 0.802) |

## Method

Two levels trained jointly: a high-level MLP predicts the observation 16 steps ahead (sub-goal); a low-level rectified-flow policy produces the 16-step action chunk conditioned on the last two observations and the sub-goal (trained with the true future observation, evaluated with the predicted one). Value = 1 - chunk MSE / MSE of the mean train chunk; the details also give the skill with the true sub-goal and the sub-goal prediction skill.

Paper: hierarchical goal-conditioned imitation, e.g. Nachum et al., HIRO (arXiv:1805.08296) for the two-level structure; Lipman et al., Flow Matching (arXiv:2210.02747) for the low level

## Results (LeRobot PushT (low-dimensional observations), 90 / 10 episode split)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| w3_hier | 777 | pass | chunk_skill_vs_mean | 0.759 | 0.099 -> 0.038 | 0.08 | mse_mean_baseline=0.169, steps=200000, peak_vram_gb=0.050 |
| w3_hier_s778 | 778 | pass | chunk_skill_vs_mean | 0.743 | 0.099 -> 0.038 | 0.08 | mse_mean_baseline=0.169, steps=200000, peak_vram_gb=0.050 |
| w3_hier_s779 | 779 | pass | chunk_skill_vs_mean | 0.749 | 0.100 -> 0.038 | 0.08 | mse_mean_baseline=0.169, steps=200000, peak_vram_gb=0.050 |
| w3_hier_s780 | 780 | pass | chunk_skill_vs_mean | 0.790 | 0.099 -> 0.038 | 0.08 | mse_mean_baseline=0.169, steps=200000, peak_vram_gb=0.050 |
| w3_hier_s781 | 781 | pass | chunk_skill_vs_mean | 0.802 | 0.100 -> 0.038 | 0.08 | mse_mean_baseline=0.169, steps=200000, peak_vram_gb=0.050 |
| w3_hier_s782 | 782 | pass | chunk_skill_vs_mean | 0.765 | 0.100 -> 0.038 | 0.08 | mse_mean_baseline=0.169, steps=200000, peak_vram_gb=0.050 |
| w3_hier_s783 | 783 | pass | chunk_skill_vs_mean | 0.802 | 0.100 -> 0.038 | 0.08 | mse_mean_baseline=0.169, steps=200000, peak_vram_gb=0.050 |
| w3_hier_s784 | 784 | pass | chunk_skill_vs_mean | 0.772 | 0.100 -> 0.038 | 0.08 | mse_mean_baseline=0.169, steps=200000, peak_vram_gb=0.050 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| w3_hier_model.pth | w3_hier | `dbc884f1e44e9a97648c7393e16306b7a96175569ec67ec121ad55139112d5a2` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python p2_w3.py --method hier --name w3_hier --minutes 40
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. The FL36 generator comes from the OD repository cloned above; the other data are named in the Results heading.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
