## Nominal suite, direct execution

| run                  | model                                   | robot   | n   | success   | ci95         | time_s   | no_grasp   | dropped   | wrong_obj   |
|:---------------------|:----------------------------------------|:--------|:----|:----------|:-------------|:---------|:-----------|:----------|:------------|
| action_only_s0       | action-only (no world-action branch)    | Panda   | 50  | 0.50      | [0.37, 0.63] | 4.48     | 0.36       | 0.08      | 0.00        |
| frozen_only_long_s0  | frozen features only, 12,000 steps      | Panda   | 50  | 0.86      | [0.74, 0.93] | 4.32     | 0.08       | 0.02      | 0.00        |
| frozen_only_s0       | frozen features only (no pixel pathway) | Panda   | 50  | 0.52      | [0.39, 0.65] | 4.65     | 0.30       | 0.14      | 0.00        |
| mix_75_25_s0         | Panda 75 / UR5e 25                      | Panda   | 50  | 0.38      | [0.26, 0.52] | 4.20     | 0.34       | 0.24      | 0.00        |
| mix_quality_s0       | 50 / 50, quality-weighted               | Panda   | 50  | 0.36      | [0.24, 0.50] | 4.20     | 0.38       | 0.24      | 0.00        |
| no_aux_s0            | no auxiliary object-position loss       | Panda   | 50  | 0.14      | [0.07, 0.26] | 7.34     | 0.46       | 0.06      | 0.10        |
| scripted             | scripted demonstrator (privileged)      | Panda   | 50  | 1.00      | [0.93, 1.00] | 3.29     | 0.00       | 0.00      | 0.00        |
| shared_masked_s0     | shared masked head                      | Panda   | 50  | 0.30      | [0.19, 0.44] | 5.81     | 0.38       | 0.30      | 0.00        |
| shared_sep_long_s0   | UniWAM, 12,000 steps                    | Panda   | 50  | 0.90      | [0.79, 0.96] | 4.45     | 0.02       | 0.08      | 0.00        |
| shared_sep_s0        | UniWAM (shared trunk, separate heads)   | Panda   | 50  | 0.56      | [0.42, 0.69] | 4.70     | 0.32       | 0.06      | 0.02        |
| single_panda_long_s0 | Panda data only, 12,000 steps           | Panda   | 50  | 0.62      | [0.48, 0.74] | 4.40     | 0.16       | 0.20      | 0.00        |
| single_panda_s0      | Panda data only                         | Panda   | 50  | 0.32      | [0.21, 0.46] | 3.94     | 0.36       | 0.26      | 0.00        |
| wam_consistency_s0   | + consistency loss                      | Panda   | 50  | 0.56      | [0.42, 0.69] | 5.27     | 0.30       | 0.12      | 0.00        |
| wam_ensemble3_s0     | 3-head world-action ensemble            | Panda   | 50  | 0.40      | [0.28, 0.54] | 4.86     | 0.40       | 0.16      | 0.00        |
| action_only_s0       | action-only (no world-action branch)    | UR5e    | 50  | 0.52      | [0.39, 0.65] | 5.67     | 0.34       | 0.08      | 0.02        |
| frozen_only_long_s0  | frozen features only, 12,000 steps      | UR5e    | 50  | 0.74      | [0.60, 0.84] | 5.04     | 0.10       | 0.12      | 0.04        |
| frozen_only_s0       | frozen features only (no pixel pathway) | UR5e    | 50  | 0.22      | [0.13, 0.35] | 5.49     | 0.50       | 0.26      | 0.00        |
| mix_75_25_s0         | Panda 75 / UR5e 25                      | UR5e    | 50  | 0.16      | [0.08, 0.29] | 4.94     | 0.54       | 0.28      | 0.00        |
| mix_quality_s0       | 50 / 50, quality-weighted               | UR5e    | 50  | 0.22      | [0.13, 0.35] | 4.56     | 0.56       | 0.16      | 0.00        |
| no_aux_s0            | no auxiliary object-position loss       | UR5e    | 50  | 0.14      | [0.07, 0.26] | 7.44     | 0.58       | 0.08      | 0.18        |
| scripted             | scripted demonstrator (privileged)      | UR5e    | 50  | 1.00      | [0.93, 1.00] | 3.22     | 0.00       | 0.00      | 0.00        |
| shared_masked_s0     | shared masked head                      | UR5e    | 50  | 0.42      | [0.29, 0.56] | 5.30     | 0.46       | 0.10      | 0.00        |
| shared_sep_long_s0   | UniWAM, 12,000 steps                    | UR5e    | 50  | 0.86      | [0.74, 0.93] | 4.78     | 0.06       | 0.08      | 0.00        |
| shared_sep_s0        | UniWAM (shared trunk, separate heads)   | UR5e    | 50  | 0.48      | [0.35, 0.61] | 5.68     | 0.24       | 0.20      | 0.00        |
| single_ur5e_s0       | UR5e data only                          | UR5e    | 50  | 0.42      | [0.29, 0.56] | 5.74     | 0.42       | 0.14      | 0.00        |
| wam_consistency_s0   | + consistency loss                      | UR5e    | 50  | 0.28      | [0.17, 0.42] | 5.73     | 0.32       | 0.32      | 0.00        |
| wam_ensemble3_s0     | 3-head world-action ensemble            | UR5e    | 50  | 0.36      | [0.24, 0.50] | 6.37     | 0.46       | 0.12      | 0.00        |

## Paired differences vs shared_sep_s0

| robot   | run                | vs            | pairs   | diff   | ci95           | mcnemar_p   |
|:--------|:-------------------|:--------------|:--------|:-------|:---------------|:------------|
| Panda   | action_only_s0     | shared_sep_s0 | 50      | -0.06  | [-0.20, +0.08] | 0.581       |
| Panda   | frozen_only_s0     | shared_sep_s0 | 50      | -0.04  | [-0.20, +0.12] | 0.815       |
| Panda   | mix_75_25_s0       | shared_sep_s0 | 50      | -0.18  | [-0.32, -0.04] | 0.035       |
| Panda   | mix_quality_s0     | shared_sep_s0 | 50      | -0.20  | [-0.34, -0.06] | 0.021       |
| Panda   | no_aux_s0          | shared_sep_s0 | 50      | -0.42  | [-0.58, -0.24] | <0.001      |
| Panda   | shared_masked_s0   | shared_sep_s0 | 50      | -0.26  | [-0.40, -0.10] | 0.004       |
| Panda   | shared_sep_long_s0 | shared_sep_s0 | 50      | 0.34   | [+0.18, +0.50] | <0.001      |
| Panda   | single_panda_s0    | shared_sep_s0 | 50      | -0.24  | [-0.40, -0.06] | 0.017       |
| Panda   | wam_consistency_s0 | shared_sep_s0 | 50      | 0.00   | [-0.12, +0.14] | 1.000       |
| Panda   | wam_ensemble3_s0   | shared_sep_s0 | 50      | -0.16  | [-0.30, -0.02] | 0.057       |
| UR5e    | action_only_s0     | shared_sep_s0 | 50      | 0.04   | [-0.14, +0.20] | 0.824       |
| UR5e    | frozen_only_s0     | shared_sep_s0 | 50      | -0.26  | [-0.42, -0.10] | 0.004       |
| UR5e    | mix_75_25_s0       | shared_sep_s0 | 50      | -0.32  | [-0.46, -0.20] | <0.001      |
| UR5e    | mix_quality_s0     | shared_sep_s0 | 50      | -0.26  | [-0.44, -0.08] | 0.015       |
| UR5e    | no_aux_s0          | shared_sep_s0 | 50      | -0.34  | [-0.50, -0.18] | <0.001      |
| UR5e    | shared_masked_s0   | shared_sep_s0 | 50      | -0.06  | [-0.26, +0.14] | 0.690       |
| UR5e    | shared_sep_long_s0 | shared_sep_s0 | 50      | 0.38   | [+0.22, +0.54] | <0.001      |
| UR5e    | single_ur5e_s0     | shared_sep_s0 | 50      | -0.06  | [-0.24, +0.12] | 0.664       |
| UR5e    | wam_consistency_s0 | shared_sep_s0 | 50      | -0.20  | [-0.36, -0.04] | 0.031       |
| UR5e    | wam_ensemble3_s0   | shared_sep_s0 | 50      | -0.12  | [-0.28, +0.04] | 0.238       |

## Paired differences vs shared_sep_long_s0

| robot   | run                  | vs                 | pairs   | diff   | ci95           | mcnemar_p   |
|:--------|:---------------------|:-------------------|:--------|:-------|:---------------|:------------|
| Panda   | frozen_only_long_s0  | shared_sep_long_s0 | 50      | -0.04  | [-0.16, +0.08] | 0.754       |
| Panda   | single_panda_long_s0 | shared_sep_long_s0 | 50      | -0.28  | [-0.44, -0.10] | 0.004       |
| UR5e    | frozen_only_long_s0  | shared_sep_long_s0 | 50      | -0.12  | [-0.26, +0.00] | 0.146       |

## E8: direct execution vs predictive selection

| model            | robot   | suite         | lambda_u   | cand_std   | margin   | chooser       | n   | direct   | select   | diff   | ci95           | mcnemar_p   |
|:-----------------|:--------|:--------------|:-----------|:-----------|:---------|:--------------|:----|:---------|:---------|:-------|:---------------|:------------|
| shared_sep_s0    | Panda   | nominal       | 0.00       | 0.10       | 0.00     | progress head | 50  | 0.56     | 0.48     | -0.08  | [-0.20, +0.04] | 0.344       |
| shared_sep_s0    | Panda   | nominal       | 0.00       | 0.10       | 0.00     | random        | 50  | 0.56     | 0.44     | -0.12  | [-0.26, +0.02] | 0.180       |
| shared_sep_s0    | Panda   | nominal       | 0.00       | 0.60       | 0.00     | progress head | 50  | 0.56     | 0.02     | -0.54  | [-0.68, -0.40] | <0.001      |
| shared_sep_s0    | Panda   | ood_positions | 0.00       | 0.10       | 0.00     | progress head | 30  | 0.13     | 0.10     | -0.03  | [-0.20, +0.13] | 1.000       |
| shared_sep_s0    | Panda   | ood_positions | 0.00       | 0.60       | 0.00     | progress head | 30  | 0.13     | 0.00     | -0.13  | [-0.27, -0.03] | 0.125       |
| shared_sep_s0    | UR5e    | nominal       | 0.00       | 0.10       | 0.00     | progress head | 50  | 0.48     | 0.48     | 0.00   | [-0.16, +0.16] | 1.000       |
| shared_sep_s0    | UR5e    | nominal       | 0.00       | 0.10       | 0.00     | random        | 50  | 0.48     | 0.46     | -0.02  | [-0.14, +0.10] | 1.000       |
| shared_sep_s0    | UR5e    | nominal       | 0.00       | 0.60       | 0.00     | progress head | 50  | 0.48     | 0.06     | -0.42  | [-0.58, -0.26] | <0.001      |
| shared_sep_s0    | UR5e    | ood_positions | 0.00       | 0.10       | 0.00     | progress head | 30  | 0.27     | 0.27     | 0.00   | [-0.13, +0.13] | 1.000       |
| shared_sep_s0    | UR5e    | ood_positions | 0.00       | 0.60       | 0.00     | progress head | 30  | 0.27     | 0.03     | -0.23  | [-0.40, -0.10] | 0.016       |
| wam_ensemble3_s0 | Panda   | nominal       | 0.00       | 0.10       | 0.00     | progress head | 50  | 0.40     | 0.34     | -0.06  | [-0.22, +0.10] | 0.629       |
| wam_ensemble3_s0 | Panda   | nominal       | 1.00       | 0.10       | 0.00     | progress head | 50  | 0.40     | 0.30     | -0.10  | [-0.26, +0.08] | 0.359       |
| wam_ensemble3_s0 | Panda   | ood_positions | 0.00       | 0.10       | 0.00     | progress head | 30  | 0.17     | 0.03     | -0.13  | [-0.30, +0.00] | 0.219       |
| wam_ensemble3_s0 | Panda   | ood_positions | 1.00       | 0.10       | 0.00     | progress head | 30  | 0.17     | 0.10     | -0.07  | [-0.20, +0.07] | 0.625       |
| wam_ensemble3_s0 | UR5e    | nominal       | 0.00       | 0.10       | 0.00     | progress head | 50  | 0.36     | 0.24     | -0.12  | [-0.28, +0.06] | 0.263       |
| wam_ensemble3_s0 | UR5e    | nominal       | 1.00       | 0.10       | 0.00     | progress head | 50  | 0.36     | 0.28     | -0.08  | [-0.26, +0.10] | 0.523       |
| wam_ensemble3_s0 | UR5e    | ood_positions | 0.00       | 0.10       | 0.00     | progress head | 30  | 0.13     | 0.13     | 0.00   | [-0.13, +0.13] | 1.000       |
| wam_ensemble3_s0 | UR5e    | ood_positions | 1.00       | 0.10       | 0.00     | progress head | 30  | 0.13     | 0.13     | 0.00   | [-0.13, +0.13] | 1.000       |

## E9: perturbed suites

| model        | robot   | suite         | n   | success   | ci95         | time_s   | no_grasp   | dropped   | wrong_obj   |
|:-------------|:--------|:--------------|:----|:----------|:-------------|:---------|:-----------|:----------|:------------|
| 12,000 steps | Panda   | displacement  | 30  | 0.70      | [0.52, 0.83] | 5.08     | 0.07       | 0.23      | 0.00        |
| 12,000 steps | Panda   | heavy_cube    | 30  | 0.93      | [0.79, 0.98] | 4.15     | 0.03       | 0.03      | 0.00        |
| 12,000 steps | Panda   | low_friction  | 30  | 0.87      | [0.70, 0.95] | 4.19     | 0.03       | 0.10      | 0.00        |
| 12,000 steps | Panda   | nominal       | 50  | 0.90      | [0.79, 0.96] | 4.45     | 0.02       | 0.08      | 0.00        |
| 12,000 steps | Panda   | ood_positions | 30  | 0.23      | [0.12, 0.41] | 5.11     | 0.40       | 0.33      | 0.00        |
| 12,000 steps | Panda   | sensor_noise  | 30  | 0.90      | [0.74, 0.97] | 5.11     | 0.07       | 0.03      | 0.00        |
| 12,000 steps | UR5e    | displacement  | 30  | 0.60      | [0.42, 0.75] | 5.79     | 0.23       | 0.10      | 0.00        |
| 12,000 steps | UR5e    | heavy_cube    | 30  | 0.97      | [0.83, 0.99] | 4.47     | 0.00       | 0.03      | 0.00        |
| 12,000 steps | UR5e    | low_friction  | 30  | 0.80      | [0.63, 0.90] | 4.33     | 0.00       | 0.20      | 0.00        |
| 12,000 steps | UR5e    | nominal       | 50  | 0.86      | [0.74, 0.93] | 4.78     | 0.06       | 0.08      | 0.00        |
| 12,000 steps | UR5e    | ood_positions | 30  | 0.43      | [0.27, 0.61] | 6.30     | 0.30       | 0.13      | 0.00        |
| 12,000 steps | UR5e    | sensor_noise  | 30  | 0.63      | [0.46, 0.78] | 7.33     | 0.07       | 0.17      | 0.00        |
| 4,000 steps  | Panda   | displacement  | 30  | 0.40      | [0.25, 0.58] | 5.95     | 0.43       | 0.13      | 0.00        |
| 4,000 steps  | Panda   | heavy_cube    | 30  | 0.53      | [0.36, 0.70] | 4.85     | 0.37       | 0.07      | 0.00        |
| 4,000 steps  | Panda   | low_friction  | 30  | 0.47      | [0.30, 0.64] | 4.69     | 0.43       | 0.10      | 0.00        |
| 4,000 steps  | Panda   | nominal       | 50  | 0.56      | [0.42, 0.69] | 4.70     | 0.32       | 0.06      | 0.02        |
| 4,000 steps  | Panda   | ood_positions | 30  | 0.13      | [0.05, 0.30] | 7.53     | 0.53       | 0.27      | 0.00        |
| 4,000 steps  | Panda   | sensor_noise  | 30  | 0.37      | [0.22, 0.54] | 5.85     | 0.37       | 0.23      | 0.00        |
| 4,000 steps  | UR5e    | displacement  | 30  | 0.23      | [0.12, 0.41] | 5.84     | 0.37       | 0.33      | 0.00        |
| 4,000 steps  | UR5e    | heavy_cube    | 30  | 0.57      | [0.39, 0.73] | 5.66     | 0.27       | 0.10      | 0.00        |
| 4,000 steps  | UR5e    | low_friction  | 30  | 0.30      | [0.17, 0.48] | 5.36     | 0.30       | 0.40      | 0.00        |
| 4,000 steps  | UR5e    | nominal       | 50  | 0.48      | [0.35, 0.61] | 5.68     | 0.24       | 0.20      | 0.00        |
| 4,000 steps  | UR5e    | ood_positions | 30  | 0.27      | [0.14, 0.44] | 8.19     | 0.47       | 0.17      | 0.00        |
| 4,000 steps  | UR5e    | sensor_noise  | 30  | 0.30      | [0.17, 0.48] | 7.29     | 0.27       | 0.37      | 0.00        |

## Training logs (last validation)

| run                  | params   | val_action_l1_panda   | val_action_l1_ur5e   | val_world_mse   | val_cube_xy_err_cm   |
|:---------------------|:---------|:----------------------|:---------------------|:----------------|:---------------------|
| action_only_s0       | 440302   | 0.25                  | 0.23                 |                 | 1.80                 |
| frozen_only_long_s0  | 564494   | 0.24                  | 0.20                 | 0.23            | 1.42                 |
| frozen_only_s0       | 564494   | 0.25                  | 0.23                 | 0.30            | 1.86                 |
| mix_75_25_s0         | 600686   | 0.24                  | 0.25                 | 0.32            | 1.88                 |
| mix_quality_s0       | 600686   | 0.25                  | 0.23                 | 0.30            | 1.85                 |
| no_aux_s0            | 599135   | 0.26                  | 0.24                 | 0.29            |                      |
| shared_masked_s0     | 597970   | 0.25                  | 0.23                 | 0.29            | 1.64                 |
| shared_sep_long_s0   | 600686   | 0.23                  | 0.21                 | 0.23            | 1.36                 |
| shared_sep_s0        | 600686   | 0.25                  | 0.24                 | 0.29            | 1.72                 |
| single_panda_long_s0 | 600686   | 0.23                  |                      | 0.23            | 1.86                 |
| single_panda_s0      | 600686   | 0.24                  |                      | 0.28            | 2.23                 |
| single_ur5e_s0       | 600686   |                       | 0.22                 | 0.26            | 1.93                 |
| wam_consistency_s0   | 600686   | 0.25                  | 0.24                 | 0.30            | 1.74                 |
| wam_ensemble3_s0     | 912046   | 0.25                  | 0.24                 | 0.30            | 1.73                 |

## Open-loop metrics (validation episodes)

| run                  | embodiment   | n_episodes   | grasp_xy_err_cm   | grasp_z_err_cm   | val_action_l1   | aux_cube_xy_err_cm   | aux_pregrasp_rel_err_cm   | aux_pregrasp_frames   |
|:---------------------|:-------------|:-------------|:------------------|:-----------------|:----------------|:---------------------|:--------------------------|:----------------------|
| action_only_s0       | franka_panda | 37           | 1.08              | 1.42             | 0.25            | 1.97                 | 0.68                      | 110.00                |
| action_only_s0       | ur5e         | 44           | 1.50              | 0.87             | 0.23            | 1.76                 | 0.54                      | 120.00                |
| frozen_only_long_s0  | franka_panda | 37           | 1.17              | 0.82             | 0.24            | 1.57                 | 0.52                      | 110.00                |
| frozen_only_long_s0  | ur5e         | 44           | 1.32              | 0.69             | 0.20            | 1.38                 | 0.43                      | 120.00                |
| frozen_only_s0       | franka_panda | 37           | 1.28              | 1.05             | 0.25            | 2.00                 | 0.87                      | 110.00                |
| frozen_only_s0       | ur5e         | 44           | 1.55              | 0.80             | 0.23            | 1.79                 | 0.61                      | 120.00                |
| mix_75_25_s0         | franka_panda | 37           | 1.34              | 1.45             | 0.24            | 1.95                 | 0.61                      | 110.00                |
| mix_75_25_s0         | ur5e         | 44           | 1.47              | 1.03             | 0.25            | 1.96                 | 0.70                      | 120.00                |
| mix_quality_s0       | franka_panda | 37           | 1.43              | 1.07             | 0.25            | 1.98                 | 0.87                      | 110.00                |
| mix_quality_s0       | ur5e         | 44           | 1.64              | 0.85             | 0.23            | 1.85                 | 0.75                      | 120.00                |
| no_aux_s0            | franka_panda | 37           | 1.90              | 1.11             | 0.26            |                      |                           |                       |
| no_aux_s0            | ur5e         | 44           | 1.88              | 0.92             | 0.24            |                      |                           |                       |
| shared_masked_s0     | franka_panda | 37           | 1.68              | 1.14             | 0.25            | 1.79                 | 0.55                      | 110.00                |
| shared_masked_s0     | ur5e         | 44           | 1.54              | 0.98             | 0.23            | 1.64                 | 0.52                      | 120.00                |
| shared_sep_long_s0   | franka_panda | 37           | 0.92              | 1.26             | 0.23            | 1.45                 | 0.42                      | 110.00                |
| shared_sep_long_s0   | ur5e         | 44           | 1.24              | 0.59             | 0.21            | 1.27                 | 0.45                      | 120.00                |
| shared_sep_s0        | franka_panda | 37           | 1.29              | 1.63             | 0.25            | 1.89                 | 0.57                      | 110.00                |
| shared_sep_s0        | ur5e         | 44           | 1.37              | 1.04             | 0.24            | 1.68                 | 0.61                      | 120.00                |
| single_panda_long_s0 | franka_panda | 37           | 1.38              | 0.96             | 0.23            | 1.88                 | 0.63                      | 110.00                |
| single_panda_s0      | franka_panda | 37           | 1.27              | 1.25             | 0.24            | 2.20                 | 0.67                      | 110.00                |
| single_ur5e_s0       | ur5e         | 44           | 1.40              | 0.74             | 0.22            | 1.92                 | 0.61                      | 120.00                |
| wam_consistency_s0   | franka_panda | 37           | 1.22              | 2.07             | 0.25            | 1.92                 | 0.56                      | 110.00                |
| wam_consistency_s0   | ur5e         | 44           | 1.43              | 1.14             | 0.24            | 1.75                 | 0.60                      | 120.00                |
| wam_ensemble3_s0     | franka_panda | 37           | 1.45              | 1.52             | 0.25            | 1.97                 | 0.61                      | 110.00                |
| wam_ensemble3_s0     | ur5e         | 44           | 1.61              | 1.01             | 0.24            | 1.67                 | 0.62                      | 120.00                |
