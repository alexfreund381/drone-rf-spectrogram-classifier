| run | model | pretrained_weights | split | n_images | n_groups | accuracy | balanced_accuracy | macro_f1 | recall_drone | precision_drone | false_positive_rate | group_macro_f1 | best_epoch | wall_seconds | split_hash | macro_f1_ci95_low | macro_f1_ci95_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a0_brightness | baseline_brightness | n/a | val | 1671 | 98 | 0.6840 | 0.5005 | 0.4080 | 0.9991 | 0.6842 | 0.9981 | 0.4096 |  |  | ddfcbce03785a3af | 0.3720 | 0.4395 |
| a0_energy | baseline_energy | n/a | val | 1671 | 98 | 0.9108 | 0.9002 | 0.8975 | 0.9291 | 0.9398 | 0.1288 | 1.0000 |  |  | ddfcbce03785a3af | 0.8736 | 0.9177 |
| a0_majority | baseline_majority | n/a | val | 1671 | 98 | 0.6840 | 0.5000 | 0.4062 | 1.0000 | 0.6840 | 1.0000 | 0.4096 |  |  | ddfcbce03785a3af | 0.3711 | 0.4362 |
| c1_scratch_cnn_all_snr | scratch_cnn | none (random init) | val | 1671 | 98 | 0.9659 | 0.9659 | 0.9610 | 0.9659 | 0.9840 | 0.0341 | 1.0000 | 10 | 171.7866 | ddfcbce03785a3af | 0.9460 | 0.9711 |
| c1b_resnet18_all_snr | resnet18 | ResNet18_Weights.IMAGENET1K_V1 | val | 1671 | 98 | 0.9820 | 0.9828 | 0.9794 | 0.9808 | 0.9929 | 0.0152 | 1.0000 | 7 | 166.0387 | ddfcbce03785a3af | 0.9707 | 0.9868 |
| t0_baseline | scratch_cnn | none (random init) | val | 1671 | 98 | 0.9491 | 0.9333 | 0.9402 | 0.9764 | 0.9506 | 0.1098 | 1.0000 | 5 | 101.2418 | ddfcbce03785a3af | 0.9216 | 0.9531 |
| t1_aug_crop | scratch_cnn | none (random init) | val | 1671 | 98 | 0.9408 | 0.9327 | 0.9316 | 0.9545 | 0.9587 | 0.0890 | 1.0000 | 5 | 106.0748 | ddfcbce03785a3af | 0.9135 | 0.9445 |
| t2_aug_mask_x | scratch_cnn | none (random init) | val | 1671 | 98 | 0.9240 | 0.8858 | 0.9068 | 0.9895 | 0.9077 | 0.2178 | 1.0000 | 6 | 104.1748 | ddfcbce03785a3af | 0.8843 | 0.9281 |
| t3_aug_mask_y | scratch_cnn | none (random init) | val | 1671 | 98 | 0.9390 | 0.9116 | 0.9266 | 0.9860 | 0.9291 | 0.1629 | 1.0000 | 6 | 104.0043 | ddfcbce03785a3af | 0.9087 | 0.9421 |
| t4_aug_combined | scratch_cnn | none (random init) | val | 1671 | 98 | 0.9138 | 0.8703 | 0.8933 | 0.9886 | 0.8961 | 0.2481 | 1.0000 | 5 | 109.0958 | ddfcbce03785a3af | 0.8738 | 0.9138 |
| t5_lr_low | scratch_cnn | none (random init) | val | 1671 | 98 | 0.9186 | 0.8753 | 0.8991 | 0.9930 | 0.8987 | 0.2424 | 1.0000 | 5 | 99.2586 | ddfcbce03785a3af | 0.8783 | 0.9191 |
| t6_lr_high | scratch_cnn | none (random init) | val | 1671 | 98 | 0.9108 | 0.8614 | 0.8880 | 0.9956 | 0.8877 | 0.2727 | 1.0000 | 6 | 99.1301 | ddfcbce03785a3af | 0.8574 | 0.9172 |
| t7_weight_decay_high | scratch_cnn | none (random init) | val | 1671 | 98 | 0.9461 | 0.9301 | 0.9367 | 0.9738 | 0.9488 | 0.1136 | 1.0000 | 6 | 99.2745 | ddfcbce03785a3af | 0.9205 | 0.9486 |
| t8_batch_64 | scratch_cnn | none (random init) | val | 1671 | 98 | 0.9168 | 0.9056 | 0.9041 | 0.9361 | 0.9419 | 0.1250 | 1.0000 | 5 | 98.2809 | ddfcbce03785a3af | 0.8835 | 0.9188 |
