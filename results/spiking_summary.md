# Spiking vs. conventional detectors

25 cases x 4 change types = 100 synthetic recordings (seeds 100-124), 20 channels, 3 affected, window 50, 30 training epochs, eps [0.1, 0.25, 0.5], 20 attack steps, 16 SPSA samples per step. Runtime 2041 s.

## 1. Detection and explanation

hit = boundary within 25 samples; chance level for precision@k is 0.15; IG completeness gap = |sum of attributions - (s(Z) - s(B))| / |s(Z) - s(B)|.

| variant                   |   hit_rate |   median_error |   ig_deletion_adv |   ig_p_at_k |   ig_significant |   occlusion_deletion_adv |   occlusion_p_at_k |   ig_completeness_gap_median |   fit_seconds |
|:--------------------------|-----------:|---------------:|------------------:|------------:|-----------------:|-------------------------:|-------------------:|-----------------------------:|--------------:|
| contrastive CNN (trained) |       0.1  |          135.5 |             0.279 |       0.09  |             0.79 |                    0.26  |              0.093 |                        0     |         7.969 |
| spiking LIF (trained)     |       0.16 |          114.5 |             0.3   |       0.107 |             0.68 |                    0.3   |              0.13  |                        0.869 |         4.394 |
| spiking population        |       0.72 |            9   |             0.794 |       0.723 |             0.93 |                    0.804 |              0.707 |                        0.835 |         0.017 |
| window-stat               |       0.77 |            7.5 |             0.775 |       0.573 |             0.93 |                    0.806 |              0.657 |                        0     |         0.002 |


By change type:

|                                             |   hit_rate |   ig_p_at_k |
|:--------------------------------------------|-----------:|------------:|
| ('contrastive CNN (trained)', 'drift')      |       0.16 |        0.05 |
| ('contrastive CNN (trained)', 'frequency')  |       0    |        0.11 |
| ('contrastive CNN (trained)', 'mean_shift') |       0.16 |        0.09 |
| ('contrastive CNN (trained)', 'variance')   |       0.08 |        0.11 |
| ('spiking LIF (trained)', 'drift')          |       0.16 |        0.09 |
| ('spiking LIF (trained)', 'frequency')      |       0.2  |        0.12 |
| ('spiking LIF (trained)', 'mean_shift')     |       0.16 |        0.08 |
| ('spiking LIF (trained)', 'variance')       |       0.12 |        0.13 |
| ('spiking population', 'drift')             |       0.52 |        0.84 |
| ('spiking population', 'frequency')         |       0.6  |        0.41 |
| ('spiking population', 'mean_shift')        |       0.92 |        0.95 |
| ('spiking population', 'variance')          |       0.84 |        0.69 |
| ('window-stat', 'drift')                    |       0.64 |        0.51 |
| ('window-stat', 'frequency')                |       0.6  |        0.44 |
| ('window-stat', 'mean_shift')               |       0.88 |        0.52 |
| ('window-stat', 'variance')                 |       0.96 |        0.83 |


## 2. Efficiency per window

Energy is an estimate from operation counts (MAC 4.6 pJ, AC 0.9 pJ; 32-bit float, 45 nm, Horowitz 2014), not a measurement; it only pays off on hardware that skips silent neurons. Latency is measured on this machine's CPU, one thread, full change profile divided by the number of windows. Window-stat counts are approximate (logs not counted). `energy_nj_if_dense` is the trained spiking network with layer 2 computed densely, which separates the gain from sparsity from the gain from a smaller model.

| variant                   |   params |   mac_per_window |   ac_per_window |   energy_nj_per_window |   latency_us_per_window |   energy_nj_if_dense |   spike_rate_l1 |   spike_rate_l2 |   silent_neurons_l1 |   silent_neurons_l2 |
|:--------------------------|---------:|-----------------:|----------------:|-----------------------:|------------------------:|---------------------:|----------------:|----------------:|--------------------:|--------------------:|
| contrastive CNN (trained) |    29088 |      1.34605e+06 |         3200    |              6194.7    |                 74.65   |               nan    |        nan      |        nan      |                 nan |            nan      |
| spiking LIF (trained)     |     8864 | 136448           |        28548.7  |               653.355  |                 18.2105 |              1572.98 |          0.1218 |          0.1238 |                 nan |              0.1273 |
| spiking population        |        0 |   4000           |         1579.79 |                19.8218 |                 24.552  |               nan    |          0.1449 |        nan      |                   0 |            nan      |
| window-stat               |        0 |   2000           |         3000    |                11.9    |                  3.1868 |               nan    |        nan      |        nan      |                 nan |            nan      |

Estimated energy: the CNN needs 313x the energy per window of spiking population.

Estimated energy: the CNN needs 9x the energy per window of spiking LIF (trained).

Estimated energy: the CNN needs 521x the energy per window of window-stat.


## 3. Adversarial robustness (evasion)

Only recordings whose clean change was detected. `still_detected` = detector still finds the true change within 25 samples after the perturbation; `score_drop` = relative drop of the change score at the clean boundary; `*_topk_overlap` = share of the clean top-k channels still in the top-k after the perturbation. eps is per sample and channel, in standard deviations, applied only to samples that influence the score. PGD on the spiking detector uses surrogate gradients; compare it with gradient-free SPSA before reading low PGD success as robustness (gradient masking).

Recordings attacked per detector: contrastive CNN (trained): 10, spiking LIF (trained): 16, spiking population: 72, window-stat: 77

|                                               |   still_detected |   score_drop |   ig_topk_overlap |   occlusion_topk_overlap |   ig_p_at_k_after |
|:----------------------------------------------|-----------------:|-------------:|------------------:|-------------------------:|------------------:|
| ('contrastive CNN (trained)', 'pgd', 0.1)     |            0     |        0.383 |             0.767 |                    0.733 |             0.233 |
| ('contrastive CNN (trained)', 'pgd', 0.25)    |            0     |        0.905 |             0.367 |                    0.433 |             0.4   |
| ('contrastive CNN (trained)', 'pgd', 0.5)     |            0     |        0.984 |             0.133 |                    0.233 |             0.333 |
| ('contrastive CNN (trained)', 'random', 0.1)  |            0.8   |        0.009 |             0.967 |                    0.933 |             0.233 |
| ('contrastive CNN (trained)', 'random', 0.25) |            0.6   |        0.027 |             0.833 |                    0.867 |             0.267 |
| ('contrastive CNN (trained)', 'random', 0.5)  |            0.3   |        0.081 |             0.733 |                    0.7   |             0.2   |
| ('contrastive CNN (trained)', 'spsa', 0.1)    |            0.2   |        0.061 |             0.967 |                    0.933 |             0.233 |
| ('contrastive CNN (trained)', 'spsa', 0.25)   |            0     |        0.169 |             0.967 |                    0.867 |             0.233 |
| ('contrastive CNN (trained)', 'spsa', 0.5)    |            0     |        0.375 |             0.8   |                    0.667 |             0.267 |
| ('spiking LIF (trained)', 'pgd', 0.1)         |            0.062 |        0.601 |             0.75  |                    0.708 |             0.271 |
| ('spiking LIF (trained)', 'pgd', 0.25)        |            0     |        0.951 |             0.438 |                    0.292 |             0.292 |
| ('spiking LIF (trained)', 'pgd', 0.5)         |            0     |        0.983 |             0.208 |                    0.208 |             0.208 |
| ('spiking LIF (trained)', 'random', 0.1)      |            0.75  |        0.018 |             0.958 |                    0.771 |             0.292 |
| ('spiking LIF (trained)', 'random', 0.25)     |            0.562 |        0.026 |             0.833 |                    0.667 |             0.271 |
| ('spiking LIF (trained)', 'random', 0.5)      |            0.438 |        0.058 |             0.771 |                    0.542 |             0.271 |
| ('spiking LIF (trained)', 'spsa', 0.1)        |            0.062 |        0.118 |             0.958 |                    0.854 |             0.333 |
| ('spiking LIF (trained)', 'spsa', 0.25)       |            0.062 |        0.267 |             0.875 |                    0.708 |             0.292 |
| ('spiking LIF (trained)', 'spsa', 0.5)        |            0     |        0.551 |             0.708 |                    0.583 |             0.312 |
| ('spiking population', 'pgd', 0.1)            |            0.722 |        0.479 |             0.884 |                    0.824 |             0.843 |
| ('spiking population', 'pgd', 0.25)           |            0.125 |        0.837 |             0.667 |                    0.676 |             0.657 |
| ('spiking population', 'pgd', 0.5)            |            0.014 |        0.979 |             0.329 |                    0.343 |             0.329 |
| ('spiking population', 'random', 0.1)         |            0.986 |        0.01  |             0.944 |                    0.912 |             0.801 |
| ('spiking population', 'random', 0.25)        |            0.944 |        0.06  |             0.88  |                    0.866 |             0.759 |
| ('spiking population', 'random', 0.5)         |            0.806 |        0.152 |             0.782 |                    0.764 |             0.704 |
| ('spiking population', 'spsa', 0.1)           |            0.861 |        0.331 |             0.94  |                    0.912 |             0.833 |
| ('spiking population', 'spsa', 0.25)          |            0.514 |        0.64  |             0.838 |                    0.856 |             0.801 |
| ('spiking population', 'spsa', 0.5)           |            0.264 |        0.836 |             0.727 |                    0.713 |             0.731 |
| ('window-stat', 'pgd', 0.1)                   |            0.688 |        0.523 |             0.788 |                    0.887 |             0.792 |
| ('window-stat', 'pgd', 0.25)                  |            0.169 |        0.88  |             0.641 |                    0.727 |             0.745 |
| ('window-stat', 'pgd', 0.5)                   |            0     |        0.985 |             0.316 |                    0.351 |             0.338 |
| ('window-stat', 'random', 0.1)                |            0.974 |        0.034 |             0.922 |                    0.97  |             0.675 |
| ('window-stat', 'random', 0.25)               |            0.922 |        0.148 |             0.84  |                    0.887 |             0.68  |
| ('window-stat', 'random', 0.5)                |            0.61  |        0.339 |             0.693 |                    0.766 |             0.649 |
| ('window-stat', 'spsa', 0.1)                  |            0.779 |        0.345 |             0.922 |                    0.97  |             0.701 |
| ('window-stat', 'spsa', 0.25)                 |            0.558 |        0.655 |             0.831 |                    0.887 |             0.74  |
| ('window-stat', 'spsa', 0.5)                  |            0.182 |        0.851 |             0.68  |                    0.753 |             0.688 |


Under the stronger of PGD and SPSA for each recording:

|                                     |   still_detected |   detected_under_best_attack |
|:------------------------------------|-----------------:|-----------------------------:|
| ('contrastive CNN (trained)', 0.1)  |            0.1   |                        0     |
| ('contrastive CNN (trained)', 0.25) |            0     |                        0     |
| ('contrastive CNN (trained)', 0.5)  |            0     |                        0     |
| ('spiking LIF (trained)', 0.1)      |            0.062 |                        0     |
| ('spiking LIF (trained)', 0.25)     |            0.031 |                        0     |
| ('spiking LIF (trained)', 0.5)      |            0     |                        0     |
| ('spiking population', 0.1)         |            0.792 |                        0.708 |
| ('spiking population', 0.25)        |            0.319 |                        0.125 |
| ('spiking population', 0.5)         |            0.139 |                        0.014 |
| ('window-stat', 0.1)                |            0.734 |                        0.688 |
| ('window-stat', 0.25)               |            0.364 |                        0.169 |
| ('window-stat', 0.5)                |            0.091 |                        0     |