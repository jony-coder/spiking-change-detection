# Spiking vs. conventional detectors

5 cases x 4 change types = 20 synthetic recordings (seeds 100-104), 20 channels, 3 affected, window 50, 30 training epochs, eps [0.1, 0.25, 0.5], 20 attack steps, 16 SPSA samples per step. Runtime 65 s.

## 1. Detection and explanation

hit = boundary within 25 samples; chance level for precision@k is 0.15; IG completeness gap = |sum of attributions - (s(Z) - s(B))| / |s(Z) - s(B)|.

| variant            |   hit_rate |   median_error |   ig_deletion_adv |   ig_p_at_k |   ig_significant |   occlusion_deletion_adv |   occlusion_p_at_k |   ig_completeness_gap_median |   fit_seconds |
|:-------------------|-----------:|---------------:|------------------:|------------:|-----------------:|-------------------------:|-------------------:|-----------------------------:|--------------:|
| spiking population |       0.65 |            7.5 |             0.781 |       0.733 |             0.9  |                    0.797 |              0.717 |                        0.835 |         0.016 |
| window-stat        |       0.8  |            9   |             0.784 |       0.633 |             0.95 |                    0.811 |              0.7   |                        0     |         0.002 |


By change type:

|                                      |   hit_rate |   ig_p_at_k |
|:-------------------------------------|-----------:|------------:|
| ('spiking population', 'drift')      |        0.6 |        0.93 |
| ('spiking population', 'frequency')  |        0.4 |        0.33 |
| ('spiking population', 'mean_shift') |        1   |        0.93 |
| ('spiking population', 'variance')   |        0.6 |        0.73 |
| ('window-stat', 'drift')             |        0.8 |        0.6  |
| ('window-stat', 'frequency')         |        0.4 |        0.4  |
| ('window-stat', 'mean_shift')        |        1   |        0.8  |
| ('window-stat', 'variance')          |        1   |        0.73 |


## 2. Efficiency per window

Energy is an estimate from operation counts (MAC 4.6 pJ, AC 0.9 pJ; 32-bit float, 45 nm, Horowitz 2014), not a measurement; it only pays off on hardware that skips silent neurons. Latency is measured on this machine's CPU, one thread, full change profile divided by the number of windows. Window-stat counts are approximate (logs not counted). `energy_nj_if_dense` is the trained spiking network with layer 2 computed densely, which separates the gain from sparsity from the gain from a smaller model.

| variant            |   params |   mac_per_window |   ac_per_window |   energy_nj_per_window |   latency_us_per_window |   spike_rate_l1 |   silent_neurons_l1 |
|:-------------------|---------:|-----------------:|----------------:|-----------------------:|------------------------:|----------------:|--------------------:|
| spiking population |        0 |             4000 |         1584.47 |                 19.826 |                 24.695  |          0.1461 |                   0 |
| window-stat        |        0 |             2000 |         3000    |                 11.9   |                  3.2855 |        nan      |                 nan |


## 3. Adversarial robustness (evasion)

Only recordings whose clean change was detected. `still_detected` = detector still finds the true change within 25 samples after the perturbation; `score_drop` = relative drop of the change score at the clean boundary; `*_topk_overlap` = share of the clean top-k channels still in the top-k after the perturbation. eps is per sample and channel, in standard deviations, applied only to samples that influence the score. PGD on the spiking detector uses surrogate gradients; compare it with gradient-free SPSA before reading low PGD success as robustness (gradient masking).

Recordings attacked per detector: spiking population: 13, window-stat: 16

|                                        |   still_detected |   score_drop |   ig_topk_overlap |   occlusion_topk_overlap |   ig_p_at_k_after |
|:---------------------------------------|-----------------:|-------------:|------------------:|-------------------------:|------------------:|
| ('spiking population', 'pgd', 0.1)     |            0.846 |        0.433 |             0.923 |                    0.897 |             0.846 |
| ('spiking population', 'pgd', 0.25)    |            0.231 |        0.81  |             0.744 |                    0.744 |             0.769 |
| ('spiking population', 'pgd', 0.5)     |            0.077 |        0.982 |             0.359 |                    0.41  |             0.359 |
| ('spiking population', 'random', 0.1)  |            0.923 |        0.033 |             0.974 |                    0.974 |             0.897 |
| ('spiking population', 'random', 0.25) |            0.923 |        0.081 |             0.949 |                    0.923 |             0.846 |
| ('spiking population', 'random', 0.5)  |            0.923 |        0.169 |             0.872 |                    0.897 |             0.821 |
| ('spiking population', 'spsa', 0.1)    |            0.923 |        0.271 |             0.974 |                    0.949 |             0.897 |
| ('spiking population', 'spsa', 0.25)   |            0.615 |        0.625 |             0.923 |                    0.949 |             0.923 |
| ('spiking population', 'spsa', 0.5)    |            0.462 |        0.828 |             0.821 |                    0.795 |             0.821 |
| ('window-stat', 'pgd', 0.1)            |            0.875 |        0.496 |             0.812 |                    0.854 |             0.812 |
| ('window-stat', 'pgd', 0.25)           |            0.375 |        0.86  |             0.625 |                    0.708 |             0.771 |
| ('window-stat', 'pgd', 0.5)            |            0     |        0.987 |             0.375 |                    0.438 |             0.438 |
| ('window-stat', 'random', 0.1)         |            1     |        0.02  |             0.875 |                    1     |             0.688 |
| ('window-stat', 'random', 0.25)        |            0.938 |        0.115 |             0.792 |                    0.917 |             0.708 |
| ('window-stat', 'random', 0.5)         |            0.75  |        0.301 |             0.75  |                    0.792 |             0.667 |
| ('window-stat', 'spsa', 0.1)           |            0.938 |        0.32  |             0.917 |                    0.958 |             0.729 |
| ('window-stat', 'spsa', 0.25)          |            0.812 |        0.611 |             0.833 |                    0.833 |             0.708 |
| ('window-stat', 'spsa', 0.5)           |            0.25  |        0.834 |             0.708 |                    0.708 |             0.688 |


Under the stronger of PGD and SPSA for each recording:

|                              |   still_detected |   detected_under_best_attack |
|:-----------------------------|-----------------:|-----------------------------:|
| ('spiking population', 0.1)  |            0.885 |                        0.846 |
| ('spiking population', 0.25) |            0.423 |                        0.231 |
| ('spiking population', 0.5)  |            0.269 |                        0.077 |
| ('window-stat', 0.1)         |            0.906 |                        0.875 |
| ('window-stat', 0.25)        |            0.594 |                        0.375 |
| ('window-stat', 0.5)         |            0.125 |                        0     |