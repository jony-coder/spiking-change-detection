# Spiking Change Detection (`spikecd`)

**Can a spiking neural network find and explain changes in multichannel time series, at a fraction of
the energy of a conventional network, and does it hold up when someone attacks it?**

`spikecd` answers that with three measurements on one benchmark with known ground truth:

1. **Accuracy and explanations**: change-point hit rate, explanation faithfulness (deletion against
   random channel orderings) and agreement with the truly affected channels.
2. **Efficiency**: operations and estimated energy per window, firing rates, CPU latency.
3. **Adversarial robustness**: can a small perturbation hide a real change, and does the explanation
   move? Tested with a white-box attack (PGD) and a gradient-free one (SPSA).

It builds on [`xcd`](https://github.com/jony-coder/explainable-change-detection) (Explainable Change
Detection), which provides the detector interface, the reference detectors, attribution (Integrated
Gradients, Occlusion), faithfulness tests and synthetic recordings with known changes.

## Install

```bash
git clone https://github.com/jony-coder/spiking-change-detection
cd spiking-change-detection
python -m pip install -e ".[dev]"      # also installs xcd from GitHub
python -m pip install torch            # only for the trained detectors in the comparison
pytest
```

## Quick start

```python
from xcd import explain_change, make_synthetic_case
from spikecd import SpikingPopulationDetector

case = make_synthetic_case(change_type="variance", seed=0)   # 20 channels, 3 of them change
det = SpikingPopulationDetector()                              # no training, NumPy only
exp = explain_change(case.X, detector=det, method="occlusion")
print(exp.tau, case.tau)                                       # detected vs true change
print(exp.summary()["top_channels"], case.affected)
print(det.operation_counts(exp.Z))                             # MACs, ACs, energy, firing rate
```

## Dashboard

```bash
python -m pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

Pick a recording and a change type, then step through five tabs: **Detection** (change profile, detected
vs true boundary), **Spikes** (a channel's signal with the spike trains of its four neurons, and a heat
map of which neurons changed their firing rate), **Explanation** (channel ranking and its faithfulness
test), **Energy** (estimated energy per window against window statistics and a CNN) and **Attack** (run
PGD, SPSA or random noise and see whether the change stays detected).

## The detector

**`SpikingPopulationDetector`** gives every channel its own population of four leaky integrate-and-fire
(LIF) neurons, with no mixing across channels and no learned weights. As in event-based (neuromorphic)
sensors, inputs are split into ON and OFF paths:

| Neuron | Input current | Fires when the channel ... |
|---|---|---|
| `x+` | `gain * max(z, 0)` | is above its usual level |
| `x-` | `gain * max(-z, 0)` | is below its usual level |
| `dx+` | `gain * max(Δz, 0)` | rises quickly |
| `dx-` | `gain * max(-Δz, 0)` | falls quickly |

A window is summarised by the firing rates of its 4 × D neurons. The change score compares the windows
left and right of each candidate boundary like xcd's window-statistics detector: each rate is divided by
its natural window-to-window variability (robust MAD per recording) and the differences are combined
with a smooth maximum, so a change in 3 of 20 channels is not averaged away.

Because each feature belongs to one channel and one neuron type, the explanation is readable: "channel 7's
`dx+` neuron fired far more after the boundary" means channel 7 started rising fast.

### How it got here (measured, not assumed)

| Encoder | Found changes | Evaluated on |
|---|---|---|
| Two-layer LIF network, trained per recording (InfoNCE, surrogate gradients) | 16% | 100 held-out recordings |
| xcd's CNN, trained the same way | 10% | 100 held-out recordings |
| Random spiking reservoir, fixed weights, all channels mixed | 43% | 100 unseen recordings (seeds 5-29) |
| **Per-channel spiking population (this detector)** | **72%** | 100 held-out recordings |
| xcd window statistics (hand-designed reference) | 77% | same 100 recordings |

Self-supervised training per recording made both learned encoders *worse* than random weights. The
likely reason is that the contrastive objective pushes apart windows from the same segment, so
embeddings drift everywhere and a real change stops standing out. Mixing all channels through random
weights dilutes a change in a few channels. Keeping channels separate and calibrating each feature fixed
both. The gain (0.5), membrane decay (0.9) and aggregation were chosen on recordings 0-4 only; the
benchmark evaluates on recordings 100 and up by default.

**Explaining a spiking network.** Spikes are a step function, so the score is piecewise constant in the
input and its true gradient is zero almost everywhere. `grad()` uses backpropagation through time with a
fast-sigmoid surrogate (as in SuperSpike and snnTorch). Integrated Gradients therefore does not satisfy
completeness (the gap is reported), so Occlusion, which needs only forward passes, is evaluated
alongside it. `spike_mode="soft"` replaces the step with a sigmoid; the tests use it to check the
hand-written backward pass against finite differences (completeness gap below 1e-5).

## Efficiency and robustness

**Efficiency** (`spikecd.efficiency`). Operations per window are counted from the architecture and the
measured spike counts, and converted to energy with standard per-operation costs (multiply-accumulate
4.6 pJ, accumulate 0.9 pJ; 32-bit float, 45 nm; Horowitz, ISSCC 2014). This is the usual first-order
estimate in the SNN literature: it ignores memory access and pays off only on hardware that skips silent
neurons. CPU latency is measured separately; a spiking simulation on a CPU is not expected to be faster.

**Robustness** (`spikecd.robustness`). An attacker adds at most `eps` standard deviations per sample and
channel to the samples that influence the score, to make the detector miss a real change:

| Attack | Uses | Why it is here |
|---|---|---|
| Random signs | nothing | control |
| PGD | gradients (surrogate for spiking detectors) | strongest white-box attack |
| SPSA | score values only | guards against **gradient masking**: a spiking network can look robust to PGD only because its gradients are uninformative (Athalye et al., 2018) |

Reported: share of changes still detected, drop in the change score, and how many of the clean top-k
explanation channels stay in the top-k.

## Results

`python benchmarks/run_benchmark.py --cases 25`: 100 held-out synthetic recordings (seeds 100-124; 4 change
types × 25), 20 channels, 3 of them change. Full tables in [`results/spiking_summary.md`](results/spiking_summary.md).

**Detection and explanation**

| Detector | Found changes | Median error (samples) | Explanation precision@3 (IG / Occlusion) | IG beats random (p < 0.05) |
|---|---|---|---|---|
| **Spiking population** | **72%** | 9 | **0.72** / 0.71 | 93% |
| Window statistics (xcd) | 77% | 7.5 | 0.57 / 0.66 | 93% |
| Spiking LIF, trained | 16% | 114.5 | 0.11 / 0.13 | 68% |
| CNN, trained | 10% | 135.5 | 0.09 / 0.09 | 79% |

Chance level for precision@3 is 0.15. The spiking population finds slightly fewer changes than the
hand-designed statistics but explains them better: its top-3 channels match the truly changed channels
0.72 of the time (window statistics 0.57). It is strongest on mean shifts (92% found) and variance
changes (84%), weakest on slow drifts (52%).

**Efficiency (per window, estimated)**

| Detector | Parameters | MACs | ACs | Energy | Firing rate |
|---|---|---|---|---|---|
| **Spiking population** | 0 | 4,000 | 1,580 | **19.8 nJ** | 14.5% |
| Window statistics | 0 | 2,000 | 3,000 | 11.9 nJ | - |
| Spiking LIF, trained | 8,864 | 136,448 | 28,549 | 653 nJ | 12.2% / 12.4% |
| CNN, trained | 29,088 | 1,346,048 | 3,200 | 6,195 nJ | - |

The spiking population needs an estimated **313× less energy per window than the CNN** encoder, with
no trained parameters and 85% of neuron-steps silent. Hand-designed window statistics are cheaper still
(11.9 nJ); the spiking version's case is that it runs natively on event-driven neuromorphic hardware.

**Robustness** (recordings whose change was detected; share still detected under the stronger of PGD
and SPSA for each recording)

| Budget `eps` (std. dev.) | Spiking population | Window statistics |
|---|---|---|
| 0.1 | **71%** | 69% |
| 0.25 | 12.5% | 17% |
| 0.5 | 1% | 0% |

Random noise of the same size barely matters (at `eps` = 0.25, 94% of changes are still found by the
spiking population, 92% by window statistics), but a targeted perturbation of a quarter of a standard
deviation hides most changes from both detectors. Robustness is therefore an open problem, not a
strength of either. No sign of gradient masking: on the spiking population, surrogate-gradient PGD is a
stronger attack than gradient-free SPSA (12.5% vs 51% still detected at `eps` = 0.25), so its surrogate
gradients are informative. Explanations are fairly stable under the gradient-free attack: 84% of the
clean top-3 channels stay in the top-3 at `eps` = 0.25.

## Project layout

```
src/spikecd/
  population.py   SpikingPopulationDetector: per-channel ON/OFF LIF neurons, surrogate BPTT (NumPy)
  spiking.py      SpikingDetector: two-layer LIF network trained with InfoNCE (PyTorch; comparison)
  efficiency.py   energy model; operation counts for every detector
  robustness.py   PGD, SPSA and random evasion attacks; detection and explanation stability
  plots.py        figures for the dashboard (spike raster, rate-change heat map, energy, attack)
app/
  streamlit_app.py  interactive dashboard
benchmarks/
  run_benchmark.py  all detectors: accuracy, explanations, efficiency, robustness
tests/            gradient checks, firing rates, operation counts, attack budgets, xcd integration
```

## Limitations

- Synthetic data only so far (ground truth known); real benchmarks (SKAB, TSSB) are next.
- Energy is an estimate from operation counts, not a measurement on neuromorphic hardware.
- Drift (slow ramps) is the hardest change type for both the spiking and the hand-designed detector.
- A targeted perturbation of 0.25 standard deviations hides most changes from every detector tested;
  defences (e.g. randomised thresholds, certified bounds) are not explored yet.
- Evasion attacks only; poisoning is not covered.

## License

MIT
