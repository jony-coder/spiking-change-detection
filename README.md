# Spiking Change Detection (`spikecd`)

**Can a spiking neural network detect and explain changes in multichannel time series as well as a
conventional network, at a fraction of the energy, and does it hold up when someone attacks it?**

`spikecd` answers that with three measurements on one benchmark:

1. **Accuracy and explanations**: change-point hit rate, explanation faithfulness (deletion/insertion
   against random channel orderings) and agreement with the truly affected channels.
2. **Efficiency**: parameters, operations and estimated energy per window, firing rates, CPU latency.
3. **Adversarial robustness**: can a small perturbation hide a real change, and does the explanation
   move? Tested with a white-box attack (PGD) and a gradient-free one (SPSA).

It builds on [`xcd`](https://github.com/jony-coder/explainable-change-detection) (Explainable Change
Detection), which provides the detector interface, the conventional detectors, attribution
(Integrated Gradients, Occlusion), faithfulness tests and the synthetic data with ground truth.

## Install

```bash
git clone https://github.com/jony-coder/spiking-change-detection
cd spiking-change-detection
python -m pip install torch
python -m pip install -e ".[dev]"      # also installs xcd from GitHub
pytest
```

## Quick start

```python
from xcd import explain_change, make_synthetic_case
from spikecd import SpikingDetector

case = make_synthetic_case(change_type="mean_shift", seed=0)   # 20 channels, 3 of them change
det = SpikingDetector(window=50, epochs=30)
exp = explain_change(case.X, detector=det, method="occlusion")
print(exp.summary()["top_channels"], case.affected)
print(det.operation_counts(det.standardize(case.X)))           # MACs, ACs, energy, firing rates
```

## How it works

**Spiking detector** (`SpikingDetector`). A two-layer network of leaky integrate-and-fire (LIF) neurons
embeds each window, one sample per simulation step. Its inputs are each standardised signal and its
first difference; the difference is zero unless a signal moves, so the network is mostly driven by
change. Layer 1 turns these currents into spikes; layer 2 sees only spikes, so it is event-driven (each
spike adds one row of weights, no multiplications). The embedding is a linear readout of layer-2
firing rates. Training is self-supervised per recording with InfoNCE, exactly like xcd's contrastive
CNN, using a fast-sigmoid surrogate gradient for the spike step function and a small penalty that keeps
firing rates near 10%. The change profile is the cosine distance between the embeddings left and right
of each boundary. Plain PyTorch, no snnTorch dependency.

**Explaining a spiking network is harder.** Its score is piecewise constant in the input, so the true
gradient is zero almost everywhere and Integrated Gradients has to use the surrogate gradient. Its
completeness gap is reported, and Occlusion (forward passes only) is evaluated alongside it.

**Efficiency** (`spikecd.efficiency`). Operations per window are counted from the architecture and the
measured spike counts, and converted to energy with standard per-operation costs (MAC 4.6 pJ,
accumulate 0.9 pJ; 32-bit float, 45 nm; Horowitz, ISSCC 2014). This is the usual first-order estimate in
the SNN literature: it ignores memory access and only pays off on hardware that skips silent neurons. A
"dense" variant of the same network separates the saving from sparsity from the saving from a smaller
model. CPU latency is measured separately, where a spiking network is not expected to be faster.

**Robustness** (`spikecd.robustness`). An attacker adds a perturbation of at most `eps` standard
deviations per sample and channel to the samples that influence the score, trying to make the detector
miss a real change. Three perturbations with the same budget:

| Attack | Uses | Why it is here |
|---|---|---|
| Random signs | nothing | control |
| PGD | gradients (surrogate for the SNN) | strongest white-box attack |
| SPSA | score values only | guards against **gradient masking**: a spiking network can look robust to PGD only because its gradients are uninformative (Athalye et al., 2018) |

Reported: share of changes still detected, drop in the change score, and how many of the clean top-k
explanation channels stay in the top-k.

## Results

```bash
python benchmarks/run_benchmark.py --cases 5 --out results     # about 30 min on a laptop
```

Results: *to be added after the first full run* ([`results/spiking_summary.md`](results/)).

## Project layout

```
src/spikecd/
  spiking.py      SpikingDetector: LIF encoder, surrogate gradients, InfoNCE training, operation counts
  efficiency.py   energy model, operation counts for the CNN and the SNN
  robustness.py   PGD, SPSA and random evasion attacks; detection and explanation stability
benchmarks/
  run_benchmark.py  window-stat vs CNN vs SNN: accuracy, explanations, efficiency, robustness
tests/            surrogate gradient, firing rates, operation counts, attack budgets, xcd integration
```

## Limitations

- Synthetic data only so far (ground truth known); real benchmarks (SKAB, TSSB) are next.
- Energy is an estimate from operation counts, not a measurement on neuromorphic hardware.
- One spiking architecture (two LIF layers, rate readout); no hyperparameter search yet.
- Evasion attacks only; poisoning the per-recording training is not covered.

## License

MIT
