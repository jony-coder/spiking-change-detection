"""Spiking vs. conventional detectors: accuracy, efficiency and adversarial robustness.

For every synthetic recording (ground truth known) and every detector:

1. **Detection and explanation** - boundary hit rate, IG and Occlusion
   faithfulness (deletion advantage over random orderings), precision@k
   against the truly affected channels, IG completeness gap.
2. **Efficiency** - parameters, MACs and ACs per window, estimated energy per
   window (45 nm, Horowitz 2014; see ``spikecd.efficiency``), firing rates,
   and measured CPU latency per window.
3. **Robustness** - on recordings where the clean change is detected, three
   perturbations with the same L-infinity budget ``eps`` (in channel standard
   deviations) try to hide the change: random signs (control), white-box PGD
   (surrogate gradients for the spiking detectors) and gradient-free SPSA.  Reported: share
   of changes still detected, score drop, and how much the top-k explanation
   moves (IG and Occlusion).

Detectors (--variants):
  window_stat  xcd's hand-designed window statistics (reference)
  population   training-free spiking population per channel (spikecd)
  contrastive  xcd's CNN encoder, trained per recording (needs PyTorch)
  spiking      two-layer LIF network, trained per recording (needs PyTorch)

Usage:  python benchmarks/run_benchmark.py --cases 25 --out results
        python benchmarks/run_benchmark.py --cases 1 --epochs 3 --eps 0.25 --attack-steps 3   # smoke test
        python benchmarks/run_benchmark.py --variants window_stat,population             # no PyTorch
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xcd import CHANGE_TYPES, attribute, make_baseline, make_detector, make_synthetic_case, torch_available
from xcd.faithfulness import evaluate_ranking, precision_at_k

from spikecd.efficiency import operation_counts
from spikecd.population import SpikingPopulationDetector
from spikecd.robustness import ATTACKS, attack_outcome, run_attack, topk_overlap

VARIANTS = {
    "window_stat": ("window-stat", "window_stat", dict(aggregation="lse")),
    "population": ("spiking population", "population", dict()),
    "contrastive": ("contrastive CNN (trained)", "contrastive", dict()),
    "spiking": ("spiking LIF (trained)", "spiking", dict()),
}
TRAINED = ("contrastive", "spiking")
EXPLAINERS = ("ig", "occlusion")


def _latency_us(det, Z, repeats: int = 3) -> float:
    """Best-of-n wall time of the full change profile, per window, one CPU thread."""
    threads = None
    if torch_available():
        import torch

        threads = torch.get_num_threads()
        torch.set_num_threads(1)
    try:
        best = np.inf
        for _ in range(repeats):
            t0 = time.perf_counter()
            det.raw_profile(Z)
            best = min(best, time.perf_counter() - t0)
    finally:
        if threads is not None:
            torch.set_num_threads(threads)
    return 1e6 * best / (len(Z) - det.window + 1)


def _make(kind: str, window: int, seed: int, kwargs: dict):
    if kind == "spiking":
        from spikecd.spiking import SpikingDetector

        return SpikingDetector(window=window, seed=seed, **kwargs)
    if kind == "population":
        return SpikingPopulationDetector(window=window, seed=seed, **kwargs)
    return make_detector(kind, window=window, seed=seed, **kwargs)


def _explain(det, Z, tau, method, ig_steps):
    return attribute(det, Z, tau, method=method, baseline="no_change", steps=ig_steps, how="signed")


def run(args, variants) -> tuple[pd.DataFrame, pd.DataFrame]:
    main_rows, atk_rows = [], []
    total = len(CHANGE_TYPES) * args.cases
    seeds = range(args.seed_offset, args.seed_offset + args.cases)
    for i, (change_type, seed) in enumerate(itertools.product(CHANGE_TYPES, seeds), start=1):
        case = make_synthetic_case(change_type=change_type, seed=seed)
        k = len(case.affected)
        for key in variants:
            print(f"\r  recording {i}/{total}  {key:<12}", end="", file=sys.stderr, flush=True)
            vname, kind, vkw = VARIANTS[key]
            if kind in TRAINED:
                vkw = {**vkw, "epochs": args.epochs}
            t0 = time.perf_counter()
            det = _make(kind, args.window, seed, vkw).fit(case.X)
            fit_s = time.perf_counter() - t0
            Z = det.standardize(case.X)
            tau = det.select_boundary(Z)
            err = abs(tau - case.tau)
            hit = err <= args.tol
            B = make_baseline(Z, tau, det.window, "no_change")
            row = dict(change_type=change_type, seed=seed, variant=vname, loc_error=err, hit=hit,
                       fit_seconds=fit_s, latency_us=_latency_us(det, Z))
            clean_rank = {}
            for method in EXPLAINERS:
                a = _explain(det, Z, tau, method, args.ig_steps)
                f = evaluate_ranking(det, Z, B, tau, a.ranking, k=k, n_random=args.n_random, seed=seed,
                                     curves=False)
                clean_rank[method] = a.ranking
                row[f"{method}_deletion_adv"] = f.deletion_advantage
                row[f"{method}_significant"] = f.deletion_p < 0.05
                row[f"{method}_p_at_k"] = precision_at_k(a.ranking, case.affected)
                if method == "ig":
                    row["ig_completeness_gap"] = a.completeness_gap
            row.update(operation_counts(det, Z))
            main_rows.append(row)

            if not hit or args.no_attacks:
                continue
            for eps, atk in itertools.product(args.eps, ATTACKS):
                kw = {}
                if atk == "pgd":
                    kw = dict(steps=args.attack_steps)
                elif atk == "spsa":
                    kw = dict(steps=args.attack_steps, n_samples=args.spsa_samples)
                delta = run_attack(atk, det, Z, tau, eps, seed=seed, **kw)
                o = attack_outcome(det, Z, delta, tau, case.tau, args.tol)
                arow = dict(change_type=change_type, seed=seed, variant=vname, eps=eps, attack=atk,
                            detected_after=o["detected_after"], score_drop=o["relative_score_drop"])
                for method in EXPLAINERS:
                    a2 = _explain(det, Z + delta, tau, method, args.ig_steps)
                    arow[f"{method}_topk_overlap"] = topk_overlap(clean_rank[method], a2.ranking, k)
                    arow[f"{method}_p_at_k_after"] = precision_at_k(a2.ranking, case.affected)
                atk_rows.append(arow)
    print(file=sys.stderr)
    return pd.DataFrame(main_rows), pd.DataFrame(atk_rows)


def _fmt(df: pd.DataFrame, digits: int = 3) -> str:
    return df.round(digits).to_markdown()


def summarise(main: pd.DataFrame, atk: pd.DataFrame, args, k_chance: float) -> str:
    out = []
    h2h = main.groupby("variant").agg(
        hit_rate=("hit", "mean"), median_error=("loc_error", "median"),
        ig_deletion_adv=("ig_deletion_adv", "mean"), ig_p_at_k=("ig_p_at_k", "mean"),
        ig_significant=("ig_significant", "mean"),
        occlusion_deletion_adv=("occlusion_deletion_adv", "mean"), occlusion_p_at_k=("occlusion_p_at_k", "mean"),
        ig_completeness_gap_median=("ig_completeness_gap", "median"),
        fit_seconds=("fit_seconds", "mean"),
    )
    out.append("## 1. Detection and explanation\n")
    out.append(f"hit = boundary within {args.tol} samples; chance level for precision@k is {k_chance:.2f}; "
               "IG completeness gap = |sum of attributions - (s(Z) - s(B))| / |s(Z) - s(B)|.\n")
    out.append(_fmt(h2h))
    by_type = main.groupby(["variant", "change_type"]).agg(hit_rate=("hit", "mean"),
                                                           ig_p_at_k=("ig_p_at_k", "mean"))
    out.append("\n\nBy change type:\n")
    out.append(_fmt(by_type, 2))

    learned = main.dropna(subset=["mac"]) if "mac" in main else main.iloc[0:0]  # detectors with op counts
    if len(learned):
        cols = dict(params=("params", "mean"), mac_per_window=("mac", "mean"), ac_per_window=("ac", "mean"),
                    energy_nj_per_window=("energy_nj", "mean"), latency_us_per_window=("latency_us", "median"))
        for c in ("energy_nj_if_dense", "spike_rate_l1", "spike_rate_l2", "silent_neurons_l1", "silent_neurons_l2"):
            if c in learned:
                cols[c] = (c, "mean")
        eff = learned.groupby("variant").agg(**cols)
        out.append("\n\n## 2. Efficiency per window\n")
        out.append("Energy is an estimate from operation counts (MAC 4.6 pJ, AC 0.9 pJ; 32-bit float, 45 nm, "
                   "Horowitz 2014), not a measurement; it only pays off on hardware that skips silent neurons. "
                   "Latency is measured on this machine's CPU, one thread, full change profile divided by the "
                   "number of windows. Window-stat counts are approximate (logs not counted). `energy_nj_if_dense` is "
                   "the trained spiking network with layer 2 computed densely, which separates the gain from "
                   "sparsity from the gain from a smaller model.\n")
        out.append(_fmt(eff, 4))
        cnn = "contrastive CNN (trained)"
        for other in ("spiking population", "spiking LIF (trained)", "window-stat"):
            if {cnn, other} <= set(eff.index):
                r = eff.loc[cnn, "energy_nj_per_window"] / eff.loc[other, "energy_nj_per_window"]
                out.append(f"\nEstimated energy: the CNN needs {r:.0f}x the energy per window of {other}.")

    if len(atk):
        n_hit = atk.groupby("variant")[["change_type", "seed"]].apply(lambda d: len(d.drop_duplicates()))
        rob = atk.groupby(["variant", "attack", "eps"]).agg(
            still_detected=("detected_after", "mean"), score_drop=("score_drop", "mean"),
            ig_topk_overlap=("ig_topk_overlap", "mean"), occlusion_topk_overlap=("occlusion_topk_overlap", "mean"),
            ig_p_at_k_after=("ig_p_at_k_after", "mean"),
        )
        out.append("\n\n## 3. Adversarial robustness (evasion)\n")
        out.append("Only recordings whose clean change was detected. `still_detected` = detector still finds the "
                   f"true change within {args.tol} samples after the perturbation; `score_drop` = relative drop "
                   "of the change score at the clean boundary; `*_topk_overlap` = share of the clean top-k "
                   "channels still in the top-k after the perturbation. eps is per sample and channel, in "
                   "standard deviations, applied only to samples that influence the score. PGD on the spiking "
                   "detector uses surrogate gradients; compare it with gradient-free SPSA before reading low "
                   "PGD success as robustness (gradient masking).\n")
        out.append("Recordings attacked per detector: " + ", ".join(f"{v}: {n}" for v, n in n_hit.items()) + "\n")
        out.append(_fmt(rob))
        strongest = (atk[atk.attack != "random"].groupby(["variant", "eps"])
                     .agg(still_detected=("detected_after", "mean")))
        worst = (atk[atk.attack != "random"].groupby(["variant", "eps", "change_type", "seed"])
                 ["detected_after"].min().groupby(["variant", "eps"]).mean().rename("detected_under_best_attack"))
        out.append("\n\nUnder the stronger of PGD and SPSA for each recording:\n")
        out.append(_fmt(pd.concat([strongest, worst], axis=1)))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=5, help="cases per change type")
    ap.add_argument("--seed-offset", type=int, default=100,
                    help="first recording seed; the population detector's settings were chosen on seeds 0-4, "
                         "so the default evaluates on held-out recordings")
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--tol", type=int, default=25)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-random", type=int, default=30)
    ap.add_argument("--ig-steps", type=int, default=64)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    ap.add_argument("--attack-steps", type=int, default=20)
    ap.add_argument("--spsa-samples", type=int, default=16)
    ap.add_argument("--no-attacks", action="store_true")
    ap.add_argument("--variants", default="window_stat,population,contrastive,spiking")
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    variants = [v.strip() for v in a.variants.split(",")]
    bad = [v for v in variants if v not in VARIANTS]
    if bad:
        ap.error(f"unknown variants {bad}")
    if any(v in TRAINED for v in variants) and not torch_available():
        ap.error('the learned detectors need PyTorch: python -m pip install torch')

    t0 = time.time()
    main_df, atk_df = run(a, variants)
    a.out.mkdir(parents=True, exist_ok=True)
    main_df.to_csv(a.out / "spiking_results.csv", index=False)
    atk_df.to_csv(a.out / "spiking_attacks.csv", index=False)
    n_ch = make_synthetic_case().X.shape[1]
    text = (f"# Spiking vs. conventional detectors\n\n{a.cases} cases x {len(CHANGE_TYPES)} change types = "
            f"{a.cases * len(CHANGE_TYPES)} synthetic recordings (seeds {a.seed_offset}-{a.seed_offset + a.cases - 1}), {n_ch} channels, 3 affected, window {a.window}, "
            f"{a.epochs} training epochs, eps {a.eps}, {a.attack_steps} attack steps, "
            f"{a.spsa_samples} SPSA samples per step. Runtime {time.time() - t0:.0f} s.\n\n"
            + summarise(main_df, atk_df, a, 3 / n_ch))
    (a.out / "spiking_summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
