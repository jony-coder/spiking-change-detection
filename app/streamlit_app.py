"""Spiking change detection dashboard: watch the neurons, see the change, explain it, attack it.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from xcd import CHANGE_TYPES, explain_change, make_detector, make_synthetic_case
from xcd import plotting as xplot
from xcd.faithfulness import precision_at_k

from spikecd import POPULATION_NEURONS, SpikingPopulationDetector, plots
from spikecd.efficiency import window_stat_operation_counts
from spikecd.robustness import ATTACKS, attack_outcome, run_attack

st.set_page_config(page_title="Spiking Change Detection", layout="wide")
st.title("Spiking Change Detection")
st.caption(
    "A training-free spiking neural network finds where a multichannel signal changed, explains which "
    "channels drove it, and is put under attack. Synthetic data, so the true change is known."
)

with st.sidebar:
    st.header("Recording")
    change_type = st.selectbox("Injected change", CHANGE_TYPES)
    n_channels = st.slider("Channels", 6, 40, 20)
    n_affected = st.slider("Changed channels", 1, 6, 3)
    strength = st.slider("Change strength", 0.25, 2.0, 1.0, 0.25)
    seed = int(st.number_input("Seed", 0, 10_000, 100))

    st.header("Spiking neurons")
    gain = st.slider("Input gain", 0.1, 2.0, 0.5, 0.1, help="Higher gain = more spikes.")
    decay = st.slider("Membrane decay", 0.5, 0.99, 0.9, 0.01, help="How long a neuron remembers input.")
    window = st.slider("Window (samples per side)", 20, 100, 50, 5)

    st.header("Explanation")
    method = st.radio("Method", ["occlusion", "ig"], format_func={"occlusion": "Occlusion (forward passes)",
                                                                 "ig": "Integrated Gradients (surrogate)"}.get)
    budget = st.slider("Top-k channels", 1, 6, 3)


@st.cache_resource(show_spinner="Running the spiking detector ...")
def analyse(change_type, n_channels, n_affected, strength, seed, gain, decay, window, method, budget):
    case = make_synthetic_case(n_channels=n_channels, n_affected=n_affected, change_type=change_type,
                               strength=strength, seed=seed)
    det = SpikingPopulationDetector(window=window, gain=gain, decay=decay)
    exp = explain_change(case.X, detector=det, method=method, budget=budget, n_random=30,
                         channel_names=case.channel_names)
    ref = make_detector("window_stat", window=window).fit(case.X)
    ref_tau = ref.select_boundary(ref.standardize(case.X))
    return case, det, exp, ref, ref_tau


case, det, exp, ref, ref_tau = analyse(change_type, n_channels, n_affected, strength, seed, gain, decay,
                                       window, method, budget)
Z, tau, names = exp.Z, exp.tau, exp.channel_names
ops = det.operation_counts(Z)
cnn_nj = plots.cnn_energy_nj(Z.shape[1], window)
hit = abs(tau - case.tau) <= 25

c1, c2, c3, c4 = st.columns(4)
c1.metric("Detected change", tau, f"{tau - case.tau:+d} vs true ({case.tau})",
          delta_color="normal" if hit else "inverse")
c2.metric(f"Explanation precision@{len(case.affected)}",
          f"{precision_at_k(exp.attribution.ranking, case.affected):.2f}",
          f"chance {len(case.affected) / Z.shape[1]:.2f}", delta_color="off")
c3.metric("Neurons firing", f"{ops['spike_rate_l1']:.0%}", f"{4 * Z.shape[1]} neurons, no training",
          delta_color="off")
c4.metric("Energy per window (est.)", f"{ops['energy_nj']:.1f} nJ", f"{cnn_nj / ops['energy_nj']:.0f}x less than CNN",
          delta_color="off")

tab_detect, tab_spikes, tab_explain, tab_energy, tab_attack = st.tabs(
    ["Detection", "Spikes", "Explanation", "Energy", "Attack"])

with tab_detect:
    st.pyplot(xplot.plot_profile(exp, case.tau))
    st.caption(f"Window-statistics reference detector (xcd) on the same recording: boundary {ref_tau} "
               f"({ref_tau - case.tau:+d} vs true).")
    st.subheader("Top-ranked channels around the change")
    st.pyplot(xplot.plot_top_signals(exp, k=min(4, budget + 1), true_channels=case.affected))

with tab_spikes:
    st.markdown(
        "Every channel has four leaky integrate-and-fire neurons: **x+** (above its usual level), "
        "**x-** (below), **dx+** (rising fast), **dx-** (falling fast). The detector compares how often "
        "they fire in the window before and after each candidate boundary."
    )
    order = list(exp.attribution.ranking)
    ch = st.selectbox("Channel", order, format_func=lambda j: f"{names[j]}"
                      + ("  (truly changed)" if j in set(case.affected) else "")
                      + f"  - rank {order.index(j) + 1}")
    st.pyplot(plots.plot_spike_raster(det, Z, tau, int(ch), names[ch], case.tau))
    st.pyplot(plots.plot_rate_change(det, Z, tau, names, case.affected))
    change = plots.neuron_changes(det, Z, tau)[:, int(ch)]
    st.dataframe(pd.DataFrame({"neuron": POPULATION_NEURONS, "rate change (noise units)": change.round(2)}),
                 hide_index=True)

with tab_explain:
    left, right = st.columns([2, 3])
    with left:
        st.pyplot(xplot.plot_attribution_bars(exp))
    with right:
        st.pyplot(xplot.plot_faithfulness(exp))
    f = exp.faithfulness
    st.caption(
        f"Removing the top-{f.k} channels removes {f.deletion:.0%} of the change score (random orderings: "
        f"{f.random_deletion_mean:.0%}, p = {f.deletion_p:.3f}). "
        + ("IG uses surrogate gradients because spikes are a step function, so its completeness gap "
           f"({exp.attribution.completeness_gap:.2f}) is not near zero; Occlusion needs no gradients."
           if method == "ig" else "Occlusion replaces each channel by its pre-change level and measures the drop.")
    )
    st.dataframe(exp.top_channels(min(10, Z.shape[1])).round(3), use_container_width=True)

with tab_energy:
    ws = window_stat_operation_counts(ref)
    st.pyplot(plots.plot_energy({
        "spiking population (this recording)": ops["energy_nj"],
        "window statistics (xcd)": ws["energy_nj"],
        "CNN encoder (xcd, default size)": cnn_nj,
    }))
    st.markdown(
        f"Per window: **{ops['mac']:,.0f}** multiply-accumulates (membrane updates) and **{ops['ac']:,.0f}** "
        f"accumulates (input differences and spike counting); {ops['spike_rate_l1']:.0%} of neuron-steps "
        "produce a spike. Estimate from operation counts (MAC 4.6 pJ, AC 0.9 pJ, 45 nm; Horowitz 2014); "
        "it ignores memory access and pays off only on hardware that skips silent neurons."
    )

with tab_attack:
    st.markdown(
        "An attacker adds a small perturbation (at most **eps** standard deviations per sample) to hide "
        "the change. **PGD** follows the (surrogate) gradient; **SPSA** only looks at scores; "
        "**random** is the control."
    )
    a1, a2 = st.columns(2)
    attack = a1.selectbox("Attack", ATTACKS, index=1)
    eps = a2.select_slider("Budget eps", [0.05, 0.1, 0.25, 0.5], value=0.1)
    if not hit:
        st.info("The clean change was not detected on this recording, so there is nothing to hide. "
                "Try another seed.")
    elif st.button("Run attack"):
        with st.spinner("Attacking ..."):
            delta = run_attack(attack, det, Z, tau, eps, seed=seed)
            o = attack_outcome(det, Z, delta, tau, case.tau, tol=25)
        m1, m2 = st.columns(2)
        m1.metric("Change still detected?", "yes" if o["detected_after"] else "no",
                  f"boundary now {o['tau_after']}", delta_color="off")
        m2.metric("Change score drop", f"{o['relative_score_drop']:.0%}")
        top = int(exp.attribution.ranking[0])
        st.pyplot(plots.plot_attack(det, Z, delta, tau, top, names[top], case.tau))
        st.caption(f"Largest change to any sample: {np.abs(delta).max():.2f} standard deviations.")
