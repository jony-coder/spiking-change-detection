"""spikecd - spiking change detection, efficiency and adversarial robustness.

Built on xcd (explainable-change-detection).  ``SpikingPopulationDetector`` is
NumPy only; the trained ``SpikingDetector`` needs PyTorch.  ``robustness`` and
``efficiency`` work with any xcd detector.
"""

from .efficiency import ENERGY_PJ, cnn_operation_counts, energy_nj, operation_counts
from .population import POPULATION_NEURONS, SpikingPopulationDetector
from .robustness import (
    ATTACKS,
    attack_outcome,
    pgd_evasion,
    random_perturbation,
    run_attack,
    spsa_evasion,
    topk_overlap,
)

__version__ = "0.1.0"

__all__ = [
    "SpikingPopulationDetector",
    "POPULATION_NEURONS",
    "ENERGY_PJ",
    "energy_nj",
    "cnn_operation_counts",
    "operation_counts",
    "ATTACKS",
    "attack_outcome",
    "pgd_evasion",
    "spsa_evasion",
    "random_perturbation",
    "run_attack",
    "topk_overlap",
    "SpikingDetector",
]


def __getattr__(name):
    if name == "SpikingDetector":  # lazy: only import PyTorch when asked for
        from .spiking import SpikingDetector

        return SpikingDetector
    raise AttributeError(name)
