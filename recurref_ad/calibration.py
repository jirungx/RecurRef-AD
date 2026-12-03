"""Build fitted state from the paper's operating point and historical data."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._fit import anchor_bank, historical_steps


@dataclass(frozen=True)
class ChannelCalibration:
    threshold: float
    jump_boundary: float
    steps: tuple
    anchors: tuple
    gamma: float
    reset: dict | None


def build_channel(times, values, labels, spec, name):
    cutoff = pd.Timestamp(spec['fit_end']).value
    fit = np.searchsorted(times, cutoff)
    before_cutoff = pd.Timestamp(cutoff)
    history = labels[(labels.Channel == name) & (labels.StartTime < before_cutoff)].copy()
    history.EndTime = history.EndTime.clip(upper=before_cutoff - pd.Timedelta(1, 'ns'))
    pars = spec['channels'][name]
    return ChannelCalibration(
        pars['distance_threshold'],
        pars['jump_boundary'],
        historical_steps(values[:fit], times[:fit], history, pars['jump_boundary']),
        anchor_bank(values[:fit], times[:fit], history, cutoff),
        spec['support_boundary'],
        spec['accumulator_rules'].get(name),
    )
