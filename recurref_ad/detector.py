"""RecurRef-AD query replay and controlled component removals."""
from dataclasses import dataclass

import numpy as np

from .corrections import (
    RETURN_FRACTION, candidate_changes, confirmed_pulses, decisions,
    find_transitions, match_steps, rescore_distance, reset_corrected_distance,
)
from .geometry import GAP, QUERY, REFERENCE
from .reference import historical_support, initial_distance_flags

EMPTY = np.empty(0, dtype=np.int64)
NO_SHIFTS = np.empty(0, dtype=np.float64)
NO_BANK = (np.empty((0, QUERY), dtype=np.float32), NO_SHIFTS, np.array([0], dtype=np.int64))


@dataclass(frozen=True)
class ChannelReplay:
    ready: np.ndarray
    canonical: np.ndarray
    distance: dict[str, np.ndarray]
    confirmed_votes: np.ndarray
    raw_votes: np.ndarray


def signal_changes(values, times, calibration):
    jumps = find_transitions(values, calibration.jump_boundary)
    single = jumps[jumps + 1 < len(times)]
    single = single[np.abs(values[single + 1] - values[single - 1]) <=
                    RETURN_FRACTION * np.abs(values[single] - values[single - 1])]
    double = confirmed_pulses(values, times, jumps, calibration.jump_boundary, calibration.steps[-1])
    steps, shifts, _ = match_steps(values, times, calibration.steps)
    resets, reset_shifts = EMPTY, NO_SHIFTS
    if calibration.reset:
        resets, _ = candidate_changes(values, times, calibration.reset)
        reset_shifts = values[resets].astype(np.float64) - values[resets - 1]
    return jumps, single, double, steps, shifts, resets, reset_shifts


def replay_channel(values, times, starts, calibration, *, pre_test=0, ablation=False):
    """Keep the final decision for each query completion timestamp."""
    jumps, single, double, steps, shifts, resets, reset_shifts = signal_changes(values, times, calibration)
    confirmed = times[jumps[~np.isin(jumps, double + 2)]]
    raw_votes = times[jumps]
    # Pre-split observations supply jump context; reference windows begin in Test.
    single, double = single[single >= pre_test] - pre_test, double - pre_test
    keep = steps >= pre_test
    steps, shifts = steps[keep] - pre_test, shifts[keep]
    keep = resets >= pre_test
    resets, reset_shifts = resets[keep] - pre_test, reset_shifts[keep]
    values, times = values[pre_test:], times[pre_test:]
    threshold, gamma = calibration.threshold, calibration.gamma
    bank, means, offsets = calibration.anchors
    scale = (max(threshold, np.sqrt(QUERY)*1e-6*max(1., float(np.abs(bank).max())))
             if len(bank) else threshold)
    ends = starts + QUERY - 1
    ready = times[ends]
    canonical = np.r_[ready[:-1] != ready[1:], True] if len(ready) else np.empty(0, dtype=bool)
    raw, earlier = initial_distance_flags(values, starts, threshold)

    def reference_flags(pulses, changepoints, changes):
        immediate = raw.copy()
        immediate[raw] = decisions(values, starts[raw], 0, threshold, pulses, changepoints, changes)
        if len(offsets) < 2:
            return immediate, EMPTY
        eligible = np.flatnonzero(canonical & earlier)
        positive = decisions(values, starts[eligible], GAP, threshold, pulses, changepoints, changes)
        return immediate, eligible[positive]

    def support(eligible, anchors):
        return historical_support(values, starts[eligible], threshold, scale, gamma,
                                  *anchors, QUERY, REFERENCE, 1)

    def finish(immediate, eligible, supported, pulses, changepoints, changes,
               double_pulses=double, reset_enabled=True):
        flags = immediate.copy()
        flags[eligible[supported == 0]] = True
        positive = np.flatnonzero(canonical & flags)
        inside = (np.searchsorted(double_pulses, ends[positive] - 1) >
                  np.searchsorted(double_pulses, starts[positive] - 1))
        for i in positive[inside]:
            gap = 0 if immediate[i] else GAP
            distance = rescore_distance(values, starts[i], gap, pulses, double_pulses, changepoints, changes)
            flags[i] = distance > threshold
        if reset_enabled and len(resets):
            positive = np.flatnonzero(canonical & flags)
            left = starts[positive] - REFERENCE - np.where(immediate[positive], 0, GAP)
            crossing = (np.searchsorted(resets, ends[positive], side='right') >
                        np.searchsorted(resets, left, side='right'))
            keep = ~np.isin(changepoints, resets)
            for i in positive[crossing]:
                gap = 0 if immediate[i] else GAP
                distance = reset_corrected_distance(
                    values, starts[i], gap, pulses, double_pulses,
                    changepoints[keep], changes[keep], resets, reset_shifts,
                )
                flags[i] = distance > threshold
        return flags

    immediate, eligible = reference_flags(single, steps, shifts)
    supported = support(eligible, calibration.anchors)
    variants = {'full': finish(immediate, eligible, supported, single, steps, shifts)}
    if ablation:
        variants['distance_only'] = raw
        variants['without_recurrence_screening'] = finish(immediate, EMPTY, EMPTY, single, steps, shifts)
        variants['without_historical_support'] = finish(
            immediate, eligible, support(eligible, NO_BANK), single, steps, shifts,
        )
        variants['without_two_sample_pulse_handling'] = finish(
            immediate, eligible, supported, single, steps, shifts, double_pulses=EMPTY,
        )
        variants['without_accumulator_reset_correction'] = finish(
            immediate, eligible, supported, single, steps, shifts, reset_enabled=False,
        )
        for name, pulses, changepoints, changes in (
            ('without_single_observation_pulse', single[:0], steps, shifts),
            ('without_level_transition', single, steps[:0], shifts[:0]),
            ('without_initial_distance_corrections', EMPTY, EMPTY, NO_SHIFTS),
        ):
            ordinary, selected = reference_flags(pulses, changepoints, changes)
            variants[name] = finish(ordinary, selected, support(selected, calibration.anchors),
                                    pulses, changepoints, changes)
    return ChannelReplay(ready, canonical, variants, confirmed, raw_votes)
