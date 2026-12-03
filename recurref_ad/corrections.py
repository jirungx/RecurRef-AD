import numba as nb
import numpy as np

from .geometry import QUERY, REFERENCE
from .vendor.mass_distance import best_match

ENDPOINT_TOLERANCE = .05
RETURN_FRACTION = .25


def find_transitions(values, boundary):
    jumps = np.flatnonzero(np.abs(np.diff(values)) > boundary) + 1
    jumps = jumps[jumps >= 3]
    previous = np.median(np.column_stack([values[jumps - k] for k in (1, 2, 3)]), axis=1)
    return jumps[np.abs(values[jumps] - previous) > boundary]


def step_candidates(values, times, boundary, max_gap, observations):
    index = find_transitions(values, boundary)
    index = index[index + observations <= len(values)]
    indices = index[:, None] + np.arange(-3, observations)
    trace = values[indices].astype(np.float64)
    before, after = trace[:, :3], trace[:, 3:]
    origin, destination = np.median(before, axis=1), np.median(after, axis=1)
    magnitude = np.abs(destination - origin)
    tolerance = ENDPOINT_TOLERANCE * magnitude
    gaps = np.diff(times[indices], axis=1)
    stable = (
        (magnitude > boundary)
        & (np.max(np.abs(before - origin[:, None]), axis=1) <= tolerance)
        & (np.max(np.abs(after - destination[:, None]), axis=1) <= tolerance)
        & np.all((gaps > 0) & (gaps <= max_gap), axis=1)
    )
    return index[stable], origin[stable], destination[stable]


def match_steps(values, times, history):
    origin, destination, days, boundary, max_gap = history
    if not len(days):
        return np.empty(0, np.int64), np.empty(0), np.empty(0, np.int64)
    starts, source, target = step_candidates(values, times, boundary, max_gap, 2)
    tolerance = ENDPOINT_TOLERANCE * np.abs(destination - origin)
    support = np.array([
        len(np.unique(days[(np.abs(origin - a) <= tolerance) & (np.abs(destination - b) <= tolerance)]))
        for a, b in zip(source, target)
    ], dtype=np.int64)
    admitted = support > 0
    return starts[admitted], (target - source)[admitted], support[admitted]


def confirmed_pulses(values, times, jumps, threshold, duration_limit):
    """Find two outlying samples followed by a return to the pre-jump level."""
    starts = jumps[jumps + 2 < len(values)]
    level = values[starts - 1]
    first = values[starts] - level
    second = values[starts + 1] - level
    recovery = values[starts + 2] - level
    elapsed = times[starts + 2] - times[starts]
    return starts[
        (np.sign(first) == np.sign(second))
        & (np.abs(second) > threshold)
        & (np.abs(recovery) <= RETURN_FRACTION * np.abs(first))
        & (elapsed > 0) & (elapsed <= duration_limit)
    ]


@nb.njit(cache=True)
def decisions(values, starts, gap, threshold, pulses, steps, shifts):
    """Check the raw distance, then correct single-sample pulses and known steps."""
    flags = np.zeros(len(starts), dtype=np.bool_)
    for row in range(len(starts)):
        first = starts[row]
        end = first + QUERY - 1
        lo, hi = first - gap - REFERENCE, first - gap
        current = values[first:end+1]
        reference = values[lo:hi]
        score, _ = best_match(current, reference)
        if score <= threshold:
            continue
        pulse_lo = np.searchsorted(pulses, first)
        # The following sample must have arrived to confirm a pulse.
        pulse_hi = np.searchsorted(pulses, end)
        if pulse_lo < pulse_hi:
            current = current.copy()
            for j in pulses[pulse_lo:pulse_hi]:
                current[j-first] = values[j-1]
            score, _ = best_match(current, reference)
            if score <= threshold:
                continue
        step_lo = np.searchsorted(steps, lo, side='right')
        step_hi = np.searchsorted(steps, end)
        if step_lo < step_hi:
            window = values[lo:end+1].copy()
            window[first-lo:] = current
            for k in range(step_lo, step_hi):
                for j in range(steps[k]-lo, len(window)):
                    window[j] -= shifts[k]
            score, _ = best_match(window[first-lo:], window[:REFERENCE])
        flags[row] = score > threshold
    return flags


@nb.njit(cache=True)
def rescore_window(values, first, gap, single_pulses, pulse_starts, steps, shifts):
    end = first + QUERY - 1
    left = first - gap - REFERENCE
    active = values[left:end + 1].copy()
    for j in single_pulses[np.searchsorted(single_pulses, first):
                           np.searchsorted(single_pulses, end)]:
        active[j - left] = values[j - 1]
    for j in pulse_starts[np.searchsorted(pulse_starts, first - 1):
                          np.searchsorted(pulse_starts, end - 1)]:
        for sample in range(max(first, j), j + 2):
            active[sample - left] = values[j - 1]
    for k in range(np.searchsorted(steps, left, side='right'), np.searchsorted(steps, end)):
        active[steps[k] - left:] -= shifts[k]
    return left, active


@nb.njit(cache=True)
def rescore_distance(values, first, gap, single_pulses, pulse_starts, steps, shifts):
    left, active = rescore_window(values, first, gap, single_pulses, pulse_starts, steps, shifts)
    distance, _ = best_match(active[first - left:], active[:REFERENCE])
    return distance


def candidate_changes(values, times, rule):
    oriented = values * rule['direction']
    delta = np.diff(oriented)
    elapsed = np.diff(times)
    regular = (elapsed > 0) & (elapsed <= rule['max_gap'])
    resets = np.flatnonzero(regular & (oriented[:-1] >= rule['high'])
                           & (oriented[1:] <= rule['low'])
                           & (-delta >= rule['reset_limit'])) + 1
    # A forward jump is confirmed when the next sample arrives.
    jumps = np.flatnonzero(regular[:-1] & regular[1:] & (delta[:-1] > rule['forward_limit'])
                           & ((oriented[2:] - oriented[:-2]) >= .75 * delta[:-1])) + 2
    return resets, jumps


@nb.njit(cache=True)
def reset_corrected_window(values, first, gap, single_pulses, two_pulses,
                           existing_steps, existing_shifts, resets, reset_shifts):
    end = first + QUERY - 1
    left, active = rescore_window(values, first, gap, single_pulses, two_pulses, existing_steps, existing_shifts)
    for k in range(np.searchsorted(resets, left, side='right'), np.searchsorted(resets, end, side='right')):
        active[resets[k] - left:] -= reset_shifts[k]
    return left, active


@nb.njit(cache=True)
def reset_corrected_distance(values, first, gap, single_pulses, two_pulses,
                             existing_steps, existing_shifts, resets, reset_shifts):
    left, active = reset_corrected_window(values, first, gap, single_pulses, two_pulses,
                                          existing_steps, existing_shifts, resets, reset_shifts)
    distance, _ = best_match(active[first - left:], active[:REFERENCE])
    return distance
