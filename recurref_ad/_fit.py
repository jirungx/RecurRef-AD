import numpy as np
import pandas as pd

from .alarms import merge
from .corrections import step_candidates
from .geometry import QUERY, STRIDE

BLOCKS = 4
ANCHORS_PER_BLOCK = 1024
FIT_PLATEAU = 20
MIN_SHIFT_SHARE = .25
MAX_CADENCE_MULTIPLE = 3
DAY_NS = 86_400 * 10**9


def overlap_mask(starts, ends, intervals):
    # A window overlaps a label if more labels have started than ended.
    if not len(intervals):
        return np.zeros(len(starts), dtype=bool)
    a = np.sort(intervals.StartTime.to_numpy('datetime64[ns]'))
    b = np.sort(intervals.EndTime.to_numpy('datetime64[ns]'))
    return np.searchsorted(a, ends, side='right') > np.searchsorted(b, starts, side='left')


def annotation_intervals(frame):
    return merge(zip(frame.StartTime.astype('int64'), frame.EndTime.astype('int64') + 1))


def anchor_bank(values, clock, fit_annotations, fit_stop):
    positions = np.arange(0, len(values)-QUERY+1, STRIDE, dtype=np.int64)
    stamps = clock.view('datetime64[ns]')
    candidate = positions[~overlap_mask(stamps[positions], stamps[positions+QUERY-1], fit_annotations)]
    bounds = clock[0] + (fit_stop-int(clock[0])) * np.arange(BLOCKS+1, dtype=np.int64) // BLOCKS
    windows, offsets = [], [0]
    width = np.arange(QUERY, dtype=np.int64)
    for a, b in zip(bounds[:-1], bounds[1:]):
        legal = candidate[(clock[candidate] >= a) & (clock[candidate+QUERY-1] < b)]
        count = min(len(legal), ANCHORS_PER_BLOCK)
        if count:
            # Spread the anchors across the block in time order.
            selected = legal[np.linspace(0, len(legal)-1, count, dtype=np.int64)]
            windows.append(values[selected[:,None]+width])
            offsets.append(offsets[-1]+count)
    bank = np.ascontiguousarray(np.concatenate(windows)) if windows else np.empty((0,QUERY),np.float32)
    average = bank.mean(axis=1, dtype=np.float64)
    return bank, average, np.asarray(offsets, dtype=np.int64)


def historical_steps(values, times, annotated, fast_boundary):
    low, high = np.quantile(values, [.001, .999])
    boundary = max(fast_boundary, MIN_SHIFT_SHARE * float(high - low))
    intervals = np.diff(times)
    intervals = intervals[intervals > 0]
    if not len(intervals):
        raise ValueError('A nonempty cadence is required for state transition matching')
    max_gap = MAX_CADENCE_MULTIPLE * int(np.median(intervals))
    starts, origin, destination = step_candidates(values, times, boundary, max_gap, FIT_PLATEAU)
    nominal = np.ones(len(starts), dtype=bool)
    for a, b in annotation_intervals(annotated):
        nominal &= ~((times[starts - 3] < b) & (times[starts + FIT_PLATEAU - 1] >= a))
    return origin[nominal], destination[nominal], times[starts[nominal]] // DAY_NS, boundary, max_gap
