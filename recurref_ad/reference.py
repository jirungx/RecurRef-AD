"""Distance flags and recurrence screening for candidate shifts."""
import numba as nb
import numpy as np

from .geometry import GAP, QUERY, REFERENCE
from .vendor.mass_distance import best_match, mass


@nb.njit(cache=True)
def initial_distance_flags(values, starts, threshold):
    ordinary = np.zeros(len(starts), np.bool_)
    check_earlier = np.zeros(len(starts), np.bool_)
    square_boundary = threshold*threshold
    count = REFERENCE-QUERY+1
    for row, first in enumerate(starts):
        query = values[first:first+QUERY]
        if first < REFERENCE+GAP:
            score, _ = best_match(query, values[first-REFERENCE:first])
            ordinary[row] = score>threshold
            continue
        reference = values[first-REFERENCE-GAP:first]
        profile = mass(query, reference)
        near = np.min(profile[GAP:])
        # Use the direct comparator when FFT rounding could change the decision.
        amplitude = max(np.max(np.abs(query)), np.max(np.abs(reference)))
        band = 1e-10*(REFERENCE+GAP+QUERY)*amplitude*amplitude
        if abs(near-square_boundary) <= band:
            score, _ = best_match(query, reference[GAP:])
            ordinary[row] = score>threshold
        else:
            ordinary[row] = near>square_boundary
        if not ordinary[row]:
            # A close match in the earlier window rules out a shifted alarm.
            check_earlier[row] = np.min(profile[:count]) >= square_boundary-band
    return ordinary, check_earlier


@nb.njit(cache=True)
def historical_support(y, positions, tau, scale, gamma, bank, means, offsets, q, r, limit):
    """Largest block support among the immediate matches, capped at limit."""
    supported = np.full(len(positions), limit, np.int8)
    cached = np.full(len(y), -1, np.int8)
    radius = (gamma * scale) ** 2
    for row, first in enumerate(positions):
        left = first - r
        profile = mass(y[first:first+q], y[left:first])
        strongest = -1
        for loc, squared in enumerate(profile):
            if np.sqrt(squared) > tau:
                continue
            pos = left + loc
            if pos + q <= first - GAP:
                strongest = limit
                break
            if cached[pos] < 0:
                avg = 0.
                for value in y[pos:pos+q]:
                    avg += np.float64(value)
                avg /= q
                count = 0
                for block in range(len(offsets)-1):
                    for anchor in range(offsets[block], offsets[block+1]):
                        gap = avg - means[anchor]
                        if q * gap * gap > radius:
                            continue
                        distance = 0.
                        for j in range(q):
                            delta = np.float64(y[pos+j]) - np.float64(bank[anchor,j])
                            distance += delta * delta
                            if distance > radius:
                                break
                        if np.sqrt(distance) / scale <= gamma:
                            count += 1
                            break
                    if count >= limit:
                        break
                cached[pos] = count
            strongest = max(strongest, cached[pos])
            if strongest == limit:
                break
        if strongest >= 0:
            supported[row] = strongest
    return supported

