import numpy as np

COINCIDENCE_NS = 10**9
VOTES = 3


def merge(intervals):
    result = []
    for a,b in sorted((int(start), int(stop)) for start, stop in intervals):
        if result and a <= result[-1][1]: result[-1][1] = max(result[-1][1],b)
        else: result.append([a,b])
    return np.asarray(result,dtype=np.int64).reshape(-1,2)


def overlap(a,b):
    i=j=0; result=[]
    while i<len(a) and j<len(b):
        left,right=max(a[i,0],b[j,0]),min(a[i,1],b[j,1])
        if left<right: result.append([left,right])
        if a[i,1]<=b[j,1]:i+=1
        else:j+=1
    return np.asarray(result,dtype=np.int64).reshape(-1,2)


def fast_consensus(transitions, start, stop):
    # Merge within each channel so repeated jumps count as one vote.
    votes = {ch: merge((int(t), min(stop, int(t) + COINCIDENCE_NS)) for t in clock if start <= t < stop)
             for ch, clock in transitions.items()}
    if not any(len(intervals) for intervals in votes.values()):
        return votes
    intervals = np.concatenate(list(votes.values()))
    edges, inverse = np.unique(intervals.reshape(-1), return_inverse=True)
    changes = np.zeros(len(edges), dtype=np.int64)
    np.add.at(changes, inverse[::2], 1)
    np.add.at(changes, inverse[1::2], -1)
    inside = np.cumsum(changes) >= VOTES
    switches = np.diff(np.r_[False, inside].astype(np.int8))
    active = np.column_stack((edges[switches == 1], edges[switches == -1]))
    return {ch: overlap(intervals, active) for ch, intervals in votes.items()}


def held_intervals(clock, bits, start, stop):
    """Turn decision bits into half-open intervals within the replay period."""
    first = np.searchsorted(clock, start, side='right')
    last = np.searchsorted(clock, stop)
    edges = np.r_[start, clock[first:last], stop]
    states = np.r_[False, bits[first - 1] if first else False, bits[first:last], False]
    changes = np.diff(states.astype(np.int8))
    return np.column_stack((edges[changes == 1], edges[changes == -1]))


def union(channels):
    return merge(interval for intervals in channels.values() for interval in intervals)


def combine(distance, clocks, start, stop):
    rapid = fast_consensus(clocks, start, stop)
    fused = {name: merge([*intervals, *rapid[name]]) for name, intervals in distance.items()}
    return rapid, fused, union(fused)
