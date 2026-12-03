import numpy as np

QUERY = 100
REFERENCE = 500
GAP = 100
STRIDE = 5


def query_starts(observations, *, archive_observations=None):
    last_exclusive = observations - QUERY + 1
    if archive_observations is not None:
        # ESA replay skips a window ending on the last sample in the archive.
        last_exclusive = min(last_exclusive, archive_observations - QUERY)
    return np.arange(REFERENCE, last_exclusive, STRIDE, dtype=np.int64)
