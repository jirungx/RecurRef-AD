import unittest

import numpy as np

from recurref_ad.alarms import fast_consensus, held_intervals
from recurref_ad.calibration import ChannelCalibration
from recurref_ad.detector import replay_channel
from recurref_ad.geometry import QUERY, query_starts


class ReplaySmoke(unittest.TestCase):
    def test_replay_and_control_paths(self):
        values = np.ones(750, dtype=np.float32)
        times = np.arange(len(values), dtype=np.int64) * 10**9
        empty = np.empty(0, dtype=np.int64)
        bank = np.ones((1, QUERY), dtype=np.float32)
        config = ChannelCalibration(.1, .1, (empty, empty, empty, .1, 3*10**9),
                                    (bank, np.ones(1), np.array([0,1])), 1.0, None)
        starts = query_starts(len(values), archive_observations=len(values))
        result = replay_channel(values, times, starts, config, ablation=True)
        self.assertGreater(len(result.ready), 0)
        self.assertEqual(result.ready[0], times[starts[0]+QUERY-1])
        for decisions in result.distance.values():
            self.assertFalse(decisions.any())
        self.assertEqual(len(result.confirmed_votes), 0)

    def test_vote_quorum_and_half_open_alarm(self):
        ns = 10**9
        clocks = {'a':[0], 'b':[ns//2], 'c':[ns//2], 'd':[2*ns]}
        votes = fast_consensus(clocks, 0, 4*ns)
        for name in ('a','b','c'):
            np.testing.assert_array_equal(votes[name], [[ns//2,ns]])
        self.assertEqual(len(votes['d']), 0)
        alarms = held_intervals(np.array([ns,2*ns]), np.array([True,False]), 0, 4*ns)
        np.testing.assert_array_equal(alarms, [[ns,2*ns]])
