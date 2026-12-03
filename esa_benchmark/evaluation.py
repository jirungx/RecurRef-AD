from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import pandas as pd

from recurref_ad.alarms import merge, overlap, union
from .metrics import ChannelAwareFScore, ESAScores

PROFILES = {'Anomaly': ['Anomaly'], 'Anomaly+Rare': ['Anomaly', 'Rare Event']}


def prediction(intervals, start, stop):
    clock = {start: 0, stop - 1: 0}
    for a, b in intervals:
        clock[int(a)] = 1
        clock[min(int(b), stop - 1)] = int(b == stop)
    return np.asarray([[pd.Timestamp(time), value] for time, value in sorted(clock.items())], dtype=object)


def annotation_intervals(frame):
    return merge(zip(frame.StartTime.astype('int64'), frame.EndTime.astype('int64') + 1))


def evaluate(raw, channels, start, stop):
    spacecraft = union(channels)
    predictions = prediction(spacecraft, start, stop)
    pairs = {name: prediction(events, start, stop) for name, events in channels.items()}
    span = pd.Timestamp(start), pd.Timestamp(stop - 1)
    profiles = {}
    for name, categories in PROFILES.items():
        count = raw[raw.Category.isin(categories)].ID.nunique()
        with redirect_stdout(StringIO()):
            event = ESAScores(betas=.5, select_labels={'Category': categories}, full_range=span).score(raw.copy(), predictions.copy())
            localized = ChannelAwareFScore(beta=.5, select_labels={'Category': categories}, full_range=span).score(raw.copy(), dict(pairs))
        profiles[name] = dict(event_count=int(count), Event_Precision=float(event['EW_precision']),
                              Event_Recall=float(event['EW_recall']), Event_F05=float(event['EW_F_0.50']),
                              channel_aware={k: float(value) for k, value in localized.items()})
    annotated = annotation_intervals(raw)
    alarm_ns = sum(int(b) - int(a) for a, b in spacecraft)
    unannotated_ns = alarm_ns - sum(int(b) - int(a) for a, b in overlap(spacecraft, annotated))
    false = sum(not len(overlap(np.asarray([[a, b]]), annotated)) for a, b in spacecraft)
    events = []
    for event, rows in raw[raw.Category.isin(PROFILES['Anomaly+Rare'])].groupby('ID'):
        detected = bool(len(overlap(spacecraft, annotation_intervals(rows))))
        localized = any(len(overlap(channels[name], annotation_intervals(group))) for name, group in rows.groupby('Channel'))
        events.append(dict(ID=str(event), Category=str(rows.Category.iloc[0]), hit=detected, localized=localized))
    return dict(profiles=profiles, alarm_episodes=len(spacecraft), false_alarm_episodes=false,
                unannotated_alarm_hours=(unannotated_ns / 1e9) / 3600, alarm_occupancy=alarm_ns / (stop - start), events=events)
