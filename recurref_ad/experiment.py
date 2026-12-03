"""Run the archived paper operating point and score its component removals."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .alarms import fast_consensus, held_intervals, union
from .calibration import build_channel
from .data import ESAArchive, PACKAGE_ROOT, frozen_spec
from .detector import replay_channel
from esa_benchmark.evaluation import evaluate
from .geometry import query_starts


def write_json(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def channel_intervals(path, spec, labels, ablation, cache, signature, archive_identity, name):
    receipt = cache / f'{name}.json'
    if receipt.exists():
        cached = json.loads(receipt.read_text())
        if cached['signature'] == signature:
            return name, cached
    release = ESAArchive(path, spec).open(archive_identity)
    try:
        times, values = release.channel(name)
    finally:
        release.__exit__()
    calibration = build_channel(times, values, labels, spec, name)
    start, stop = (pd.Timestamp(spec[key]).value for key in ('test_start', 'test_stop'))
    begin, end = np.searchsorted(times, [start, stop])
    context = max(0, begin - 3)
    starts = query_starts(end - begin, archive_observations=len(times) - begin)
    result = replay_channel(values[context:end], times[context:end], starts, calibration,
                            pre_test=begin-context, ablation=ablation)
    ready = result.ready[result.canonical]
    intervals = {
        arm: held_intervals(ready, flags[result.canonical], start, stop).tolist()
        for arm, flags in result.distance.items()
    }
    record = dict(signature=signature, distance=intervals, votes=result.confirmed_votes.tolist(),
                  raw_votes=result.raw_votes.tolist())
    write_json(receipt, record)
    return name, record


def test_labels(labels, categories, names, start, stop):
    a, b = pd.Timestamp(start), pd.Timestamp(stop)
    frame = labels.join(categories, on='ID')
    frame = frame[frame.Channel.isin(names) & (frame.EndTime >= a) & (frame.StartTime < b)].copy()
    frame.StartTime = frame.StartTime.clip(lower=a)
    frame.EndTime = frame.EndTime.clip(upper=b - pd.Timedelta(1, 'ns'))
    return frame


def score_variants(records, labels, start, stop, ablation):
    confirmed = fast_consensus({name: row['votes'] for name, row in records.items()}, start, stop)
    arms = {arm: (arm, confirmed) for arm in next(iter(records.values()))['distance']}
    if ablation:
        unfiltered = fast_consensus({name: row['raw_votes'] for name, row in records.items()}, start, stop)
        arms.update({
            'distance_only': ('distance_only', None),
            'without_cross_channel_voting': ('full', None),
            'without_two_sample_pulse_handling': ('without_two_sample_pulse_handling', unfiltered),
            'pulse_distance_only': ('full', unfiltered),
            'pulse_veto_only': ('without_two_sample_pulse_handling', confirmed),
        })
    scored = {}
    for arm, (distance_arm, votes) in arms.items():
        alarms = {}
        for name, record in records.items():
            distance = np.asarray(record['distance'][distance_arm], dtype=np.int64).reshape(-1, 2)
            alarms[name] = distance if votes is None else union({'distance': distance, 'votes': votes[name]})
        metrics = evaluate(labels, alarms, start, stop)
        metrics['anomaly_hits'] = sorted(row['ID'] for row in metrics['events']
                                         if row['Category'] == 'Anomaly' and row['hit'])
        scored[arm] = metrics
    return scored


def assert_reference(now, expected, key=''):
    if isinstance(expected, dict):
        for name, value in expected.items():
            assert_reference(now[name], value, f'{key}/{name}')
    elif isinstance(expected, float):
        if not np.isclose(now, expected, rtol=0, atol=1e-9):
            raise ValueError(f'{key}: expected {expected}, got {now}')
    elif now != expected:
        raise ValueError(f'{key}: expected {expected}, got {now}')


def run(mission, archive, out, workers, *, ablation=False, channels=None):
    spec = frozen_spec(mission)
    names = sorted(spec['channels'])
    if channels is not None:
        unknown = set(channels) - set(names)
        if unknown:
            raise ValueError(f'Unknown target channels: {sorted(unknown)}')
        names = sorted(set(channels))
    out = Path(out)
    cache = out / 'channels'
    cache.mkdir(parents=True, exist_ok=True)
    identity = sha256(json.dumps(spec, sort_keys=True).encode())
    identity.update(str(ablation).encode())
    for module in sorted(Path(__file__).parent.rglob('*.py')):
        identity.update(module.read_bytes())
    with ESAArchive(archive, spec) as release:
        labels = release.labels()
        categories = pd.read_csv(BytesIO(release.member('anomaly_types.csv'))).set_index('ID')
        job = partial(channel_intervals, release.path, spec, labels, ablation, cache,
                      identity.hexdigest(), release.verified_identity)
    records = {}
    if workers == 1:
        records.update(map(job, names))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(job, name) for name in names]
            for number, future in enumerate(as_completed(futures), 1):
                name, record = future.result()
                records[name] = record
                if number % 5 == 0 or number == len(names):
                    print(f'{mission}: {number}/{len(names)} channels', flush=True)
    records = {name: records[name] for name in names}
    start, stop = (pd.Timestamp(spec[key]).value for key in ('test_start', 'test_stop'))
    truth = test_labels(labels, categories, names, start, stop)
    scored = score_variants(records, truth, start, stop, ablation)
    if channels is None:
        expected = json.loads((PACKAGE_ROOT/'config/expected_esa.json').read_text())[mission]
        for arm, metrics in scored.items():
            assert_reference(metrics, expected[arm], key=f'{mission}/{arm}')
    rows = []
    for arm, metrics in scored.items():
        for profile, values in metrics['profiles'].items():
            categories = ('Anomaly',) if profile == 'Anomaly' else ('Anomaly', 'Rare Event')
            rows.append(dict(mission=mission, arm=arm, profile=profile,
                             precision=values['Event_Precision'], recall=values['Event_Recall'],
                             f05=values['Event_F05'], detected=sum(row['hit'] for row in metrics['events']
                                                                   if row['Category'] in categories),
                             total=values['event_count'],
                             unmatched_alarm_episodes=metrics['false_alarm_episodes'],
                             unannotated_alarm_hours=metrics['unannotated_alarm_hours'],
                             alarm_occupancy=metrics['alarm_occupancy']))
    pd.DataFrame(rows).to_csv(out/'metrics.csv', index=False)
    report = dict(complete=True, mission=mission, archive_sha256=spec['archive_sha256'],
                  full_mission=channels is None, expected_metrics_verified=channels is None, results=scored)
    write_json(out/'evaluation.json', report)
    print(f"{mission}: full F0.5 = {scored['full']['profiles']['Anomaly']['Event_F05']:.6f}", flush=True)
    return report
