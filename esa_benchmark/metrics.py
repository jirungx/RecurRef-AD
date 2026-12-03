# Adapted from ESA-ADB / TimeEval.
# https://github.com/kplabs-pl/ESA-ADB/tree/aeebcd9ecd3e7266d6d6a035a8081b3da83dfe33/timeeval/metrics
#
# MIT License
#
# Copyright (c) 2024 Airbus
# Copyright (c) 2024 KP Labs
# Copyright (c) 2020-2021 Phillip Wenig and Sebastian Schmidl
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""ESA-ADB corrected event-wise and channel-aware metrics at the pinned commit."""
from typing import Dict, Optional

import numpy as np
import pandas as pd
import portion as P

NANOSECONDS_IN_SECOND = 1e9


def convert_time_series_to_events(vector=[[pd.to_datetime("2015-01-01"), 0], [pd.to_datetime("2015-01-05"), 1], [pd.to_datetime("2015-01-10"), 1],
                         [pd.to_datetime("2015-01-18"), 1], [pd.to_datetime("2015-01-20"), 0]]):
    """
    Convert time series (a list of timestamps and values > 0 indicating for the anomalous instances)
    to a list of events. The events are considered as durations,
    i.e. setting 1 at index i corresponds to an anomalous interval [i, i+1).

    :param vector: a list of elements belonging to {0, 1}
    :return: a list of couples, each couple representing the start and stop of
    each event
    """
    vector = np.asarray(vector)

    def find_runs(x):
        """Find runs of consecutive items in an array."""

        # ensure array
        x = np.asanyarray(x)
        if x.ndim != 1:
            raise ValueError('only 1D array supported')
        n = x.shape[0]

        # handle empty array
        if n == 0:
            return np.array([]), np.array([]), np.array([])

        else:
            # find run starts
            loc_run_start = np.empty(n, dtype=bool)
            loc_run_start[0] = True
            np.not_equal(x[:-1], x[1:], out=loc_run_start[1:])
            run_starts = np.nonzero(loc_run_start)[0]

            # find run values
            run_values = x[loc_run_start]

            # find run lengths
            run_lengths = np.diff(np.append(run_starts, n))

            run_ends = run_starts + run_lengths

            return np.stack((run_starts[run_values > 0], run_ends[run_values > 0])).transpose()

    non_zero_runs = find_runs(vector[..., 1])

    events = []
    n = len(vector)
    for x, y in non_zero_runs:
        if y == n:
            events.append(P.closed(vector[..., 0][x], vector[..., 0][y - 1]))
        else:
            events.append(P.closedopen(vector[..., 0][x], vector[..., 0][y]))
    events = P.Interval(*events)

    return events


class ESAScores:
    """Computes the corrected event-wise F-score, alarming precision, and affiliation-based F-score
    used in the ESA Anomaly Detection Benchmark.

    Parameters
    ----------
    betas : float or list
        beta determines the weight of recall in the combined F-beta-scores.
        beta < 1 lends more weight to precision, while beta > 1 favors recall.
        Multiple betas can be provided as a list.
    select_labels : dict
        Optional dictionary of event categories, classes or types to include in the calculation.
        Dictionary should contain column names and values from anomaly_types.csv as keys and values.
        If None, all events are included.
    full_range : tuple of datetimes
        Optional tuple of (start time, end time) of the original data.
        If None, it is automatically inferred from the data.
    name : str
        Optional custom name for the metric.
    """

    def __init__(self,
                 betas: float = 1,
                 select_labels: Optional[dict] = None,
                 full_range: Optional[tuple] = None,
                 name: Optional[str] = None) -> None:
        self._betas = np.atleast_1d(betas)
        self.full_range = full_range

        if select_labels is None or len(select_labels) == 0:
            self.selected_labels = dict()
            filter_string = "ALL"
        else:
            select_labels = {col: np.atleast_1d(val) for col, val in select_labels.items()}
            self.selected_labels = select_labels
            filter_string = "_".join(["_".join(val) for val in select_labels.values()])
        self._name = filter_string if name is None else name

    def score(self, y_true: pd.DataFrame, y_pred: np.ndarray) -> dict:
        """
        Calculate scores.
        :param y_true: DataFrame representing labels.csv from ESA-ADB without the "Channel" column
        :param y_pred: list of pairs (timestamp, is_anomaly), where is_anomaly is binary, 0 - nominal, 1 - anomaly
        :return: dictionary of calculated scores
        """
        y_pred = np.asarray(y_pred)

        if self.full_range is None:  # automatic full range
            self.full_range = (min(y_true["StartTime"].min(), min(y_pred[..., 0])), max(y_true["EndTime"].max(), max(y_pred[..., 0])))
        else:
            assert self.full_range[0] <= y_true["StartTime"].min()
            assert self.full_range[1] >= y_true["EndTime"].max()
            assert self.full_range[0] <= min(y_pred[..., 0])
            assert self.full_range[1] >= max(y_pred[..., 0])
        if y_pred[0, 0] > self.full_range[0]:
            y_pred = np.array([np.array([self.full_range[0], y_pred[0, 1]]), *y_pred])
        if y_pred[-1, 0] < self.full_range[1]:
            y_pred = np.array([*y_pred, np.array([self.full_range[1], y_pred[-1, 1]])])

        events_pred = convert_time_series_to_events(y_pred)

        filtered_y_true = y_true.copy()
        for col, val in self.selected_labels.items():
            filtered_y_true = filtered_y_true[filtered_y_true[col].isin(val)]

        # event-wise scores
        true_positives = 0
        false_positives = 0
        redundant_detections = 0
        false_negatives = 0
        matched_events_pred = [False for _ in events_pred]
        for aid in filtered_y_true["ID"].unique():
            gt = filtered_y_true[filtered_y_true["ID"] == aid]

            gt_intervals = []
            for _, row in gt[["StartTime", "EndTime"]].iterrows():
                gt_intervals.append(P.closed(*row))
            gt_intervals = P.Interval(*gt_intervals)

            already_detected = [0 for _ in gt_intervals]
            at_least_one_detected = False
            for p, pred in enumerate(events_pred):
                if pred.upper < gt_intervals.lower or pred.lower > gt_intervals.upper:
                    continue
                intersections = [not (pred & g).empty for g in gt_intervals]
                if not any(intersections):
                    continue
                matched_events_pred[p] = True
                if not at_least_one_detected:
                    true_positives += 1
                    at_least_one_detected = True
                for i, val in enumerate(intersections):
                    if val:
                        already_detected[i] += 1

            for det in already_detected:
                if det > 1:
                    redundant_detections += (det - 1)

            if not at_least_one_detected:
                false_negatives += 1

        events_gt = []
        for _, row in y_true[["StartTime", "EndTime"]].iterrows():
            events_gt.append(P.closed(*row))
        events_gt = P.Interval(*events_gt)

        for pred, matched in zip(events_pred, matched_events_pred):
            if not matched and (pred & events_gt).empty:
                false_positives += 1

        divider = true_positives + false_positives
        if divider == 0:
            precision = 0.0
        else:
            precision = true_positives / divider

        divider = true_positives + redundant_detections
        if divider == 0:
            precision_one_detection = 0.0
        else:
            precision_one_detection = true_positives / divider

        # Correction from (Sehili et al., 2023) http://arxiv.org/abs/2308.13068
        if precision > 0:
            nominal_interval = P.closed(*self.full_range) - events_gt
            false_positives_interval = nominal_interval & events_pred

            nominal_seconds = 0
            for interval in nominal_interval:
                nominal_seconds += (interval.upper - interval.lower).value / NANOSECONDS_IN_SECOND
            false_positive_seconds = 0
            for interval in false_positives_interval:
                false_positive_seconds += (interval.upper - interval.lower).value / NANOSECONDS_IN_SECOND
            tnr = (1 - false_positive_seconds / nominal_seconds)
            precision *= tnr

        divider = true_positives + false_negatives
        if divider == 0:
            recall = 0.0
        else:
            recall = true_positives / divider

        result_dict = {"alarming_precision": precision_one_detection, "EW_precision": precision, "EW_recall": recall}

        for b in self._betas:
            divider = b ** 2 * precision + recall
            if divider == 0:
                result_dict[f"EW_F_{b:.2f}"] = 0
            else:
                result_dict[f"EW_F_{b:.2f}"] = ((1 + b ** 2) * precision * recall) / divider

        return result_dict


class ChannelAwareFScore:
    """Computes channel-aware and subsystem-aware F-scores used in the ESA Anomaly Detection Benchmark.

    Parameters
    ----------
    beta : float
        beta determines the weight of recall in the combined F-beta-scores.
        beta < 1 lends more weight to precision, while beta > 1 favors recall.
    select_labels : dict
        Optional dictionary of event categories, classes or types to include in the calculation.
        Dictionary should contain column names and values from anomaly_types.csv as keys and values.
        If None, all events are included.
    full_range : tuple of datetimes
        Optional tuple of (start time, end time) of the original data.
        If None, it is automatically inferred from the data.
    name : str
        Optional custom name for the metric.
    """
    def __init__(self,
                 beta: float = 0.5,
                 select_labels: Optional[dict] = None,
                 full_range: Optional[tuple] = None,
                 name: Optional[str] = None) -> None:
        self._beta = beta
        self.full_range = full_range

        if select_labels is None or len(select_labels) == 0:
            self.selected_labels = dict()
            filter_string = "ALL"
        else:
            select_labels = {col: np.atleast_1d(val) for col, val in select_labels.items()}
            self.selected_labels = select_labels
            filter_string = "_".join(["_".join(val) for val in select_labels.values()])
        self._name = f"PC_{filter_string}" if name is None else name

    def get_pr_re_f_score(self, true_positives, false_positives, false_negatives):
        divider = true_positives + false_positives
        if divider == 0:
            precision = 0.0
        else:
            precision = true_positives / divider

        divider = true_positives + false_negatives
        if divider == 0:
            recall = 0.0
        else:
            recall = true_positives / divider

        divider = (self._beta ** 2) * precision + recall
        if divider == 0:
            f_score = 0.0
        else:
            f_score = ((1 + self._beta ** 2) * precision * recall) / divider

        return precision, recall, f_score

    def score(self, y_true: pd.DataFrame, y_pred: dict, subsystems_mapping: dict = None) -> Dict[str, float]:
        """
        Calculate scores.
        :param y_true: DataFrame representing labels.csv from ESA-ADB
        :param y_pred: dict of {channel_name: list of pairs (timestamp, is_anomaly)}, where is_anomaly is binary, 0 - nominal, 1 - anomaly
        :param subsystems_mapping: dict of {subsystem_name: list of channel_names}
        :return: dictionary of calculated scores
        """
        all_channels = list(y_pred.keys())

        for c, preds in y_pred.items():
            y_pred[c] = np.asarray(preds)

        min_y_pred_timestamp = min([preds[..., 0].min() for preds in y_pred.values()])
        max_y_pred_timestamp = max([preds[..., 0].max() for preds in y_pred.values()])
        if self.full_range is None:  # automatic full range
            self.full_range = (min(y_true["StartTime"].min(), min_y_pred_timestamp), max(y_true["EndTime"].max(), max_y_pred_timestamp))
        else:
            assert self.full_range[0] <= y_true["StartTime"].min()
            assert self.full_range[1] >= y_true["EndTime"].max()
            assert self.full_range[0] <= min_y_pred_timestamp
            assert self.full_range[1] >= max_y_pred_timestamp
        for c, preds in y_pred.items():
            if y_pred[c][0, 0] > self.full_range[0]:
                y_pred[c] = np.array([np.array([self.full_range[0], y_pred[c][0, 1]]), *y_pred[c]])
            if y_pred[c][-1, 0] < self.full_range[1]:
                y_pred[c] = np.array([*y_pred[c], np.array([self.full_range[1], y_pred[c][-1, 1]])])

        events_pred_per_channel = dict()
        for channel_name, channel_pred in y_pred.items():
            events_pred_per_channel[channel_name] = convert_time_series_to_events(np.asarray(channel_pred))

        filtered_y_true = y_true.copy()
        for col, val in self.selected_labels.items():
            filtered_y_true = filtered_y_true[filtered_y_true[col].isin(val)]

        # fix for point anomalies
        point_anomalies = (filtered_y_true["StartTime"] == filtered_y_true["EndTime"])
        filtered_y_true.loc[point_anomalies, "EndTime"] = filtered_y_true.loc[point_anomalies, "StartTime"] + pd.Timedelta(milliseconds=1)

        unique_ids = filtered_y_true["ID"].unique()
        global_precisions = []
        global_recalls = []
        global_f_scores = []
        global_subsystem_precisions = []
        global_subsystem_recalls = []
        global_subsystem_f_scores = []

        aid_channels_intervals = dict()
        for aid in unique_ids:
            gt = filtered_y_true[filtered_y_true["ID"] == aid]

            channels_intervals = dict()
            for c in all_channels:
                c_gt = gt[gt["Channel"] == c]
                c_gt_intervals = []
                for _, row in c_gt[["StartTime", "EndTime"]].iterrows():
                    c_gt_intervals.append(P.closed(*row))
                channels_intervals[c] = P.Interval(*c_gt_intervals)
            aid_channels_intervals[aid] = channels_intervals


        for aid in unique_ids:
            channels_intervals = aid_channels_intervals[aid]

            full_interval = []
            for interval in channels_intervals.values():
                full_interval.append(interval)
            full_interval = P.Interval(*full_interval)

            true_positives = 0
            false_positives = 0
            false_negatives = 0
            for i, c in enumerate(all_channels):
                is_channel_affected = not channels_intervals[c].empty
                detection_interval = full_interval & events_pred_per_channel[c]
                is_channel_detected = not detection_interval.empty
                if is_channel_affected and is_channel_detected:
                    true_positives += 1
                elif is_channel_affected and not is_channel_detected:
                    false_negatives += 1
                elif not is_channel_affected and is_channel_detected:
                    # Remove any false detections that overlap with true positives for other anomalies
                    for id, a_intervals in aid_channels_intervals.items():
                        if aid == id:
                            continue
                        if a_intervals[c].empty:
                            continue
                        if not (detection_interval & a_intervals[c]).empty:
                            break
                    else:
                        false_positives += 1

            precision, recall, f_score = self.get_pr_re_f_score(true_positives, false_positives, false_negatives)

            global_precisions.append(precision)
            global_recalls.append(recall)
            global_f_scores.append(f_score)

            # Subsystem level
            if subsystems_mapping is not None:

                true_positives = 0
                false_positives = 0
                false_negatives = 0
                for sid, subsystem_channel_names in subsystems_mapping.items():
                    subsystem_channel_names = [c for c in subsystem_channel_names if c in all_channels]
                    if len(subsystem_channel_names) == 0:
                        continue

                    subsystem_interval = []
                    for channel_name in subsystem_channel_names:
                        subsystem_interval.append(channels_intervals[channel_name])
                    subsystem_interval = P.Interval(*subsystem_interval)

                    is_subsystem_affected = not subsystem_interval.empty
                    detected_intervals = {c: full_interval & events_pred_per_channel[c] for c in subsystem_channel_names}
                    is_subsystem_detected = np.any([not d_i.empty for d_i in detected_intervals.values()])

                    if is_subsystem_affected and is_subsystem_detected:
                        true_positives += 1
                    elif is_subsystem_affected and not is_subsystem_detected:
                        false_negatives += 1
                    elif not is_subsystem_affected and is_subsystem_detected:
                        # Remove any false detections that overlap with true positives for other anomalies
                        for id, a_intervals in aid_channels_intervals.items():
                            if aid == id:
                                continue
                            for d_c, d_interval in detected_intervals.items():
                                if a_intervals[d_c].empty:
                                    continue
                                if not (d_interval & a_intervals[d_c]).empty:
                                    detected_intervals[d_c] = P.empty()

                        # And check again after removal
                        is_subsystem_detected = np.any([not d_i.empty for d_i in detected_intervals.values()])
                        if is_subsystem_detected:
                            false_positives += 1

                precision, recall, f_score = self.get_pr_re_f_score(true_positives, false_positives, false_negatives)

                global_subsystem_precisions.append(precision)
                global_subsystem_recalls.append(recall)
                global_subsystem_f_scores.append(f_score)

        print(global_f_scores)
        print(global_subsystem_f_scores)

        result_dict = {"channel_precision": np.mean(global_precisions),
                       "channel_recall": np.mean(global_recalls),
                       f"channel_F{self._beta:.2f}": np.mean(global_f_scores)}

        if subsystems_mapping is not None:
            result_dict.update({"subsystem_precision": np.mean(global_subsystem_precisions),
                                "subsystem_recall": np.mean(global_subsystem_recalls),
                                f"subsystem_F{self._beta:.2f}": np.mean(global_subsystem_f_scores)})

        return result_dict


    def supports_continuous_scorings(self) -> bool:
        return False

    @property
    def name(self) -> str:
        return self._name
