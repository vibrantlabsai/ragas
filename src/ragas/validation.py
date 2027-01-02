from __future__ import annotations

import logging
import typing as t

from datasets import Dataset

from ragas.dataset_schema import EvaluationDataset, MultiTurnSample, SingleTurnSample
from ragas.metrics.base import Metric, MetricType, MultiTurnMetric, SingleTurnMetric

logger = logging.getLogger(__name__)


def remap_column_names(dataset: Dataset, column_map: dict[str, str]) -> Dataset:
    """
    Remap the column names in case dataset uses different column names
    """

    inverse_column_map = {v: k for k, v in column_map.items()}
    return dataset.rename_columns(inverse_column_map)


def get_supported_metric_type(ds: EvaluationDataset):
    """
    get the supported metric type for the given dataset
    """

    sample_type = ds.get_sample_type()
    if sample_type == SingleTurnSample:
        return MetricType.SINGLE_TURN.name
    elif sample_type == MultiTurnSample:
        return MetricType.MULTI_TURN.name
    else:
        raise ValueError(f"Unsupported sample type {sample_type}")


def validate_required_columns(ds: EvaluationDataset, metrics: t.Sequence[Metric]):
    metric_type = get_supported_metric_type(ds)
    for m in metrics:
        required_columns = set(m.required_columns.get(metric_type, []))
        available_columns = set(ds.features())
        if not required_columns.issubset(available_columns):
            raise ValueError(
                f"The metric [{m.name}] that is used requires the following "
                f"additional columns {list(required_columns - available_columns)} "
                f"to be present in the dataset."
            )


def get_metric_result_key(metric: Metric) -> str:
    """Return the key used to store a metric's score in EvaluationResult."""
    mode = getattr(metric, "mode", None)
    if isinstance(mode, str):
        return f"{metric.name}(mode={mode})"
    return metric.name


def validate_unique_metric_names(metrics: t.Sequence[Metric]) -> None:
    """Raise ValueError if two metrics resolve to the same result key."""
    seen: set[str] = set()
    duplicates: list[str] = []
    for m in metrics:
        key = get_metric_result_key(m)
        if key in seen and key not in duplicates:
            duplicates.append(key)
        seen.add(key)
    if duplicates:
        dup_list = ", ".join(repr(k) for k in duplicates)
        raise ValueError(
            f"Duplicate metric names found: {dup_list}. "
            "Each metric must have a unique name so scores do not overwrite each other."
        )


def validate_supported_metrics(ds: EvaluationDataset, metrics: t.Sequence[Metric]):
    data_type = ds.get_sample_type()
    for m in metrics:
        if data_type == SingleTurnSample:
            flag = isinstance(m, SingleTurnMetric)
        elif data_type == MultiTurnSample:
            flag = isinstance(m, MultiTurnMetric)
        else:
            raise ValueError(f"Unsupported sample type {data_type}")

        if not flag:
            raise ValueError(
                f"The metric '{m.name}' does not support the sample type {data_type}."
            )
