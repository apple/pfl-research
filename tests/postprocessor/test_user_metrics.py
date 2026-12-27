import csv
from unittest.mock import Mock, patch

import pytest

from pfl.common_types import Population
from pfl.context import UserContext
from pfl.metrics import Metrics, Weighted
from pfl.postprocessor.metrics import PerUserMetricsToDisk


def test_per_user_metrics(tmp_path):
    for rank in (0, 1):
        with patch('pfl.postprocessor.metrics.get_ops') as ops:
            ops.return_value.distributed.global_rank = rank
            processor = PerUserMetricsToDisk(tmp_path)
            for step in (2, 5):
                user = UserContext(num_datapoints=3,
                                   seed=None,
                                   user_id=f'user,{rank}',
                                   metrics=Metrics([('loss', Weighted(6, 3))]))
                assert len(
                    processor.postprocess_one_user_metrics(
                        user_context=user)) == 0
                context = Mock(current_central_iteration=step,
                               population=Population.TRAIN)
                assert len(
                    processor.postprocess_server_metrics(
                        central_context=context,
                        aggregate_metrics=Metrics())) == 0
                processor.postprocess_server_metrics(
                    central_context=context, aggregate_metrics=Metrics())
    for rank in (0, 1):
        with (tmp_path / f'user_metrics_{rank}.csv').open(newline='') as f:
            assert list(csv.DictReader(f)) == [{
                'central_iteration': str(step),
                'population': Population.TRAIN.value,
                'user_id': f'user,{rank}',
                'metric': 'Loss',
                'value': '2.0'
            } for step in (2, 5)]


def test_per_user_metrics_requires_user_ids(tmp_path):
    processor = PerUserMetricsToDisk(tmp_path)
    with pytest.raises(ValueError, match='user_id'):
        processor.postprocess_one_user_metrics(
            user_context=UserContext(num_datapoints=1, seed=None))
