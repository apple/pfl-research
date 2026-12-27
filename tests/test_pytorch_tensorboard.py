from unittest.mock import Mock, patch

import pytest

from pfl.callback.tensorboard import PyTorchTensorBoardCallback
from pfl.metrics import Metrics, Weighted


def test_pytorch_tensorboard(tmp_path):
    torch = pytest.importorskip('torch')
    pytest.importorskip('tensorboard')
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    model = Mock(pytorch_model=torch.nn.Linear(2, 1))
    callback = PyTorchTensorBoardCallback(str(tmp_path), write_weights=2)
    callback.on_train_begin(model=model)
    for step in (1, 2):
        stop, metrics = callback.after_central_iteration(
            Metrics([('loss', Weighted(6, 2))]), model, central_iteration=step)
        assert not stop
        assert len(metrics) == 0
    callback.on_train_end(model=model)

    events = EventAccumulator(str(tmp_path)).Reload()
    assert [(e.step, e.value) for e in events.Scalars('Loss')] == [(1, 3.),
                                                                   (2, 3.)]
    assert [e.step for e in events.Histograms('weight')] == [2]
    assert [e.step for e in events.Histograms('bias')] == [2]


def test_pytorch_tensorboard_non_primary_worker(tmp_path):
    with patch('pfl.callback.tensorboard.get_ops') as ops:
        ops.return_value.distributed.global_rank = 1
        callback = PyTorchTensorBoardCallback(str(tmp_path))
        model = Mock()
        callback.on_train_begin(model=model)
        callback.after_central_iteration(Metrics(), model, central_iteration=0)
        callback.on_train_end(model=model)
    assert not list(tmp_path.iterdir())
