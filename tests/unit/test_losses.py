import pytest

from ragas.losses import BinaryMetricLoss, MSELoss


def test_mse_loss_mean_and_sum():
    loss = MSELoss()
    assert loss([0.0, 0.0], [0.0, 100.0]) == 5000.0

    sum_loss = MSELoss()
    sum_loss.reduction = "sum"
    assert sum_loss([0.0, 0.0], [0.0, 100.0]) == 10000.0


def test_mse_loss_raises_on_unequal_lengths():
    loss = MSELoss()
    with pytest.raises(ValueError, match="same length"):
        loss([0.0], [0.0, 100.0])
    with pytest.raises(ValueError, match="same length"):
        loss([0.0, 100.0], [0.0])


def test_binary_metric_loss_raises_on_unequal_lengths():
    loss = BinaryMetricLoss()
    with pytest.raises(ValueError, match="same length"):
        loss([1], [1, 0])
