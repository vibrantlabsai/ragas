import pytest

from ragas.losses import BinaryMetricLoss, MSELoss


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize(
    "predicted, actual",
    [
        ([0.0], [0.0, 100.0]),
        ([0.0, 100.0], [0.0]),
        ([], [1.0]),
        ([1.0], []),
    ],
)
def test_mse_loss_raises_on_unequal_lengths(reduction, predicted, actual):
    loss = MSELoss()
    loss.reduction = reduction
    with pytest.raises(ValueError, match="same length"):
        loss(predicted, actual)


def test_mse_loss_mean_and_sum_equal_lengths():
    loss = MSELoss()
    assert loss([0.0, 0.0], [0.0, 100.0]) == 5000.0
    assert loss([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0

    sum_loss = MSELoss()
    sum_loss.reduction = "sum"
    assert sum_loss([0.0, 0.0], [0.0, 100.0]) == 10000.0


def test_mse_loss_invalid_reduction():
    loss = MSELoss()
    loss.reduction = "invalid"  # type: ignore[assignment]
    with pytest.raises(ValueError, match="Invalid reduction method"):
        loss([0.0], [0.0])


def test_binary_metric_loss_raises_on_unequal_lengths():
    loss = BinaryMetricLoss()
    with pytest.raises(ValueError, match="same length"):
        loss([1], [1, 0])
