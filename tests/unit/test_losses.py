import pytest

from ragas.losses import MSELoss


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize(
    ("predicted", "actual"),
    [
        ([0.0], [0.0, 100.0]),
        ([0.0, 100.0], [0.0]),
        ([], [1.0]),
        ([1.0], []),
    ],
)
def test_mse_loss_raises_on_mismatched_lengths(reduction, predicted, actual):
    loss = MSELoss()
    loss.reduction = reduction
    with pytest.raises(ValueError, match="same length"):
        loss(predicted, actual)


def test_mse_loss_equal_lengths():
    loss = MSELoss()
    assert loss([0.0, 0.0], [0.0, 100.0]) == 5000.0

    loss.reduction = "sum"
    assert loss([0.0, 0.0], [0.0, 100.0]) == 10000.0
