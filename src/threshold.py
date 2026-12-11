"""Pick the alert threshold by money, not by a default of 0.5."""
import numpy as np


def cost_at(y, p, t, amount, review_cost=5.0, fraud_loss_share=1.0):
    """Total cost of flagging every transaction with score >= t.

    - each flag costs `review_cost` (an analyst checks it)
    - each missed fraud costs its amount times `fraud_loss_share`
    """
    y, p, amount = map(np.asarray, (y, p, amount))
    flag = p >= t
    missed = (~flag) & (y == 1)
    return float(flag.sum() * review_cost + (amount[missed] * fraud_loss_share).sum())


def best_threshold(y, p, amount, review_cost=5.0, grid=None):
    grid = np.linspace(0.01, 0.99, 99) if grid is None else grid
    costs = np.array([cost_at(y, p, t, amount, review_cost) for t in grid])
    i = int(costs.argmin())
    return float(grid[i]), float(costs[i]), grid, costs
