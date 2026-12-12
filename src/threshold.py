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


def stable_threshold(y, p, amount, review_cost=5.0, blocks=4):
    """Require a cost improvement in every chronological validation block.

    A candidate and its immediate grid neighbours must each beat a fixed 0.5
    policy by 5% in every block. Fall back to 0.5 if no stable region passes.
    """
    y, p, amount = map(np.asarray, (y, p, amount))
    _, _, grid, costs = best_threshold(y, p, amount, review_cost)
    default_index = int(np.argmin(np.abs(grid - 0.5)))
    if len(y) < blocks:
        return 0.5, float(costs[default_index]), grid, costs
    block_costs = np.array([
        [cost_at(y[i], p[i], t, amount[i], review_cost) for t in grid]
        for i in np.array_split(np.arange(len(y)), blocks)
    ])
    reference = block_costs[:, default_index, None]
    improves = (block_costs < reference) & (block_costs <= 0.95 * reference)
    candidates = np.flatnonzero((improves[:, :-2] & improves[:, 1:-1] & improves[:, 2:]).all(axis=0)) + 1
    chosen = int(candidates[costs[candidates].argmin()]) if candidates.size else default_index
    threshold = 0.5 if chosen == default_index else float(grid[chosen])
    return threshold, float(costs[chosen]), grid, costs
