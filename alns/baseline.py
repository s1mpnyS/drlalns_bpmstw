"""Reusable ALNS roulette-wheel baseline for training validation and testing."""

from __future__ import annotations

import random

from alns.acceptance import SimulatedAnnealingAcceptance
from alns.greedy_init import GreedyInitializer
from alns.roulette import RouletteWheelSelector
from data.instance import Instance


def run_alns_rw(instance: Instance, iterations: int, seed: int) -> float:
    """Run adaptive roulette-wheel ALNS and return its best makespan."""
    rng = random.Random(seed)
    current = GreedyInitializer(instance).solve()
    best = current.clone()
    acceptance = SimulatedAnnealingAcceptance.calibrated(current.makespan, iterations, rng=rng)
    selector = RouletteWheelSelector(rng=rng)

    for _ in range(iterations):
        action, pair = selector.select()
        candidate = pair.repair(pair.destroy(current, pair.destroy_fraction))
        reward = (current.makespan - candidate.makespan) / max(current.makespan, 1e-9)
        if candidate.is_feasible and acceptance.accept(current, candidate):
            current = candidate
        if candidate.is_feasible and candidate.makespan < best.makespan:
            best = candidate.clone()
            selector.update(action, 1.0 + max(reward, 0.0))
        else:
            selector.update(action, max(reward, 0.0))

    return best.makespan
