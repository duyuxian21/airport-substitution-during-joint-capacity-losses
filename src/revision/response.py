"""Evaluate counterfactual airport interventions with the same recovery model."""
import numpy as np
import pandas as pd
from risk import eval_matrix


class Response:
    def __init__(self, states, base):
        self.states = states
        self.base = base
        self.cache = {}

    def evaluate(self, groups, fraction):
        values = self.states.to_numpy()
        output = np.tile(self.base, (len(groups), 1))
        needed = {}
        locations = []
        for row, group in enumerate(groups):
            chosen = np.array(sorted(group), int)
            for day in np.flatnonzero((values[:, chosen] > 0).any(axis=1)):
                active = tuple(chosen[values[day, chosen] > 0])
                key = (fraction, day, active)
                locations.append((row, day, key))
                if key not in self.cache and key not in needed:
                    scenario = values[day].copy()
                    scenario[list(active)] *= 1 - fraction
                    needed[key] = scenario
        if needed:
            rows = pd.DataFrame(list(needed.values()), columns=self.states.columns)
            footprints = [tuple(self.states.columns[values[day] > 0]) for _, day, _ in needed]
            self.cache.update(zip(needed, eval_matrix(rows, footprints=footprints)))
        for row, day, key in locations:
            output[row, day] = self.cache[key]
        assert np.all(output <= self.base[None, :] + 1e-7)
        return output
