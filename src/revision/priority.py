"""Equal-cost priority rules for a common service and demand definition."""
import numpy as np
from audit import weights, risk


def rules(response, allocation, isolated, shuffled, indices):
    loss = response.base
    singletons = [[index] for index in indices]
    residual = response.evaluate(singletons, .5)
    restored = response.evaluate(singletons, 1.)
    reductions = loss - residual
    scores = {
        'Incidence': (response.states.values[:, indices] > 0).mean(axis=0),
        'Isolation': isolated[:, indices].mean(axis=0),
        'Restoration': (loss-restored).mean(axis=1) / loss.mean(),
        'Mean allocation': allocation[:, indices].mean(axis=0),
        'Shuffled allocation': shuffled[:, indices].mean(axis=0),
        'Tail allocation': weights(loss, .90) @ allocation[:, indices],
        'Mean relief': reductions.mean(axis=1),
        'Fixed dates': reductions @ weights(loss, .90),
        'Reselected dates': risk(loss, .90) - risk(residual, .90),
    }
    return {label: indices[np.argsort(-np.asarray(values), kind='stable')] for label, values in scores.items()}
