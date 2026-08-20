"""
Surrogate models.

Two models are trained, corresponding to two design philosophies:

  NominalSurrogate  (the published literature)
      design -> nominal log10 f. Learns the function that a FEM parameter
      sweep of perfect geometry would teach it. Fast and accurate at what it
      does; the problem is what it does not represent.

  VariationSurrogate  (ours)
      design -> [log10 mean f, log10 spread, logit yield] over the fabricated
      population. Replaces a 64-sample Monte Carlo with one forward pass.

The architecture is deliberately small and standard -- a 3-layer MLP from
scikit-learn. The contribution here is the target formulation, not
architecture tuning, and using an off-the-shelf model makes that explicit
and keeps the repo free of a deep-learning dependency.

A gradient-boosting model is included as a second, structurally different
baseline so the reported numbers are not an artefact of one model family.
"""

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HIDDEN = (128, 128, 128)
MAX_ITER = 400
SEED = 0


def _mlp(seed=SEED):
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=HIDDEN,
            activation="relu",
            solver="adam",
            learning_rate_init=1e-3,
            max_iter=MAX_ITER,
            early_stopping=True,
            n_iter_no_change=20,
            validation_fraction=0.1,
            random_state=seed,
        ),
    )


class NominalSurrogate:
    """Literature-style surrogate: nominal geometry in, nominal log f out."""

    name = "L1 nominal surrogate (literature)"

    def __init__(self, seed=SEED):
        self.model = _mlp(seed)

    def fit(self, X, log_f_nominal):
        self.model.fit(X, log_f_nominal)
        return self

    def predict(self, X):
        return self.model.predict(X)


class VariationSurrogate:
    """Ours: nominal geometry in, fabricated-population statistics out.

    Targets, in order:
        0  RESIDUAL log10 shift, log10(mean fabricated f) - log10(nominal f)
        1  log10 of the base-10 log spread
        2  logit yield

    Target 0 being a residual against the closed-form physics prior is what
    keeps this well conditioned; see dataset.surrogate_targets.

    Targets are standardised internally. MLPRegressor scales inputs via the
    pipeline but not outputs, and with three targets of very different scale
    an unscaled fit silently optimises whichever one dominates the loss.
    """

    name = "L3 variation-aware surrogate (ours)"

    def __init__(self, seed=SEED):
        self.model = _mlp(seed)
        self.y_mean = None
        self.y_std = None

    def fit(self, X, Y):
        self.y_mean = Y.mean(axis=0)
        self.y_std = np.where(Y.std(axis=0) < 1e-12, 1.0, Y.std(axis=0))
        self.model.fit(X, (Y - self.y_mean) / self.y_std)
        return self

    def predict(self, X):
        return self.model.predict(X) * self.y_std + self.y_mean

    def predict_yield(self, X):
        z = np.clip(self.predict(X)[:, 2], -40, 40)
        return 1.0 / (1.0 + np.exp(-z))

    def predict_log_mean_f(self, X, prior):
        """Absolute log10 fabricated mean = physics prior + learned residual."""
        return prior + self.predict(X)[:, 0]

    def predict_spread(self, X):
        """Relative (fractional) spread of the fabricated population."""
        return 10.0 ** self.predict(X)[:, 1] * np.log(10.0)


class GBSurrogate:
    """Gradient-boosted trees, one regressor per target. Structural control."""

    name = "L3 variation-aware surrogate (gradient boosting)"

    def __init__(self, seed=SEED):
        self.seed = seed
        self.models = []

    def fit(self, X, Y):
        self.models = []
        for k in range(Y.shape[1]):
            m = HistGradientBoostingRegressor(
                max_iter=400, learning_rate=0.08, random_state=self.seed
            )
            m.fit(X, Y[:, k])
            self.models.append(m)
        return self

    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.models])


def split(n, seed=SEED, fracs=(0.6, 0.2, 0.2)):
    """Train / calibration / test index split.

    The calibration split exists solely for split conformal prediction and is
    never seen during fitting -- that disjointness is what makes the coverage
    guarantee valid.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tr = int(fracs[0] * n)
    n_ca = int(fracs[1] * n)
    return idx[:n_tr], idx[n_tr:n_tr + n_ca], idx[n_tr + n_ca:]


def relative_error(pred_log, true_log):
    """Relative error in the linear domain from base-10 log predictions."""
    return 10.0 ** (pred_log - true_log) - 1.0


def report_metrics(name, pred, true, unit=""):
    err = pred - true
    print(f"  {name:<44s} MAE {np.mean(np.abs(err)):9.4f}{unit}   "
          f"RMSE {np.sqrt(np.mean(err**2)):9.4f}{unit}")
    return err
