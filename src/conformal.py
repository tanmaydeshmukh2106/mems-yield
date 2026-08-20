"""
Split conformal prediction.

Roughly thirty lines of arithmetic that turn point predictions into intervals
with a finite-sample, distribution-free coverage guarantee. No assumption is
made about the model, the residual distribution, or the noise -- only that
calibration and test points are exchangeable.

The guarantee: for a target level 1 - alpha, the interval covers the true
value with probability at least 1 - alpha, for ANY model, at ANY sample size.

Deliberately implemented from scratch rather than pulled from MAPIE. It is
short enough that a reviewer can verify it in place, and it keeps the
dependency list to numpy -- a repo that survives a clean clone is worth more
than a repo that imports a nicer API.

Two variants are provided:

  ConformalInterval          constant-width intervals from the absolute
                             residual quantile.
  NormalisedConformalInterval intervals scaled by a per-point difficulty
                             estimate, so they widen where the model is
                             genuinely less certain instead of everywhere
                             equally. Same guarantee, more useful widths.
"""

import numpy as np


def _conformal_quantile(scores, alpha):
    """The finite-sample-corrected (1 - alpha) quantile of calibration scores.

    The ceil((n+1)(1-alpha))/n level -- not the plain empirical quantile -- is
    what makes the coverage guarantee hold exactly rather than asymptotically.
    """
    n = len(scores)
    level = np.ceil((n + 1) * (1.0 - alpha)) / n
    if level > 1.0:
        return np.inf          # too few calibration points for this alpha
    return np.quantile(scores, level, method="higher")


class ConformalInterval:
    """Constant-width split conformal intervals."""

    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.q = None

    def calibrate(self, pred_cal, true_cal):
        self.q = _conformal_quantile(np.abs(true_cal - pred_cal), self.alpha)
        return self

    def interval(self, pred):
        return pred - self.q, pred + self.q

    def width(self, pred=None):
        return 2.0 * self.q


class NormalisedConformalInterval:
    """Locally adaptive split conformal intervals.

    Scores are residuals divided by a predicted difficulty sigma_hat, so the
    interval half-width becomes q * sigma_hat(x): wider where the model is
    uncertain, tighter where it is confident. The coverage guarantee is
    unchanged.

    For this project sigma_hat comes for free -- the variation-aware surrogate
    already predicts the spread of the fabricated population, which is a
    natural difficulty proxy.
    """

    def __init__(self, alpha=0.1, floor=1e-6):
        self.alpha = alpha
        self.floor = floor
        self.q = None

    def calibrate(self, pred_cal, true_cal, sigma_cal):
        s = np.maximum(np.asarray(sigma_cal, float), self.floor)
        self.q = _conformal_quantile(np.abs(true_cal - pred_cal) / s, self.alpha)
        return self

    def interval(self, pred, sigma):
        s = np.maximum(np.asarray(sigma, float), self.floor)
        return pred - self.q * s, pred + self.q * s

    def width(self, sigma):
        s = np.maximum(np.asarray(sigma, float), self.floor)
        return 2.0 * self.q * s


def empirical_coverage(lo, hi, true):
    """Fraction of true values falling inside the intervals."""
    return float(np.mean((true >= lo) & (true <= hi)))


def coverage_table(pred_cal, true_cal, pred_test, true_test,
                   sigma_cal=None, sigma_test=None,
                   alphas=(0.20, 0.10, 0.05, 0.01)):
    """Target vs measured coverage across confidence levels.

    This table is the deliverable: it is what lets you claim the surrogate
    knows when it is wrong, rather than merely reporting a mean error.
    """
    rows = []
    for a in alphas:
        cp = ConformalInterval(a).calibrate(pred_cal, true_cal)
        lo, hi = cp.interval(pred_test)
        row = {
            "target": 1 - a,
            "cov_constant": empirical_coverage(lo, hi, true_test),
            "width_constant": float(np.mean(hi - lo)),
        }
        if sigma_cal is not None:
            ncp = NormalisedConformalInterval(a).calibrate(pred_cal, true_cal, sigma_cal)
            nlo, nhi = ncp.interval(pred_test, sigma_test)
            row["cov_normalised"] = empirical_coverage(nlo, nhi, true_test)
            row["width_normalised"] = float(np.mean(nhi - nlo))
        rows.append(row)
    return rows
