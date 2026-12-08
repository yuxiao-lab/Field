"""Convert raw spatial-distribution discrepancy to its fixed-scale SDDS score."""
import math


def exponential_sdd_skill(wasserstein_error, tau):
    error, scale = float(wasserstein_error), float(tau)
    if not math.isfinite(error) or error < 0:
        raise ValueError('SDD error must be finite and nonnegative')
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('tau must be finite and positive')
    return 2.0 ** (-error / scale)
