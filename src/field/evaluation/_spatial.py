"""Experimental spatial similarities without floor/ceiling calibration."""
import math


def tsr_radius_ratio(raw_absolute_log_radius_ratio):
    value = float(raw_absolute_log_radius_ratio)
    if not math.isfinite(value) or value < 0:
        raise ValueError('Absolute log radius ratio must be finite and nonnegative')
    return math.exp(-value)
