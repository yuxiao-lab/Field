"""Exploratory bounded ODS mappings, independent of floor/ceiling."""
import math


def _dice(value):
    value=float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('ODS Dice must be finite and between zero and one')
    return value


def power_ods_skill(dice, gamma):
    d, g=_dice(dice),float(gamma)
    if not math.isfinite(g) or g<=0:
        raise ValueError('gamma must be finite and positive')
    return d**g
