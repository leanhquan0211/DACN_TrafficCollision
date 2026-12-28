"""Match the frozen training cache clock without changing native media/event timestamps."""
import math


def frozen_feature_time(native_timestamp):
    value = float(native_timestamp)
    if not math.isfinite(value):
        raise ValueError('Nonfinite native timestamp')
    return round(value, 6)
