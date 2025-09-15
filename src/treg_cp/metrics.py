
import numpy as np

def interval_width(lower, upper) -> float:
    lower = np.asarray(lower); upper = np.asarray(upper)
    return float(np.mean(upper - lower))
