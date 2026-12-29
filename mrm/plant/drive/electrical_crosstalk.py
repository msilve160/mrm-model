# Electrical coupling between the drives of one bank of rings.
# Heater return current lifts the ground that the junctions share, which lowers their reverse bias.
# Each ring's data edges also reach the junctions of its neighbours and close their data levels.
from __future__ import annotations

from numpy.typing import NDArray
from numba import njit
import numpy as np


# fall in reverse bias when every heater of a bank returns its current through the ground of the junctions.
# the common resistance R_g carries the sum of the heater currents, so V_drop = R_g sum(I_H).
# axes - N = rings.
@njit(cache=True, _nrt=False)
def physics_shared_ground_voltage_drop(
    heater_current_a: NDArray[np.float64],  # heater_current_a = I_H (A) - heater current of each ring - type float64 ndarray, shape (N,)
    ground_resistance_ohm: float,  # ground_resistance_ohm = R_g (ohm) - resistance shared by the heater and junction returns - type float scalar
) -> (
    float  # return = V_drop (V) - bias lost by every junction of the bank - type float scalar
):
    total_current_a = 0.0
    # every heater returns through the same resistance.
    for n in range(heater_current_a.shape[0]):
        # add this ring's return current in amperes.
        total_current_a += heater_current_a[n]
    # ohm's law turns the summed current into the voltage lost across the shared ground.
    return ground_resistance_ohm * total_current_a


# move both data levels of each ring inward by the largest disturbance its neighbours can cause.
# a neighbour with swing V_pp moves this junction by up to c V_pp / 2 in either direction.
# its data are independent and average to zero, so the bias stays and only the worst-case swing shrinks.
# rings are neighbours when their physical indices differ by one, and an idle driver couples nothing.
# axes - N = rings.
@njit(cache=True, _nrt=False)
def physics_close_levels_by_neighbour_drive(
    swing_v: NDArray[np.float64],  # swing_v = V_pp (V) - swing of each driver before crosstalk - type float64 ndarray, shape (N,)
    driver_enable: NDArray[np.float64],  # driver_enable = e (1) - one where the driver sends data and zero where it is off - type float64 ndarray, shape (N,)
    coupling_fraction: float,  # coupling_fraction = c (1) - neighbour voltage over drive voltage - type float scalar
    level_zero_bias_v: NDArray[np.float64],  # level_zero_bias_v = V_0 (V) - reverse bias at data level zero, raised in place - type float64 ndarray, shape (N,)
    level_one_bias_v: NDArray[np.float64],  # level_one_bias_v = V_1 (V) - reverse bias at data level one, lowered in place - type float64 ndarray, shape (N,)
) -> (
    None  # return = None - updates both data levels in place - type None
):
    ring_count = swing_v.shape[0]
    # each ring loses swing to the rings beside it.
    for n in range(ring_count):
        neighbour_swing_v = 0.0
        # the first ring of the row has no neighbour before it.
        if n > 0:
            # an enabled driver contributes its peak-to-peak swing in volts.
            neighbour_swing_v += driver_enable[n - 1] * swing_v[n - 1]
        # the last ring has no neighbour after it.
        if n < ring_count - 1:
            # the ring on the other side couples in the same way.
            neighbour_swing_v += driver_enable[n + 1] * swing_v[n + 1]
        # half of the peak-to-peak disturbance acts on each level, and a closed eye cannot invert.
        closure_v = min(0.5 * coupling_fraction * neighbour_swing_v, 0.5 * swing_v[n])
        # level zero rises toward the middle of the eye.
        level_zero_bias_v[n] += closure_v
        # level one falls by the same voltage, which keeps the mean bias.
        level_one_bias_v[n] -= closure_v
