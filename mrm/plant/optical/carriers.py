# Solve the free carriers that light creates inside each ring, and the optical and electrical response they cause.
from __future__ import annotations

import math

from numba import njit

from mrm.plant.optical.fields import solver_exact_ring_fields_and_energy
from mrm.plant.optical.layout import (
    Complex128Matrix,
    Float64Matrix,
    Float64Vector,
)
from mrm.plant.phase import (
    RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH,
    RING_PARAMETER_COLUMN_GROUP_INDEX,
    RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH,
    physics_write_ring_optical_inputs_for_data_level,
)
from mrm.units import C0, H_PLANCK, Q_E

# columns of the packed carrier parameters, one row per ring, SI units unless noted.
CARRIER_COLUMN_TWO_PHOTON_COEFFICIENT = 0   # beta_TPA, m/W
CARRIER_COLUMN_MODE_AREA = 1                # A_eff, m^2
CARRIER_COLUMN_SILICON_INDEX_WEIGHT = 2     # dn_eff/dn_Si of the ring mode, 1
CARRIER_COLUMN_RECOMBINATION_RATE = 3       # 1/tau_rec, 1/s
CARRIER_COLUMN_SWEEP_DISTANCE = 4           # d, m
CARRIER_COLUMN_LOW_FIELD_MOBILITY = 5       # mu, m^2/(V s)
CARRIER_COLUMN_SATURATION_VELOCITY = 6      # v_sat, m/s
CARRIER_COLUMN_LINEAR_GENERATION_LOSS = 7   # alpha_pg, 1/m
CARRIER_COLUMN_BUILT_IN_VOLTAGE = 8         # V_bi, V
CARRIER_COLUMN_JUNCTION_FILL_FRACTION = 9   # f, 1
CARRIER_COLUMN_FIT_START = 10               # eight plasma-dispersion coefficients (p, q, r, s, a, b, c, d), densities in 1/cm^3
CARRIER_COLUMN_COUNT = 18

# rows of the solved carrier state, one column per ring.
CARRIER_STATE_ROW_GENERATION = 0            # G, 1/(m^3 s)
CARRIER_STATE_ROW_TWO_PHOTON_LOSS = 1       # alpha_TPA, 1/m
CARRIER_STATE_ROW_MEAN_DENSITY = 2          # carrier pairs averaged over the circumference, 1/m^3
CARRIER_STATE_ROW_RESONANCE_SHIFT = 3       # carrier shift of the resonance (negative is blue), m
CARRIER_STATE_ROW_ADDED_LOSS = 4            # alpha_TPA + alpha_FCA, 1/m
CARRIER_STATE_ROW_PHOTOCURRENT = 5          # collected junction current, A
CARRIER_STATE_ROW_ELECTRICAL_HEAT = 6       # sum of junction current times reverse voltage, W
CARRIER_STATE_ROW_RESIDUAL = 7              # relative change left in G and alpha_TPA, 1
CARRIER_STATE_ROW_FAILED_SOLVES = 8         # solves since the last reset that ran out of passes, 1
CARRIER_STATE_ROW_JUNCTION_DENSITY = 9      # carrier pairs under the junction at the end of the interval, 1/m^3
CARRIER_STATE_ROW_PASSIVE_DENSITY = 10      # carrier pairs in the rest of the ring at the end of the interval, 1/m^3
CARRIER_STATE_ROW_COUNT = 11

# stop when another pass would change generation and two-photon loss by less than this fraction.
# a carrier shift of a few picometres is then settled to about 1e-9 pm.
CARRIER_SOLVE_TOLERANCE = 1e-9
CARRIER_SOLVE_MAX_PASSES = 400


# rate at which the junction field pulls carriers out of the waveguide.
# the field is (V + V_bi)/d and the drift speed saturates at high field.
# a junction biased forward past its built-in voltage has no field to collect with.
@njit(cache=True, _nrt=False)
def physics_carrier_sweep_out_rate(
    reverse_bias_v: float,  # reverse_bias_v = V (V) - junction reverse bias - type float scalar
    built_in_voltage_v: float,  # built_in_voltage_v = V_bi (V) - junction built-in voltage - type float scalar
    sweep_distance_m: float,  # sweep_distance_m = d (m) - distance a carrier drifts before it is collected - type float scalar
    mobility_m2_per_v_s: float,  # mobility_m2_per_v_s = mu (m^2/(V s)) - low-field drift mobility - type float scalar
    saturation_velocity_m_per_s: float,  # saturation_velocity_m_per_s = v_sat (m/s) - drift speed limit at high field - type float scalar
) -> (
    float  # return = 1/tau_sweep (1/s) - carrier collection rate - type float scalar
):
    # the junction field in V/m is the total potential drop over the sweep distance.
    field_v_per_m = (reverse_bias_v + built_in_voltage_v) / sweep_distance_m
    # without a collecting field every carrier has to recombine.
    if field_v_per_m <= 0.0:
        return 0.0
    # v_d = mu E / (1 + mu E / v_sat) joins the low-field and saturated limits.
    low_field_speed_m_per_s = mobility_m2_per_v_s * field_v_per_m
    # the saturated form below approaches v_sat at high field and mu E at low field.
    drift_speed_m_per_s = low_field_speed_m_per_s / (1.0 + low_field_speed_m_per_s / saturation_velocity_m_per_s)
    # the rate is one over the transit time d / v_d.
    return drift_speed_m_per_s / sweep_distance_m


# mode index change and mode power loss caused by equal densities of excess electrons and holes.
# axes - N = rings.
@njit(cache=True, _nrt=False)
def physics_excess_carrier_index_and_loss(
    density_per_m3: float,  # density_per_m3 = N (1/m^3) - excess electron density, equal to the hole density - type float scalar
    carrier_parameters: Float64Matrix,  # carrier_parameters = R_c (mixed units) - packed CARRIER_COLUMN_* values - type float64 ndarray, shape (N, CARRIER_COLUMN_COUNT)
    ring_index: int,  # ring_index = k (1) - physical ring index - type int scalar
) -> tuple[
    float,  # return[0] = dn_eff (1) - change of the mode effective index, zero or negative - type float scalar
    float,  # return[1] = alpha_FCA (1/m) - added mode power loss - type float scalar
]:
    # an empty waveguide has no carrier response, and the power laws need a positive density.
    if density_per_m3 <= 0.0:
        return (
            0.0,
            0.0,
        )
    # the published fit takes densities per cubic centimetre, and 1 m^3 is 1e6 cm^3.
    density_per_cm3 = density_per_m3 * 1e-6
    fit = CARRIER_COLUMN_FIT_START
    # dn = -(p N^q + r N^s) adds the electron and hole power laws.
    index_change = -(
        carrier_parameters[ring_index, fit] * density_per_cm3 ** carrier_parameters[ring_index, fit + 1]
        + carrier_parameters[ring_index, fit + 2] * density_per_cm3 ** carrier_parameters[ring_index, fit + 3]
    )
    # dalpha = a N^b + c N^d is in 1/cm, so multiply by 100 for 1/m.
    loss_per_m = 100.0 * (
        carrier_parameters[ring_index, fit + 4] * density_per_cm3 ** carrier_parameters[ring_index, fit + 5]
        + carrier_parameters[ring_index, fit + 6] * density_per_cm3 ** carrier_parameters[ring_index, fit + 7]
    )
    weight = carrier_parameters[ring_index, CARRIER_COLUMN_SILICON_INDEX_WEIGHT]
    # both material changes reach the mode through its sensitivity to the silicon index.
    return (
        weight * index_change,
        weight * loss_per_m,
    )


# pair density after an interval of constant generation and loss rate.
# dN/dt = G - r N has the exact solution N = N_0 exp(-r h) + (G / r)(1 - exp(-r h)).
# a long interval gives the settled density G / r, and a zero interval returns N_0.
@njit(cache=True, _nrt=False)
def physics_carrier_density_after_interval(
    start_density_per_m3: float,  # start_density_per_m3 = N_0 (1/m^3) - pair density at the start - type float scalar
    generation_per_m3_s: float,  # generation_per_m3_s = G (1/(m^3 s)) - pairs created per volume and time - type float scalar
    loss_rate_per_s: float,  # loss_rate_per_s = r (1/s) - total rate of recombination and collection, positive - type float scalar
    interval_s: float,  # interval_s = h (s) - elapsed time, infinite for the settled density - type float scalar
) -> (
    float  # return = N (1/m^3) - pair density at the end of the interval - type float scalar
):
    # -expm1(-r h) keeps its precision when the interval is far shorter than the lifetime.
    refilled_share = -math.expm1(-loss_rate_per_s * interval_s)
    # what is left of the starting carriers adds to the part of the settled density already built up.
    return start_density_per_m3 * (1.0 - refilled_share) + generation_per_m3_s / loss_rate_per_s * refilled_share


# carrier response of a whole ring at a given pair generation rate.
# the junction covers a fraction f of the circumference and sweeps its carriers out.
# carriers in the remaining 1 - f can only recombine.
# both parts see the same generation rate because the light circulates through them.
# axes - N = rings.
@njit(cache=True, _nrt=False)
def physics_ring_carrier_response(
    generation_per_m3_s: float,  # generation_per_m3_s = G (1/(m^3 s)) - pairs created per volume and time - type float scalar
    sweep_out_rate_per_s: float,  # sweep_out_rate_per_s = r_sw (1/s) - data-averaged collection rate in the junction - type float scalar
    carrier_parameters: Float64Matrix,  # carrier_parameters = R_c (mixed units) - packed CARRIER_COLUMN_* values - type float64 ndarray, shape (N, CARRIER_COLUMN_COUNT)
    ring_index: int,  # ring_index = k (1) - physical ring index - type int scalar
    junction_start_per_m3: float,  # junction_start_per_m3 = N_j0 (1/m^3) - pair density under the junction at the start of the interval - type float scalar
    passive_start_per_m3: float,  # passive_start_per_m3 = N_p0 (1/m^3) - pair density in the rest of the ring at the start of the interval - type float scalar
    interval_s: float,  # interval_s = h (s) - length of the interval, infinite for settled carriers - type float scalar
) -> tuple[
    float,  # return[0] = dn_eff (1) - circumference-averaged mode index change - type float scalar
    float,  # return[1] = alpha_FCA (1/m) - circumference-averaged added mode loss - type float scalar
    float,  # return[2] = N_junction (1/m^3) - pair density under the junction - type float scalar
    float,  # return[3] = N_passive (1/m^3) - pair density in the rest of the ring - type float scalar
]:
    recombination_rate_per_s = carrier_parameters[ring_index, CARRIER_COLUMN_RECOMBINATION_RATE]
    fill_fraction = carrier_parameters[ring_index, CARRIER_COLUMN_JUNCTION_FILL_FRACTION]
    # carriers under the junction leave by recombination and by collection.
    junction_density_per_m3 = physics_carrier_density_after_interval(
        junction_start_per_m3, generation_per_m3_s, recombination_rate_per_s + sweep_out_rate_per_s, interval_s
    )
    # the same balance without collection gives the density outside the junction.
    passive_density_per_m3 = physics_carrier_density_after_interval(
        passive_start_per_m3, generation_per_m3_s, recombination_rate_per_s, interval_s
    )
    junction_index, junction_loss = physics_excess_carrier_index_and_loss(
        junction_density_per_m3, carrier_parameters, ring_index
    )
    passive_index, passive_loss = physics_excess_carrier_index_and_loss(
        passive_density_per_m3, carrier_parameters, ring_index
    )
    # round-trip phase and loss add along the path, so weight each part by its share of the circumference.
    return (
        fill_fraction * junction_index + (1.0 - fill_fraction) * passive_index,
        fill_fraction * junction_loss + (1.0 - fill_fraction) * passive_loss,
        junction_density_per_m3,
        passive_density_per_m3,
    )


# pair generation rate and two-photon loss for the circulating power in one ring.
# S sums the power of every beam, and M = 2 S^2 - sum(P^2) counts each beam's own and cross absorption.
# a pair of different beams absorbs twice as strongly as one beam with itself, which gives the factor 2.
# axes - N = rings.
@njit(cache=True, _nrt=False)
def physics_pair_generation_and_two_photon_loss(
    total_power_w: float,  # total_power_w = S (W) - data-averaged circulating power summed over beams - type float scalar
    two_photon_power_w2: float,  # two_photon_power_w2 = M (W^2) - data-averaged 2 S^2 - sum(P^2) - type float scalar
    wavelength_m: float,  # wavelength_m = lambda (m) - vacuum wavelength that sets the photon energy - type float scalar
    carrier_parameters: Float64Matrix,  # carrier_parameters = R_c (mixed units) - packed CARRIER_COLUMN_* values - type float64 ndarray, shape (N, CARRIER_COLUMN_COUNT)
    ring_index: int,  # ring_index = k (1) - physical ring index - type int scalar
) -> tuple[
    float,  # return[0] = G (1/(m^3 s)) - pairs created per volume and time - type float scalar
    float,  # return[1] = alpha_TPA (1/m) - two-photon mode power loss - type float scalar
]:
    # a dark ring creates no carriers, and the loss below divides by the circulating power.
    if total_power_w <= 0.0:
        return (
            0.0,
            0.0,
        )
    area_m2 = carrier_parameters[ring_index, CARRIER_COLUMN_MODE_AREA]
    photon_energy_j = H_PLANCK * C0 / wavelength_m  # h c / lambda, J
    # beta M / A is the two-photon power absorbed per unit length, W/m.
    two_photon_w_per_m = (
        carrier_parameters[ring_index, CARRIER_COLUMN_TWO_PHOTON_COEFFICIENT] * two_photon_power_w2 / area_m2
    )
    # alpha_pg S is the part of the existing linear absorption that frees a carrier pair, W/m.
    linear_w_per_m = carrier_parameters[ring_index, CARRIER_COLUMN_LINEAR_GENERATION_LOSS] * total_power_w
    # a two-photon pair costs two photons, a defect-assisted pair costs one, and the area turns length into volume.
    generation_per_m3_s = (0.5 * two_photon_w_per_m + linear_w_per_m) / (photon_energy_j * area_m2)
    # the loss coefficient that removes the same two-photon power from the circulating light is its share of S.
    return (
        generation_per_m3_s,
        two_photon_w_per_m / total_power_w,
    )


# circulating power of one ring at one data level, in the two sums that the generation rate needs.
# axes - N = rings, L = laser lines.
@njit(cache=True, _nrt=False)
def physics_circulating_power_sums(
    ring_index: int,  # ring_index = k (1) - physical ring index - type int scalar
    input_power_w: Float64Matrix,  # input_power_w = P_in (W) - line power arriving at each ring - type float64 ndarray, shape (N, L)
    laser_wavelengths_m: Float64Vector,  # laser_wavelengths_m = lambda_L (m) - vacuum laser wavelengths - type float64 ndarray, shape (L,)
    phase_rad: Float64Matrix,  # phase_rad = phi (rad) - round-trip phase at this level - type float64 ndarray, shape (N, L)
    coupler_phase_rad: Float64Matrix,  # coupler_phase_rad = psi (rad) - coupler phase - type float64 ndarray, shape (N, L)
    field_transmission: Float64Matrix,  # field_transmission = a (1) - retained round-trip field amplitude - type float64 ndarray, shape (N, L)
    through_coupling: Float64Matrix,  # through_coupling = K_th^2 (1) - through-coupler power fraction - type float64 ndarray, shape (N, L)
    drop_coupling: Float64Matrix,  # drop_coupling = K_dr^2 (1) - drop-coupler power fraction - type float64 ndarray, shape (N, L)
    round_trip_delay_s: Float64Matrix,  # round_trip_delay_s = T_rt (s) - round-trip group delay - type float64 ndarray, shape (N, L)
    backscatter: Complex128Matrix,  # backscatter = r_b (1) - round-trip backscatter by ring and order - type complex128 ndarray, shape (N, orders)
) -> tuple[
    float,  # return[0] = S (W) - circulating power summed over lines and directions - type float scalar
    float,  # return[1] = M (W^2) - 2 S^2 minus the sum of squared beam powers - type float scalar
    float,  # return[2] = sum(P lambda) (W m) - power-weighted wavelength sum - type float scalar
]:
    total_power_w = 0.0
    squared_sum_w2 = 0.0
    wavelength_sum_w_m = 0.0
    # each laser line stores its own clockwise and counterclockwise energy.
    for line in range(laser_wavelengths_m.shape[0]):
        line_input_w = input_power_w[ring_index, line]
        # a dark line stores no energy in the ring.
        if line_input_w <= 0.0:
            continue
        # solve the settled fields with sqrt(1 - K^2) and sqrt(K^2) as the coupler amplitudes and -ln(a) as the field loss.
        solution = solver_exact_ring_fields_and_energy(
            phase_rad[ring_index, line] + coupler_phase_rad[ring_index, line],
            -math.log(field_transmission[ring_index, line]),
            math.sqrt(1.0 - through_coupling[ring_index, line]),
            math.sqrt(through_coupling[ring_index, line]),
            math.sqrt(1.0 - drop_coupling[ring_index, line]),
            math.sqrt(drop_coupling[ring_index, line]),
            round_trip_delay_s[ring_index, line],
            backscatter[ring_index],
            complex(math.sqrt(line_input_w)),
            0j,
            0j,
            0j,
        )
        # circulating power is stored energy over the time it takes to pass once around, W.
        # each division below turns joules stored into watts circulating.
        clockwise_w = solution[4] / round_trip_delay_s[ring_index, line]
        # the counterclockwise beam uses the same delay.
        counterclockwise_w = solution[5] / round_trip_delay_s[ring_index, line]
        # accumulate S, sum(P^2) and sum(P lambda) over the two beams of this line.
        total_power_w += clockwise_w + counterclockwise_w
        # each beam absorbs with itself once, so its square is summed separately.
        squared_sum_w2 += clockwise_w * clockwise_w + counterclockwise_w * counterclockwise_w
        # weighting by power gives the photon energy of the light that is absorbed.
        wavelength_sum_w_m += (clockwise_w + counterclockwise_w) * laser_wavelengths_m[line]
    # M = 2 S^2 - sum(P^2) reduces to P^2 for a single beam.
    return (
        total_power_w,
        2.0 * total_power_w * total_power_w - squared_sum_w2,
        wavelength_sum_w_m,
    )


# write phase, field transmission and absorbed share of one ring with the carrier shift and loss included.
# axes - N = rings, L = laser lines.
@njit(cache=True, _nrt=False)
def physics_write_optical_inputs_with_carriers(
    ring_parameters: Float64Matrix,  # ring_parameters = R_ring (mixed units) - packed RP_* phase-model parameters - type float64 ndarray, shape (N, RING_PARAMETER_COLUMN_COUNT)
    ring_index: int,  # ring_index = k (1) - physical ring index - type int scalar
    laser_wavelengths_m: Float64Vector,  # laser_wavelengths_m = lambda_L (m) - vacuum laser wavelengths - type float64 ndarray, shape (L,)
    resonance_shift_m: float,  # resonance_shift_m = Delta_lambda (m) - total resonance shift including carriers - type float scalar
    base_loss_per_m: float,  # base_loss_per_m = alpha_i (1/m) - intrinsic loss without light-induced terms - type float scalar
    base_absorbed_share: float,  # base_absorbed_share = eta (1) - heat-producing share of the base loss - type float scalar
    added_loss_per_m: float,  # added_loss_per_m = alpha_TPA + alpha_FCA (1/m) - light-induced loss, all of it absorption - type float scalar
    phase_rad: Float64Matrix,  # phase_rad = phi (rad) - round-trip phase written in row k - type float64 ndarray, shape (N, L)
    field_transmission: Float64Matrix,  # field_transmission = a (1) - retained field amplitude written in row k - type float64 ndarray, shape (N, L)
    absorbed_share: Float64Matrix,  # absorbed_share = eta (1) - absorbed loss share written in row k - type float64 ndarray, shape (N, L)
    round_trip_delay_s: Float64Matrix,  # round_trip_delay_s = T_rt (s) - group delay written in row k at level zero - type float64 ndarray, shape (N, L)
    write_delay: bool,  # write_delay = delay_enabled (1) - also write the group delay - type bool scalar
) -> (
    None  # return = None - overwrites the optical input rows of ring k - type None
):
    # the phase model evaluates the exact dispersive phase at the shifted resonance.
    physics_write_ring_optical_inputs_for_data_level(
        ring_parameters, ring_index, laser_wavelengths_m, resonance_shift_m, 0.0, 1.0,
        phase_rad, field_transmission, absorbed_share, round_trip_delay_s, write_delay,
    )
    # losses per length add along the waveguide.
    total_loss_per_m = base_loss_per_m + added_loss_per_m
    # a = exp(-alpha L / 2) because field amplitude decays with half the power loss over one circumference.
    retained_field = math.exp(-0.5 * total_loss_per_m * ring_parameters[ring_index, RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH])
    share = 0.0
    # a lossless ring has nothing to divide between heat and scattering.
    if total_loss_per_m > 0.0:
        # the added loss is all absorption, so it raises the heat-producing part in full.
        share = (base_absorbed_share * base_loss_per_m + added_loss_per_m) / total_loss_per_m
    # the phase model has one loss for every line, so replace the whole row.
    for line in range(laser_wavelengths_m.shape[0]):
        field_transmission[ring_index, line] = retained_field
        absorbed_share[ring_index, line] = share


# advance the carriers of every ring over one interval and fold them into its optical inputs.
# an interval much longer than the carrier lifetime leaves the settled density, as in the normal 1 us tick.
# a shorter one follows the carriers in time, so their blue shift can lag the thermal red shift and the ring can oscillate.
# their shift moves the resonance and so changes the power that creates them, which needs a self-consistent solve.
# light follows the carriers at once, because a photon leaves the ring much sooner than a carrier does.
# the pass repeats G <- G + w (F(G) - G), where F is the generation of the light that G itself allows.
# w = 1/(1 - F') uses the slope F' seen between two passes, which is a secant step on F(G) - G = 0.
# the largest allowed w is halved whenever a pass moves further from the settled state.
# the previous state is the starting point, so a ring on one stable branch stays on it.
# axes - N = rings, L = laser lines, E = resonance orders, S = carrier state rows.
@njit(cache=True, _nrt=False)
def solver_ring_carriers(
    carrier_parameters: Float64Matrix,  # carrier_parameters = R_c (mixed units) - packed CARRIER_COLUMN_* values - type float64 ndarray, shape (N, CARRIER_COLUMN_COUNT)
    ring_parameters: Float64Matrix,  # ring_parameters = R_ring (mixed units) - packed RP_* phase-model parameters - type float64 ndarray, shape (N, RING_PARAMETER_COLUMN_COUNT)
    laser_wavelengths_m: Float64Vector,  # laser_wavelengths_m = lambda_L (m) - vacuum laser wavelengths - type float64 ndarray, shape (L,)
    chip_input_power_w: Float64Vector,  # chip_input_power_w = P_chip (W) - line power entering the bus - type float64 ndarray, shape (L,)
    input_power_w: Float64Matrix,  # input_power_w = P_in (W) - line power last seen at each ring input - type float64 ndarray, shape (N, L)
    ones_density: Float64Vector,  # ones_density = p_1 (1) - probability of data level one - type float64 ndarray, shape (N,)
    level_zero_bias_v: Float64Vector,  # level_zero_bias_v = V_0 (V) - reverse bias at data level zero - type float64 ndarray, shape (N,)
    level_one_bias_v: Float64Vector,  # level_one_bias_v = V_1 (V) - reverse bias at data level one - type float64 ndarray, shape (N,)
    resonance_shift_m: Float64Matrix,  # resonance_shift_m = Delta_lambda (m) - resonance shift per level, carrier shift added in place - type float64 ndarray, shape (N, 2)
    phase_zero_rad: Float64Matrix,  # phase_zero_rad = phi_0 (rad) - level-zero phase, updated in place - type float64 ndarray, shape (N, L)
    phase_one_rad: Float64Matrix,  # phase_one_rad = phi_1 (rad) - level-one phase, updated in place - type float64 ndarray, shape (N, L)
    field_zero: Float64Matrix,  # field_zero = a_0 (1) - level-zero retained field, updated in place - type float64 ndarray, shape (N, L)
    field_one: Float64Matrix,  # field_one = a_1 (1) - level-one retained field, updated in place - type float64 ndarray, shape (N, L)
    share_zero: Float64Matrix,  # share_zero = eta_0 (1) - level-zero absorbed share, updated in place - type float64 ndarray, shape (N, L)
    share_one: Float64Matrix,  # share_one = eta_1 (1) - level-one absorbed share, updated in place - type float64 ndarray, shape (N, L)
    coupler_phase_rad: Float64Matrix,  # coupler_phase_rad = psi (rad) - coupler phase - type float64 ndarray, shape (N, L)
    through_coupling: Float64Matrix,  # through_coupling = K_th^2 (1) - through-coupler power fraction - type float64 ndarray, shape (N, L)
    drop_coupling: Float64Matrix,  # drop_coupling = K_dr^2 (1) - drop-coupler power fraction - type float64 ndarray, shape (N, L)
    round_trip_delay_s: Float64Matrix,  # round_trip_delay_s = T_rt (s) - round-trip group delay, updated in place - type float64 ndarray, shape (N, L)
    backscatter: Complex128Matrix,  # backscatter = r_b (1) - round-trip backscatter by ring and order - type complex128 ndarray, shape (N, E) with E resonance orders
    state: Float64Matrix,  # state = X_c (mixed units) - CARRIER_STATE_ROW_* values, previous state in and solved state out - type float64 ndarray, shape (S, N)
    interval_s: float,  # interval_s = h (s) - time since the previous state, infinite for settled carriers - type float scalar
) -> (
    None  # return = None - updates the optical inputs, level shifts and carrier state in place - type None
):
    chip_power_w = 0.0
    # sum the light entering the bus to tell a dark bus from a missing input record.
    for line in range(chip_input_power_w.shape[0]):
        chip_power_w += chip_input_power_w[line]
    # rings are independent here because each uses the input power recorded at its own coupler.
    for n in range(carrier_parameters.shape[0]):
        length_m = ring_parameters[n, RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH]
        # recover the intrinsic loss of each level from a = exp(-alpha L / 2).
        base_loss_zero = -2.0 * math.log(field_zero[n, 0]) / length_m
        base_loss_one = -2.0 * math.log(field_one[n, 0]) / length_m
        base_share_zero = share_zero[n, 0]
        base_share_one = share_one[n, 0]
        base_shift_zero = resonance_shift_m[n, 0]
        base_shift_one = resonance_shift_m[n, 1]
        # the data density weights every average over the two levels below.
        p_one = ones_density[n]
        # each data level holds its own reverse bias and so collects carriers at its own rate.
        rate_zero = physics_carrier_sweep_out_rate(
            level_zero_bias_v[n],
            carrier_parameters[n, CARRIER_COLUMN_BUILT_IN_VOLTAGE],
            carrier_parameters[n, CARRIER_COLUMN_SWEEP_DISTANCE],
            carrier_parameters[n, CARRIER_COLUMN_LOW_FIELD_MOBILITY],
            carrier_parameters[n, CARRIER_COLUMN_SATURATION_VELOCITY],
        )
        rate_one = physics_carrier_sweep_out_rate(
            level_one_bias_v[n],
            carrier_parameters[n, CARRIER_COLUMN_BUILT_IN_VOLTAGE],
            carrier_parameters[n, CARRIER_COLUMN_SWEEP_DISTANCE],
            carrier_parameters[n, CARRIER_COLUMN_LOW_FIELD_MOBILITY],
            carrier_parameters[n, CARRIER_COLUMN_SATURATION_VELOCITY],
        )
        # the stream of bits collects at the average of the two level rates.
        sweep_rate = (1.0 - p_one) * rate_zero + p_one * rate_one
        # a resonance shift is lambda_r dn_eff / n_g at fixed laser wavelength, m per unit index.
        shift_per_index_m = (
            ring_parameters[n, RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH]
            / ring_parameters[n, RING_PARAMETER_COLUMN_GROUP_INDEX]
        )
        recorded_power_w = 0.0
        # check whether this ring has an input power record from an earlier interval.
        for line in range(laser_wavelengths_m.shape[0]):
            recorded_power_w += input_power_w[n, line]
        generation = state[CARRIER_STATE_ROW_GENERATION, n]
        two_photon_loss = state[CARRIER_STATE_ROW_TWO_PHOTON_LOSS, n]
        # right after a warm start the bus is lit but no ring input has been recorded yet, so hold the restored carriers.
        hold = recorded_power_w <= 0.0 and chip_power_w > 0.0
        # a dark ring creates no carriers, and the ones it has decay.
        if recorded_power_w <= 0.0 and not hold:
            generation = 0.0
            two_photon_loss = 0.0
        step_weight = 1.0
        largest_weight = 4.0
        previous_residual = math.inf
        previous_generation = -1.0
        previous_new_generation = 0.0
        # these keep the last pass, which describes the accepted carriers.
        residual = 0.0
        index_change = 0.0
        carrier_loss = 0.0
        junction_density = 0.0
        passive_density = 0.0
        # the interval starts from the densities that the last one ended with.
        junction_start = state[CARRIER_STATE_ROW_JUNCTION_DENSITY, n]
        passive_start = state[CARRIER_STATE_ROW_PASSIVE_DENSITY, n]
        # held carriers stay as they are, which is the result of a zero interval.
        elapsed_s = 0.0 if hold else interval_s
        # repeat until the carriers reproduce the light that creates them.
        for _ in range(CARRIER_SOLVE_MAX_PASSES):
            index_change, carrier_loss, junction_density, passive_density = physics_ring_carrier_response(
                generation, sweep_rate, carrier_parameters, n, junction_start, passive_start, elapsed_s
            )
            # fewer silicon index units mean a shorter resonance wavelength, a blue shift.
            carrier_shift_m = shift_per_index_m * index_change
            added_loss = two_photon_loss + carrier_loss
            physics_write_optical_inputs_with_carriers(
                ring_parameters, n, laser_wavelengths_m, base_shift_zero + carrier_shift_m, base_loss_zero,
                base_share_zero, added_loss, phase_zero_rad, field_zero, share_zero, round_trip_delay_s, True,
            )
            physics_write_optical_inputs_with_carriers(
                ring_parameters, n, laser_wavelengths_m, base_shift_one + carrier_shift_m, base_loss_one,
                base_share_one, added_loss, phase_one_rad, field_one, share_one, round_trip_delay_s, False,
            )
            # held carriers have no input power to be compared with.
            if hold:
                break
            total_zero, two_photon_zero, wavelength_zero = physics_circulating_power_sums(
                n, input_power_w, laser_wavelengths_m, phase_zero_rad, coupler_phase_rad, field_zero,
                through_coupling, drop_coupling, round_trip_delay_s, backscatter,
            )
            total_one, two_photon_one, wavelength_one = physics_circulating_power_sums(
                n, input_power_w, laser_wavelengths_m, phase_one_rad, coupler_phase_rad, field_one,
                through_coupling, drop_coupling, round_trip_delay_s, backscatter,
            )
            # average both power sums over the data because carriers integrate over many bits of heat and light.
            total_power_w = (1.0 - p_one) * total_zero + p_one * total_one
            two_photon_w2 = (1.0 - p_one) * two_photon_zero + p_one * two_photon_one
            wavelength_sum = (1.0 - p_one) * wavelength_zero + p_one * wavelength_one
            # a ring with no circulating light creates nothing.
            if total_power_w <= 0.0:
                generation = 0.0
                two_photon_loss = 0.0
                # zero carriers already reproduce zero light, so no further pass is needed.
                break
            # the power-weighted mean wavelength sets the photon energy.
            new_generation, new_two_photon_loss = physics_pair_generation_and_two_photon_loss(
                total_power_w, two_photon_w2, wavelength_sum / total_power_w, carrier_parameters, n
            )
            # scale each change by its own size, and loss by the intrinsic loss it adds to.
            residual = abs(new_generation - generation) / max(new_generation, generation, 1.0)
            residual = max(residual, abs(new_two_photon_loss - two_photon_loss) / max(base_loss_zero, new_two_photon_loss, 1.0))
            # the optical inputs already written belong to this accepted state.
            if residual <= CARRIER_SOLVE_TOLERANCE:
                break
            # moving away from the settled state calls for smaller steps from here on.
            if residual > previous_residual:
                # half the cap each time, but keep enough of a step to finish in the allowed passes.
                largest_weight = max(0.5 * largest_weight, 0.02)
            step_weight = 1.0
            # two distinct passes give the slope of the sustained generation against the assumed one.
            if previous_generation >= 0.0 and generation != previous_generation:
                # the slope F' is the change of the sustained rate over the change of the assumed rate.
                slope = (new_generation - previous_new_generation) / (generation - previous_generation)
                # a slope of one or more marks an unstable point, which the plain step leaves behind.
                if slope < 1.0:
                    # this weight lands on the crossing of the straight line through both passes.
                    step_weight = 1.0 / (1.0 - slope)
            step_weight = min(step_weight, largest_weight)
            previous_residual = residual
            previous_generation = generation
            previous_new_generation = new_generation
            # relax both unknowns toward the values that the present light would sustain.
            generation = max(generation + step_weight * (new_generation - generation), 0.0)
            two_photon_loss = max(two_photon_loss + step_weight * (new_two_photon_loss - two_photon_loss), 0.0)
        # keep the shift that every later use of the level resonances reads.
        resonance_shift_m[n, 0] = base_shift_zero + shift_per_index_m * index_change
        resonance_shift_m[n, 1] = base_shift_one + shift_per_index_m * index_change
        # charge under the junction is q N times its volume f A L, in coulombs.
        junction_charge_c = (
            Q_E
            * junction_density
            * carrier_parameters[n, CARRIER_COLUMN_JUNCTION_FILL_FRACTION]
            * carrier_parameters[n, CARRIER_COLUMN_MODE_AREA]
            * length_m
        )
        state[CARRIER_STATE_ROW_GENERATION, n] = generation
        state[CARRIER_STATE_ROW_TWO_PHOTON_LOSS, n] = two_photon_loss
        # average both parts of the ring by their share of the circumference.
        fill_fraction = carrier_parameters[n, CARRIER_COLUMN_JUNCTION_FILL_FRACTION]
        state[CARRIER_STATE_ROW_MEAN_DENSITY, n] = (
            fill_fraction * junction_density + (1.0 - fill_fraction) * passive_density
        )
        # the next interval starts from these two densities.
        state[CARRIER_STATE_ROW_JUNCTION_DENSITY, n] = junction_density
        state[CARRIER_STATE_ROW_PASSIVE_DENSITY, n] = passive_density
        # store the optical changes that the accepted carriers cause.
        state[CARRIER_STATE_ROW_RESONANCE_SHIFT, n] = shift_per_index_m * index_change
        state[CARRIER_STATE_ROW_ADDED_LOSS, n] = two_photon_loss + carrier_loss
        # only swept carriers reach the contacts, so current is charge times the collection rate.
        state[CARRIER_STATE_ROW_PHOTOCURRENT, n] = junction_charge_c * sweep_rate
        # the supply adds I V at each level, on top of the photon energy already counted as absorbed light.
        state[CARRIER_STATE_ROW_ELECTRICAL_HEAT, n] = junction_charge_c * (
            (1.0 - p_one) * rate_zero * level_zero_bias_v[n] + p_one * rate_one * level_one_bias_v[n]
        )
        state[CARRIER_STATE_ROW_RESIDUAL, n] = residual
        # count a solve that used every pass, so that a run can report it.
        if residual > CARRIER_SOLVE_TOLERANCE:
            state[CARRIER_STATE_ROW_FAILED_SOLVES, n] += 1.0
