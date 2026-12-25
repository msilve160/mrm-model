# resolve one ring's light, light-induced carriers and temperature in time to find self-oscillation.
# the control plant treats carriers as settled inside each tick, which hides any motion faster than a tick.
# this file keeps the photon, carrier and thermal time constants, so it can tell a settled ring from a pulsing one.
# the five states are the real and imaginary field, two carrier densities and the ring temperature rise.
# da/dt = -(i Delta + kappa/2) a - i sqrt(kappa_e) s_in.
# dN/dt = G - N / tau under the junction, where carriers are swept out, and in the rest of the ring, where they are not.
# dT/dt = (R_th P_heat - T) / tau_th.
# Delta moves with carriers (blue) and heat (red), and kappa grows with two-photon and free-carrier absorption.
# generation, index and loss come from mrm.plant.optical.carriers, so the settled states agree with the control plant.
# one laser line and one direction are kept, the junction voltage is constant, and one pole stands for the thermal path.
# see docs/research/08_light_induced_carriers.md for the equations and their sources.
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from numpy.typing import NDArray

from mrm.params.realize import PlantParams
from mrm.plant.optical.carriers import (
    CARRIER_COLUMN_BUILT_IN_VOLTAGE,
    CARRIER_COLUMN_JUNCTION_FILL_FRACTION,
    CARRIER_COLUMN_LOW_FIELD_MOBILITY,
    CARRIER_COLUMN_MODE_AREA,
    CARRIER_COLUMN_RECOMBINATION_RATE,
    CARRIER_COLUMN_SATURATION_VELOCITY,
    CARRIER_COLUMN_SWEEP_DISTANCE,
    physics_carrier_sweep_out_rate,
    physics_excess_carrier_index_and_loss,
    physics_pair_generation_and_two_photon_loss,
)
from mrm.units import C0, Q_E
from mrm.waveform.tcmt_time import RingTCMT

__all__ = ["RingCarrierDynamics", "RingOperatingPoint", "physics_ring_state_rates"]

# order of the constants that the compiled rate function reads.
_CONSTANT_COLD_DETUNING = 0      # Delta_0, rad/s
_CONSTANT_INTRINSIC_LOSS = 1     # kappa_i, 1/s
_CONSTANT_BUS_DECAY = 2          # kappa_e, 1/s
_CONSTANT_DROP_DECAY = 3         # kappa_d, 1/s
_CONSTANT_ABSORBED_SHARE = 4     # eta, 1
_CONSTANT_ROUND_TRIP_TIME = 5    # T_rt, s
_CONSTANT_RING_LENGTH = 6        # L, m
_CONSTANT_WAVELENGTH = 7         # lambda, m
_CONSTANT_GROUP_INDEX = 8        # n_g, 1
_CONSTANT_TUNING_SLOPE = 9       # s = dlambda_r/dT, m/K
_CONSTANT_THERMAL_RESISTANCE = 10  # R_th, K/W
_CONSTANT_THERMAL_TIME = 11      # tau_th, s
_CONSTANT_REVERSE_BIAS = 12      # V, V
_CONSTANT_SWEEP_RATE = 13        # 1/tau_sweep, 1/s
_CONSTANT_COUNT = 14
_STATE_COUNT = 5

# a real part below this share of the photon decay rate is rounding, not growth.
_GROWTH_FLOOR = 1e-9


# detuning, total decay and heat of one ring at a given stored energy, carrier densities and temperature rise.
# axes - C = dynamics constants, K = carrier parameter columns.
@njit(cache=True, _nrt=False)
def _physics_loaded_ring(
    energy_j: float,  # energy_j = U (J) - stored optical energy - type float scalar
    junction_density_per_m3: float,  # junction_density_per_m3 = N_j (1/m^3) - carrier pairs under the junction - type float scalar
    passive_density_per_m3: float,  # passive_density_per_m3 = N_p (1/m^3) - carrier pairs in the undoped part - type float scalar
    temperature_rise_k: float,  # temperature_rise_k = T (K) - ring temperature rise caused by light - type float scalar
    constants: NDArray[np.float64],  # constants = c (mixed units) - _CONSTANT_* values - type float64 ndarray, shape (C,)
    carrier_parameters: NDArray[np.float64],  # carrier_parameters = R_c (mixed units) - packed CARRIER_COLUMN_* values of this ring - type float64 ndarray, shape (1, K)
) -> tuple[
    float,  # return[0] = Delta (rad/s) - laser minus loaded resonance angular frequency - type float scalar
    float,  # return[1] = kappa (1/s) - total energy decay rate - type float scalar
    float,  # return[2] = P_heat (W) - optical and electrical heat in the ring - type float scalar
    float,  # return[3] = G (1/(m^3 s)) - pair generation rate - type float scalar
    float,  # return[4] = I (A) - collected junction current - type float scalar
]:
    fill = carrier_parameters[0, CARRIER_COLUMN_JUNCTION_FILL_FRACTION]
    wavelength_m = constants[_CONSTANT_WAVELENGTH]
    group_speed_m_per_s = constants[_CONSTANT_RING_LENGTH] / constants[_CONSTANT_ROUND_TRIP_TIME]  # v_g = L / T_rt
    # circulating power is stored energy over the round-trip time, and one beam gives M = P^2.
    power_w = energy_j / constants[_CONSTANT_ROUND_TRIP_TIME]
    # two-photon and defect absorption at this power set the pair rate and the two-photon loss.
    generation, two_photon_loss = physics_pair_generation_and_two_photon_loss(
        power_w, power_w * power_w, wavelength_m, carrier_parameters, 0
    )
    junction_index, junction_loss = physics_excess_carrier_index_and_loss(junction_density_per_m3, carrier_parameters, 0)
    passive_index, passive_loss = physics_excess_carrier_index_and_loss(passive_density_per_m3, carrier_parameters, 0)
    # weight each part of the ring by its share of the circumference.
    index_change = fill * junction_index + (1.0 - fill) * passive_index
    # loss per length adds the two-photon part and both carrier parts.
    added_loss_per_m = two_photon_loss + fill * junction_loss + (1.0 - fill) * passive_loss
    # carriers and heat both move the resonance wavelength.
    shift_m = wavelength_m * index_change / constants[_CONSTANT_GROUP_INDEX]
    shift_m += constants[_CONSTANT_TUNING_SLOPE] * temperature_rise_k  # s T, m
    # a red shift lowers the resonance frequency by 2 pi c shift / lambda^2 and so raises laser minus resonance.
    detuning_rad_per_s = constants[_CONSTANT_COLD_DETUNING] + 2.0 * math.pi * C0 * shift_m / (wavelength_m * wavelength_m)
    # power loss per length times group speed is a decay rate.
    added_decay_per_s = group_speed_m_per_s * added_loss_per_m
    intrinsic_per_s = constants[_CONSTANT_INTRINSIC_LOSS]
    # collected charge per time is q N times the junction volume times the sweep rate, in amperes.
    current_a = (
        Q_E * junction_density_per_m3 * fill * carrier_parameters[0, CARRIER_COLUMN_MODE_AREA]
        * constants[_CONSTANT_RING_LENGTH] * constants[_CONSTANT_SWEEP_RATE]
    )
    # absorbed light and the supply energy of the collected current both become heat.
    heat_w = (constants[_CONSTANT_ABSORBED_SHARE] * intrinsic_per_s + added_decay_per_s) * energy_j
    heat_w += current_a * constants[_CONSTANT_REVERSE_BIAS]  # I V, W
    # kappa adds every way that energy leaves the ring.
    return (
        detuning_rad_per_s,
        intrinsic_per_s + added_decay_per_s + constants[_CONSTANT_BUS_DECAY] + constants[_CONSTANT_DROP_DECAY],
        heat_w,
        generation,
        current_a,
    )


# time derivatives of the field, the two carrier densities and the temperature rise.
# axes - Y = ring states, C = dynamics constants, K = carrier parameter columns.
@njit(cache=True)
def physics_ring_state_rates(
    time_s: float,  # time_s = t (s) - time, unused because every constant is fixed - type float scalar
    scaled_state: NDArray[np.float64],  # scaled_state = y (1) - state divided by its scale - type float64 ndarray, shape (Y,)
    scale: NDArray[np.float64],  # scale = y_0 (mixed units) - field, field, density, density and temperature scales - type float64 ndarray, shape (Y,)
    input_power_w: float,  # input_power_w = P_in (W) - laser power arriving on the bus - type float scalar
    constants: NDArray[np.float64],  # constants = c (mixed units) - _CONSTANT_* values - type float64 ndarray, shape (C,)
    carrier_parameters: NDArray[np.float64],  # carrier_parameters = R_c (mixed units) - packed CARRIER_COLUMN_* values of this ring - type float64 ndarray, shape (1, K)
) -> (
    NDArray[np.float64]  # return = dy/dt (1/s) - scaled state rates - type float64 ndarray, shape (Y,)
):
    # recover SI values, because scaling only serves the integrator's error control.
    real_field, imaginary_field, junction_density, passive_density, temperature_rise = (
        scaled_state[0] * scale[0], scaled_state[1] * scale[1], scaled_state[2] * scale[2],
        scaled_state[3] * scale[3], scaled_state[4] * scale[4],
    )
    # stored energy is the squared field magnitude.
    energy_j = real_field * real_field + imaginary_field * imaginary_field  # U = |a|^2
    detuning, decay, heat_w, generation, _ = _physics_loaded_ring(
        energy_j, junction_density, passive_density, temperature_rise, constants, carrier_parameters
    )
    recombination = carrier_parameters[0, CARRIER_COLUMN_RECOMBINATION_RATE]
    rates = np.empty(_STATE_COUNT)
    # split da/dt = -(i Delta + kappa/2) a - i sqrt(kappa_e P_in) into real and imaginary parts.
    rates[0] = (detuning * imaginary_field - 0.5 * decay * real_field) / scale[0]
    drive = math.sqrt(constants[_CONSTANT_BUS_DECAY] * input_power_w)  # sqrt(kappa_e) s_in
    # the bus drives the imaginary part because the coupler turns the phase by a quarter cycle.
    rates[1] = (-detuning * real_field - 0.5 * decay * imaginary_field - drive) / scale[1]
    # junction carriers leave by recombination and collection.
    rates[2] = (generation - junction_density * (recombination + constants[_CONSTANT_SWEEP_RATE])) / scale[2]
    # outside the junction carriers only recombine.
    rates[3] = (generation - passive_density * recombination) / scale[3]  # recombination alone
    # one thermal pole relaxes toward R_th P_heat.
    rates[4] = (constants[_CONSTANT_THERMAL_RESISTANCE] * heat_w - temperature_rise) / constants[_CONSTANT_THERMAL_TIME] / scale[4]
    # return rates in the same scaled units as the state.
    return rates


# one settled state of the ring and whether a small push grows.
@dataclass(frozen=True)
class RingOperatingPoint:
    energy_j: float                 # stored optical energy U, J
    detuning_rad_per_s: float       # loaded laser minus resonance angular frequency, rad/s
    junction_density_per_m3: float  # carrier pairs under the junction, 1/m^3
    passive_density_per_m3: float   # carrier pairs in the rest of the ring, 1/m^3
    temperature_rise_k: float       # temperature rise caused by light, K
    photocurrent_a: float           # collected junction current, A
    eigenvalues_per_s: NDArray[np.complex128]  # growth rates of small disturbances, 1/s, shape (5,)
    stability: str                  # "stable", "oscillating" (growing oscillation) or "saddle" (growing without oscillation)


# one ring at constant junction voltage with its light, carrier and thermal time constants.
@dataclass(frozen=True)
class RingCarrierDynamics:
    constants: NDArray[np.float64]           # _CONSTANT_* values, shape (14,)
    carrier_parameters: NDArray[np.float64]  # packed CARRIER_COLUMN_* values, shape (1, 18)

    # collect the rates of a waveform ring and the carrier constants of the same plant ring.
    # the caller supplies the thermal pole because the plant's own thermal path has several.
    # axes - K = carrier parameter columns.
    @classmethod
    def assembly_from_ring(
        cls: type[RingCarrierDynamics],  # cls = class (1) - class to construct - type type[RingCarrierDynamics]
        ring: RingTCMT,  # ring = ring (mixed units) - rates and junction-voltage tables of one ring - type RingTCMT
        carrier_parameters: NDArray[np.float64],  # carrier_parameters = R_c (mixed units) - packed CARRIER_COLUMN_* values of this ring - type float64 ndarray, shape (K,)
        reverse_bias_v: float,  # reverse_bias_v = V (V) - constant junction reverse bias - type float scalar
        round_trip_time_s: float,  # round_trip_time_s = T_rt (s) - round-trip group delay - type float scalar
        ring_length_m: float,  # ring_length_m = L (m) - round-trip length - type float scalar
        tuning_slope_m_per_k: float,  # tuning_slope_m_per_k = s (m/K) - resonance shift per kelvin - type float scalar
        thermal_resistance_k_per_w: float,  # thermal_resistance_k_per_w = R_th (K/W) - settled temperature rise per watt of ring heat - type float scalar
        thermal_time_s: float,  # thermal_time_s = tau_th (s) - thermal time constant - type float scalar
        cold_detuning_rad_per_s: float | None = None,  # cold_detuning_rad_per_s = Delta_0 (rad/s) - detuning without light-induced shifts, or None for the ring's own - type float scalar | None
    ) -> RingCarrierDynamics:  # return = dynamics (mixed units) - ring ready to solve - type RingCarrierDynamics
        # one travelling direction cannot represent two coupled ones.
        if ring.g != 0:
            raise ValueError("RingCarrierDynamics keeps one direction and needs a ring without backscatter")
        # rates alone carry no wavelength, which the photon energy and resonance shift both need.
        if not math.isfinite(ring.omega_l):
            raise ValueError("RingCarrierDynamics needs a ring with a finite laser frequency omega_l")
        packed = np.asarray(carrier_parameters, dtype=np.float64).reshape(1, -1).copy()
        wavelength_m = 2.0 * math.pi * C0 / ring.omega_l  # lambda = 2 pi c / omega_L
        # the same field law as the control plant sets how fast the junction empties.
        sweep_rate = physics_carrier_sweep_out_rate(
            float(reverse_bias_v), packed[0, CARRIER_COLUMN_BUILT_IN_VOLTAGE], packed[0, CARRIER_COLUMN_SWEEP_DISTANCE],
            packed[0, CARRIER_COLUMN_LOW_FIELD_MOBILITY], packed[0, CARRIER_COLUMN_SATURATION_VELOCITY],
        )
        constants = np.empty(_CONSTANT_COUNT)
        # the waveform ring already holds detuning, loss and heat share against junction voltage.
        constants[_CONSTANT_COLD_DETUNING] = (
            float(ring.physics_detuning(reverse_bias_v)) if cold_detuning_rad_per_s is None else cold_detuning_rad_per_s
        )
        constants[_CONSTANT_INTRINSIC_LOSS] = float(ring.physics_intrinsic_loss_rate(reverse_bias_v))
        constants[_CONSTANT_BUS_DECAY] = ring.kappa_e
        constants[_CONSTANT_DROP_DECAY] = ring.kappa_d
        # the heat share belongs to the intrinsic loss alone, because light-induced loss is all heat.
        constants[_CONSTANT_ABSORBED_SHARE] = float(ring.physics_heat_fraction(reverse_bias_v))
        constants[_CONSTANT_ROUND_TRIP_TIME] = round_trip_time_s
        constants[_CONSTANT_RING_LENGTH] = ring_length_m
        constants[_CONSTANT_WAVELENGTH] = wavelength_m
        # n_g = c T_rt / L keeps the carrier shift consistent with the round-trip delay.
        constants[_CONSTANT_GROUP_INDEX] = C0 * round_trip_time_s / ring_length_m
        constants[_CONSTANT_TUNING_SLOPE] = tuning_slope_m_per_k
        constants[_CONSTANT_THERMAL_RESISTANCE] = thermal_resistance_k_per_w
        constants[_CONSTANT_THERMAL_TIME] = thermal_time_s
        # the bias enters both the collection rate and the I V heat.
        constants[_CONSTANT_REVERSE_BIAS] = reverse_bias_v
        constants[_CONSTANT_SWEEP_RATE] = sweep_rate
        # freeze both arrays into one record.
        return cls(constants, packed)

    # build the ring straight from one realized plant ring.
    @classmethod
    def assembly_from_plant_params(
        cls: type[RingCarrierDynamics],  # cls = class (1) - class to construct - type type[RingCarrierDynamics]
        pp: PlantParams,  # pp = parameters (mixed units) - realized device with light-induced carriers enabled - type PlantParams
        reverse_bias_v: float,  # reverse_bias_v = V (V) - constant junction reverse bias - type float scalar
        thermal_resistance_k_per_w: float,  # thermal_resistance_k_per_w = R_th (K/W) - settled temperature rise per watt of ring heat - type float scalar
        thermal_time_s: float,  # thermal_time_s = tau_th (s) - thermal time constant - type float scalar
        cold_normalized_detuning: float = 0.0,  # cold_normalized_detuning = x_0 (1) - cold detuning in half linewidths - type float scalar
        world: int = 0,  # world = b (1) - world index - type int scalar
        ring: int = 0,  # ring = n (1) - ring index - type int scalar
    ) -> RingCarrierDynamics:  # return = dynamics (mixed units) - ring ready to solve - type RingCarrierDynamics
        # the carrier constants exist only when the device asks for them.
        if pp.carriers is None:
            raise ValueError("RingCarrierDynamics needs a device with fidelity.nonlinear_optics = carriers")
        # leaving the wavelength out selects the ring's assigned laser line.
        waveform_ring = RingTCMT.assembly_from_plant_params(
            pp, b=world, ring=ring, v_bias=reverse_bias_v, x_bias=cold_normalized_detuning,
        )
        # the ring length and tuning slope are the ones the control plant uses.
        return cls.assembly_from_ring(
            waveform_ring, pp.carriers.packed[world, ring], reverse_bias_v, waveform_ring.meta["t_rt_s"],
            float(pp.optics.length_m[world, ring]), float(pp.thermal.s_lock_m_per_k[world, ring]),
            thermal_resistance_k_per_w, thermal_time_s,
        )

    # copy the ring at another cold detuning, for scans across the resonance.
    def assembly_with_cold_detuning(
        self: RingCarrierDynamics,  # self = dynamics (mixed units) - ring to copy - type RingCarrierDynamics
        cold_detuning_rad_per_s: float,  # cold_detuning_rad_per_s = Delta_0 (rad/s) - detuning without light-induced shifts - type float scalar
    ) -> RingCarrierDynamics:  # return = dynamics (mixed units) - same ring at the new detuning - type RingCarrierDynamics
        constants = self.constants.copy()
        constants[_CONSTANT_COLD_DETUNING] = cold_detuning_rad_per_s
        # every other constant is unchanged.
        return RingCarrierDynamics(constants, self.carrier_parameters)

    # total decay rate of the ring at low power, kappa_i + kappa_e + kappa_d.
    def physics_cold_decay_rate(
        self: RingCarrierDynamics,  # self = dynamics (mixed units) - ring constants - type RingCarrierDynamics
    ) -> float:  # return = kappa (1/s) - total energy decay rate without light-induced loss - type float scalar
        # the three channels are independent, so their rates add.
        return float(self.constants[_CONSTANT_INTRINSIC_LOSS] + self.constants[_CONSTANT_BUS_DECAY]
                     + self.constants[_CONSTANT_DROP_DECAY])

    # settled carriers, temperature and required input power at one stored energy.
    # fixing the energy makes every other settled value explicit, even where one input power has several states.
    def _physics_settled_ring_at_energy(
        self: RingCarrierDynamics,  # self = dynamics (mixed units) - ring constants - type RingCarrierDynamics
        energy_j: float,  # energy_j = U (J) - stored optical energy - type float scalar
    ) -> tuple[
        float,  # return[0] = P_in (W) - input power that sustains this energy - type float scalar
        float,  # return[1] = Delta (rad/s) - loaded detuning - type float scalar
        float,  # return[2] = N_j (1/m^3) - carrier pairs under the junction - type float scalar
        float,  # return[3] = N_p (1/m^3) - carrier pairs elsewhere - type float scalar
        float,  # return[4] = T (K) - temperature rise - type float scalar
        float,  # return[5] = I (A) - collected junction current - type float scalar
    ]:
        recombination = self.carrier_parameters[0, CARRIER_COLUMN_RECOMBINATION_RATE]
        # generation depends on the energy alone, so read it first.
        generation = _physics_loaded_ring(energy_j, 0.0, 0.0, 0.0, self.constants, self.carrier_parameters)[3]
        # dN/dt = 0 gives density as generation over the total removal rate.
        junction_density = generation / (recombination + self.constants[_CONSTANT_SWEEP_RATE])
        # no field reaches this part, so recombination alone limits it.
        passive_density = generation / recombination
        # heat depends on energy and carriers, so the temperature follows from R_th P_heat.
        heat_w = _physics_loaded_ring(energy_j, junction_density, passive_density, 0.0, self.constants, self.carrier_parameters)[2]
        # T = R_th P_heat at rest.
        temperature_rise = self.constants[_CONSTANT_THERMAL_RESISTANCE] * heat_w
        detuning, decay, _, _, current_a = _physics_loaded_ring(
            energy_j, junction_density, passive_density, temperature_rise, self.constants, self.carrier_parameters)
        # invert U = kappa_e P_in / (kappa^2/4 + Delta^2).
        input_power_w = energy_j * (0.25 * decay * decay + detuning * detuning) / self.constants[_CONSTANT_BUS_DECAY]
        # return the whole settled state so callers need no second pass.
        return (
            input_power_w,
            detuning,
            junction_density,
            passive_density,
            temperature_rise,
            current_a,
        )

    # growth rates of small disturbances about a settled state.
    # each column is a central difference of the state rates in units scaled to that state.
    def physics_disturbance_growth_rates(
        self: RingCarrierDynamics,  # self = dynamics (mixed units) - ring constants - type RingCarrierDynamics
        input_power_w: float,  # input_power_w = P_in (W) - laser power arriving on the bus - type float scalar
        energy_j: float,  # energy_j = U (J) - stored energy of the settled state - type float scalar
    ) -> NDArray[np.complex128]:  # return = lambda (1/s) - eigenvalues of the linearized rates - type complex128 ndarray, shape (5,)
        _, detuning, junction_density, passive_density, temperature_rise, _ = self._physics_settled_ring_at_energy(energy_j)
        decay = _physics_loaded_ring(energy_j, junction_density, passive_density, temperature_rise, self.constants,
                                     self.carrier_parameters)[1]
        # the settled field solves (i Delta + kappa/2) a = -i sqrt(kappa_e P_in).
        field = -1j * math.sqrt(self.constants[_CONSTANT_BUS_DECAY] * input_power_w) / (0.5 * decay + 1j * detuning)
        # the field magnitude is the square root of the stored energy.
        amplitude = math.sqrt(energy_j)
        # small floors keep the scales above zero for a nearly empty ring.
        scale = np.array([amplitude, amplitude, max(junction_density, 1.0), max(passive_density, 1.0), max(temperature_rise, 1e-9)])
        # dividing by the scales makes every entry of order one.
        settled = np.array([field.real, field.imag, junction_density, passive_density, temperature_rise]) / scale
        jacobian = np.empty((_STATE_COUNT, _STATE_COUNT))
        step = 1e-5
        # move one state at a time by a small share of its own size.
        for column in range(_STATE_COUNT):
            offset = np.zeros(_STATE_COUNT)
            offset[column] = step
            # rates with this state slightly above its settled value.
            above = physics_ring_state_rates(0.0, settled + offset, scale, input_power_w, self.constants, self.carrier_parameters)
            # rates with this state slightly below it.
            below = physics_ring_state_rates(0.0, settled - offset, scale, input_power_w, self.constants, self.carrier_parameters)
            jacobian[:, column] = (above - below) / (2.0 * step)  # d rate / d state
        # scaling is a similarity transform, so the eigenvalues are those of the unscaled equations.
        return np.linalg.eigvals(jacobian).astype(np.complex128)

    # every settled state at one input power, from the darkest to the brightest.
    # the scan runs over stored energy, where the required input power is a single-valued function.
    def solver_operating_points(
        self: RingCarrierDynamics,  # self = dynamics (mixed units) - ring constants - type RingCarrierDynamics
        input_power_w: float,  # input_power_w = P_in (W) - laser power arriving on the bus - type float scalar
        scan_points: int = 600,  # scan_points = n (1) - energies checked for a crossing - type int scalar
    ) -> list[RingOperatingPoint]:  # return = states (mixed units) - settled states sorted by energy - type list[RingOperatingPoint]
        from scipy.optimize import brentq
        # a dark ring has no optical state to classify.
        if input_power_w <= 0.0:
            raise ValueError("solver_operating_points needs a positive input power")
        cold_decay = self.physics_cold_decay_rate()
        # no state can hold more energy than the cold ring on resonance, 4 kappa_e P_in / kappa^2.
        largest_energy = 4.0 * self.constants[_CONSTANT_BUS_DECAY] * input_power_w / (cold_decay * cold_decay)
        grid = largest_energy * np.concatenate([np.geomspace(1e-8, 1e-2, scan_points // 4, endpoint=False),
                                                np.linspace(1e-2, 1.0 + 1e-9, scan_points)])
        gap = np.array([self._physics_settled_ring_at_energy(energy)[0] - input_power_w for energy in grid])
        points = []
        # each sign change brackets one settled state.
        for index in np.flatnonzero(np.sign(gap[:-1]) != np.sign(gap[1:])):
            # find the energy where the needed power equals the available power.
            energy = brentq(self._physics_input_power_gap, grid[index], grid[index + 1], args=(input_power_w,),
                            xtol=1e-14 * largest_energy, rtol=1e-13)
            _, detuning, junction_density, passive_density, temperature_rise, current_a = self._physics_settled_ring_at_energy(energy)
            eigenvalues = self.physics_disturbance_growth_rates(input_power_w, energy)
            points.append(RingOperatingPoint(
                float(energy), float(detuning), float(junction_density), float(passive_density), float(temperature_rise),
                float(current_a), eigenvalues, helper_stability_name(eigenvalues, cold_decay)))
        # the scan runs upward, so the states are already sorted by energy.
        return points

    # input power needed at one stored energy minus the power available.
    def _physics_input_power_gap(
        self: RingCarrierDynamics,  # self = dynamics (mixed units) - ring constants - type RingCarrierDynamics
        energy_j: float,  # energy_j = U (J) - stored optical energy - type float scalar
        input_power_w: float,  # input_power_w = P_in (W) - laser power arriving on the bus - type float scalar
    ) -> float:  # return = P(U) - P_in (W) - zero at a settled state - type float scalar
        # the root finder drives this difference to zero.
        return self._physics_settled_ring_at_energy(energy_j)[0] - input_power_w

    # integrate the ring from a given state with a stiff solver.
    # photon and thermal times differ by about five decades, so an explicit step would be far too short.
    # axes - T = output times, Y = ring states.
    def solver_trajectory(
        self: RingCarrierDynamics,  # self = dynamics (mixed units) - ring constants - type RingCarrierDynamics
        input_power_w: float,  # input_power_w = P_in (W) - laser power arriving on the bus - type float scalar
        times_s: NDArray[np.float64],  # times_s = t (s) - increasing output times starting at the initial time - type float64 ndarray, shape (T,)
        initial_state: NDArray[np.float64] | None = None,  # initial_state = y_0 (mixed units) - field parts, densities and temperature rise, or None for a dark cold ring - type float64 ndarray, shape (Y,) | None
        relative_tolerance: float = 1e-7,  # relative_tolerance = rtol (1) - integrator error target per step - type float scalar
    ) -> NDArray[np.float64]:  # return = y (mixed units) - state at each output time - type float64 ndarray, shape (T, Y)
        from scipy.integrate import solve_ivp
        # the cold on-resonance ring bounds the energy, and its settled carriers and heat set the other scales.
        cold_decay = self.physics_cold_decay_rate()
        largest_energy = 4.0 * self.constants[_CONSTANT_BUS_DECAY] * input_power_w / (cold_decay * cold_decay)
        _, _, junction_density, passive_density, temperature_rise, _ = self._physics_settled_ring_at_energy(largest_energy)
        amplitude = math.sqrt(largest_energy)
        scale = np.array([amplitude, amplitude, max(junction_density, 1.0), max(passive_density, 1.0), max(temperature_rise, 1e-9)])
        # a missing initial state means a dark cold ring, which is all zeros.
        start = np.zeros(_STATE_COUNT) if initial_state is None else np.asarray(initial_state, dtype=np.float64) / scale
        # LSODA switches to an implicit method where the ring is stiff.
        result = solve_ivp(
            physics_ring_state_rates, (float(times_s[0]), float(times_s[-1])), start, method="LSODA", t_eval=times_s,
            rtol=relative_tolerance, atol=1e-10, args=(scale, float(input_power_w), self.constants, self.carrier_parameters))
        # a failed step would leave missing samples at the end.
        if not result.success:
            raise RuntimeError(f"ring trajectory failed: {result.message}")
        # return SI values with time along the first axis.
        return result.y.T * scale

    # state vector of a settled operating point, for starting a trajectory on it.
    def helper_state_of_operating_point(
        self: RingCarrierDynamics,  # self = dynamics (mixed units) - ring constants - type RingCarrierDynamics
        point: RingOperatingPoint,  # point = state (mixed units) - settled state of this ring - type RingOperatingPoint
        input_power_w: float,  # input_power_w = P_in (W) - laser power of that state - type float scalar
    ) -> NDArray[np.float64]:  # return = y (mixed units) - field parts, densities and temperature rise - type float64 ndarray, shape (5,)
        decay = _physics_loaded_ring(point.energy_j, point.junction_density_per_m3, point.passive_density_per_m3,
                                     point.temperature_rise_k, self.constants, self.carrier_parameters)[1]
        # the settled field solves (i Delta + kappa/2) a = -i sqrt(kappa_e P_in).
        field = -1j * math.sqrt(self.constants[_CONSTANT_BUS_DECAY] * input_power_w) / (0.5 * decay + 1j * point.detuning_rad_per_s)
        # keep the order that the rate function reads.
        return np.array([field.real, field.imag, point.junction_density_per_m3, point.passive_density_per_m3,
                         point.temperature_rise_k])


# name what a small disturbance does from the growth rates.
# axes - Y = ring states.
def helper_stability_name(
    eigenvalues_per_s: NDArray[np.complex128],  # eigenvalues_per_s = lambda (1/s) - growth rates of small disturbances - type complex128 ndarray, shape (Y,)
    decay_scale_per_s: float,  # decay_scale_per_s = kappa (1/s) - photon decay rate that sets the rounding floor - type float scalar
) -> str:  # return = name (1) - "stable", "oscillating" or "saddle" - type str scalar
    # keep the disturbances that grow faster than rounding error.
    growing = eigenvalues_per_s[eigenvalues_per_s.real > _GROWTH_FLOOR * decay_scale_per_s]
    # every disturbance decays.
    if growing.size == 0:
        return "stable"
    # a growing complex pair spirals away from the settled state, which is the start of self-pulsing.
    if np.any(np.abs(growing.imag) > 0.0):
        return "oscillating"
    # a real growth rate moves the ring straight to another state, as on the middle branch of a bistable ring.
    return "saddle"
