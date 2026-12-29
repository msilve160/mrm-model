"""Checks how the control plant follows light-induced carriers in time (sim.dt_plant_s against the carrier lifetime).

Read this first
---------------
At the normal 1 us tick the carriers settle within the tick. At a tick shorter than their lifetime the plant follows
them, and the blue shift of the carriers can then lag the red shift of the heat. The first tests check the update
against its closed form. The last ones run the whole plant on a high-Q ring that pulses by itself, and compare its period
and swing with the separate time-domain model (mrm.waveform.carrier_dynamics), which also follows the light.
"""
from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest
import test_carrier_effects as steady
import test_engine_physics as engine
import test_kernel_parity as parity

from mrm import params
from mrm.plant import phase
from mrm.plant.optical import carriers as cr
from mrm.plant.plant import Plant
from mrm.sim import kernel
from mrm.units import C0
from mrm.waveform.carrier_dynamics import RingCarrierDynamics
from mrm.waveform.tcmt_time import RingTCMT

POWER_W, R_TH, TAU_TH = 1e-3, 1e4, 1e-6      # bus power, thermal resistance (K/W) and thermal pole (s) of the high-Q ring


def test_density_update_is_exact_for_any_interval():
    """N(h) = N0 exp(-r h) + (G/r)(1 - exp(-r h)): two half steps equal one step, a zero step changes nothing, a long
    step gives G/r, and a very short one adds (G - r N0) h without losing precision."""
    n0, g, r = 3e21, 4e30, 1e9
    after = cr.physics_carrier_density_after_interval
    assert after(n0, g, r, 0.0) == n0
    assert after(n0, g, r, math.inf) == g / r
    assert after(n0, g, r, 1e-6) == g / r
    for h in (1e-10, 1e-9, 5e-9):
        assert after(n0, g, r, h) == pytest.approx(n0 * math.exp(-r * h) + g / r * (1 - math.exp(-r * h)), rel=1e-13)
        assert after(after(n0, g, r, h / 2), g, r, h / 2) == pytest.approx(after(n0, g, r, h), rel=1e-13)
    assert after(0.0, g, r, 1e-20) == pytest.approx(g * 1e-20, rel=1e-9)


def test_carriers_build_up_and_decay_with_their_lifetime():
    """One ring under steady light. Short steps climb to the settled state of one long step, and in the dark the
    carriers outside the junction decay as exp(-t/tau) while the current stops much sooner."""
    pp = steady._realize()
    ring = steady._OneRing(pp.carriers.packed[0], phase.PhaseParams.packing_ring_phase_parameters(pp).ring[0], 2.5e-3)
    settled = ring.solve().copy()
    state = np.zeros((cr.CARRIER_STATE_ROW_COUNT, 1))
    lifetime = 1.0 / pp.carriers.packed[0, 0, cr.CARRIER_COLUMN_RECOMBINATION_RATE]
    step = 0.1 * lifetime
    first = ring.solve(state, interval_s=step)[cr.CARRIER_STATE_ROW_PASSIVE_DENSITY]
    assert first == pytest.approx((1 - math.exp(-0.1)) * settled[cr.CARRIER_STATE_ROW_PASSIVE_DENSITY], rel=0.05)
    for _ in range(300):
        ring.solve(state, interval_s=step)
    rows = [r for r in range(cr.CARRIER_STATE_ROW_COUNT) if r not in (cr.CARRIER_STATE_ROW_RESIDUAL,)]
    np.testing.assert_allclose(state[rows, 0], settled[rows], rtol=1e-6)
    dark = steady._OneRing(pp.carriers.packed[0], ring.rows, 0.0)
    dark.solve(state, p_chip=0.0, interval_s=step)
    passive, current = cr.CARRIER_STATE_ROW_PASSIVE_DENSITY, cr.CARRIER_STATE_ROW_PHOTOCURRENT
    assert state[passive, 0] == pytest.approx(math.exp(-0.1) * settled[passive], rel=1e-6)
    assert state[current, 0] < 0.01 * settled[current]


def test_engines_agree_at_a_fine_step():
    """Both engines at a 1 ns tick, where one tick covers one carrier lifetime of the nominal device."""
    n = 200
    _, _, plant = parity._setup(n_ticks=n, ovr=[steady.ON, "sim.dt_plant_s=1e-9"])
    ref = parity.ReferenceEngine(plant)
    ref.physics_advance_ticks(n)
    plant.physics_advance_with_commands(None, n)
    traces = plant.io_recorded_traces()
    for f in ("detuning_m", "carrier_shift_m", "i_junction_a", "t_ring_k", "p_abs_w"):
        np.testing.assert_allclose(traces[f"{f}@1:last"]["value"], ref.helper_stacked_truth_field(f), rtol=1e-12, err_msg=f)


def test_warm_start_is_settled_at_a_fine_step():
    """The settled start does not depend on the tick: at 1 ns it returns the carriers of the 1 us plant."""
    shift = {}
    for dt in ("1e-6", "1e-9"):
        cfg = engine._lightmatter_2026_config(*engine.ONE_RING, *engine.CLEAN, steady.ON, f"sim.dt_plant_s={dt}")
        plant = engine._plant(cfg, heater_code=26000)
        report = plant.solver_settled_thermal_state()
        assert report["converged"]
        shift[dt] = plant.S.carriers[0, cr.CARRIER_STATE_ROW_MEAN_DENSITY, 0]
    assert shift["1e-6"] > 0
    assert shift["1e-9"] == pytest.approx(shift["1e-6"], rel=1e-6)


def _high_q_plant(dt_s, ticks, q=3e4, lifetime_s=1e-8, cold_half_widths=-10.0):
    """(plant, time-domain model, its oscillating state, starting temperature): one critically coupled ring of quality
    factor q with a single thermal pole, no junction and no heater, both started 1 % too warm for the settled state."""
    cfg = engine._lightmatter_2026_config(*engine.ONE_RING, *engine.CLEAN, steady.ON, f"sim.dt_plant_s={dt_s}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp = params.assembly_device_worlds(cfg, 1, uncertainty="nominal", variation="off")
    # keep only the first pole from absorbed light to ring temperature
    system = pp.thermal.system
    lag = int(system.opt_lags[0])
    taus, gains = np.array(system.taus_s), np.zeros_like(system.res_k_per_w)
    taus[..., lag], gains[..., lag] = TAU_TH, R_TH
    pp = dataclasses.replace(
        pp, thermal=dataclasses.replace(pp.thermal, system=dataclasses.replace(system, taus_s=taus, res_k_per_w=gains)),
        laser=dataclasses.replace(pp.laser, power_w=POWER_W / np.asarray(pp.laser.input_transmission).reshape(1, 1)))
    scenario = engine.scenario_registry.assembly_scenario_from_config(cfg)
    spec = engine.ControllerSpec.assembly_from_config(cfg, n_batch=1, nominal=cfg,
                                                      scenario_drives=scenario.helper_owned_actuators,
                                                      scenario_offsets=scenario.helper_offset_actuators)
    plant = Plant(pp, scenario, spec, record=[("t_ring_k", 1, "last"), ("carrier_shift_m", 1, "last")], record_ticks=ticks,
                  oracle=False, histogram=False)
    lam = C0 / float(pp.laser.line_freq_hz[0, 0])
    omega, row = 2 * math.pi * C0 / lam, plant.P.ph_ring[0, 0]
    kappa = omega / q
    n_g, length = row[phase.RING_PARAMETER_COLUMN_GROUP_INDEX], row[phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH]
    slope = row[phase.RING_PARAMETER_COLUMN_THERMAL_TUNING_SLOPE]
    round_trip = n_g * length / C0
    # half of the linewidth is coupling and half is absorption, with no dispersion, drop port or junction
    row[phase.RING_PARAMETER_COLUMN_GROUP_INDEX_WAVELENGTH_DERIVATIVE] = 0.0
    row[phase.RING_PARAMETER_COLUMN_RELATIVE_THERMAL_TUNING_CURVATURE] = 0.0
    row[phase.RING_PARAMETER_COLUMN_THROUGH_POWER_COUPLING:] = 0.0
    row[phase.RING_PARAMETER_COLUMN_THROUGH_POWER_COUPLING] = -math.expm1(-0.5 * kappa * round_trip)
    row[phase.RING_PARAMETER_COLUMN_INTRINSIC_POWER_LOSS_PER_LENGTH] = 0.5 * kappa * n_g / C0
    carrier = plant.P.nl_ring[0, 0]
    carrier[cr.CARRIER_COLUMN_RECOMBINATION_RATE] = 1.0 / lifetime_s
    carrier[cr.CARRIER_COLUMN_LINEAR_GENERATION_LOSS] = 0.0
    carrier[cr.CARRIER_COLUMN_JUNCTION_FILL_FRACTION] = 0.0
    plant.assembly_reset_trajectory(protocol="branch_low", heater_code=0)
    start_k = float(plant.S.ring_float[0, kernel.RF_T_RING, 0])
    # place the cold resonance by its reference temperature, which shifts it rigidly
    order = float(round(row[phase.RING_PARAMETER_COLUMN_EFFECTIVE_INDEX] * length
                        / row[phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH]))
    want, reference = cold_half_widths * lam / (2 * q), start_k
    for _ in range(5):
        reference += (kernel.physics_resonance_detuning(row, lam, slope * (start_k - reference), order) - want) / slope
    row[phase.RING_PARAMETER_COLUMN_REFERENCE_TEMPERATURE] = reference
    row[phase.RING_PARAMETER_COLUMN_TUNING_EXPANSION_TEMPERATURE] = reference
    ring = dataclasses.replace(RingTCMT.assembly_from_rates(kappa / 2, kappa / 2, 0.0, 0.0), omega_l=omega)
    model = RingCarrierDynamics.assembly_from_ring(ring, carrier.copy(), -5.0, round_trip, length, slope, R_TH, TAU_TH,
                                                   cold_detuning_rad_per_s=cold_half_widths * kappa / 2)
    (point,) = [o for o in model.solver_operating_points(POWER_W, 300) if o.stability == "oscillating"]
    plant.assembly_reset_trajectory(protocol="branch_low", heater_code=0)
    state, warm_k = plant.S, 1.01 * point.temperature_rise_k
    state.th_x[0, lag] = warm_k
    state.ring_float[0, kernel.RF_T_RING, 0] = start_k + warm_k
    state.ring_float[0, kernel.RF_P_PREV, 0] = point.temperature_rise_k / R_TH
    state.carriers[0, cr.CARRIER_STATE_ROW_JUNCTION_DENSITY, 0] = point.junction_density_per_m3
    state.carriers[0, cr.CARRIER_STATE_ROW_PASSIVE_DENSITY, 0] = point.passive_density_per_m3
    return plant, model, point, start_k


def _period_and_swing(values, dt_s):
    """(period, peak-to-peak) of the last two thirds of a trace. The period is None without three rising crossings."""
    tail = values[len(values) // 3:]
    rising = np.flatnonzero((tail[:-1] < tail.mean()) & (tail[1:] >= tail.mean()))
    return (float(np.diff(rising).mean()) * dt_s if rising.size > 2 else None), float(np.ptp(tail))


def _plant_oscillation(dt_s, duration_s=4e-6):
    """(period, temperature swing, carrier-shift swing) of the high-Q plant at one tick length."""
    ticks = int(round(duration_s / dt_s))
    plant, _, _, start_k = _high_q_plant(dt_s, ticks)
    plant.physics_advance_with_commands(None, ticks)
    traces = plant.io_recorded_traces()
    assert plant.io_run_diagnostics()["selfheat_not_converged"].tolist() == [0]
    period, swing_k = _period_and_swing(traces["t_ring_k@1:last"]["value"][:, 0, 0] - start_k, dt_s)
    return period, swing_k, float(np.ptp(traces["carrier_shift_m@1:last"]["value"][ticks // 3:, 0, 0]))


def test_plant_pulses_like_the_time_domain_model():
    """Carrier blue shift against thermal red shift, in the main simulator. With 1 ns ticks the high-Q ring keeps pulsing,
    with the period and temperature swing of the model that also follows the light, and finer ticks come closer."""
    _, model, point, _ = _high_q_plant(1e-9, 1)
    start = model.helper_state_of_operating_point(point, POWER_W)
    start[4] *= 1.01
    times = np.linspace(0, 4e-6, 4001)
    period, swing = _period_and_swing(model.solver_trajectory(POWER_W, times, start)[:, 4], 1e-9)
    assert 0.3e-6 < period < 0.5e-6
    error = {}
    for dt in (4e-9, 1e-9, 2.5e-10):
        got, swing_k, shift_m = _plant_oscillation(dt)
        error[dt] = abs(got / period - 1)
        assert swing_k == pytest.approx(swing, rel=0.05)
        assert shift_m > 50e-12
    assert error[1e-9] < 0.03 and error[2.5e-10] < 0.01
    assert error[4e-9] > error[1e-9] > error[2.5e-10]


def test_one_microsecond_ticks_cannot_show_the_pulsing():
    """The same ring at the normal tick: a tick is longer than the period, so the ring just drops to its cold state. This
    is the limit to remember when the default step is used on a high-Q ring."""
    _, _, shift_m = _plant_oscillation(1e-6, 12e-6)
    assert shift_m < 1e-12


def test_nominal_ring_does_not_pulse_at_a_fine_step():
    """The nominal modulator, settled near its lock and followed at 1 ns for 10 us, stays where it is."""
    cfg = engine._lightmatter_2026_config(*engine.ONE_RING, *engine.CLEAN, steady.ON)
    _, code = engine._lock_code(cfg, 1.05)
    coarse = engine._plant(cfg)
    engine._settle_on_upper_branch(coarse, code)
    fine_cfg = engine._lightmatter_2026_config(*engine.ONE_RING, *engine.CLEAN, steady.ON, "sim.dt_plant_s=1e-9")
    fine = engine._plant(fine_cfg, record=[("carrier_shift_m", 10, "last"), ("detuning_m", 10, "last")], n_rec=10000,
                         heater_code=code)
    for name in ("th_x", "th_t_obs", "th_g", "th_u0", "th_u1", "carriers"):
        getattr(fine.S, name)[...] = getattr(coarse.S, name)
    rows = [kernel.RF_P_PREV, kernel.RF_T_RING, kernel.RF_T_HEATER, kernel.RF_T_PD, kernel.RF_HE_P, kernel.RF_HE_I]
    fine.S.ring_float[:, rows] = coarse.S.ring_float[:, rows]
    fine.physics_advance_with_commands(None, 10000)
    traces = fine.io_recorded_traces()
    shift = traces["carrier_shift_m@10:last"]["value"][100:, 0, 0]
    assert shift.mean() < -0.3e-12
    assert np.ptp(shift) < 0.05 * abs(shift.mean())
    assert np.ptp(traces["detuning_m@10:last"]["value"][100:, 0, 0]) < 1e-12
