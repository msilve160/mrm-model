"""Checks the time-domain ring model with carriers and heat (mrm.waveform.carrier_dynamics).

Read this first
---------------
The control plant treats carriers as settled in every tick. These tests justify that and bound it: the model's settled
states match the plant's solver, its growth rates match closed forms at low power, and trajectories agree with the
growth rates. A high-Q, long-lifetime ring pulses on its own, as silicon microrings do in Johnson et al. 2006 and
Abrams et al. 2014. The nominal modulator does not at any scanned detuning up to the largest configured laser power.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import test_carrier_effects as steady
import test_engine_physics as engine

from mrm.plant.optical import carriers as cr
from mrm.units import C0
from mrm.waveform.carrier_dynamics import RingCarrierDynamics
from mrm.waveform.tcmt_time import RingTCMT

TAU_TH = 2e-6       # the sub-microsecond to microsecond pole of a ring's own heating, s


@pytest.fixture(scope="module")
def nominal():
    """The nominal modulator ring at its 1.05 V bias, tuned to its line when cold."""
    pp = steady._realize()
    return RingCarrierDynamics.assembly_from_plant_params(pp, 1.05, float(pp.thermal.z_opt_ring_k_per_w[0, 0]), TAU_TH)


def _high_q_ring(packed, q, lifetime_s, x_cold):
    """A critically coupled 10 um passive ring of loaded quality factor q, with no collecting field and no defect
    absorption, x_cold half linewidths from the laser when cold."""
    omega = 2 * math.pi * C0 / 1310e-9
    kappa = omega / q
    ring = dataclasses.replace(RingTCMT.assembly_from_rates(kappa / 2, kappa / 2, 0.0, 0.0), omega_l=omega)
    p = packed[0].copy()
    p[cr.CARRIER_COLUMN_RECOMBINATION_RATE] = 1.0 / lifetime_s
    p[cr.CARRIER_COLUMN_LINEAR_GENERATION_LOSS] = 0.0
    length = 2 * math.pi * 10e-6
    return RingCarrierDynamics.assembly_from_ring(ring, p, -5.0, 4.2 * length / C0, length, 70e-12, 1e4, 1e-6,
                                                  cold_detuning_rad_per_s=x_cold * kappa / 2)


@pytest.fixture(scope="module")
def packed():
    return steady._realize().carriers.packed[0].copy()


def _energy(y):
    return y[:, 0] ** 2 + y[:, 1] ** 2


def _scan(ring, power_w, xs):
    """Stability names of every settled state over cold detunings xs (half linewidths)."""
    k = ring.physics_cold_decay_rate()
    return [o.stability for x in xs
            for o in ring.assembly_with_cold_detuning(x * k / 2).solver_operating_points(power_w, 300)]


def test_settled_state_matches_the_plant_solver():
    """Same ring, same loaded detuning, one static level: the coupled-mode settled carriers equal the exact-ring solve
    of the control plant within the 2 % that separates the two ring models at this finesse."""
    pp = steady._realize()
    from mrm.plant.phase import PhaseParams
    rows = PhaseParams.packing_ring_phase_parameters(pp).ring[0]
    k2t, k2d, a = 0.02, 0.004, 0.985
    exact = steady._OneRing(pp.carriers.packed[0], rows, 2.5e-3, v=(1.05, 1.05), a=a, k2=(k2t, k2d))
    s = exact.solve()
    omega = 2 * math.pi * C0 / steady.LAM
    ring = dataclasses.replace(RingTCMT.assembly_from_rates(-2 * math.log(a) / exact.trt, -math.log(1 - k2t) / exact.trt,
                                                            -math.log(1 - k2d) / exact.trt, 0.0), omega_l=omega)
    d = RingCarrierDynamics.assembly_from_ring(ring, pp.carriers.packed[0, 0], 1.05, exact.trt, exact.length, 70e-12, 0.0, 1e-6)
    (point,) = d.solver_operating_points(2.5e-3)
    f = pp.carriers.packed[0, 0, cr.CARRIER_COLUMN_JUNCTION_FILL_FRACTION]
    mean = f * point.junction_density_per_m3 + (1 - f) * point.passive_density_per_m3
    assert mean == pytest.approx(s[cr.CARRIER_STATE_ROW_MEAN_DENSITY], rel=0.02)
    assert point.photocurrent_a == pytest.approx(s[cr.CARRIER_STATE_ROW_PHOTOCURRENT], rel=0.02)


def test_low_power_growth_rates_are_the_separate_decay_rates(nominal):
    """At 1 nW the states decouple: -kappa/2 +- i Delta, the two carrier rates and the thermal rate."""
    k = nominal.physics_cold_decay_rate()
    ring = nominal.assembly_with_cold_detuning(0.7 * k / 2)
    (point,) = ring.solver_operating_points(1e-9)
    got = np.sort_complex(point.eigenvalues_per_s)
    r = ring.carrier_parameters[0]
    sweep = cr.physics_carrier_sweep_out_rate(1.05, r[8], r[4], r[5], r[6])
    want = np.sort_complex(np.array([-k / 2 + 0.35j * k, -k / 2 - 0.35j * k, -(r[3] + sweep), -r[3], -1 / TAU_TH], complex))
    np.testing.assert_allclose(got, want, rtol=1e-3)
    assert point.stability == "stable"


def test_dark_ring_fills_and_settles_on_a_stable_state(nominal):
    """A trajectory from a dark cold ring ends on the solver's stable state."""
    k = nominal.physics_cold_decay_rate()
    ring = nominal.assembly_with_cold_detuning(1.0 * k / 2)
    (point,) = [o for o in ring.solver_operating_points(2.5e-3) if o.stability == "stable"]
    y = ring.solver_trajectory(2.5e-3, np.linspace(0, 30 * TAU_TH, 50))
    want = ring.helper_state_of_operating_point(point, 2.5e-3)
    np.testing.assert_allclose(y[-1], want, rtol=1e-4)


def test_carriers_settle_within_one_plant_tick(nominal):
    """The slowest carrier rate is the 1 ns recombination, a thousand times faster than the 1 us tick, so the plant may
    treat carriers as settled. Heat stays slower than the tick."""
    (point,) = nominal.assembly_with_cold_detuning(0.0).solver_operating_points(1e-9)
    rates = np.sort(-point.eigenvalues_per_s.real)
    assert rates[0] == pytest.approx(1 / TAU_TH, rel=1e-3)
    assert rates[1] * 1e-6 > 500


def test_heating_makes_three_states_and_the_middle_one_is_unstable(nominal):
    """Self-heating bistability: far enough on the blue side of the cold ring there are three settled states. The middle
    one is a saddle and the outer two are stable, and each end is reached from its own side."""
    k = nominal.physics_cold_decay_rate()
    ring = nominal.assembly_with_cold_detuning(-6.0 * k / 2)
    low, middle, high = ring.solver_operating_points(2.5e-3)
    assert (low.stability, middle.stability, high.stability) == ("stable", "saddle", "stable")
    start = ring.helper_state_of_operating_point(middle, 2.5e-3)
    for nudge, target in ((0.98, low), (1.02, high)):
        y0 = start.copy()
        y0[4] *= nudge
        end = ring.solver_trajectory(2.5e-3, np.linspace(0, 80 * TAU_TH, 20), y0)[-1]
        assert end[4] == pytest.approx(target.temperature_rise_k, rel=1e-3)


@pytest.mark.parametrize("q, lifetime, x", [(3e4, 1e-8, -20.0), (1e5, 1e-9, -27.0)])
def test_high_q_ring_pulses_on_its_own(packed, q, lifetime, x):
    """The published self-pulsing regime. Linear growth predicts it: a 0.1 % push grows at the eigenvalue's rate, and the
    ring ends in a steady oscillation whose size does not depend on the integrator tolerance."""
    p_in = 1e-3
    ring = _high_q_ring(packed, q, lifetime, x)
    (point,) = [o for o in ring.solver_operating_points(p_in) if o.stability == "oscillating"]
    lead = point.eigenvalues_per_s[np.argmax(point.eigenvalues_per_s.real)]
    y0 = ring.helper_state_of_operating_point(point, p_in)
    pushed = y0 * np.array([1, 1, 1, 1, 1.0 + 1e-6])
    t = np.linspace(0, 4 / lead.real, 400)
    # the distance from the settled temperature grows by exp(growth t) once the fast transient is gone
    away = np.linalg.norm((ring.solver_trajectory(p_in, t, pushed, 1e-10) - y0) / np.abs(y0), axis=1)
    slope = np.polyfit(t[150:], np.log(np.maximum(away[150:], 1e-300)), 1)[0]
    assert slope == pytest.approx(lead.real, rel=0.25)
    times = np.linspace(0, 6e-6, 6001)
    pushed[4] = y0[4] * 1.001
    swing = []
    for tol in (1e-7, 1e-9):
        u = _energy(ring.solver_trajectory(p_in, times, pushed, tol))[4000:]
        rising = np.flatnonzero((u[:-1] < u.mean()) & (u[1:] >= u.mean()))
        assert rising.size >= 5
        assert np.ptp(np.diff(rising)) <= 2          # a fixed period, in 1 ns samples
        swing.append(np.ptp(u) / point.energy_j)
    assert swing[0] > 0.5
    assert swing[0] == pytest.approx(swing[1], rel=1e-2)


def test_sweep_out_stops_the_pulsing(packed):
    """The professor's point about bias: the same high-Q ring with a junction all the way round stops pulsing once
    reverse bias collects the carriers."""
    p = packed.copy()
    p[0, cr.CARRIER_COLUMN_JUNCTION_FILL_FRACTION] = 1.0
    xs = np.linspace(-34.0, -10.0, 25)
    ring = _high_q_ring(p, 3e4, 1e-8, 0.0)
    assert "oscillating" in _scan(ring, 1e-3, xs)
    constants = ring.constants.copy()
    r = p[0]
    from mrm.waveform import carrier_dynamics as cd
    constants[cd._CONSTANT_SWEEP_RATE] = cr.physics_carrier_sweep_out_rate(1.05, r[8], r[4], r[5], r[6])
    constants[cd._CONSTANT_REVERSE_BIAS] = 1.05
    assert "oscillating" not in _scan(RingCarrierDynamics(constants, ring.carrier_parameters), 1e-3, xs)


@pytest.mark.parametrize("bias, lifetime_ns", [(1.05, 1.0), (1.05, 10.0), (-0.8, 10.0)])
def test_nominal_modulator_never_pulses(bias, lifetime_ns):
    """The modulator's Q of a few thousand keeps every settled state either stable or a bistability saddle, over cold
    detunings of 60 half linewidths and at 8 mW on the bus (more than three times nominal), even with a long lifetime
    and with the bias removed."""
    pp = steady._realize(f"ring.carriers.recombination_lifetime_ns={lifetime_ns}")
    ring = RingCarrierDynamics.assembly_from_plant_params(pp, bias, float(pp.thermal.z_opt_ring_k_per_w[0, 0]), TAU_TH)
    for power in (2.5e-3, 8e-3):
        names = _scan(ring, power, np.linspace(-50.0, 10.0, 61))
        assert "stable" in names and "oscillating" not in names


def test_input_errors(packed):
    """Backscatter, a missing laser frequency, a dark input and a device without carriers are refused."""
    ring = RingTCMT.assembly_from_rates(1e10, 1e10, 0.0, 0.0)
    args = (packed[0], 1.0, 1e-12, 6e-5, 7e-11, 1e4, 1e-6)
    with pytest.raises(ValueError, match="finite laser frequency"):
        RingCarrierDynamics.assembly_from_ring(ring, *args)
    with pytest.raises(ValueError, match="without backscatter"):
        RingCarrierDynamics.assembly_from_ring(dataclasses.replace(ring, g=1e9 + 0j, omega_l=1e15), *args)
    with pytest.raises(ValueError, match="positive input power"):
        _high_q_ring(packed, 1e5, 1e-9, 0.0).solver_operating_points(0.0)
    pp = engine._plant(engine._lightmatter_2026_config(*engine.ONE_RING, *engine.CLEAN)).pp
    with pytest.raises(ValueError, match="nonlinear_optics"):
        RingCarrierDynamics.assembly_from_plant_params(pp, 1.05, 1e4, 1e-6)
