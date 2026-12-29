"""Checks the light-induced carriers of the control plant (fidelity.nonlinear_optics = carriers).

Read this first
---------------
Three groups. The first checks each equation of mrm.plant.optical.carriers against a closed form, a conservation law
or a published number. The second checks the self-consistent solve against a scipy root of the same balance built on
the public ring response, so a mistake in the solver's own field sums or relaxation shows up. The third runs the
plant: both engines agree, the warm start holds the lock, the junction photocurrent can feed the monitor, and the
default device carries no trace of the feature. The time-domain model is checked in test_carrier_dynamics.py, and the
default device's recorded outputs in tests/golden. Equations and sources: docs/research/08_LIGHT_INDUCED_CARRIERS.md.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import test_engine_physics as engine
import test_kernel_parity as parity
from scipy.optimize import brentq

from mrm import params
from mrm.material_properties.carriers import physics_carrier_index_and_loss
from mrm.params.realize import RealizeError
from mrm.plant import optics
from mrm.plant.optical import carriers as cr
from mrm.sim import kernel
from mrm.units import C0, H_PLANCK, Q_E

ON = "fidelity.nonlinear_optics=carriers"
LAM = 1310e-9


def _realize(*ov, B=1):
    """Nominal worlds of the quiet one-ring bank with light-induced carriers on."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = engine._lightmatter_2026_config(*engine.ONE_RING, *engine.CLEAN, ON, *ov)
        return params.assembly_device_worlds(cfg, B, uncertainty="nominal", variation="off")


@pytest.fixture(scope="module")
def packed():
    """Carrier parameters of the nominal ring, shape (1, columns)."""
    return _realize().carriers.packed[0].copy()


@pytest.fixture(scope="module")
def ring_rows():
    """Packed phase-model rows of the nominal ring."""
    from mrm.plant.phase import PhaseParams
    return PhaseParams.packing_ring_phase_parameters(_realize()).ring[0]


# ------------------------------------------------------------------------------------------------------- the equations

def test_sweep_out_rate_limits():
    """Low field: v = mu E, so the rate is mu (V + V_bi) / d^2. High field: the drift speed saturates at v_sat. No field
    (forward bias at or past V_bi): nothing is collected."""
    mu, vsat, vbi, d = 0.02, 8e4, 0.9, 0.4e-6
    weak = cr.physics_carrier_sweep_out_rate(-vbi + 1e-6, vbi, d, mu, vsat)
    assert weak == pytest.approx(mu * 1e-6 / d ** 2, rel=1e-5)
    assert cr.physics_carrier_sweep_out_rate(1e6, vbi, d, mu, vsat) == pytest.approx(vsat / d, rel=1e-5)
    assert cr.physics_carrier_sweep_out_rate(-vbi, vbi, d, mu, vsat) == 0.0
    assert cr.physics_carrier_sweep_out_rate(-2.0, vbi, d, mu, vsat) == 0.0
    rates = [cr.physics_carrier_sweep_out_rate(v, vbi, d, mu, vsat) for v in np.linspace(-0.8, 6.0, 40)]
    assert np.all(np.diff(rates) > 0)


def test_sweep_out_time_matches_reverse_biased_waveguides(packed):
    """Turner-Foster 2010 measured 12.2 ps at the strongest reverse bias of a PIN waveguide. The nominal junction must
    land in the 3 to 30 ps decade there and stay far below the 1 ns recombination lifetime."""
    p = packed[0]
    for bias in (1.05, 3.0):
        tau = 1.0 / cr.physics_carrier_sweep_out_rate(bias, p[cr.CARRIER_COLUMN_BUILT_IN_VOLTAGE],
                                                      p[cr.CARRIER_COLUMN_SWEEP_DISTANCE],
                                                      p[cr.CARRIER_COLUMN_LOW_FIELD_MOBILITY],
                                                      p[cr.CARRIER_COLUMN_SATURATION_VELOCITY])
        assert 3e-12 < tau < 30e-12


def test_excess_carrier_response_is_the_published_fit(packed):
    """The compiled power laws equal the repository's Nedeljkovic 2011 material function, times the mode weight."""
    weight = packed[0, cr.CARRIER_COLUMN_SILICON_INDEX_WEIGHT]
    for n_cm3 in (3e17, 1e18, 5e18):
        dn, alpha = cr.physics_excess_carrier_index_and_loss(n_cm3 * 1e6, packed, 0)
        dn_ref, alpha_ref = physics_carrier_index_and_loss(n_cm3, n_cm3)
        assert dn == pytest.approx(weight * dn_ref, rel=1e-12)
        assert alpha == pytest.approx(weight * alpha_ref, rel=1e-12)
        assert dn < 0 < alpha
    assert cr.physics_excess_carrier_index_and_loss(0.0, packed, 0) == (0.0, 0.0)


def test_two_photon_absorption_conserves_energy_and_scales_with_power(packed):
    """Without the linear channel, the absorbed power per length alpha_TPA S equals two photon energies per pair. It
    grows with the square of the power, and two equal beams absorb 6 P^2: one self term each and a doubled cross term."""
    p = packed.copy()
    p[0, cr.CARRIER_COLUMN_LINEAR_GENERATION_LOSS] = 0.0
    beta, area = p[0, cr.CARRIER_COLUMN_TWO_PHOTON_COEFFICIENT], p[0, cr.CARRIER_COLUMN_MODE_AREA]
    hnu = H_PLANCK * C0 / LAM
    power = 0.02
    g, alpha = cr.physics_pair_generation_and_two_photon_loss(power, power ** 2, LAM, p, 0)
    assert alpha == pytest.approx(beta * power / area, rel=1e-12)
    assert alpha * power == pytest.approx(2.0 * hnu * g * area, rel=1e-12)
    # the textbook rate beta I^2 / (2 h nu)
    assert g == pytest.approx(beta * (power / area) ** 2 / (2.0 * hnu), rel=1e-12)
    g2, alpha2 = cr.physics_pair_generation_and_two_photon_loss(2 * power, 4 * power ** 2, LAM, p, 0)
    assert (g2 / g, alpha2 / alpha) == pytest.approx((4.0, 2.0), rel=1e-12)
    pair, _ = cr.physics_pair_generation_and_two_photon_loss(2 * power, 2 * (2 * power) ** 2 - 2 * power ** 2, LAM, p, 0)
    assert pair / g == pytest.approx(6.0, rel=1e-12)
    assert cr.physics_pair_generation_and_two_photon_loss(0.0, 0.0, LAM, p, 0) == (0.0, 0.0)


def test_defect_absorption_makes_one_pair_per_photon(packed):
    """Without two-photon absorption the pair rate is the absorbed photon rate, linear in power, and adds no loss."""
    p = packed.copy()
    p[0, cr.CARRIER_COLUMN_TWO_PHOTON_COEFFICIENT] = 0.0
    a_pg, area = p[0, cr.CARRIER_COLUMN_LINEAR_GENERATION_LOSS], p[0, cr.CARRIER_COLUMN_MODE_AREA]
    g, alpha = cr.physics_pair_generation_and_two_photon_loss(0.01, 1e-4, LAM, p, 0)
    assert alpha == 0.0
    assert g * area * H_PLANCK * C0 / LAM == pytest.approx(a_pg * 0.01, rel=1e-12)
    # 0.1 dB/cm expressed as a power attenuation
    assert a_pg == pytest.approx(0.1 * math.log(10) / 10 * 100, rel=1e-12)


def test_steady_carriers_balance_generation(packed):
    """G = N_j (r_rec + r_sw) under the junction and G = N_p r_rec elsewhere, so the mean over the ring accounts for
    every pair: generated = recombined + collected."""
    f, r_rec = packed[0, cr.CARRIER_COLUMN_JUNCTION_FILL_FRACTION], packed[0, cr.CARRIER_COLUMN_RECOMBINATION_RATE]
    g, r_sw = 1e30, 1.2e11
    _, _, n_j, n_p = cr.physics_ring_carrier_response(g, r_sw, packed, 0, 0.0, 0.0, math.inf)
    n_mean = f * n_j + (1 - f) * n_p
    assert n_mean * r_rec + f * n_j * r_sw == pytest.approx(g, rel=1e-12)
    # with no collection the whole ring holds G tau
    _, _, n_j0, n_p0 = cr.physics_ring_carrier_response(g, 0.0, packed, 0, 0.0, 0.0, math.inf)
    assert (n_j0, n_p0) == pytest.approx((g / r_rec, g / r_rec), rel=1e-12)


# ------------------------------------------------------------------------------------------ the self-consistent solve

class _OneRing:
    """Arguments of optics.solver_ring_carriers for one ring and one line at a chosen detuning (half linewidths)."""

    def __init__(self, carrier, rows, p_in, x=0.0, v=(0.05, 2.05), ones=0.5, a=0.985, eta=0.8, k2=(0.02, 0.004)):
        from mrm.plant.phase import physics_write_ring_optical_inputs_for_data_level as phase_of
        self.c, self.rows, self.k2, self.v, self.ones = carrier.copy(), rows, k2, v, ones
        self.lam = np.array([LAM])
        self.p_in = np.array([[p_in]])
        self.a0, self.eta0 = a, eta
        self.phase_of = phase_of
        # tune the ring to the line, then move it by x half linewidths
        lam_r = rows[0, cr.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH]
        self.length = rows[0, cr.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH]
        trt = self._optics(0.0)[1]
        half_phase = 0.5 * (-math.log(1 - k2[0]) - math.log(1 - k2[1]) - 2 * math.log(a))
        order = round(self._optics(LAM - lam_r)[0] / (2 * math.pi))
        want = 2 * math.pi * order + x * half_phase
        span = 2e-9
        self.shift0 = brentq(lambda s: self._optics(s)[0] - want, LAM - lam_r - span, LAM - lam_r + span, xtol=1e-22)
        self.trt = trt

    def _optics(self, shift):
        """(phase, round-trip time) at one resonance shift."""
        phi, a, e, t = (np.zeros((1, 1)) for _ in range(4))
        self.phase_of(self.rows, 0, self.lam, shift, 0.0, 1.0, phi, a, e, t, True)
        return float(phi[0, 0]), float(t[0, 0])

    def solve(self, state=None, p_chip=None, interval_s=math.inf):
        one = np.ones((1, 1))
        phi = self._optics(self.shift0)[0]
        self.shift = np.full((1, 2), self.shift0)
        self.state = np.zeros((cr.CARRIER_STATE_ROW_COUNT, 1)) if state is None else state
        self.phi = [phi * one, phi * one]
        self.a = [self.a0 * one, self.a0 * one]
        self.eta = [self.eta0 * one, self.eta0 * one]
        optics.solver_ring_carriers(
            self.c, self.rows, self.lam, np.array([self.p_in[0, 0] if p_chip is None else p_chip]), self.p_in,
            np.array([self.ones]), np.array([self.v[0]]), np.array([self.v[1]]), self.shift, self.phi[0], self.phi[1],
            self.a[0], self.a[1], self.eta[0], self.eta[1], 0 * one, self.k2[0] * one, self.k2[1] * one,
            self.trt * one, np.zeros((1, 1), complex), self.state, interval_s)
        return self.state[:, 0]

    def independent(self, g_guess):
        """Pair rate from a scipy root: assume G, build the ring with the public functions, and compare."""
        r = self.c[0]
        rate = [cr.physics_carrier_sweep_out_rate(v, r[8], r[4], r[5], r[6]) for v in self.v]
        r_sw = (1 - self.ones) * rate[0] + self.ones * rate[1]
        lam_r, n_g = (self.rows[0, cr.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH],
                      self.rows[0, cr.RING_PARAMETER_COLUMN_GROUP_INDEX])
        hnu = H_PLANCK * C0 / LAM

        def power_at(g, a_tpa):
            nj, npas = g / (r[3] + r_sw), g / r[3]
            dn = da = 0.0
            for share, n in ((r[9], nj), (1 - r[9], npas)):
                i, l = physics_carrier_index_and_loss(n * 1e-6, n * 1e-6, warn=False) if n > 0 else (0.0, 0.0)
                dn, da = dn + share * r[2] * i, da + share * r[2] * l
            phi, trt = self._optics(self.shift0 + lam_r * dn / n_g)
            loss = -2 * math.log(self.a0) / self.length + da + a_tpa
            u = optics.physics_evaluate_exact_ring_response(phi, *self.k2, math.exp(-0.5 * loss * self.length), trt).u_cw
            return float(u) / trt * self.p_in[0, 0]

        def power_with_own_loss(g):
            top = power_at(g, 0.0)
            return brentq(lambda p: power_at(g, r[0] * p / r[1]) - p, 0.0, 1.01 * top, xtol=1e-16, rtol=1e-14)

        def gap(g):
            p = power_with_own_loss(g)
            return (0.5 * r[0] * p * p / r[1] + r[7] * p) / (hnu * r[1]) / g - 1.0
        return brentq(gap, 0.5 * g_guess, 2.0 * g_guess, xtol=1e-12 * g_guess, rtol=1e-13)


@pytest.mark.parametrize("p_in", [1e-4, 2.5e-3, 8e-3])
@pytest.mark.parametrize("x", [-1.0, 0.0, 1.5])
def test_solver_matches_an_independent_root(packed, ring_rows, p_in, x):
    """The pair rate of the relaxation solve equals a scipy root of the same balance at blue, zero and red detuning,
    with a residual at the solver's tolerance."""
    ring = _OneRing(packed, ring_rows, p_in, x)
    s = ring.solve()
    assert s[cr.CARRIER_STATE_ROW_RESIDUAL] <= cr.CARRIER_SOLVE_TOLERANCE
    assert s[cr.CARRIER_STATE_ROW_GENERATION] == pytest.approx(ring.independent(s[cr.CARRIER_STATE_ROW_GENERATION]), rel=1e-7)


def test_solver_converges_where_carriers_feed_back_strongly(packed, ring_rows):
    """A stiff case outside the device's range (100 ns lifetime, 20 mW, narrow ring): the carrier shift is a large part
    of a linewidth, and the solve still ends on a balanced state."""
    p = packed.copy()
    p[0, cr.CARRIER_COLUMN_RECOMBINATION_RATE] = 1e7
    for x in (-1.0, 0.0, 2.0):
        ring = _OneRing(p, ring_rows, 20e-3, x)
        s = ring.solve()
        assert s[cr.CARRIER_STATE_ROW_RESIDUAL] <= cr.CARRIER_SOLVE_TOLERANCE
        assert abs(s[cr.CARRIER_STATE_ROW_RESONANCE_SHIFT]) > 10e-12


def test_solver_writes_consistent_optical_inputs(packed, ring_rows):
    """The blue shift is the same at both data levels, the added loss is TPA plus FCA, and the heat share rises so that
    the added loss is all heat: eta alpha = eta_0 alpha_0 + added."""
    ring = _OneRing(packed, ring_rows, 5e-3)
    s = ring.solve()
    d = ring.shift[0] - ring.shift0
    assert d[0] == d[1] == pytest.approx(s[cr.CARRIER_STATE_ROW_RESONANCE_SHIFT], rel=1e-9)
    assert d[0] < 0
    base = -2 * math.log(ring.a0) / ring.length
    total = -2 * math.log(ring.a[0][0, 0]) / ring.length
    assert total - base == pytest.approx(s[cr.CARRIER_STATE_ROW_ADDED_LOSS], rel=1e-9)
    assert ring.eta[0][0, 0] * total == pytest.approx(ring.eta0 * base + s[cr.CARRIER_STATE_ROW_ADDED_LOSS], rel=1e-9)


def test_photocurrent_counts_the_collected_pairs(packed, ring_rows):
    """Strong reverse bias collects nearly every pair made under the junction, q f G A L. Forward bias past V_bi
    collects none. The bias heat is I V when both levels share one bias."""
    f, area = packed[0, cr.CARRIER_COLUMN_JUNCTION_FILL_FRACTION], packed[0, cr.CARRIER_COLUMN_MODE_AREA]
    ring = _OneRing(packed, ring_rows, 2.5e-3, v=(4.0, 4.0))
    s = ring.solve().copy()
    made = Q_E * f * area * ring.length * s[cr.CARRIER_STATE_ROW_GENERATION]
    assert 0.98 * made < s[cr.CARRIER_STATE_ROW_PHOTOCURRENT] < made
    assert s[cr.CARRIER_STATE_ROW_ELECTRICAL_HEAT] == pytest.approx(4.0 * s[cr.CARRIER_STATE_ROW_PHOTOCURRENT], rel=1e-12)
    forward = _OneRing(packed, ring_rows, 2.5e-3, v=(-1.5, -1.5)).solve()
    assert forward[cr.CARRIER_STATE_ROW_PHOTOCURRENT] == forward[cr.CARRIER_STATE_ROW_ELECTRICAL_HEAT] == 0.0
    # carriers that are not collected stay and shift the ring much further
    assert forward[cr.CARRIER_STATE_ROW_RESONANCE_SHIFT] < 2.0 * s[cr.CARRIER_STATE_ROW_RESONANCE_SHIFT] < 0


def test_reverse_bias_suppresses_the_carrier_shift(packed, ring_rows):
    """More reverse bias always leaves fewer carriers. The undoped part of the ring keeps its own, which sets a floor."""
    shift = [_OneRing(packed, ring_rows, 2.5e-3, v=(v, v)).solve()[cr.CARRIER_STATE_ROW_RESONANCE_SHIFT]
             for v in (-0.85, 0.0, 1.0, 3.0)]
    assert np.all(np.diff(shift) > 0) and shift[-1] < 0


def test_dark_and_unrecorded_rings(packed, ring_rows):
    """A dark bus clears the carriers. A lit bus whose ring input is not recorded yet (first tick after a warm start)
    keeps the restored ones."""
    lit = _OneRing(packed, ring_rows, 2.5e-3)
    state = lit.solve().copy().reshape(-1, 1)
    dark = _OneRing(packed, ring_rows, 0.0)
    held = dark.solve(state.copy(), p_chip=2.5e-3).copy()
    assert held[cr.CARRIER_STATE_ROW_RESONANCE_SHIFT] == pytest.approx(state[cr.CARRIER_STATE_ROW_RESONANCE_SHIFT, 0], rel=1e-9)
    cleared = dark.solve(state.copy(), p_chip=0.0)
    assert np.all(cleared == 0.0)
    assert dark.shift[0, 0] == dark.shift0


# ------------------------------------------------------------------------------------------------ the device and plant

def test_default_device_has_no_carriers():
    """The preset ships with the feature off, and the plant then holds a zero carrier state."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = params.io_load_device("lightmatter_2026_eight_ring_transmitter")
        pp = params.assembly_device_worlds(cfg, 1)
    assert cfg.helper_device_value("fidelity.nonlinear_optics") == "off"
    assert pp.carriers is None and pp.flags.nonlinear_optics == 0


def test_configuration_errors():
    """A junction monitor needs the carriers that supply it, a preset cannot leave its documented range, and
    pair-creating absorption cannot exceed the ring's heat-producing loss."""
    from types import SimpleNamespace

    from mrm.params.realization.carriers import _assembly_carriers
    with pytest.raises(RealizeError, match="needs fidelity.nonlinear_optics"):
        _realize("fidelity.nonlinear_optics=off", "ring.monitor.source=junction_photocurrent")
    with pytest.raises(params.ConfigError, match="outside its own range"):
        _realize("ring.carriers.recombination_lifetime_ns=0")
    pp = _realize()
    c = pp.carriers
    fields = {"two_photon_absorption_m_per_w": c.two_photon_absorption_m_per_w, "mode_area_um2": c.mode_area_m2,
              "index_weight_silicon": c.index_weight_silicon, "recombination_lifetime_ns": c.recombination_lifetime_s,
              "sweep_distance_um": c.sweep_distance_m, "photogeneration_loss_db_per_cm": c.photogeneration_loss_per_m}
    cfg = SimpleNamespace(helper_device_value=lambda key, default=None: "carriers")

    def assemble(**changed):
        """The packing step alone, so sampled values outside every preset range can be tried."""
        values = {**fields, **changed}
        inputs = SimpleNamespace(packing_field=lambda key, shape: values[key.rsplit(".", 1)[1]])
        return _assembly_carriers(cfg, inputs, pp.optics, pp.junction, pp.monitor, (1, 1))
    np.testing.assert_array_equal(assemble().packed, c.packed)
    with pytest.raises(RealizeError, match="exceeds the ring's heat-producing loss"):
        assemble(photogeneration_loss_db_per_cm=1.01 * pp.optics.alpha_heat_per_m)
    for name in ("mode_area_um2", "recombination_lifetime_ns", "sweep_distance_um"):
        with pytest.raises(RealizeError, match=f"{name} must be positive"):
            assemble(**{name: np.zeros((1, 1))})


def _steady(*ov, bias=1.05):
    """(plant, survey) of the one-ring bank settled at its own lock code."""
    cfg = engine._lightmatter_2026_config(*engine.ONE_RING, *engine.CLEAN, *ov)
    qs, code = engine._lock_code(cfg, bias)
    pl = engine._plant(cfg)
    engine._settle_on_upper_branch(pl, code)
    return pl, qs, code


@pytest.fixture(scope="module")
def locked():
    """The nominal ring locked with and without light-induced carriers."""
    return {"off": _steady(), "on": _steady(ON), "long": _steady(ON, "ring.carriers.recombination_lifetime_ns=10")}


def test_warm_start_holds_the_lock_with_carriers(locked):
    """The survey solves the same carriers as the plant: its heater code, applied open loop, keeps the ring on the
    survey's own target, also with a 10 ns lifetime where the shift is several pm."""
    for key in ("on", "long"):
        pl, qs, _ = locked[key]
        tr = pl.io_snapshot_physical_state()
        fwhm = engine._line_inputs(pl)["fwhm"]
        assert abs(tr.detuning_m[0, 0] - qs.detuning_target_m[0, 0, 0, 0]) < 0.02 * fwhm
        assert 10 * math.log10(tr.reloma[0, 0]) == pytest.approx(qs.reloma_db[0, 0, 0, 0], abs=0.05)


def test_nominal_magnitudes_support_the_default(locked):
    """At the nominal lock the carriers shift the ring by about 1 pm, below 0.2 % of its self-heating shift, and the
    junction delivers about 0.75 mA per watt on the bus. This is the evidence for leaving the feature off by default."""
    pl, _, _ = locked["on"]
    tr = pl.io_snapshot_physical_state()
    heat_shift = float(pl.pp.thermal.self_heating_gain_m_per_w[0, 0] * tr.p_abs_w[0, 0])
    assert -2e-12 < tr.carrier_shift_m[0, 0] < -0.3e-12
    assert abs(tr.carrier_shift_m[0, 0]) < 2e-3 * heat_shift
    assert 0.5e-3 < tr.i_junction_a[0, 0] / tr.p_in_w[0, 0] < 1.2e-3
    off = locked["off"][0].io_snapshot_physical_state()
    assert off.carrier_shift_m[0, 0] == off.i_junction_a[0, 0] == off.carrier_density_per_m3[0, 0] == 0.0


def test_junction_heat_reaches_the_thermal_model(locked):
    """The junction heat source of the plant is the I V heat here, because the quiet settings remove switching heat."""
    pl, _, _ = locked["on"]
    p_j = pl.S.ring_float[0, kernel.RF_PJ, 0]
    p_iv = pl.S.carriers[0, cr.CARRIER_STATE_ROW_ELECTRICAL_HEAT, 0]
    off = locked["off"][0].S.ring_float[0, kernel.RF_PJ, 0]
    assert p_iv > 1e-6
    assert p_j - off == pytest.approx(p_iv, rel=1e-6)


@pytest.mark.parametrize("ov, scenario", [
    ([], None), ([], "rich"), (["ring.monitor.source=junction_photocurrent"], None),
], ids=["open_loop", "every_scenario_path", "junction_monitor"])
def test_engines_agree_with_carriers(ov, scenario):
    """Compiled kernel against the reference engine on eight coupled rings and two sampled worlds. Every Truth field
    matches to rounding. The scenario case includes a dark laser gap, a bias step and traffic starting and stopping."""
    n = 300
    _, _, plant = parity._setup(n_ticks=n, ovr=[ON, *ov], scenario=parity._rich_scenario() if scenario else None)
    ref = parity.ReferenceEngine(plant)
    ref.physics_advance_ticks(n)
    plant.physics_advance_with_commands(None, n)
    traces = plant.io_recorded_traces()
    for f in parity.COMPARED:
        np.testing.assert_allclose(traces[f"{f}@1:last"]["value"], ref.helper_stacked_truth_field(f), rtol=1e-12,
                                   atol=1e-200, err_msg=f)
    np.testing.assert_array_equal(ref.obs_log[max(ref.obs_log)], plant.S.obs)
    assert np.any(traces["carrier_shift_m@1:last"]["value"] < -0.1e-12)
    assert plant.S.carriers[:, cr.CARRIER_STATE_ROW_RESIDUAL].max() <= cr.CARRIER_SOLVE_TOLERANCE


def test_junction_monitor_reads_the_photocurrent():
    """ring.monitor.source = junction_photocurrent: the monitor current is the ring's own photocurrent plus the dark
    current, and its codes rise with the light in the ring."""
    codes = {}
    for dbm in (8.0, 11.0):
        pl, _, _ = _steady(ON, "ring.monitor.source=junction_photocurrent", "ring.monitor.background_fraction=0",
                           f"laser.power_per_line_dbm={dbm}")
        tr = pl.io_snapshot_physical_state()
        dark = pl.S.ring_float[0, kernel.RF_I_DARK, 0]
        assert tr.i_monitor_a[0, 0] - dark == pytest.approx(tr.i_junction_a[0, 0], rel=1e-6)
        codes[dbm] = tr.i_junction_a[0, 0]
    assert codes[11.0] > 1.9 * codes[8.0]


def test_preset_coefficients_agree_with_the_material_library(packed):
    """The device's two-photon coefficient is the same central value that mrm.materials keeps for the power bound."""
    from mrm.materials import physics_two_photon_absorption
    assert packed[0, cr.CARRIER_COLUMN_TWO_PHOTON_COEFFICIENT] == pytest.approx(physics_two_photon_absorption(), rel=1e-12)


def test_failed_solves_are_counted_and_reported(packed, ring_rows, monkeypatch, locked):
    """A solve that runs out of passes raises its ring's counter, and io_run_diagnostics reports the sum. The nominal
    run has none. The uncompiled solver is used so the pass limit can be lowered."""
    monkeypatch.setattr(cr, "CARRIER_SOLVE_MAX_PASSES", 2)
    monkeypatch.setattr(optics, "solver_ring_carriers", cr.solver_ring_carriers.py_func)
    ring = _OneRing(packed, ring_rows, 8e-3)
    state = ring.solve().copy()
    assert state[cr.CARRIER_STATE_ROW_FAILED_SOLVES] == 1
    assert state[cr.CARRIER_STATE_ROW_RESIDUAL] > cr.CARRIER_SOLVE_TOLERANCE
    plant = locked["on"][0]
    assert plant.io_run_diagnostics()["carriers_not_converged"].tolist() == [0]


def test_one_world_taken_from_a_batch_keeps_its_carriers():
    """PlantParams selection slices the carrier record, so a single sampled bank reruns with its own
    constants."""
    _, _, plant = parity._setup(B=3, n_ticks=1, ovr=[ON])
    one = plant.pp.helper_select_world(1)
    assert one.carriers.packed.shape == (1, *plant.pp.carriers.packed.shape[1:])
    np.testing.assert_array_equal(one.carriers.packed[0], plant.pp.carriers.packed[1])
    np.testing.assert_array_equal(one.carriers.mode_area_m2[0], plant.pp.carriers.mode_area_m2[1])


def test_long_steps_follow_one_microsecond_steps():
    """The auto step policy advances up to 64 ticks at once. Under a slow base-temperature ramp it follows the fixed
    1 us steps with carriers on: detuning within 0.3 pm and photocurrent within 0.1 %."""
    from mrm.scenarios import generators
    cfg = engine._lightmatter_2026_config(*engine.ONE_RING, *engine.CLEAN, ON, "controller_interface.update_rate_hz=10000.0")
    _, code = engine._lock_code(cfg)
    out = {}
    for policy in ("fixed", "auto"):
        sc = engine._scenario_plus(cfg, generators.assembly_linear_table("thermal.t_base_k", [0.0, 1.5e-3, 4.5e-3], [0.0, 0.0, 0.6]))
        pl = engine._plant(cfg, sc, record=[("detuning_m", 100, "mean"), ("i_junction_a", 100, "last")], n_rec=4500,
                           substep_policy=policy)
        engine._settle_on_upper_branch(pl, code, n_up=300, n_ramp=300, n_hold=900)
        pl.physics_advance_with_commands(None, 3000)
        out[policy] = (pl.io_recorded_traces(), pl.io_run_diagnostics())
    assert int(out["auto"][1]["substeps"][0]) < 0.6 * int(out["fixed"][1]["substeps"][0])
    fixed, auto = (out[k][0] for k in ("fixed", "auto"))
    d = [t["detuning_m@100:mean"]["value"][15:, 0, 0] for t in (fixed, auto)]
    i = [t["i_junction_a@100:last"]["value"][15:, 0, 0] for t in (fixed, auto)]
    assert np.max(np.abs(d[0] - d[1])) < 0.3e-12
    np.testing.assert_allclose(i[1], i[0], rtol=1e-3)
