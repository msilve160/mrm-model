"""Checks the electrical crosstalk between the rings of a bank (array.heater_ground_resistance_ohm and
array.neighbour_drive_coupling).

Read this first
---------------
Heater return current through a shared ground lowers every junction bias, and the data of adjacent rings close each ring's
two data levels. Both are off in the preset. The first tests check the two equations. The rest run the bank: both engines
agree, the junction voltages move by the closed-form amounts, and the lock survey finds the same state as the plant.
"""
from __future__ import annotations

import numpy as np
import pytest
import test_engine_physics as engine
import test_kernel_parity as parity

from mrm.plant import electrical
from mrm.sim import kernel
from mrm.sim.steady_state import solver_locked_steady_state

GROUND = "array.heater_ground_resistance_ohm"
DRIVE = "array.neighbour_drive_coupling"
CARRIERS = "fidelity.nonlinear_optics=carriers"


def test_shared_ground_drop_sums_every_heater():
    """V = R sum(I), and separate grounds drop nothing."""
    current = np.array([4e-3, 0.0, 6e-3])
    assert electrical.physics_shared_ground_voltage_drop(current, 1.5) == pytest.approx(15e-3, rel=1e-14)
    assert electrical.physics_shared_ground_voltage_drop(current, 0.0) == 0.0


def test_neighbours_close_both_levels():
    """Three rings: the middle one loses c (V_left + V_right) of swing, the end ones c V_middle, the mean bias stays, an
    idle neighbour couples nothing, and a closed eye stops at zero swing."""
    swing = np.array([1.0, 1.2, 1.4])

    def close(c, enable):
        lo, hi = 2.0 - swing / 2, 2.0 + swing / 2
        electrical.physics_close_levels_by_neighbour_drive(swing, np.asarray(enable, float), c, lo, hi)
        np.testing.assert_allclose(0.5 * (lo + hi), 2.0, rtol=1e-14)
        return hi - lo
    np.testing.assert_allclose(close(0.1, [1, 1, 1]), [1.0 - 0.12, 1.2 - 0.24, 1.4 - 0.12], rtol=1e-13)
    np.testing.assert_allclose(close(0.1, [0, 1, 0]), [1.0 - 0.12, 1.2, 1.4 - 0.12], rtol=1e-13)
    np.testing.assert_allclose(close(0.5, [1, 1, 1])[1], 0.0, atol=1e-15)
    np.testing.assert_allclose(close(0.0, [1, 1, 1]), swing, rtol=1e-14)


def test_preset_has_no_crosstalk():
    """The preset states both values as zero, so a default device keeps electrically separate rings."""
    cfg = engine._lightmatter_2026_config()
    assert cfg.helper_device_value(GROUND) == 0.0 and cfg.helper_device_value(DRIVE) == 0.0
    pl = engine._plant(cfg)
    assert np.all(pl.P.xt_ground_r == 0.0) and np.all(pl.P.xt_drive_frac == 0.0)


@pytest.mark.parametrize("ov", [[], [CARRIERS]], ids=["plain", "with_carriers"])
def test_engines_agree_with_crosstalk(ov):
    """Compiled kernel against the reference engine with both couplings, on eight rings and two sampled worlds, through a
    scenario where traffic starts and stops."""
    n = 300
    _, _, plant = parity._setup(n_ticks=n, ovr=[f"{GROUND}=1.0", f"{DRIVE}=0.1", *ov], scenario=parity._rich_scenario())
    ref = parity.ReferenceEngine(plant)
    ref.physics_advance_ticks(n)
    plant.physics_advance_with_commands(None, n)
    traces = plant.io_recorded_traces()
    for f in parity.COMPARED:
        np.testing.assert_allclose(traces[f"{f}@1:last"]["value"], ref.helper_stacked_truth_field(f), rtol=1e-12,
                                   atol=1e-200, err_msg=f)
    np.testing.assert_array_equal(ref.obs_log[max(ref.obs_log)], plant.S.obs)


@pytest.fixture(scope="module")
def two_rings():
    """Rings, survey and settled plant of a quiet two-ring bank, for separate rings and for each coupling."""
    out = {}
    for name, extra in {"none": [], "ground": [f"{GROUND}=2.0"], "drive": [f"{DRIVE}=0.1"]}.items():
        cfg = engine._lightmatter_2026_config(*engine.TWO_RINGS, *engine.CLEAN, "ring.bias_dac.bits=16", *extra)
        survey = solver_locked_steady_state(cfg, ambient_c=[25.0], bias_v=[1.05])
        plant = engine._plant(cfg, heater_code=survey.heater_code[0, 0, 0].astype(np.int64))
        plant.physics_advance_with_commands(None, 300)
        out[name] = (survey, plant)
    return out


def test_junction_voltages_move_by_the_closed_form(two_rings):
    """In the running plant the ground drop is R sum(I_H) at both levels, and coupling takes c V_pp from the swing while the
    switching heat still sees the full driven swing."""
    def rows(name):
        r = two_rings[name][1].S.ring_float[0]
        return r[kernel.RF_V_LO], r[kernel.RF_V_HI], r[kernel.RF_SWING_V], r[kernel.RF_HE_I]
    lo, hi, swing, _ = rows("none")
    lo_g, hi_g, swing_g, current = rows("ground")
    assert current.sum() > 1e-3
    np.testing.assert_allclose([lo - lo_g, hi - hi_g], 2.0 * current.sum(), rtol=1e-3)
    np.testing.assert_allclose(swing_g, swing, rtol=1e-12)
    lo_d, hi_d, swing_d, _ = rows("drive")
    np.testing.assert_allclose(hi_d - lo_d, (hi - lo) - 0.1 * swing[::-1], rtol=1e-12)
    np.testing.assert_allclose(swing_d, swing, rtol=1e-12)


def test_survey_includes_the_crosstalk(two_rings):
    """The lock survey sees the lost bias as a moved resonance, which the heater has to make up, and the lost swing as a
    smaller modulation amplitude."""
    none, ground, drive = (two_rings[k][0] for k in ("none", "ground", "drive"))
    assert np.all(np.abs(ground.p_heater_w - none.p_heater_w) > 1e-6)
    lost_db = none.reloma_db[0, 0, 0] - drive.reloma_db[0, 0, 0]
    np.testing.assert_allclose(lost_db, -10 * np.log10(0.9), atol=0.15)


@pytest.mark.parametrize("extra", [f"{GROUND}=2.0", f"{DRIVE}=0.1"])
def test_surveyed_code_holds_the_lock_with_crosstalk(extra):
    """The survey and the plant agree: the surveyed heater code, applied open loop, holds a ring at the surveyed detuning
    and modulation amplitude."""
    cfg = engine._lightmatter_2026_config(*engine.TWO_RINGS, *engine.CLEAN, extra)
    survey, _ = engine._lock_code(cfg)
    code = survey.heater_code[0, 0]
    plant = engine._plant(cfg)
    # start above the lock code and ramp down to it, as engine._settle_on_upper_branch does for one ring
    for scale in (*np.full(10, 1.3), *np.linspace(1.3, 1.0, 30), *np.ones(10)):
        plant.physics_advance_with_commands({"tx.heater": (code * scale).astype(np.int64)}, 30)
    # heat from the other ring's heater arrives over milliseconds
    plant.physics_advance_with_commands({"tx.heater": code.astype(np.int64)}, 40000)
    truth = plant.io_snapshot_physical_state()
    fwhm = engine._line_inputs(plant)["fwhm"]
    np.testing.assert_allclose(truth.detuning_m[0], survey.detuning_target_m[0, 0, 0], atol=0.03 * np.max(fwhm))
    np.testing.assert_allclose(10 * np.log10(truth.reloma[0]), survey.reloma_db[0, 0, 0], atol=0.08)
