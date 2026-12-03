"""Checks for the lateral-model fixes: DATCOM wing yaw damping, high-wing height,
inertia axes, fin sizing without the tail-volume floor (roll-entry sideslip),
site wind (crosswind + penetration) and the engine-out throttle policy.
Run from design/:   .venv/bin/python -m pytest conceptual-design/tests -q
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from atmosphere import G0  # noqa: E402
from parameters import P  # noqa: E402


@pytest.fixture(scope="module")
def design():
    """The committed design point re-evaluated with the current models."""
    import conceptual
    r, _ = conceptual._load_design_point()
    assert r.ok
    return r


# ---------------------------------------------------------------- 1. wing yaw damping (DATCOM 7.4.2.1 form)
def test_wing_yaw_damping_strip_parameters_and_wing_drag_only(design):
    import dynamics
    d = design.detail
    g, aero, lo = d["geom"], d["aero"], d["perf"]["loiter"]
    yd = dynamics.wing_yaw_damping(g, aero, lo["CL"], lo["V"])
    lam = g.wing.taper
    assert yd["Cnr_CD0"] == pytest.approx(-(1 + 3 * lam) / (6 * (1 + lam)), rel=0.01)   # -1/3 rectangular
    assert yd["Cnr_CL2"] < 0 and yd["Cnr_wing"] < 0
    assert yd["Cnr_wing"] == pytest.approx(yd["Cnr_CL2"] * lo["CL"] ** 2 + yd["Cnr_CD0"] * yd["CD0_wing"])
    # elliptic-wing limit of the lift term: -1/(4 pi A e) order of magnitude
    assert 0.5 < yd["Cnr_CL2"] / (-1 / (4 * math.pi * g.AR * aero.e)) < 2.0
    # fuselage / gear drag acts on the centreline: no effect on the wing's yaw damping
    with P.override(q_fuselage=2.0, q_gear=3.0):
        yd2 = dynamics.wing_yaw_damping(g, aero, lo["CL"], lo["V"])
    assert yd2["Cnr_wing"] == pytest.approx(yd["Cnr_wing"], rel=1e-9)
    c = d["dynamics"]["cases"]["loiter"]["derivatives"]
    assert c["Cnr"] < c["Cnr_wing"] < 0                       # fin dominates, wing adds damping


# ---------------------------------------------------------------- 2. high wing at its real height
def test_wing_body_dihedral_uses_wing_on_top_of_fuselage(design):
    import lateral
    g = design.detail["geom"]
    z = lateral.wing_height_above_centreline(g)
    assert z == pytest.approx(g.fus_h / 2 + 0.5 * g.wing.t_c * g.wing.c_root)
    bd = lateral.body_derivatives(g, 0.0)
    expect = 1.2 * math.sqrt(g.AR) * (-z / g.b) * (2 * g.fus_d_eq / g.b)
    assert bd["cl_beta_height"] == pytest.approx(expect)
    old = 1.2 * math.sqrt(g.AR) * (-(g.fus_h / 2) / g.b) * (2 * g.fus_d_eq / g.b)
    assert bd["cl_beta_height"] < old < 0                     # more effective dihedral than the old z = h/2
    # fin root on the tail cone: between the centreline and the fuselage top
    assert 0 < lateral.fin_root_height(g) < g.fus_h / 2


# ---------------------------------------------------------------- 3. inertia axes
def test_inertia_fin_height_enters_ixx_not_izz(design):
    import dynamics
    d = design.detail
    g, bal, a = d["geom"], d["balance"], d["controls"]["aileron"]
    items = [dict(it) for it in bal["items"]]
    Ixx0, Izz0 = dynamics.inertia(g, items, bal["x_cg"], a)
    fin = next(it for it in items if it["name"] == "fin")
    dm = fin["m"]
    fin["m"] *= 2
    Ixx1, Izz1 = dynamics.inertia(g, items, bal["x_cg"], a)
    assert Izz1 - Izz0 == pytest.approx(dm * (fin["x"] - bal["x_cg"]) ** 2, rel=1e-9)   # no z^2 in Izz
    assert Ixx1 > Ixx0                                        # the fin's height adds roll inertia
    Iyy = dynamics.inertia(g, items, bal["x_cg"], axes="y")
    assert Iyy > 0 and Izz0 > Ixx0 > 0


# ---------------------------------------------------------------- 4. fin floor switch + roll-entry bound
def sizing_roll_entry_active():
    import sizing
    return sizing.roll_entry_active()


def test_fin_sized_by_modelled_requirements_not_tail_volume(design):
    import dynamics
    d = design.detail
    g, dy = d["geom"], d["dynamics"]
    assert P.vtail_volume_floor is False
    assert g.vtail.S == pytest.approx(g.sv_engine_out)       # no Raymer floor
    # the fin = the larger of the engine-out need and the roll-entry need (converged loop)
    assert g.vtail.S == pytest.approx(max(d["lateral"]["sv_needed"], dy["sv_roll_entry"]), rel=2e-3)
    bal = d["balance"]
    args = (g, d["aero"], d["perf"], d["atm"], design.m, bal["items"], bal["x_cg"], d["lateral"]["rudder_cf"],
            d["controls"]["aileron"], g.dihedral_deg)
    if not sizing_roll_entry_active():
        assert dy["sv_roll_entry"] == 0.0 and g.vtail.S == pytest.approx(d["lateral"]["sv_needed"], rel=2e-3)
        return
    S_min, _ = dynamics.fin_min_roll_entry(*args)
    # a smaller fin -> larger roll-entry sideslip (less weathercock stiffness against adverse yaw)
    base = dynamics._base(g, d["aero"], d["perf"], d["atm"], design.m, bal["items"], bal["x_cg"],
                          d["lateral"]["rudder_cf"], d["controls"]["aileron"])
    m_now = min(c["margin_roll_entry"] for c in dynamics._modes_at(base, design.m, d["atm"], g, g.dihedral_deg)
                ["cases"].values())
    assert S_min == pytest.approx(g.vtail.S, rel=0.02) or m_now > 0
    assert 0 < S_min < 2 * g.sv_volume


def test_roll_entry_sideslip_grows_as_the_fin_shrinks(design):
    import dynamics
    import lateral
    d = design.detail
    g, bal, a = d["geom"], d["balance"], d["controls"]["aileron"]
    Ixx, Izz = dynamics.inertia(g, bal["items"], bal["x_cg"], a)
    lo = d["perf"]["loiter"]
    out = []
    for k in (1.0, 0.6, 0.3):
        lm = lateral.LateralModel(g, d["atm"], lo["V"], lo["CL"], d["lateral"]["rudder_cf"], a, S_v=k * g.vtail.S,
                                  e=d["aero"].e, dihedral_deg=g.dihedral_deg)
        der = dynamics.lateral_derivatives(lm, g, d["aero"], lo["CL"], lo["CD"], g.dihedral_deg)
        der.update(Cl_da=lm.cl_a, Cn_da=lm.cn_a)
        out.append(dynamics.roll_entry(der, design.m, Ixx, Izz, d["atm"].rho, lo["V"], g.S, g.b, "B"))
    assert out[0]["dbeta_deg"] < out[1]["dbeta_deg"] < out[2]["dbeta_deg"]
    assert out[0]["k"] == pytest.approx(1.0, abs=0.05)        # step sized to just meet the roll requirement


def test_fin_bounded_without_engine_out_sizing(design):
    """With engine-out sizing off nothing used to size the fin but the floor; the roll-entry
    requirement now keeps it finite and Cn_beta positive."""
    import sizing
    r = design
    with P.override(engine_out_sizing=False):
        r2 = sizing.evaluate(r.x, r.combo)
    g2 = r2.detail["geom"]
    assert r2.ok and g2.vtail.S > 0.2 * g2.sv_volume
    assert r2.cons["roll_entry_sideslip"] > -0.01 and r2.cons["cn_beta"] > 0


# ---------------------------------------------------------------- 5. site wind
def test_log_wind_profile_and_crosswind_points(design):
    import lateral
    assert lateral.wind_at(10.0) == pytest.approx(P.site_wind_10m_ms)
    z0 = P.wind_z0_m
    assert lateral.wind_at(1.0) == pytest.approx(P.site_wind_10m_ms * math.log(1 / z0) / math.log(10 / z0))
    assert lateral.peak_wind_at(120.0) > lateral.wind_at(120.0) > lateral.wind_at(10.0)
    d = design.detail
    xw = d["lateral"]["crosswind"]
    Vsl = d["perf"]["V_s_landing"]
    dc, td = xw["points"]["decrab"], xw["points"]["touchdown"]
    assert dc["V"] == pytest.approx(P.approach_speed_ratio * Vsl)
    assert td["V"] == pytest.approx(P.v_touchdown_ratio * Vsl)
    for p in (dc, td):                                        # site wind at that height, floored at 0.2 V_SO
        assert p["V_crosswind"] == pytest.approx(max(lateral.wind_at(p["z"]), P.crosswind_ratio * Vsl))
    assert dc["V_crosswind"] > P.crosswind_ratio * Vsl         # the site governs at the decrab height
    with P.override(site_wind_10m_ms=0.0):                   # calm site -> the 23.233 floor
        x0 = lateral.crosswind_trim(d["geom"], d["aero"], d["atm"], Vsl, d["controls"]["aileron"],
                                    d["lateral"]["rudder_cf"], design.m * G0)
    assert x0["V_crosswind"] == pytest.approx(P.crosswind_ratio * Vsl)


def test_wind_penetration_constraint(design):
    import lateral
    d = design.detail
    wp = d["lateral"]["wind"]
    V = d["perf"]["loiter"]["V"]
    assert wp["U_peak"] == pytest.approx(lateral.peak_wind_at(P.climb_altitude_m))
    assert design.cons["wind_penetration"] == pytest.approx(min(V / wp["U_peak"] - 1, 1.0))
    with P.override(site_wind_10m_ms=2 * V):
        assert lateral.wind_penetration(V)["margin"] < 0


# ---------------------------------------------------------------- throttle policy (option c)
def test_full_throttle_in_normal_operation(design):
    """Full throttle, unless that overloads the motor or battery: then the FC/ESC current limit holds the
    rated current (sizing.current_limit_cap) - never a performance cap below it."""
    assert P.throttle_policy == "full"
    d = design.detail
    cap = d["throttle_cap"]
    assert d["pt"].cap == pytest.approx(cap, rel=1e-4)       # (last-iteration under-relaxation)
    k = max(d["perf"]["I_motor_max"] / d["pt"].motor.imax, d["perf"]["I_batt_max"] / d["battery"].i_max)
    if cap < 1.0:
        assert k == pytest.approx(1.0, abs=2e-3)          # held at the rating
    else:
        assert k <= 1.0 + 1e-6


def test_engine_out_throttle_meets_oei_gradient_and_sizes_the_fin(design):
    import lateral
    d = design.detail
    g, a, cf = d["geom"], d["controls"]["aileron"], d["lateral"]["rudder_cf"]
    W = design.m * G0
    oei = d["lateral"]["oei"]
    t = oei["throttle"]
    assert 0.15 < t <= 1.0
    if oei["gradient_full_throttle"] >= P.oei_climb_gradient_min:
        assert oei["meets_gradient"] and oei["gradient"] >= P.oei_climb_gradient_min - 1e-6
        if t < 1.0:                                           # smallest: a bit less throttle fails
            g_less, _ = lateral.oei_climb(g, d["aero"], d["pt"], d["perf"], d["atm"], W, a, cf, t - 0.01)
            assert g_less < P.oei_climb_gradient_min
    eo = d["lateral"]["engine_out"]
    assert eo["throttle"] == pytest.approx(t) and eo["throttle_eo"] == pytest.approx(t)
    T1 = float(np.interp(eo["V"], lateral.V_GRID, lateral.one_motor_thrust(d["pt"], t)))
    assert eo["T_one"] == pytest.approx(T1)
    assert eo["ratio"] <= 1.0 + 1e-3                          # the fin holds the t_eo thrust at V_mc
    # holding full throttle on one motor needs a bigger fin than t_eo
    full = lateral.engine_out_trim(g, d["aero"], d["pt"], d["atm"], d["perf"]["V_s"], a, cf, W, throttle=1.0)
    assert full["yaw_moment"] > eo["yaw_moment"] and full["ratio"] > eo["ratio"]
    assert eo["CD_trim"] > 0
