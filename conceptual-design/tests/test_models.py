"""Verification checks for the conceptual sizing models.
Run from design/:   .venv/bin/python -m pytest conceptual-design/tests -q
"""
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requirements  # noqa: E402,F401
from aerodynamics import cf_flat_plate, lift_slope_3d, oswald_inviscid  # noqa: E402
from atmosphere import G0, isa  # noqa: E402
from catalog import airfoil, battery_families, motors, props, real_batteries  # noqa: E402
from mission import ground_roll_landing, ground_roll_takeoff  # noqa: E402
from parameters import P  # noqa: E402
from propulsion import (V_GRID, Powertrain, bmf_climb, bmf_loiter,  # noqa: E402
                        bmf_specified_endurance)


# ---------------------------------------------------------------- atmosphere
def test_isa_sea_level_and_1000m():
    a = isa(0.0, 0.0)
    assert a.rho == pytest.approx(1.2250, abs=1e-4)
    assert a.T == pytest.approx(288.15)
    assert a.mu == pytest.approx(1.789e-5, rel=1e-3)
    b = isa(1000.0, 0.0)
    assert b.p == pytest.approx(89874.6, rel=1e-4)       # ISA table
    assert b.rho == pytest.approx(1.1117, rel=1e-3)


# ---------------------------------------------------------------- image BMF equations
def test_bmf_equations_reproduce_first_hand_calc():
    """Same inputs as the first version of conceptual.py (hand-checked)."""
    assert bmf_loiter(0.5, 54.0, 10.0, 150.0, 0.52, 0.8) == pytest.approx(0.1179, abs=2e-4)
    assert bmf_climb(120.0, 11.4, 2.5, 8.66, 150.0, 0.52, 0.8) == pytest.approx(0.0080, abs=1e-4)
    assert bmf_specified_endurance(30 / 3600, 0.125, 1.0, 150.0, 0.8, 0.8) == pytest.approx(0.0109, abs=1e-4)


def test_bmf_climb_equals_energy_balance():
    """Climb BMF must equal W h (1 + D V/(W Vv)) / eta, i.e. potential energy plus
    drag work over the climb time, divided by usable battery energy."""
    m, h, V, Vv, LD, U, eta, K = 1.0, 120.0, 12.0, 3.0, 9.0, 160.0, 0.5, 0.8
    E = m * G0 * h * (1 + V / (Vv * LD)) / eta / 3600          # Wh
    assert bmf_climb(h, V, Vv, LD, U, eta, K) == pytest.approx(E / (U * K * m), rel=1e-9)


# ---------------------------------------------------------------- aerodynamics
def test_skin_friction_limits():
    long_L = 100.0      # no roughness cutoff
    assert cf_flat_plate(1e5, long_L) == pytest.approx(1.328 / math.sqrt(1e5), rel=1e-9)
    turb = 0.455 / math.log10(1e7) ** 2.58 - 1700 / 1e7
    assert cf_flat_plate(1e7, long_L) == pytest.approx(turb, rel=1e-9)
    # roughness cutoff (Raymer 12.28) raises Cf on a short, rough part
    with P.override(roughness_k_m=1e-3):
        assert cf_flat_plate(1e7, 0.5) > turb


def test_oswald_inviscid_reasonable():
    e = oswald_inviscid(8.0, 0.45, 0.0, 1.0)
    assert 0.97 < e <= 1.0            # near-elliptic taper -> ~1
    assert oswald_inviscid(8.0, 1.0, 0.0, 1.0) < e      # rectangular is worse


def test_airfoil_polars_sane():
    af = airfoil("e387")
    assert 1.0 < float(af.clmax(2e5)) < 1.45
    assert 0.006 < float(af.cd(0.5, 2e5)) < 0.016
    assert float(af.cd(0.5, 5e4)) > float(af.cd(0.5, 3e5))   # low-Re penalty
    assert 5.5 < float(af.cl_alpha(2e5)) < 7.5


# ---------------------------------------------------------------- propulsion
def test_prop_reproduces_apc_table_point():
    p = props()["APC 10x7E"]
    ct, cp = p.coeffs(1000.0, 0.0)                 # first row of PER3_10x7E.dat
    assert float(ct) == pytest.approx(0.1197, abs=1e-4)
    assert float(cp) == pytest.approx(0.0625, abs=1e-4)


def test_motor_model_matches_three_constant_efficiency():
    m = motors()["Cobra C-2217/20"]
    batt = battery_families()[0].make(30.0)
    pt = Powertrain(m, props()["APC 10x5E"], batt, 1.2, 0.0)
    n = np.array([100.0, 150.0])                   # rev/s
    Q = np.array([0.05, 0.10])                     # N m
    I, Vm = pt._motor_state(n, Q * 2 * np.pi * n)
    eta = Q * 2 * np.pi * n / (Vm * I)
    eta_theory = (1 - m.io_at(2 * np.pi * n) / I) * (1 - I * m.rm / Vm)     # Io at the operating speed
    assert np.allclose(eta, eta_theory, rtol=1e-9)


def test_powertrain_required_thrust_is_delivered():
    m = motors()["Cobra C-2814/16"]
    b = battery_families()[1].make(60.0)
    pt = Powertrain(m, props()["APC 10x7E"], b, 1.2, 10.0)
    T_req = np.full(V_GRID.shape, 2.0)
    r = pt.required(T_req)
    i = int(np.searchsorted(V_GRID, 12.0))
    assert r["ok"][i]
    # thrust power / shaft power is the prop efficiency, and it is physical
    assert 0.3 < r["eta_prop"][i] < 0.85
    assert 0.4 < r["eta_b2s"][i] < 0.95
    assert r["P_chem"][i] > r["P_shaft"][i] / 0.95


# ---------------------------------------------------------------- ground rolls vs closed form
class _NoDragAero:
    def __init__(self, rho):
        self.atm = SimpleNamespace(rho=rho)
        self.S = 0.3

    def drag(self, CL, V, ground=False, config="clean", thrust=None):
        return np.zeros_like(np.asarray(V, float)), {}


def test_takeoff_roll_matches_closed_form():
    """Constant thrust, no drag, CL_g = 0: s = V^2 / (2 g (T/W - mu)) + V t_rot."""
    W, T, mu, V_lo = 10.0, 4.0, 0.1, 10.0
    ft = dict(T=np.full(V_GRID.shape, T), P_chem=np.zeros(V_GRID.shape),
              P_shaft=np.zeros(V_GRID.shape), v_term=np.ones(V_GRID.shape))
    pt = SimpleNamespace(full_throttle=lambda: ft, p_av_term=0.0, batt=SimpleNamespace(v_nom=1.0))
    s = ground_roll_takeoff(_NoDragAero(1.2), pt, W, 0.0, V_lo, mu)["s"]
    expected = V_lo ** 2 / (2 * G0 * (T / W - mu)) + V_lo * P.rotation_time_s
    assert s == pytest.approx(expected, rel=2e-3)


def test_landing_roll_matches_closed_form():
    """No brakes, no drag: s = V^2 / (2 mu g)."""
    s = ground_roll_landing(_NoDragAero(1.2), 10.0, 0.0, 11.0, 0.05)
    assert s == pytest.approx(11.0 ** 2 / (2 * 0.05 * G0), rel=2e-3)


# ---------------------------------------------------------------- full sizing loop
def test_sizing_loop_converges_and_balances():
    import sizing
    fam = [f for f in battery_families() if f.name == "LiPo 3S"][0]
    c = sizing.Combo("e387", "foam_glass", "Cobra C-2204/40", "APC 6x4E", family=fam)
    r = sizing.evaluate((0.14, 7.5, 2.6), c)
    assert r.ok and r.cons["converged"] == 0.0
    assert sum(r.detail["masses"].values()) == pytest.approx(r.m, abs=2e-4)
    b = r.detail["bmf"]
    # continuous battery is sized exactly to the mission
    assert r.detail["battery"].mass_kg == pytest.approx(b["battery_mass_required"], rel=2e-3)
    # loiter BMF from the image equation == loiter energy from the powertrain model
    lo, batt = r.detail["perf"]["loiter"], r.detail["battery"]
    e_lo = b["loiter"] * batt.u_wh_kg * batt.k * r.m          # Wh (propulsion chemical)
    assert e_lo == pytest.approx(lo["P_chem_prop"] * P.endurance_min * (1 + P.endurance_design_margin) / 60, rel=1e-3)


def test_performance_is_continuous_in_design_variables():
    """Regression: loiter speed used to snap to the 0.25 m/s grid when the
    1.2 V_stall bound was active, so rounding the design variables changed the
    landing roll by ~2.5%. Tiny input changes must give tiny output changes."""
    import sizing
    from catalog import real_batteries
    b = {x.name: x for x in real_batteries()}["Gens Ace Soaring 3S 2200 20C"]
    c = sizing.Combo("sd7062", "foam_glass", "Cobra C-2204/40", "APC 6x4E", battery=b)
    x = (0.08722, 5.64329, 2.51178)
    outs = []
    for k in (1.0, 1 + 3e-6, 1 - 3e-6):
        r = sizing.evaluate((x[0] * k, x[1], x[2]), c)
        p = r.detail["perf"]
        outs.append((p["loiter"]["V"], p["s_landing"], r.detail["bmf"]["loiter_max_min"]))
    for o in outs[1:]:
        assert abs(o[0] - outs[0][0]) < 1e-3
        assert abs(o[1] - outs[0][1]) < 0.05
        assert abs(o[2] - outs[0][2]) < 0.01


# ---------------------------------------------------------------- lifting line
def _ll_config(AR, kind, taper=1.0, twist_deg=0.0):
    from aerodynamics import LiftingLine, WingConfig
    b = 1.0
    S = b * b / AR
    if kind == "ellipse":
        cf = lambda y: 4 * S / (math.pi * b) * np.sqrt(np.maximum(1 - (2 * np.asarray(y) / b) ** 2, 1e-12))
    else:
        cr = 2 * S / (b * (1 + taper))
        cf = lambda y: cr * (1 - (1 - taper) * 2 * np.abs(np.asarray(y)) / b)
    ll = LiftingLine(b, S, cf, N=24)
    tw = -math.radians(twist_deg) * 2 * ll.y / b
    return WingConfig(ll, np.full(ll.N, 2 * math.pi), np.zeros(ll.N), tw, np.linspace(0.01, 0.49, 12))


def test_lifting_line_classical_results():
    w = _ll_config(6, "ellipse")
    assert w.e == pytest.approx(1.0, abs=1e-4)
    assert w.CLa == pytest.approx(2 * math.pi * 6 / 8, rel=1e-4)          # 2 pi AR / (AR + 2)
    w = _ll_config(6, "taper", 1.0)
    assert w.e == pytest.approx(0.95, abs=0.01)                          # Glauert, rectangular AR 6
    assert w.CLa == pytest.approx(4.5, abs=0.1)
    # agrees with the Nita & Scholz / Hoerner span efficiency used before
    for tp in (0.4, 0.6, 1.0):
        assert _ll_config(7.5, "taper", tp).e == pytest.approx(oswald_inviscid(7.5, tp, 0, 1), abs=0.01)


def test_washout_unloads_tip_and_is_only_right_at_one_cl():
    w0, w4 = _ll_config(7, "taper", 0.6, 0.0), _ll_config(7, "taper", 0.6, 4.0)
    assert w4.lb[-1] < w0.lb[-1]                    # less basic lift at the tip
    assert w4.e == pytest.approx(w0.e, rel=1e-9)     # additional loading is unchanged
    # taper 0.6 is tip-heavy vs. elliptic: washout HELPS at high CL ...
    assert w4.cdi(0.8) < w0.cdi(0.8)
    # ... but costs induced drag at low CL (twist is only "right" at one CL)
    assert w4.cdi(0.0) > w0.cdi(0.0) + 1e-5


# ---------------------------------------------------------------- control surfaces
def test_flap_section_physics():
    import controls as C
    re = 110000
    d = C.max_usable_deflection("sd7062", 0.25, re, 40)
    assert 8 <= d <= 30                               # trusted range is limited
    pr = C.FlapSection("sd7062", 0.25, d).props(re)
    assert pr["d_alpha0"] < 0                          # flap down = more camber
    assert pr["d_clmax"] > 0
    assert pr["d_cm0"] < 0                             # more nose-down moment
    tau = -math.degrees(pr["d_alpha0"]) / d           # flap effectiveness
    assert 0.25 < tau < 0.75                          # thin-airfoil theory ~0.6 at cf 0.25, less when large


def test_roll_helix_grows_with_aileron_span():
    import sizing
    b = {x.name: x for x in real_batteries()}["Gens Ace Soaring 3S 2200 20C"]
    r = sizing.evaluate((0.0803, 4.0, 2.5), sizing.Combo("sd7062", "foam_glass", "Cobra C-2204/40",
                                                       "APC 6x6E", battery=b, controls="none"))
    import controls as C
    g, a = r.detail["geom"], r.detail["aero"]
    p1 = C.roll_helix(g, a, 0.4, 0.7 * g.b / 2, 0.95 * g.b / 2)
    p2 = C.roll_helix(g, a, 0.4, 0.4 * g.b / 2, 0.95 * g.b / 2)
    assert p2 > p1 > 0
    assert r.detail["controls"]["aileron"]["pb2v"] >= P.roll_helix_min - 1e-6


def test_all_control_configs_converge_and_stability_is_sane():
    import sizing
    b = {x.name: x for x in real_batteries()}["Gens Ace Soaring 3S 2200 20C"]
    for cfg in ("none", "flaps", "flaperons"):
        r = sizing.evaluate((0.0803, 4.0, 2.5), sizing.Combo("sd7062", "foam_glass", "Cobra C-2204/40",
                                                           "APC 6x6E", battery=b, controls=cfg))
        assert r.ok and r.cons["converged"] == 0.0, cfg
        t = r.detail["tail"]
        assert 0.25 < t["h_n"] < 1.0                     # neutral point aft of the wing AC
        assert t["h_cg_fwd"] < t["h_cg_aft"] < t["h_n"]   # stable CG range
        p = r.detail["perf"]
        assert p["CLmax_landing"] >= p["CLmax"] - 1e-9
        if cfg != "none":
            assert p["CLmax_landing"] > p["CLmax"]


def test_continuous_liion_pack_never_below_one_string():
    """Regression: a continuous Li-ion pack with < 1 parallel string is not
    buildable; it once out-ranked every LiPo and then snapped to a 2x pack."""
    for fam in battery_families():
        if fam.chemistry != "Li-ion":
            continue
        small = fam.make(5.0)
        one_p = fam.options()[0]
        assert small.mass_kg >= one_p.mass_kg - 1e-9
        assert small.energy_wh >= one_p.energy_wh - 1e-9


# ---------------------------------------------------------------- coupled lateral trim, balance, scissor, landing
@pytest.fixture(scope="module")
def converged_design():
    import sizing
    b = {x.name: x for x in real_batteries()}["3S1P Molicel P45B (21700)"]
    c = sizing.Combo("sd7062", "foam_glass", "Cobra C-2204/32", "APC 6x6E", battery=b, controls="none",
                     washout=4.1)
    r = sizing.evaluate((0.12, 6.8, 2.3, 4.1), c)
    assert r.ok and r.cons["converged"] == 0.0
    return r


def test_lateral_no_crosswind_gives_zero_trim(converged_design):
    import lateral
    d = converged_design.detail
    with P.override(crosswind_ratio=0.0, site_wind_10m_ms=0.0):
        xw = lateral.crosswind_trim(d["geom"], d["aero"], d["atm"], d["perf"]["V_s_landing"],
                                    d["controls"]["aileron"], d["lateral"]["rudder_cf"],
                                    converged_design.m * G0)
    assert abs(xw["beta_deg"]) < 1e-9
    assert abs(xw["phi_deg"]) < 1e-6 and abs(xw["aileron_frac"]) < 1e-6 and abs(xw["rudder_deg"]) < 1e-3


def test_lateral_derivative_signs(converged_design):
    dv = converged_design.detail["lateral"]["derivatives"]
    assert dv["cn_beta"] > 0                # weathercock stable
    assert dv["cn_beta_fus"] < 0            # the fuselage alone is destabilizing
    assert dv["cl_beta"] < 0                # high wing + fin: positive effective dihedral
    assert dv["cy_beta"] < 0
    assert dv["cn_aileron_full"] < 0 < dv["cl_aileron_full"]   # adverse yaw


def test_engine_out_rudder_grows_with_thrust_and_shrinks_with_fin(converged_design):
    import lateral
    d = converged_design.detail
    g, W = d["geom"], converged_design.m * G0
    a, cf = d["controls"]["aileron"], d["lateral"]["rudder_cf"]
    t = d["lateral"]["engine_out"]["throttle"]   # live motor at the engine-out throttle t_eo
    base = lateral.engine_out_trim(g, d["aero"], d["pt"], d["atm"], d["perf"]["V_s"], a, cf, W, throttle=t)
    big_fin = lateral.engine_out_trim(g, d["aero"], d["pt"], d["atm"], d["perf"]["V_s"], a, cf, W,
                                      S_v=1.5 * g.vtail.S, throttle=t)
    assert big_fin["ratio"] < base["ratio"]
    with P.override(prop_solidity=0.3):          # more stopped-prop drag = more yaw
        more = lateral.engine_out_trim(g, d["aero"], d["pt"], d["atm"], d["perf"]["V_s"], a, cf, W, throttle=t)
    assert more["yaw_moment"] > base["yaw_moment"] and more["ratio"] > base["ratio"]
    assert -P.engine_out_bank_max_deg - 1e-9 <= base["phi_deg"] <= 1e-9   # banked toward the live engine


def test_scissor_stabilizer_grows_with_cg_band(converged_design):
    import controls as C
    d = converged_design.detail
    args = (d["geom"], d["aero"], d["perf"], d["pt"], converged_design.m)
    narrow = C.tail_and_elevator(*args, choice=d["tail"]["choice"], band_frac=0.04)
    wide = C.tail_and_elevator(*args, choice=d["tail"]["choice"], band_frac=0.15)
    assert wide["sh_needed"] > narrow["sh_needed"]
    assert wide["h_cg_aft"] == pytest.approx(narrow["h_cg_aft"])          # stability line unchanged
    assert narrow["h_cg_aft"] == pytest.approx(narrow["h_n"] - P.static_margin_min)
    assert d["tail"]["dh_n_fuselage"] < 0                                 # fuselage moves the NP forward


def test_cg_scatter_scales_with_mass_uncertainty(converged_design):
    from weights import cg_budget, component_stations
    d = converged_design.detail
    g, tl = d["geom"], d["tail"]
    args = (g, d["masses"], d["winfo"], d["battery"], tl["x_main_gear"], 0.8 * g.L_nose,
            "sd7062", None, d["esc"], None)
    s0 = cg_budget(g, component_stations(*args), tl["h_mid"])
    with P.override(mass_sigma_structure=0.30, mass_sigma_estimate=0.40):
        s1 = cg_budget(g, component_stations(*args), tl["h_mid"])
    assert s1["sigma_x"] > s0["sigma_x"] and s1["band_m"] >= s0["band_m"]
    assert sum(i["m"] for i in s0["items"]) == pytest.approx(converged_design.m, abs=2e-4)
    # the wing station solve puts the nominal CG mid-band
    assert d["balance"]["h_cg"] == pytest.approx(tl["h_mid"], abs=0.01)


def test_control_drag_and_crow_vanish_at_zero_deflection():
    import controls as C
    re = 80000
    a_t, a2t = 3.4, 5.0
    st = C.tail_state("naca0009", 0.3, 0.0, math.radians(2.0), re, a_t, a2t)
    de, cd, ok = C.elevator_trim("naca0009", 0.3, st["CL"], math.radians(2.0), re, a_t, a2t)
    assert abs(de) < 1e-9 and cd == pytest.approx(st["cd"]) and ok
    pr = C.CrowSection("sd7062", 0.25, 0.0).props(re)
    assert abs(pr["d_alpha0"]) < 1e-12 and abs(pr["d_clmax"]) < 1e-12
    up = C.CrowSection("sd7062", 0.25, -15.0).props(re)
    assert up["d_alpha0"] > 0                 # ailerons up = lift dump


def test_bekker_grass_friction_reference_and_trend():
    from catalog import wheels
    from mission import grass_mu
    ref = SimpleNamespace(d=P.grass_ref_wheel_d_m, w=P.grass_ref_wheel_w_m)
    assert grass_mu(ref, P.grass_ref_wheel_load_n) == pytest.approx(P.mu_grass_ref)
    ws = sorted(wheels().values(), key=lambda w: w.d)
    mus = [grass_mu(w, 4.0) for w in ws]
    assert mus[-1] < mus[0]                   # bigger wheels roll more easily on soft ground


def test_braked_roll_is_shorter_and_score_counts_stall_speed(converged_design):
    p = converged_design.detail["perf"]
    assert p["mu_grass"]["brake"] > p["mu_grass"]["roll"]
    assert p["s_landing"] < p["s_landing_nocrow"] if p["crow"] else True
    # trimmed CLmax is below the wing's when the tail carries a download at the forward CG, above it
    # with an upload (a large stabilizer puts the CG band aft of the wing's aerodynamic centre)
    tail_load = converged_design.detail["tail"]["CLt_req_landing"]
    assert (p["CLmax_landing_trimmed"] - p["CLmax_landing"]) * tail_load > 0
    r = converged_design
    assert r.score == pytest.approx(r.m + P.stall_speed_weight_g_per_ms / 1000 * r.vs)


# ---------------------------------------------------------------- lateral dynamics + dihedral
def test_lateral_modes_are_physical(converged_design):
    import dynamics
    d = converged_design.detail
    dy = d["dynamics"]
    for c in dy["cases"].values():
        assert c["roll_tau"] > 0 and math.isfinite(c["roll_tau"])          # roll mode converges
        assert 0 < c["dutch_roll_zeta"] < 1 and c["dutch_roll_omega"] > 0     # oscillatory, damped
        assert c["derivatives"]["Clp"] < 0 and c["derivatives"]["Cnr"] < 0   # roll and yaw damping
    assert dy["Izz"] > dy["Ixx"] > 0


def test_dihedral_stabilizes_spiral_and_is_sized_minimally(converged_design):
    import dynamics
    d = converged_design.detail
    g, bal = d["geom"], d["balance"]
    args = (g, d["aero"], d["perf"], d["atm"], converged_design.m, bal["items"], bal["x_cg"],
            d["lateral"]["rudder_cf"], d["controls"]["aileron"])
    lam = [dynamics.evaluate_modes(*args, gam)["cases"]["loiter"]["spiral_lambda"] for gam in (0.0, 4.0, 8.0)]
    assert lam[0] > lam[1] > lam[2]                                          # more dihedral, more stable spiral
    gam, r = dynamics.size_dihedral(*args)
    assert 0.0 <= gam <= P.dihedral_max_deg
    assert min(c["margin_spiral"] for c in r["cases"].values()) >= -1e-3
    if gam > 0.05:                                                           # minimal: a bit less fails
        r2 = dynamics.evaluate_modes(*args, gam - 0.3)
        assert min(c["margin_spiral"] for c in r2["cases"].values()) < 0


def test_nose_wheel_clears_the_fuselage(converged_design):
    g = converged_design.detail["geom"]
    # fuselage bottom height above the ground = gear height; wheel top = its diameter
    assert g.gear_h - g.nose_wheel.d >= P.nose_wheel_clearance_m - 1e-9
    # main wheels sit beside the fuselage
    assert g.track / 2 - g.main_wheel.w / 2 > g.fus_w / 2


def test_tail_lifting_line_matches_3d_slope_and_stalls_later_than_the_section():
    """tail_state: linear range reproduces the 3-D slope a_t (same as the old (a_t/a2t) x cl scaling); the
    3-D stabilizer stalls at a larger geometric angle than its section (by the induced angle)."""
    from controls import TailSection, tail_state, tail_stall_boundary
    tail = airfoil(P.tail_airfoil)
    re = 50e3
    a2t = float(tail.cl_alpha(re))
    a_t = lift_slope_3d(P.ar_htail, a2t)
    s0 = TailSection(P.tail_airfoil, 0.3, 0.0, re)
    lo = tail_state(P.tail_airfoil, 0.3, 0.0, math.radians(-7.0), re, a_t, a2t)
    assert abs(lo["alpha_e_deg"]) < 7.0 and lo["health"] > 0
    a_b, CL_b = tail_stall_boundary(P.tail_airfoil, 0.3, re, a_t, a2t, -1)
    assert math.degrees(a_b) < s0.a_neg - 1.0            # geometric stall angle beyond the section's
    assert CL_b < 0
    # symmetric section, no elevator: CL(alpha) = -CL(-alpha)
    up = tail_state(P.tail_airfoil, 0.3, 0.0, math.radians(7.0), re, a_t, a2t)
    assert up["CL"] == pytest.approx(-lo["CL"], abs=0.02)


@pytest.fixture(scope="module")
def frozen_design():
    """The committed design point (outputs/design_point.json), re-evaluated with the current models."""
    import conceptual
    r, _ = conceptual._load_design_point()
    return r


def test_frozen_design_feasible_and_tail_trims_without_stalling(frozen_design):
    r = frozen_design
    assert r.feasible, {k: v for k, v in r.cons.items() if v < -1e-4}
    tl = r.detail["tail"]
    el = tl["elevator"]
    if r.combo.controls != "none":
        # flaps-down trim at the forward CG up to the design flap speed, stabilizer attached
        assert tl["V_flap_ext"] >= P.approach_speed_ratio * r.detail["perf"]["V_s_landing"]
        assert el["ratio_flap_speed"] >= 1.0 and el["ratio_approach"] >= 1.0
    trim = r.detail["perf"]["approach"]["trim"]
    assert trim is not None and trim["trusted"]


# ---------------------------------------------------------------- aero-fix batch: polars, slipstream, trim, diagram
def test_polar_grid_resolves_the_low_re_cliff_and_brackets_clmax():
    from catalog import AirfoilPolar, wing_airfoil_names
    for name in wing_airfoil_names() + [P.tail_airfoil]:
        for variant in ("", "propwash") if name != P.tail_airfoil else ("",):
            af = AirfoilPolar(name, variant)
            lo = af.re_grid[af.re_grid <= 100e3]
            assert np.max(np.diff(lo)) <= 10e3 + 1                # 10k steps across the bubble cliff
            for re_, ok, a in zip(af.re_grid, af.bracketed, af.alpha_stall_deg):
                assert a < P.polar_alpha_max_deg - 1.0 or not ok  # a found peak lies inside the sweep
                if 50e3 <= re_ <= 100e3 and name != P.tail_airfoil:
                    assert ok, (name, variant, re_)               # a real lift peak in the operating band
    sd = airfoil("sd7062")
    # the cliff: no straight-line interpolation from 50k to 75k any more
    assert float(sd.clmax(60e3)) < 1.0 < float(sd.clmax(70e3))
    assert float(sd.clmax(55e3)) < 0.5 * (float(sd.clmax(50e3)) + float(sd.clmax(60e3))) + 0.05


def test_slipstream_momentum_theory():
    from aerodynamics import slipstream
    rho, D, V, T = 1.2, 0.2, 10.0, 3.0
    A = math.pi * D * D / 4
    Vfar, Rfar = slipstream(T, V, rho, D, 1e6)
    w = float(Vfar) - V
    assert T == pytest.approx(rho * A * (V + w / 2) * w, rel=1e-6)          # momentum = thrust
    V0, R0 = slipstream(T, V, rho, D, 0.0)
    assert float(V0) == pytest.approx(V + w / 2, rel=1e-9) and float(R0) == pytest.approx(D / 2)
    assert float(Rfar) == pytest.approx(D / 2 * math.sqrt((V + w / 2) / (V + w)), rel=1e-6)
    assert float(slipstream(0.0, V, rho, D, 0.1)[0]) == pytest.approx(V)


def test_nacelles_turbulent_and_propwash_adds_drag(frozen_design):
    from aerodynamics import cf_flat_plate, cf_turbulent
    d = frozen_design.detail
    aero, g, nu = d["aero"], d["geom"], d["atm"].mu / d["atm"].rho
    V, CL = 11.0, 0.6
    _, parts = aero.drag(CL, V)
    cf = cf_turbulent(V * g.nac_L / nu, g.nac_L)
    assert float(cf) > float(cf_flat_plate(V * g.nac_L / nu, g.nac_L))        # not laminar
    assert float(parts["nacelles"]) == pytest.approx(
        P.n_motors * float(cf) * aero.ff_nac * P.q_nacelle * g.nac_S_wet / aero.S, rel=1e-9)
    CD0 = float(aero.drag(CL, V)[0])
    CD1, p1 = aero.drag(CL, V, thrust=2.0)
    assert float(CD1) > CD0 and float(p1["propwash"]) > 0 and float(p1["nacelles"]) > float(parts["nacelles"])
    f = aero.wash_fraction(aero.wash(2.0, V)[1])
    assert 0 < f.sum() * g.dy < g.prop_D and np.all((f >= 0) & (f <= 1))


def test_trim_drag_positive_at_loiter_and_zero_without_tail_load(frozen_design):
    from controls import elevator_trim_drag
    d = frozen_design.detail
    geom, aero, tail, perf = d["geom"], d["aero"], d["tail"], d["perf"]
    lo = perf["loiter"]
    assert lo["trim"]["dCD"] > 0 and lo["drag_parts"]["trim"] == pytest.approx(lo["trim"]["dCD"])
    # vectorized curve == pointwise evaluation at the sample speeds
    CL, V = lo["CL"], lo["V"]
    one = elevator_trim_drag(geom, aero, tail, CL, V, "clean", h=tail["h_mid"])
    assert one["dCD"] == pytest.approx(lo["trim"]["dCD"], rel=0.05)
    # CG on the point where the wing balances itself, tail at zero angle: no tail load -> no trim drag
    h0 = 0.25 - aero.cm_ac("clean") / CL
    t0 = dict(tail)
    t0["i_t"] = tail["i_t"] - (aero.clean.alpha_root(CL) - tail["i_w"] - 2 * CL / (math.pi * geom.AR) + tail["i_t"])
    z = elevator_trim_drag(geom, aero, t0, CL, V, "clean", h=h0)
    assert abs(z["CL_tail"]) < 1e-9 and abs(z["dCD"]) < 1e-9
    # a download (forward CG) loads the wing: its extra drag is positive
    fwd = elevator_trim_drag(geom, aero, tail, CL, V, "clean")
    assert fwd["CL_tail"] < 0 and fwd["dCD_wing"] > 0 and fwd["CL_wing"] > CL


def test_constraint_diagram_landing_line_and_cap_line_match_sizing(frozen_design):
    import constraints
    r = frozen_design
    cd = constraints.compute(r, n=12)
    assert cd["landing_roll_design"] == pytest.approx(r.detail["perf"]["s_landing"], rel=1e-6)
    ws0, pw0 = cd["design"]
    lines = [np.interp(ws0, cd["ws"], cd[k]) for k in ("takeoff", "takeoff_pav", "climb_rate", "climb_grad", "balked")]
    if P.throttle_policy == "min_cap":
        # the design point sits on the line that sizes the all-mode throttle cap
        assert max(lines) == pytest.approx(pw0, rel=0.02)
    else:
        # full throttle in normal ops (team decision 2026-11-26): installed power clears every line
        assert max(lines) <= pw0 * 1.0001


def test_stall_speed_solves_its_equation(frozen_design):
    d = frozen_design.detail
    aero, perf = d["aero"], d["perf"]
    for cfg, Vs in (("clean", perf["V_s"]), (perf["config_landing"], perf["V_s_landing"])):
        cl = float(aero.CLmax_trimmed(Vs, cfg))
        assert perf["W"] == pytest.approx(0.5 * aero.atm.rho * Vs ** 2 * aero.S * cl, rel=1e-5)


def test_full_throttle_clamps_and_flags_when_prop_data_runs_out():
    m = motors()["Cobra C-2217/20"]
    pt = Powertrain(m, props()["APC 10x5E"], battery_families()[0].make(30.0), 1.2, 0.0)
    k = 40                                      # truncate the prop table well below the torque balance
    pt.n, pt.T_tab, pt.Ps_tab = pt.n[:k], pt.T_tab[:, :k], pt.Ps_tab[:, :k]
    ft = pt.full_throttle()
    assert ft["rpm_limited"][0]
    assert ft["rpm"][0] == pytest.approx(60 * pt.n[-1])          # clamped at the top, not at n[1]
    assert ft["T"][0] == pytest.approx(P.n_motors * pt.T_tab[0, -1])


def test_motor_no_load_current_scales_with_speed():
    m = motors()["Cobra C-2217/20"]
    w_ref = m.kv_rad * (m.io_ref_v - m.io * m.rm)
    assert float(m.io_at(w_ref)) == pytest.approx(m.io)
    assert float(m.io_at(2 * w_ref)) == pytest.approx(m.io * (1 + P.motor_io_speed_frac))
    assert float(m.io_at(0.0)) == pytest.approx(m.io * (1 - P.motor_io_speed_frac))


# ---------------------------------------------------------------- gear, spar, wetted area
def test_spar_tubes_fit_inside_the_section_along_the_span(converged_design):
    from weights import spar_tube_fit
    d = converged_design.detail
    g, sp = d["geom"], d["winfo"]["spar"]
    assert sp["fit"]["margin"] >= 0 and converged_design.cons["spar_tube_fits"] >= 0
    assert sp["n_pieces"] == 2 and sp["L_half"] == pytest.approx(
        P.spar_span_frac * g.b / 2 / math.cos(math.radians(g.dihedral_deg)))
    root, tip = d["secs"].root.name, d["secs"].tip.name
    too_big = spar_tube_fit(g, root, tip, g.wing.t_c * g.wing.c_root)       # a tube as deep as the root
    assert too_big["margin"] < 0
    j = sp["joiner"]                                                         # carries M_ult, lightest that fits
    assert j["util"] <= 1 and j["M_ult"] == pytest.approx(sp["M_root"])
    assert j["mass"] == min(c["mass"] for c in j["candidates"] if c["util"] <= 1)


def test_load_split_static_and_braking_moments(converged_design):
    from geometry import load_split
    g = converged_design.detail["geom"]
    gi = g.gear_info
    wb = gi["x_main"] - gi["x_nose"]
    x_cg = gi["x_main"] - 0.3 * wb
    f = load_split(g, x_cg)
    assert f == pytest.approx((x_cg - gi["x_nose"]) / wb)                    # static moment balance
    mu_m, mu_n = 0.3, 0.05
    fb = load_split(g, x_cg, mu_m, mu_n)
    h = g.gear_h + g.fus_h / 2
    N_m, N_n = fb, 1 - fb                                                    # W = 1: the split sums to 1
    F = mu_m * N_m + mu_n * N_n
    assert N_n * wb == pytest.approx((gi["x_main"] - x_cg) + F * h)          # moments about the main contact
    assert fb < f                                                            # braking unloads the mains


def test_leg_sag_and_landing_energy_hand_calc():
    from weights import design_sink_rate, landing_impact, leg_compliance
    L, th, EI = 0.08, math.radians(45), 0.5
    assert leg_compliance(L, 0.0, th, EI) == pytest.approx(math.sin(th) ** 2 * L ** 3 / (3 * EI))
    e = 0.012                                                                # Castigliano by quadrature
    s = np.linspace(0, L, 20001)
    assert leg_compliance(L, e, th, EI) == pytest.approx(np.trapezoid((e + s * math.sin(th)) ** 2, s) / EI,
                                                         rel=1e-6)
    m, k, v = 1.0, 4000.0, 1.5
    dmax, F = landing_impact(m, k, v)
    W = m * G0
    assert 0.5 * k * dmax ** 2 == pytest.approx(0.5 * m * v ** 2 + (1 - P.landing_wing_lift_frac) * W * dmax)
    assert F == pytest.approx(k * dmax)
    # 14 CFR 23.473(d): W/S = 1 lb/ft^2 -> 4.4 ft/s; floored by the idle approach descent rate
    assert design_sink_rate(1 / 0.0208854, 1.0) == pytest.approx(4.4 * 0.3048)
    with P.override(landing_sink_unflared=True):
        assert design_sink_rate(1 / 0.0208854, 1.0, 2.0) == 2.0
    assert design_sink_rate(1 / 0.0208854, 1.0, 2.0) == pytest.approx(4.4 * 0.3048)   # default: formula alone


def test_main_gear_sizing_meets_its_checks(converged_design):
    from weights import main_gear_at, size_main_gear
    g = converged_design.detail["geom"]
    m = 0.6                                       # light enough that every material passes on this geometry
    for mat in P.main_gear_materials:
        mg = size_main_gear(g, m, mat)
        assert mg["margin"] >= -1e-6 and mg["sigma_ult"] <= mg["allowable"] * (1 + 1e-6)
        assert mg["stroke"] <= mg["stroke_room"] and mg["sigma_static"] <= mg["long_term_allowable"]
        assert main_gear_at(g, m, mat, 0.95 * mg["t"])["margin"] < 0          # thinnest that passes
    mg = converged_design.detail["winfo"]["main_gear"]
    assert converged_design.cons["main_gear_fits"] == pytest.approx(min(mg["margin"], 1.0))
    # legs drawn unloaded: free height - sag = static gear height; leg + wheel radius reach the free height
    assert mg["h_free"] - mg["sag"] == pytest.approx(g.gear_h)
    assert mg["L"] * math.cos(math.radians(mg["angle_deg"])) + g.main_wheel.d / 2 == pytest.approx(
        g.gear_h + mg["sag"], abs=1e-5)


def test_superellipse_and_fuselage_wetted_area():
    from geometry import fuselage_profile, fuselage_wetted_area, superellipse_perimeter_area
    p, a = superellipse_perimeter_area([0.1], [0.06], n=2.0)
    h = ((0.05 - 0.03) / (0.05 + 0.03)) ** 2                                  # Ramanujan ellipse perimeter
    assert p[0] == pytest.approx(math.pi * 0.08 * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h))), rel=1e-4)
    assert a[0] == pytest.approx(math.pi * 0.05 * 0.03)
    # the profile integral vs an independent fine sum over the same stations
    Ln, bay, Lf, w, hh = 0.05, 0.15, 0.7, 0.07, 0.06
    st = fuselage_profile(Ln, bay, Lf)
    xs = np.linspace(0, Lf, 4001)
    per, _ = superellipse_perimeter_area(np.interp(xs, [s[0] for s in st], [s[1] for s in st]) * w,
                                         np.interp(xs, [s[0] for s in st], [s[2] for s in st]) * hh, n_t=721)
    ds = np.sqrt(1 + np.gradient(per / (2 * math.pi), xs) ** 2)              # surface slope
    assert fuselage_wetted_area(Ln, bay, Lf, w, hh) == pytest.approx(float(np.trapezoid(per * ds, xs)), rel=2e-3)


def test_grass_clearance_tipback_and_sinkage(converged_design):
    from catalog import wheels
    from geometry import point_heights, wheel_sinkage
    from mission import grass_mu
    d = converged_design.detail
    g = d["geom"]
    gi = g.gear_info
    floor = gi["sinkage_m"] + P.grass_height_m
    for th in (gi["attitude_deg"], gi["liftoff_deg"]):                      # nothing but wheels in the grass
        hs = point_heights(gi["points"], g.fus_h, g.gear_h, gi["x_main"], th)
        assert min(h - floor - p[3] for h, p in zip(hs, gi["points"])) >= -1e-4
    assert gi["h_nose"] >= g.nose_wheel.d + P.nose_wheel_clearance_m - 1e-9
    assert d["winfo"]["gear_checks"]["tipback_deg"] >= P.tipback_deg - 0.05  # static (stance) attitude
    assert g.track / 2 - gi["axle_offset"] - g.main_wheel.w / 2 > g.fus_w / 2 - 1e-9
    wh = wheels()["Du-Bro 300SL"]                                            # Bekker: sinkage consistent with mu
    z = wheel_sinkage(wh, 4.0)
    n = P.bekker_n
    assert 3 * math.sqrt(z / wh.d) / ((n + 1) * (3 - n)) == pytest.approx(grass_mu(wh, 4.0))
