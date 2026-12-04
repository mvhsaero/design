"""
The sizing loop.

evaluate(x, combo)  - one design: converges takeoff mass with a fixed-point
                      loop   geometry -> aero -> powertrain -> performance ->
                      mission BMF -> weights -> new W_TO   (|dm| < 0.1 g),
                      together with the fin (coupled lateral trim), the
                      stabilizer (scissor plot), the CG band and the wing
                      station. Returns the objective + every constraint.
                      The discrete control-surface picks (aileron / flap /
                      elevator / rudder chord, flap deflection, takeoff
                      technique) are chosen inside the loop, or held fixed
                      when combo.picks is set (optimize() does that, so the
                      objective is smooth for SLSQP's finite differences).

Objective (Result.score): takeoff mass + P.stall_speed_weight_g_per_ms x the
trimmed landing-configuration stall speed. Mass alone always shrinks the wing
to the fastest stall speed any constraint allows.

run()               - staged search (one persistent worker pool, see Pool):
   A  airframe technology (wing airfoil x construction in P.wing_constructions), screened with
      reference powertrains
   B  every motor x prop x battery-family combination, screened in parallel
      on a 2-D (wing area x aspect ratio) grid
   C  multi-start SLSQP over (S, AR, tail-arm) for the 12 best distinct
      candidates x every control-surface configuration, continuous battery
   D  snap to REAL catalog batteries and re-optimize with the pack fixed
   T  wing twist: every tip airfoil with washout and taper free, for the best 3

Environment / flags (tooling only - not design inputs):
   SIZING_MAX_COMBOS=N     restrict the search to N powertrains (test the pool / pipeline quickly)
   SIZING_JOB_TIMEOUT_S=s  per-job timeout in the worker pool (a stuck job is logged and skipped)
   SIZING_DEBUG=1          print the convergence history of every evaluate()
"""
import math
import multiprocessing as mp
import os
import time
import traceback

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def single_thread_env():
    """One BLAS/OpenMP thread per process: the pool already uses every core, and
    threaded BLAS inside forked/spawned workers oversubscribes or deadlocks
    (Accelerate/OpenBLAS). Must run before numpy is imported to affect this
    process; worker processes inherit the environment."""
    for v in THREAD_VARS:
        os.environ.setdefault(v, "1")


single_thread_env()

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait  # noqa: E402
from dataclasses import dataclass, field, replace  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import requirements  # noqa: F401,E402  (registers requirement parameters)
from aerodynamics import Aero, WingSections, lift_slope_3d  # noqa: E402
import dynamics  # noqa: E402
import lateral  # noqa: E402
from controls import tail_and_elevator, wing_controls  # noqa: E402
from atmosphere import G0, isa  # noqa: E402
from catalog import (airfoil, battery_families, motors, pick_esc, props,  # noqa: E402
                     wing_airfoil_names)
from geometry import build  # noqa: E402
from mission import mission_bmf, performance  # noqa: E402
from parameters import P  # noqa: E402
from propulsion import V_GRID, Powertrain  # noqa: E402
from weights import (avionics_power_w, cg_budget, component_stations,  # noqa: E402
                     design_cruise_speed, gear_checks, gear_state, gust_load_factor, mass_breakdown)

X_BOUNDS = [(0.04, 0.60), (4.0, 20.0), (1.8, 5.0), (0.0, 6.0), (0.35, 1.0)]   # S, AR, tail arm/MAC, washout deg, taper
X_NAMES = ("S_m2", "AR", "tail_arm_over_mac", "washout_deg", "taper")
CONS_KEYS = ("takeoff_roll_grass", "takeoff_roll_pavement", "landing_roll_grass", "landing_roll_pavement",
             "span", "climb_rate", "climb_gradient", "balked_landing", "motor_current", "battery_current",
             "esc_available", "motor_station", "spar_fits", "tip_reynolds", "roll_helix",
             "elevator_authority", "crosswind_rudder", "crosswind_aileron", "engine_out_aileron",
             "cn_beta", "dutch_roll", "spiral", "roll_mode", "short_period", "phugoid", "stall_speed", "brake_fits", "nose_gear_fits",
             "prop_data_range", "converged", "wind_penetration", "roll_entry_sideslip",
             "spar_tube_fits", "spar_joiner_fits", "main_gear_fits", "tipback", "grass_clearance")
N_CONS = len(CONS_KEYS)   # constraints for a continuous battery (+1 endurance for a real pack)


@dataclass
class Combo:
    airfoil: str
    construction: str
    motor: str
    prop: str
    family: object = None          # BatteryFamily (continuous battery)
    battery: object = None         # real Battery (fixed)
    controls: str = "flaps"        # "none" (ailerons only) | "flaps" (+ailerons) | "flaperons"
    tip_airfoil: str = None        # None = same as root (no aerodynamic twist)
    washout: float = 0.0           # deg, used when x has only 3 variables
    taper: float = None            # used when x has fewer than 5 variables (None = P.wing_taper)
    picks: dict = None             # fixed discrete control-surface picks (None = chosen inside evaluate)

    def label(self):
        b = self.battery.name if self.battery is not None else self.family.name + " (continuous)"
        wing = self.airfoil if not self.tip_airfoil or self.tip_airfoil == self.airfoil \
            else f"{self.airfoil}->{self.tip_airfoil}"
        return f"{self.motor} + {self.prop} | {b} | {wing} {self.construction} | {self.controls}"


@dataclass
class Result:
    ok: bool
    m: float
    x: tuple
    combo: Combo
    cons: dict = field(default_factory=dict)
    detail: dict = field(default_factory=dict)
    vs: float = float("nan")        # trimmed landing-configuration stall speed [m/s]

    @property
    def score(self):
        """Objective [kg]: mass + (stall-speed worth) x V_stall. A design without a
        finite stall speed is not a design (inf), never a free stall-speed bonus."""
        if not (math.isfinite(self.m) and math.isfinite(self.vs)):
            return math.inf
        return self.m + P.stall_speed_weight_g_per_ms / 1000.0 * self.vs

    @property
    def feasible(self):
        return self.ok and all(v >= -1e-4 for v in self.cons.values())

    @property
    def violation(self):
        return sum(max(-v, 0.0) for v in self.cons.values()) if self.cons else 1e3


def roll_entry_active():
    """Roll-entry sideslip (MIL-F-8785C 3.3.2.4) sizes the fin: team choice P.roll_entry_sizing, or always when
    engine-out sizing is off (otherwise nothing physical would bound the fin from below)."""
    return bool(P.roll_entry_sizing or not P.engine_out_sizing)


def atmosphere():
    return isa(P.field_elevation_m, P.isa_temp_offset_K)


def throttle_cap_update(cap, perf, pt, W):
    """Smallest throttle cap meeting the takeoff roll, climb-rate target and
    climb gradient (x margin). Thrust ~ duty^2, so cap *= sqrt(k_required).
    Sizes the cap only with P.throttle_policy 'min_cap'; otherwise evaluated at cap 1
    to REPORT the throttle the binding normal-operation requirement needs."""
    ft = pt.full_throttle()
    V = V_GRID
    ok = (V >= perf["V_min"]) & (ft["T"] > 0.05 * ft["T"][0])
    if not ok.any():
        return cap
    T, D, Vo = ft["T"][ok], perf["D_curve"][ok], V[ok]
    roc_req = max(P.min_roc_ms, P.climb_rate_target_ms)
    k_roc = np.min((W * roc_req + D * Vo) / (T * Vo))
    k_grad = np.min((W * P.min_climb_gradient + D) / T)
    k_to = 0.0
    for to, s_max in ((perf["takeoff"], P.takeoff_roll_max_grass_m),
                      (perf["takeoff_pavement"], P.takeoff_roll_max_pavement_m)):
        V_lo = to["V_lo"]
        L_eff = s_max - V_lo * P.rotation_time_s
        if math.isfinite(to["s"]):
            s_eff = max(to["s"] - V_lo * P.rotation_time_s, 1e-3)
            resist = to["T07"] / W - V_lo ** 2 / (2 * G0 * s_eff)       # mean resistance / W
            k_to = max(k_to, (V_lo ** 2 / (2 * G0 * L_eff) + resist) / (to["T07"] / W))
        else:
            k_to = 2.0
    # balked landing (landing configuration, approach speed)
    ap = perf["approach"]
    k_bl = (W * P.balked_landing_gradient_min + ap["D"]) / max(ap["T"], 1e-6)
    k = max(k_roc, k_grad, k_to, k_bl) * P.throttle_cap_margin
    return float(np.clip(cap * math.sqrt(max(k, 1e-6)), 0.15, 1.0))


def current_limit_cap(cap, perf, motor, batt):
    """Normal-operation throttle ('full' policy): full throttle unless that overloads the motor or the battery -
    then the FC/ESC current limit holds it at the rated current (a hardware limit, not a performance cap).
    Current ~ duty^2 at a fixed prop (torque ~ rpm^2, rpm ~ duty), so cap *= sqrt(I_limit / I_max)."""
    k = max(perf["I_motor_max"] / motor.imax, perf["I_batt_max"] / batt.i_max)
    return float(np.clip(cap * math.sqrt(1.0 / max(k, 1e-6)), 0.15, 1.0))


FREEZE_IT = 6     # iterations before discrete control-surface picks are frozen
CONTROL_CONFIGS = ("none", "flaps", "flaperons")
CONV_WINDOW = 24  # iterations: a limit cycle (kinks such as trusted-throw ends) is judged over this window


def converged_step(d):
    """Fixed-point convergence of one iteration: every coupled quantity's change
    (d = dict of increments) below its tolerance."""
    sv, sh = max(d["sv"], 1e-3), max(d["sh"], 1e-3)
    return (d["dm"] < 1e-4 and d["de"] < 1e-3 and d["dsv"] < 1e-4 * sv and d["dsh"] < 1e-4 * sh
            and d["dcap"] < 1e-5 and d["dx"] < 2e-5 and d["db"] < 1e-4 and d["ddih"] < 0.02)


def converged_cycle(hist):
    """A loop that settles into a small limit cycle instead of a point is
    converged when the cycle's peak-to-peak amplitude (over the last
    CONV_WINDOW iterations) is inside the same tolerances: the design is then
    determined to within them. hist = list of state dicts (m, E, sv, sh, cap,
    x, band, dih; x None when the wing station is clamped)."""
    if len(hist) < CONV_WINDOW:
        return False
    w = hist[-CONV_WINDOW:]
    ptp = lambda k: max(h[k] for h in w) - min(h[k] for h in w)
    x_ok = any(h["x"] is None for h in w) or ptp("x") < 2e-5
    return (ptp("m") < 1e-4 and ptp("E") < 1e-3 and ptp("sv") < 1e-4 * max(w[-1]["sv"], 1e-3)
            and ptp("sh") < 1e-4 * max(w[-1]["sh"], 1e-3) and ptp("cap") < 1e-5 and x_ok
            and ptp("band") < 1e-4 and ptp("dih") < 0.02)


def evaluate(x, combo, max_iter=200, fast=False):
    """x = (S, AR, tail arm / MAC[, washout deg[, taper]]).
    fast=True: screening mode - no control-surface / elevator sizing (ailerons
    only, Raymer tails, rudder-only engine-out, wing over the bay centre, level
    ground stance). Used only to RANK powertrains.
    combo.picks = dict(ctrl=, tail=, rudder_cf=) holds the discrete control-surface
    picks fixed from the first iteration (detail["picks"] returns the picks used)."""
    S, AR, lt = (float(v) for v in x[:3])
    washout = float(x[3]) if len(x) > 3 else float(combo.washout)
    taper = float(x[4]) if len(x) > 4 else (combo.taper if combo.taper is not None else P.wing_taper)
    atm = atmosphere()
    secs = WingSections(airfoil(combo.airfoil), airfoil(combo.tip_airfoil or combo.airfoil))
    taf = airfoil(P.tail_airfoil)
    motor, prop = motors()[combo.motor], props()[combo.prop]
    p_av = avionics_power_w()
    rubber = combo.battery is None
    batt = combo.family.make(40.0) if rubber else combo.battery

    m, sv_eo, sh_trim, n_lim, V_C, cap = 1.5, 0.0, 0.0, P.n_limit_maneuver, 0.0, 1.0
    eo_info, lat, ctrl, tail, bal = {}, None, None, None, None
    ctrl_choice = tail_choice = rudder_cf = None
    fixed = bool(combo.picks) and not fast
    if fixed:
        ctrl_choice, tail_choice, rudder_cf = (combo.picks.get(k) for k in ("ctrl", "tail", "rudder_cf"))
    hist = []
    flaps_prev, ground_cl = None, None
    x_qc, band, trim, dihedral, dyn, gear_st = None, None, None, 0.0, None, None
    perf = bmf = None
    converged = False
    for it in range(max_iter):
        frozen = fixed or it >= FREEZE_IT
        geom = build(S, AR, lt, secs, motor, prop, batt, sv_eo, washout, sh_trim, x_qc, taper, dihedral, gear_st)
        aero = Aero(geom, secs, taf, atm, flaps_prev, trim)
        if not fast:
            ctrl = wing_controls(geom, aero, m * G0, combo.controls, ctrl_choice if frozen else None)
            flaps_prev = aero.flaps
        pt = Powertrain(motor, prop, batt, atm.rho, p_av, cap)
        ft = pt.full_throttle()
        esc = pick_esc(float(np.max(ft["I_motor"])), batt.s)
        masses, winfo = mass_breakdown(geom, secs, combo.construction, motor, prop, esc, batt, m, n_lim,
                                       span_load=aero.span_load(),
                                       n_flap_servos=2 if (combo.controls == "flaps" and not fast) else 0)
        perf = performance(geom, aero, pt, m, batt, ground_cl, ctrl=ctrl, tail=tail)
        if perf is None:
            return Result(False, math.inf, tuple(x), combo, detail=dict(reason="no loiter speed"))
        bmf = mission_bmf(perf, batt, p_av)
        if bmf is None:
            return Result(False, math.inf, tuple(x), combo,
                          detail=dict(reason="cannot take off/climb"))
        # ---- couplings
        W = m * G0
        if fast:
            sv_new, eo_info = lateral.fin_engine_out_simple(geom, pt, perf["V_s"], atm, perf=perf, W=W,
                                                            t_hint=(eo_info or {}).get("throttle_eo"))
            sh_new = 0.0
        else:
            # rudder chord: the whole grid is compared once (at the freeze iteration);
            # before that a mid-grid value, after it the frozen pick
            cf_use = rudder_cf if frozen else (None if it == FREEZE_IT - 1 else P.rudder_cf_grid[len(P.rudder_cf_grid) // 2])
            t_hint = ((lat or {}).get("oei") or {}).get("throttle")
            sv_new, lat = lateral.fin_requirements(geom, aero, pt, perf, ctrl, atm, W, cf_use, t_hint)
            sv_new = float(np.clip(sv_new, 0.5 * geom.vtail.S, 2.0 * geom.vtail.S))
            eo = lat["engine_out"] or {}
            eo_info = dict(V_mc=eo.get("V", P.vmc_ratio * perf["V_s"]), T_one=eo.get("T_one", 0.0),
                           yaw_moment=eo.get("yaw_moment", 0.0), rudder_cf=lat["rudder_cf"],
                           rudder_defl_usable=eo.get("rudder_usable_deg", 0.0),
                           rudder_deg=eo.get("rudder_deg", 0.0), bank_deg=eo.get("phi_deg", 0.0),
                           sideslip_deg=eo.get("beta_deg", 0.0), aileron_frac=eo.get("aileron_frac", 0.0),
                           rudder_ratio=eo.get("ratio", 0.0))
            tail = tail_and_elevator(geom, aero, perf, pt, m, tail_choice if frozen else None, band)
            sh_new = float(np.clip(tail["sh_needed"] * 1.01, 0.5 * geom.htail.S, 2.0 * geom.htail.S))
            ground_cl = tail["CL_ground"]             # nose-up stance (or None: level)
            # balance: CG scatter -> CG band; wing station that puts the CG mid-band
            items = component_stations(geom, masses, winfo, batt, tail["x_main_gear"],
                                       geom.x_nose_gear, combo.airfoil, motor, esc, prop)
            bal = cg_budget(geom, items, tail["h_mid"])
            band_new = bal["band_frac_mac"]
            # lateral-directional dynamics: smallest dihedral meeting the spiral requirement
            dih_new, dyn = dynamics.size_dihedral(geom, aero, perf, atm, m, items, bal["x_cg"],
                                                  lat["rudder_cf"], ctrl["aileron"] if ctrl else None)
            dyn["longitudinal"] = dynamics.longitudinal_modes(geom, aero, perf, tail, items, m, atm)
            # fin lower bound from the roll-entry sideslip excursion (MIL-F-8785C 3.3.2.4)
            # (P.roll_entry_sizing; always when engine-out sizing is off so the fin stays bounded)
            if roll_entry_active():
                sv_re, _ = dynamics.fin_min_roll_entry(geom, aero, perf, atm, m, items, bal["x_cg"], lat["rudder_cf"],
                                                       ctrl["aileron"] if ctrl else None, geom.dihedral_deg)
            else:
                sv_re = 0.0
            dyn["sv_roll_entry"] = sv_re
            sv_new = float(np.clip(max(sv_new, sv_re), 0.5 * geom.vtail.S, 2.0 * geom.vtail.S))
            x_qc_new = bal["x_qc_target"]
            trim = dict(h=tail["h_cg_fwd"], c_lt=geom.wing.mac / geom.l_t)
        if it == FREEZE_IT - 1 and not fixed:
            ctrl_choice = ctrl["choice"] if ctrl else None
            tail_choice = tail["choice"] if tail else None
            rudder_cf = (lat or {}).get("rudder_cf") or eo_info.get("rudder_cf")
        # normal-operation throttle: no cap (P.throttle_policy 'full'); the FC limits only the live
        # motor after a failure (lateral.engine_out_throttle). 'min_cap' = old all-mode cap
        cap_new = (throttle_cap_update(cap, perf, pt, W) if P.throttle_policy == "min_cap"
                   else current_limit_cap(cap, perf, motor, batt))
        gear_st = gear_state(geom, winfo, m, perf, tail, bal, aero)     # -> next geometry (sag, stations, stance)
        W_S = W / S
        V_C = design_cruise_speed(W_S, perf["V_max"])
        n_new = max(P.n_limit_maneuver,
                    gust_load_factor(W_S, V_C, perf["V_s"], atm.rho, geom.wing.mac, aero.CL_alpha))
        m_new = sum(masses.values())
        if rubber:
            e_req = bmf["energy_required_wh"]
            batt_new = combo.family.make(e_req)
            m_new = m_new - batt.mass_kg + batt_new.mass_kg
            de = abs(batt_new.energy_wh - batt.energy_wh)
            batt = batt_new
        else:
            de = 0.0
        dm = abs(m_new - m)
        m = 0.5 * m + 0.5 * m_new if dm > 0.05 else (m_new if it < 20 else (1 - w_r) * m + w_r * m_new)
        # under-relaxation (tightened late in the loop as a safety net against small
        # limit cycles from kinks such as the bank limit or trusted-throw ends)
        w_r = 0.5 if it < 60 else 0.25
        dsv, dsh = abs(sv_new - sv_eo), abs(sh_new - sh_trim)
        sv_eo = (1 - w_r) * sv_eo + w_r * sv_new
        # stabilizer: a smaller tail moves the neutral point and the CG band forward, so
        # the area update is steep (slope ~ -3) -> stronger under-relaxation
        w_h = 0.6 * w_r
        sh_trim = sh_new if sh_trim == 0.0 else (1 - w_h) * sh_trim + w_h * sh_new
        dx = db = ddih = 0.0
        if not fast:
            x_prev = geom.x_qc
            x_qc = (1 - w_r) * x_prev + w_r * x_qc_new
            dx = abs(x_qc_new - x_prev) if not geom.x_qc_clamped else 0.0
            db = abs(band_new - band) if band is not None else 1.0
            band = band_new if band is None else (1 - w_r) * band + w_r * band_new
            ddih = abs(dih_new - dihedral)
            dihedral = (1 - w_r) * dihedral + w_r * dih_new
        dcap = abs(cap_new - cap)
        cap = (1 - w_r) * cap + w_r * cap_new
        n_lim = n_new
        if m > 15.0:
            return Result(False, math.inf, tuple(x), combo, detail=dict(reason="mass diverged"))
        if os.environ.get("SIZING_DEBUG"):
            print(f"  it {it:2d} m {m:.5f} dm {dm:.1e} dsv {dsv:.1e} dsh {dsh:.1e} dcap {dcap:.1e} "
                  f"dx {dx:.1e} db {db:.1e} Sv {sv_eo:.5f} Sh {sh_trim:.5f}")
        if frozen:
            hist.append(dict(m=m, E=batt.energy_wh, sv=sv_eo, sh=sh_trim, cap=cap,
                             x=None if (fast or geom.x_qc_clamped) else x_qc,
                             band=band if band is not None else 0.0, dih=dihedral))
            if converged_step(dict(dm=dm, de=de, dsv=dsv, dsh=dsh, dcap=dcap, dx=dx, db=db, ddih=ddih,
                                   sv=sv_eo, sh=sh_trim)) or converged_cycle(hist):
                converged = True
                break

    st = perf["static"]
    lc = lat["cons"] if lat else {}
    ap = perf["approach"]
    cons = dict(
        takeoff_roll_grass=1 - perf["takeoff"]["s"] / P.takeoff_roll_max_grass_m,
        takeoff_roll_pavement=1 - perf["takeoff_pavement"]["s"] / P.takeoff_roll_max_pavement_m,
        landing_roll_grass=1 - perf["s_landing"] / P.landing_roll_max_grass_m,
        landing_roll_pavement=1 - perf["s_landing_pavement"] / P.landing_roll_max_pavement_m,
        span=1 - geom.b / P.span_max_m,
        climb_rate=perf["climb"]["roc"] / max(P.min_roc_ms, P.climb_rate_target_ms) - 1,
        climb_gradient=perf["climb"]["grad_max"] / P.min_climb_gradient - 1,
        balked_landing=ap["balked_gradient"] / P.balked_landing_gradient_min - 1,
        motor_current=1 - perf["I_motor_max"] / motor.imax,
        battery_current=1 - perf["I_batt_max"] / batt.i_max,
        esc_available=0.0 if esc is not None else -1.0,
        motor_station=1 - geom.y_eng / (P.max_motor_station_frac * geom.b),
        spar_fits=1 - winfo["spar"]["util"],
        tip_reynolds=(atm.rho * perf["loiter"]["V"] * geom.wing.c_tip / atm.mu) / P.re_tip_min - 1,
        roll_helix=(ctrl["aileron"]["pb2v"] / P.roll_helix_min - 1) if ctrl else 0.0,
        elevator_authority=(min(tail["elevator"]["ratio"], 2.0) - 1) if tail else 0.0,
        crosswind_rudder=min(lc.get("crosswind_rudder", 0.0), 1.0),
        crosswind_aileron=min(lc.get("crosswind_aileron", 0.0), 1.0),
        engine_out_aileron=min(lc.get("engine_out_aileron", 0.0), 1.0),
        cn_beta=min(lc.get("cn_beta", 0.0), 1.0),
        dutch_roll=min(min(c["margin_dutch"] for c in dyn["cases"].values()), 1.0) if dyn else 0.0,
        spiral=min(min(c["margin_spiral"] for c in dyn["cases"].values()), 1.0) if dyn else 0.0,
        roll_mode=min(min(c["margin_roll"] for c in dyn["cases"].values()), 1.0) if dyn else 0.0,
        short_period=min(min(c["margin"] for c in dyn["longitudinal"]["cases"].values()), 1.0) if dyn else 0.0,
        phugoid=min(dyn["longitudinal"]["margin_phugoid"], 1.0) if dyn else 0.0,
        stall_speed=(1 - perf["V_s_landing"] / P.stall_speed_max_ms) if P.stall_speed_max_ms else 1.0,
        brake_fits=0.0 if (not geom.brake.active or geom.brake.fits(geom.main_wheel)) else -1.0,
        nose_gear_fits=0.0 if winfo.get("nose_gear_fits", True) else -1.0,
        prop_data_range=0.0 if not perf.get("rpm_limited", st["rpm_limited"]) else -1.0,   # all full-throttle speeds
        converged=0.0 if converged else -1.0,
        wind_penetration=min(lc.get("wind_penetration", 0.0), 1.0),
        roll_entry_sideslip=(min(min(c["margin_roll_entry"] for c in dyn["cases"].values()), 1.0)
                             if dyn and roll_entry_active() else (0.0 if not dyn else 1.0)),   # 1 = not required
    )
    gck = gear_checks(geom, winfo, tail)          # gear + spar checks (weights.py)
    cons.update(spar_tube_fits=min(winfo["spar"]["fit"]["margin"], 1.0),
                spar_joiner_fits=1 - winfo["spar"]["joiner"]["util"],
                main_gear_fits=min(gck["main_gear_fits"], 1.0), tipback=min(gck["tipback"], 1.0),
                grass_clearance=min(gck["grass_clearance"], 1.0))
    winfo["gear_checks"] = gck
    assert tuple(cons) == CONS_KEYS
    if not rubber:
        cons["endurance"] = bmf["endurance_margin"] - 1
    detail = dict(geom=geom, aero=aero, pt=pt, perf=perf, bmf=bmf, masses=masses,
                  winfo=winfo, esc=esc, battery=batt, atm=atm, p_av=p_av, V_C=V_C,
                  throttle_cap=cap, throttle_needed=throttle_cap_update(1.0, perf, pt, W) if cap >= 1.0 else cap,
                  engine_out=eo_info, lateral=lat, controls=ctrl, tail=tail,
                  balance=bal, washout=washout, secs=secs, dynamics=dyn,
                  picks=None if fast else dict(ctrl=ctrl_choice, tail=tail_choice, rudder_cf=rudder_cf))
    return Result(True, m, tuple(x), combo, cons, detail, vs=float(perf["V_s_landing"]))


# ------------------------------------------------------------------ optimizer
SCREEN_S = np.geomspace(0.07, 0.45, 7)
SCREEN_AR = (5.0, 7.0, 9.5)


def screen(combo):
    """Cheap 2-D scan of wing area x aspect ratio (AR capped by the span limit).
    An earlier version scanned only along the span limit; that forced small
    wings to very high AR, which failed the tip-Reynolds constraint and hid
    good combinations from the optimizer. Returns the best Result (feasible
    preferred, else least violated)."""
    best = None
    pts = {(float(S), float(min(ar, P.span_max_m ** 2 / S)), 3.0) for S in SCREEN_S for ar in SCREEN_AR}
    for x in sorted(pts):
        r = evaluate(x, combo, fast=True)
        if not r.ok:
            continue
        key = (not r.feasible, r.violation if not r.feasible else r.score)
        if best is None or key < (not best.feasible, best.violation if not best.feasible else best.score):
            best = r
    return best


def optimize_multistart(combo, x0):
    """SLSQP from the given start and from a perturbed second start; the
    lightest feasible result wins (guards against local optima)."""
    S, AR, lt = x0[:3]
    alt = (S * 1.15, min(max(AR * 0.8, X_BOUNDS[1][0]), P.span_max_m ** 2 / (S * 1.15)), 2.6) \
        + tuple(x0[3:])
    return better(optimize(combo, x0), optimize(combo, alt))


MAX_PICK_ROUNDS = 3   # outer loop over the discrete picks (re-pick at the optimum until stable)


def better(a, b):
    """The better of two Results: feasible first, then lower score; else less violated."""
    if a is None:
        return b
    if b is None:
        return a
    ka = (not a.feasible, a.score if a.feasible else a.violation)
    kb = (not b.feasible, b.score if b.feasible else b.violation)
    return b if kb < ka else a


def picks_of(r):
    """The discrete picks a converged full-model evaluation settled on (None if incomplete)."""
    pk = r.detail.get("picks") if r is not None and r.ok else None
    return pk if pk and all(pk.get(k) is not None for k in ("ctrl", "tail", "rudder_cf")) else None


def optimize(combo, x0, maxiter=60):
    """SLSQP over the continuous variables with the discrete control-surface picks
    HELD FIXED (taken from x0's converged evaluation), so the objective and the
    constraints are smooth within a finite-difference step. Outer loop: re-pick
    at the optimum; if the picks change, re-optimize from there with the new
    picks (until they are stable, a set repeats, or MAX_PICK_ROUNDS). The best
    result of all rounds wins; it carries its picks in result.combo.picks."""
    free = replace(combo, picks=None)
    picks = picks_of(evaluate(x0, free))
    best, tried, x_start = None, [], tuple(x0)
    for _ in range(MAX_PICK_ROUNDS):
        r = _slsqp(replace(combo, picks=picks), x_start, maxiter)
        best = better(best, r)
        tried.append(picks)
        if not r.ok or picks is None:
            break
        new = picks_of(evaluate(r.x, free))
        if new is None or new in tried:
            break
        picks, x_start = new, tuple(r.x)
    return best


def _slsqp(combo, x0, maxiter=60):
    nx = len(x0)
    bounds = list(X_BOUNDS[:nx])
    if nx > 3:
        bounds[3] = (0.0, P.washout_max_deg)
    if nx > 4:
        bounds[4] = tuple(P.wing_taper_bounds)
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    to_z = lambda x: (np.asarray(x) - lo) / (hi - lo)
    to_x = lambda z: lo + np.clip(z, 0, 1) * (hi - lo)
    cache = {}
    n_cons = N_CONS + (combo.battery is not None)

    def ev(z):
        key = tuple(np.round(z, 10))
        if key not in cache:
            cache[key] = evaluate(to_x(z), combo)
        return cache[key]

    def f(z):
        r = ev(z)
        sc = r.score if r.ok else math.inf
        return sc if math.isfinite(sc) else 50.0

    def cons_fun(z):
        r = ev(z)
        if not r.ok:
            return -np.ones(n_cons)
        c = np.array(list(r.cons.values()), dtype=float)
        # SLSQP needs finite values: NaN/inf margins (e.g. an infinite ground roll) -> large finite
        return np.clip(np.nan_to_num(c, nan=-10.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)

    res = minimize(f, to_z(x0), method="SLSQP", bounds=[(0, 1)] * nx,
                   constraints=[{"type": "ineq", "fun": cons_fun}],
                   options=dict(maxiter=maxiter, ftol=1e-6, eps=2e-3))
    best = ev(res.x)
    # keep the best feasible point the optimizer visited
    feas = [r for r in cache.values() if r.feasible]
    if feas:
        cand = min(feas, key=lambda r: r.score)
        if not best.feasible or cand.score < best.score:
            best = cand
    return best


# ------------------------------------------------------------------ search
def propulsion_combos():
    """Motor x prop x battery family, pre-filtered on the static operating
    point (motor current limit, prop data range, ESC availability)."""
    atm = atmosphere()
    out = []
    for fam in battery_families():
        ref = fam.make(45.0)
        for m in motors().values():
            if fam.s > m.max_cells:
                continue
            for p in props().values():
                ft = Powertrain(m, p, ref, atm.rho, avionics_power_w()).full_throttle()
                I = float(ft["I_motor"][0])
                if ft["rpm_limited"][0] or I < 0.25 * m.imax:   # out of data / dead weight
                    continue
                # over-propped is OK if a throttle cap of ~0.6 brings it within limits
                I_cap = float(Powertrain(m, p, ref, atm.rho, avionics_power_w(), 0.6)
                              .full_throttle()["I_motor"][0])
                if I_cap > m.imax or pick_esc(min(I, m.imax), fam.s) is None:
                    continue
                out.append((m.name, p.name, fam, float(ft["T"][0])))
    return out


# ------------------------------------------------------------------ worker pool
JOB_TIMEOUT_S = 7200.0   # catches HUNG jobs only: a full-model multistart job legitimately takes ~15-35 min
                         # (10 workers sharing the CPU); env SIZING_JOB_TIMEOUT_S
POOL_POLL_S = 2.0


def _worker_init():
    single_thread_env()                       # (inherited already; kept for executors made elsewhere)


def _call(fn, args):
    """Runs one job in a worker; an exception comes back as text instead of
    killing the whole map."""
    try:
        return True, fn(args)
    except Exception:                         # noqa: BLE001 - keep the search going
        return False, traceback.format_exc()


class Pool:
    """ONE persistent process pool for a whole run (catalog / polar caches stay
    warm in the workers). spawn start method (fork after numpy/BLAS and
    NeuralFoil are loaded can deadlock, notably on macOS), one BLAS thread per
    worker, jobs submitted individually and collected as they complete, each
    job guarded (an exception is logged and gives None), and a per-job timeout:
    a job running longer than `timeout` s is logged and skipped and the pool is
    recycled (its stuck worker terminated) before the remaining jobs resume.
    workers=0 runs the jobs inline (no subprocesses, no timeout; debugging)."""

    MAX_RESTARTS = 4

    def __init__(self, workers=None, timeout=None, log=print, context="spawn"):
        self.workers = workers
        self.timeout = float(timeout if timeout is not None else
                             os.environ.get("SIZING_JOB_TIMEOUT_S", JOB_TIMEOUT_S))
        self.log, self.context, self._ex = log, context, None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _executor(self):
        if self._ex is None:
            single_thread_env()
            self._ex = ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context(self.context),
                                           initializer=_worker_init)
        return self._ex

    def _recycle(self):
        ex, self._ex = self._ex, None
        if ex is None:
            return
        procs = list((getattr(ex, "_processes", None) or {}).values())
        ex.shutdown(wait=False, cancel_futures=True)
        for pr in procs:                       # a stuck worker never returns: terminate it
            try:
                if pr.is_alive():
                    pr.terminate()
                pr.join(timeout=5)
            except Exception:                  # noqa: BLE001
                pass

    def close(self):
        if self._ex is not None:
            self._ex.shutdown(wait=True, cancel_futures=True)
            self._ex = None

    def map(self, fn, jobs, label="job"):
        """[fn(job) for job in jobs] in parallel; None for a job that raised,
        timed out or whose worker died."""
        jobs = list(jobs)
        out = [None] * len(jobs)
        if self.workers == 0:
            for i, j in enumerate(jobs):
                ok, val = _call(fn, j)
                out[i] = val if ok else self._failed(label, i, j, val)
            return out
        todo, restarts = list(range(len(jobs))), 0
        while todo:
            ex = self._executor()
            futs = {ex.submit(_call, fn, jobs[i]): i for i in todo}
            todo, started, pending, recycle = [], {}, set(futs), False
            while pending:
                done, pending = wait(pending, timeout=POOL_POLL_S, return_when=FIRST_COMPLETED)
                now = time.monotonic()             # not wall time: a sleeping machine does not
                                                   # count against a job (macOS: pauses in sleep)
                for f in done:
                    i = futs[f]
                    try:
                        ok, val = f.result()
                    except Exception as e:     # noqa: BLE001 - BrokenProcessPool: a worker died
                        todo.append(i)
                        recycle = True
                        self.log(f"[pool] {label} {i}: worker lost ({type(e).__name__}); will retry")
                        continue
                    out[i] = val if ok else self._failed(label, i, jobs[i], val)
                for f in pending:              # running() = handed to a worker (or next in its queue)
                    if f not in started and f.running():
                        started[f] = now
                stuck = [f for f in pending if f in started and now - started[f] > self.timeout]
                if stuck:
                    for f in stuck:
                        i = futs[f]
                        self.log(f"[pool] {label} {i} exceeded {self.timeout:.0f} s - skipped "
                                 f"({_describe(jobs[i])})")
                    todo += [futs[f] for f in pending if f not in stuck]
                    pending, recycle = set(), True
            if recycle:
                restarts += 1
                self._recycle()
                if restarts > self.MAX_RESTARTS and todo:
                    self.log(f"[pool] {label}: giving up on {len(todo)} jobs after {restarts} pool restarts")
                    break
        return out

    def _failed(self, label, i, job, tb):
        self.log(f"[pool] {label} {i} raised ({_describe(job)}):\n{tb.rstrip()}")
        return None


def _describe(job):
    for a in (job if isinstance(job, tuple) else (job,)):
        if isinstance(a, Combo):
            return a.label()
    return repr(job)[:160]


def _screen_job(args):
    af, cons_, mname, pname, fam = args
    try:
        r = screen(Combo(af, cons_, mname, pname, family=fam))
    except Exception as e:                    # noqa: BLE001 - one bad combination must not stop the search
        print(f"screen failed: {af} {cons_} {mname} {pname} {fam.name}: {type(e).__name__}: {e}")
        return None
    if r is None:
        return None
    return (r.feasible, r.score, r.violation, r.x, af, cons_, mname, pname, fam.name)


def max_combos():
    """SIZING_MAX_COMBOS (or conceptual.py --max-combos): restrict the search to N
    powertrains - for testing the pipeline / pool only, never for a design."""
    v = os.environ.get("SIZING_MAX_COMBOS")
    return int(v) if v else None


def _restrict(combos, n):
    """n powertrains spread evenly over the static-thrust range."""
    if not n or n >= len(combos):
        return combos
    order = sorted(range(len(combos)), key=lambda i: combos[i][3])
    idx = sorted({order[round(k * (len(order) - 1) / max(n - 1, 1))] for k in range(n)})
    return [combos[i] for i in idx]


def run(verbose=True, workers=None, pool=None, limit=None):
    """Staged search A-B-C-D-T (module docstring). `pool`: a Pool to reuse
    (conceptual.py passes one for the whole run); `limit`: restrict to that many
    powertrains (default SIZING_MAX_COMBOS; None = all)."""
    t0 = time.time()
    _log = print if verbose else (lambda *a, **k: None)

    def log(msg):
        _log(f"{msg}   [{time.time() - t0:5.0f} s]", flush=True)
    own = pool is None
    pool = pool or Pool(workers, log=_log)
    try:
        return _run(pool, log, _log, limit if limit is not None else max_combos())
    finally:
        if own:
            pool.close()


def _run(pool, log, _log, limit):
    fams = {f.name: f for f in battery_families()}
    combos = propulsion_combos()
    log(f"[B0] {len(combos)} motor/prop/battery-family combinations pass the static check")
    if limit:
        combos = _restrict(combos, limit)
        log(f"[B0] RESTRICTED search (SIZING_MAX_COMBOS={limit}): {len(combos)} combinations - "
            "pipeline test only, not a design result")
    n_cand = min(12, limit) if limit else 12

    # ---- A: airframe technology, screened with a stratified sample of powertrains
    order = sorted(range(len(combos)), key=lambda i: combos[i][3])
    refs = [combos[i] for i in order[::max(1, len(order) // 36)]]
    jobs = [(af, cn, r[0], r[1], r[2]) for af in wing_airfoil_names() for cn in P.wing_constructions for r in refs]
    resA = [r for r in pool.map(_screen_job, jobs, "A-screen") if r is not None]
    tech = {}
    for feas, sc, viol, x, af, cn, *_ in resA:
        k = (af, cn)
        tech[k] = min(tech.get(k, math.inf), sc if feas else 100 + viol)
    ranked = sorted(tech.items(), key=lambda kv: kv[1])
    log(f"[A ] {len(jobs)} screens; airframe technology ranking (best screened score = mass + stall-speed "
        "worth, kg):")
    for (af, cn), sc in ranked:
        _log(f"       {af:9s} {cn:14s} {sc:7.3f}" if sc < 100 else f"       {af:9s} {cn:14s} infeasible")
    top_tech = [k for k, _ in ranked[:3]]

    # ---- B: every powertrain with the top airframe technologies
    jobs = [(af, cn, c[0], c[1], c[2]) for (af, cn) in top_tech for c in combos]
    resB = [r for r in pool.map(_screen_job, jobs, "B-screen") if r is not None]
    feasB = sorted([r for r in resB if r[0]], key=lambda r: r[1])
    log(f"[B ] screened {len(jobs)} designs, {len(feasB)} feasible")
    if not feasB:
        raise RuntimeError("no feasible design found in screening - check requirements/inputs")

    # ---- C: full model (control surfaces, elevator, takeoff technique) for the best
    #         distinct candidates, in each control-surface configuration
    seen, cand = set(), []
    for r in feasB:
        key = (r[6], r[7], r[8])
        if key in seen:
            continue
        seen.add(key)
        cand.append(r)
        if len(cand) >= n_cand:
            break
    jobsC = [(Combo(r[4], r[5], r[6], r[7], family=fams[r[8]], controls=cfg), r[3], True)
             for r in cand for cfg in CONTROL_CONFIGS]
    resC = pool.map(_opt_job, jobsC, "C-optimize")
    resC = sorted([r for r in resC if r is not None and r.feasible], key=lambda r: r.score)
    log(f"[C ] refined {len(jobsC)} candidate x control-configuration designs (multi-start SLSQP), "
        f"{len(resC)} feasible")
    if not resC:
        raise RuntimeError("no feasible design with control surfaces sized")

    # ---- D: snap to real batteries - the best 12 overall PLUS the best 2 of every
    #         battery family, so no single chemistry can crowd out the others
    pick = list(resC[:n_cand])
    for fam_name in {r.combo.family.name for r in resC}:
        pick += [r for r in resC if r.combo.family.name == fam_name][:2]
    pick = list({id(r): r for r in pick}.values())
    jobsD = []
    for r in pick:
        fam = r.combo.family
        e_req = r.detail["bmf"]["energy_required_wh"]
        opts = sorted([b for b in fam.options() if b.energy_wh >= 0.9 * e_req], key=lambda b: b.mass_kg)[:3]
        for b in opts:
            c = replace(r.combo, family=None, battery=b)
            jobsD.append((c, r.x, False))
    resD = pool.map(_opt_job, jobsD, "D-battery")
    resD = sorted([r for r in resD if r is not None and r.feasible], key=lambda r: r.score)
    log(f"[D ] {len(resD)} feasible designs with real catalog batteries (of {len(jobsD)})")
    if not resD:
        raise RuntimeError("no feasible design with a real battery")

    # ---- T: wing twist - every tip airfoil (aerodynamic twist) with washout as a
    #         4th optimizer variable (geometric twist), for the best 3 designs
    jobsT = []
    for r in resD[:3]:
        for tip in wing_airfoil_names():
            c = replace(r.combo, tip_airfoil=tip)
            jobsT.append((c, tuple(r.x[:3]) + (1.0, P.wing_taper), False))   # washout AND taper free
    resT = pool.map(_opt_job, jobsT, "T-twist")
    final = sorted([r for r in resD + resT if r is not None and r.feasible], key=lambda r: r.score)
    log(f"[T ] twist / tip-airfoil refinement: {len(jobsT)} designs")
    return final


def _study(pool, workers, fn, jobs, label):
    own = pool is None
    pool = pool or Pool(workers)
    try:
        return pool.map(fn, jobs, label)
    finally:
        if own:
            pool.close()


def _row(r, **key):
    """Trade-study row; the stripped Result rides along under '_result' (never
    written to JSON) so a better study design can compete for the final pick."""
    if r is None or not r.ok:
        return dict(key, ok=False)
    return dict(key, ok=True, feasible=r.feasible, misses=[k for k, v in r.cons.items() if v < -1e-4],
                **r.detail["summary"], _result=r)


def twist_study(best, workers=None, pool=None):
    """Trade study for the winning design: every tip airfoil x fixed washout,
    each re-optimized (S, AR, tail arm) with the same parts. Returns rows."""
    washouts = (0.0, 2.0, 4.0, 6.0)
    jobs = []
    for tip in wing_airfoil_names():
        for w in washouts:
            c = replace(best.combo, tip_airfoil=tip, washout=w, taper=_taper_of(best))
            jobs.append((c, tuple(best.x[:3]), False))
    res = _study(pool, workers, _opt_job_full, jobs, "twist-study")
    return [_row(r, tip=c.tip_airfoil, washout=c.washout) for (c, _, _), r in zip(jobs, res)]


def _taper_of(r):
    return float(r.x[4]) if len(r.x) > 4 else (r.combo.taper if r.combo.taper is not None else P.wing_taper)


TAPERS = (0.35, 0.45, 0.6, 0.8, 1.0)


def taper_study(best, workers=None, pool=None):
    """Trade study for the winning design: fixed taper ratios, each re-optimized
    (S, AR, tail arm, washout) with the same parts. Shows why the optimizer's
    taper wins (tip Reynolds number, stall location, span efficiency)."""
    jobs = [(replace(best.combo, taper=t), tuple(best.x[:4]), False) for t in TAPERS]
    res = _study(pool, workers, _opt_job_full, jobs, "taper-study")
    return [_row(r, taper=c.taper) for (c, _, _), r in zip(jobs, res)]


STALL_CAPS = (8.5, 9.0, 9.5, 10.0, 11.0, 12.0, 13.0, 15.0)


def stall_study(best, workers=None, pool=None):
    """Trade study for the winning design: the LIGHTEST design (mass objective,
    stall-speed weight 0) at each stall-speed cap, same parts, re-optimized
    (S, AR, tail arm, washout). Shows what each m/s of stall speed costs.
    (Row feasibility is under the cap; the '_result' is re-evaluated with the
    nominal parameters before it may compete for the final design.)"""
    jobs = [(best.combo, tuple(best.x), cap) for cap in STALL_CAPS]
    res = _study(pool, workers, _opt_job_cap, jobs, "stall-study")
    return [_row(r, cap=cap) for (_, _, cap), r in zip(jobs, res)]


def study_results(*studies):
    """The Results behind trade-study rows - candidates for the final design
    (re-evaluate them with the nominal parameters before comparing)."""
    return [r["_result"] for rows in studies if rows for r in rows if r.get("_result") is not None]


def _opt_job_cap(args):
    combo, x0, cap = args
    with P.override(stall_speed_max_ms=cap, stall_speed_weight_g_per_ms=0.0):
        r = optimize_multistart(combo, x0)
        if r.ok:
            r.detail["summary"] = _summary(r)
    return _strip(r, keep=("bmf", "summary"))


def _opt_job(args):
    combo, x0, multistart = args
    return _strip(optimize_multistart(combo, x0) if multistart else optimize(combo, x0))


def _summary(r):
    d = r.detail
    p, g, a = d["perf"], d["geom"], d["aero"]
    return dict(m=r.m, score=r.score, V_s_landing=r.vs, span=g.b, S=g.S, AR=g.AR, taper_ratio=g.wing.taper,
                c_root=g.wing.c_root, c_tip=g.wing.c_tip,
                tip_re=d["atm"].rho * p["loiter"]["V"] * g.wing.c_tip / d["atm"].mu,
                W_S=r.m * G0 / g.S, V_td=p["V_td"], takeoff_pavement_m=p["takeoff_pavement"]["s"],
                landing_pavement_m=p["s_landing_pavement"], endurance_margin=d["bmf"]["endurance_margin"],
                loiter_min=d["bmf"]["loiter_max_min"],
                landing_m=p["s_landing"], takeoff_m=p["takeoff"]["s"], CLmax=p["CLmax"],
                CLmax_landing=p["CLmax_landing"], stall_eta=p["stall_eta"],
                stall_eta_landing=p["stall_eta_landing"], e=a.e, LD_loiter=p["loiter"]["LD"],
                pb2v=d["controls"]["aileron"]["pb2v"] if d["controls"] else None,
                x=tuple(float(v) for v in r.x))


def _opt_job_full(args):
    combo, x0, multistart = args
    r = optimize_multistart(combo, x0) if multistart else optimize(combo, x0)
    if r.ok:
        r.detail["summary"] = _summary(r)
    return _strip(r, keep=("bmf", "summary"))


def _strip(r, keep=("bmf",)):
    """Results cross process boundaries - drop heavy objects, re-evaluate later
    (combo.picks carries the discrete picks, so the re-evaluation reproduces it)."""
    if r is None:
        return None
    keep = {k: r.detail[k] for k in keep if k in r.detail}
    return Result(r.ok, r.m, r.x, r.combo, r.cons, keep, r.vs)
