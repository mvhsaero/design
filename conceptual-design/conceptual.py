"""
CONCEPTUAL DESIGN - entry point.

    .venv/bin/python conceptual-design/conceptual.py          (from design/)

Runs the sizing loop (sizing.py) and writes
    outputs/design_point.json      -> hand-off to preliminary design (AeroSandbox)
    outputs/constraint_diagram.png
    outputs/report.txt             (everything printed below, incl. the search log)
and prints the design point, an overall FEASIBLE / INFEASIBLE verdict, every
constraint margin, BMF breakdown, mass breakdown, the inputs the team still
has to measure, and a sensitivity table. Exit status 1 when the reported
design misses any constraint.

Flags
    --evaluate          skip the search; re-evaluate the saved design point
    --twist / --stall / --taper   with --evaluate: re-run that trade study
    --workers N         worker processes (default: all cores)
    --job-timeout S     per-job timeout in the pool [s] (default sizing.JOB_TIMEOUT_S)
    --max-combos N      RESTRICTED search over N powertrains (pipeline/pool test only)
    --out DIR           write the outputs to DIR instead of outputs/

The battery-mass-fraction equations from "Electric Propulsion Fundamentals
(Metric)" live in propulsion.py; mission.py applies them per segment with
CALCULATED L/D, speeds, efficiencies and battery specific energy.
"""
import io
import io
import json
import math
import os
import sys
import time
from types import SimpleNamespace

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):      # before numpy: one BLAS thread per process (see sizing.Pool)
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

import requirements  # noqa: F401
import constraints
import sizing
from atmosphere import G0
from catalog import airfoil, real_batteries
from parameters import P

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")

# values the first version of this file ASSUMED - shown next to what is now calculated
OLD_ASSUMED = dict(LD=10.0, V=15.0, eta_prop=0.65, eta_b2s=0.80, U=150.0, roc=2.5)

SENSITIVITY = [
    ("mu_grass_ref", 0.07, 0.15), ("bekker_n", 0.5, 1.1), ("mu_brake_grass", 0.10, 0.30),
    ("cg_balance_tol_m", 0.001, 0.004), ("mass_sigma_structure", 0.08, 0.25),
    ("eta_esc", 0.90, 0.97), ("avionics_power_factor", 0.7, 1.5),
    ("weight_growth_allowance", 0.0, 0.20), ("wing_internal_ratio", 0.2, 0.6),
    ("fus_frames_ratio", 0.10, 0.40), ("roughness_k_m", 1e-5, 1e-4),
    ("leak_protub_frac", 0.02, 0.10), ("q_gear", 1.0, 1.5),
    ("lipo_sag_at_rated_v", 0.25, 0.6), ("prop_mass_10in_kg", 0.018, 0.030),
    ("isa_temp_offset_K", 0.0, 25.0), ("field_elevation_m", 0.0, 1500.0),
]


def _f(x, nd=3):
    return float(round(float(x), nd))


def _rel(p):
    r = os.path.relpath(p)
    return p if r.startswith("..") else r


def flight_thrust_table(best):
    """Thrust AVAILABLE (at the throttle cap) vs. drag at the speeds that size the
    aircraft. Thrust comes from the APC CT(J, RPM) data at each airspeed with the
    motor/battery operating point solved there - not from static thrust."""
    from propulsion import V_GRID
    d = best.detail
    perf, pt = d["perf"], d["pt"]
    ft = pt.full_throttle()
    W = best.m * G0
    pts = [("static (V=0)", 0.0), ("liftoff 1.1 Vs", perf["takeoff"]["V_lo"]),
           ("V_mc engine-out 1.2 Vs", d["engine_out"].get("V_mc", P.vmc_ratio * perf["V_s"])),
           ("loiter", perf["loiter"]["V"]), ("best climb V_y", perf["climb"]["V"]),
           ("max level speed", perf["V_max"])]
    rows = []
    for name, V in pts:
        it = lambda arr: float(np.interp(V, V_GRID, arr))
        T, Ps = it(ft["T"]), it(ft["P_shaft"])
        Dl = it(perf["D_curve"]) if V >= perf["V_s"] else float("nan")
        rows.append(dict(point=name, V_ms=_f(V, 2), thrust_avail_N=_f(T, 3),
                         thrust_per_weight=_f(T / W, 3),
                         drag_level_N=_f(Dl, 3) if Dl == Dl else None,
                         excess_N=_f(T - Dl, 3) if Dl == Dl else None,
                         eta_prop=_f(T * V / Ps, 3) if Ps > 0 else None,
                         rpm=_f(it(ft["rpm"]), 0), I_motor_A=_f(it(ft["I_motor"]), 2),
                         I_batt_A=_f(it(ft["I_batt"]), 2)))
    lo = perf["loiter"]
    rows.append(dict(point="loiter (thrust REQUIRED, part throttle)", V_ms=_f(lo["V"], 2),
                     thrust_avail_N=_f(lo["D"], 3), thrust_per_weight=_f(lo["D"] / W, 3),
                     drag_level_N=_f(lo["D"], 3), excess_N=0.0, eta_prop=_f(lo["eta_prop"], 3),
                     rpm=_f(lo["rpm"], 0), I_motor_A=None, I_batt_A=_f(lo["I_batt"], 2),
                     duty=_f(lo["duty"], 3)))
    return rows


def print_taper(rows, best):
    t_now = best.detail["geom"].wing.taper
    print("\n TAPER TRADE STUDY  (fixed taper ratio, each re-optimized S, AR, tail arm, washout; same parts)")
    print(f"  {'taper':>5s} {'mass kg':>8s} {'score':>7s} {'span':>6s} {'AR':>5s} {'root mm':>7s} {'tip mm':>6s} "
          f"{'tip Re':>6s} {'V_s':>5s} {'stall@':>6s} {'e':>6s} {'loiter':>7s}  status")
    for r in rows:
        if not r.get("ok"):
            print(f"  {r['taper']:5.2f}  (did not converge)")
            continue
        st = "ok" if r["feasible"] else "misses " + "+".join(r["misses"])
        print(f"  {r['taper']:5.2f} {r['m']:8.4f} {r['score']:7.4f} {r['span']:6.3f} {r['AR']:5.2f} "
              f"{r['c_root'] * 1000:7.0f} {r['c_tip'] * 1000:6.0f} {r['tip_re'] / 1e3:5.0f}k {r['V_s_landing']:5.2f} "
              f"{r['stall_eta']:6.0%} {r['e']:6.3f} {r['loiter_min']:6.1f}m  {st}")
    print(f"  (optimizer's free choice: taper {t_now:.3f})")


def print_twist(rows, best):
    root = best.combo.airfoil
    tip_now = best.combo.tip_airfoil or root
    print(f"\n TWIST TRADE STUDY  (root {root}; each row re-optimized S, AR, tail arm with the same parts)")
    print("   aerodynamic twist = different tip airfoil (lofted root->tip); geometric twist = washout")
    print(f"  {'tip airfoil':11s} {'washout':>7s} {'score':>7s} {'mass kg':>8s} {'span m':>7s} {'loiter':>7s} "
          f"{'landing':>8s} {'CLmax':>6s} {'CLmax_L':>7s} {'stall@':>7s} {'e':>6s} {'L/D':>6s}  status")
    for r in sorted(rows, key=lambda r: (r["tip"] != root, r["tip"], r["washout"])):
        if not r.get("ok"):
            print(f"  {r['tip']:11s} {r['washout']:7.1f}   (did not converge)")
            continue
        mark = " <- chosen" if (r["tip"] == tip_now and abs(r["washout"] - best.detail["washout"]) < 0.05) else ""
        st = "ok" if r["feasible"] else "misses " + "+".join(r["misses"])
        print(f"  {r['tip']:11s} {r['washout']:7.1f} {r.get('score', float('nan')):7.4f} {r['m']:8.4f} "
              f"{r['span']:7.3f} {r['loiter_min']:6.1f}m "
              f"{r['landing_m']:7.1f}m {r['CLmax']:6.3f} {r['CLmax_landing']:7.3f} {r['stall_eta']:6.0%} "
              f"{r['e']:6.3f} {r['LD_loiter']:6.2f}  {st}{mark}")
    print(f"  (optimizer's free choice: tip {tip_now}, washout {best.detail['washout']:.2f} deg)")


def endurance_target():
    return P.endurance_min * (1 + P.endurance_design_margin)


def endurance_status(loiter_min):
    """'' (meets the design target), or which of the two endurance levels is missed:
    the sizing target (requirement + design margin) or the requirement itself."""
    if loiter_min < P.endurance_min - 1e-9:
        return f"MISSES {P.endurance_min:g} min requirement"
    if loiter_min < endurance_target() * (1 - 1e-4):
        return f"below {endurance_target():g} min design target"
    return ""


def case_tag(c):
    """Sensitivity-case verdict text (empty when the frozen design still passes)."""
    tags = []
    if c.get("misses"):
        tags.append("MISSES " + "+".join(c["misses"]))
    if c.get("endurance"):
        tags.append(c["endurance"])
    return (" " + ", ".join(tags)) if tags else ""


def sensitivity(best):
    base = best.detail["bmf"]
    rows = []
    for name, lo, hi in SENSITIVITY:
        row = dict(param=name, base=getattr(P, name), cases=[])
        for v in (lo, hi):
            with P.override(**{name: v}):
                r = sizing.evaluate(best.x, best.combo)
            if not r.ok:
                row["cases"].append(dict(value=v, ok=False))
                continue
            p, b = r.detail["perf"], r.detail["bmf"]
            row["cases"].append(dict(value=v, ok=True, feasible=r.feasible,
                                     misses=[k for k, c in r.cons.items() if c < -1e-4 and k != "endurance"],
                                     endurance=endurance_status(b["loiter_max_min"]),
                                     loiter_min=b["loiter_max_min"],
                                     d_loiter_min=b["loiter_max_min"] - base["loiter_max_min"],
                                     takeoff_m=p["takeoff"]["s"], landing_m=p["s_landing"], m=r.m))
        rows.append(row)
    def impact(c):          # worst fractional change against any requirement
        if not c.get("ok"):
            return 99.0
        base_to, base_ld = best.detail["perf"]["takeoff"]["s"], best.detail["perf"]["s_landing"]
        return max(abs(c["d_loiter_min"]) / P.endurance_min,
                   abs(c["takeoff_m"] - base_to) / P.takeoff_roll_max_grass_m,
                   abs(c["landing_m"] - base_ld) / P.landing_roll_max_grass_m)
    rows.sort(key=lambda r: -max(impact(c) for c in r["cases"]))
    return rows


def print_balance(best):
    b, tl, g = best.detail["balance"], best.detail["tail"], best.detail["geom"]
    if not b:
        return
    c = g.wing.mac
    print("\n BALANCE  (CG band from the as-built scatter; scissor plot hangs it from the aft limit)")
    print(f"  as-built CG scatter 1-sigma {b['sigma_x'] * 1000:.1f} mm; x{P.cg_coverage_sigma:.0f} = "
          f"{P.cg_coverage_sigma * b['sigma_x'] * 1000:.1f} mm, battery slide corrects "
          f"{b['slide_authority'] * 1000:.1f} mm, balancing accuracy +/-{P.cg_balance_tol_m * 1000:.1f} mm")
    print(f"  -> CG band {b['band_m'] * 1000:.1f} mm = {b['band_frac_mac']:.1%} MAC "
          f"(was 15% MAC from the fixed 5-20% static-margin range)")
    print(f"  stability line: aft CG {tl['h_cg_aft']:.1%} MAC = NP {tl['h_n']:.1%} - {P.static_margin_min:.0%};  "
          f"control line: forward CG {tl['h_cg_fwd']:.1%} MAC (elevator {tl['elevator']['ratio']:.2f}x required)")
    print(f"  wing placed at x_qc {g.x_qc * 1000:.0f} mm so the nominal CG ({b['x_cg'] * 1000:.0f} mm, "
          f"{b['h_cg']:.1%} MAC) sits mid-band" + ("  [CLAMPED: wing at the nose]" if g.x_qc_clamped else ""))
    top = sorted(b["items"], key=lambda i: -abs(i["sigma"] * i["m"] * (i["x"] - b["x_cg"])))[:5]
    print("  biggest scatter contributors: " + ", ".join(
        f"{i['name']} ({i['sigma'] * i['m'] * abs(i['x'] - b['x_cg']) / b['m'] * 1000:.2f} mm)" for i in top))


def print_lateral(best):
    lat = best.detail.get("lateral")
    if not lat:
        return
    eo, xw, dv = lat["engine_out"], lat["crosswind"], lat["derivatives"]
    print("\n COUPLED LATERAL-DIRECTIONAL TRIM  (side force + roll + yaw solved together)")
    print(f"  derivatives /rad: Cn_beta {dv['cn_beta']:+.3f} (fuselage {dv['cn_beta_fus']:+.3f}), "
          f"Cl_beta {dv['cl_beta']:+.3f} (wing height {dv.get('cl_beta_height', 0):+.3f}, "
          f"dihedral {dv.get('cl_beta_dihedral', 0):+.3f}), "
          f"CY_beta {dv['cy_beta']:+.3f}, full aileron Cl {dv['cl_aileron_full']:.4f} / adverse Cn {dv['cn_aileron_full']:+.4f}")
    print(f"  {'case':28s} {'V':>5s} {'bank':>6s} {'slip':>6s} {'aileron':>8s} {'rudder':>7s} {'usable':>7s} {'fin a':>6s}")
    xw_name = f"crosswind {xw['V_crosswind']:.1f} m/s from right" if xw else "crosswind"
    for name, c in (("engine-out (right motor dead)", eo), (xw_name, xw)):
        if c:
            print(f"  {name:28s} {c['V']:5.1f} {c['phi_deg']:+6.1f} {c['beta_deg']:+6.1f} {c['aileron_frac']:+8.0%} "
                  f"{c['rudder_deg']:+7.1f} {c['rudder_usable_deg']:7.1f} {c['fin_alpha_deg']:+6.1f}")
    if eo:
        oei = lat.get("oei") or {}
        if oei:
            print(f"  engine-out throttle: the FC limits the live motor to {oei['throttle']:.2f} ESC duty -> one-engine "
                  f"climb gradient {oei['gradient'] * 100:+.1f}% at {oei['V']:.1f} m/s (required "
                  f">= {oei['gradient_min'] * 100:.1f}%; full throttle would give {oei['gradient_full_throttle'] * 100:+.1f}%)")
        print(f"  engine-out: {eo['T_one']:.2f} N live motor + {eo['D_dead_prop']:.2f} N stopped-prop drag at "
              f"{eo['V']:.1f} m/s -> yaw {eo['yaw_moment']:.3f} N.m; slipstream roll {eo['roll_moment']:.3f} N.m "
              f"(+{eo['slipstream_dV']:.1f} m/s over the wing). Fin needed {lat['sv_needed']:.4f} m^2 "
              f"({lat['rudder_cf']:.0%} rudder)")


def print_dynamics(best):
    dy = best.detail.get("dynamics")
    if not dy:
        return
    print("\n DYNAMIC STABILITY  (linear modes; MIL-F-8785C Level 1, Class I)")
    print(f"  dihedral {dy['dihedral_deg']:.2f} deg each panel (smallest meeting the spiral requirement); "
          f"Ixx {dy['Ixx'] * 1e3:.1f}, Izz {dy['Izz'] * 1e3:.1f} g.m^2")
    print(f"  {'condition':10s} {'V':>5s} {'DR zeta':>8s} {'DR wn':>6s} {'zeta.wn':>8s} {'DR period':>9s} "
          f"{'spiral T2':>10s} {'roll tau':>9s}")
    for k, c in dy["cases"].items():
        t2 = "stable" if c["spiral_stable"] else f"{c['spiral_t2']:.1f} s"
        print(f"  {k:10s} {c['V']:5.1f} {c['dutch_roll_zeta']:8.3f} {c['dutch_roll_omega']:6.2f} "
              f"{c['dutch_roll_zeta_omega']:8.2f} {c['dutch_roll_period']:8.2f}s {t2:>10s} {c['roll_tau']:8.3f}s")
    lg = dy.get("longitudinal")
    if lg:
        for k, c in lg["cases"].items():
            print(f"  pitch, {k:10s}: short period zeta {c['short_period_zeta']:.2f}, wn {c['short_period_omega']:.1f} rad/s "
                  f"(static margin {c['static_margin']:.1%})")
        print(f"  phugoid: period {lg['phugoid_period']:.1f} s, zeta {lg['phugoid_zeta']:.3f}   "
              f"(short period {P.short_period_zeta_min}-{P.short_period_zeta_max}, phugoid >= {P.phugoid_zeta_min})")
    print(f"  requirements: zeta >= {P.dutch_roll_zeta_min}, zeta.wn >= {P.dutch_roll_zeta_omega_min} rad/s; "
          f"spiral T2 >= {P.spiral_t2_min_B_s:.0f} s (loiter) / {P.spiral_t2_min_C_s:.0f} s (approach); "
          f"roll tau <= {P.roll_tau_max_B_s} / {P.roll_tau_max_C_s} s")


def print_landing(best):
    p = best.detail["perf"]
    ap = p["approach"]
    print("\n LANDING / APPROACH  (stall speeds trimmed at the forward CG; deflected-surface drag included)")
    print(f"  V_stall landing {p['V_s_landing']:.2f} m/s (wing CLmax {p['CLmax_landing']:.3f}, trimmed "
          f"{p['CLmax_landing_trimmed']:.3f}); touchdown {p['V_td']:.1f} m/s; approach {ap['V']:.1f} m/s")
    if ap.get("trim"):
        t = ap["trim"]
        print(f"  approach trim: tail CL {t['CL_tail']:+.3f}, elevator {t['elevator_deg']:+.1f} deg, trim drag "
              f"{t['dCD'] * 1e4:.0f} counts; glide (motors idle) {ap['glide_deg']:.1f} deg; balked-landing "
              f"gradient {ap['balked_gradient']:.3f}")
    mg, mp = p["mu_grass"], p["mu_pavement"]
    print(f"  wheels: grass rolling mu {mg['roll']:.3f} (main {mg['main']:.3f}, nose {mg['nose']:.3f}); braked "
          f"{mg['brake']:.3f} grass / {mp['brake']:.3f} pavement" + ("" if mg["braked"] else "  (NO BRAKES)"))
    crow = p.get("crow")
    print(f"  braked roll: grass {p['s_landing']:.1f} m, pavement {p['s_landing_pavement']:.1f} m "
          f"(after {P.brake_delay_s:.0f} s free roll)" + (
              f"; crow ailerons up {crow['deflection_up_deg']:.0f} deg (without crow {p['s_landing_nocrow']:.1f} m)"
              if crow else ""))


def print_wheels(rows):
    print("\n WHEEL TRADE STUDY  (design frozen; same wheel on all three legs)")
    print(f"  {'wheel':14s} {'d mm':>5s} {'mass g':>7s} {'gear CD':>8s} {'grass mu':>8s} {'TO grass':>9s} "
          f"{'LDG grass':>9s} {'brake':>6s}")
    for r in rows:
        if not r.get("ok"):
            print(f"  {r['wheel']:14s} (failed)")
            continue
        mark = "  <- chosen" if r["chosen"] else ""
        print(f"  {r['wheel']:14s} {r['d_mm']:5.0f} {r['m'] * 1000:7.1f} {r['CD_gear'] * 1e4:7.0f}c {r['mu_grass']:8.3f} "
              f"{r['takeoff_grass_m']:8.1f}m {r['landing_grass_m']:8.1f}m {'fits' if r['brake_fits'] else 'NO':>6s}{mark}")


def print_stall(rows, best):
    print("\n STALL-SPEED TRADE STUDY  (lightest design at each stall-speed cap, same parts, re-optimized)")
    print(f"  {'cap':>5s} {'V_s':>6s} {'mass kg':>8s} {'score':>7s} {'S m2':>7s} {'AR':>5s} {'span':>6s} "
          f"{'W/S g/dm2':>9s} {'V_td':>5s} {'TO grs':>7s} {'LDG grs':>7s}  status")
    for r in rows:
        if not r.get("ok"):
            print(f"  {r['cap']:5.1f}  (did not converge)")
            continue
        st = "ok" if r["feasible"] else "misses " + "+".join(r["misses"])
        print(f"  {r['cap']:5.1f} {r['V_s_landing']:6.2f} {r['m']:8.4f} {r['score']:7.4f} {r['S']:7.4f} {r['AR']:5.2f} "
              f"{r['span']:6.3f} {r['W_S'] / G0 * 10:9.1f} {r['V_td']:5.1f} {r['takeoff_m']:6.1f}m "
              f"{r['landing_m']:6.1f}m  {st}")
    print(f"  chosen: V_s {best.vs:.2f} m/s, {best.m:.4f} kg (objective weight "
          f"{P.stall_speed_weight_g_per_ms:.0f} g per m/s)")


def wheel_study(best):
    """Every catalog wheel on all three legs, design frozen (same x, parts)."""
    from catalog import wheels, wheel_brake
    rows = []
    for name, wh in wheels().items():
        with P.override(main_wheel=name, nose_wheel=name):
            r = sizing.evaluate(best.x, best.combo)
        if not r.ok:
            rows.append(dict(wheel=name, ok=False))
            continue
        p = r.detail["perf"]
        rows.append(dict(wheel=name, ok=True, d_mm=wh.d * 1000, m=r.m, CD_gear=r.detail["aero"].CD_gear,
                         mu_grass=p["mu_grass"]["roll"], takeoff_grass_m=p["takeoff"]["s"],
                         landing_grass_m=p["s_landing"], brake_fits=wheel_brake().fits(wh),
                         feasible=r.feasible, chosen=(name == P.main_wheel)))
    return rows


CONS_LABELS = {
    "esc_available": "ESC in the catalog for the current / cells",
    "motor_station": "Motor station (fraction of span)",
    "roll_mode": "Roll-mode time constant (MIL-F-8785C)",
    "dutch_roll": "Dutch-roll damping (MIL-F-8785C)",
    "spiral": "Spiral mode time-to-double (MIL-F-8785C)",
    "short_period": "Pitch short-period damping",
    "phugoid": "Phugoid damping",
    "stall_speed": "Landing stall speed (cap)",
    "brake_fits": "Wheel brake fits the main wheel",
    "nose_gear_fits": "Nose gear fits the fuselage",
    "prop_data_range": "Prop inside the APC data RPM range",
    "converged": "Sizing loop converged",
    "wind_penetration": "Loiter speed over the wind at altitude",
    "roll_entry_sideslip": "Roll-entry sideslip, no rudder (if required)",
    "spar_tube_fits": "Spar tubes inside the wing section",
    "spar_joiner_fits": "Spar dihedral joiner strength",
    "main_gear_fits": "Main gear strap (landing energy, stroke, creep)",
    "tipback": "Tip-back angle after static gear sag",
    "grass_clearance": "Only the wheels touch the grass (turf)",
}
BINARY_CONS = ("esc_available", "brake_fits", "nose_gear_fits", "prop_data_range", "converged")


def constraint_row(best, k):
    """(label, value, limit) of a constraint that has no hand-written report row."""
    d = best.detail
    if k in BINARY_CONS:
        return CONS_LABELS[k], ("yes" if best.cons[k] >= -1e-4 else "NO"), "yes"
    if k == "motor_station":
        g = d["geom"]
        return CONS_LABELS[k], f"{g.y_eng / g.b:.3f} b", f"<= {P.max_motor_station_frac:.3f}"
    if k == "stall_speed":
        return CONS_LABELS[k], f"{best.vs:.2f} m/s", (f"<= {P.stall_speed_max_ms:.1f}"
                                                      if P.stall_speed_max_ms else "none")
    return CONS_LABELS.get(k, k), "", "margin"


def missed(best):
    """{constraint: margin} of every constraint the design misses (same test as Result.feasible)."""
    if not best.ok:
        return {"evaluation": -1.0}
    return {k: v for k, v in best.cons.items() if v < -1e-4}


def verdict_line(best):
    m = missed(best)
    if not m:
        return f" VERDICT: FEASIBLE - meets all {len(best.cons)} constraints"
    return (f" VERDICT: INFEASIBLE - misses {len(m)} of {len(best.cons)} constraints: "
            + ", ".join(f"{k} ({v * 100:+.2f}%)" for k, v in m.items()))


def print_verdict(best):
    print("\n" + verdict_line(best))


def alt_score(r):
    """Objective score of an alternative (a Result, or a stored one from design_point.json)."""
    s = getattr(r, "score", None)
    return float(s) if s is not None else float("nan")


def report(best, alts, cdiag, sens, runtime, twist=None, wheels_=None, stall=None, taper=None, study_note=None):
    d = best.detail
    g, perf, bmf, ms, batt = d["geom"], d["perf"], d["bmf"], d["masses"], d["battery"]
    lo, cl, to = perf["loiter"], perf["climb"], perf["takeoff"]
    W = best.m * G0
    line = "=" * 78
    print("\n" + line)
    print(" CONCEPTUAL DESIGN POINT  (min  mass + %.0f g per m/s of stall speed, meeting every requirement)"
          % P.stall_speed_weight_g_per_ms)
    print(line)
    print(f" Objective {best.score:.4f} kg = mass {best.m:.4f} kg + {P.stall_speed_weight_g_per_ms:.0f} g/(m/s) x "
          f"V_stall {best.vs:.2f} m/s (landing config, trimmed at forward CG)")
    print(f" Takeoff mass {best.m:.3f} kg   W/S {W / g.S:.1f} N/m^2   "
          f"P/W {cdiag['design'][1]:.1f} W/N (installed shaft)   search {runtime:.0f} s")
    print(f" Atmosphere: {P.field_elevation_m:.0f} m, ISA{P.isa_temp_offset_K:+.0f} K, "
          f"rho = {d['atm'].rho:.4f} kg/m^3")
    print(verdict_line(best))

    print("\n REQUIREMENTS / CONSTRAINTS                         value        limit    margin")
    rows = [
        ("Endurance (loiter only, not counting climb)", f"{bmf['loiter_max_min']:.1f} min",
         f">= {P.endurance_min * (1 + P.endurance_design_margin):.1f}", best.cons.get("endurance", 0)),
        (f"  (requirement {P.endurance_min:.0f} min + {P.endurance_design_margin:.0%} design margin)", "", "", None),
        ("  total airborne time", f"{bmf['airborne_max_min']:.1f} min", "", None),
        ("Takeoff ground roll (soft grass)", f"{to['s']:.1f} m", f"<= {P.takeoff_roll_max_grass_m:.0f}", best.cons["takeoff_roll_grass"]),
        ("Takeoff ground roll (pavement)", f"{perf['takeoff_pavement']['s']:.1f} m", f"<= {P.takeoff_roll_max_pavement_m:.0f}", best.cons["takeoff_roll_pavement"]),
        ("Landing ground roll (soft grass, braked)", f"{perf['s_landing']:.1f} m", f"<= {P.landing_roll_max_grass_m:.0f}", best.cons["landing_roll_grass"]),
        ("Landing ground roll (pavement, braked)", f"{perf['s_landing_pavement']:.1f} m", f"<= {P.landing_roll_max_pavement_m:.0f}", best.cons["landing_roll_pavement"]),
        ("Balked-landing climb gradient", f"{perf['approach']['balked_gradient']:.3f}", f">= {P.balked_landing_gradient_min:.3f}", best.cons["balked_landing"]),
        ("Wingspan", f"{g.b:.3f} m", f"<= {P.span_max_m}", best.cons["span"]),
        ("Climb rate (at throttle cap)", f"{cl['roc']:.2f} m/s", f">= {max(P.min_roc_ms, P.climb_rate_target_ms):.2f}", best.cons["climb_rate"]),
        ("Climb gradient", f"{cl['grad_max']:.3f}", f">= {P.min_climb_gradient:.3f}", best.cons["climb_gradient"]),
        ("Motor current (max)", f"{perf['I_motor_max']:.1f} A", f"<= {sizing.motors()[best.combo.motor].imax:.0f}", best.cons["motor_current"]),
        ("Battery current (max)", f"{perf['I_batt_max']:.1f} A", f"<= {batt.i_max:.0f}", best.cons["battery_current"]),
        (("Spar stress / allowable (ultimate load)" if d['winfo']['spar'].get('tube') else
          "Spar section / largest that fits the root"), f"{d['winfo']['spar']['util']:.2f}", "< 1", best.cons["spar_fits"]),
        ("Tip Reynolds number at loiter", f"{(best.cons['tip_reynolds'] + 1) * P.re_tip_min / 1e3:.0f}k", f">= {P.re_tip_min / 1e3:.0f}k", best.cons["tip_reynolds"]),
        ("Roll helix pb/2V (approach)", f"{d['controls']['aileron']['pb2v']:.3f}", f">= {P.roll_helix_min}", best.cons["roll_helix"]),
        ("Elevator authority (forward CG)", f"{d['tail']['elevator']['ratio']:.2f}x", ">= 1", best.cons["elevator_authority"]),
        ("Crosswind rudder (site wind)", f"{d['lateral']['crosswind']['ratio']:.2f}", "<= 1 of usable", best.cons["crosswind_rudder"]),
        ("Crosswind aileron", f"{abs(d['lateral']['crosswind']['aileron_frac']):.0%}", f"<= {P.trim_aileron_max_frac:.0%}", best.cons["crosswind_aileron"]),
        ("Engine-out aileron", f"{abs(d['lateral']['engine_out']['aileron_frac']):.0%}", f"<= {P.trim_aileron_max_frac:.0%}", best.cons["engine_out_aileron"]),
        ("Directional stability Cn_beta", f"{d['lateral']['derivatives']['cn_beta']:.3f}/rad", "> 0", best.cons["cn_beta"]),
    ]
    rows.insert(2, (f"  vs the {P.endurance_min:g} min requirement", "", f">= {P.endurance_min:.1f}",
                    bmf["loiter_max_min"] / P.endurance_min - 1))
    shown = {"endurance", "takeoff_roll_grass", "takeoff_roll_pavement", "landing_roll_grass",
             "landing_roll_pavement", "balked_landing", "span", "climb_rate", "climb_gradient", "motor_current",
             "battery_current", "spar_fits", "tip_reynolds", "roll_helix", "elevator_authority",
             "crosswind_rudder", "crosswind_aileron", "engine_out_aileron", "cn_beta"}
    for k, v in best.cons.items():          # every other constraint (incl. ones added later to CONS_KEYS)
        if k not in shown:
            name, val, lim = constraint_row(best, k)
            rows.append((name, val, lim, ("pass/fail", v) if k in BINARY_CONS else v))
    for name, val, lim, mar in rows:
        if isinstance(mar, tuple):                # pass/fail check: no margin to show
            ms_ = "   ok" if mar[1] >= -1e-4 else "  MISSED"
        else:
            ms_ = "" if mar is None else (f"{mar * 100:+6.1f}%" + ("  ACTIVE" if abs(mar) < 0.02 else "")
                                          + ("  MISSED" if mar < -1e-4 else ""))
        print(f"  {name:46s} {val:>11s} {lim:>10s}  {ms_}")
    print_verdict(best)

    print("\n CONFIGURATION")
    print(f"  Wing   S={g.S:.4f} m^2  b={g.b:.3f} m  AR={g.AR:.2f}  taper={g.wing.taper:.3f}  "
          f"c_root={g.wing.c_root * 1000:.0f} mm  c_tip={g.wing.c_tip * 1000:.0f} mm  MAC={g.wing.mac * 1000:.0f} mm")
    tip = best.combo.tip_airfoil or best.combo.airfoil
    print(f"         airfoil {best.combo.airfoil} (root t/c {g.wing.t_c:.3f}) -> {tip} at the tip, washout "
          f"{d['washout']:.2f} deg   construction: {best.combo.construction}   span efficiency e {d['aero'].e:.3f}")
    print(f"         spar: carbon tube OD {d['winfo']['spar']['D'] * 1000:.1f} mm x {d['winfo']['spar']['t'] * 1000:.2f} mm wall"
          f"  (n_limit {d['winfo']['n_limit']:.2f}, ultimate {d['winfo']['n_ult']:.2f}, V_C {d['V_C']:.1f} m/s)")
    sh_drv = ("scissor plot (elevator at forward CG)" if P.htail_sizing == "scissor" else "tail volume / elevator")
    print(f"  H-tail S={g.htail.S:.4f} m^2  span={g.htail.b * 1000:.0f} mm  tail arm={g.l_t * 1000:.0f} mm  "
          f"(sized by {sh_drv}; Raymer tail-volume value {g.sh_volume:.4f})")
    sv_re = (d.get("dynamics") or {}).get("sv_roll_entry", 0.0)
    sv_drv = ("Raymer tail volume (floor)" if P.vtail_volume_floor and g.sv_volume >= g.vtail.S - 1e-9
              else "roll-entry sideslip" if sv_re > g.sv_engine_out else "coupled engine-out trim")
    print(f"  Fin    S={g.vtail.S:.4f} m^2  height={g.vtail.b * 1000:.0f} mm  (sized by {sv_drv}; "
          f"volume-coeff value {g.sv_volume:.4f}, engine-out needs {g.sv_engine_out:.4f})")
    print(f"  Fuselage L={g.fus_L * 1000:.0f} mm  {g.fus_w * 1000:.0f} x {g.fus_h * 1000:.0f} mm section  bay {g.bay_L * 1000:.0f} mm")
    print(f"  Motors at y=+/-{g.y_eng * 1000:.0f} mm   gear height {g.gear_h * 1000:.0f} mm  track {g.track * 1000:.0f} mm")

    cj = controls_json(best)
    semi = g.b / 2
    print("\n CONTROL SURFACES  (sized from requirements; NeuralFoil on the deflected sections)")
    ai = cj["ailerons"]
    print(f"  Configuration: {cj['configuration']}")
    print(f"  {'Flaperons' if ai['is_flaperon'] else 'Ailerons'}: {ai['y_inboard_m'] * 1000:.0f}-{ai['y_outboard_m'] * 1000:.0f} mm "
          f"from centerline ({ai['eta_inboard']:.0%}-{ai['eta_outboard']:.0%} semispan), {ai['chord_fraction']:.0%} chord, "
          f"+/-{ai['throw_deg']:.0f} deg -> pb/2V {ai['roll_helix_pb_2V']:.3f} (req >= {P.roll_helix_min})")
    if cj["flaps"]:
        fl = cj["flaps"]
        label = "Flaperon droop" if ai["is_flaperon"] else "Flaps"
        print(f"  {label}: {fl['y_inboard_m'] * 1000:.0f}-{fl['y_outboard_m'] * 1000:.0f} mm ({fl['eta_inboard']:.0%}-"
              f"{fl['eta_outboard']:.0%}), {fl['chord_fraction']:.0%} chord, {fl['landing_deflection_deg']:.0f} deg for landing "
              f"-> CLmax {perf['CLmax']:.3f} clean / {perf['CLmax_landing']:.3f} landing, "
              f"V_stall {perf['V_s']:.2f} -> {perf['V_s_landing']:.2f} m/s")
    el, ru, stb = cj["elevator"], cj["rudder"], cj["stability"]
    print(f"  Elevator: {el['chord_fraction']:.0%} chord, {el['span_fraction']:.0%} span, up to {el['throw_deg']:.0f} deg up "
          f"trusted (flare {el.get('throw_landing_flare_deg', 0):.0f}, approach {el.get('throw_approach_deg', 0):.0f}, "
          f"takeoff {el.get('throw_takeoff_deg', 0):.0f}, flap speed {el.get('throw_flap_speed_deg', 0):.0f}); "
          f"authority {el['authority_ratio']:.2f}x required (landing trim {el['ratio_landing_trim']:.2f}, approach {el.get('ratio_approach_trim', 0):.2f}, "
          f"takeoff {el['ratio_takeoff']:.2f}, flaps-down trim at V_F {el.get('ratio_flap_speed_trim', 0):.2f})")
    if el.get("V_flap_ext_ms"):
        print(f"  Flaps-down speed range up to V_F {el['V_flap_ext_ms']:.1f} m/s (stabilizer {el['alpha_tail_flap_speed_deg']:+.1f} deg "
              f"there, {el['alpha_tail_approach_deg']:+.1f} deg on approach - trims without stalling)")
    print(f"  Rudder:   {ru['chord_fraction']:.0%} chord, {ru['span_fraction']:.0%} height; engine-out needs "
          f"{ru['engine_out_deg']:.1f} deg of {ru['throw_usable_deg']:.1f} trusted, crosswind {ru['crosswind_deg']:.1f} deg")
    print(f"  Stabilizer {stb['stabilizer_area_m2']:.4f} m^2 (tail-volume value {stb['stabilizer_area_tail_volume_m2']:.4f})")
    print(f"  Neutral point {stb['neutral_point_frac_mac']:.1%} MAC (fuselage moves it {stb['np_shift_fuselage']:+.1%}); "
          f"CG band {stb['cg_forward_frac_mac']:.1%}-{stb['cg_aft_frac_mac']:.1%} MAC (static margin "
          f"{stb['static_margin_range'][1]:.1%}-{stb['static_margin_range'][0]:.1%})")
    print(f"  Incidence: wing {stb['wing_incidence_deg']:+.2f} deg, stabilizer {stb['tail_incidence_deg']:+.2f} deg "
          f"(decalage {stb['decalage_deg']:+.2f}) relative to the fuselage axis")
    print(f"  Takeoff: {stb['takeoff_technique']}" + (f", nose-up ground stance {stb['ground_stance_deg']:.1f} deg"
                                                    if stb["takeoff_technique"] == "stance" else ""))
    print(f"  Stall starts at {perf['stall_eta']:.0%} semispan (clean), {perf['stall_eta_landing']:.0%} (landing)")
    print_balance(best)
    print_lateral(best)
    print_dynamics(best)
    print_landing(best)

    print("\n PROPULSION (selected from catalogs)")
    st = perf["static"]
    print(f"  2 x {best.combo.motor}   2 x {best.combo.prop}   2 x {d['esc'].name}")
    print(f"  Battery: {batt.name}  {batt.energy_wh:.1f} Wh  {batt.mass_kg * 1000:.0f} g  "
          f"U={batt.u_wh_kg:.0f} Wh/kg  K={batt.k}")
    cap = d["throttle_cap"]
    if P.throttle_policy == "min_cap":
        print(f"  THROTTLE CAP {cap:.3f} (max ESC duty) - set as the max output on BOTH motor channels "
              f"in the flight controller so it applies in every mode, incl. manual")
    else:
        oei = (d.get("lateral") or {}).get("oei") or {}
        lim = (f"held at {cap:.3f} ESC duty by the motor/battery current limit (set the ESC / FC current limit to "
               f"the rating - a hardware limit, not a performance cap)" if cap < 1.0 else "within every current rating")
        print(f"  THROTTLE: full throttle in normal flight, {lim}. On a motor failure the FC limits the live motor "
              f"to {oei.get('throttle', cap):.2f} ESC duty (engine-out throttle; the fin is sized for it)")
    print(f"  Static (capped): thrust {st['T']:.1f} N (T/W {st['T'] / W:.2f})  {st['I_motor']:.1f} A/motor  {st['rpm']:.0f} rpm")
    print(f"  Avionics load {d['p_av']:.1f} W")
    print("\n IN-FLIGHT THRUST (at the throttle cap; APC data at each airspeed)")
    print(f"  {'point':38s} {'V m/s':>6s} {'T avail N':>9s} {'T/W':>6s} {'drag N':>7s} "
          f"{'excess':>7s} {'eta_p':>6s} {'rpm':>6s} {'I_mot':>6s} {'I_bat':>6s}")
    for r in flight_thrust_table(best):
        fmt = lambda v, f: (f % v) if v is not None else "-"
        print(f"  {r['point']:38s} {r['V_ms']:6.2f} {r['thrust_avail_N']:9.3f} {r['thrust_per_weight']:6.3f} "
              f"{fmt(r['drag_level_N'], '%7.3f'):>7s} {fmt(r['excess_N'], '%7.3f'):>7s} "
              f"{fmt(r['eta_prop'], '%6.3f'):>6s} {r['rpm']:6.0f} {fmt(r['I_motor_A'], '%6.2f'):>6s} "
              f"{fmt(r['I_batt_A'], '%6.2f'):>6s}")

    print("\n AERODYNAMICS")
    print(f"  V_stall {perf['V_s']:.2f} m/s (CLmax {perf['CLmax']:.3f})  V_loiter {lo['V']:.2f} m/s  "
          f"V_max {perf['V_max']:.1f} m/s  best glide L/D {perf['glide']['LD']:.2f}")
    print(f"  Polar fit CD0 {cdiag['CD0']:.4f}  K {cdiag['K']:.4f}   inviscid e {d['aero'].e:.3f}")
    parts = lo["drag_parts"]
    tot = sum(parts.values())
    print("  Drag at loiter (counts): " + ", ".join(f"{k} {v * 1e4:.0f}" for k, v in parts.items())
          + f"  = {tot * 1e4:.0f}")

    print("\n MISSION BMF  (image equations, calculated inputs)")
    print(f"  takeoff  {bmf['takeoff']:.4f}   t={to['t']:.1f} s, eta_b2s={bmf['eta_b2s_takeoff']:.3f}")
    print(f"  climb    {bmf['climb']:.4f}   {P.climb_altitude_m:.0f} m at {cl['V']:.1f} m/s, V_v={cl['roc']:.2f} m/s, "
          f"L/D={cl['LD']:.2f}, eta_total={cl['eta_total']:.3f}")
    print(f"  loiter   {bmf['loiter']:.4f}   {P.endurance_min * (1 + P.endurance_design_margin):.1f} min at {lo['V']:.2f} m/s, L/D={lo['LD']:.2f}, "
          f"eta_prop={lo['eta_prop']:.3f} x eta_b2s={lo['eta_b2s']:.3f} = {lo['eta_total']:.3f}")
    print(f"  avionics {bmf['avionics']:.4f}   {d['p_av']:.1f} W for {bmf['t_total_s'] / 60:.1f} min")
    print(f"  TOTAL    {bmf['total']:.4f}   -> needs {bmf['battery_mass_required'] * 1000:.0f} g of this chemistry; "
          f"pack is {batt.mass_kg * 1000:.0f} g (margin {(bmf['endurance_margin'] - 1) * 100:+.1f}%)")

    print("\n PREVIOUSLY ASSUMED  ->  NOW CALCULATED")
    for k, new, unit in [("LD", lo["LD"], ""), ("V", lo["V"], "m/s"), ("eta_prop", lo["eta_prop"], ""),
                         ("eta_b2s", lo["eta_b2s"], ""), ("U", batt.u_wh_kg, "Wh/kg"), ("roc", cl["roc"], "m/s")]:
        print(f"  {k:9s} {OLD_ASSUMED[k]:8.3f}  ->  {new:8.3f} {unit}")

    print("\n MASS BREAKDOWN")
    for k, v in sorted(ms.items(), key=lambda kv: -kv[1]):
        if v > 0:
            print(f"  {k:18s} {v * 1000:7.1f} g  {v / best.m * 100:5.1f}%")

    print("\n ALTERNATIVES (next-best feasible designs by objective score, distinct motor/prop/battery)")
    for r in alts:
        sc = alt_score(r)
        print(f"  score {f'{sc:.4f} kg' if math.isfinite(sc) else '(not stored)'}  mass {r.m:.3f} kg  "
              f"{r.combo.label()}")

    print("\n SENSITIVITY (design frozen at the point above; ranked by worst impact on any requirement)")
    print(f"   'MISSES' = the frozen design would miss a requirement -> margin needed / measure it;  "
          f"'below {endurance_target():g} min design target' = still meets the {P.endurance_min:g} min requirement")
    for row in sens[:12]:
        cs = "   ".join(
            f"{c['value']:g}: {c['d_loiter_min']:+5.1f} min, TO {c['takeoff_m']:.0f} m, LDG {c['landing_m']:.0f} m"
            + case_tag(c) if c.get("ok") else f"{c['value']:g}: failed"
            for c in row["cases"])
        if all(c.get("ok") and abs(c["d_loiter_min"]) < 1e-6 and abs(c["m"] - best.m) < 1e-7 for c in row["cases"]):
            why = (f": {batt.chemistry} pack" if row["param"].startswith("lipo_") and batt.chemistry != "LiPo" else "")
            cs += f"   (no effect on this design{why})"
        print(f"  {row['param']:24s} (now {row['base']:g})  {cs}")

    for k, rows_, fn in (("twist_study", twist, print_twist), ("stall_study", stall, print_stall),
                         ("taper_study", taper, print_taper)):
        if rows_:
            fn(rows_, best)
            if study_note and study_note.get(k):
                print(f"  NOTE: {study_note[k]}")
    if wheels_:
        print_wheels(wheels_)

    print("\n INPUTS TO MEASURE / VERIFY (they replace estimates in parameters.py and data/*.csv)")
    for p in P.all():
        if p.measure:
            print(f"  - {p.name} = {p.value} {p.units}: {p.source}")
    print(line)
    print(verdict_line(best))
    print(line)


def layout(best):
    """Part positions and dimensions for CAD / preliminary design (the single
    source for dimensions.txt and visualize.py). Metres and degrees.
    Frame: x aft from the nose tip, y right, z up, fuselage centreline at z = 0.
    The wing station comes from the balance (nominal CG mid-band); the CG band
    from the scissor plot; the main gear 15 deg behind the AFT CG (Raymer)."""
    from catalog import airfoil_shape, components
    from geometry import fuselage_profile
    from weights import nacelle_stations
    d = best.detail
    g, tl, ct, wi, bal = d["geom"], d["tail"], d["controls"], d["winfo"], d["balance"]
    r = lambda v: _f(v, 5)
    x_qc = g.x_qc
    z_wing = g.fus_h / 2
    semi = g.b / 2
    c_eng = float(g.chord_at(g.y_eng))
    nac = nacelle_stations(g)
    z_axis = g.gear_info["z_axis"]                 # wing mid-thickness at the motor station + dihedral rise
    x_tail = g.x_tail
    z_ground = -(g.fus_h / 2 + g.gear_h)           # static (sagged) ground plane under the mains
    x_main = tl["x_main_gear"]
    x_nose = g.x_nose_gear
    gi, mg, ng = g.gear_info, wi["main_gear"], wi["nose_gear"]
    sp = wi["spar"]
    gam = math.radians(g.dihedral_deg)
    stance = tl["stance_deg"]
    root_af = best.combo.airfoil
    tip_af = best.combo.tip_airfoil or best.combo.airfoil
    wsh = airfoil_shape(root_af)
    x_spar = x_qc + (wsh["x_tmax"] - 0.25) * g.wing.c_root
    c_tip = g.wing.c_tip
    lam = g.wing.taper
    y_mac = semi / 3 * (1 + 2 * lam) / (1 + lam)

    def le(c):
        return x_qc - 0.25 * c

    def hinge(x_qc_s, c, cf):
        return x_qc_s - 0.25 * c + (1 - cf) * c

    def surf_block(s_, x_q, extra):
        out = {"area": r(s_.S), "span": r(s_.b), "c_root": r(s_.c_root), "c_tip": r(s_.c_tip),
               "taper": r(s_.taper), "mac": r(s_.mac), "t_c": r(s_.t_c),
               "x_quarter_chord": r(x_q), "x_le_root": r(x_q - 0.25 * s_.c_root),
               "x_le_tip": r(x_q - 0.25 * s_.c_tip), "x_te_root": r(x_q + 0.75 * s_.c_root),
               "x_te_tip": r(x_q + 0.75 * s_.c_tip)}
        out.update(extra)
        return out

    a = ct["aileron"]
    c_a1, c_a2 = float(g.chord_at(a["y1"])), float(g.chord_at(a["y2"]))
    ailerons = {"y_inboard": r(a["y1"]), "y_outboard": r(a["y2"]), "chord_fraction": a["cf"],
                "chord_inboard": r(a["cf"] * c_a1), "chord_outboard": r(a["cf"] * c_a2),
                "hinge_x_inboard": r(hinge(x_qc, c_a1, a["cf"])), "hinge_x_outboard": r(hinge(x_qc, c_a2, a["cf"])),
                "throw_deg": a["throw"], "is_flaperon": ct["config"] == "flaperons",
                "crow_up_deg": (d["perf"].get("crow") or {}).get("deflection_up_deg", 0.0)}
    flaps = None
    if ct["flap"] and ct["config"] == "flaps":
        f = ct["flap"]
        c1, c2 = float(g.chord_at(f["y0"])), float(g.chord_at(f["y1"]))
        flaps = {"y_inboard": r(f["y0"]), "y_outboard": r(f["y1"]), "chord_fraction": f["cf"],
                 "hinge_x_inboard": r(hinge(x_qc, c1, f["cf"])), "hinge_x_outboard": r(hinge(x_qc, c2, f["cf"])),
                 "landing_deflection_deg": f["deflection"]}
    el, lat = tl["elevator"], d.get("lateral") or {}
    cf_r = lat.get("rudder_cf") or d["engine_out"].get("rudder_cf") or 0.4
    ht, vt = g.htail, g.vtail
    eo = lat.get("engine_out") or {}
    xw = lat.get("crosswind") or {}
    rudder_throw = max(abs(eo.get("rudder_deg", 0.0)), abs(xw.get("rudder_deg", 0.0)))
    bay_x0 = g.L_nose
    comps = [{"name": c.name, "qty": c.qty, "l": r(c.dims_m[0]), "w": r(c.dims_m[1]), "h": r(c.dims_m[2]),
              "mass_each": r(c.mass_kg), "in_fuselage": c.in_fuselage} for c in components()]
    batt = d["battery"]
    return {
        "frame": "x aft from nose tip, y right, z up, fuselage centerline z=0 [m]",
        "fuselage": {"nose_length": r(g.L_nose), "bay_length": r(g.bay_L), "length": r(g.fus_L),
                     "width": r(g.fus_w), "height": r(g.fus_h), "wall_t": P.fus_skin_t_m,
                     "bay_x_start": r(bay_x0), "bay_x_end": r(bay_x0 + g.bay_L),
                     "bay_inner_width": r(g.fus_w - 2 * P.fus_skin_t_m),
                     "bay_inner_height": r(g.fus_h - 2 * P.fus_skin_t_m),
                     "tail_end_width": r(0.3 * g.fus_w), "tail_end_height": r(0.4 * g.fus_h),
                     "stations": [[r(x), r(kw * g.fus_w), r(kh * g.fus_h)]
                                  for x, kw, kh in fuselage_profile(g.L_nose, g.bay_L, g.fus_L)],
                     "section_shape": "rounded box (superellipse exponent 2.6)"},
        "wing": surf_block(g.wing, x_qc, {
            "z_root_chord_line": r(z_wing), "incidence_deg": _f(tl["wing_incidence_deg"], 2),
            "washout_deg": _f(d["washout"], 2), "dihedral_deg": _f(g.dihedral_deg, 2),
            "z_tip_le": r(z_wing + semi * math.tan(math.radians(g.dihedral_deg))), "root_airfoil": root_af,
            "tip_airfoil": tip_af, "y_mac": r(y_mac), "x_le_mac": r(x_qc - 0.25 * g.wing.mac),
            "t_c_root": r(g.wing.t_c),
            "note": "unswept quarter-chord line; incidence puts the fuselage level at loiter; "
                    "washout linear root->tip, airfoil lofted linearly root->tip"}),
        "spar": {"od": r(sp["D"]), "wall": r(sp["t"]), "length": r(2 * sp["L_half"]),
                 "tube_length_each": r(sp["L_half"]), "n_pieces": sp.get("n_pieces", 2),
                 "tube_model": sp.get("tube"), "n_tubes": sp.get("n_tubes", 0),
                 "x": r(x_spar), "z": r(z_wing + sp["fit"]["z_root"]),
                 "xc_root": r(wsh["x_tmax"]), "xc_tip": r((x_spar - le(c_tip)) / c_tip),
                 # right tube (mirror y for the left): straight, in the dihedral panel, root camber point to
                 # the camber point at its outer end (panel frame z above the root chord plane -> rotated)
                 "tube_root": [r(x_spar), 0.0, r(z_wing + sp["fit"]["z_root"])],
                 "tube_end": [r(x_spar), r(sp["fit"]["y_end"] * math.cos(gam) - sp["fit"]["z_end"] * math.sin(gam)),
                              r(z_wing + sp["fit"]["y_end"] * math.sin(gam) + sp["fit"]["z_end"] * math.cos(gam))],
                 "tube_angle_deg": _f(g.dihedral_deg + sp["fit"]["tilt_deg"], 3),
                 "fit_margin": _f(sp["fit"]["margin"], 3),
                 "joiner": {"type": sp["joiner"]["kind"], "material": sp["joiner"]["material"],
                            "od": r(sp["joiner"]["od"]), "id": r(sp["joiner"]["id"]),
                            "length": r(sp["joiner"]["length"]), "insertion_each": r(sp["joiner"]["insertion"]),
                            "bend_deg": _f(2 * (g.dihedral_deg + sp["fit"]["tilt_deg"]), 3),
                            "mass": r(sp["joiner"]["mass"]), "M_ult": _f(sp["joiner"]["M_ult"], 3),
                            "desc": sp["joiner"]["desc"]},
                 "material": "carbon tube"},
        "ailerons": ailerons, "flaps": flaps,
        "htail": surf_block(ht, x_tail, {"z": 0.0, "incidence_deg": _f(tl["tail_incidence_deg"], 2),
                                         "airfoil": P.tail_airfoil}),
        "elevator": {"chord_fraction": el["cf"], "span_fraction": P.elevator_span_frac,
                     "hinge_x_root": r(hinge(x_tail, ht.c_root, el["cf"])),
                     "hinge_x_tip": r(hinge(x_tail, ht.c_tip, el["cf"])),
                     "throw_up_deg": _f(max(el.get(k, el["throw"]) for k in ("throw_land", "throw_approach",
                                                                               "throw_takeoff", "throw_flap_speed")), 2),
                     "servo_throw_deg": P.elevator_max_deg},
        "vtail": surf_block(vt, x_tail, {"z_root": r(0.2 * g.fus_h), "height": r(vt.b),
                                         "airfoil": P.tail_airfoil}),
        "rudder": {"chord_fraction": cf_r, "span_fraction": P.rudder_span_frac,
                   "hinge_x_root": r(hinge(x_tail, vt.c_root, cf_r)),
                   "hinge_x_tip": r(hinge(x_tail, vt.c_tip, cf_r)),
                   "throw_needed_deg": _f(rudder_throw, 2), "servo_throw_deg": P.rudder_max_deg},
        "nacelles": {"y": r(g.y_eng), "z_axis": r(z_axis), "x_front": r(nac["x_front"]),
                     "x_rear": r(nac["x_rear"]), "diameter": r(g.nac_d), "length": r(g.nac_L)},
        "props": {"x": r(nac["x_prop"]), "y": r(g.y_eng), "z": r(z_axis), "diameter": r(g.prop_D),
                  "model": best.combo.prop,
                  "tip_to_fuselage": r(g.y_eng - g.prop_D / 2 - g.fus_w / 2),
                  "tip_to_ground": r(z_axis - g.prop_D / 2 - z_ground)},
        "cg": {"x_forward_limit": r(tl["x_cg_fwd"]), "x_aft_limit": r(tl["x_cg_aft"]),
               "x_neutral_point": r(tl["x_np"]), "x_nominal": r(bal["x_cg"]) if bal else None,
               "band": r(tl["x_cg_aft"] - tl["x_cg_fwd"]), "battery_slide": P.battery_slide_m,
               "note": "balance the finished aircraft so the CG falls in this range (slide the battery)"},
        "gear": {"z_ground": r(z_ground), "x_main": r(x_main), "y_main": r(g.track / 2),
                 "main_wheel_model": g.main_wheel.name, "main_wheel_d": r(g.main_wheel.d),
                 "main_wheel_w": r(g.main_wheel.w), "main_axle_mm": g.main_wheel.axle_mm,
                 "x_nose": r(x_nose), "nose_wheel_model": g.nose_wheel.name,
                 "nose_wheel_d": r(g.nose_wheel.d), "nose_wheel_w": r(g.nose_wheel.w),
                 "nose_axle_mm": g.nose_wheel.axle_mm,
                 "ground_stance_deg": _f(gi["attitude_deg"], 2),
                 "nose_gear_extra_length": r(gi["h_nose"] - g.gear_h),
                 "gear_height": r(g.gear_h), "gear_height_free": r(gi["h_free"]), "nose_height": r(gi["h_nose"]),
                 "main_leg_length": r(mg["L"]), "main_leg_angle_deg": mg["angle_deg"],
                 "axle_offset": r(mg["axle_offset"]),
                 # as built (unloaded): leg root at the fuselage-bottom corner, axle at the leg end
                 "leg_root": [r(x_main), r(g.fus_w / 2), r(-g.fus_h / 2)],
                 "axle_free": [r(x_main), r(g.fus_w / 2 + mg["L"] * math.sin(math.radians(mg["angle_deg"]))),
                               r(-g.fus_h / 2 - mg["L"] * math.cos(math.radians(mg["angle_deg"])))],
                 "static_sag": r(mg["sag"]), "landing_deflection": r(mg["delta_max"]),
                 "landing_stroke": r(mg["stroke"]), "stroke_room": r(mg["stroke_room"]),
                 "design_sink_rate": _f(mg["v_sink"], 3), "landing_load_factor": _f(mg["n_ground"], 2),
                 "strap_mass": r(mg["mass"]), "strap_alternatives": _clean(mg["alternatives"]),
                 "hardware_mass": P.main_gear_hardware_mass_kg,
                 "tipback_static_deg": _f(wi["gear_checks"]["tipback_deg"], 2) if wi.get("gear_checks") else None,
                 "grass_height": P.grass_height_m, "wheel_sinkage": r(gi["sinkage_m"]),
                 "gear_height_binding": gi["binding"],
                 "nose_strut_length": r(g.nose_strut_L), "strap_thickness": r(mg["t"]),
                 "strap_width": mg["w"], "nose_wire_d": r(wi["nose_wire_d"]),
                 "main_gear_material": mg["material"],
                 "nose_gear_model": wi.get("nose_gear_model"), "nose_gear_type": wi.get("nose_gear_type"),
                 "nose_leg_d": r(wi.get("nose_leg_d", wi["nose_wire_d"])),
                 "nose_leg_length": r(ng["leg_L"]), "nose_fork_tine": r(ng.get("fork_tine", 0.0)),
                 "nose_fork_bridge": r(ng.get("fork_bridge", 0.0)), "nose_leg_mass": r(ng["leg_mass"]),
                 "nose_fork_mass": r(ng["fork_mass"]), "nose_mount_depth": P.nose_mount_depth_m,
                 "nose_static_load_N": _f(ng["N_static"], 3),
                 "brake_model": g.brake.name if g.brake.active else None,
                 "brake_actuator": g.brake.actuator if g.brake.active else None,
                 "note": f"takeoff technique: {tl['takeoff_technique']}; main gear {P.tipback_deg:.0f} deg tip-back "
                         f"behind the aft CG in the static (sagged, stance) attitude; legs drawn UNLOADED - they "
                         f"sag {mg['sag'] * 1000:.1f} mm to the gear height"},
        "bay_contents": {"battery": {"name": batt.name, "l": r(batt.dims_m[0]), "w": r(batt.dims_m[1]),
                                     "h": r(batt.dims_m[2]), "mass": r(batt.mass_kg)},
                         "components": comps,
                         "note": "CG budget assumes the bay contents' centroid at the bay centre; "
                                 "the battery slides +/- battery_slide to trim"},
        "servos": [{"surface": "ailerons", "count": 2, "location": "wing, at the aileron inboard end"},
                   {"surface": "elevator", "count": 1, "location": "fuselage bay"},
                   {"surface": "rudder", "count": 1, "location": "fuselage bay"},
                   {"surface": "nose steering", "count": 1, "location": "fuselage bay"}]
        + ([{"surface": "flaps", "count": 2, "location": "wing, flap inboard end"}] if flaps else [])
        + ([{"surface": "wheel brakes", "count": 1, "location": "fuselage bay (cables to both main wheels)"}]
           if g.brake.active else []),
    }


def controls_json(best):
    d = best.detail
    g, ct, tl, eo = d["geom"], d["controls"], d["tail"], d["engine_out"]
    lat = d.get("lateral") or {}
    semi = g.b / 2
    a = ct["aileron"]
    out = {"configuration": ct["config"],
           "ailerons": {"y_inboard_m": _f(a["y1"], 4), "y_outboard_m": _f(a["y2"], 4),
                        "eta_inboard": _f(a["y1"] / semi, 3), "eta_outboard": _f(a["y2"] / semi, 3),
                        "chord_fraction": a["cf"], "throw_deg": a["throw"],
                        "roll_helix_pb_2V": _f(a["pb2v"], 4), "requirement": P.roll_helix_min,
                        "is_flaperon": ct["config"] == "flaperons"},
           "flaps": None,
           "elevator": {"chord_fraction": tl["elevator"]["cf"],
                        "throw_deg": _f(max(tl["elevator"].get(k, tl["elevator"]["throw"]) for k in
                                            ("throw_land", "throw_approach", "throw_takeoff", "throw_flap_speed")), 2),
                        "throw_landing_flare_deg": _f(tl["elevator"].get("throw_land", 0.0), 2),
                        "throw_approach_deg": _f(tl["elevator"].get("throw_approach", 0.0), 2),
                        "throw_takeoff_deg": _f(tl["elevator"].get("throw_takeoff", 0.0), 2),
                        "span_fraction": P.elevator_span_frac,
                        "authority_ratio": _f(tl["elevator"]["ratio"], 3),
                        "ratio_landing_trim": _f(tl["elevator"]["ratio_land"], 3),
                        "ratio_approach_trim": _f(tl["elevator"].get("ratio_approach", 0.0), 3),
                        "ratio_takeoff": _f(tl["elevator"]["ratio_takeoff"], 3),
                        "ratio_flap_speed_trim": _f(tl["elevator"].get("ratio_flap_speed", 0.0), 3),
                        "throw_flap_speed_deg": _f(tl["elevator"].get("throw_flap_speed", 0.0), 2),
                        "V_flap_ext_ms": _f(tl.get("V_flap_ext"), 3) if tl.get("V_flap_ext") else None,
                        "alpha_tail_approach_deg": _f(tl.get("alpha_t_approach_deg", 0.0), 2),
                        "alpha_tail_flap_speed_deg": _f(tl.get("alpha_t_flap_speed_deg") or 0.0, 2)},
           "rudder": {"chord_fraction": lat.get("rudder_cf", eo.get("rudder_cf")),
                      "throw_usable_deg": _f((lat.get("engine_out") or {}).get("rudder_usable_deg",
                                                                              eo.get("rudder_defl_usable", 0)), 2),
                      "engine_out_deg": _f(abs((lat.get("engine_out") or {}).get("rudder_deg", 0.0)), 2),
                      "crosswind_deg": _f(abs((lat.get("crosswind") or {}).get("rudder_deg", 0.0)), 2),
                      "span_fraction": P.rudder_span_frac, "servo_throw_deg": P.rudder_max_deg},
           "stability": {"neutral_point_frac_mac": _f(tl["h_n"], 4),
                         "cg_forward_frac_mac": _f(tl["h_cg_fwd"], 4), "cg_aft_frac_mac": _f(tl["h_cg_aft"], 4),
                         "static_margin_range": [P.static_margin_min, _f(tl["h_n"] - tl["h_cg_fwd"], 4)],
                         "np_shift_fuselage": _f(tl["dh_n_fuselage"], 4),
                         "cm_alpha_fuselage_per_rad": _f(tl["cm_alpha_fuselage"], 4),
                         "cg_band_frac_mac": _f(tl["band_frac"], 4), "htail_sizing": P.htail_sizing,
                         "tail_volume_V_H": _f(tl["V_H"], 4), "downwash_gradient": _f(tl["deps_dalpha"], 4),
                         "wing_incidence_deg": _f(tl["wing_incidence_deg"], 2),
                         "tail_incidence_deg": _f(tl["tail_incidence_deg"], 2),
                         "decalage_deg": _f(tl["decalage_deg"], 2),
                         "takeoff_technique": tl["takeoff_technique"], "ground_stance_deg": _f(tl["stance_deg"], 2),
                         "stabilizer_area_m2": _f(g.htail.S, 5), "stabilizer_area_tail_volume_m2": _f(g.sh_volume, 5)}}
    if ct["flap"]:
        f = ct["flap"]
        out["flaps"] = {"y_inboard_m": _f(f["y0"], 4), "y_outboard_m": _f(f["y1"], 4),
                        "eta_inboard": _f(f["y0"] / semi, 3), "eta_outboard": _f(f["y1"] / semi, 3),
                        "chord_fraction": f["cf"], "landing_deflection_deg": f["deflection"],
                        "CLmax_landing": _f(f["CLmax_landing"], 4)}
    return out


def _parts(best):
    """Datasheet values of the selected parts (so the hand-off is self-contained)."""
    from catalog import motors as _motors, props as _props
    d = best.detail
    m, pr, b, e = _motors()[best.combo.motor], _props()[best.combo.prop], d["battery"], d["esc"]
    return {
        "motor": {"name": m.name, "kv_rpm_per_V": m.kv, "io_A": m.io, "rm_ohm": m.rm,
                  "imax_A": m.imax, "mass_kg": m.mass_kg, "od_m": m.od_m, "source": m.source},
        "prop": {"name": pr.name, "diameter_in": pr.d_in, "pitch_in": pr.pitch_in,
                 "mass_kg_estimate": _f(pr.mass_kg, 4), "source": "APC PER3 performance data"},
        "esc": {"name": e.name, "i_cont_A": e.i_cont, "mass_kg": e.mass_kg} if e else None,
        "battery": {"name": b.name, "chemistry": b.chemistry, "cells_series": b.s,
                    "parallel": b.p, "v_nom": b.v_nom, "energy_Wh": _f(b.energy_wh, 2),
                    "mass_kg": _f(b.mass_kg, 4), "specific_energy_Wh_kg": _f(b.u_wh_kg, 1),
                    "r_int_ohm": _f(b.r_int, 4), "i_max_A": _f(b.i_max, 1),
                    "dims_m": [_f(v, 4) for v in b.dims_m], "usable_fraction_K": b.k},
    }


def _clean(o):
    """JSON-safe copy (numpy -> float, drop heavy objects)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not callable(v)}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (complex, np.complexfloating)):
        return [_f(o.real, 6), _f(o.imag, 6)]
    if isinstance(o, (np.floating, np.integer)):
        return _f(o, 6)
    if isinstance(o, float):
        return _f(o, 6) if math.isfinite(o) else None
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    return str(o)


def _study_json(rows):
    """Trade-study rows for the JSON (without the in-memory Result each row carries)."""
    return _clean([{k: v for k, v in r.items() if k != "_result"} for r in rows]) if rows else None


def to_json(best, alts, cdiag, sens, twist=None, wheels_=None, stall=None, taper=None, study_ts=None):
    d = best.detail
    g, perf, bmf = d["geom"], d["perf"], d["bmf"]
    gen = time.strftime("%Y-%m-%d %H:%M")
    conv = lambda v: (_f(v, 6) if isinstance(v, (float, np.floating, int)) and not isinstance(v, bool) else v)

    def surf(s):
        return {k: _f(v, 5) for k, v in vars(s).items()}

    return {
        "generated": gen,
        "feasible": best.feasible,
        "missed_constraints": {k: _f(v, 4) for k, v in missed(best).items()},
        "study_generated": {k: v or gen for k, v in (study_ts or {}).items()},
        "discrete_picks": _clean(d.get("picks")),
        "takeoff_mass_kg": _f(best.m, 4),
        "wing_loading_N_m2": _f(best.m * G0 / g.S, 2),
        "power_loading_W_N": _f(cdiag["design"][1], 3),
        "selection": {"wing_airfoil": best.combo.airfoil,
                      "wing_tip_airfoil": best.combo.tip_airfoil or best.combo.airfoil,
                      "wing_washout_deg": _f(d["washout"], 3), "wing_taper": _f(g.wing.taper, 4),
                      "control_config": best.combo.controls,
                      "tail_airfoil": P.tail_airfoil,
                      "wing_construction": best.combo.construction, "motor": best.combo.motor,
                      "prop": best.combo.prop, "esc": d["esc"].name, "battery": d["battery"].name},
        "geometry": {"wing": surf(g.wing), "htail": surf(g.htail), "vtail": surf(g.vtail),
                     "tail_arm_m": _f(g.l_t, 4), "fuselage_length_m": _f(g.fus_L, 4),
                     "fuselage_width_m": _f(g.fus_w, 4), "fuselage_height_m": _f(g.fus_h, 4),
                     "motor_station_m": _f(g.y_eng, 4), "prop_diameter_m": _f(g.prop_D, 4),
                     "nacelle_diameter_m": _f(g.nac_d, 4), "nacelle_length_m": _f(g.nac_L, 4),
                     "gear_height_m": _f(g.gear_h, 4), "gear_track_m": _f(g.track, 4),
                     "spar_od_m": _f(d["winfo"]["spar"]["D"], 5), "spar_wall_m": _f(d["winfo"]["spar"]["t"], 5)},
        "aero": {"CD0": _f(cdiag["CD0"], 5), "K": _f(cdiag["K"], 5), "e_inviscid": _f(d["aero"].e, 4),
                 "CLmax": _f(perf["CLmax"], 4), "CL_alpha_per_rad": _f(d["aero"].CL_alpha, 4),
                 "V_stall_ms": _f(perf["V_s"]), "V_max_ms": _f(perf["V_max"]),
                 "loiter": {k: conv(v) for k, v in perf["loiter"].items() if k != "drag_parts"},
                 "loiter_drag_breakdown": {k: _f(v, 6) for k, v in perf["loiter"]["drag_parts"].items()},
                 "climb": {k: conv(v) for k, v in perf["climb"].items()},
                 "best_glide": {k: conv(v) for k, v in perf["glide"].items()}},
        "throttle_cap": _f(d["throttle_cap"], 4),
        "loads": {"n_limit": _f(d["winfo"]["n_limit"], 3), "n_ultimate": _f(d["winfo"]["n_ult"], 3),
                  "V_C_ms": _f(d["V_C"], 3)},
        "controls": controls_json(best),
        "twist_study": _study_json(twist),
        "taper_study": _study_json(taper),
        "thrust_in_flight": flight_thrust_table(best),
        "parts": _parts(best),
        "engine_out": {k: _f(v, 4) for k, v in d["engine_out"].items()},
        "objective": {"score_kg": _f(best.score, 5), "mass_kg": _f(best.m, 5),
                      "stall_speed_landing_ms": _f(best.vs, 4),
                      "stall_speed_weight_g_per_ms": P.stall_speed_weight_g_per_ms},
        "lateral": _clean({k: v for k, v in (d.get("lateral") or {}).items() if k != "cons"}),
        "dynamics": _clean(d.get("dynamics")) if d.get("dynamics") else None,
        "balance": _clean({k: v for k, v in (d.get("balance") or {}).items()}),
        "landing": _clean({"approach": perf["approach"], "crow": perf.get("crow"),
                           "V_stall_landing_ms": perf["V_s_landing"], "V_touchdown_ms": perf["V_td"],
                           "CLmax_landing_wing": perf["CLmax_landing"],
                           "CLmax_landing_trimmed": perf["CLmax_landing_trimmed"],
                           "roll_grass_m": perf["s_landing"], "roll_pavement_m": perf["s_landing_pavement"],
                           "roll_grass_without_crow_m": perf.get("s_landing_nocrow"),
                           "mu_grass": perf["mu_grass"], "mu_pavement": perf["mu_pavement"]}),
        "wheel_study": _clean(wheels_) if wheels_ else None,
        "stall_study": _study_json(stall),
        "performance": {"takeoff_roll_m": _f(perf["takeoff"]["s"], 2),
                        "takeoff_roll_pavement_m": _f(perf["takeoff_pavement"]["s"], 2),
                        "landing_roll_m": _f(perf["s_landing"], 2),
                        "landing_roll_pavement_m": _f(perf["s_landing_pavement"], 2),
                        "stall_speed_landing_ms": _f(perf["V_s_landing"], 3),
                        "stall_onset_semispan_clean": _f(perf["stall_eta"], 3),
                        "stall_onset_semispan_landing": _f(perf["stall_eta_landing"], 3),
                        "CLmax_trimmed_clean": _f(perf["CLmax_trimmed"], 4),
                        "static_thrust_N": _f(perf["static"]["T"]),
                        "max_motor_current_A": _f(perf["I_motor_max"]),
                        "max_battery_current_A": _f(perf["I_batt_max"])},
        "mission_bmf": {k: conv(v) for k, v in bmf.items()},
        "mass_breakdown_kg": {k: _f(v, 5) for k, v in d["masses"].items()},
        "constraint_margins": {k: _f(v, 4) for k, v in best.cons.items()},
        "layout": layout(best),
        "design_variables": dict(zip(sizing.X_NAMES, [_f(v, 5) for v in best.x])),
        "design_variable_bounds": dict(zip(sizing.X_NAMES, [list(b) for b in sizing.X_BOUNDS])),
        "alternatives": [{"mass_kg": _f(r.m, 4),
                          "score_kg": _f(alt_score(r), 5) if math.isfinite(alt_score(r)) else None,
                          "label": r.combo.label()} for r in alts],
        "sensitivity": [{"param": r["param"], "base": r["base"],
                         "cases": [{k: conv(v) for k, v in c.items()} for c in r["cases"]]} for r in sens],
        "inputs": [{"name": p.name, "value": p.value, "units": p.units, "tag": p.tag,
                    "source": p.source, "measure": p.measure} for p in P.all()],
    }


def _load_design_point(path=None):
    """Re-build the saved design (parts + design variables + discrete picks) for
    --evaluate. Without stored picks (older JSON) evaluate() re-chooses them."""
    with open(path or os.path.join(OUT, "design_point.json")) as f:
        j = json.load(f)
    s = j["selection"]
    batt = {b.name: b for b in real_batteries()}[s["battery"]]
    combo = sizing.Combo(s["wing_airfoil"], s["wing_construction"], s["motor"], s["prop"], battery=batt,
                         controls=s.get("control_config", "flaps"),
                         tip_airfoil=s.get("wing_tip_airfoil"), washout=s.get("wing_washout_deg", 0.0),
                         taper=s.get("wing_taper"), picks=j.get("discrete_picks"))
    x = [j["design_variables"][k] for k in sizing.X_NAMES if k in j["design_variables"]]
    alts = []
    for a in j.get("alternatives", []):
        sc = a.get("score_kg")
        if sc is not None and abs(sc - a["mass_kg"]) < 1e-9:
            sc = None                       # older files stored the mass here (getattr fallback)
        alts.append(SimpleNamespace(m=a["mass_kg"], score=sc, combo=SimpleNamespace(label=(lambda l=a["label"]: l))))
    return sizing.evaluate(x, combo), alts


STUDIES = (("twist_study", "twist", "[F ] twist trade study (tip airfoil x washout, each re-optimized) ...",
            sizing.twist_study),
           ("stall_study", "stall", "[G ] stall-speed trade study (lightest design at each stall-speed cap) ...",
            sizing.stall_study),
           ("taper_study", "taper", "[I ] taper trade study (fixed taper ratios, each re-optimized) ...",
            sizing.taper_study))


def _parse(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="conceptual.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--evaluate", action="store_true",
                    help="skip the search; re-evaluate the saved design point with the current inputs")
    ap.add_argument("--twist", action="store_true", help="with --evaluate: re-run the twist trade study")
    ap.add_argument("--stall", action="store_true", help="with --evaluate: re-run the stall-speed trade study")
    ap.add_argument("--taper", action="store_true", help="with --evaluate: re-run the taper trade study")
    ap.add_argument("--workers", type=int, default=None, help="worker processes (default: all cores; 0 = inline)")
    ap.add_argument("--job-timeout", type=float, default=None,
                    help=f"per-job timeout in the pool, s (default {sizing.JOB_TIMEOUT_S:.0f} or SIZING_JOB_TIMEOUT_S)")
    ap.add_argument("--max-combos", type=int, default=None,
                    help="RESTRICTED search over N powertrains (pipeline / pool test only; or SIZING_MAX_COMBOS)")
    ap.add_argument("--out", default=None, help="output directory (default conceptual-design/outputs)")
    return ap.parse_args(argv)


class _Tee:
    """stdout -> terminal AND a buffer (saved as report.txt)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def first_feasible(final):
    """Re-evaluate the search results from scratch (with their discrete picks) and
    return the first that still passes every constraint, plus the rest. None
    passing is an ERROR - an infeasible design is never written silently."""
    for i, cand in enumerate(final):
        best = sizing.evaluate(cand.x, cand.combo)
        if best.feasible:
            return best, final[i:]
        print(f"[!] candidate {i} failed re-evaluation ({cand.combo.label()}): "
              + ", ".join(missed(best)))
    raise SystemExit(f"ERROR: none of the {len(final)} search candidates passes every constraint when "
                     "re-evaluated - nothing written (search / re-evaluation mismatch)")


def compete(best, cands):
    """Trade-study designs (re-evaluated with the NOMINAL parameters - the stall
    study ran under its own cap) compete with the search result; the better
    (feasible first, then lower score) becomes the design point."""
    winner = best
    for c in cands:
        r = sizing.evaluate(c.x, c.combo)
        if sizing.better(winner, r) is r and (not winner.feasible or r.score < winner.score - 1e-6):
            winner = r
    if winner is not best:
        print(f"[J ] a trade-study design beats the search result: score {winner.score:.5f} vs "
              f"{best.score:.5f} kg ({winner.combo.label()}, x = {tuple(round(float(v), 5) for v in winner.x)})"
              " -> adopted as the design point")
    return winner


def main(argv):
    """See the module docstring for the flags. Returns the exit status: 0 when
    the reported design meets every constraint, 1 when it misses any."""
    args = _parse(argv)
    out = os.path.abspath(args.out) if args.out else OUT
    os.makedirs(out, exist_ok=True)
    buf, stdout = io.StringIO(), sys.stdout
    sys.stdout = _Tee(stdout, buf)
    try:
        code = _main(args, out)
    finally:
        sys.stdout = stdout
    with open(os.path.join(out, "report.txt"), "w") as f:
        f.write(buf.getvalue())
    print(f" wrote {_rel(out)}/report.txt")
    return code


def _main(args, out):
    t0 = time.time()
    src = os.path.join(out, "design_point.json")
    if not os.path.exists(src):
        src = os.path.join(OUT, "design_point.json")
    with sizing.Pool(args.workers, timeout=args.job_timeout) as pool:
        prev = {}
        if args.evaluate:
            best, alts = _load_design_point(src)
            with open(src) as f:
                prev = json.load(f)
            print(f"[--evaluate] re-evaluated the saved design point (no search): {_rel(src)}")
        else:
            final = sizing.run(verbose=True, pool=pool, limit=args.max_combos)
            best, final = first_feasible(final)
            seen, alts = {(best.combo.motor, best.combo.prop, best.combo.battery.name)}, []
            for r in final[1:]:
                k = (r.combo.motor, r.combo.prop, r.combo.battery.name)
                if k not in seen:
                    seen.add(k)
                    alts.append(r)
                if len(alts) == 5:
                    break
        runtime = time.time() - t0
        studies, study_ts, study_note, fresh = {}, {}, {}, []
        for key, flag, msg, fn in STUDIES:
            if not args.evaluate or getattr(args, flag):
                print(msg)
                studies[key] = fn(best, pool=pool)
                study_ts[key] = None              # = this run (to_json stamps it)
                fresh.append(studies[key])
            elif prev.get(key):              # --evaluate: the earlier search's study, marked as such
                studies[key] = prev[key]
                study_ts[key] = (prev.get("study_generated") or {}).get(key) or prev.get("generated", "?")
                study_note[key] = (f"from the run of {study_ts[key]} - NOT re-run by --evaluate (add --{flag}); "
                                   "the design point or the inputs may have changed since")
    best = compete(best, sizing.study_results(*fresh))
    twist, stall, taper = (studies.get(k) for k in ("twist_study", "stall_study", "taper_study"))
    print("[H ] wheel trade study ...")
    wheels_ = wheel_study(best)
    print("[E ] sensitivity study ...")
    sens = sensitivity(best)
    cdiag = constraints.compute(best)
    constraints.plot(cdiag, os.path.join(out, "constraint_diagram.png"),
                     f"Constraint diagram - {best.m:.2f} kg, {best.combo.motor} + {best.combo.prop}")
    jp = os.path.join(out, "design_point.json")
    with open(jp, "w") as f:
        json.dump(to_json(best, alts, cdiag, sens, twist, wheels_, stall, taper, study_ts), f, indent=2,
                  default=str)
    if args.max_combos or sizing.max_combos():
        print("\n [!] RESTRICTED SEARCH (--max-combos / SIZING_MAX_COMBOS): pipeline test, NOT a design result")
    report(best, alts, cdiag, sens, runtime, twist, wheels_, stall, taper, study_note)
    import print_design
    import print_dimensions
    import print_parts
    import print_performance
    print_design.write(jp, os.path.join(out, "design_parameters.txt"))
    print_dimensions.write(jp, os.path.join(out, "dimensions.txt"), os.path.join(out, "dimensions_inches.txt"))
    import glob
    for old in glob.glob(os.path.join(out, "airfoils", "*.dat")):     # only the current design's sections
        os.remove(old)
    print_dimensions.write_airfoils(jp, os.path.join(out, "airfoils"))
    print_parts.write(jp, os.path.join(out, "parts_list.txt"), os.path.join(out, "parts_list.csv"))
    print_performance.write(jp, os.path.join(out, "performance.txt"))
    print(f" wrote {_rel(out)}/design_point.json, design_parameters.txt, dimensions.txt (+ _inches), "
          f"parts_list.txt/.csv, performance.txt, airfoils/*.dat, constraint_diagram.png")
    if not best.feasible:
        print(f"[!] the design point is INFEASIBLE - misses {', '.join(missed(best))} (exit status 1)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
