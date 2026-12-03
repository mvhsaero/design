"""
Bottom-up weight build-up (replaces historical regressions, which are fit to
full-size aircraft and do not represent a 1.5 m printed RC twin).

  structure  = material density x wetted area (x internal-structure ratio)
  wing spar  = two half-span carbon tubes (one per dihedral panel) sized from the root
               bending moment at ultimate load + the lightest root dihedral joiner;
               each tube checked to stay inside its panel's section
  gear       = main strap (printed PETG or 6061-T6, the lightest that passes) sized by
               the landing energy (14 CFR 23.473), stiffness -> static sag and stroke;
               nose leg from 14 CFR 23.499; load split from the gear geometry;
               wheels + brakes from data/wheels.csv, data/brakes.csv
  parts      = datasheet masses (data/*.csv)

cg_budget() places every mass item along the fuselage, gives the nominal CG,
its as-built scatter (mass + position uncertainty by source tag), the CG band
the stabilizer must cover, and the wing station that puts the CG mid-band.
"""
import math
from functools import lru_cache

import numpy as np

from atmosphere import G0
from catalog import airfoil_shape, carbon_tubes, components, escs, materials, nose_gears
from geometry import cg_x, load_split, nacelle_x, point_heights
from parameters import P

CONSTRUCTIONS = ("printed_lwpla", "foam_glass")


def spar_sizing(geom, m_to, n_ult, span_load=None):
    """Carbon tube spar, root bending moment from the Schrenk distribution.
    Returns dict(D, t, mass, util) - util > 1 means it cannot fit in the wing."""
    mat = materials()["cfrp_tube"]
    sigma, rho = mat["allowable_pa"], mat["density_kg_m3"]
    load = span_load if span_load is not None else geom.schrenk * geom.chord
    y_bar = float(np.sum(load * geom.y) / np.sum(load))
    M = n_ult * (m_to * G0 / 2) * y_bar                      # no inertia relief (conservative)
    Z = M / sigma
    D_max = P.spar_depth_frac * geom.wing.t_c * geom.wing.c_root
    t_min, D_min = P.spar_min_wall_m, P.spar_min_od_m

    def z_tube(D, t):
        d = max(D - 2 * t, 0.0)
        return math.pi * (D ** 4 - d ** 4) / (32 * D)

    z_solid_max = z_tube(D_max, D_max / 2)
    util = Z / z_solid_max
    if util >= 1.0:
        D, t = D_max, D_max / 2
    else:
        d4 = D_max ** 4 - 32 * Z * D_max / math.pi
        t = (D_max - d4 ** 0.25) / 2
        D = D_max
        if t < t_min:                      # min gauge: shrink diameter at t_min
            t = t_min
            lo, hi = min(D_min, D_max), D_max
            if z_tube(lo, t) >= Z:
                D = lo
            else:
                for _ in range(50):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (lo, mid) if z_tube(mid, t) >= Z else (mid, hi)
                D = hi
            t = min(t, D / 2)
    # two half-span tubes, one per dihedral panel (length measured along the panel)
    L_half = P.spar_span_frac * geom.b / 2 / math.cos(math.radians(geom.dihedral_deg))
    L = 2 * L_half
    mass = rho * math.pi * (D ** 2 - max(D - 2 * t, 0) ** 2) / 4 * L
    out = dict(D=D, t=t, mass=mass, util=util, M_root=M, y_bar=y_bar, tube=None, n_tubes=0,
               L_half=L_half, n_pieces=2)
    if P.spar_from_catalog:
        # lightest catalog tube that fits the root depth and carries the moment
        fits = [tb for tb in carbon_tubes() if tb.od <= D_max]
        ok = [tb for tb in fits if z_tube(tb.od, (tb.od - tb.id) / 2) >= Z]
        if ok:
            tb = min(ok, key=lambda x: x.kg_per_m)
        else:                                   # nothing works: the strongest that fits (util > 1)
            tb = max(fits or carbon_tubes(), key=lambda x: z_tube(x.od, (x.od - x.id) / 2))
        tw = (tb.od - tb.id) / 2
        per_tube = max(1, math.floor(tb.length / L_half + 1e-9))     # half-span pieces cut from one stock tube
        out.update(D=tb.od, t=tw, mass=tb.kg_per_m * L, util=Z / z_tube(tb.od, tw)
                   if tb.od <= D_max else max(util, 1.01), tube=tb.name,
                   n_tubes=math.ceil(2 / per_tube) if L_half <= tb.length else 2 * math.ceil(L_half / tb.length))
    out["joiner"] = spar_joiner(M, out["D"], out["t"], D_max, geom.dihedral_deg)
    out["mass"] += out["joiner"]["mass"]
    return out


def spar_joiner(M_ult, D_tube, t_tube, D_max, dihedral_deg):
    """Root dihedral joiner: the lightest candidate (P.spar_joiner_types) that carries the
    ultimate root bending moment M_ult and fits. Solid rod: Z = pi d^3/32; sleeve over the tube
    ends (ID = tube OD): Z = pi (D^4 - d^4) / (32 D). Length = 2 x insertion (bent at the root
    by 2 x dihedral)."""
    mat = materials()
    L_j = 2 * P.spar_joiner_insertion_m
    d_in = D_tube - 2 * t_tube
    cands = []
    for kind in P.spar_joiner_types:
        if kind == "music_wire_rod":
            m_ = mat["music_wire"]
            d = (32 * M_ult / (math.pi * m_["allowable_pa"])) ** (1 / 3)
            fit = d / max(d_in, 1e-9)                               # must slide inside the tube
            mass = m_["density_kg_m3"] * math.pi * d ** 2 / 4 * L_j
            cands.append(dict(kind=kind, material="music_wire", od=d, id=0.0, mass=mass, util=fit,
                              desc=f"bent music-wire rod {d * 1000:.2f} mm (min; use the stock size up that "
                                   f"fits the {d_in * 1000:.1f} mm tube ID)"))
            continue
        mname = "petg_printed" if kind == "petg_sleeve" else "aluminum_6061_t6"
        m_ = mat[mname]
        k = 32 * M_ult / (math.pi * m_["allowable_pa"])
        lo, hi = D_tube, D_tube + 0.05
        for _ in range(60):                                        # D^4 - d^4 = k D
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if mid ** 4 - D_tube ** 4 >= k * mid else (mid, hi)
        D = hi
        mass = m_["density_kg_m3"] * math.pi * (D ** 2 - D_tube ** 2) / 4 * L_j
        cands.append(dict(kind=kind, material=mname, od=D, id=D_tube, mass=mass, util=D / D_max,
                          desc=f"{'printed PETG' if kind == 'petg_sleeve' else 'bent 6061-T6 tube'} V sleeve "
                               f"{D * 1000:.1f} OD x {D_tube * 1000:.1f} ID mm"))
    ok = [c for c in cands if c["util"] <= 1.0]
    best = min(ok, key=lambda c: c["mass"]) if ok else min(cands, key=lambda c: c["util"])
    best = dict(best, length=L_j, insertion=P.spar_joiner_insertion_m, bend_deg=2 * dihedral_deg,
                M_ult=M_ult, candidates=cands)
    return best


@lru_cache(maxsize=None)
def _af_surfaces(name):
    """upper/lower surface z/c as functions of x/c (from the coordinates, Selig order)."""
    xy = airfoil_shape(name)["coords"]
    i = int(np.argmin(xy[:, 0]))
    up, lo = xy[:i + 1][::-1], xy[i:]
    return (lambda xc: np.interp(xc, up[:, 0], up[:, 1])), (lambda xc: np.interp(xc, lo[:, 0], lo[:, 1]))


def spar_tube_fit(geom, root_af, tip_af, D, n_st=25):
    """Each half-span tube is straight inside its (dihedral) panel, at a constant x (unswept tube
    at the root max-thickness station), from the root camber point to the camber point at its outer
    end. Along its whole length the tube +/- radius must stay inside the local section (linear
    root->tip airfoil loft, linear washout about the quarter chord) minus one skin.
    Returns dict(margin = min clearance / radius (>= 0 fits), z_root, z_end, tilt_deg, y_end)."""
    w = geom.wing
    rs = airfoil_shape(root_af)
    xc_r = rs["x_tmax"]
    dx = (xc_r - 0.25) * w.c_root                                  # tube aft of the quarter chord
    y_end = P.spar_span_frac * geom.b / 2
    ys = np.linspace(0.0, y_end, n_st)
    c = geom.chord_at(ys)
    xc = 0.25 + dx / c
    eta = 2 * ys / geom.b
    ur, lr = _af_surfaces(root_af)
    ut, lt_ = _af_surfaces(tip_af)
    twist = geom.twist_at(ys)                                      # rad, negative = washout (nose down)
    shift = -dx * np.sin(twist)                                    # aft points rise under washout
    zu = c * ((1 - eta) * ur(xc) + eta * ut(xc)) + shift
    zl = c * ((1 - eta) * lr(xc) + eta * lt_(xc)) + shift
    zc = 0.5 * (zu + zl)
    z_t = zc[0] + (zc[-1] - zc[0]) * ys / y_end                    # straight tube, camber point to camber point
    r = D / 2
    gap = P.spar_skin_clearance_m
    m = np.minimum(zu - gap - (z_t + r), (z_t - r) - (zl + gap))
    return dict(margin=float(np.min(m) / r), worst_y=float(ys[int(np.argmin(m))]), z_root=float(z_t[0]),
                z_end=float(z_t[-1]), y_end=float(y_end), xc_root=float(xc[0]), xc_end=float(xc[-1]),
                tilt_deg=float(math.degrees(math.atan2(z_t[-1] - z_t[0], y_end))))


def design_cruise_speed(W_S, V_H):
    """14 CFR 23.335(a): V_C >= 33 sqrt(W/S) kt (W/S in psf), and V_C need not
    exceed 0.9 V_H (max level speed). Returns the lowest permissible V_C [m/s]."""
    vc_min = 33 * math.sqrt(W_S * 0.0208854) * 0.514444
    return min(vc_min, 0.9 * V_H)


def gust_load_factor(W_S, V_C, V_stall, rho, mac, cl_alpha):
    """14 CFR 23.341 (SI): n = 1 + Kg rho0 Ude V_eas a / (2 W/S), capped at the
    stall-limited load factor (V_C/V_s)^2 - the wing cannot exceed CLmax, and the
    linear Pratt formula overpredicts badly at gust/airspeed ratios ~1 (RC)."""
    rho0 = 1.225
    mu_g = 2 * W_S / (rho * mac * cl_alpha * G0)
    k_g = 0.88 * mu_g / (5.3 + mu_g)
    v_eas = V_C * math.sqrt(rho / rho0)
    n_pratt = 1 + k_g * rho0 * P.gust_ude_ms * v_eas * cl_alpha / (2 * W_S)
    return min(n_pratt, (V_C / V_stall) ** 2)


def mass_breakdown(geom, wing_af, construction, motor, prop, esc, battery, m_to, n_limit,
                   span_load=None, n_flap_servos=0):
    mat = materials()
    rho_lw = mat["lw_pla_foamed"]["density_kg_m3"]
    out = {}

    # ---- wing
    if construction == "printed_lwpla":
        out["wing_shell"] = rho_lw * P.wing_skin_t_m * geom.wing.S_wet * (1 + P.wing_internal_ratio)
    elif construction == "foam_glass":
        int_c2 = 2 * float(np.sum(geom.chord ** 2)) * geom.dy
        area_ratio = (0.5 * (wing_af.root.area_ratio + wing_af.tip.area_ratio)
                      if hasattr(wing_af, "root") else wing_af.area_ratio)
        core = mat["eps_foam_core"]["density_kg_m3"] * area_ratio * int_c2
        skin = mat["glass_laminate_25gsm"]["areal_kg_m2"] * geom.wing.S_wet
        out["wing_shell"] = core + skin
    else:
        raise ValueError(construction)
    n_ult = n_limit * P.factor_of_safety
    spar = spar_sizing(geom, m_to, n_ult, span_load)
    out["wing_spar"] = spar["mass"]

    # ---- tails, fuselage, nacelles (LW-PLA)
    tail_k = rho_lw * P.tail_skin_t_m * (1 + P.tail_internal_ratio)
    out["htail"] = tail_k * geom.htail.S_wet
    out["vtail"] = tail_k * geom.vtail.S_wet
    out["fuselage"] = rho_lw * P.fus_skin_t_m * geom.fus_S_wet * (1 + P.fus_frames_ratio)
    out["nacelles"] = P.n_motors * (rho_lw * P.nacelle_skin_t_m * geom.nac_S_wet
                                    + P.motor_mount_mass_kg)

    # ---- landing gear: main strap from the landing energy (material chosen), nose gear from 23.499
    W = m_to * G0
    main_g = choose_main_gear(geom, m_to)
    nose_g = size_nose_gear(geom, m_to)
    mw, nw, br = geom.main_wheel, geom.nose_wheel, geom.brake
    gear_main = main_g["mass"] + P.main_gear_hardware_mass_kg + 2 * mw.mass_kg
    gear_nose = nose_g["mass"] + nw.mass_kg
    out["landing_gear"] = gear_main + gear_nose
    out["wheel_brakes"] = br.mass_kg(2) if br.active else 0.0

    # ---- propulsion
    out["motors"] = P.n_motors * motor.mass_kg
    out["props_spinners"] = P.n_motors * (prop.mass_kg + P.spinner_mass_kg)
    # no catalog ESC carries the current (esc_available fails anyway): heaviest catalog ESC as placeholder
    out["escs"] = P.n_motors * (esc.mass_kg if esc is not None else max(e.mass_kg for e in escs()))
    out["power_wiring"] = 2 * P.n_motors * power_wire_run(geom) * P.power_wire_kg_m

    # ---- avionics + battery + payload
    out["avionics_servos"] = sum(c.qty * c.mass_kg for c in components())
    out["flap_servos"] = n_flap_servos * P.flap_servo_mass_kg
    out["growth_allowance"] = P.weight_growth_allowance * sum(out.values())
    out["battery"] = battery.mass_kg
    out["payload"] = P.payload_kg

    root_af = getattr(wing_af, "root", wing_af).name
    tip_af = getattr(wing_af, "tip", wing_af).name
    spar["fit"] = spar_tube_fit(geom, root_af, tip_af, spar["D"])
    info = dict(spar=spar, n_limit=n_limit, n_ult=n_ult, gear_strap_t=main_g["t"], nose_wire_d=nose_g["d_wire"],
                gear_main=gear_main, gear_nose=gear_nose, main_gear_material=main_g["material"],
                nose_gear_model=nose_g["model"], nose_gear_fits=nose_g["fits"], nose_gear_type=P.nose_gear_type,
                nose_leg_d=nose_g["leg_d"], main_gear=main_g, nose_gear=nose_g,
                n_landing=main_g["n_ground"],
                brake_wheels=2 * br.mass_per_wheel_kg if br.active else 0.0,
                brake_actuator=br.actuator_mass_kg + br.cable_mass_kg if br.active else 0.0)
    return out, info


def power_wire_run(geom):
    """One power lead: nacelle (motor station) along the wing to the root, down the fuselage
    side, along the bay to its centre, + connector slack."""
    return (geom.y_eng + abs(geom.x_bay_center - geom.x_qc) + geom.fus_h / 2 + P.power_wire_slack_m)


# =====================================================================
# Landing gear
# =====================================================================
@lru_cache(maxsize=None)
def gear_material(name):
    """density, allowable, Young's modulus and long-term (creep) allowable from data/materials.csv"""
    from catalog import _rows
    r = {row["name"]: row for row in _rows("materials.csv")}[name]
    f = lambda k: float(r[k]) if r.get(k) else None
    return dict(name=name, rho=f("density_kg_m3"), sigma=f("allowable_pa"), E=f("E_pa"),
                sigma_long=f("long_term_allowable_pa") or f("allowable_pa"), tag=r["tag"])


def design_sink_rate(W, S, v_approach_sink=0.0):
    """14 CFR 23.473(d) V = 4.4 (W/S)^0.25 ft/s (W/S lb/ft^2), capped at 10 ft/s, without its 7 ft/s
    manned-GA floor - but never less than the idle-power (unflared) approach descent rate."""
    ws_psf = W / S * 0.0208854
    v = min(P.landing_sink_k_fps * ws_psf ** 0.25, P.landing_sink_max_fps) * 0.3048
    return max(v, v_approach_sink) if P.landing_sink_unflared else v


def leg_compliance(L, e, theta, EI):
    """Vertical deflection per unit vertical axle load of one strap leg: a cantilever of length L at
    theta from the vertical, clamped at the fuselage corner, loaded at the wheel centre e outboard
    of the leg end. Bending moment M(s) = F (e + s sin theta) at s from the leg end (Castigliano):
        delta / F = (e^2 L + e L^2 sin(theta) + L^3 sin^2(theta) / 3) / (E I)
    (e = 0: the classic F sin^2(theta) L^3 / (3 E I); axial and wheel-scrub stiffness neglected)."""
    s = math.sin(theta)
    return (e ** 2 * L + e * L ** 2 * s + L ** 3 * s ** 2 / 3) / EI


def landing_impact(m, k_total, v):
    """Energy balance, linear spring, lift = landing_wing_lift_frac W during the impact:
       1/2 m v^2 + (1 - f_L) W delta = 1/2 k delta^2   ->  delta_max, F_peak = k delta_max."""
    W_net = (1 - P.landing_wing_lift_frac) * m * G0
    d = (W_net + math.sqrt(W_net ** 2 + k_total * m * v ** 2)) / k_total
    return d, k_total * d


def main_gear_at(geom, m, mat_name, t):
    """Main strap of thickness t: sag fixed point (legs drawn longer by the sag so they sag to the
    static height), landing impact, stresses and margins (>= 0 = OK)."""
    gm = gear_material(mat_name)
    gi = geom.gear_info
    W = m * G0
    w = P.gear_plate_width_m
    th = math.radians(P.main_leg_angle_deg)
    e = gi["axle_offset"]
    r_w = geom.main_wheel.d / 2
    EI = gm["E"] * w * t ** 3 / 12
    Z = w * t ** 2 / 6
    f_aft = load_split(geom, cg_x(geom, "aft"))                    # heaviest static main load
    F_st = W * f_aft / 2                                           # per leg
    sag, ok_fp = 0.0, True
    for _ in range(60):
        L = (geom.gear_h + sag - r_w) / math.cos(th)
        new = F_st * leg_compliance(L, e, th, EI)
        if new > 2 * geom.gear_h:                                  # far too soft: no static equilibrium
            ok_fp = False
            sag = new
            break
        if abs(new - sag) < 1e-7:
            sag = new
            break
        sag = new
    L = max((geom.gear_h + sag - r_w) / math.cos(th), 1e-4)
    k_leg = 1 / leg_compliance(L, e, th, EI)
    gs = geom.gear_state or {}
    v = design_sink_rate(W, geom.S, gs.get("approach_sink_ms", 0.0))
    # foam tyre in series with each strap leg (P.main_tyre_k_n_per_m; None = rigid tyre, conservative)
    kt = P.main_tyre_k_n_per_m
    k_unit = k_leg if not kt else 1.0 / (1.0 / k_leg + 1.0 / kt)
    d_max, F_pk = landing_impact(m, 2 * k_unit, v)                 # mains take the whole impact
    arm = e + L * math.sin(th)
    if P.gear_strength_criterion == "reserve_energy":              # 14 CFR 23.723(b): drop at 1.2 v
        F_res = landing_impact(m, 2 * k_unit, P.gear_reserve_sink_factor * v)[1]
        sig_ult = max(F_res, F_pk) / 2 * arm / Z
    else:                                                          # ultimate = FoS x limit (peak) load
        sig_ult = P.factor_of_safety * (F_pk / 2) * arm / Z
    sig_st = F_st * arm / Z
    sag_tyre = F_st / kt if kt else 0.0
    stroke = d_max - sag - sag_tyre                                # travel beyond the static position
    room = max(gi["clear_hard_min"], 1e-6)
    marg = dict(strength=1 - sig_ult / gm["sigma"], stroke=1 - stroke / room, creep=1 - sig_st / gm["sigma_long"],
                sag=1.0 if ok_fp else -1.0)
    mass = gm["rho"] * w * t * (2 * L + geom.fus_w)
    return dict(material=mat_name, t=t, w=w, L=L, angle_deg=P.main_leg_angle_deg, axle_offset=e, sag=sag,
                k_leg=k_leg, v_sink=v, delta_max=d_max, stroke=stroke, stroke_room=room, F_peak=F_pk,
                n_ground=F_pk / W, sigma_ult=sig_ult, sigma_static=sig_st, allowable=gm["sigma"],
                long_term_allowable=gm["sigma_long"], margins=marg, margin=min(marg.values()), mass=mass,
                f_main_static_aft=f_aft, h_free=geom.gear_h + sag,
                track_free=geom.fus_w + 2 * (L * math.sin(th) + e))


def size_main_gear(geom, m, mat_name):
    """Thinnest strap (bisection; every margin grows with t) meeting strength at ultimate, stroke
    and creep. If even gear_strap_t_max_m fails, that thickness is returned (margin < 0)."""
    lo, hi = 1e-4, P.gear_strap_t_max_m
    top = main_gear_at(geom, m, mat_name, hi)
    if top["margin"] < 0:
        return top
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if main_gear_at(geom, m, mat_name, mid)["margin"] < 0 else (lo, mid)
    return main_gear_at(geom, m, mat_name, hi)


def choose_main_gear(geom, m):
    """P.main_gear_material = 'auto': lightest strap material that passes; else the named one."""
    names = P.main_gear_materials if P.main_gear_material == "auto" else (P.main_gear_material,)
    res = [size_main_gear(geom, m, n) for n in names]
    ok = [r for r in res if r["margin"] >= 0]
    best = min(ok, key=lambda r: r["mass"]) if ok else max(res, key=lambda r: r["margin"])
    return dict(best, alternatives={r["material"]: {k: r[k] for k in (
        "t", "L", "mass", "sag", "stroke", "delta_max", "n_ground", "margin", "sigma_ult")} for r in res})


def size_nose_gear(geom, m):
    """Nose leg from 14 CFR 23.499 at the forward-CG static nose reaction (from the gear geometry):
    vertical 2.25 N_s with drag 0.8 x vertical at the axle (arm: fuselage-bottom bearing to axle), or
    side 0.7 x vertical at ground contact (arm: to the ground). Ultimate = x factor_of_safety."""
    mat = materials()
    gi = geom.gear_info
    W = m * G0
    N_s = W * (1 - load_split(geom, cg_x(geom, "fwd")))
    V = P.nose_load_vertical_factor * N_s
    h_n, r_n = gi["h_nose"], geom.nose_wheel.d / 2
    M_lim = max(P.nose_load_drag_factor * V * (h_n - r_n), P.nose_load_side_factor * V * h_n)
    M = P.factor_of_safety * M_lim
    mw_ = mat["music_wire"]
    d_wire = max((32 * M / (math.pi * mw_["allowable_pa"])) ** (1 / 3), P.music_wire_min_d_m)
    out = dict(N_static=N_s, M_ult=M, d_wire=d_wire, leg_d=d_wire, model=None, fits=True,
               strut_L=geom.nose_strut_L, leg_L=geom.nose_strut_L, fork_mass=0.0, leg_mass=0.0)
    if P.nose_gear_type == "printed_petg":
        pg = mat["petg_printed"]
        leg_d = max((32 * M / (math.pi * pg["allowable_pa"])) ** (1 / 3), P.printed_nose_leg_min_d_m)
        fw, ft = P.printed_fork_section_m
        w_w = geom.nose_wheel.w
        leg_L = gi["nose_leg_exposed"] + P.nose_mount_depth_m             # fork bridge to top of the mount
        leg = pg["density_kg_m3"] * math.pi * leg_d ** 2 / 4 * leg_L
        bridge = w_w + 2 * (ft + P.nose_fork_side_gap_m)
        fork = pg["density_kg_m3"] * fw * ft * (2 * gi["fork_tine"] + bridge)
        out.update(leg_d=leg_d, leg_L=leg_L, leg_mass=leg, fork_mass=fork, fork_bridge=bridge,
                   fork_tine=gi["fork_tine"], fits=P.nose_wheel_clearance_m >= P.nose_fork_tire_gap_m + ft - 1e-9,
                   mass=leg + fork + P.printed_nose_mount_mass_kg + P.nose_gear_hardware_mass_kg,
                   model=f"printed PETG nose leg {leg_d * 1000:.1f} mm + fork")
    elif P.nose_gear_type == "catalog":
        cands = sorted(nose_gears(), key=lambda n_: n_.leg_length)
        good = [n_ for n_ in cands if n_.leg_length >= geom.nose_strut_L and n_.wire_d >= d_wire]
        ng = good[0] if good else cands[-1]
        out.update(model=ng.name, fits=bool(good), mass=ng.mass_kg)    # complete assembly
    else:
        L_w = geom.nose_strut_L + P.music_wire_bend_allowance_m
        out.update(mass=mw_["density_kg_m3"] * math.pi * d_wire ** 2 / 4 * L_w + P.nose_steer_mass_kg,
                   leg_L=L_w)
    return out


def gear_state(geom, winfo, m, perf=None, tail=None, bal=None, aero=None):
    """What the next sizing iteration's geometry.build needs from this one (gear=...): strap
    thickness + static sag, nose-leg diameter, mass, CG and gear stations, static (stance) and
    liftoff attitudes, approach descent rate."""
    mg, ng = winfo["main_gear"], winfo["nose_gear"]
    st = dict(W=m * G0, strap_t=mg["t"], sag_m=mg["sag"], nose_leg_d=ng["leg_d"],
              f_main_static=load_split(geom, cg_x(geom, "nominal")))
    if perf is not None:
        ap = perf["approach"]
        st["approach_sink_ms"] = ap["V"] * math.sin(math.radians(ap["glide_deg"]))
    if tail is not None:
        st.update(x_main=tail["x_main_gear"], x_cg_fwd=tail["x_cg_fwd"], x_cg_aft=tail["x_cg_aft"],
                  attitude_deg=tail["stance_deg"])
        if aero is not None and perf is not None:
            V_lo = perf["takeoff"]["V_lo"]
            CL_lof = m * G0 / (0.5 * aero.atm.rho * V_lo ** 2 * aero.S)
            st["liftoff_deg"] = math.degrees(aero.clean.alpha_root(CL_lof) - tail["i_w"])
    if bal is not None:
        st["x_cg"] = bal["x_cg"]
    return st


def gear_checks(geom, winfo, tail=None):
    """Constraint margins (>= 0 OK) of the built gear: tip-back in the static (sagged) attitude,
    grass clearance of every non-wheel part (static + liftoff attitude), main strap, nose fit."""
    gi = geom.gear_info
    pts = gi["points"]
    floor = gi["sinkage_m"] + P.grass_height_m
    worst = math.inf
    for th in (gi["attitude_deg"], gi["liftoff_deg"]):
        hs = point_heights(pts, geom.fus_h, geom.gear_h, gi["x_main"], th)
        worst = min(worst, min(h - floor - p[3] for h, p in zip(hs, pts)))
    out = dict(grass_clearance=worst / P.grass_height_m,
               main_gear_fits=winfo["main_gear"]["margin"])
    x_m = tail["x_main_gear"] if tail else gi["x_main"]
    x_aft = tail["x_cg_aft"] if tail else cg_x(geom, "aft")
    z = geom.gear_h + geom.fus_h / 2
    phi = math.degrees(math.atan2(x_m - x_aft, z)) - (tail["stance_deg"] if tail else gi["attitude_deg"])
    out["tipback"] = phi / P.tipback_deg - 1
    out["tipback_deg"] = phi
    return out


def avionics_power_w():
    return P.avionics_power_factor * sum(c.qty * c.power_w for c in components())


# =====================================================================
# Balance: component stations, CG scatter, CG band, wing placement
# =====================================================================
STRUCTURE = ("wing_shell", "wing_spar", "htail", "vtail", "fuselage", "nacelles")


def _sigma(tag):
    t = (tag or "").upper()
    if t.startswith("DATASHEET"):
        return P.mass_sigma_datasheet
    return P.mass_sigma_estimate


def nacelle_stations(geom):
    """x of nacelle front/rear, motor, ESC and prop (tractor, wing-mounted)."""
    c_eng = float(geom.chord_at(geom.y_eng))
    nx = nacelle_x(c_eng, geom.x_qc, geom.nac_L)
    return dict(c_eng=c_eng, x_le=nx["x_le"], x_front=nx["x_front"], x_rear=nx["x_rear"], x_prop=nx["x_prop"],
                motor_len=P.motor_length_to_od * (geom.nac_d - 2 * P.nacelle_wall_gap_m))


def component_stations(geom, masses, winfo, battery, x_main, x_nose, wing_af_name, motor, esc, prop):
    """Every mass item: name, mass, x [m from nose], 1-sigma mass fraction, and
    whether it moves with the wing (wing, nacelles, tails, main gear) or stays
    with the fuselage (bay contents, nose gear, fuselage shell)."""
    from catalog import airfoil_shape as shp
    from geometry import fuselage_volume_centroid
    g = geom
    mac, x_qc = g.wing.mac, g.x_qc
    wsh, tsh = shp(wing_af_name), shp(P.tail_airfoil)
    nac = nacelle_stations(g)
    x_spar = x_qc + (wsh["x_tmax"] - 0.25) * g.wing.c_root
    x_bay = g.x_bay_center
    _, x_fus = fuselage_volume_centroid(g)
    items = []

    def add(name, m, x, sig, moves):
        if m > 0:
            items.append(dict(name=name, m=float(m), x=float(x), sigma=float(sig), wing=bool(moves)))

    s_st = P.mass_sigma_structure
    add("wing shell", masses["wing_shell"], x_qc + (wsh["x_centroid"] - 0.25) * mac, s_st, True)
    add("wing spar", masses["wing_spar"], x_spar, P.mass_sigma_datasheet, True)
    add("horizontal tail", masses["htail"], g.x_tail + (tsh["x_centroid"] - 0.25) * g.htail.mac, s_st, True)
    add("fin", masses["vtail"], g.x_tail + (tsh["x_centroid"] - 0.25) * g.vtail.mac, s_st, True)
    add("fuselage shell", masses["fuselage"], x_fus, s_st, False)
    add("nacelles + mounts", masses["nacelles"], 0.5 * (nac["x_front"] + nac["x_rear"]), s_st, True)
    add("motors", masses["motors"], nac["x_front"] + 0.5 * nac["motor_len"], P.mass_sigma_datasheet, True)
    add("props + spinners", masses["props_spinners"], nac["x_prop"], P.mass_sigma_estimate, True)
    add("ESCs", masses["escs"], nac["x_front"] + nac["motor_len"] + P.esc_offset_behind_motor_m,
        P.mass_sigma_datasheet if esc is not None else P.mass_sigma_estimate, True)
    add("power wiring", masses["power_wiring"], x_spar, P.mass_sigma_estimate, True)
    add("main gear + wheels", winfo["gear_main"], x_main, P.mass_sigma_estimate, True)
    add("nose gear + wheel", winfo["gear_nose"], x_nose, P.mass_sigma_estimate, False)
    add("wheel brakes", winfo.get("brake_wheels", 0.0), x_main, P.mass_sigma_estimate, True)
    add("brake servo + cable", winfo.get("brake_actuator", 0.0), x_bay, P.mass_sigma_estimate, False)
    for c in components():
        m_c = c.qty * c.mass_kg
        sig = _sigma(c.tag)
        if "servo" in c.name.lower():
            # 2 aileron servos in the wing; elevator, rudder, nose-steering servos in the bay
            add("aileron servos", 2 * c.mass_kg, x_qc, sig, True)
            add("tail + steering servos", (c.qty - 2) * c.mass_kg, x_bay, sig, False)
        elif "hinge" in c.name.lower():
            add(c.name + " (wing half)", m_c / 2, x_qc + 0.5 * mac, sig, True)
            add(c.name + " (tail half)", m_c / 2, g.x_tail + 0.5 * g.htail.mac, sig, True)
        elif "wiring" in c.name.lower():
            add(c.name, m_c, x_qc, sig, True)
        else:
            add(c.name, m_c, x_bay, sig, False)
    add("flap servos", masses.get("flap_servos", 0.0), x_qc, P.mass_sigma_estimate, True)
    add("payload", masses.get("payload", 0.0), x_bay, 0.0, False)
    # growth allowance spread over everything except the battery, in proportion
    m_nb = sum(i["m"] for i in items)
    k_g = 1 + masses.get("growth_allowance", 0.0) / max(m_nb, 1e-9)
    for i in items:
        i["m"] *= k_g
    add("battery", battery.mass_kg, x_bay, P.mass_sigma_datasheet, False)
    return items


def cg_budget(geom, items, h_mid):
    """Nominal CG, as-built scatter, required CG band and the wing station that
    puts the nominal CG at h_mid (fraction of MAC aft of the MAC leading edge).

    sigma_x = sqrt(sum[(sigma_m,i m_i (x_i - x_cg))^2 + (m_i sigma_pos)^2]) / m
    band    = 2 * (max(0, k sigma_x - battery-slide authority) + balancing tolerance)
    """
    g = geom
    m = sum(i["m"] for i in items)
    x_cg = sum(i["m"] * i["x"] for i in items) / m
    var = sum((i["sigma"] * i["m"] * (i["x"] - x_cg)) ** 2 + (i["m"] * P.component_position_tol_m) ** 2
              for i in items)
    sig = math.sqrt(var) / m
    m_batt = sum(i["m"] for i in items if i["name"] == "battery")
    slide = P.battery_slide_m * m_batt / m
    resid = max(0.0, P.cg_coverage_sigma * sig - slide)
    band = 2 * (resid + P.cg_balance_tol_m)
    # wing station so the CG lands at h_mid:  x_cg = x_qc + (h_mid - 0.25) mac
    mac = g.wing.mac
    fixed = [i for i in items if not i["wing"]]
    moving = [i for i in items if i["wing"]]
    m_f = sum(i["m"] for i in fixed)
    x_qc_new = (sum(i["m"] * i["x"] for i in fixed) + sum(i["m"] * (i["x"] - g.x_qc) for i in moving)
                - m * (h_mid - 0.25) * mac) / max(m_f, 1e-9)
    h_cg = (x_cg - (g.x_qc - 0.25 * mac)) / mac
    return dict(m=m, x_cg=x_cg, h_cg=h_cg, sigma_x=sig, slide_authority=slide, residual=resid,
                band_m=band, band_frac_mac=band / mac, x_qc_target=x_qc_new, x_qc=g.x_qc,
                h_mid=h_mid, items=items, clamped=g.x_qc_clamped)
