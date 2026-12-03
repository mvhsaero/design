"""
Builds the aircraft layout from the sizing variables.

Configuration (README notional concept): high wing on top of the fuselage,
twin wing-mounted tractor props, conventional tail, fixed tricycle gear.

The fuselage is sized by what it must carry (battery + avionics + battery trim
slide), the motor station by prop clearance. The static main-gear height is the
smallest that keeps every non-wheel part (fuselage, nacelles, prop tips + clearance,
tail at the liftoff attitude) above the grass top on turf (wheel sinkage included)
and the nose wheel under the fuselage; the strap legs add the static sag (previous
sizing iteration, weights.size_main_gear) so the as-built legs sag to that height,
and the nose strut sets the sagged static attitude to the takeoff stance. The fin is
the coupled engine-out need (lateral.py), and optionally at least the roll-entry
sideslip need (P.roll_entry_sizing, dynamics.fin_min_roll_entry); the
Raymer tail-volume value is only the starting fin (or a floor with
P.vtail_volume_floor); the stabilizer comes from the
scissor plot (controls.tail_and_elevator; optionally floored at the Raymer value with
P.htail_volume_floor) or, with P.htail_sizing = 'tail_volume', the Raymer value. The wing position
along the fuselage (x_qc) is solved in the sizing loop so the nominal CG sits mid-band (weights.cg_budget).
"""
import math
from dataclasses import dataclass

import numpy as np

from catalog import components, main_wheel, nose_wheel, wheel_brake
from parameters import P

N_STATIONS = 12   # spanwise strips per semispan


@dataclass
class Surface:
    S: float
    b: float
    taper: float
    c_root: float
    c_tip: float
    mac: float
    t_c: float
    S_wet: float


def _surface(S, AR, taper, t_c):
    """Trapezoidal surface. For a fin, b is its height and AR = h^2/S."""
    b = math.sqrt(AR * S)
    c_root = 2 * S / (b * (1 + taper))
    mac = (2 / 3) * c_root * (1 + taper + taper ** 2) / (1 + taper)
    s_wet = S * (1.977 + 0.52 * t_c)                  # Raymer eq. 7.11
    return Surface(S, b, taper, c_root, taper * c_root, mac, t_c, s_wet)


@dataclass
class Geometry:
    wing: Surface
    htail: Surface
    vtail: Surface
    l_t: float
    # spanwise strips (semispan)
    y: np.ndarray
    dy: float
    chord: np.ndarray
    schrenk: np.ndarray       # local cl / CL (Schrenk)
    # fuselage
    fus_w: float
    fus_h: float
    fus_d_eq: float
    fus_L: float
    fus_S_wet: float
    bay_L: float
    # nacelles, motors, props
    nac_d: float
    nac_L: float
    nac_S_wet: float
    y_eng: float
    prop_D: float
    # gear
    gear_h: float
    track: float
    main_leg_L: float
    nose_strut_L: float
    wing_height: float
    sv_volume: float
    sv_engine_out: float
    sh_volume: float = 0.0
    sh_trim: float = 0.0
    washout_deg: float = 0.0          # geometric twist: tip incidence lower by this
    t_c_tip: float = 0.0
    x_qc: float = 0.0                 # wing root quarter chord, aft of the nose tip
    L_nose: float = 0.0
    main_wheel: object = None
    nose_wheel: object = None
    brake: object = None
    x_qc_clamped: bool = False
    dihedral_deg: float = 0.0         # each wing panel, from the root (sized for spiral stability)
    gear_state: dict = None           # previous-iteration gear sizing + stations (weights.gear_state)
    gear_info: dict = None            # gear layout built here (heights, legs, clearances, drag areas)

    @property
    def x_bay_center(self):
        return self.L_nose + self.bay_L / 2

    @property
    def x_nose_gear(self):
        return P.nose_gear_x_frac * self.L_nose

    @property
    def ground_attitude_deg(self):
        """static nose-up attitude on the gear (the takeoff stance, or 0 = fuselage level)"""
        return self.gear_info["attitude_deg"] if self.gear_info else 0.0

    @property
    def x_tail(self):
        return self.x_qc + self.l_t

    def chord_at(self, y):
        y = np.abs(np.asarray(y, float))
        return self.wing.c_root * (1 - (1 - self.wing.taper) * 2 * y / self.wing.b)

    def twist_at(self, y):
        """local incidence relative to the root [rad] (linear washout)"""
        return -math.radians(self.washout_deg) * 2 * np.abs(np.asarray(y, float)) / self.wing.b

    @property
    def S(self):
        return self.wing.S

    @property
    def b(self):
        return self.wing.b

    @property
    def AR(self):
        return self.wing.b ** 2 / self.wing.S


def fuselage_profile(nose, bay, L_f):
    """Fuselage outer shape: (x, width factor, height factor) stations, rounded-box
    sections (the same shape preliminary-design/visualize.py draws; P.fus_profile_*)."""
    x_be = nose + bay
    return ([(f * nose, kw, kh) for f, kw, kh in P.fus_profile_nose] + [(x_be, 1.0, 1.0)]
            + [(x_be + f * (L_f - x_be), kw, kh) for f, kw, kh in P.fus_profile_tail])


def superellipse_perimeter_area(w, h, n=None, n_t=181):
    """Perimeter and area of |2y/w|^n + |2z/h|^n = 1 (arrays w, h). n = 2 is the ellipse."""
    n = P.fus_section_exponent if n is None else n
    w, h = np.atleast_1d(np.asarray(w, float)), np.atleast_1d(np.asarray(h, float))
    t = np.linspace(0.0, math.pi / 2, n_t)
    y = np.cos(t) ** (2 / n)
    z = np.sin(t) ** (2 / n)
    dy, dz = np.diff(y), np.diff(z)
    a, b = w[:, None] / 2, h[:, None] / 2
    perim = 4 * np.sum(np.hypot(a * dy, b * dz), axis=1)
    area = w * h * math.gamma(1 + 1 / n) ** 2 / math.gamma(1 + 2 / n)
    return perim, area


def fuselage_wetted_area(L_nose, bay, L_f, w, h, n_x=241):
    """Outer (wetted) area of the profile: integral of the superellipse section perimeter
    along x, with the surface-slope correction ds = sqrt(1 + (dr_eq/dx)^2) dx."""
    st = fuselage_profile(L_nose, bay, L_f)
    xs = np.linspace(0.0, L_f, n_x)
    wx = np.interp(xs, [s[0] for s in st], [s[1] for s in st]) * w
    hx = np.interp(xs, [s[0] for s in st], [s[2] for s in st]) * h
    perim, _ = superellipse_perimeter_area(wx, hx)
    slope = np.gradient(perim / (2 * math.pi), xs)
    return float(np.trapezoid(perim * np.sqrt(1 + slope ** 2), xs))


def nacelle_x(c_eng, x_qc, nac_L):
    """Nacelle front/rear and prop-disc x (tractor nacelle straddling the local leading edge)."""
    x_le = x_qc - 0.25 * c_eng
    x_front = x_le - P.nacelle_fwd_frac * nac_L
    return dict(x_le=x_le, x_front=x_front, x_rear=x_front + nac_L, x_prop=x_front - P.prop_adapter_gap_m)


def nacelle_wetted_area(nac_d, nac_L, t_wing):
    """Body-of-revolution area of P.nacelle_profile minus the band buried in the wing over the
    part of the nacelle behind the leading edge (wing of thickness t_wing through the axis)."""
    xf = np.array([p[0] for p in P.nacelle_profile]) * nac_L
    rf = np.array([p[1] for p in P.nacelle_profile]) * nac_d / 2
    xs = np.linspace(0.0, nac_L, 121)
    r = np.interp(xs, xf, rf)
    ds = np.sqrt(1 + np.gradient(r, xs) ** 2)
    buried = np.where(xs >= P.nacelle_fwd_frac * nac_L,
                      (2 / math.pi) * np.arcsin(np.clip(t_wing / (2 * np.maximum(r, 1e-6)), 0, 1)), 0.0)
    return float(np.trapezoid(2 * math.pi * r * ds * (1 - buried), xs))


def wheel_sinkage(wheel, load_n):
    """Static sinkage in the turf from the Bekker model the rolling resistance uses
    (mission.grass_mu): for a rigid wheel  W = (3-n) b k sqrt(D) z^((2n+1)/2) / 3  and
    R = b k z^(n+1) / (n+1)  ->  mu = 3 sqrt(z/D) / ((n+1)(3-n))  ->  z = D (mu (n+1)(3-n)/3)^2."""
    from mission import grass_mu
    n = P.bekker_n
    mu = grass_mu(wheel, load_n)
    return wheel.d * (mu * (n + 1) * (3 - n) / 3) ** 2


def load_split(geom, x_cg, mu_main=0.0, mu_nose=0.0):
    """Fraction of the ground reaction on the MAIN wheels, from the gear geometry: statically
    (x_cg - x_nose) / wheelbase; with ground friction mu (braking on the mains) the decelerating
    force F = mu_m N_m + mu_n N_n acts h_cg below the CG and moves load forward:
        N_nose / W = (x_main - x_cg + mu_m h) / (wheelbase + (mu_m - mu_n) h)."""
    gi = geom.gear_info
    wb = gi["x_main"] - gi["x_nose"]
    h = geom.gear_h + geom.fus_h / 2                     # CG on the fuselage centreline
    nose = (gi["x_main"] - x_cg + mu_main * h) / max(wb + (mu_main - mu_nose) * h, 1e-6)
    return float(np.clip(1 - nose, 0.0, 1.0))


def cg_x(geom, which="nominal"):
    """CG station from the previous sizing iteration (gear_state). Before the first balance
    (or in screening): the CG exactly at the tip-back limit ahead of the main gear."""
    gs = geom.gear_state or {}
    key = {"nominal": "x_cg", "fwd": "x_cg_fwd", "aft": "x_cg_aft"}[which]
    if gs.get(key) is not None:
        return gs[key]
    gi = geom.gear_info
    return gi["x_main"] - (geom.gear_h + geom.fus_h / 2) * math.tan(
        math.radians(P.tipback_deg + gi["attitude_deg"]))


def ground_points(geom_like):
    """Non-wheel points that must clear the ground/grass: (name, x, z_body, extra clearance).
    z_body: fuselage centreline = 0, up positive."""
    g = geom_like
    pts = [("fuselage bottom", x, -kh * g["fus_h"] / 2, 0.0)
           for x, _, kh in fuselage_profile(g["L_nose"], g["bay_L"], g["fus_L"])]
    nx = g["nac_x"]
    for f, k in P.nacelle_profile:
        pts.append(("nacelle bottom", nx["x_front"] + f * g["nac_L"], g["z_axis"] - k * g["nac_d"] / 2, 0.0))
    pts.append(("prop tip", nx["x_prop"], g["z_axis"] - g["prop_D"] / 2, P.prop_ground_clearance_m))
    return pts


def point_heights(pts, fus_h, h_main, x_main, theta_deg):
    """Height of each point above the main-wheel contact plane, aircraft pitched theta (nose up)
    about the main contact; h_main = fuselage bottom above the main contact (body-normal)."""
    th = math.radians(theta_deg)
    return [((z + fus_h / 2 + h_main) * math.cos(th) - (x - x_main) * math.sin(th)) for _, x, z, _ in pts]


def gear_height_required(pts, fus_h, x_main, attitudes, floor):
    """Smallest static main-gear height (fuselage bottom to main contact) that keeps every point
    at least  floor + its extra clearance  above the main contact plane at every attitude."""
    req, bind = -math.inf, None
    for th_deg in attitudes:
        th = math.radians(th_deg)
        for name, x, z, extra in pts:
            h = (floor + extra + (x - x_main) * math.sin(th)) / math.cos(th) - (z + fus_h / 2)
            if h > req:
                req, bind = h, f"{name} at {th_deg:.1f} deg"
    return req, bind


def fuselage_volume_centroid(geom):
    """Volume (elliptic sections) and shell-area centroid x of the fuselage."""
    st = fuselage_profile(geom.L_nose, geom.bay_L, geom.fus_L)
    x = np.array([s[0] for s in st])
    kw = np.array([s[1] for s in st])
    kh = np.array([s[2] for s in st])
    xs = np.linspace(0, geom.fus_L, 200)
    w = np.interp(xs, x, kw) * geom.fus_w
    h = np.interp(xs, x, kh) * geom.fus_h
    area = math.pi / 4 * w * h
    perim = math.pi * (w + h) / 2
    vol = float(np.trapezoid(area, xs))
    x_c = float(np.trapezoid(perim * xs, xs) / np.trapezoid(perim, xs))
    return vol, x_c


def fuselage_bay(battery):
    """Internal width/height/length needed for the battery + avionics (+ the
    battery trim slide, P.battery_slide_m each way)."""
    c = P.internal_clearance_m
    comps = [k for k in components() if k.in_fuselage and k.dims_m[0] > 0]
    w_i = max([battery.dims_m[1]] + [k.dims_m[1] for k in comps]) + 2 * c
    h_i = battery.dims_m[2] + P.pi_stack_height_m + 2 * c
    vol = sum(k.qty * np.prod(k.dims_m) for k in comps) + np.prod(battery.dims_m)
    L = max(P.fuselage_packing_factor * vol / (w_i * h_i),
            battery.dims_m[0] + 2 * c + 2 * P.battery_slide_m, max(k.dims_m[0] for k in comps) + 2 * c)
    return w_i, h_i, L


def build(S, AR, lt_ratio, wing_secs, motor, prop, battery, sv_engine_out=0.0,
          washout_deg=0.0, sh_trim=0.0, x_qc=None, taper=None, dihedral_deg=0.0, gear=None):
    """wing_secs: aerodynamics.WingSections (root/tip airfoil). sv_engine_out: fin
    area the lateral requirements need (engine-out trim, roll-entry sideslip; 0 = not
    sized yet -> Raymer tail-volume value). sh_trim: stabilizer area from the scissor plot (0 = not sized yet ->
    Raymer value). x_qc: wing root quarter-chord station (None = bay centre)."""
    t_root, t_tip = wing_secs.root.t_c, wing_secs.tip.t_c
    wing = _surface(S, AR, P.wing_taper if taper is None else taper, 0.5 * (t_root + t_tip))
    wing.t_c = t_root                       # spar depth is set by the root section
    b = wing.b

    # spanwise strips + Schrenk lift distribution (average of planform and ellipse)
    y = (np.arange(N_STATIONS) + 0.5) * (b / 2) / N_STATIONS
    dy = (b / 2) / N_STATIONS
    chord = wing.c_root * (1 - (1 - wing.taper) * 2 * y / b)
    c_ell = 4 * S / (math.pi * b) * np.sqrt(1 - (2 * y / b) ** 2)
    schrenk = 0.5 * (chord + c_ell) / chord

    # tails (Raymer tail volume method; fin also engine-out)
    l_t = lt_ratio * wing.mac
    sh_vol = P.tail_cht * wing.mac * S / l_t
    if P.htail_sizing == "scissor" and sh_trim > 0:
        # scissor-plot area (tail stall is a requirement in controls.tail_and_elevator); optional
        # Raymer tail-volume floor for trade studies (P.htail_volume_floor)
        floor = sh_vol if P.htail_volume_floor else 0.05 * sh_vol   # (0.05: numerical guard only)
        S_h = max(sh_trim, floor)
    else:
        S_h = max(sh_vol, sh_trim)
    sv_vol = P.tail_cvt * b * S / l_t
    # fin = what the modelled lateral requirements need (engine-out trim, roll-entry sideslip); the Raymer
    # value is only the start before they are evaluated (sv_engine_out = 0), or a floor (P.vtail_volume_floor)
    S_v = max(sv_vol, sv_engine_out) if (P.vtail_volume_floor or sv_engine_out <= 0) else sv_engine_out
    from catalog import airfoil
    t_c_tail = airfoil(P.tail_airfoil).t_c
    htail = _surface(S_h, P.ar_htail, P.taper_htail, t_c_tail)
    vtail = _surface(S_v, P.ar_vtail, P.taper_vtail, t_c_tail)

    # fuselage: sized by contents
    w_i, h_i, bay = fuselage_bay(battery)
    t = P.fus_skin_t_m
    w_o, h_o = w_i + 2 * t, h_i + 2 * t
    d_eq = math.sqrt(w_o * h_o)
    L_nose = P.nose_length_ratio * d_eq
    x_min = 0.25 * wing.c_root + P.wing_le_min_behind_nose_m      # wing leading edge behind the nose tip
    clamped = False
    if x_qc is None:
        x_qc = L_nose + bay / 2
    elif x_qc < x_min:
        x_qc, clamped = x_min, True
    # the fuselage runs to the furthest tail trailing edge (stabilizer or fin root)
    L_f = max(x_qc + l_t + 0.75 * max(htail.c_root, vtail.c_root), L_nose + bay + P.tailcone_min_length_ratio * d_eq)
    s_wet_f = fuselage_wetted_area(L_nose, bay, L_f, w_o, h_o)      # integral of the CAD profile

    # nacelles + motor station (nacelle axis at the local wing mid-thickness, raised by the dihedral)
    nac_d = motor.od_m + 2 * P.nacelle_wall_gap_m
    nac_L = P.motor_length_to_od * motor.od_m + P.nacelle_extra_len_m
    y_eng = w_o / 2 + prop.D / 2 + P.prop_fuselage_clearance_m
    c_eng = wing.c_root * (1 - (1 - wing.taper) * min(2 * y_eng / b, 1.0))
    nac_S_wet = nacelle_wetted_area(nac_d, nac_L, wing.t_c * c_eng)
    z_axis = h_o / 2 + 0.5 * wing.t_c * c_eng + y_eng * math.tan(math.radians(dihedral_deg))
    nac_x = nacelle_x(c_eng, x_qc, nac_L)

    # ---- landing gear. gear = previous sizing iteration (weights.gear_state): main-strap sag and
    #      thickness, nose-leg diameter, CG/gear stations, ground attitude, mass. None = first pass.
    gs = gear or {}
    mw, nw = main_wheel(), nose_wheel()
    r_m, r_n = mw.d / 2, nw.d / 2
    x_nose = P.nose_gear_x_frac * L_nose
    att = gs.get("attitude_deg", 0.0)                      # static stance (sagged), nose up
    att_lof = max(gs.get("liftoff_deg", att), att)         # liftoff / rotation attitude
    x_main = gs.get("x_main")
    if x_main is None:                                     # first pass: tip-back from a CG at x_qc
        x_main = x_qc + (h_o / 2 + nw.d + P.nose_wheel_clearance_m) * math.tan(math.radians(P.tipback_deg))
    W = gs.get("W")
    if W is not None:                                      # wheel sinkage in the turf (Bekker)
        f_m = gs.get("f_main_static", 0.75)
        sink = max(wheel_sinkage(mw, W * f_m / 2), wheel_sinkage(nw, W * (1 - f_m)))
    else:
        sink = 0.0
    sag = gs.get("sag_m", 0.0)
    pts = ground_points(dict(fus_h=h_o, L_nose=L_nose, bay_L=bay, fus_L=L_f, nac_x=nac_x, nac_L=nac_L,
                             nac_d=nac_d, z_axis=z_axis, prop_D=prop.D))
    # turf: every non-wheel part above the grass top (soil = wheel bottom + sinkage), static and at liftoff
    h_grass, bind = gear_height_required(pts, h_o, x_main, (att, att_lof), sink + P.grass_height_m)
    # nose wheel (+ fork bridge) under the fuselage at the static attitude
    h_nose_req = nw.d + P.nose_wheel_clearance_m - (x_main - x_nose) * math.tan(math.radians(att))
    gear_h = max(h_grass, h_nose_req, r_m)
    if gear_h == h_nose_req:
        bind = "nose wheel under the fuselage"
    h_nose = gear_h + (x_main - x_nose) * math.tan(math.radians(att))   # nose strut sets the sagged stance
    # main strap: legs at main_leg_angle_deg from the vertical, from the fuselage-bottom corners; the
    # unloaded (as-built) axle is the static sag above its static position
    th = math.radians(P.main_leg_angle_deg)
    h_free = gear_h + sag
    main_leg = max(h_free - r_m, 1e-4) / math.cos(th)
    e_axle = mw.w / 2 + P.main_axle_hub_gap_m
    track = w_o + 2 * (main_leg * math.sin(th) + e_axle)               # wheel centres, unloaded
    # nose leg: axle to the top of the steering mount; printed fork tines + bridge above the tyre
    fw, ft = P.printed_fork_section_m
    tine = r_n + P.nose_fork_tire_gap_m
    nose_strut = h_nose - r_n + P.nose_mount_depth_m
    leg_exposed = max(h_nose - nw.d - P.nose_fork_tire_gap_m - ft, 0.0)
    d_leg = gs.get("nose_leg_d", 0.0)
    if P.nose_gear_type == "printed_petg":
        a_fork = 2 * ft * tine + (nw.w + 2 * (ft + P.nose_fork_side_gap_m)) * ft
        a_nose = d_leg * leg_exposed
    else:
        a_fork, a_nose = 0.0, d_leg * (h_nose - r_n)
    # stroke room: lowest non-wheel part above a hard runway, static attitude
    hp = point_heights(pts, h_o, gear_h, x_main, att)
    clear_hard = min(h - extra for h, (_, _, _, extra) in zip(hp, pts))
    gear_info = dict(x_main=x_main, x_nose=x_nose, attitude_deg=att, liftoff_deg=att_lof, sinkage_m=sink,
                     h_static=gear_h, h_free=h_free, sag_m=sag, h_nose=h_nose, leg_angle_deg=P.main_leg_angle_deg,
                     axle_offset=e_axle, h_req_grass=h_grass, h_req_nose=h_nose_req, binding=bind,
                     clear_hard_min=clear_hard, fork_tine=tine, nose_leg_exposed=leg_exposed,
                     A_main_legs=2 * main_leg * gs.get("strap_t", 0.0), A_nose_strut=a_nose, A_fork=a_fork,
                     points=pts, z_axis=z_axis, nac_x=nac_x)

    return Geometry(wing, htail, vtail, l_t, y, dy, chord, schrenk,
                    w_o, h_o, d_eq, L_f, s_wet_f, bay,
                    nac_d, nac_L, nac_S_wet, y_eng, prop.D,
                    gear_h, track, main_leg, nose_strut, gear_h + h_o,
                    sv_vol, sv_engine_out, sh_vol, sh_trim, washout_deg, t_tip,
                    x_qc, L_nose, mw, nw, wheel_brake(), clamped, dihedral_deg, gs or None, gear_info)
