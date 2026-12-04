"""
Lateral-directional dynamic stability (linear, small perturbations) and wing
dihedral sizing.

State [beta, p, r, phi] in stability axes, level flight (Etkin & Reid,
"Dynamics of Flight", ch. 4-6; Nelson, "Flight Stability and Automatic
Control", ch. 5):

    beta' = Yb/V beta + Yp/V p + (Yr/V - 1) r + g/V phi
    p'    = Lb beta + Lp p + Lr r          (product of inertia Ixz neglected)
    r'    = Nb beta + Np p + Nr r
    phi'  = p

Eigenvalues -> roll mode (fast real), spiral (slow real), Dutch roll (complex
pair). Requirements: MIL-F-8785C Level 1, Class I (small light aircraft):
    Dutch roll  zeta >= 0.08 and zeta*omega >= 0.15 rad/s   (Cat B and C)
    spiral      time to double amplitude >= 20 s (Cat B: loiter/cruise),
                >= 12 s (Cat C: approach) - a stable spiral passes
    roll mode   time constant <= 1.4 s (Cat B), <= 1.0 s (Cat C)
These are piloted full-size criteria; a small, autopilot-flown aircraft is
more forgiving on the spiral, so they are conservative here.

Derivatives (per rad, wing area / span reference):
  sideslip   CY_b, Cl_b, Cn_b from lateral.LateralModel (fin from NeuralFoil
             slope + sidewash, fuselage, wing height, dihedral - see
             lateral.body_derivatives)
  roll rate  Cl_p wing = -(4 / (S b^2)) int a c y^2 dy x (CL_a / a)  (strip
             theory with a lifting-line correction), fin 2 (z_v/b)^2 CY_b,v;
             Cn_p wing = -CL/8, fin -2 (l_v z_v / b^2) CY_b,v;
             CY_p fin = 2 (z_v/b) CY_b,v
  yaw rate   Cn_r fin = 2 (l_v/b)^2 CY_b,v, wing DATCOM 7.4.2.1
             (Cn_r/CL^2) CL^2 + (Cn_r/CD0) CD0_wing (wing_yaw_damping);
             Cl_r wing = CL/4, fin -2 (l_v z_v / b^2) CY_b,v;
             CY_r fin = -2 (l_v/b) CY_b,v
  (CY_b,v = fin side-force slope WITHOUT sidewash for the rate terms)
Inertia: from the balance's component stations (x) and each item's spanwise and
vertical spread (item_spreads: wing shell chord-weighted over the span at the wing
height, spar as a bar, motors at the motor station on the thrust line, wheels at
the axles, fin over its height, ...) about the CG (z_cg from the same items); Ixz
neglected.
"""
import math

import numpy as np

from atmosphere import G0
from parameters import P


# ------------------------------------------------------------------ inertia
def _bar(p0, p1):
    """mean square of a coordinate along a uniform bar from p0 to p1"""
    return (p0 * p0 + p0 * p1 + p1 * p1) / 3


def item_spreads(geom, items, aileron=None):
    """Per balance item: (z centroid, mean y^2, mean z^2, own x-variance) about the
    fuselage centreline, from where each item physically is:
      wing items       chord-weighted over the span at the wing height (+ dihedral rise)
      spar             uniform bar over spar_span_frac x span
      motors/props/ESCs/nacelles  at the motor station, on the thrust line (wing mid-thickness)
      power wiring     bar from the centreline to the motor station
      aileron/flap servos at mid-span of their surfaces
      main gear        wheels (catalog mass) at the axles + strap as a bar from the
                       fuselage bottom corner to the axle; brakes at the axles
      nose gear        wheel at the axle + leg as a bar below the fuselage
      horizontal tail  over its span on the tail-cone axis; fin over its height
                       (trapezoid, area-weighted) from the fin root up
      fuselage shell   thin elliptic shell (mean y^2 = (w/2)^2/2), spread along x by the
                       shell perimeter (geometry.fuselage_profile)
      everything else  bay contents: solid elliptic section (mean y^2 = (w/2)^2/4)"""
    import lateral
    from geometry import fuselage_profile
    g = geom
    semi = g.b / 2
    y = np.linspace(0, semi, 60)
    c = g.chord_at(y)
    z_w = lateral.wing_height_above_centreline(g)
    tg = math.tan(math.radians(g.dihedral_deg))
    cw = np.trapezoid(c, y)
    wing = (z_w + float(np.trapezoid(c * y, y) / cw) * tg, float(np.trapezoid(c * y ** 2, y) / cw),
            float(np.trapezoid(c * (z_w + y * tg) ** 2, y) / cw), 0.0)
    L_sp = P.spar_span_frac * g.b
    spar = (z_w + L_sp / 4 * tg, L_sp ** 2 / 12, z_w ** 2 + z_w * L_sp / 2 * tg + (L_sp / 2 * tg) ** 2 / 3, 0.0)
    eng = (z_w, g.y_eng ** 2, z_w ** 2, 0.0)
    if aileron is not None:
        y_ail = 0.5 * (aileron["y1"] + aileron["y2"])
        y_flap = 0.5 * (g.fus_w / 2 + aileron["y1"] - P.flap_aileron_gap_eta * semi)
    else:
        y_ail = P.aileron_servo_eta_default * semi
        y_flap = 0.5 * (g.fus_w / 2 + y_ail)
    srv = lambda yy: (z_w, yy ** 2, z_w ** 2, 0.0)
    # gear: axle heights below the centreline
    zf = -g.fus_h / 2
    z_ax_m = zf - (g.gear_h - g.main_wheel.d / 2)
    z_ax_n = zf - (g.gear_h - g.nose_wheel.d / 2)
    yt = g.track / 2

    def gear(m_item, m_wheels, y0, y1, z_ax):
        f = min(1.0, m_wheels / max(m_item, 1e-9))
        return (f * z_ax + (1 - f) * 0.5 * (zf + z_ax), f * y1 ** 2 + (1 - f) * _bar(y0, y1),
                f * z_ax ** 2 + (1 - f) * _bar(zf, z_ax), 0.0)
    k_g = 1 + P.weight_growth_allowance                    # items carry the growth allowance pro rata
    # fin: trapezoid from the root (tail-cone top) up, area-weighted
    zr = lateral.fin_root_height(g)
    zz = np.linspace(0, g.vtail.b, 40)
    cz = 1 - (1 - P.taper_vtail) * zz / g.vtail.b
    fin = (zr + float(np.trapezoid(cz * zz, zz) / np.trapezoid(cz, zz)), 0.0,
           float(np.trapezoid(cz * (zr + zz) ** 2, zz) / np.trapezoid(cz, zz)), 0.0)
    hb = g.htail.b / 2
    ht = (0.0, hb ** 2 / 3, 0.0, 0.0)
    # fuselage shell spread along x (perimeter-weighted)
    st = fuselage_profile(g.L_nose, g.bay_L, g.fus_L)
    xs = np.linspace(0, g.fus_L, 200)
    per = np.interp(xs, [t[0] for t in st], [t[1] + t[2] for t in st])
    xm = float(np.trapezoid(per * xs, xs) / np.trapezoid(per, xs))
    shell = (0.0, (g.fus_w / 2) ** 2 / 2, (g.fus_h / 2) ** 2 / 2,
             float(np.trapezoid(per * (xs - xm) ** 2, xs) / np.trapezoid(per, xs)))
    bay = (0.0, (g.fus_w / 2) ** 2 / 4, (g.fus_h / 2) ** 2 / 4, 0.0)
    table = {"wing shell": wing, "wing spar": spar, "power wiring": (z_w, g.y_eng ** 2 / 3, z_w ** 2, 0.0),
             "nacelles + mounts": eng, "motors": eng, "props + spinners": eng, "ESCs": eng,
             "wheel brakes": (z_ax_m, yt ** 2, z_ax_m ** 2, 0.0), "horizontal tail": ht, "fin": fin,
             "aileron servos": srv(y_ail), "flap servos": srv(y_flap), "fuselage shell": shell}
    out = []
    for it in items:
        nm = it["name"]
        if nm == "main gear + wheels":
            sp = gear(it["m"], 2 * g.main_wheel.mass_kg * k_g, g.fus_w / 2, yt, z_ax_m)
        elif nm == "nose gear + wheel":
            sp = gear(it["m"], g.nose_wheel.mass_kg * k_g, 0.0, 0.0, z_ax_n)
        elif "wing half" in nm:
            sp = wing
        elif "tail half" in nm:
            sp = ht
        else:
            sp = table.get(nm, bay)
        out.append(sp)
    return out


def inertia(geom, items, x_cg, aileron=None, axes="xz"):
    """Ixx, Izz [kg m^2] (axes 'xz') or Iyy (axes 'y') about the CG from the balance
    items (weights.component_stations) and item_spreads:
        Ixx = sum m (y^2 + (z - z_cg)^2),  Izz = sum m ((x - x_cg)^2 + y^2 + var_x),
        Iyy = sum m ((x - x_cg)^2 + var_x + (z - z_cg)^2)
    (mean squares about the centreline shifted to the CG height by the parallel-axis
    theorem; Ixz neglected)."""
    sp = item_spreads(geom, items, aileron)
    m = sum(it["m"] for it in items)
    z_cg = sum(it["m"] * s[0] for it, s in zip(items, sp)) / m
    zz = [s[2] - 2 * z_cg * s[0] + z_cg ** 2 for s in sp]            # mean (z - z_cg)^2
    xx = [(it["x"] - x_cg) ** 2 + s[3] for it, s in zip(items, sp)]
    if axes == "y":
        return sum(it["m"] * (a + b) for it, a, b in zip(items, xx, zz))
    Ixx = sum(it["m"] * (s[1] + b) for it, s, b in zip(items, sp, zz))
    Izz = sum(it["m"] * (a + s[1]) for it, s, a in zip(items, sp, xx))
    return Ixx, Izz


# ------------------------------------------------------------------ derivatives + modes
def wing_yaw_damping(geom, aero, CL, V, config="clean"):
    """Wing yaw damping in the DATCOM 7.4.2.1 form (USAF Stability and Control DATCOM,
    sec. 7.4.2.1; also Roskam, Airplane Design Part VI, eq. 10.83):
        Cn_r,w = (Cn_r/CL^2) CL^2 + (Cn_r/CD0) CD0,w
    with the WING's own profile drag CD0,w (strip sum of the section polars at this
    condition, aero.drag 'wing_profile') - not the aircraft CD, whose fuselage, gear,
    tail and nacelle drag act on or near the centreline and give no yaw damping.
    Both parameters by strip theory on the actual planform (local dynamic pressure
    q (1 + r y / V)^2 under a yaw rate r; the unswept, x_bar ~ 0 case of DATCOM
    Figs. 7.4.2.1-8/-9, whose charts are not reproduced here):
        Cn_r/CD0  = -(8 / (S b^2)) int_0^{b/2} c y^2 dy        (-1/3 rectangular)
        Cn_r/CL^2 = -(8 / (S b^2)) (CDi/CL^2) int_0^{b/2} c (cl/CL) y^2 dy
    the second with the lifting-line span loading cl(y) and the induced drag of each
    strip cl(y) alpha_i, alpha_i = CDi/CL (uniform downwash; CL^2/(4 pi A e) for an
    elliptic wing - the classical -CD_i/4)."""
    S, b = geom.S, geom.b
    _, parts = aero.drag(CL, V, config=config)
    w = aero._cfg(config)
    cl_loc = CL * w.la + w.lb
    k = -8.0 / (S * b ** 2)
    I_c = float(np.sum(geom.chord * geom.y ** 2)) * geom.dy
    I_cl = float(np.sum(geom.chord * cl_loc * geom.y ** 2)) * geom.dy
    CD0w, CDi = float(parts["wing_profile"]), float(parts["induced"])
    cnr_cd0 = k * I_c
    cnr_cl2 = k * (CDi / CL ** 2) * I_cl / CL if CL > 1e-6 else 0.0
    return dict(Cnr_wing=cnr_cl2 * CL ** 2 + cnr_cd0 * CD0w, Cnr_CL2=cnr_cl2, Cnr_CD0=cnr_cd0,
                CD0_wing=CD0w, CDi=CDi)


def lateral_derivatives(lm, geom, aero, CL, CD, dihedral_deg, Cnr_wing=None):
    """Nondimensional stability derivatives at one flight condition (lm: lateral.LateralModel).
    Cnr_wing: wing yaw damping (wing_yaw_damping); None = the clean-wing value at lm.V."""
    S, b = geom.S, geom.b
    if Cnr_wing is None:
        Cnr_wing = wing_yaw_damping(geom, aero, CL, lm.V)["Cnr_wing"]
    a_w = aero.CL_alpha
    Fv = lm.Fb / lm.sig                                   # fin CY per rad of fin angle (no sidewash)
    lv, zv = lm.lv_b, lm.zv_b
    y = np.linspace(0, b / 2, 60)
    a0 = float(np.mean(aero.a0_c))
    clp_strip = -4 * a0 * float(np.trapezoid(geom.chord_at(y) * y ** 2, y)) / (S * b ** 2)
    return dict(
        CYb=lm.cy_beta, Clb=lm.cl_beta, Cnb=lm.cn_beta, Clb_dihedral=lm.bd["cl_beta_dihedral"],
        CYp=2 * zv * Fv, Clp=clp_strip * (a_w / a0) + 2 * zv ** 2 * Fv, Cnp=-CL / 8 - 2 * lv * zv * Fv,
        CYr=-2 * lv * Fv, Clr=CL / 4 - 2 * lv * zv * Fv, Cnr=2 * lv ** 2 * Fv + Cnr_wing,
        Cnr_wing=Cnr_wing)


def state_matrix(der, m, Ixx, Izz, rho, V, S, b):
    """A of x' = A x, x = [beta, p, r, phi] (module docstring)."""
    q = 0.5 * rho * V ** 2
    Yb, Yp, Yr = q * S * der["CYb"] / m, q * S * b * der["CYp"] / (2 * m * V), q * S * b * der["CYr"] / (2 * m * V)
    Lb, Lp, Lr = q * S * b * der["Clb"] / Ixx, q * S * b ** 2 * der["Clp"] / (2 * V * Ixx), q * S * b ** 2 * der["Clr"] / (2 * V * Ixx)
    Nb, Np, Nr = q * S * b * der["Cnb"] / Izz, q * S * b ** 2 * der["Cnp"] / (2 * V * Izz), q * S * b ** 2 * der["Cnr"] / (2 * V * Izz)
    return np.array([[Yb / V, Yp / V, Yr / V - 1, G0 / V],
                     [Lb, Lp, Lr, 0.0],
                     [Nb, Np, Nr, 0.0],
                     [0.0, 1.0, 0.0, 0.0]])


def roll_entry(der, m, Ixx, Izz, rho, V, S, b, cat, dutch_period=math.inf):
    """Sideslip excursion in a rudder-pedals-free roll entry with a step aileron input
    (Cl_da, Cn_da = adverse yaw), MIL-F-8785C 3.3.2.4: the sideslip increment within
    2 s or half a Dutch-roll period (whichever is greater), divided by k = (bank
    reached in the 3.3.4 roll-performance time) / (required bank), must not exceed
    roll_entry_beta_max_deg (Level 1, Cat B and C). The step is the one that just
    meets the roll requirement (k ~ 1, from the linear response to full aileron), and
    the response is integrated (RK4) with the bank term g/V sin(phi) kept nonlinear -
    the linear g/V phi would overstate the bank-induced slip at the large bank angles
    a 60-deg roll entry reaches. Returns dict(dbeta_deg, k, u, ratio, margin = 1 - ratio)."""
    q = 0.5 * rho * V ** 2
    A = state_matrix(der, m, Ixx, Izz, rho, V, S, b)
    B = np.array([0.0, q * S * b * der["Cl_da"] / Ixx, q * S * b * der["Cn_da"] / Izz, 0.0])
    phi_req, t_req = P.roll_perf_B if cat == "B" else P.roll_perf_C
    t_win = max(P.roll_entry_window_s, 0.5 * dutch_period if math.isfinite(dutch_period) else 0.0)
    t_end = max(t_win, t_req)
    fail = dict(dbeta_deg=math.inf, k=0.0, u=1.0, ratio=10.0, margin=-9.0, window_s=t_win)
    # linear response to full aileron (modal closed form) -> k of full aileron
    lam, Vm = np.linalg.eig(A)
    if np.max(lam.real) * t_end > 20:
        return fail
    c = np.linalg.solve(Vm, B.astype(complex))
    lam_s = np.where(np.abs(lam) < 1e-9, 1.0, lam)
    g = np.where(np.abs(lam) < 1e-9, t_req, (np.exp(lam * t_req) - 1) / lam_s)
    k_full = float(np.real(Vm[3] @ (c * g))) / math.radians(phi_req)
    if k_full <= 1e-9:
        return fail
    u = min(1.0, 1.0 / k_full)                              # the step that just meets the roll requirement
    # RK4 with the bank term g/V sin(phi) (plain floats: ~200 steps, dt << roll-mode time constant)
    a = [[float(A[i, j]) for j in range(4)] for i in range(4)]
    gV = a[0][3]
    a[0][3] = 0.0
    bu = [float(B[i]) * u for i in range(4)]

    def f(x):
        return [a[i][0] * x[0] + a[i][1] * x[1] + a[i][2] * x[2] + bu[i] + (gV * math.sin(x[3]) if i == 0 else 0.0)
                for i in range(4)]
    n = 200
    dt = t_end / n
    x = [0.0, 0.0, 0.0, 0.0]
    dbeta, phi_at, t = 0.0, None, 0.0
    for _ in range(n):
        k1 = f(x)
        k2 = f([x[i] + 0.5 * dt * k1[i] for i in range(4)])
        k3 = f([x[i] + 0.5 * dt * k2[i] for i in range(4)])
        k4 = f([x[i] + dt * k3[i] for i in range(4)])
        x_new = [x[i] + dt / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(4)]
        if not all(math.isfinite(v) for v in x_new) or abs(x_new[0]) > 10:
            return fail
        if phi_at is None and t + dt >= t_req - 1e-12:
            w = (t_req - t) / dt
            phi_at = x[3] + w * (x_new[3] - x[3])
        x, t = x_new, t + dt
        if t <= t_win + 1e-12:
            dbeta = max(dbeta, abs(x[0]))
    k = (phi_at if phi_at is not None else x[3]) / math.radians(phi_req)
    dbeta = math.degrees(dbeta)
    ratio = min(dbeta / (P.roll_entry_beta_max_deg * max(k, 1e-9)), 10.0)
    return dict(dbeta_deg=dbeta, k=k, u=u, ratio=ratio, margin=1 - ratio, window_s=t_win)


def modes(der, m, Ixx, Izz, rho, V, S, b):
    A = state_matrix(der, m, Ixx, Izz, rho, V, S, b)
    ev = np.linalg.eigvals(A)
    cplx = [e for e in ev if abs(e.imag) > 1e-6]
    real = sorted([e.real for e in ev if abs(e.imag) <= 1e-6])
    out: dict = dict(eigenvalues=[complex(e) for e in ev])
    if cplx:
        e = max(cplx, key=lambda z: z.imag)
        wn = abs(e)
        out.update(dutch_roll_omega=wn, dutch_roll_zeta=-e.real / wn, dutch_roll_zeta_omega=-e.real,
                   dutch_roll_period=2 * math.pi / abs(e.imag))
    else:                                                     # overdamped / split Dutch roll
        out.update(dutch_roll_omega=0.0, dutch_roll_zeta=1.0, dutch_roll_zeta_omega=1.0, dutch_roll_period=math.inf)
        real = sorted(e.real for e in ev)
    lam_roll = min(real) if real else -10.0                  # most negative real root = roll mode
    lam_spiral = max(real) if real else 0.0                   # slowest real root = spiral
    out["roll_tau"] = -1 / lam_roll if lam_roll < 0 else math.inf
    out["spiral_lambda"] = lam_spiral
    out["spiral_t2"] = (math.log(2) / lam_spiral) if lam_spiral > 1e-9 else math.inf   # time to double (unstable)
    out["spiral_stable"] = lam_spiral <= 1e-9
    return out


def conditions(geom, aero, perf):
    """(name, V, CL, CD, category, wing configuration) for loiter (Cat B, clean) and
    approach (Cat C, landing flaps if any)."""
    lo, ap = perf["loiter"], perf["approach"]
    cfg_l = "landing" if aero.flaps is not None else "clean"
    return (("loiter", lo["V"], lo["CL"], lo["CD"], "B", "clean"),
            ("approach", ap["V"], ap["CL"], ap["CD"], "C", cfg_l))


def _base(geom, aero, perf, atm, m, items, x_cg, rudder_cf, aileron):
    """Derivatives at zero dihedral for each condition + Cl_beta per degree of dihedral."""
    import lateral
    Ixx, Izz = inertia(geom, items, x_cg, aileron)
    out = []
    for name, V, CL, CD, cat, cfg in conditions(geom, aero, perf):
        lm = lateral.LateralModel(geom, atm, V, CL, rudder_cf, aileron, e=aero.e, dihedral_deg=0.0)
        yd = wing_yaw_damping(geom, aero, CL, V, cfg)
        der = lateral_derivatives(lm, geom, aero, CL, CD, 0.0, yd["Cnr_wing"])
        der.update(Cnr_CL2=yd["Cnr_CL2"], Cnr_CD0=yd["Cnr_CD0"], CD0_wing=yd["CD0_wing"],
                   Cl_da=lm.cl_a, Cn_da=lm.cn_a)
        k = lateral.body_derivatives(geom, 1.0)["cl_beta_dihedral"]          # per degree (linear)
        out.append((name, V, cat, der, k))
    return Ixx, Izz, out


def _modes_at(base, m, atm, geom, dihedral_deg, with_roll_entry=True):
    """Lateral modes at each condition for a given dihedral. with_roll_entry=False skips
    the roll-entry time simulation (the dihedral search needs only the spiral margin)."""
    Ixx, Izz, conds = base
    res = {}
    for name, V, cat, der0, k in conds:
        der = dict(der0, Clb=der0["Clb"] + k * dihedral_deg, Clb_dihedral=k * dihedral_deg)
        md: dict = modes(der, m, Ixx, Izz, atm.rho, V, geom.S, geom.b)
        t2_req = P.spiral_t2_min_B_s if cat == "B" else P.spiral_t2_min_C_s
        tau_max = P.roll_tau_max_B_s if cat == "B" else P.roll_tau_max_C_s
        md.update(V=V, category=cat, derivatives=der,
                  margin_dutch=min(md["dutch_roll_zeta"] / P.dutch_roll_zeta_min,
                                   md["dutch_roll_zeta_omega"] / P.dutch_roll_zeta_omega_min) - 1,
                  margin_spiral=(1.0 if md["spiral_stable"] else min(md["spiral_t2"] / t2_req - 1, 1.0)),
                  margin_roll=tau_max / max(md["roll_tau"], 1e-6) - 1)
        if with_roll_entry and der.get("Cl_da", 0.0) > 0:
            re_ = roll_entry(der, m, Ixx, Izz, atm.rho, V, geom.S, geom.b, cat, md["dutch_roll_period"])
            md.update(roll_entry_dbeta_deg=re_["dbeta_deg"], roll_entry_k=re_["k"], roll_entry_aileron=re_["u"],
                      margin_roll_entry=re_["margin"])
        elif with_roll_entry:
            md.update(margin_roll_entry=0.0)
        res[name] = md
    return dict(Ixx=Ixx, Izz=Izz, dihedral_deg=dihedral_deg, cases=res)


def evaluate_modes(geom, aero, perf, atm, m, items, x_cg, rudder_cf, aileron, dihedral_deg):
    return _modes_at(_base(geom, aero, perf, atm, m, items, x_cg, rudder_cf, aileron), m, atm, geom, dihedral_deg)


def size_dihedral(geom, aero, perf, atm, m, items, x_cg, rudder_cf, aileron):
    """Smallest dihedral (0..dihedral_max_deg) whose spiral meets its time-to-double
    requirement at every condition (dihedral costs a little lift and Dutch-roll
    damping, so no more than needed). Returns (dihedral_deg, modes result)."""
    base = _base(geom, aero, perf, atm, m, items, x_cg, rudder_cf, aileron)

    def worst(g, full=False):
        r = _modes_at(base, m, atm, geom, g, with_roll_entry=full)
        return min(c["margin_spiral"] for c in r["cases"].values()), r
    if worst(0.0)[0] >= 0:
        return 0.0, worst(0.0, True)[1]
    gmax = P.dihedral_max_deg
    if worst(gmax)[0] < 0:
        return gmax, worst(gmax, True)[1]
    lo, hi = 0.0, gmax
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if worst(mid)[0] < 0 else (lo, mid)
    return hi, worst(hi, True)[1]


# ------------------------------------------------------------------ fin lower bound
def fin_min_roll_entry(geom, aero, perf, atm, m, items, x_cg, rudder_cf, aileron, dihedral_deg):
    """Smallest fin area whose roll-entry sideslip excursion (roll_entry, MIL-F-8785C
    3.3.2.4) is met at every condition, at the current dihedral and inertia. This is
    the requirement that bounds the fin from below when engine-out does not (a
    smaller fin: less weathercock stiffness against the aileron adverse yaw; at
    Cn_beta < 0 the sideslip diverges). Bisection on log S_v. Returns (S_v, margin at
    the current fin)."""
    import lateral
    if aileron is None:
        return 0.0, 0.0
    Ixx, Izz = inertia(geom, items, x_cg, aileron)

    def margin(Sv):
        w = 1.0
        for name, V, CL, CD, cat, cfg in conditions(geom, aero, perf):
            lm = lateral.LateralModel(geom, atm, V, CL, rudder_cf, aileron, S_v=Sv, e=aero.e,
                                      dihedral_deg=dihedral_deg)
            yd = wing_yaw_damping(geom, aero, CL, V, cfg)
            der = lateral_derivatives(lm, geom, aero, CL, CD, dihedral_deg, yd["Cnr_wing"])
            der.update(Cl_da=lm.cl_a, Cn_da=lm.cn_a)
            md = modes(der, m, Ixx, Izz, atm.rho, V, geom.S, geom.b)
            w = min(w, roll_entry(der, m, Ixx, Izz, atm.rho, V, geom.S, geom.b, cat, md["dutch_roll_period"])["margin"])
        return w
    S0 = geom.vtail.S
    m0 = margin(S0)
    # bracket around the current fin (the sizing loop moves it a little each iteration), then bisect
    lo, hi, f_lo, f_hi = S0, S0, m0, m0
    for _ in range(24):
        if f_lo < 0 <= f_hi:
            break
        if f_hi < 0:
            lo, f_lo = hi, f_hi
            hi *= 1.1
            f_hi = margin(hi)
        else:
            hi, f_hi = lo, f_lo
            lo /= 1.1
            f_lo = margin(lo)
            if lo < S0 / 50:                                  # nothing bounds the fin here
                return lo, m0
    else:
        return hi, m0
    for _ in range(7):                                        # 10 % -> < 0.1 %
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if margin(mid) < 0 else (lo, mid)
    return hi, m0


# ------------------------------------------------------------------ longitudinal
def longitudinal_modes(geom, aero, perf, tail, items, m, atm):
    """Short period (Nelson ch. 4 short-period approximation) and phugoid
    (Lanchester approximation) at loiter, at the forward and aft CG limits.

    CL_a  = a_w + eta a_t (S_h/S)(1 - de/da);  Cm_a = -CL_a (h_n - h)
    Cm_q  = -2 eta a_t V_H (l_t/c);  Cm_adot = Cm_q de/da
    w_sp^2 = Z_a M_q / V - M_a;  2 zeta w_sp = -(M_q + M_adot + Z_a / V)
    phugoid: w_p = sqrt(2) g / V, zeta_p = (CD/CL) / sqrt(2)"""
    S, c = geom.S, geom.wing.mac
    lo = perf["loiter"]
    V, CL, CD = lo["V"], lo["CL"], lo["CD"]
    q = 0.5 * atm.rho * V ** 2
    eta, a_t, V_H, deda = P.tail_efficiency, tail["a_tail"], tail["V_H"], tail["deps_dalpha"]
    lt_c = geom.l_t / c
    CLa = aero.CL_alpha + eta * a_t * (geom.htail.S / S) * (1 - deda)
    Cmq = -2 * eta * a_t * V_H * lt_c
    Cmad = Cmq * deda
    out = dict(V=V, CL_alpha=CLa, Cm_q=Cmq, Cm_alphadot=Cmad, cases={})
    for name, h, x_cg in (("forward CG", tail["h_cg_fwd"], tail["x_cg_fwd"]), ("aft CG", tail["h_cg_aft"], tail["x_cg_aft"])):
        Iyy = inertia(geom, items, x_cg, axes="y")
        Cma = -CLa * (tail["h_n"] - h)
        Za = -q * S * (CLa + CD) / m
        Ma = q * S * c * Cma / Iyy
        Mq = q * S * c ** 2 * Cmq / (2 * V * Iyy)
        Mad = q * S * c ** 2 * Cmad / (2 * V * Iyy)
        w2 = Za * Mq / V - Ma
        if w2 > 0:
            w = math.sqrt(w2)
            z = -(Mq + Mad + Za / V) / (2 * w)
        else:                                            # aperiodic / divergent
            w, z = 0.0, (10.0 if Ma < 0 else -1.0)
        out["cases"][name] = dict(static_margin=tail["h_n"] - h, Cm_alpha=Cma, Iyy=Iyy, short_period_omega=w,
                                  short_period_zeta=z,
                                  margin=min(z / P.short_period_zeta_min, P.short_period_zeta_max / max(z, 1e-6)) - 1)
    zp = (CD / CL) / math.sqrt(2)
    out.update(phugoid_omega=math.sqrt(2) * G0 / V, phugoid_period=2 * math.pi * V / (math.sqrt(2) * G0),
               phugoid_zeta=zp, margin_phugoid=zp / P.phugoid_zeta_min - 1)
    return out
