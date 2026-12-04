"""
Coupled lateral-directional trim (Raymer Ch.16 "lateral-directional trim").

Side force, rolling moment and yawing moment are balanced TOGETHER, with
sideslip beta, bank phi, aileron and rudder as the unknowns - the way the
aircraft actually holds an engine failure or a crosswind - instead of sizing
each surface on its own.

  Engine-out  : V_mc = 1.2 V_s, live motor at the engine-out throttle, dead prop
                stopped (Raymer stopped-prop drag), live-prop slipstream adds
                lift on its wing (actuator disk). Zero-sideslip bank toward the
                live engine, at most 5 deg (14 CFR 23.149); beyond that 5 deg
                with sideslip (t_eo: engine_out_throttle, OEI gradient).
                Sizes the fin (optionally with the roll-entry sideslip excursion,
                P.roll_entry_sizing / dynamics.fin_min_roll_entry; the Raymer tail-volume floor is
                only a switch, P.vtail_volume_floor) and checks the aileron left over.
  Crosswind   : steady sideslip into a 90-deg crosswind, the site wind (log
                profile) never below 0.2 V_SO (14 CFR 23.233): at the decrab
                height at approach speed and at touchdown (wing height, touchdown
                speed). Checks rudder and aileron.
  Wind        : loiter airspeed > peak wind at the loiter altitude (penetration).

Derivatives (per radian, wing area / span reference):
  fin      : side force from NeuralFoil on the fin section at its actual
             angle (sidewash-corrected sideslip) and rudder deflection
             (symmetric section, table over alpha x deflection); 3-D by the
             fin's effective-aspect-ratio lift slope (Raymer Ch.16);
             sidewash (1 + dsigma/dbeta) eta_v = 0.724 + 3.06 (S_v/S)/(1+cos L)
             + 0.4 z_w/d + 0.009 AR (DATCOM / Raymer eq. 16.48)
  fuselage : Cn_beta = -1.3 Vol/(S b) (D/W) (Raymer eq. 16.47);
             CY_beta = -2 K_i S_0/S (DATCOM)
  wing     : Cl_beta of the wing height on the fuselage (DATCOM 5.2.2.1):
             1.2 sqrt(AR) (z_w/b)(2 D/b), plus geometric dihedral (sized in
             dynamics.size_dihedral for spiral stability)
  ailerons : Cl from the strip theory used to size them (controls.py);
             adverse yaw from the induced drag, Cn = -(CL / (pi e AR)) Cl
Sign convention: body axes, beta > 0 = wind from the right, phi > 0 = right
wing down, rudder > 0 = trailing edge left (nose left), aileron u in
[-1, 1] of full throw, u > 0 rolls right. The dead engine is the RIGHT one.
"""
import math
from functools import lru_cache

import numpy as np

from aerodynamics import lift_slope_3d
from catalog import airfoil
from parameters import P
from propulsion import V_GRID

FIN_ALPHAS = np.arange(-16.0, 16.01, 1.0)
RE_STEP = 10000


# ------------------------------------------------------------------ fin section table
@lru_cache(maxsize=256)
def _fin_table(af_name, cf, re_key, d_max):
    """cl, cd and NeuralFoil confidence of the fin section over (rudder deflection,
    alpha). Symmetric section: cl(a, -d) = -cl(-a, d), cd(a, -d) = cd(-a, d), so
    only d >= 0 is run."""
    import aerosandbox as asb
    import neuralfoil as nf
    base = asb.Airfoil(af_name)
    ds = np.arange(0.0, d_max + 1e-9, 2.5)
    cl = np.zeros((len(ds), len(FIN_ALPHAS)))
    conf = np.zeros_like(cl)
    cd = np.zeros_like(cl)
    for i, d in enumerate(ds):
        af = base if d == 0 else base.add_control_surface(deflection=float(d), hinge_point_x=1 - cf)
        r = nf.get_aero_from_coordinates(af.coordinates, alpha=FIN_ALPHAS, Re=float(re_key), model_size="xlarge")
        cl[i] = np.ravel(r["CL"])
        cd[i] = np.ravel(r["CD"])
        conf[i] = np.ravel(r["analysis_confidence"])
    d_full = np.concatenate([-ds[:0:-1], ds])
    cl_full = np.vstack([-cl[:0:-1, ::-1], cl])
    conf_full = np.vstack([conf[:0:-1, ::-1], conf])
    cd_full = np.vstack([cd[:0:-1, ::-1], cd])
    return d_full, cl_full, conf_full, cd_full


class FinSection:
    """Fin section cl(alpha, rudder) at a Reynolds number (interpolated between
    Re buckets). Deflection here is the SECTION flap angle (+ = toward the
    pressure side for positive alpha). Lookups go through the 1-D profile over
    deflection at the requested alpha (bilinear overall, linear extrapolation
    beyond the table in deflection)."""

    def __init__(self, af_name, cf, re, d_max=None):
        d_max = P.rudder_max_deg if d_max is None else d_max
        lo = max(int(math.floor(re / RE_STEP) * RE_STEP), RE_STEP)
        w = (re - lo) / RE_STEP
        a, b = _fin_table(af_name, cf, lo, d_max), _fin_table(af_name, cf, lo + RE_STEP, d_max)
        self.d = a[0]
        self._cl = (1 - w) * a[1] + w * b[1]
        self._cf = (1 - w) * a[2] + w * b[2]
        self._cd = (1 - w) * a[3] + w * b[3]
        self.d_max = d_max
        self._prof = {}
        h = 2.5
        self.a_alpha = float(self.cl(1.0, 0) - self.cl(-1.0, 0)) / math.radians(2.0)
        self.a_delta = float(self.cl(0, h) - self.cl(0, -h)) / math.radians(2 * h)

    def _profile(self, alpha_deg):
        key = round(float(alpha_deg), 9)
        pr = self._prof.get(key)
        if pr is None:
            A = FIN_ALPHAS
            x = min(max(alpha_deg, A[0]), A[-1])
            i = min(int(np.searchsorted(A, x)) - 1, len(A) - 2)
            i = max(i, 0)
            t = (alpha_deg - A[i]) / (A[i + 1] - A[i])           # (extrapolates in alpha if outside)
            pr = ((1 - t) * self._cl[:, i] + t * self._cl[:, i + 1],
                  (1 - t) * self._cf[:, i] + t * self._cf[:, i + 1],
                  (1 - t) * self._cd[:, i] + t * self._cd[:, i + 1])
            if len(self._prof) > 4096:
                self._prof.clear()
            self._prof[key] = pr
        return pr

    @staticmethod
    def _lin(xq, x, y):
        xq = np.asarray(xq, float)
        v = np.interp(xq, x, y)
        lo, hi = xq < x[0], xq > x[-1]
        if np.any(lo):
            v = np.where(lo, y[0] + (xq - x[0]) * (y[1] - y[0]) / (x[1] - x[0]), v)
        if np.any(hi):
            v = np.where(hi, y[-1] + (xq - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2]), v)
        return v

    def cl(self, alpha_deg, d_deg):
        return float(self._lin(d_deg, self.d, self._profile(alpha_deg)[0]))

    def conf(self, alpha_deg, d_deg):
        return float(self._lin(d_deg, self.d, self._profile(alpha_deg)[1]))

    def cd(self, alpha_deg, d_deg):
        """section profile drag (interpolated inside the table only - no extrapolation)"""
        dq = min(max(float(d_deg), self.d[0]), self.d[-1])
        return float(np.interp(dq, self.d, self._profile(alpha_deg)[2]))

    TRUST_BAND = 0.05      # confidence half-width of the soft trust threshold

    def usable(self, alpha_deg, sign):
        """Trusted |deflection| in direction `sign` at alpha. Trust per step ramps
        0 -> 1 as NeuralFoil's confidence goes foil_conf_min -/+ TRUST_BAND and is
        ACCUMULATED along the throw (product), so a dip below the threshold discounts
        everything beyond it. Continuous in alpha and Re - a hard threshold made the
        usable throw jump (15 <-> 22 deg) when a confidence dip crossed 0.7.
        Deflections that unload a fin at high angle can be trusted even where the
        undeflected fin is not (the product starts at the first trusted step)."""
        dd = np.arange(0.0, self.d_max + 1e-9, 0.5)
        c = self._lin(sign * dd, self.d, self._profile(alpha_deg)[1])
        t = np.clip((c - P.foil_conf_min + self.TRUST_BAND) / (2 * self.TRUST_BAND), 0.0, 1.0)
        if not (t > 0).any():
            return 0.0
        i0 = int(np.argmax(t > 0.5)) if (t > 0.5).any() else int(np.argmax(t))
        T = np.cumprod(t[i0:])
        return float(dd[i0] + np.sum(0.5 * (T[1:] + T[:-1])) * 0.5)

    def deflection_for(self, alpha_deg, cl_target, f_span, sign):
        """Section deflection (direction sign) giving the fin cl_target with
        rudder span fraction f_span (may exceed d_max by linear extrapolation -
        flagged by the caller)."""
        prof = self._profile(alpha_deg)[0]
        cl0 = float(self._lin(0.0, self.d, prof))
        dd = np.linspace(0.0, 2 * self.d_max, 401)
        g = (cl0 + f_span * (self._lin(sign * dd, self.d, prof) - cl0) - cl_target) * sign
        if g[0] >= 0:
            return 0.0
        k = np.flatnonzero(g >= 0)
        if not len(k):
            return float(dd[-1])
        j = int(k[0])
        return float(dd[j - 1] + (0 - g[j - 1]) / (g[j] - g[j - 1]) * (dd[j] - dd[j - 1]))


# ------------------------------------------------------------------ heights
def wing_height_above_centreline(geom):
    """Height of the wing root chord line (mid-thickness) above the fuselage
    centreline: the high wing sits ON TOP of the fuselage (lower surface on the
    fuselage top, geometry.build), so fus_h/2 + t/2 of the root section - the
    same thrust-line height geometry.build uses for the gear."""
    return geom.fus_h / 2 + 0.5 * geom.wing.t_c * geom.wing.c_root


def fin_root_height(geom):
    """Height of the fin root above the fuselage centreline: the top of the tail
    cone at the fin quarter chord (geometry.fuselage_profile height factor there,
    the shape the CAD draws)."""
    from geometry import fuselage_profile
    st = fuselage_profile(geom.L_nose, geom.bay_L, geom.fus_L)
    kh = float(np.interp(geom.x_tail, [t[0] for t in st], [t[2] for t in st]))
    return 0.5 * kh * geom.fus_h


# ------------------------------------------------------------------ derivatives
def body_derivatives(geom, dihedral_deg=None):
    """Fuselage + wing-position + dihedral derivatives (per rad). Dihedral, strip
    theory for a straight tapered wing: Cl_b = -(a_w G / 6)(1 + 2 lam)/(1 + lam),
    a_w = 3-D lift slope (DATCOM/Raymer eq. 12.6 with a 2-D slope of 2 pi)."""
    from geometry import fuselage_volume_centroid
    S, b = geom.S, geom.b
    vol, _ = fuselage_volume_centroid(geom)
    cn_b_fus = -1.3 * vol / (S * b) * (geom.fus_h / geom.fus_w)
    S0 = math.pi / 4 * geom.fus_w * geom.fus_h
    cy_b_fus = -2 * P.fus_ki_sideforce * S0 / S
    # DATCOM 5.2.2.1 sign: z_w > 0 for the wing root BELOW the centreline -> high wing < 0
    z_w = -wing_height_above_centreline(geom)
    cl_b_height = 1.2 * math.sqrt(geom.AR) * (z_w / b) * (2 * geom.fus_d_eq / b)
    G = math.radians(geom.dihedral_deg if dihedral_deg is None else dihedral_deg)
    lam = geom.wing.taper
    cl_b_dih = -(lift_slope_3d(geom.AR, 2 * math.pi) * G / 6) * (1 + 2 * lam) / (1 + lam)
    return dict(cn_beta_fus=cn_b_fus, cy_beta_fus=cy_b_fus, cl_beta_wing=cl_b_height + cl_b_dih,
                cl_beta_height=cl_b_height, cl_beta_dihedral=cl_b_dih, fus_volume=vol)


def fin_geometry(geom, S_v=None):
    """Fin area, MAC, arm and height of its MAC above the CG (CG ~ on the
    fuselage centreline; fin root on the tail cone, fin_root_height)."""
    S_v = geom.vtail.S if S_v is None else S_v
    h = math.sqrt(P.ar_vtail * S_v)
    lam = P.taper_vtail
    c_root = 2 * S_v / (h * (1 + lam))
    mac = (2 / 3) * c_root * (1 + lam + lam ** 2) / (1 + lam)
    z_mac = fin_root_height(geom) + h * (1 + 2 * lam) / (3 * (1 + lam))
    return dict(S_v=S_v, h=h, mac=mac, l_v=geom.l_t, z_v=z_mac)


class LateralModel:
    """Linearized fin + body + aileron model at one flight condition, with the
    NeuralFoil fin table for the nonlinear rudder check."""

    def __init__(self, geom, atm, V, CL, rudder_cf, aileron=None, S_v=None, e=0.95, dihedral_deg=None):
        self.g, self.V, self.CL = geom, V, CL
        self.q = 0.5 * atm.rho * V ** 2
        fg = fin_geometry(geom, S_v)
        self.fg = fg
        re_v = atm.rho * V * max(fg["mac"], 0.02) / atm.mu
        taf = airfoil(P.tail_airfoil)
        a2 = float(taf.cl_alpha(re_v))
        self.k3d = lift_slope_3d(P.vtail_ar_eff_factor * P.ar_vtail, a2) / a2
        self.eta = P.tail_efficiency
        # (S_v/S clipped to the formula's range of application)
        # z_w: DATCOM sign (> 0 below the centreline), the wing's actual height (high wing on top)
        self.ksw = (0.724 + 3.06 * min(fg["S_v"] / geom.S, 0.3) / 2
                    + 0.4 * (-wing_height_above_centreline(geom)) / geom.fus_h
                    + 0.009 * geom.AR)
        self.sig = self.ksw / self.eta                        # fin angle per unit sideslip
        self.fin = FinSection(P.tail_airfoil, rudder_cf, re_v)
        self.f = P.rudder_span_frac
        self.cf = rudder_cf
        self.bd = body_derivatives(geom, dihedral_deg)
        Sv_S = fg["S_v"] / geom.S
        # linear fin side force  CY_fin = Fb beta + Fd delta_r   (beta, delta_r in rad)
        self.Fb = -Sv_S * self.eta * self.k3d * self.fin.a_alpha * self.sig
        self.Fd = Sv_S * self.eta * self.k3d * self.f * self.fin.a_delta
        self.lv_b, self.zv_b = fg["l_v"] / geom.b, fg["z_v"] / geom.b
        if aileron is not None:
            y = np.linspace(aileron["y1"], aileron["y2"], 40)
            int_cy = float(np.trapezoid(geom.chord_at(y) * y, y))
            self.cl_a = 2 * aileron["dcl"] * int_cy / (geom.S * geom.b)     # full-throw rolling moment
        else:
            self.cl_a = 0.0
        self.cn_a = -(CL / (math.pi * e * geom.AR)) * self.cl_a
        self.cn_beta = self.bd["cn_beta_fus"] - self.lv_b * self.Fb
        self.cy_beta = self.bd["cy_beta_fus"] + self.Fb
        self.cl_beta = self.bd["cl_beta_wing"] + self.zv_b * self.Fb

    def matrix(self):
        """rows: Y, l, n ; columns: beta, delta_r, u"""
        bd = self.bd
        return np.array([[bd["cy_beta_fus"] + self.Fb, self.Fd, 0.0],
                         [bd["cl_beta_wing"] + self.zv_b * self.Fb, self.zv_b * self.Fd, self.cl_a],
                         [bd["cn_beta_fus"] - self.lv_b * self.Fb, -self.lv_b * self.Fd, self.cn_a]])

    def check(self, beta, CY_fin, full=True):
        """Nonlinear rudder check at the trimmed fin angle: required fin CL vs.
        what the trusted rudder throw gives. Returns ratio (<= 1 ok), the rudder
        deflection [deg, + = TE left] and the fin angle."""
        alpha_true = math.degrees(self.sig * beta)
        alpha = max(-FIN_ALPHAS[-1] + 1, min(FIN_ALPHAS[-1] - 1, alpha_true))   # table range
        CLv_req = -CY_fin * self.g.S / (self.fg["S_v"] * self.eta)       # fin lift, + toward -y
        cl_req = CLv_req / self.k3d
        cl0 = self.fin.cl(alpha, 0.0)
        sign = 1.0 if cl_req >= cl0 else -1.0                             # section flap direction
        d_lim = self.fin.usable(alpha, sign)
        cl_av = cl0 + self.f * (self.fin.cl(alpha, sign * d_lim) - cl0)
        need, have = cl_req - cl0, cl_av - cl0
        ratio = need / have if abs(have) > 1e-9 else (0.0 if abs(need) < 1e-9 else 10.0)
        if alpha != alpha_true:
            ratio = max(ratio, 10.0)            # fin far outside the analysed range: not trimmable
        d_sec = self.fin.deflection_for(alpha, cl_req, self.f, sign) if full else float("nan")
        return dict(ratio=float(min(ratio, 10.0)), rudder_deg=float(-sign * d_sec), rudder_usable_deg=float(d_lim),
                    fin_alpha_deg=alpha_true, CL_fin=CLv_req)


def _solve(M, rhs):
    try:
        return np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(M, rhs, rcond=None)[0]


# ------------------------------------------------------------------ cases
def one_motor_thrust(pt, throttle):
    """Thrust vs V_GRID of the OPERATING motor alone at ESC duty `throttle` (the
    other motor stopped: only one motor's current sags the battery). Memoized on pt."""
    memo = pt.__dict__.setdefault("_one_motor_T", {})
    key = round(float(throttle), 6)
    if key not in memo:
        from propulsion import Powertrain
        p1 = Powertrain(pt.motor, pt.prop, pt.batt, pt.rho, pt.p_av_term * P.eta_bec, float(throttle))
        p1.n_m = 1
        memo[key] = p1.full_throttle()["T"]
    return memo[key]


def engine_out_throttle_default(pt):
    """Live-motor throttle when no OEI throttle is given: the cap (throttle_policy
    'min_cap', the cap applies in every mode) or full throttle."""
    return pt.cap if P.throttle_policy == "min_cap" else 1.0


def engine_out_moments(geom, pt, atm, V, CL, throttle=None):
    """Yaw and roll from one failed motor (the right one) at airspeed V, live motor
    at ESC duty `throttle` (None = engine_out_throttle_default)."""
    t = engine_out_throttle_default(pt) if throttle is None else throttle
    T_one = float(np.interp(V, V_GRID, one_motor_thrust(pt, t)))
    q = 0.5 * atm.rho * V ** 2
    A = math.pi * geom.prop_D ** 2 / 4
    D_dead = P.stopped_prop_dq_per_solidity * P.prop_solidity * A * q
    N = geom.y_eng * (T_one + D_dead)                                  # nose toward the dead engine
    # live-prop slipstream over the wing behind it (actuator disk; wing ~ prop dia/2 behind it)
    v_i = 0.5 * (-V + math.sqrt(V ** 2 + 2 * T_one / (atm.rho * A)))
    x_w = 0.55 * geom.nac_L + 0.01 + 0.25 * float(geom.chord_at(geom.y_eng))
    R = geom.prop_D / 2
    V_w = V + v_i * (1 + x_w / math.sqrt(x_w ** 2 + R ** 2))
    R_s = R * math.sqrt((V + v_i) / V_w)                               # contracted slipstream radius
    c_e = float(geom.chord_at(geom.y_eng))
    ar_s = 2 * R_s / c_e
    k_ll = ar_s / (ar_s + 2)                                           # lifting-line relief of the strip
    dL = ((V_w / V) ** 2 - 1) * q * c_e * 2 * R_s * CL * k_ll
    L_roll = geom.y_eng * dL                                           # rolls toward the dead engine
    Sb = q * geom.S * geom.b
    return dict(T_one=T_one, D_dead_prop=D_dead, yaw_moment=N, roll_moment=L_roll,
                Cn_T=N / Sb, Cl_T=L_roll / Sb, slipstream_dV=V_w - V, slipstream_k=k_ll)


def engine_out_trim(geom, aero, pt, atm, V_s, aileron, rudder_cf, W, S_v=None, throttle=None, V=None, lm=None):
    """Engine-out trim: zero-sideslip bank toward the live (left) engine, <= 5 deg.
    Live motor at ESC duty `throttle` (None = engine_out_throttle_default), airspeed V
    (None = V_mc = vmc_ratio V_s). lm: a prebuilt LateralModel at (V, S_v) to reuse."""
    V = P.vmc_ratio * V_s if V is None else V
    q = 0.5 * atm.rho * V ** 2
    CL = W / (q * geom.S)
    if lm is None:
        lm = LateralModel(geom, atm, V, CL, rudder_cf, aileron, S_v, e=aero.e)
    mo = engine_out_moments(geom, pt, atm, V, CL, throttle)
    M = lm.matrix()
    lim = P.trim_aileron_max_frac

    def trim(phi_deg):
        s = math.sin(math.radians(phi_deg))
        rhs = np.array([-W * s / (q * geom.S), -mo["Cl_T"], -mo["Cn_T"]])
        beta, dr, u = _solve(M, rhs)
        ck = lm.check(beta, lm.Fb * beta + lm.Fd * dr, full=False)
        cand = dict(phi_deg=float(phi_deg), beta_deg=math.degrees(beta), aileron_frac=float(u),
                    _beta=beta, _cy=lm.Fb * beta + lm.Fd * dr, **ck)
        return ck["ratio"] + 10 * max(0.0, abs(u) - lim), cand

    # Bank: ZERO-SIDESLIP trim (bank just enough that gravity balances the fin side
    # force - the minimum-drag engine-out technique), unless that needs more than the
    # 14 CFR 23.149 limit of 5 deg; then 5 deg with the sideslip the equations give.
    # Unique and continuous in the design (choosing the min-rudder bank instead jumps
    # between two bank/sideslip basins).
    g_s = W / (q * geom.S)
    A0 = np.array([[g_s, M[0, 1], 0.0],
                   [0.0, M[1, 1], M[1, 2]],
                   [0.0, M[2, 1], M[2, 2]]])
    s0, _, _ = _solve(A0, np.array([0.0, -mo["Cl_T"], -mo["Cn_T"]]))
    s_lim = math.sin(math.radians(P.engine_out_bank_max_deg))
    phi0 = math.degrees(math.asin(max(-s_lim, min(s_lim, s0))))
    best = trim(phi0)
    out = best[1]
    out.update(lm.check(out.pop("_beta"), out.pop("_cy"), full=True))
    out.update(V=V, CL=CL, **mo, cn_beta=lm.cn_beta, cy_beta=lm.cy_beta, cl_beta=lm.cl_beta,
               S_v=lm.fg["S_v"], rudder_cf=rudder_cf,
               throttle=engine_out_throttle_default(pt) if throttle is None else float(throttle))
    out["CD_trim"] = engine_out_trim_drag(lm, out)
    return out


def engine_out_trim_drag(lm, tr):
    """Drag coefficient (wing area) of HOLDING the engine-out trim tr, on top of the
    clean polar: induced drag of the fin's side force (lifting line, effective AR =
    vtail_ar_eff_factor x geometric, Nita-Scholz e of the fin planform) plus the
    rudder's profile-drag increment (NeuralFoil section cd at the trimmed fin angle and
    section deflection, over the rudder span). Not included (both small at the
    near-zero-sideslip trim): fuselage drag rise with sideslip ~ (1 - cos beta), and
    the aileron's deflection / asymmetric-loading drag."""
    from aerodynamics import oswald_inviscid
    S, S_v, eta = lm.g.S, lm.fg["S_v"], lm.eta
    A_eff = P.vtail_ar_eff_factor * P.ar_vtail
    e_v = oswald_inviscid(A_eff, P.taper_vtail, 0.0, 1.0)
    CDi_v = tr["CL_fin"] ** 2 / (math.pi * e_v * A_eff)
    a = max(-FIN_ALPHAS[-1], min(FIN_ALPHAS[-1], tr["fin_alpha_deg"]))
    d_sec = -tr["rudder_deg"]                               # section flap angle (sign: see check())
    dcd = (lm.fin.cd(a, d_sec) - lm.fin.cd(a, 0.0)) * lm.f if math.isfinite(d_sec) else 0.0
    return float(eta * S_v / S * (CDi_v + max(dcd, 0.0)))


def oei_climb(geom, aero, pt, perf, atm, W, aileron, rudder_cf, throttle, S_v=None, trim_drag=True, _lms=None):
    """One-engine-inoperative steady climb gradient (T_live - D - D_stopped_prop -
    D_trim) / W at the best speed between V_mc and the all-engine V_max, live motor
    at `throttle`. Returns (gradient, speed). Coarse 1 m/s speed grid + parabolic
    refinement of the best point."""
    V_mc = P.vmc_ratio * perf["V_s"]
    V_hi = max(float(perf["V_max"]), V_mc + 1.0)
    Vs = np.unique(np.concatenate([[V_mc], np.arange(math.ceil(V_mc), V_hi, 1.0)]))
    T1 = one_motor_thrust(pt, throttle)
    A = math.pi * geom.prop_D ** 2 / 4
    lms = {} if _lms is None else _lms
    grad = []
    for V in Vs:
        q = 0.5 * atm.rho * V ** 2
        D = float(np.interp(V, V_GRID, perf["D_curve"])) + P.stopped_prop_dq_per_solidity * P.prop_solidity * A * q
        if trim_drag:
            if V not in lms:
                lms[V] = LateralModel(geom, atm, V, W / (q * geom.S), rudder_cf, aileron, S_v, e=aero.e)
            tr = engine_out_trim(geom, aero, pt, atm, perf["V_s"], aileron, rudder_cf, W, S_v, throttle, V, lms[V])
            D += q * geom.S * tr["CD_trim"]
        grad.append((float(np.interp(V, V_GRID, T1)) - D) / W)
    grad = np.array(grad)
    k = int(np.argmax(grad))
    if 0 < k < len(Vs) - 1:                                   # parabola through the best 3 points
        y0, y1, y2 = grad[k - 1:k + 2]
        den = y0 - 2 * y1 + y2
        if den < 0:
            s = 0.5 * (y0 - y2) / den
            return float(y1 - 0.25 * (y0 - y2) * s), float(Vs[k] + s * (Vs[k + 1] - Vs[k]))
    return float(grad[k]), float(Vs[k])


def engine_out_throttle(geom, aero, pt, perf, atm, W, aileron, rudder_cf, S_v=None, trim_drag=True, t_hint=None):
    """Engine-out throttle t_eo the flight controller allows the operating motor: the
    smallest that gives oei_climb_gradient_min at the best one-engine speed (bisection;
    the gradient rises with throttle). If full throttle cannot, t_eo = 1 and the
    drift-down gradient is reported (flag, not a constraint - see the parameter).
    throttle_policy 'min_cap': t_eo = the all-mode cap (old behaviour).
    t_hint: the previous sizing iteration's t_eo - the root is bracketed within
    +/-0.02 of it when it can be (same root, fewer climb solves)."""
    lms = {}
    f = lambda t: oei_climb(geom, aero, pt, perf, atm, W, aileron, rudder_cf, t, S_v, trim_drag, lms)
    g_req = P.oei_climb_gradient_min
    if P.throttle_policy == "min_cap":
        t = pt.cap
        g, V = f(t)
        g1 = g
    else:
        g1, V1 = f(1.0)
        if g1 < g_req:
            t, g, V = 1.0, g1, V1
        else:
            lo, hi, g_hi, g_lo = 0.15, 1.0, g1, None
            if t_hint is not None and 0.15 < t_hint < 1.0:
                g_h = f(t_hint)[0]
                if g_h >= g_req:
                    hi, g_hi = t_hint, g_h
                    b = max(0.15, t_hint - 0.02)
                    g_b = f(b)[0]
                    if g_b < g_req or b == 0.15:
                        lo, g_lo = b, g_b
                else:
                    lo, g_lo = t_hint, g_h
                    b = min(1.0, t_hint + 0.02)
                    g_b = g1 if b == 1.0 else f(b)[0]
                    if g_b >= g_req:
                        hi, g_hi = b, g_b
            if g_lo is None:
                g_lo = f(lo)[0]
            if g_lo >= g_req:
                t = lo
            else:
                # Illinois regula falsi on gradient(t) = g_req (the gradient is close to linear in
                # throttle, so 3-5 climb solves instead of a 16-step bisection), then the root is
                # interpolated inside the final bracket: continuous in the design (a bracket end
                # would make t_eo - and the fin it sizes - jump)
                side, tl, th = 0, g_lo, g_hi                  # tl/th: true gradients at lo/hi
                for _ in range(12):
                    if hi - lo < 1e-3:
                        break
                    mid = lo + (hi - lo) * (g_req - g_lo) / max(g_hi - g_lo, 1e-12)
                    mid = min(max(mid, lo + 1e-4 * (hi - lo)), hi - 1e-4 * (hi - lo))
                    g_mid = f(mid)[0]
                    if abs(g_mid - g_req) < 1e-9:
                        lo = hi = mid
                        g_lo = g_hi = g_mid
                        break
                    if g_mid < g_req:
                        lo, g_lo, tl = mid, g_mid, g_mid
                        if side == -1:
                            g_hi = g_req + 0.5 * (g_hi - g_req)
                        side = -1
                    else:
                        hi, g_hi, th = mid, g_mid, g_mid
                        if side == 1:
                            g_lo = g_req + 0.5 * (g_lo - g_req)
                        side = 1
                t = lo if hi == lo else lo + (hi - lo) * (g_req - tl) / max(th - tl, 1e-12)
            g, V = f(t)
    return dict(throttle=float(t), gradient=float(g), V=float(V), gradient_full_throttle=float(g1),
                gradient_min=g_req, meets_gradient=bool(g >= g_req - 1e-6), V_mc=P.vmc_ratio * perf["V_s"])


def wind_at(z):
    """Mean wind [m/s] at height z [m] above the field: log profile from the 10 m site
    wind, U(z) = U10 ln(z/z0) / ln(10/z0) (z0 = wind_z0_m; 0 at or below z0)."""
    z0 = P.wind_z0_m
    return P.site_wind_10m_ms * max(math.log(max(z, z0) / z0), 0.0) / math.log(10.0 / z0)


def peak_wind_at(z):
    """Peak (gust) wind at z: U(z) sqrt(1 + 7 I_v), I_v = 1/ln(z/z0) (EN 1991-1-4)."""
    lz = math.log(max(z, 1.01 * P.wind_z0_m) / P.wind_z0_m)
    return wind_at(z) * math.sqrt(1 + P.wind_gust_pressure_factor / lz)


def design_crosswind(V_s_landing, z=None):
    """90-deg crosswind at height z (None = crosswind_height_m, the decrab height):
    site wind (log profile), never below the 14 CFR 23.233 0.2 V_SO minimum.
    Returns (V_cw, site value, floor)."""
    site = wind_at(P.crosswind_height_m if z is None else z)
    floor = P.crosswind_ratio * V_s_landing
    return max(site, floor), site, floor


def wind_penetration(V_loiter):
    """Loiter airspeed vs. the peak wind at the loiter altitude (> 0 = makes ground
    speed upwind back to the field in a gust)."""
    U = wind_at(P.climb_altitude_m)
    Up = peak_wind_at(P.climb_altitude_m)
    return dict(z=P.climb_altitude_m, U_mean=U, U_peak=Up, V_loiter=V_loiter,
                ground_speed_upwind=V_loiter - Up, margin=V_loiter / max(Up, 1e-6) - 1)


def _crosswind_point(geom, aero, atm, V, z, V_s_landing, aileron, rudder_cf, W, S_v=None):
    """Steady sideslip at airspeed V into a 90-deg crosswind from the right, the
    design crosswind at height z (beta given; bank, rudder, aileron unknown)."""
    V_cw, V_site, V_floor = design_crosswind(V_s_landing, z)
    beta = math.asin(min(V_cw / V, 0.9))
    q = 0.5 * atm.rho * V ** 2
    CL = W / (q * geom.S)
    lm = LateralModel(geom, atm, V, CL, rudder_cf, aileron, S_v, e=aero.e)
    M = lm.matrix()
    # unknowns: sin(phi), delta_r, u   (beta given)
    A = np.array([[W / (q * geom.S), M[0, 1], 0.0],
                  [0.0, M[1, 1], M[1, 2]],
                  [0.0, M[2, 1], M[2, 2]]])
    rhs = -M[:, 0] * beta
    s, dr, u = _solve(A, rhs)
    CY_fin = lm.Fb * beta + lm.Fd * dr
    ck = lm.check(beta, CY_fin)
    return dict(V=V, z=z, V_crosswind=V_cw, V_crosswind_site=V_site, V_crosswind_floor=V_floor,
                beta_deg=math.degrees(beta), phi_deg=math.degrees(math.asin(max(-1.0, min(1.0, s)))),
                aileron_frac=float(u), **ck)


def crosswind_trim(geom, aero, atm, V_s_landing, aileron, rudder_cf, W, S_v=None):
    """Crosswind landing: the wing-low sideslip is set up at the decrab height
    (crosswind_height_m) at the approach speed and held through the flare to
    touchdown (v_touchdown_ratio V_SO, wind at the wing's height on the ground).
    Both ends are trimmed with the wind AT THAT HEIGHT and the speed AT THAT POINT
    (the slowest speed and the strongest wind do not occur together); the result is
    the end that needs the larger share of rudder or aileron, with both in 'points'."""
    z_td = geom.wing_height + 0.5 * geom.wing.t_c * geom.wing.c_root
    pts = dict(decrab=_crosswind_point(geom, aero, atm, P.approach_speed_ratio * V_s_landing, P.crosswind_height_m,
                                       V_s_landing, aileron, rudder_cf, W, S_v),
               touchdown=_crosswind_point(geom, aero, atm, P.v_touchdown_ratio * V_s_landing, z_td,
                                          V_s_landing, aileron, rudder_cf, W, S_v))
    use = lambda r: max(r["ratio"], abs(r["aileron_frac"]) / P.trim_aileron_max_frac)
    k = max(pts, key=lambda n: use(pts[n]))
    return dict(pts[k], point=k, points=pts)


def _smallest_fin(geom, aero, pt, atm, V_s, aileron, cf, W, eo_now, throttle=None):
    """Smallest fin area whose best engine-out trim stays inside the trusted rudder
    throw: bisection on log S_v, started from a tight bracket around the secant
    estimate S_v x ratio (robust where the best trim jumps between bank/sideslip
    basins, which a plain 'S_v x ratio' update cannot follow)."""
    f = lambda Sv: engine_out_trim(geom, aero, pt, atm, V_s, aileron, cf, W, S_v=Sv, throttle=throttle)["ratio"] - 1.0
    S_est = geom.vtail.S * max(eo_now["ratio"], 0.05)
    lo, hi = S_est / 1.03, S_est * 1.03
    flo, fhi = f(lo), f(hi)
    for _ in range(10):                                   # widen until bracketed
        if flo > 0 and fhi <= 0:
            break
        if fhi > 0:
            lo, flo, hi = hi, fhi, hi * 1.15
            fhi = f(hi)
        else:
            hi, fhi, lo = lo, flo, lo / 1.15
            flo = f(lo)
    else:
        return hi
    for _ in range(6):                                    # 3 % -> ~0.1 %
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return hi


def fin_requirements(geom, aero, pt, perf, ctrl, atm, W, rudder_cf=None, t_hint=None):
    """Fin area the coupled engine-out trim needs (S_v * rudder ratio: the fin
    side force needed is ~ fixed, the fin's capacity scales with its area),
    best rudder chord fraction, crosswind check and lateral constraints.
    The live motor runs at the engine-out throttle t_eo (engine_out_throttle, with
    the current fin's trim drag), so the fin holds THAT thrust at V_mc."""
    a = ctrl["aileron"] if ctrl else None
    grid = (rudder_cf,) if rudder_cf else P.rudder_cf_grid
    oei = None
    if P.engine_out_sizing:
        cf_ref = rudder_cf or P.rudder_cf_grid[len(P.rudder_cf_grid) // 2]
        oei = engine_out_throttle(geom, aero, pt, perf, atm, W, a, cf_ref, t_hint=t_hint)
    t_eo = oei["throttle"] if oei else None
    best = None
    for cf in grid:
        eo = engine_out_trim(geom, aero, pt, atm, perf["V_s"], a, cf, W, throttle=t_eo) if P.engine_out_sizing else None
        need = geom.vtail.S * max(eo["ratio"], 0.05) if eo else 0.0      # (ranking estimate)
        xw = crosswind_trim(geom, aero, atm, perf["V_s_landing"], a, cf, W)
        key = (max(xw["ratio"], 1.0), need)        # crosswind-capable first, then the smallest fin
        if best is None or key < best[0]:
            best = (key, need, cf, eo, xw)
    _, sv_need, cf, eo, xw = best
    if eo:
        sv_need = _smallest_fin(geom, aero, pt, atm, perf["V_s"], a, cf, W, eo, t_eo)
        eo.update(throttle_eo=oei["throttle"], oei_gradient=oei["gradient"], oei_V=oei["V"],
                  oei_gradient_full_throttle=oei["gradient_full_throttle"], oei_meets_gradient=oei["meets_gradient"])
    lm = LateralModel(geom, atm, perf["loiter"]["V"], perf["loiter"]["CL"], cf, a, e=aero.e)
    wp = wind_penetration(perf["loiter"]["V"])
    lim = P.trim_aileron_max_frac
    cons = dict(
        crosswind_rudder=1 - xw["ratio"],
        crosswind_aileron=(1 - abs(xw["aileron_frac"]) / lim) if a else 0.0,
        engine_out_aileron=(1 - abs(eo["aileron_frac"]) / lim) if (a and eo) else 0.0,
        cn_beta=lm.cn_beta / max(abs(lm.bd["cn_beta_fus"]), 1e-6),
        wind_penetration=wp["margin"],
    )
    info = dict(rudder_cf=cf, sv_needed=sv_need, engine_out=eo, crosswind=xw, oei=oei, wind=wp,
                derivatives=dict(cn_beta=lm.cn_beta, cy_beta=lm.cy_beta, cl_beta=lm.cl_beta,
                                 cn_beta_fus=lm.bd["cn_beta_fus"], cl_beta_wing=lm.bd["cl_beta_wing"],
                                 cl_beta_height=lm.bd["cl_beta_height"], cl_beta_dihedral=lm.bd["cl_beta_dihedral"],
                                 cy_beta_fus=lm.bd["cy_beta_fus"], sidewash_factor=lm.ksw,
                                 cl_aileron_full=lm.cl_a, cn_aileron_full=lm.cn_a),
                cons=cons)
    return sv_need, info


# ------------------------------------------------------------------ screening (no ailerons yet)
@lru_cache(maxsize=512)
def _rudder_at_re(re_key, cf, d_max, conf_min):
    """2-D side-force coefficient of the fin section with the rudder deflected
    (alpha = 0), usable deflection where NeuralFoil's confidence crosses
    conf_min. Returns (cl, usable deflection deg)."""
    import aerosandbox as asb
    import neuralfoil as nf
    base = asb.Airfoil(P.tail_airfoil)
    ds = np.arange(0.0, d_max + 1e-9, 1.0)
    cl, conf = [], []
    for d in ds:
        coords = base.add_control_surface(deflection=float(d), hinge_point_x=1 - cf).coordinates
        r = nf.get_aero_from_coordinates(coords, alpha=0.0, Re=float(re_key), model_size="xlarge")
        cl.append(float(np.ravel(r["CL"])[0]))
        conf.append(float(np.ravel(r["analysis_confidence"])[0]))
    cl, conf = np.array(cl), np.array(conf)
    bad = np.flatnonzero(conf < conf_min)
    if not len(bad):
        return float(cl[-1]), float(ds[-1])
    i = int(bad[0])
    if i == 0:
        return 0.0, 0.0
    f = (conf[i - 1] - conf_min) / (conf[i - 1] - conf[i])
    return float(cl[i - 1] + f * (cl[i] - cl[i - 1])), float(ds[i - 1] + f * (ds[i] - ds[i - 1]))


def rudder_section_cl(re, cf, d_max, conf_min, step=10000):
    lo = max(int(math.floor(re / step) * step), step)
    w = (re - lo) / step
    a, b = _rudder_at_re(lo, cf, d_max, conf_min), _rudder_at_re(lo + step, cf, d_max, conf_min)
    return (1 - w) * a[0] + w * b[0], (1 - w) * a[1] + w * b[1]


def fin_engine_out_simple(geom, pt, V_s, atm, cf_fixed=None, perf=None, W=None, t_hint=None):
    """Screening only: rudder alone holds the engine-out yaw, no sideslip. Live motor
    at the engine-out throttle without trim drag (perf, W given) or the default."""
    if not P.engine_out_sizing:
        return 0.0, {}
    V_mc = P.vmc_ratio * V_s
    t_eo = (engine_out_throttle(geom, None, pt, perf, atm, W, None, None, trim_drag=False, t_hint=t_hint)["throttle"]
            if perf is not None and W is not None else engine_out_throttle_default(pt))
    T_one = float(np.interp(V_mc, V_GRID, one_motor_thrust(pt, t_eo)))
    N = T_one * geom.y_eng
    q = 0.5 * atm.rho * V_mc ** 2
    taf = airfoil(P.tail_airfoil)
    re_v = atm.rho * V_mc * max(geom.vtail.mac, 0.03) / atm.mu
    grid = (cf_fixed,) if cf_fixed else P.rudder_cf_grid
    cl2d, d_use, cf_r = max((rudder_section_cl(re_v, cf, P.rudder_max_deg, P.foil_conf_min) + (cf,)
                            for cf in grid), key=lambda t: t[0])
    a2 = float(taf.cl_alpha(re_v))
    a_v = lift_slope_3d(P.vtail_ar_eff_factor * P.ar_vtail, a2)
    dCL = cl2d * (a_v / a2) * P.rudder_span_frac
    info = dict(V_mc=V_mc, T_one=T_one, throttle_eo=t_eo, yaw_moment=N, rudder_cf=cf_r, rudder_cl2d=cl2d,
                rudder_defl_usable=d_use, dCL_fin=dCL)
    return N / (q * geom.l_t * max(dCL, 1e-3)), info
