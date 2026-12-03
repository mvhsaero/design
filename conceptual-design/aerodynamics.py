"""
Drag polar + lift curve (README critical input #2).

  Wing lift         : Prandtl lifting-line (Glauert Fourier solution) with the
                      real chord, washout (geometric twist), spanwise airfoil
                      blend root -> tip (aerodynamic twist) and deflected flaps.
                      Because the problem is linear in angle of attack, the
                      local lift is  cl(y) = CL * la(y) + lb(y)  ("additional"
                      + "basic" loading), solved once per configuration.
  Wing profile drag : strip integration of NeuralFoil section polars at the
                      local Reynolds number and local cl from the lifting line
                      (captures low-Re laminar-bubble drag and the lift-
                      dependent part of profile drag).
  Induced drag      : from the same lifting-line solution (exact for the twist
                      and loading), times the Nita & Scholz fuselage factor.
  CLmax             : critical-section method - the wing stalls when the first
                      strip reaches its own clmax at its own Reynolds number.
  Tail profile drag : section polar at cl = 0, tail Reynolds number.
  Fuselage          : Raymer Ch.12 component build-up  Cf * FF * Q * Swet/Sref
                      with Prandtl-Schlichting mixed laminar/turbulent Cf and
                      Raymer's surface-roughness cutoff Reynolds number.
  Nacelles          : same build-up, fully TURBULENT Cf at the slipstream
                      velocity (they sit directly behind the tractor props).
  Propeller wash    : actuator-disk momentum theory with the thrust at each
                      operating point -> slipstream velocity and (contracted)
                      radius at the wing; the washed strips see the higher
                      dynamic pressure, a higher Reynolds number and a turbulent
                      free stream (polars at a lower n_crit, data/airfoils/propwash).
  Landing gear      : Raymer Table 12.5 D/q per frontal area.
"""
import math

import numpy as np

from parameters import P

def _cf_turbulent_raw(re, length):
    """Raymer eq. 12.27 (M~0) at the roughness-limited Reynolds number (Raymer eq. 12.28:
    above the cutoff Re the skin friction is set by the roughness, not by Re)."""
    re_cut = 38.21 * (length / P.roughness_k_m) ** 1.053
    return 0.455 / np.log10(np.clip(np.minimum(re, re_cut), 1e3, None)) ** 2.58


def cf_turbulent(re, length):
    """Fully turbulent flat-plate Cf (boundary layer turbulent from the nose, e.g. in a prop slipstream)."""
    return _cf_turbulent_raw(np.asarray(re, float), length)


def cf_flat_plate(re, length):
    """Mixed laminar/turbulent flat-plate Cf: Prandtl-Schlichting
        Cf = Cf_turb - A / Re,   A = 1700 <-> transition at Re_x = 5e5
    (low free-stream turbulence, smooth wall), never below Blasius 1.328/sqrt(Re). The roughness cutoff
    (Raymer eq. 12.28) applies to the turbulent part only - it is a fully-rough-wall turbulent result, and
    sub-critical roughness does not change a laminar run.
    Used for the FUSELAGE, which is outside the prop slipstreams. Why the mixed model holds there: the
    printed surface (P.roughness_k_m ~ 30 um) does not trip the boundary layer - the roughness Reynolds
    number u_k k / nu over the forward fuselage at loiter is ~1 (Blasius u_k ~ 0.33 U k sqrt(Re_x) / x), far
    below the few hundred that trip transition (von Doenhoff & Horton, NACA TN 3858; Braslow, NACA TN 4363),
    and the nose is a favourable pressure gradient. The fuselage length Reynolds number at loiter (~6e5) is
    just above 5e5, so the body is mostly laminar; P.re_transition_A = 0 gives the fully turbulent bound."""
    re = np.asarray(re, float)
    re_e = np.clip(re, 1e3, None)
    cf_mixed = _cf_turbulent_raw(re_e, length) - P.re_transition_A / re_e
    cf_lam = 1.328 / np.sqrt(re_e)
    return np.maximum(cf_mixed, cf_lam)


def slipstream(thrust_each, V, rho, D, x):
    """Actuator-disk (Rankine-Froude) momentum theory for one propeller of diameter D at airspeed V and
    thrust T: far-wake velocity increment w from T = rho A (V + w/2) w, axial velocity a distance x behind
    the disk  V + (w/2) (1 + x / sqrt(x^2 + R^2))  (half the far-wake increment at the disk, the full one far
    downstream), and the slipstream radius there from continuity  R_x = R sqrt((V + w/2) / V_x)
    (McCormick, Aerodynamics, Aeronautics and Flight Mechanics, Ch.6; Veldhuis, Propeller Wing Aerodynamic
    Interference, TU Delft PhD 2005, Ch.2). Returns (V_x, R_x)."""
    R = 0.5 * D
    A = math.pi * R * R
    T = np.maximum(np.asarray(thrust_each, float), 0.0)
    V = np.maximum(np.asarray(V, float), 0.0)
    w = -V + np.sqrt(V * V + 2.0 * T / (rho * A))
    V_x = V + 0.5 * w * (1.0 + x / math.sqrt(x * x + R * R))
    R_x = R * np.sqrt((V + 0.5 * w) / np.maximum(V_x, 1e-9))
    return V_x, R_x


def oswald_inviscid(AR, taper, d_fus, b):
    """Nita & Scholz (2012): e = e_theo * k_eF, Hoerner taper function f(lambda).
    (Kept as an independent check on the lifting line - see tests.)"""
    dl = -0.357 + 0.45 * math.exp(0.0375 * 0.0)          # unswept quarter chord
    lam = taper - dl
    f = 0.0524 * lam ** 4 - 0.15 * lam ** 3 + 0.1659 * lam ** 2 - 0.0706 * lam + 0.0119
    e_theo = 1.0 / (1.0 + f * AR)
    return e_theo * fuselage_span_factor(d_fus, b)


def fuselage_span_factor(d_fus, b):
    """Nita & Scholz (2012) k_eF = 1 - 2 (d_F / b)^2"""
    return 1.0 - 2.0 * (d_fus / b) ** 2


def lift_slope_3d(AR, cla_2d, F=1.0, s_exp_ratio=1.0):
    """Raymer eq. 12.6 (DATCOM), unswept, M~0. Returns per radian.
    Raymer: if (S_exp/S_ref)*F > 1, use 0.98."""
    eta = cla_2d / (2 * math.pi)
    base = 2 * math.pi * AR / (2 + math.sqrt(4 + (AR / eta) ** 2))
    factor = s_exp_ratio * F
    return base * (0.98 if factor > 1.0 else factor)


# =====================================================================
# Lifting line
# =====================================================================
class LiftingLine:
    """Symmetric Glauert solution, odd Fourier terms, N collocation points on
    the half span (theta in (0, pi/2], root at pi/2)."""

    def __init__(self, b, S, chord_fn, N=24):
        th = (np.arange(N) + 1) * np.pi / (2 * N)
        self.N, self.b, self.S, self.AR = N, b, S, b * b / S
        self.y = b / 2 * np.cos(th)
        self.c = chord_fn(self.y)
        self.n = 2 * np.arange(N) + 1
        self.sin_nt = np.sin(np.outer(th, self.n))
        self.sin_t = np.sin(th)

    def solve(self, a0, alpha_eff):
        """a0: section lift slopes [1/rad]; alpha_eff = alpha_geo - alpha0 [rad]."""
        mu = a0 * self.c / (4 * self.b)
        M = self.sin_nt * (self.sin_t[:, None] + self.n[None, :] * mu[:, None])
        return np.linalg.solve(M, mu * self.sin_t * alpha_eff)

    def cl_local(self, A):
        return 4 * self.b * (self.sin_nt @ A) / self.c


class WingConfig:
    """Lifting-line result for one configuration (clean, flaps down, ...):
    cl(y) = CL*la(y) + lb(y) on the drag strips; CDi = k2 CL^2 + k1 CL + k0."""

    def __init__(self, ll, a0, alpha0, twist, y_strips):
        A1 = ll.solve(a0, np.ones_like(a0))                 # unit root angle
        A0 = ll.solve(a0, twist - alpha0)                   # twist + camber, root angle 0
        self.CLa = math.pi * ll.AR * A1[0]
        self.CL0 = math.pi * ll.AR * A0[0]
        u = A1 / self.CLa
        v = A0 - self.CL0 * u
        piA = math.pi * ll.AR
        self.k2 = piA * float(np.sum(ll.n * u * u))
        self.k1 = 2 * piA * float(np.sum(ll.n * u * v))
        self.k0 = piA * float(np.sum(ll.n * v * v))
        self.e = 1.0 / (piA * self.k2)                     # span efficiency (additional loading)
        order = np.argsort(ll.y)
        la_c = ll.cl_local(u)
        lb_c = ll.cl_local(v)
        self.la = np.interp(y_strips, ll.y[order], la_c[order])
        self.lb = np.interp(y_strips, ll.y[order], lb_c[order])

    def alpha_root(self, CL):
        """Root geometric angle of attack [rad] (relative to the zero-incidence
        reference) needed for CL."""
        return (CL - self.CL0) / self.CLa

    def cdi(self, CL):
        return self.k2 * CL ** 2 + self.k1 * CL + self.k0


class WingSections:
    """Spanwise airfoil: linear loft from root airfoil (eta = 0) to tip airfoil
    (eta = 1) - aerodynamic twist when they differ. Properties are blended
    linearly in span (standard approximation for a lofted wing)."""

    def __init__(self, root_af, tip_af):
        self.root, self.tip = root_af, tip_af
        self.same = root_af.name == tip_af.name

    def _blend(self, f, eta, *args):
        if self.same:
            return getattr(self.root, f)(*args)
        w = np.clip(eta, 0, 1)
        return (1 - w) * getattr(self.root, f)(*args) + w * getattr(self.tip, f)(*args)

    def cd(self, cl, re, eta):
        return self._blend("cd", eta, cl, re)

    def clmax(self, re, eta):
        return self._blend("clmax", eta, re)

    def cl_alpha(self, re, eta):
        return self._blend("cl_alpha", eta, re)

    def alpha0(self, re, eta):
        return self._blend("alpha0", eta, re)

    def cm0(self, re, eta):
        return self._blend("cm0", eta, re)

    @property
    def name(self):
        return self.root.name if self.same else f"{self.root.name}->{self.tip.name}"


class Aero:
    """Aircraft aerodynamics. `flaps` (optional) describes deflected trailing-
    edge surfaces for the landing configuration (see controls.py):
        dict(y0, y1, section=<FlapSection-like with props(re), cd(cl, re)>)"""

    def __init__(self, geom, wing_secs, tail_af, atm, flaps=None, trim=None):
        self.g, self.secs, self.tail_af, self.atm = geom, wing_secs, tail_af, atm
        # trim = dict(h=CG / MAC, c_lt=MAC / tail arm): stall speeds then use the TRIMMED
        # CLmax (wing CLmax + the tail download needed at that CG). None = wing alone.
        self.trim = trim
        g = geom
        self.S = g.S
        nu = atm.mu / atm.rho
        self.k_eF = fuselage_span_factor(g.fus_w, g.b)
        # ground effect (Raymer eq. 12.61)
        hb = (g.wing_height / g.b) ** 1.5
        self.ground_factor = 33 * hb / (1 + 33 * hb)
        # form factors (Raymer 12.31, 12.32)
        f_f = g.fus_L / g.fus_d_eq
        self.ff_fus = 1 + 60 / f_f ** 3 + f_f / 400
        f_n = g.nac_L / g.nac_d
        self.ff_nac = 1 + 0.35 / f_n
        # propeller slipstream: distances behind the disk to the wing mid-chord and nacelle mid-length
        # (wing-mounted tractor props, weights.nacelle_stations), and the polars for washed strips
        from catalog import airfoil
        from weights import nacelle_stations
        ns = nacelle_stations(g)
        self.x_wash_wing = ns["x_le"] + 0.5 * ns["c_eng"] - ns["x_prop"]
        self.x_wash_nac = 0.5 * (ns["x_front"] + ns["x_rear"]) - ns["x_prop"]
        self.secs_wash = WingSections(airfoil(wing_secs.root.name, "propwash"),
                                      airfoil(wing_secs.tip.name, "propwash"))
        # landing gear, Raymer Table 12.5 (frontal areas)
        a_wheels = 2 * g.main_wheel.d * g.main_wheel.w
        a_nosewheel = g.nose_wheel.d * g.nose_wheel.w
        gi = g.gear_info or {}       # sized strap / nose leg of the previous iteration (geometry.build)
        a_legs = gi.get("A_main_legs", 0.0)
        a_nose_strut = gi.get("A_nose_strut", 0.0)
        self.CD_gear = P.q_gear * (P.dq_wheel * (a_wheels + a_nosewheel)
                                   + P.dq_flat_leg * a_legs
                                   + P.dq_round_strut * a_nose_strut
                                   + P.dq_fork * gi.get("A_fork", 0.0)) / self.S

        # ---- lifting line, clean configuration
        self.eta_strip = 2 * g.y / g.b
        self.ll = LiftingLine(g.b, g.S, g.chord_at)
        eta_c = 2 * self.ll.y / g.b
        re_c = P.aero_v_ref_ms * self.ll.c / nu
        self.a0_c = self.secs.cl_alpha(re_c, eta_c)
        self.al0_c = self.secs.alpha0(re_c, eta_c)
        self.twist_c = g.twist_at(self.ll.y)
        self.clean = WingConfig(self.ll, self.a0_c, self.al0_c, self.twist_c, g.y)
        self.CL_alpha = self.clean.CLa
        self.e = self.clean.e * self.k_eF
        self.flaps = None
        self.landing = self.clean
        self.rollout = None
        self._surf = {"clean": [], "landing": [], "rollout": []}
        if flaps is not None:
            self.set_flaps(flaps)

    # ------------------------------------------------------------------ deflected surfaces
    def _surfaces(self, surfaces):
        """Lifting-line configuration with deflected trailing-edge surfaces.
        surfaces: list of dict(y0, y1, section=<FlapSection-like>). Each shifts the
        local zero-lift angle and clmax over its span (NeuralFoil on the deflected
        section, see controls.FlapSection). Returns (WingConfig, strip records)."""
        g = self.g
        nu = self.atm.mu / self.atm.rho
        re_ref = P.aero_v_ref_ms * g.wing.mac / nu
        a0, al0 = self.a0_c.copy(), self.al0_c.copy()
        recs = []
        for sf in surfaces:
            in_c = (self.ll.y >= sf["y0"]) & (self.ll.y <= sf["y1"])
            in_s = (g.y >= sf["y0"]) & (g.y <= sf["y1"])
            fp = sf["section"].props(re_ref)
            a0 = np.where(in_c, fp["cl_alpha"], a0)
            al0 = np.where(in_c, al0 + fp["d_alpha0"], al0)
            recs.append(dict(strips=in_s, section=sf["section"], d_clmax=fp["d_clmax"], d_cm0=fp["d_cm0"]))
        return WingConfig(self.ll, a0, al0, self.twist_c, g.y), recs

    def clear_flaps(self):
        self.flaps, self.landing = None, self.clean
        self._surf["landing"] = []

    def set_flaps(self, flaps):
        """Landing configuration (flaps or drooped flaperons)."""
        self.flaps = flaps
        self.landing, self._surf["landing"] = self._surfaces([flaps])

    def set_rollout(self, surfaces):
        """Landing-rollout configuration: landing flaps + crow (ailerons up)."""
        self.rollout, self._surf["rollout"] = self._surfaces(surfaces)

    # ------------------------------------------------------------------ drag
    def _cfg(self, config):
        if config == "rollout" and self.rollout is not None:
            return self.rollout
        return self.landing if config in ("landing", "rollout") else self.clean

    def _recs(self, config):
        if config == "rollout" and self.rollout is None:
            config = "landing"
        return self._surf.get(config, [])

    def _strip_cd(self, secs, cl_loc, re_loc, recs):
        cd_loc = secs.cd(cl_loc, re_loc, self.eta_strip)
        if recs:
            cd_loc = cd_loc.copy()
            for rc in recs:
                k = rc["strips"]
                cd_loc[..., k] = rc["section"].cd(cl_loc[..., k], re_loc[..., k])
        return cd_loc

    def wash(self, thrust, V):
        """Slipstream for TOTAL thrust `thrust` [N] at airspeed V: (velocity at the wing mid-chord,
        slipstream radius there, velocity at the nacelle mid-length) - see slipstream()."""
        g, rho = self.g, self.atm.rho
        T1 = np.asarray(thrust, float) / P.n_motors
        Vw, Rw = slipstream(T1, V, rho, g.prop_D, self.x_wash_wing)
        Vn, _ = slipstream(T1, V, rho, g.prop_D, self.x_wash_nac)
        return Vw, Rw, Vn

    def wash_fraction(self, R_w):
        """Fraction of each wing strip (semispan) inside the slipstream of radius R_w centred on y_eng."""
        g = self.g
        R_w = np.asarray(R_w, float)[..., None]
        lo = np.maximum(g.y - 0.5 * g.dy, g.y_eng - R_w)
        hi = np.minimum(g.y + 0.5 * g.dy, g.y_eng + R_w)
        return np.clip(hi - lo, 0.0, g.dy) / g.dy

    def drag(self, CL, V, ground=False, config="clean", thrust=None):
        """CD (and breakdown) for lift coefficient CL at true airspeed V. thrust: total propeller thrust [N]
        (None = no slipstream: idle props, or not known). CL, V and thrust broadcast; returns (CD, parts).
        Slipstream: the washed part of each strip works at the slipstream dynamic pressure and Reynolds
        number with the turbulent-free-stream polar, at the SAME local cl (the lift redistribution by the
        jet - more lift behind the props, slightly less elsewhere at trim - is not modelled; swirl raises
        the local angle on one side of each nacelle and lowers it on the other, ~cancelling in drag)."""
        g, a = self.g, self.atm
        w = self._cfg(config)
        T = 0.0 if thrust is None else thrust
        CL, V, T = np.broadcast_arrays(np.asarray(CL, float), np.asarray(V, float), np.asarray(T, float))
        V = np.maximum(V, 0.5)
        nu = a.mu / a.rho
        # wing profile (strips)
        cl_loc = CL[..., None] * w.la + w.lb
        re_loc = V[..., None] * g.chord / nu
        recs = self._recs(config)
        cd_loc = self._strip_cd(self.secs, cl_loc, re_loc, recs)
        CD_wing = 2 * np.sum(cd_loc * g.chord, axis=-1) * g.dy / self.S
        CD_wash = np.zeros_like(V)
        V_nac = V
        if thrust is not None and np.any(T > 0):
            Vw, Rw, V_nac = self.wash(T, V)
            f = self.wash_fraction(Rw)
            qr = (Vw / V)[..., None] ** 2
            cd_w = self._strip_cd(self.secs_wash, cl_loc, Vw[..., None] * g.chord / nu, recs)
            CD_wash = 2 * np.sum(f * (qr * cd_w - cd_loc) * g.chord, axis=-1) * g.dy / self.S
        # tails
        CD_ht = P.q_tail * self.tail_af.cd(0.0 * V, V * g.htail.mac / nu) * g.htail.S / self.S
        CD_vt = P.q_tail * self.tail_af.cd(0.0 * V, V * g.vtail.mac / nu) * g.vtail.S / self.S
        # fuselage & nacelles
        CD_fus = (cf_flat_plate(V * g.fus_L / nu, g.fus_L) * self.ff_fus * P.q_fuselage
                  * g.fus_S_wet / self.S)
        # nacelles: directly behind the tractor props -> turbulent boundary layer (the slipstream is
        # turbulent even at idle), at the slipstream dynamic pressure when there is thrust
        CD_nac = (P.n_motors * cf_turbulent(V_nac * g.nac_L / nu, g.nac_L) * (V_nac / V) ** 2 * self.ff_nac
                  * P.q_nacelle * g.nac_S_wet / self.S)
        CD_gear = self.CD_gear * np.ones_like(V)
        profile = CD_wing + CD_wash + CD_ht + CD_vt + CD_fus + CD_nac + CD_gear
        CD_leak = P.leak_protub_frac * profile
        CD_i = w.cdi(CL) / self.k_eF * (self.ground_factor if ground else 1.0)
        CD = profile + CD_leak + CD_i
        parts = dict(wing_profile=CD_wing, propwash=CD_wash, htail=CD_ht, vtail=CD_vt, fuselage=CD_fus,
                     nacelles=CD_nac, gear=CD_gear, leakage=CD_leak, induced=CD_i)
        return CD, parts

    # ------------------------------------------------------------------ lift
    def strip_clmax(self, V, config="clean"):
        g, a = self.g, self.atm
        re_loc = np.asarray(V, float)[..., None] * g.chord * a.rho / a.mu
        cm = self.secs.clmax(re_loc, self.eta_strip)
        for rc in self._recs(config):
            cm = cm + np.where(rc["strips"], rc["d_clmax"], 0.0)
        return cm

    def CLmax(self, V, config="clean"):
        """Critical-section wing CLmax: first strip to reach its clmax."""
        w = self._cfg(config)
        cm = self.strip_clmax(V, config)
        return np.min((cm - w.lb) / np.maximum(w.la, 1e-6), axis=-1)

    def stall_station(self, V, config="clean"):
        """Spanwise position (fraction of semispan) where the stall starts."""
        w = self._cfg(config)
        cm = self.strip_clmax(V, config)
        i = int(np.argmin((cm - w.lb) / np.maximum(w.la, 1e-6)))
        return float(self.eta_strip[i])

    def CLmax_trimmed(self, V, config="clean"):
        """Airplane CLmax trimmed at the forward CG: the wing reaches its CLmax and the
        tail carries the lift that balances the moments,
            CL = CL_w + (c / l_t) * (Cm_ac + CL_w (h - h_ac))
        (eta_t S_h/S * CL_tail written with V_H = S_h l_t / (S c)). A forward CG needs a
        download, so the trimmed CLmax is lower than the wing's (Raymer Ch.16)."""
        clw = self.CLmax(V, config)
        if not self.trim:
            return clw
        k = self.trim["c_lt"]
        return clw + k * (self.cm_ac(config) + clw * (self.trim["h"] - 0.25))

    def stall_speed(self, W, config="clean"):
        """V with V = sqrt(2 W / (rho S CLmax_trimmed(V))). CLmax rises with the Reynolds number, so
        f(V) = V - sqrt(...) is increasing and has one root; solved by bracketing (Brent) - plain fixed-point
        iteration does not converge across the low-Re clmax cliff (dCLmax/dV too steep)."""
        from scipy.optimize import brentq

        def f(V):
            cl = max(float(self.CLmax_trimmed(V, config)), 1e-3)
            return V - math.sqrt(2 * W / (self.atm.rho * self.S * cl))

        lo, hi = 0.5, 10.0
        while f(hi) < 0 and hi < 400:
            hi *= 2
        while f(lo) > 0 and lo > 1e-3:
            lo *= 0.5
        return float(brentq(f, lo, hi, xtol=1e-6))

    def cm_ac(self, config="clean"):
        """Wing pitching moment about its aerodynamic center (section cm0
        weighted by c^2 over the span; flapped strips use the flapped section)."""
        g = self.g
        nu = self.atm.mu / self.atm.rho
        re = P.aero_v_ref_ms * g.chord / nu
        cm = self.secs.cm0(re, self.eta_strip)
        for rc in self._recs(config):
            cm = np.where(rc["strips"], cm + rc["d_cm0"], cm)
        return float(2 * np.sum(cm * g.chord ** 2) * g.dy / (g.S * g.wing.mac))

    def span_load(self):
        """Spanwise load shape (c * cl, additional loading) for structures."""
        return self.clean.la * self.g.chord

    def polar_fit(self, V):
        """Parabolic fit CD = CD0 + K CL^2 at airspeed V (for the constraint
        diagram and reporting only - the sizing uses the full polar)."""
        clmax = float(self.CLmax(V))
        cls = np.linspace(0.15, 0.85 * clmax, 25)
        cds, _ = self.drag(cls, V)
        K, CD0 = np.polyfit(cls ** 2, cds, 1)
        return CD0, K
