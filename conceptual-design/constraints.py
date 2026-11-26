"""
Constraint diagram (Raymer Ch.5 / Ch.17, power-based form for a prop aircraft):
installed full-throttle shaft power per weight  P/W [W/N]  vs  wing loading W/S [N/m^2].

Each line holds the converged design's aerodynamics (drag build-up incl. slipstream
and trim drag, trimmed CLmax, ground-roll CL) and the SHAPE of its real
thrust-vs-speed curve fixed, and asks how much installed power (thrust curve
scaled by k) a given wing loading needs to meet that requirement. The power
lines are the ones that SIZE THE THROTTLE CAP (sizing.throttle_cap_update), i.e.
requirement x P.throttle_cap_margin, so the design point sits on the active one:
  - takeoff ground roll, soft grass and pavement (numerical integration; grass
    rolling friction from the wheel size; slipstream at the rolling thrust)
  - climb rate >= max(300 ft/min (14 CFR 23.65), P.climb_rate_target_ms)
  - climb gradient >= 1:12              (14 CFR 23.65)
  - balked-landing gradient >= 3.3%     (14 CFR 23.77), landing configuration
  - braked landing ground roll, soft grass (vertical line, needs no power): the
    SAME landing configuration, trimmed landing CLmax, rollout configuration (crow)
    and ground CL as the sizing (mission.ground_roll_landing)
  - loiter shaft power (reference, not a limit - endurance is an energy constraint)
"""
import math

import numpy as np

from atmosphere import G0
from mission import ground_roll_landing, trim_drag_curve
from parameters import P
from propulsion import V_GRID


def compute(res, n=60):
    """Lines use the SAME drag build-up as the sizing (aero.drag), holding the
    design's drag coefficients fixed while W/S varies (standard constraint-
    diagram assumption), so the design point sits exactly on its active lines."""
    d = res.detail
    aero, perf, pt, geom, tail = d["aero"], d["perf"], d["pt"], d["geom"], d.get("tail")
    rho = d["atm"].rho
    W = perf["W"]                      # the weight the performance (and so the sizing roll) was computed at
    CD0, K = aero.polar_fit(perf["loiter"]["V"])          # reported only
    CLmax = perf["CLmax_trimmed"]                        # clean, trimmed (takeoff, climb speeds)
    CLmax_l = perf["CLmax_landing_trimmed"]              # landing configuration, trimmed at the forward CG
    CL_g = perf["CL_ground"]
    CL_gl = perf["CL_ground_landing"]
    cfg_l, cfg_r = perf.get("config_landing", "clean"), perf.get("config_rollout", "clean")
    mu_to = perf["mu_grass"]["roll"]
    mu_ld = perf["mu_grass"]["brake"]
    mu_pav = perf["mu_pavement"]["roll"]
    ft = pt.full_throttle()
    shape = ft["T"] / ft["T"][0]                     # thrust lapse with speed
    P0 = ft["P_shaft"][0]                             # installed static shaft power
    T0 = ft["T"][0]
    margin = P.throttle_cap_margin
    roc_req = max(P.min_roc_ms, P.climb_rate_target_ms)
    ap = perf["approach"]
    dCD_trim_app = ap["trim"]["dCD"] if ap.get("trim") else 0.0
    h_mid = tail["h_mid"] if tail is not None else None
    ws_design = W / aero.S
    ws = np.linspace(0.3 * ws_design, 2.2 * ws_design, n)

    def roll_to(k, ws_, mu=None):
        mu = mu_to if mu is None else mu
        S = W / ws_
        Vs = math.sqrt(2 * ws_ / (rho * CLmax))
        V = np.linspace(0, P.v_liftoff_ratio * Vs, 80)
        q = 0.5 * rho * V ** 2
        T = k * T0 * np.interp(V, V_GRID, shape)
        cd = aero.drag(np.full_like(V, CL_g), V, ground=True, thrust=T)[0]
        a = G0 / W * (T - q * S * cd - mu * np.maximum(W - q * S * CL_g, 0))
        if np.any(a <= 0.05):
            return math.inf
        return np.trapezoid(V / a, V) + V[-1] * P.rotation_time_s

    def roll_ldg(ws_):
        V_td = P.v_touchdown_ratio * math.sqrt(2 * ws_ / (rho * CLmax_l))
        return ground_roll_landing(aero, W, CL_gl, V_td, mu_ld, cfg_r, P.brake_delay_s, S=W / ws_)

    def k_bisect(f, s_max):
        lo, hi = 0.01, 20.0
        if f(hi) > s_max:
            return math.inf
        for _ in range(40):
            mid = math.sqrt(lo * hi)
            lo, hi = (mid, hi) if f(mid) > s_max else (lo, mid)
        return hi

    out = dict(ws=ws, takeoff=[], takeoff_pav=[], climb_rate=[], climb_grad=[], balked=[], loiter=[])
    eta_p = perf["loiter"]["eta_prop"]
    for w_s in ws:
        S = W / w_s
        Vs = math.sqrt(2 * w_s / (rho * CLmax))
        V = V_GRID[(V_GRID >= P.v_min_ratio * Vs) & (shape > 0.05)]
        q = 0.5 * rho * V ** 2
        CL = W / (q * S)
        T1 = T0 * np.interp(V, V_GRID, shape)            # k = 1 thrust
        dtrim = trim_drag_curve(geom, aero, tail, CL, V, 0.0, "clean", h_mid)[0]
        D = q * S * (aero.drag(CL, V, thrust=T1)[0] + dtrim)          # full throttle (climb)
        D_lvl = q * S * (aero.drag(CL, V, thrust=D)[0] + dtrim)       # level flight (loiter reference)
        k_roc = np.min((W * roc_req + D * V) / (T1 * V))
        k_grad = np.min((W * P.min_climb_gradient + D) / T1)
        # balked landing: landing configuration at the approach speed, trimmed at the forward CG
        V_app = P.approach_speed_ratio * math.sqrt(2 * w_s / (rho * CLmax_l))
        q_a = 0.5 * rho * V_app ** 2
        T1a = T0 * float(np.interp(V_app, V_GRID, shape))
        CD_bl = float(aero.drag(W / (q_a * S), V_app, config=cfg_l, thrust=T1a)[0]) + dCD_trim_app
        k_bl = (W * P.balked_landing_gradient_min + q_a * S * CD_bl) / max(T1a, 1e-9)
        for key, mu, s_max in (("takeoff", mu_to, P.takeoff_roll_max_grass_m),
                               ("takeoff_pav", mu_pav, P.takeoff_roll_max_pavement_m)):
            out[key].append(margin * k_bisect(lambda k: roll_to(k, w_s, mu), s_max) * P0 / W)
        out["climb_rate"].append(margin * k_roc * P0 / W)
        out["climb_grad"].append(margin * k_grad * P0 / W)
        out["balked"].append(margin * k_bl * P0 / W)
        out["loiter"].append(np.min(D_lvl * V) / eta_p / W)
    # landing: largest W/S meeting the roll
    lo, hi = ws[0] * 0.2, ws[-1] * 3
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if roll_ldg(mid) <= P.landing_roll_max_grass_m else (lo, mid)
    out["landing_ws_max"] = lo
    out["landing_roll_design"] = roll_ldg(ws_design)       # = perf["s_landing"] (same model)
    out["design"] = (ws_design, P0 / W)
    out["CD0"], out["K"] = CD0, K
    out["margin"], out["roc_req"] = margin, roc_req
    for k in ("takeoff", "takeoff_pav", "climb_rate", "climb_grad", "balked", "loiter"):
        out[k] = np.array(out[k])
    return out


def plot(cd, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ws = cd["ws"]
    lines = [cd["takeoff"], cd["takeoff_pav"], cd["climb_rate"], cd["climb_grad"]] + \
        ([cd["balked"]] if "balked" in cd else [])
    req = np.maximum.reduce(lines)
    mg = cd.get("margin", 1.0)
    roc = cd.get("roc_req", P.min_roc_ms)
    top = max(np.nanmax(np.where(np.isfinite(req), req, np.nan)) * 1.3, cd["design"][1] * 1.4)
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=140)
    ax.fill_between(ws, np.where(np.isfinite(req), req, top), top,
                    where=ws <= cd["landing_ws_max"], color="#2a9d8f", alpha=0.12,
                    label="feasible region")
    sfx = f" (x{mg:.2f} cap margin)" if mg != 1.0 else ""
    ax.plot(ws, cd["takeoff"], color="#e76f51", lw=2, label="takeoff roll limit (soft grass)" + sfx)
    ax.plot(ws, cd["takeoff_pav"], color="#f4a261", lw=1.5, ls="--", label="takeoff roll limit (pavement)" + sfx)
    ax.plot(ws, cd["climb_rate"], color="#264653", lw=2,
            label=f"climb rate >= {roc:.2f} m/s ({roc / 0.00508:.0f} ft/min)" + sfx)
    ax.plot(ws, cd["climb_grad"], color="#8d99ae", lw=2, ls="-.", label="climb gradient >= 1:12" + sfx)
    if "balked" in cd:
        ax.plot(ws, cd["balked"], color="#9c6644", lw=1.5, ls=(0, (3, 1, 1, 1)),
                label=f"balked landing gradient >= {P.balked_landing_gradient_min:.1%}" + sfx)
    ax.plot(ws, cd["loiter"], color="#e9c46a", lw=2, ls=":", label="loiter shaft power (reference)")
    ax.axvline(cd["landing_ws_max"], color="#6a4c93", lw=2, label="landing roll limit (grass, braked)")
    ax.plot(*cd["design"], marker="*", ms=16, color="#d62828", mec="k", ls="none",
            label=f"design point ({cd['design'][0]:.0f} N/m², {cd['design'][1]:.1f} W/N)")
    ax.set_xlim(ws[0], ws[-1])
    ax.set_ylim(0, top)
    ax.set_xlabel("Wing loading W/S  [N/m²]")
    ax.set_ylabel("Installed shaft power / weight  P/W  [W/N]")
    ax.set_title(title or "Constraint diagram")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
