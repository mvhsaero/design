"""
Wing-tip study: flat tip vs. a tip curved up at the end, with AeroSandbox's
vortex-lattice method (VLM), which - unlike the conceptual lifting line - can
model a non-planar wing.

    .venv/bin/python preliminary-design/tip_study.py [design_point.json] [h_m] [r_m]   (from design/)

Cases (wing alone, same airfoils, twist, dihedral and taper as the design point):
  flat          the design point's wing
  curved_in     the outer r of each panel curves up by h (same projected span)
  curved_out    a tip curving up by h is ADDED outboard (projected span + 2 r)
  flat_longer   the same added material laid flat instead (span + 2 x arc length)

Compared at the loiter speed and weight (same lift): induced drag, profile
drag of the added surface (the design's wing profile-drag level), the effect
on loiter time (power ~ drag at fixed speed), the change in the wing's
roll-due-to-sideslip Cl_beta (and the dihedral it is worth), and the added
printed mass.

Numerics (why the VLM is set up this way):
  * The wing is meshed tip to tip as ONE non-symmetric surface. AeroSandbox
    offsets the camber line along each section's local normal, and a
    mirrored (symmetric=True) dihedral wing gets a different normal on each
    side of the root, so the two root edges overlap by ~2 x camber x
    sin(dihedral). On fine meshes that overlap puts trailing legs next to
    collocation points and the solution blows up.
  * Panels are spaced uniformly ALONG THE SURFACE (same width on the flat part
    and on the curved tip), not cosine-spaced per section, which made slivers.
  * Induced drag comes from a Trefftz-plane analysis of the solved
    circulation (the far-field result, as in AVL), not the near-field force
    sum, which converges slowly and erratically with the mesh.
  * The spanwise mesh is refined until the flat wing's span efficiency and
    every case's induced drag change by less than CONV_TOL. As a check, the
    same wing with zero dihedral (truly planar) is run on the final mesh: its
    e must be < 1, and it is printed next to the conceptual lifting-line e.
    The design wing's dihedral makes it slightly non-planar, which is worth
    about +1% of e on the projected span.
"""
import copy
import json
import math
import os
import sys

import numpy as np

import aerosandbox as asb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "conceptual-design"))
from catalog import materials            # noqa: E402  (same density source as conceptual weights.py)

DESIGN_POINT = os.path.join(HERE, "..", "conceptual-design", "outputs", "design_point.json")
OUT = os.path.join(HERE, "outputs")

# numerical settings (not design inputs)
CHORD_RES = 8                    # chordwise panels
PANELS_PER_SEMI = (24, 48, 96, 192)   # spanwise mesh ladder: panels per design semi-span
CONV_TOL = 0.002                # relative change between two mesh levels counted as converged
CASES = ("flat", "curved_in", "curved_out", "flat_longer")


def tip_arc(h, r, ds):
    """Quarter-ellipse from flat (0, 0) to (r, h), sampled about every ds along the
    curve: (dy, dz) points, excluding the start."""
    t = np.linspace(0, math.pi / 2, 2001)
    pts = np.stack([r * np.sin(t), h * (1 - np.cos(t))], 1)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    n = max(1, math.ceil(s[-1] / ds))
    s_i = np.linspace(0, s[-1], n + 1)[1:]
    return [(float(np.interp(si, s, pts[:, 0])), float(np.interp(si, s, pts[:, 1]))) for si in s_i]


def arc_length(h, r):
    pts = [(0.0, 0.0)] + tip_arc(h, r, min(h, r) / 200)
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))


def _line(y0, y1, ds):
    n = max(1, math.ceil((y1 - y0) / ds))
    return [(float(y), 0.0) for y in np.linspace(y0, y1, n + 1)[1:]]


def make_wing(j, case, h, r, n_semi):
    """Tip-to-tip asb.Wing with panels about semi/n_semi wide along the surface, and
    the planform area added vs. the flat wing (both panels, along the surface)."""
    g, L, sel = j["geometry"]["wing"], j["layout"]["wing"], j["selection"]
    semi, cr, lam = g["b"] / 2, g["c_root"], g["taper"]
    ds = semi / n_semi
    root = asb.Airfoil(sel["wing_airfoil"])
    tip = asb.Airfoil(sel.get("wing_tip_airfoil") or sel["wing_airfoil"])
    dih = math.radians(L.get("dihedral_deg", 0.0))
    wash = L.get("washout_deg", 0.0)
    x_qc, z0 = L["x_quarter_chord"], L["z_root_chord_line"]

    def chord(y):                                   # planform taper, held at the tip chord past the tip
        return cr * (1 - (1 - lam) * min(y, semi) / semi)

    def xsec(y, dz, side):
        eta = min(y / semi, 1.0)
        c = chord(y)
        af = root if tip.name == root.name else root.blend_with_another_airfoil(tip, blend_fraction=eta)
        # only the washout is applied as section twist: the incidence goes into the flight angle
        # (as section twist it would TOE a near-vertical tip and make it push sideways)
        return asb.WingXSec(xyz_le=[x_qc - 0.25 * c, side * y, z0 + y * math.tan(dih) + dz], chord=c,
                            twist=-wash * eta, airfoil=af)

    pts = [(0.0, 0.0)]                              # (y, extra dz) along one panel, root -> tip
    if case == "flat":
        pts += _line(0.0, semi, ds)
    elif case == "curved_in":
        y0 = semi - r
        pts += _line(0.0, y0, ds) + [(y0 + dy, dz) for dy, dz in tip_arc(h, r, ds)]
    elif case == "curved_out":
        pts += _line(0.0, semi, ds) + [(semi + dy, dz) for dy, dz in tip_arc(h, r, ds)]
    elif case == "flat_longer":
        pts += _line(0.0, semi + arc_length(h, r), ds)
    else:
        raise ValueError(case)
    xs = [xsec(y, dz, -1) for y, dz in pts[:0:-1]] + [xsec(y, dz, +1) for y, dz in pts]
    added = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        added += 2 * math.hypot(b[0] - a[0], b[1] - a[1]) * 0.5 * (chord(a[0]) + chord(b[0]))
    return asb.Wing(name=case, symmetric=False, xsecs=xs), added - g["S"]


def vlm(wing, S_ref, b_ref, c_ref, V, alpha, beta=0.0):
    """CL and Cl (near-field, AeroSandbox) and CDi from the Trefftz plane."""
    plane = asb.Airplane(name="w", xyz_ref=[0, 0, 0], wings=[wing], s_ref=S_ref, b_ref=b_ref, c_ref=c_ref)
    v = asb.VortexLatticeMethod(plane, asb.OperatingPoint(velocity=V, alpha=alpha, beta=beta),
                                spanwise_resolution=1, chordwise_resolution=CHORD_RES)
    r = v.run()
    # Trefftz plane: every horseshoe leaves a pair of trailing legs (parallel to x)
    # at its left/right vortex points; as 2-D point vortices in the y-z plane
    # (+gamma at the right point, -gamma at the left one), D = -(rho/2) sum gamma w_n ds.
    gam = np.asarray(v.vortex_strengths)
    lp, rp = v.left_vortex_vertices[:, 1:], v.right_vortex_vertices[:, 1:]
    mid, seg = 0.5 * (lp + rp), rp - lp
    ds = np.linalg.norm(seg, axis=1)
    nrm = np.stack([-seg[:, 1], seg[:, 0]], 1) / ds[:, None]      # lift direction of each segment

    def induced(src, strength):
        d = mid[:, None, :] - src[None, :, :]
        r2 = np.sum(d ** 2, axis=-1)
        k = strength[None, :] / (2 * math.pi * r2)
        return np.stack([np.sum(-k * d[..., 1], axis=1), np.sum(k * d[..., 0], axis=1)], 1)

    w = induced(rp, gam) + induced(lp, -gam)
    rho = v.op_point.atmosphere.density()
    D_i = -0.5 * rho * float(np.sum(gam * np.sum(w * nrm, axis=1) * ds))
    return float(r["CL"]), D_i / (0.5 * rho * V ** 2 * S_ref), float(r["Cl"])


def run_case(j, case, h, r, n_semi, V, CL_req):
    g = j["geometry"]["wing"]
    S, b, c = g["S"], g["b"], g["mac"]
    wing, dS = make_wing(j, case, h, r, n_semi)
    a1, a2 = 4.0, 10.0                              # flight angle incl. the wing incidence
    CL1 = vlm(wing, S, b, c, V, a1)[0]
    CL2 = vlm(wing, S, b, c, V, a2)[0]
    a = a1 + (CL_req - CL1) * (a2 - a1) / (CL2 - CL1)  # angle for the loiter lift
    CL, CDi, _ = vlm(wing, S, b, c, V, a)
    _, _, Cl_b = vlm(wing, S, b, c, V, a, beta=2.0)
    b_own = 2 * max(abs(xs.xyz_le[1]) for xs in wing.xsecs)
    return dict(case=case, alpha=a, CL=CL, CDi=CDi, dS=dS, Clb=Cl_b / math.radians(2.0),
                e=CL ** 2 / (math.pi * b ** 2 / S * CDi), e_own_span=CL ** 2 / (math.pi * b_own ** 2 / S * CDi),
                b_projected=b_own)


def study(j, h=0.03, r=0.05):
    g = j["geometry"]["wing"]
    S = g["S"]
    lo = j["aero"]["loiter"]
    V, CL_req = lo["V"], lo["CL"]
    rho = 2 * lo["D"] / (lo["CD"] * S * V ** 2)
    q = 0.5 * rho * V ** 2
    cd_prof = j["aero"]["loiter_drag_breakdown"]["wing_profile"]           # wing profile CD (ref S)
    D_tot, t_lo = lo["D"], j["mission_bmf"]["loiter_max_min"]
    P = {p["name"]: p["value"] for p in j["inputs"]}
    construction = j["selection"].get("wing_construction", "printed_lwpla")
    if construction != "printed_lwpla":
        raise SystemExit(f"tip_study.py only knows the printed LW-PLA wing mass, not '{construction}'")
    # same build-up as conceptual weights.py: density x skin t x wetted area x (1 + internal webs)
    rho_lw = materials()["lw_pla_foamed"]["density_kg_m3"]
    skin_kg_m2 = rho_lw * P["wing_skin_t_m"] * (g["S_wet"] / S) * (1 + P["wing_internal_ratio"])
    lam = g["taper"]
    clb_per_deg = -(j["aero"]["CL_alpha_per_rad"] * math.radians(1) / 6) * (1 + 2 * lam) / (1 + lam)

    ladder = []                                     # mesh convergence
    for n in PANELS_PER_SEMI:
        rows = [run_case(j, case, h, r, n, V, CL_req) for case in CASES]
        ladder.append((n, rows))
        if len(ladder) > 1:
            prev = ladder[-2][1]
            chg = max([abs(rows[0]["e"] / prev[0]["e"] - 1)]
                      + [abs(a["CDi"] / p["CDi"] - 1) for a, p in zip(rows, prev)])
            if chg < CONV_TOL:
                break
    n_used, rows = ladder[-1]
    converged = len(ladder) > 1 and chg < CONV_TOL
    if not converged:
        print(f" WARNING: mesh not converged to {CONV_TOL:.1%} at {n_used} panels per semi-span "
              f"(last change {chg:.2%})")

    jp = copy.deepcopy(j)                           # planar check: same wing, zero dihedral
    jp["layout"]["wing"]["dihedral_deg"] = 0.0
    e_planar = run_case(jp, "flat", h, r, n_used, V, CL_req)["e"]

    for rw in rows:
        rw["D_induced"] = q * S * rw["CDi"]
        rw["D_profile_added"] = q * cd_prof * rw["dS"]                       # same profile-drag level per area
        rw["mass_added"] = skin_kg_m2 * rw["dS"]                           # dS already covers both panels
    base = rows[0]
    for rw in rows:
        dD = (rw["D_induced"] - base["D_induced"]) + rw["D_profile_added"]
        rw["dD"] = dD
        rw["d_loiter_min"] = -t_lo * dD / D_tot                             # power ~ drag at fixed speed
        rw["dClb"] = rw["Clb"] - base["Clb"]
        rw["dihedral_equiv_deg"] = rw["dClb"] / clb_per_deg
    mesh = [dict(panels_per_semi=n, e_flat=rs[0]["e"], CDi={rw["case"]: rw["CDi"] for rw in rs})
            for n, rs in ladder]
    return rows, dict(V=V, CL=CL_req, D_total=D_tot, loiter_min=t_lo, h=h, r=r,
                      e_lifting_line=j["aero"].get("e_inviscid"), panels_per_semi=n_used,
                      chord_panels=CHORD_RES, converged=bool(converged), e_planar_check=e_planar, mesh_ladder=mesh,
                      skin_kg_m2=skin_kg_m2)


def report(rows, info):
    print(f"\n WING-TIP STUDY (AeroSandbox VLM + Trefftz plane, wing alone; tip rises {info['h'] * 1000:.0f} mm "
          f"over {info['r'] * 1000:.0f} mm; loiter {info['V']:.1f} m/s, CL {info['CL']:.3f})")
    print("  mesh convergence (spanwise panels per semi-span x chordwise "
          f"{info['chord_panels']}):  flat-wing e = "
          + ", ".join(f"{m['e_flat']:.4f} ({m['panels_per_semi']})" for m in info["mesh_ladder"])
          + f";  same wing without dihedral e = {info['e_planar_check']:.4f}"
          + (f" (conceptual lifting line {info['e_lifting_line']:.4f})" if info["e_lifting_line"] else ""))
    print(f"  {'case':12s} {'e(ref b)':>8s} {'e(own b)':>8s} {'D_ind N':>8s} {'+prof N':>8s} {'net dD N':>9s} "
          f"{'loiter':>8s} {'dCl_beta':>9s} {'= dihedral':>10s} {'+mass g':>8s}")
    for rw in rows:
        print(f"  {rw['case']:12s} {rw['e']:8.3f} {rw['e_own_span']:8.3f} {rw['D_induced']:8.4f} "
              f"{rw['D_profile_added']:8.4f} {rw['dD']:+9.4f} {rw['d_loiter_min']:+7.2f}m {rw['dClb']:+9.4f} "
              f"{rw['dihedral_equiv_deg']:+9.2f}d {rw['mass_added'] * 1000:+8.1f}")
    print(f"  (loiter drag {info['D_total']:.3f} N, loiter time {info['loiter_min']:.1f} min; negative dD = less drag. "
          f"e(ref b) uses the design span, so it can pass 1 for a longer wing. Mass change not fed back into "
          f"the sizing.)")


def main(argv):
    path = argv[0] if argv else DESIGN_POINT
    h = float(argv[1]) if len(argv) > 1 else 0.03
    r = float(argv[2]) if len(argv) > 2 else 0.05
    with open(path) as f:
        j = json.load(f)
    rows, info = study(j, h, r)
    report(rows, info)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "tip_study.json"), "w") as f:
        json.dump(dict(info=info, rows=rows), f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1:])
