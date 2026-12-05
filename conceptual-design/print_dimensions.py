"""
CAD hand-off: every dimension of the aircraft, in millimetres and degrees,
grouped by part, for the people modelling it in CAD.

    .venv/bin/python conceptual-design/print_dimensions.py            (prints)
    .venv/bin/python conceptual-design/print_dimensions.py -o out.txt  (also saves, plus out_inches.txt)

Reads outputs/design_point.json (written by conceptual.py), which also calls
    print_dimensions.write(json_path, out_path, inch_path) -> outputs/dimensions.txt (+ dimensions_inches.txt)
    print_dimensions.write_airfoils(json_path, dir)  -> outputs/airfoils/<name>.dat
The airfoil files are Selig-format coordinates (x/c, y/c) to import into CAD
and scale to each section's chord.
"""
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "outputs", "design_point.json")
AIRFOIL_DIR = os.path.join(HERE, "outputs", "airfoils")
W = 86


# length units: "mm" (governing file) or "in" (convenience copy, converted from the same exact values)
_UNITS = {"mm": dict(scale=1000.0, fmt=".1f", name="mm", a_scale=1e4, a_fmt=".1f", a_name="cm^2"),
          "in": dict(scale=1 / 0.0254, fmt=".3f", name="in", a_scale=1 / 0.0254 ** 2, a_fmt=".2f", a_name="in^2")}
_U = _UNITS["mm"]


def _mm(v):
    """A length in metres, in the current output unit."""
    return "-" if v is None else format(float(v) * _U["scale"], _U["fmt"])


def _chord_ends(x_qc, z_qc, c, twist_deg):
    """Leading- and trailing-edge (x, z) of a chord line turned twist_deg LE-up about its quarter chord."""
    t = math.radians(twist_deg)
    return ((x_qc - 0.25 * c * math.cos(t), z_qc + 0.25 * c * math.sin(t)),
            (x_qc + 0.75 * c * math.cos(t), z_qc - 0.75 * c * math.sin(t)))


def _area(v):
    return "-" if v is None else format(float(v) * _U["a_scale"], _U["a_fmt"])


def _deg(v):
    return "-" if v is None else f"{float(v):.2f}"


def _airfoils(sel):
    names = []
    for k in ("wing_airfoil", "wing_tip_airfoil", "tail_airfoil"):
        n = sel.get(k)
        if n and n not in names:
            names.append(n)
    return names


def render(j, units="mm"):
    global _U
    _U = _UNITS[units]
    LEN = _U["name"]
    L = []
    w = L.append
    lay = j["layout"]
    sel = j.get("selection", {})

    def head(t):
        w("")
        w("=" * W)
        w(f" {t}")
        w("=" * W)

    def sub(t):
        w(f" -- {t}")

    def row(label, value, unit="", note=""):
        dots = "." * max(2, 46 - len(label))
        w(f"  {label} {dots} {value:>10s} {unit:4s} {note}".rstrip())

    def mm(label, v, note=""):
        row(label, _mm(v), LEN, note)

    def deg(label, v, note=""):
        row(label, _deg(v), "deg", note)

    def txt(label, v, note=""):
        row(label, "-" if v is None else str(v), "", note)

    fus, wing, spar = lay["fuselage"], lay["wing"], lay.get("spar", {})
    ail, flp = lay.get("ailerons") or {}, lay.get("flaps")
    ht, el = lay["htail"], lay.get("elevator") or {}
    vt, ru = lay["vtail"], lay.get("rudder") or {}
    nac, prop = lay["nacelles"], lay["props"]
    gear, cg = lay["gear"], lay.get("cg") or {}
    bay = lay.get("bay_contents") or {}
    dat = lambda n: f"airfoils/{n}.dat" if n else "-"

    w("AIRCRAFT DIMENSIONS FOR CAD")
    w(f"Source: conceptual-design/outputs/design_point.json   (generated {j.get('generated', '?')})")
    w(f"Takeoff mass {float(j.get('takeoff_mass_kg', 0)):.3f} kg   motor {sel.get('motor', '-')}   "
      f"prop {sel.get('prop', '-')}   battery {sel.get('battery', '-')}")

    # 1 ------------------------------------------------------------------
    head("1. DATUM AND FRAME")
    w("  Origin   : tip of the fuselage nose, on the fuselage centreline")
    w("  Axes     : x aft (toward the tail), y to the right wing, z up")
    w("  z = 0    : fuselage centreline (half way between fuselage top and bottom)")
    if LEN == "mm":
        w("  Units    : millimetres and degrees. Positions are x/y/z of the point named.")
    else:
        w("  Units    : inches and degrees (angles, masses and forces as in the mm file). Positions are x/y/z.")
        w("             Convenience copy of dimensions.txt - the millimetre file governs.")
    w("  DO NOT SCALE - these dimensions govern. Re-generate this file after any design change.")
    w("  Wing and tails are unswept along their quarter-chord (25%) line; chords are")
    w("  measured along x; 'LE' = leading edge, 'TE' = trailing edge.")

    # 2 ------------------------------------------------------------------
    head("2. OVERALL ENVELOPE")
    tail_te = max(float(ht["x_te_root"]), float(vt["x_te_root"]))
    length = max(float(fus["length"]), tail_te)
    fin_top = float(vt.get("z_root", 0)) + float(vt.get("height", vt.get("span", 0)))
    mm("wingspan", wing["span"])
    mm("overall length (nose to furthest tail TE)", length)
    mm("height on the gear (ground to fin tip)", fin_top - float(gear["z_ground"]))
    mm("ground level (z of the ground)", gear["z_ground"])

    # 3 ------------------------------------------------------------------
    head("3. WING")
    sub("planform")
    mm("span (tip to tip)", wing["span"])
    mm("root chord", wing["c_root"])
    mm("tip chord", wing["c_tip"])
    row("taper (tip / root)", f"{float(wing['taper']):.3f}")
    row("area", _area(wing["area"]), _U["a_name"])
    mm("quarter-chord line x (straight, unswept)", wing["x_quarter_chord"])
    mm("root LE x", wing["x_le_root"])
    mm("root TE x", wing["x_te_root"])
    mm("tip LE x", wing["x_le_tip"])
    mm("tip TE x", wing["x_te_tip"])
    mm("root chord y (on the centreline)", 0.0)
    mm("tip chord y (plan view; mirror for left)", float(wing["span"]) / 2)
    mm("panel length along the dihedral (root-tip)",
       float(wing["span"]) / 2 / math.cos(math.radians(float(wing.get("dihedral_deg", 0.0)))))
    le_setback = float(wing["x_le_tip"]) - float(wing["x_le_root"])
    mm("LE setback (tip LE aft of root LE)", le_setback)
    deg("LE sweep (+ = swept back)", math.degrees(math.atan2(le_setback, float(wing["span"]) / 2)))
    mm("mean aerodynamic chord (MAC)", wing["mac"])
    mm("MAC spanwise station y", wing.get("y_mac"))
    mm("MAC LE x", wing.get("x_le_mac"))
    sub("mounting")
    mm("root chord line z at the quarter chord", wing["z_root_chord_line"], "= fuselage top; incidence pivot")
    deg("incidence (root chord vs fuselage axis)", wing["incidence_deg"], "LE up")
    deg("washout (tip twisted LE-down vs root)", wing["washout_deg"], "linear root->tip")
    deg("dihedral (each panel, from the root)", wing.get("dihedral_deg", 0.0))
    if wing.get("z_tip_le") is not None:
        mm("tip chord line z at the quarter chord", wing["z_tip_le"], "dihedral rise; twist pivot")
    xz = lambda p: f"{_mm(p[0])} {_mm(p[1])}"
    xq, cr, ct_ = float(wing["x_quarter_chord"]), float(wing["c_root"]), float(wing["c_tip"])
    inc, wash = float(wing["incidence_deg"]), float(wing["washout_deg"])
    le, te = _chord_ends(xq, float(wing["z_root_chord_line"]), cr, inc)
    w("  chord-line end points, incidence and washout applied (turned about the quarter chord):")
    row("root chord LE x,z (y = 0)", xz(le), LEN)
    row("root chord TE x,z (y = 0)", xz(te), LEN)
    if wing.get("z_tip_le") is not None:
        le, te = _chord_ends(xq, float(wing["z_tip_le"]), ct_, inc - wash)
        row(f"tip chord LE x,z (y = {_mm(float(wing['span']) / 2)})", xz(le), LEN, "mirror y for the left tip")
        row(f"tip chord TE x,z (y = {_mm(float(wing['span']) / 2)})", xz(te), LEN)
    w("  (the root TE sits below the fuselage top: the wing root needs a saddle cut into the fuselage)")
    sub("airfoils")
    txt("root airfoil", wing.get("root_airfoil"), dat(wing.get("root_airfoil")))
    txt("tip airfoil", wing.get("tip_airfoil"), dat(wing.get("tip_airfoil")))
    row("root thickness / chord", f"{float(wing.get('t_c_root', wing.get('t_c', 0))):.3f}")
    w("  (sections loft linearly from root to tip; twist about the quarter-chord line)")
    if spar:
        sub("main spar")
        txt("material", spar.get("material", "carbon tube"))
        if spar.get("tube_model"):
            txt("tube (off the shelf)", spar["tube_model"])
        mm("outside diameter", spar["od"])
        mm("wall thickness", spar["wall"])
        if spar.get("tube_root"):
            mm("tube length, EACH panel (2 tubes)", spar.get("tube_length_each"))
            mm("tube x (both tubes, unswept)", spar["x"])
            row("right tube root end x,y,z", " ".join(_mm(v) for v in spar["tube_root"]), LEN)
            row("right tube outer end x,y,z", " ".join(_mm(v) for v in spar["tube_end"]), LEN,
                "mirror y for the left tube")
            deg("tube angle above horizontal (each side)", spar.get("tube_angle_deg"))
            row("fit inside the section (min clearance/r)", f"{float(spar.get('fit_margin', 0)):.2f}", "",
                ">= 0 fits along the whole tube")
            jn = spar.get("joiner") or {}
            if jn:
                sub("root dihedral joiner")
                txt("type", jn.get("desc"))
                mm("outside diameter", jn.get("od"))
                mm("inside diameter (0 = solid rod)", jn.get("id"))
                mm("length (bent at the centreline)", jn.get("length"))
                mm("engagement in/over each tube", jn.get("insertion_each"))
                deg("included bend (2 x tube angle)", jn.get("bend_deg"))
                row("ultimate root moment carried", f"{float(jn.get('M_ult', 0)):.2f}", "N m")
        else:
            mm("length (centred on the fuselage)", spar["length"])
            mm("spar centre x (straight tube)", spar["x"])
        mm("spar centre z at the root", spar.get("z"))
        row("spar position x/c at root", f"{float(spar['xc_root']):.3f}", "", "= max-thickness point")
        row("spar position x/c at tip", f"{float(spar['xc_tip']):.3f}")

    # 4 ------------------------------------------------------------------
    head("4. AILERONS AND FLAPS")
    if ail:
        sub("flaperons" if ail.get("is_flaperon") else "ailerons (each wing)")
        mm("inboard edge y", ail["y_inboard"])
        mm("outboard edge y", ail["y_outboard"])
        row("chord fraction (of local chord)", f"{float(ail['chord_fraction']):.2f}")
        mm("surface chord at inboard edge", ail.get("chord_inboard"))
        mm("surface chord at outboard edge", ail.get("chord_outboard"))
        mm("hinge line x at inboard edge", ail["hinge_x_inboard"])
        mm("hinge line x at outboard edge", ail["hinge_x_outboard"])
        deg("throw (each direction)", ail["throw_deg"])
        if float(ail.get("crow_up_deg") or 0) > 0:
            deg("crow / air-brake (both up, on rollout)", ail["crow_up_deg"])
    if flp:
        sub("flaps (each wing)")
        mm("inboard edge y", flp["y_inboard"])
        mm("outboard edge y", flp["y_outboard"])
        row("chord fraction", f"{float(flp['chord_fraction']):.2f}")
        mm("hinge line x at inboard edge", flp["hinge_x_inboard"])
        mm("hinge line x at outboard edge", flp["hinge_x_outboard"])
        deg("landing deflection (TE down)", flp["landing_deflection_deg"])
    else:
        w("  no separate flaps")

    # 5 ------------------------------------------------------------------
    head("5. HORIZONTAL TAIL AND ELEVATOR")
    mm("span", ht["span"])
    mm("root chord", ht["c_root"])
    mm("tip chord", ht["c_tip"])
    row("area", _area(ht["area"]), _U["a_name"])
    mm("quarter-chord line x", ht["x_quarter_chord"])
    mm("root LE x", ht["x_le_root"])
    mm("root TE x", ht["x_te_root"])
    mm("tip LE x", ht["x_le_tip"])
    mm("tip TE x", ht["x_te_tip"])
    mm("root chord y (on the centreline)", 0.0)
    mm("tip chord y (mirror for left)", float(ht["span"]) / 2)
    mm("chord plane z at the quarter chord", ht.get("z", 0.0), "incidence pivot")
    deg("incidence (vs fuselage axis)", ht.get("incidence_deg"), "LE up")
    for nm, c_ in (("root", ht["c_root"]), ("tip", ht["c_tip"])):
        le, te = _chord_ends(float(ht["x_quarter_chord"]), float(ht.get("z", 0.0)), float(c_), float(ht.get("incidence_deg") or 0))
        row(f"{nm} chord LE x,z (incidence applied)", f"{_mm(le[0])} {_mm(le[1])}", LEN)
        row(f"{nm} chord TE x,z (incidence applied)", f"{_mm(te[0])} {_mm(te[1])}", LEN)
    txt("airfoil", ht.get("airfoil"), dat(ht.get("airfoil")))
    if el:
        sub("elevator")
        row("chord fraction", f"{float(el['chord_fraction']):.2f}")
        row("span fraction (centred)", f"{float(el['span_fraction']):.2f}")
        mm("hinge line x at root", el["hinge_x_root"])
        mm("hinge line x at tip", el["hinge_x_tip"])
        mm("elevator outboard edge y (mirror for left)", float(el["span_fraction"]) * float(ht["span"]) / 2)

    # 6 ------------------------------------------------------------------
    head("6. FIN AND RUDDER")
    h_fin = float(vt.get("height", vt.get("span")))
    z0 = float(vt.get("z_root", 0.0))
    mm("height (root to tip)", h_fin)
    mm("root chord", vt["c_root"])
    mm("tip chord", vt["c_tip"])
    row("area", _area(vt["area"]), _U["a_name"])
    mm("quarter-chord line x", vt["x_quarter_chord"])
    mm("root z (on the tail cone)", z0)
    mm("tip z", z0 + h_fin)
    mm("root LE x", vt["x_le_root"])
    mm("root TE x", vt["x_te_root"])
    mm("tip LE x", vt["x_le_tip"])
    mm("tip TE x", vt["x_te_tip"])
    mm("root and tip y (on the centreline)", 0.0)
    txt("airfoil", vt.get("airfoil"), dat(vt.get("airfoil")))
    if ru:
        sub("rudder")
        row("chord fraction", f"{float(ru['chord_fraction']):.2f}")
        row("height fraction (from root)", f"{float(ru['span_fraction']):.2f}")
        mm("rudder top z", z0 + float(ru["span_fraction"]) * h_fin)
        mm("hinge line x at root", ru["hinge_x_root"])
        mm("hinge line x at tip", ru["hinge_x_tip"])

    # 7 ------------------------------------------------------------------
    head("7. FUSELAGE")
    mm("length", fus["length"])
    mm("nose fairing length", fus["nose_length"])
    mm("bay length", fus["bay_length"])
    mm("bay start x", fus.get("bay_x_start"))
    mm("bay end x", fus.get("bay_x_end"))
    mm("outer width (max)", fus["width"])
    mm("outer height (max)", fus["height"])
    mm("inner bay width", fus.get("bay_inner_width"))
    mm("inner bay height", fus.get("bay_inner_height"))
    mm("wall thickness", fus.get("wall_t"))
    mm("tail-end width", fus["tail_end_width"])
    mm("tail-end height", fus["tail_end_height"])
    txt("cross-section", fus.get("section_shape", "rounded box"))
    if fus.get("stations"):
        sub("outer-shape stations (loft through these; centred on z = 0)")
        w(f"  {'x ' + LEN:>10s} {'width ' + LEN:>10s} {'height ' + LEN:>10s}")
        for x, wd, hh in fus["stations"]:
            w(f"  {_mm(x):>10s} {_mm(wd):>10s} {_mm(hh):>10s}")

    # 8 ------------------------------------------------------------------
    head("8. NACELLES, MOTOR MOUNTS AND PROPS")
    sub("nacelles (one under each wing, mirror at -y)")
    mm("centreline y", nac["y"])
    mm("thrust-axis z", nac["z_axis"])
    mm("front x (motor mount face)", nac["x_front"])
    mm("rear x", nac["x_rear"])
    mm("diameter", nac["diameter"])
    mm("length", nac.get("length"))
    txt("motor", sel.get("motor"))
    sub("props (tractor)")
    txt("model", prop.get("model", sel.get("prop")))
    mm("diameter", prop["diameter"])
    mm("prop disc x", prop["x"])
    mm("prop hub y", prop["y"])
    mm("prop hub z", prop["z"])
    mm("prop tip to fuselage side", prop.get("tip_to_fuselage"))
    mm("prop tip to ground", prop.get("tip_to_ground"))

    # 9 ------------------------------------------------------------------
    head("9. LANDING GEAR, WHEELS AND BRAKES")
    sub("main gear (" + ("printed PETG, one piece - print flat" if gear.get("main_gear_material") == "petg_printed"
                         else "bent 6061-T6 aluminium strap") + ")")
    mm("axle x", gear["x_main"])
    mm("wheel centre y (each side, unloaded)", gear["y_main"])
    mm("track (wheel centre to wheel centre)", 2 * float(gear["y_main"]))
    mm("gear height static (fuselage bottom-ground)", gear.get("gear_height"))
    if gear.get("gear_height_free") is not None:
        mm("gear height unloaded (as built)", gear.get("gear_height_free"))
        row("leg root (bend) x,y,z", " ".join(_mm(v) for v in gear["leg_root"]), LEN, "fuselage-bottom corner")
        row("axle (leg end) x,y,z, unloaded", " ".join(_mm(v) for v in gear["axle_free"]), LEN, "mirror y")
        deg("leg angle from vertical", gear.get("main_leg_angle_deg"))
        mm("wheel centre outboard of the leg end", gear.get("axle_offset"))
    mm("leg length (each, bend to axle)", gear.get("main_leg_length"))
    mm("strap thickness", gear.get("strap_thickness"))
    mm("strap width", gear.get("strap_width"))
    if gear.get("static_sag") is not None:
        mm("static sag (1 g, aft CG)", gear.get("static_sag"))
        row("design sink rate", f"{float(gear['design_sink_rate']):.2f}", "m/s", "14 CFR 23.473(d) / idle approach")
        mm("landing deflection (from unloaded)", gear.get("landing_deflection"))
        mm("stroke beyond static / room", gear.get("landing_stroke"),
           f"room {_mm(gear.get('stroke_room'))} {LEN} to the lowest non-wheel part")
        row("landing load factor (mains)", f"{float(gear['landing_load_factor']):.1f}", "g")
        deg("tip-back, static attitude", gear.get("tipback_static_deg"))
        mm("turf: grass height / wheel sinkage", gear.get("grass_height"), f"sinkage {_mm(gear.get('wheel_sinkage'))} {LEN}")
        txt("gear height set by", gear.get("gear_height_binding"))
    txt("main wheels", gear.get("main_wheel_model"))
    mm("main wheel diameter", gear["main_wheel_d"])
    mm("main wheel width", gear["main_wheel_w"])
    for lbl, k in (("main axle diameter", "main_axle_mm"), ("nose axle diameter", "nose_axle_mm")):
        v = gear.get(k)
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = float("nan")
        row(lbl, "-" if v != v else _mm(v / 1000), LEN, "" if v == v else "check the wheel")
    sub("nose gear (steerable" + (", " + gear["nose_gear_model"] if gear.get("nose_gear_model") else " music wire")
        + ")")
    mm("axle x", gear["x_nose"])
    mm("strut length (axle to top of mount)", gear.get("nose_strut_length"))
    if gear.get("nose_height") is not None:
        mm("fuselage bottom to ground at the nose", gear.get("nose_height"))
        mm("mount depth inside the fuselage", gear.get("nose_mount_depth"))
    if gear.get("nose_gear_type") == "printed_petg":
        mm("printed leg diameter (PETG, print lying flat)", gear.get("nose_leg_d"))
        if gear.get("nose_leg_length") is not None:
            mm("round leg length (fork bridge to mount top)", gear.get("nose_leg_length"))
            mm("fork tine length (axle to bridge)", gear.get("nose_fork_tine"))
            mm("fork bridge length (across the tyre)", gear.get("nose_fork_bridge"))
    else:
        mm("wire diameter", gear.get("nose_wire_d"))
    mm("extra strut length for nose-up stance", gear.get("nose_gear_extra_length"))
    deg("ground stance (nose up)", gear.get("ground_stance_deg"))
    txt("nose wheel", gear.get("nose_wheel_model"))
    mm("nose wheel diameter", gear["nose_wheel_d"])
    mm("nose wheel width", gear["nose_wheel_w"])
    sub("brakes")
    txt("brakes (main wheels)", gear.get("brake_model") or "none")
    txt("actuator", gear.get("brake_actuator") or "-")
    if gear.get("note"):
        w(f"  note: {gear['note']}")

    # 10 -----------------------------------------------------------------
    head("10. INTERNAL LAYOUT AND BALANCE")
    b = bay.get("battery")
    if b:
        sub("battery")
        txt("pack", b.get("name"))
        w(f"  box l x w x h {_mm(b['l'])} x {_mm(b['w'])} x {_mm(b['h'])} {LEN}, {float(b['mass']) * 1000:.0f} g")
        mm("battery tray travel (each way)", cg.get("battery_slide"))
    if bay.get("components"):
        sub("components (l x w x h, mass each)")
        for c in bay["components"]:
            where = "bay" if c.get("in_fuselage") else "outside bay"
            dims = (f"{_mm(c['l'])} x {_mm(c['w'])} x {_mm(c['h'])} {LEN}"
                    if float(c.get("l") or 0) > 0 else "(no box)")
            w(f"  {c['qty']} x {c['name'][:42]:42s} {dims:>26s} {float(c['mass_each']) * 1000:6.1f} g  {where}")
    if bay.get("note"):
        w(f"  note: {bay['note']}")
    sub("CENTRE OF GRAVITY - BALANCE HERE")
    mm("forward CG limit x", cg.get("x_forward_limit"))
    mm("target (nominal) CG x", cg.get("x_nominal"))
    mm("aft CG limit x", cg.get("x_aft_limit"))
    mm("CG band width", cg.get("band"))
    mm("neutral point x (never balance behind this)", cg.get("x_neutral_point"))
    if cg.get("note"):
        w(f"  note: {cg['note']}")

    # 11 -----------------------------------------------------------------
    head("11. CONTROL THROWS AND SERVOS")
    w(f"  {'surface':16s} {'direction':22s} {'throw deg':>9s}  notes")
    rows = []
    if ail:
        nm = "flaperons" if ail.get("is_flaperon") else "ailerons"
        rows.append((nm, "up / down (each)", ail.get("throw_deg"), "differential not assumed"))
        if float(ail.get("crow_up_deg") or 0) > 0:
            rows.append((nm, "both up (crow)", ail["crow_up_deg"], "landing rollout air-brake"))
    if flp:
        rows.append(("flaps", "down", flp.get("landing_deflection_deg"), "landing"))
    if el:
        rows.append(("elevator", "trailing edge up", el.get("throw_up_deg"), "needed"))
        rows.append(("elevator", "servo throw (each way)", el.get("servo_throw_deg"), "design max"))
    if ru:
        rows.append(("rudder", "left / right (needed)", ru.get("throw_needed_deg"), "engine-out / crosswind"))
        rows.append(("rudder", "servo throw (each way)", ru.get("servo_throw_deg"), "design max"))
    for s, d, t, n in rows:
        w(f"  {s:16s} {d:22s} {_deg(t):>9s}  {n}")
    if lay.get("servos"):
        sub("servos")
        for s in lay["servos"]:
            w(f"  {s['count']} x {s['surface']:16s} {s['location']}")
    w("")
    w("Airfoil coordinate files (Selig format, x/c y/c; scale to the local chord):")
    for n in _airfoils(sel):
        w(f"  outputs/{dat(n)}")
    text = "\n".join(L)
    if LEN != "mm":
        text = re.sub(r"(-?\d+\.\d+) mm\b", lambda m: f"{float(m.group(1)) / 1000 * _U['scale']:{_U['fmt']}} {LEN}", text)
        text = ("INCH VERSION of dimensions.txt (lengths in in, areas in in^2; angles, masses, forces unchanged).\n"
                "Generated from the same design point by print_dimensions.py; the millimetre file governs.\n"
                "Airfoil .dat files are chord-normalised (no units): scale by the chords below.\n\n" + text)
    return text


def write_airfoils(json_path=DEFAULT, out_dir=None):
    """Selig-format .dat for every airfoil the design uses. Returns the paths."""
    sys.path.insert(0, HERE)
    from catalog import airfoil_shape
    with open(json_path) as f:
        j = json.load(f)
    out_dir = out_dir or AIRFOIL_DIR
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for n in _airfoils(j.get("selection", {})):
        p = os.path.join(out_dir, f"{n}.dat")
        with open(p, "w") as f:
            f.write(n + "\n")
            for x, y in airfoil_shape(n)["coords"]:
                f.write(f"{x:.6f} {y:.6f}\n")
        paths.append(p)
    return paths


def write(json_path=DEFAULT, out_path=None, inch_path=None):
    """dimensions.txt (mm, governs); with inch_path also the inch copy from the same values."""
    with open(json_path) as f:
        j = json.load(f)
    text = render(j)
    if out_path:
        with open(out_path, "w") as f:
            f.write(text + "\n")
    if inch_path:
        with open(inch_path, "w") as f:
            f.write(render(j, "in") + "\n")
    return text


if __name__ == "__main__":
    args = sys.argv[1:]
    out = args[args.index("-o") + 1] if "-o" in args else None
    inch = os.path.splitext(out)[0] + "_inches.txt" if out else None
    print(write(DEFAULT, out, inch))
    for p in write_airfoils(DEFAULT):
        print("wrote", os.path.relpath(p))
