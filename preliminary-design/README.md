# Preliminary Design Phase

The configuration is fixed here. We take `../conceptual-design/outputs/design_point.json` and validate it instead of exploring.

## What's here now

`visualize.py` builds an AeroSandbox `Airplane` from the design point, with control surfaces (ailerons or flaperons, flaps if the design has them, elevator, rudder) ready for stability work. The wing, tails, fuselage stations, nacelles, props and gear all come from `design_point.json`. It writes:

- `outputs/three_view.png` and `outputs/isometric.png`
- `outputs/airplane.html`: an interactive 3-D view (open it in a browser; it loads plotly from the internet)

It also prints a first cross-check: AeroSandbox's AeroBuildup drag vs. the conceptual drag at the loiter point (gear and leakage drag taken out of the conceptual number, since AeroBuildup doesn't model them). It flags a difference over 20%.

`tip_study.py` compares the design's flat wing tip with a tip that curves up at the end (inside the same span, or added outboard) and with the same added material laid flat. It uses AeroSandbox's vortex-lattice method on the wing alone, at the loiter speed and lift, and reports induced drag (Trefftz plane), the profile drag and printed mass of the added surface, the change in loiter time, and the change in roll-due-to-sideslip (as an equivalent dihedral). The mesh is refined until the answers stop changing; the docstring explains the numerics. The mass change is not fed back into the sizing.

```bash
.venv/bin/python conceptual-design/conceptual.py --evaluate   # refresh design_point.json (no search)
.venv/bin/python preliminary-design/visualize.py               # pictures + AeroBuildup cross-check
.venv/bin/python preliminary-design/tip_study.py   # wing-tip study; optional args: [design_point.json] [h_m] [r_m] (default 30 mm rise over 50 mm)
```

The landing gear is drawn but not included in AeroBuildup, which has no gear model. The CG band, the wing station and the main-gear position come from the conceptual balance (component stations + CG scatter); CAD dimensions are in `../conceptual-design/outputs/dimensions.txt`.

## Plan

1. **AeroSandbox optimization**, seeded from the design point (not started)
   - Use `asb.AeroBuildup` / vortex-lattice for trimmed aerodynamics (trim drag and propwash, which the conceptual lifting line doesn't capture).
   - Re-optimize with `asb.Opti`, keeping every conceptual-design constraint (ground rolls, endurance, span, currents).
   - If W_TO, wing area, or power differ by more than ~20% from the conceptual numbers, find out why before trusting either.
2. **Stability & control** (the conceptual design already sizes these with first-order models; check them with better ones)
   - Static margin across the CG band (conceptual limits: 5% aft, 20% forward) with the VLM neutral point.
   - Control-surface and servo sizing from hinge moments.
   - One-motor-out: confirm the rudder holds V_mc ≤ 1.2 V_stall, or set up a flight-controller cutoff.
   - Dutch roll and spiral modes with VLM stability derivatives.
3. **Testing that replaces estimates**
   - Thrust stand: motor + prop + ESC efficiency and current vs. the model.
   - Grass rolling-friction tow test.
   - Weigh printed test panels, props, wheels, and the avionics stack; measure avionics power.
