# MVHS Aerospace Engineering Club Aircraft Design

The overall design process of an aircraft can be split into 3 parts: conceptual design, preliminary design, and detail design.

## Conceptual Design

This is where a wide range of configurations are explored and where design concepts and top-level requirements are evaluated against one another. We will narrow down towards a single, well-balanced configuration. It is a very *fluid* process; nothing is frozen.

### Requirements & Constraints (these are not engineering decisions)

- The aircraft shall remain airborne for a minimum of 45 minutes with no payload (raised from 30 min, Nov 2026).
- The aircraft shall take off within 75 m on the paved strip and within 80 m on soft grass, and land (with wheel brakes) within the same distances (field survey, Nov 2026; was 250 ft).
- The aircraft shall support full autonomous and remote-controlled operation.

### Team decisions (Nov 2026)

- The takeoff and landing limits above are **ground roll only** (no obstacle clearance).
- No FPV video transmitter on the first flights; the Raspberry Pi camera is the only camera.
- Loiter is sized in straight, level flight with the 10% endurance margin. The team accepts that circling in a 30° bank orbit flies about 1 min short of 45 min.
- Design wind is the nominal Mountain View winter/spring wind (Moffett Federal Airfield, about 4 m/s mean at 10 m).
- Runways are cement or mown turf, and nothing but the wheels may touch the grass.

**After defining the requirements and constraints, the 2 main parts of conceptual design are sizing and synthesis. See how this is implemented in the conceptual design folder.**

### Sizing

The numerical process of calculating the specific physical magnitude of the aircraft, primarily its takeoff weight, wing area, and engine thrust or power, needed to perform a defined mission.

### Synthesis

Synthesis takes those calculated numbers and translates them into a cohesive geometric configuration, determining the actual layout, shape, and integration of all subsystems into a functional vehicle.

## Preliminary Design

This is where the aircraft starts to become **real**. We'll fix the configuration (wing planform, tail layout, propulsion, etc) from the conceptual design and validate designs rather than exploring them. Here is where we will use CFD (computational fluid dynamics), propulsion testing, and S&C (stability and control) analysis methods for the design. The goal is to use realistic assumptions to verify that the conceptual design will work.

## Detail Design

If all of us are satisfied with the preliminary design, we will enter the detail design phase. This focuses on the exact geometry, materials, the structural layouts, and system implementations. Every component must be designed to a manufacturable level. We sort out wiring, control systems, integration with the other subsystems, and more.

*Detail design happens in CAD, outside this repository. The code here only produces design parameters.*

## Repository Layout

```
design/
  conceptual-design/     sizing loop -> outputs/design_point.json   (see its README)
  preliminary-design/    AeroSandbox model + pictures, aero cross-check, wing-tip study (reads design_point.json)
  requirements.txt       Python packages
```

### Running it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python conceptual-design/conceptual.py        # full search: long (tens of minutes on a laptop), uses all CPU cores
.venv/bin/python conceptual-design/conceptual.py --evaluate   # re-check the saved design point in seconds
# options: --workers N (0 = in-process), --job-timeout S, --out DIR, --max-combos N (quick restricted test, not a design)
# exit status is 1 when the design point is INFEASIBLE (see the VERDICT line in outputs/report.txt)
.venv/bin/python -m pytest conceptual-design/tests -q   # model verification checks
```
