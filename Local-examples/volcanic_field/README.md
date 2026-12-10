# Volcanic field on a continental margin: emplacement, loading and composition (local)

A 160 x 120 km continental margin erodes for 1 Myr while two volcanic units
are emplaced on it: a basalt plateau (300 m, 200 to 300 kyr) and a scoria
cone (up to 544 m, 500 to 520 kyr). The units come from a polygon file and a
table, as they would from a geological map. The example answers two
questions:

1. **Does the volcanic pile load the plate?** Added as an uplift rate
   (`upsub`), it does not: goSPL treats imposed uplift as already compensated,
   so the plate never sinks under the pile and only rebounds when it erodes.
   Added with the `volcanic` key of a tectonic event, it loads the plate
   with its own density.
2. **Can the volcanics keep their identity?** With `volcanic_lithology`,
   `volcanic_K`, `volcanic_class` and `volcanic_pool`, each unit is
   recorded in the stratigraphy as its own lithology, with its own
   erodibility while in place, its own provenance class (traced into the
   basin), and the chemistry it releases when it weathers.

The `volcanic` keys are on the goSPL branch `feat/gravity-carbonates-karst`
(December 2026), not in a release yet.

## What it shows

- **The load**: at the end of the basalt emplacement (300 kyr) the plate under
  the plateau has sunk by 21 m in the `volcanic` run and risen by 33 m in the
  `upsub` run (the rebound of the eroding margin). At 1 Myr the plate is still
  67 m lower under the plateau (73 m at most, 41 m under the cone) than with
  `upsub`. The deflection is broad (elastic thickness 15 km): the coastal
  plain and the shelf subside too.
- **Without the load, erosion of the volcanics lifts the plate**: in the
  `upsub` run the plate under the plateau rises by 241 m over the run, against
  174 m with the load: the eroded basalt unloads a plate it never loaded.
- **Own erodibility**: the in-place basalt (`volcanic_K: 0.3`) keeps the
  plateau at 583 m on average at 1 Myr, against 522 m when it erodes like the
  basement; the scoria (`k_factor: 2`, porous) wears the cone down to 83 m,
  against 168 m.
- **Traced into the basin**: of the sediment deposited offshore,
  247 km³ come from the plateau basalt and 36 km³ from the cone (2,287 km³
  from the basement). The reworked basalt and scoria form distinct layers on
  the shelf, visible on a section coloured by provenance.
- **Weathering chemistry**: the basalt releases magnesium, which the basement
  hardly does: the dissolution of magnesium on the margin jumps four-fold when
  the basalt is emplaced, then decreases as the basalt is eroded or buried
  (`weatherability_from: surface_class` follows the rock at the surface); the
  rivers draining the plateau carry it to the sea.

## The experiments

| Input | Output folder | Volcanic units | Question |
|---|---|---|---|
| `input-upsub.yml` | `sim_upsub` | `upsub`: thickness / duration (m/yr) | the only way before the `volcanic` key: what does the plate do? |
| `input-volcanic.yml` | `sim_volcanic` | `volcanic` + `volcanic_density` | does the pile load the plate? |
| `input-composition.yml` | `sim_composition` | as `input-volcanic.yml`, plus lithology, in-place K, provenance class and weathering pool | where do the volcanics go, and what do they release? |

`make_inputs.py` builds the mesh, the thickness maps and the three files from
one template; `input-volcanic.yml` and `input-upsub.yml` differ only in the
`tectonics` events.

## The set-up

- **Mesh** (`data/gospl_mesh.npz`): 30,351 nodes on a jittered 800 m grid,
  160 x 120 km. A plateau at 800 m slopes to the coast at x = 110 km; shelf and
  slope to -400 m at 160 km; 60 m of smooth roughness on land. Edges: walls
  north and south, open to the sea in the east, fixed in the west.
- **Volcanic units**: `data/volcanic_units.geojson` (one polygon per unit, in
  the mesh frame, m) and `data/volcanic_units.csv`:

  | unit | thickness (m) | start (yr) | end (yr) | density (kg/m³) | taper (m) |
  |---|---|---|---|---|---|
  | plateau_basalt | 300 | 200,000 | 300,000 | 2900 | 4000 |
  | scoria_cone | 600 | 500,000 | 520,000 | 2600 | 8000 |

  `make_inputs.py` sets each node inside a polygon to the thickness times
  `sqrt(d / taper)`, where `d` is its distance to the polygon edge (capped
  at 1): a lava front for the plateau, a cone for the scoria (the cone's taper
  is its radius, so its top reaches 544 m). The thickness map of each unit is
  `data/volc_<unit>.npz` (key `th`; key `rate`, the thickness divided by the
  duration, for `upsub`). With a shapefile, read the polygons with geopandas
  or fiona instead of the GeoJSON; the rest is the same.
- **Processes** (all runs): 0 to 1 Myr in 5 kyr steps, an output every 50 kyr,
  a stratigraphic layer every 10 kyr; river incision `K: 4.e-6`, `m: 0.5`;
  hillslope diffusion 0.1 m²/yr on land, 1 m²/yr in the sea, marine
  deposition; uniform rain of 1 m/yr; flexure (`fem`, elastic thickness 15 km,
  `rhoc: 2500` for eroded and deposited material, `rhoa: 3300`).
- **A tectonic event per unit** (`input-volcanic.yml`):

  ```yaml
  tectonics:
    - start: 200000.
      end: 300000.
      volcanic: ['data/volc_plateau_basalt','th']   # thickness (m) emplaced over the event
      volcanic_density: 2900.
  ```

  The thickness is added uniformly in time between `start` and `end`, at the
  start of each step, and its weight (thickness x density x g) is added to the
  flexural load. Without `volcanic_lithology` it is added as bedrock.
- **The composition run** (`input-composition.yml`) adds:
  - `strata`: dual lithology with two volcanic lithologies, `basalt` (coarse,
    no porosity, so it does not compact) and `scoria` (fine, porosity 0.4,
    `k_factor: 2`, `diff_factor: 2`);
  - `provenance`: 3 classes, 0 for the basement, 1 for the plateau basalt, 2
    for the cone;
  - `groundwater` with the geochemistry: two species, `silica` and
    `magnesium`, whose weathering rate depends on the class of the rock at the
    surface (`weatherability_by_class`, `weatherability_from: surface_class`)
    and is routed down the rivers (`river_load`);
  - on each event: `volcanic_lithology` (the lithology it is recorded as),
    `volcanic_K` (0.3 for the basalt: an erodibility multiplier of the rock in
    place, not carried by its sediment), `volcanic_class` (1 or 2) and
    `volcanic_pool` (the silica and magnesium released per m³ of rock,
    added to the weatherable pool).

## Run

```bash
python make_inputs.py                          # mesh, maps, input files
mpirun -np 4 gospl -i input-upsub.yml
mpirun -np 4 gospl -i input-volcanic.yml
mpirun -np 4 gospl -i input-composition.yml
```

or `./run_all.sh`. Then open `view_Results.ipynb`.

**Run time** on 4 MPI ranks of a laptop (Apple M4 Max) with the goSPL of the
branch `feat/gravity-carbonates-karst` (December 2026), set-up and outputs
included:

| Input | Nodes | Steps | Run time | Time per step |
|---|---:|---:|---:|---:|
| `input-upsub.yml` | 30,351 | 200 | 1.0 min | 0.23 s |
| `input-volcanic.yml` | 30,351 | 200 | 1.0 min | 0.23 s |
| `input-composition.yml` | 30,351 | 200 | 3.5 min | 0.97 s |

## Results (`view_Results.ipynb`)

1. The set-up: initial surface and the thickness of each unit.
2. The mean flexural response under the plateau and around it through time,
   for the three runs.
3. An across-margin profile through the plateau at 300 kyr and 1 Myr:
   elevation and deflection, `upsub` against `volcanic`.
4. The deflection due to the volcanic load at 1 Myr (`volcanic` minus
   `upsub`).
5. The landscape at 1 Myr with and without the volcanics' own erodibility.
6. The reworked basalt and scoria in the basin, and the offshore volumes by
   provenance class.
7. A section across the cone and the shelf, coloured by the volcanic share of
   each layer.
8. The silica and magnesium released through time, and the dissolved
   magnesium of the rivers.

## Documentation

- Volcanic emplacement and its keys: the user guide,
  [Tectonic forcing](https://gospl.readthedocs.io/en/feat-gravity-carbonates-karst/user_guide/optfile2.html#volcanic-emplacement).
- The equations (emplacement, load, in-place erodibility): the technical
  guide,
  [Volcanic emplacement](https://gospl.readthedocs.io/en/feat-gravity-carbonates-karst/tech_guide/tecto.html#volcanic-emplacement)
  and [Flexural isostasy](https://gospl.readthedocs.io/en/feat-gravity-carbonates-karst/tech_guide/tecto.html#flexural-isostasy).
- Lithologies, provenance and the groundwater geochemistry: the
  [user guide](https://gospl.readthedocs.io/en/feat-gravity-carbonates-karst/user_guide/index.html).
