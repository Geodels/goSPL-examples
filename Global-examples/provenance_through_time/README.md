# Sediment provenance with a geological map that changes through time

Follow rock units from their source to their deposits through a goSPL run when
the geological map changes at every output, for example a series of
reconstructed maps (one per time slice). The post-processing tool
`gospl-provenance` reads one map per output (NetCDF grids here) and tracks
where each rock's sediment goes, how far it travels and how much of each rock
is eroded, deposited and stored at each step. It uses the outputs of
[`../continental_geochem`](../continental_geochem): no new simulation.

## Running it

Run [`../continental_geochem`](../continental_geochem) first (its outputs
`silico_geochem/` are read here), then:

```bash
python make_rock_maps.py        # 11 synthetic NetCDF maps in geology/
gospl-provenance --mesh-npz ../continental_flux/vars_25_80/mesh.npz:v \
    --cells ../continental_flux/vars_25_80/mesh.npz:c \
    --h5dir ../continental_geochem/silico_geochem/h5 --steps 0:10 \
    --maps "geology/geol_*.nc" --map-var rock --grid 0.5 --out-prefix prov/rocks
```

or open `view_Results.ipynb`, which does both and plots the results (about
30 s on a laptop for the 473,582-node mesh and 11 outputs, the NetCDF grids
included). The tool needs a goSPL with time-varying maps (`--maps`), on this
branch.

## What it shows

- **The maps** (`make_rock_maps.py`): four units by lithology code, 10
  sedimentary cover, 20 a volcanic arc that drifts east, 30 a crystalline
  basement exhumed from the high ground, 40 granite plutons that grow; no data
  offshore, as on a real geological map. They stand in for any map series:
  NetCDF grids (sampled at the nearest cell, since rock types are categories)
  or `.npz` arrays with one code per mesh vertex or per triangle
  (`--map-per-cell`).
- **One tracker for the whole run**: before each output interval the tool
  swaps in that interval's map (`--map-at start`, the map of the interval's
  start), so fresh bedrock takes the rock exposed then, while sediment
  deposited earlier keeps its rock when it is eroded again. The codes are
  numbered with one lookup for all the maps (`prov/rocks_classes.txt`), and
  cells without data get the class "other" (here the sea floor that the run
  reworks).
- **Where each rock's sediment goes**: the dominant source of each interval's
  deposit and the share of each rock in all the deposits, on the mesh
  (`prov/rocks.h5`, open `prov/rocks.xdmf` in ParaView) and on 0.5 degree
  NetCDF grids (`prov/rocks_grids/provenance_<step>.nc`).
- **The budget of each rock through time** (`prov/rocks_classes.csv`): fresh
  bedrock eroded, sediment deposited and exported per interval, and the
  deposit stored, in m3. Granite erosion grows as the plutons grow, the arc's
  rises and falls as it drifts across the continents.

## Files

| File | Content |
|---|---|
| `make_rock_maps.py` | writes the synthetic maps `geology/geol_<step>.nc` |
| `view_Results.ipynb` | runs `gospl-provenance` and plots the maps, the deposits and the budget |

The options of `gospl-provenance` (map formats, pairing of maps and outputs,
outputs, caveats) are described in the technical guide:
[provenance, *Source maps that change through time*](https://gospl.readthedocs.io/en/feat-gravity-carbonates-karst/tech_guide/provenance.html).
