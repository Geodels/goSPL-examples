"""
Build the mesh, the volcanic thickness maps and the input files of the
volcanic_field example.

A 160 x 120 km continental margin (a plateau at 800 m sloping to the coast at
110 km, a shelf and slope to -400 m at 160 km) on a jittered 800 m mesh.
Two volcanic units are read from a polygon file and a table, as one would
from a geological map:

- data/volcanic_units.geojson: one polygon per unit (model coordinates, m);
- data/volcanic_units.csv: per unit, its thickness (m), the start and end of
  its emplacement (yr), its density (kg/m3) and the width (m) over which the
  thickness tapers to zero inside the polygon edge (a flow front, or a cone).

Each unit becomes a thickness map on the mesh nodes (data/volc_<unit>.npz)
and one tectonic event, written into three input files:

- input-upsub.yml: the units as an uplift rate (upsub), the only way before
  the `volcanic` key: no flexural load;
- input-volcanic.yml: the units as `volcanic` events, which load the plate;
- input-composition.yml: as input-volcanic.yml, with the volcanics recorded
  in the stratigraphy as their own lithologies, with their own in-place
  erodibility, provenance classes and weathering chemistry.

Usage:  python make_inputs.py
"""
import csv
import json
import os

import numpy as np
from matplotlib.path import Path
from scipy.ndimage import gaussian_filter
from scipy.spatial import Delaunay

LX, LY, DX = 160.0e3, 120.0e3, 800.0     # domain (m) and mesh spacing (m)
COAST = 110.0e3                          # coastline x (m)

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ---- mesh and initial surface ------------------------------------------------
rng = np.random.default_rng(7)
nx, ny = int(LX / DX) + 1, int(LY / DX) + 1
X, Y = np.meshgrid(np.linspace(0.0, LX, nx), np.linspace(0.0, LY, ny))
x, y = X.ravel().copy(), Y.ravel().copy()
inner = (x > 0) & (x < LX) & (y > 0) & (y < LY)
x[inner] += rng.uniform(-0.25, 0.25, inner.sum()) * DX
y[inner] += rng.uniform(-0.25, 0.25, inner.sum()) * DX

def profile(px):
    """Across-margin profile (m): plateau, coastal plain, shelf, slope."""
    return np.interp(px, [0.0, 60.0e3, COAST, 125.0e3, 140.0e3, LX],
                     [800.0, 450.0, 0.0, -60.0, -300.0, -400.0])

noise = gaussian_filter(rng.normal(size=(ny, nx)), 6.0)
noise *= 60.0 / np.abs(noise).max()
z = profile(x) + noise.ravel() * np.clip(1.0 - x / COAST, 0.15, 1.0)
p = np.column_stack([x, y])
cells = Delaunay(p).simplices.astype(np.int64)
np.savez("data/gospl_mesh.npz", v=np.column_stack([p, np.zeros(len(x))]), c=cells, z=z)
print("data/gospl_mesh.npz: %d nodes, %d cells" % (len(x), len(cells)))

# ---- volcanic units: polygons x table -> thickness maps -----------------------
units = {r["unit"]: r for r in csv.DictReader(open("data/volcanic_units.csv"))}
polys = {f["properties"]["unit"]: np.array(f["geometry"]["coordinates"][0], float)
         for f in json.load(open("data/volcanic_units.geojson"))["features"]}

def edge_distance(poly, pts):
    """Distance (m) from each point to the polygon boundary."""
    d = np.full(len(pts), np.inf)
    for a, b in zip(poly[:-1], poly[1:]):
        ab = b - a
        t = np.clip(np.einsum("ij,j->i", pts - a, ab) / ab.dot(ab), 0.0, 1.0)
        d = np.minimum(d, np.linalg.norm(pts - (a + t[:, None] * ab), axis=1))
    return d

events = []
for name, r in units.items():
    poly = polys[name]
    inside = Path(poly).contains_points(p)
    taper = float(r["taper_m"])
    w = np.where(inside, np.clip(edge_distance(poly, p) / taper, 0.0, 1.0), 0.0)
    th = float(r["thickness_m"]) * w ** 0.5        # steep flow front, flat top
    np.savez("data/volc_%s.npz" % name, th=th,
             rate=th / (float(r["end_yr"]) - float(r["start_yr"])))
    vol = th.sum() * DX * DX * 1.0e-9
    print("data/volc_%s.npz: %d nodes, max %.0f m, %.1f km3" % (name, inside.sum(), th.max(), vol))
    events.append((name, r))

# ---- input files -------------------------------------------------------------
HEAD = """name: volcanic field on a continental margin ({tag})

domain:
    npdata: ['data/gospl_mesh','v','c','z']   # mesh [path, vertices, cells, elevation]
    flowdir: 5    # multiple flow directions (up to 5 receivers)
    bc: 'wowf'    # N wall, E open (the sea), S wall, W fixed
    seadepo: True

time:
    start: 0.
    end: 1.e6
    tout: 5.e4
    dt: 5.e3
    strat: 1.e4   # a stratigraphic layer every 10 kyr

spl:
    K: 4.e-6      # erodibility (m^(1-2m)/yr)
    d: 0.
    m: 0.5

diffusion:
    hillslopeKa: 0.1   # land (m2/yr)
    hillslopeKm: 1.0   # sea (m2/yr)
    nonlinKm: 300.     # fresh marine sediment (m2/yr)
    clinSlp: 5.e-4

flexure:
    method: 'fem'
    thick: 15.e3       # elastic thickness (m)
    rhoc: 2500.        # density of eroded and deposited material (kg/m3)
    rhoa: 3300.        # mantle (kg/m3)
    young: 65e9
    nu: 0.25

sea:
    position: 0.

climate:
  - start: 0.
    uniform: 1.        # rainfall (m/yr)
{extra}
tectonics:
{events}
output:
    dir: 'sim_{tag}'
"""

COMPOSITION = """
strata:
    dual: True
    coarse: {phi0: 0.49, z0: 3700.}
    fine:   {phi0: 0.63, z0: 1960.}
    bedrock_coarse_frac: 0.6
    lithologies:
      # lava: no porosity (does not compact); its sediment erodes like sand
      - {name: basalt, size: coarse, phi0: 0.0, z0: 1000., k_factor: 1.0,
         diff_factor: 1.0, bedrock_frac: 0.0}
      # scoria and ash: porous, fine, easily eroded and spread
      - {name: scoria, size: fine, phi0: 0.4, z0: 1500., k_factor: 2.0,
         diff_factor: 2.0, bedrock_frac: 0.0}

provenance:
    classes: 3         # 0: basement, 1: plateau basalt, 2: scoria cone
    uniform: 0

groundwater:
    Ksat: 3.65e4       # hydraulic conductivity (m/yr)
    specific_yield: 0.1
    aquifer_base: 100.
    infiltration: 0.3
    geochem:
        river_load: True                   # route the dissolved load to the sea
        weatherability_from: surface_class # chemistry of the rock at the surface
        species:
          # what each rock class releases when it weathers (relative rates)
          - {name: silica,    weatherability_by_class: [0.4, 1.0, 1.5]}
          - {name: magnesium, weatherability_by_class: [0.05, 1.0, 0.6]}
"""

KEYS = {
    "plateau_basalt": {"lithology": "basalt", "K": 0.3, "cls": 1, "pool": "[0.5, 0.15]"},
    "scoria_cone": {"lithology": "scoria", "K": 1.0, "cls": 2, "pool": "[0.5, 0.1]"},
}

def event(name, r, mode):
    s = ("  - start: %s.   # %s\n    end: %s.\n"
         % (r["start_yr"], name, r["end_yr"]))
    if mode == "upsub":
        return s + "    upsub: ['data/volc_%s','rate']   # thickness / duration (m/yr)\n" % name
    s += ("    volcanic: ['data/volc_%s','th']   # thickness (m) emplaced over the event\n"
          "    volcanic_density: %s.\n" % (name, r["density_kg_m3"]))
    if mode == "composition":
        k = KEYS[name]
        s += ("    volcanic_lithology: %s\n"
              "    volcanic_K: %s          # erodibility multiplier of the rock in place\n"
              "    volcanic_class: %d\n"
              "    volcanic_pool: %s   # weatherable silica, magnesium per m3 of rock\n"
              % (k["lithology"], k["K"], k["cls"], k["pool"]))
    return s

for tag in ("upsub", "volcanic", "composition"):
    evs = "".join(event(n, r, tag) for n, r in events)
    with open("input-%s.yml" % tag, "w") as f:
        f.write(HEAD.format(tag=tag, events=evs,
                            extra=COMPOSITION if tag == "composition" else ""))
    print("input-%s.yml" % tag)
