"""
Synthetic geological maps for the provenance_through_time example: one regular
0.5 degree NetCDF grid per output of the continental_geochem run (11 outputs, every
100 kyr), written to geology/geol_<step>.nc with a variable `rock` (lithology
code). They stand for a series of reconstructed geological maps (e.g. from a
plate-reconstruction tool), one per time slice:

- code 10, sedimentary cover: everywhere not covered by the units below;
- code 20, volcanic arc: a band of longitude that drifts 6 degrees east per map;
- code 30, crystalline basement: exhumed where the initial topography is high,
  its threshold lowered at each map (it spreads down the flanks);
- code 40, granite plutons: three bodies whose radius grows at each map;
- no data (NaN) below sea level, as on a real geological map: the sea floor
  that the run erodes becomes the tool's "other" class.

Any real map series (NetCDF grids, or arrays on the mesh) is used the same way.

    python make_rock_maps.py
"""
import os

import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
MESH = os.path.join(HERE, "..", "continental_flux", "vars_25_80", "mesh.npz")
OUT = os.path.join(HERE, "geology")
NMAPS = 11
PLUTONS = [(-120.0, 45.0), (100.0, 35.0), (-60.0, -20.0)]   # lon, lat (degrees)


def main():
    os.makedirs(OUT, exist_ok=True)
    lon = np.arange(-179.75, 180.0, 0.5)
    lat = np.arange(-89.75, 90.0, 0.5)
    LON, LAT = np.meshgrid(lon, lat)

    # initial topography of the run sampled on the grid (nearest mesh node)
    from scipy.spatial import cKDTree
    m = np.load(MESH)
    v, z = m["v"], m["z"]
    r = np.linalg.norm(v, axis=1)
    vlat = np.degrees(np.arcsin(v[:, 2] / r))
    vlon = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    def xyz(lo, la):
        lo, la = np.radians(lo), np.radians(la)
        return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    _, idx = cKDTree(xyz(vlon, vlat)).query(xyz(LON.ravel(), LAT.ravel()))
    topo = z[idx].reshape(LON.shape)

    G = xyz(LON.ravel(), LAT.ravel())
    for s in range(NMAPS):
        rock = np.full(LON.shape, 10.0)                                  # cover
        arc = (np.mod(LON - (-150.0 + 6.0 * s) + 180.0, 360.0) - 180.0)
        rock[np.abs(arc) < 12.0] = 20.0                                  # drifting arc
        rock[topo > 1500.0 - 80.0 * s] = 30.0                            # exhumed basement
        for plon, plat in PLUTONS:                                       # growing plutons
            q = xyz(np.array([plon]), np.array([plat]))[0]
            d = np.degrees(np.arccos(np.clip((G * q).sum(axis=1), -1.0, 1.0))).reshape(LON.shape)
            rock[d < 3.0 + 1.5 * s] = 40.0
        rock[topo < 0.0] = np.nan                                        # no data offshore
        xr.Dataset({"rock": (("lat", "lon"), rock, {"long_name": "lithology code"})},
                   coords={"lon": lon, "lat": lat}).to_netcdf(
            os.path.join(OUT, "geol_%02d.nc" % s))
    print("wrote %d maps in %s" % (NMAPS, OUT))


if __name__ == "__main__":
    main()
