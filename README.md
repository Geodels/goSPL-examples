# goSPL-examples 

_Series of examples to illustrate the functionalities of goSPL._

**goSPL** (short for ``Global Scalable Paleo Landscape Evolution``) is an open source, GPL-licensed library providing a scalable parallelised Python-based numerical model to simulate landscapes and basins reconstruction at global scale. goSPL is developed by the `EarthCodeLab Group <https://earthcolab.org>`_ at the University of Sydney.

![gospl](https://github.com/Geodels/gospl/blob/master/docs/images/earth.png?raw=true)


[![DOI](https://joss.theoj.org/papers/10.21105/joss.02804/status.svg)](https://doi.org/10.21105/joss.02804)
[![Docs](https://readthedocs.org/projects/gospl/badge/?version=feat-gravity-carbonates-karst)](https://gospl.readthedocs.io/en/feat-gravity-carbonates-karst/)
[![Docker](https://img.shields.io/docker/v/geodels/gospl-examples?sort=semver&logo=docker&logoColor=white&label=Docker%20Hub)](https://hub.docker.com/r/geodels/gospl-examples)
[![Image size](https://img.shields.io/docker/image-size/geodels/gospl-examples/latest?logo=docker&logoColor=white&label=image%20size)](https://hub.docker.com/r/geodels/gospl-examples)
[<img src="https://github.com/codespaces/badge.svg" alt="Open in GitHub Codespaces" height="20">](https://codespaces.new/Geodels/goSPL-examples)

Full docs are available at: https://gospl.readthedocs.io/en/feat-gravity-carbonates-karst/

## Versions: branches and tags

goSPL-examples follows goSPL's versions:

| goSPL-examples | goSPL | Install |
|---|---|---|
| `dev` branch | `dev` branch, unreleased | [`environment.yml`](environment.yml) builds goSPL from the goSPL `dev` branch |
| `main` branch | latest release | `environment.yml` pins the goSPL conda package |
| tag `vYYYY.M.D` | release `vYYYY.M.D` | the environment of that tag |

Each goSPL release has a goSPL-examples tag with **the same name**: to run the examples that match the goSPL you have installed, check out that tag (for example `git checkout v2026.7.14`). The two oldest tags, `2026.06.08` and `2026.6.13`, predate this convention and have no `v` prefix. At each release, `dev` is merged into `main`, `environment.yml` is pinned to the new release, and `main` is tagged with the goSPL release name.

Between releases, the `dev` branch needs goSPL `dev`: some examples use options that are not in a release yet (`hillslope_channels`: `diffusion: channelQ`; `plate_mvt`: `domain: interp_remap`; the groundwater-geochemistry examples). The Docker image is built from release tags only, so it carries the latest release, not `dev`.

## Installation via mamba / micromamba

We strongly recommend **`mamba`** or **`micromamba`** over plain `conda`: they use the fast `libsolv` resolver and reliably solve goSPL's heavy MPI/geospatial stack (the classic conda solver can stall or crash on it).

```bash
# with mamba
mamba env create -f environment.yml
mamba activate gospl-smoke

# or with micromamba (no base install needed)
micromamba create -f environment.yml
micromamba activate gospl-smoke
```

> Plain `conda env create -f environment.yml` also works *if* you first enable the libmamba solver (`conda install -n base conda-libmamba-solver && conda config --set solver libmamba`); otherwise the classic solver may fail on this environment.

Here for more [details](#detailed-conda-installation).

## Installation via Docker

The [`geodels/gospl-examples`](https://hub.docker.com/r/geodels/gospl-examples) image packages the full `gospl-smoke` conda environment (goSPL, PETSc, GMT, VTK, JupyterLab) and is the recommended way to run the examples without a local conda install.

> **How the image is built.** The image is built automatically from [`environment.yml`](environment.yml) (via `mamba`) by the [`Build and push Docker image`](.github/workflows/docker-build.yml) GitHub Actions workflow and pushed to Docker Hub on every release tag or manual trigger. Two repository secrets are required: `DOCKERHUB_USERNAME` (a Docker Hub account with push access to `geodels/gospl-examples`) and `DOCKERHUB_TOKEN` (a Read & Write personal access token for that account, generated under Account Settings → Personal access tokens on Docker Hub).

##### Pulling the image

Once you have installed Docker on your system, pull the examples image:

```bash
docker pull geodels/gospl-examples:latest
```

> **Apple Silicon (M1/M2/M3) users.** The image is published as a multi-arch manifest with **native `linux/arm64`** and `linux/amd64` builds, so a plain `docker pull` automatically selects the arm64 image on Apple Silicon — no `--platform` flag and no Rosetta emulation needed. Running the native arm64 image is **much faster** than forcing the amd64 image under emulation, so avoid adding `--platform linux/amd64` on Apple Silicon. You can confirm you got the native build with:
>
> ```bash
> docker run --rm geodels/gospl-examples:latest python -c "import platform; print(platform.machine())"
> # expect: aarch64 on Apple Silicon, x86_64 on Intel
> ```

##### Starting the container from a terminal

Clone this repository and start the container, mounting it at `/work`:

```bash
git clone https://github.com/Geodels/goSPL-examples.git
cd goSPL-examples
docker run -it --rm -p 8888:8888 -v "$PWD":/work geodels/gospl-examples:latest
```

> **Apple Silicon users:** no `--platform` flag is needed — Docker pulls the native `linux/arm64` image automatically, which is significantly faster than amd64 emulation.

JupyterLab will start and print a `http://127.0.0.1:8888/lab?token=…` URL — open it in your browser. The full repository is visible under `/work` and the `gospl-smoke` environment is already active (no `conda activate` needed).

Depending on your operating system, you can configure Docker's resource allocation (CPUs, memory, swap, disk image size) to improve performance.

> Note that you can also use the Docker Desktop Dashboard to pull the image instead of the terminal.

### Running the examples with the `gospl-examples` image

The [`geodels/gospl-examples`](https://hub.docker.com/r/geodels/gospl-examples) image ships the `gospl-smoke` environment only (no notebooks), so you run it against a local clone of this repository mounted at `/work`:

```bash
git clone https://github.com/Geodels/goSPL-examples.git
cd goSPL-examples
docker pull geodels/gospl-examples:latest
docker run -it --rm -p 8888:8888 -v "$PWD":/work geodels/gospl-examples:latest
```

JupyterLab starts and prints a `http://127.0.0.1:8888/lab?token=…` URL in the terminal — open it in your browser. Every example in the repository is visible under `/work`. Beyond the one shown below, the repo bundles a range of local and global examples, each pairing a **pre-processing** notebook (`build_inputs.ipynb` / `model_setup.ipynb`) with a **post-processing** notebook (`view_Results.ipynb`) — working through them is the best way to get familiar with goSPL's capabilities, so browse the [examples catalog](#repository-structure) and pick any one.

Each example follows the same three stages:

1. **Build the inputs** — run all cells of the example's `build_inputs.ipynb` / `model_setup.ipynb` to generate the mesh and forcing files.
2. **Run the model** — open a terminal in JupyterLab (*File ▸ New ▸ Terminal*) and launch goSPL under MPI with the `gospl` command (below).
3. **Analyse the outputs** — run all cells of the example's `view_Results.ipynb` to remap and plot the results (these use the `gospl-*` post-processing tools — see [Post-processing with the `gospl-*` tools](#post-processing-with-the-gospl-tools)).

```bash
# step 2, inside the container — here the stratigraphic_record example
cd /work/Local-examples/stratigraphic_record
mpirun -np 4 gospl -i input-strati.yml
```

`gospl` is the console entry point installed with the package (equivalent to the old `python runModel.py`). The `gospl-smoke` environment is already on the `PATH` (no `conda activate` needed) and the MPI/libfabric TCP workaround is baked into the image. Change `-np 4` to the number of MPI ranks you want, and `-i` to the example's input file (add `-v` for verbose progress).

> **Performance — threading.** The image defaults BLAS/OpenMP threads to 1 (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`). goSPL gets its parallelism from MPI ranks (`mpirun -np N`), so single-threaded BLAS per rank avoids CPU oversubscription — leaving these unset lets every rank spawn one BLAS thread per core, which can make the container *much* slower than a native run. Set `-np` to the number of physical cores you want to use. For a non-MPI, single-process numpy/numba workload you can re-enable threading with e.g. `docker run -e OMP_NUM_THREADS=8 ...`. Also make sure Docker Desktop is allocated enough CPUs/RAM (Settings → Resources).

#### Quick end-to-end test (no notebook required)

The `stratigraphic_record` example ships its inputs (`inputs/gospl_mesh.npz`, `inputs/sealevel.csv`), so you can run goSPL headless to verify the whole stack in a single command:

```bash
docker run -it --rm -v "$PWD":/work geodels/gospl-examples:latest \
  bash -lc "cd /work/Local-examples/stratigraphic_record && mpirun -np 4 gospl -i input-strati.yml"
```

A successful run prints goSPL's per-step progress and writes its HDF5 outputs into the example folder, ready to be post-processed by `view_Results.ipynb`. (The `continental_flux` example needs its `build_inputs.ipynb` run first, because its mesh is generated from the `data/*.nc` files.)

<span id="detailed-conda-installation"></span>
## Detailed Conda installation

One of the simplest way to install not only goSPL, but required dependencies  is with [Anaconda](https://docs.continuum.io/anaconda/), a cross-platform (Linux, Mac OS X, Windows) Python distribution for data analytics and scientific computing.

> For **Windows users**, you will need to install Anaconda via the Windows Ubuntu Terminal from WSL. There are several articles on the web to do so (such as this [one](https://emilykauffman.com/blog/install-anaconda-on-wsl))

A full list of the packages available as part of the [Anaconda](https://docs.continuum.io/anaconda/) distribution can be found [here](https://docs.continuum.io/anaconda/packages/pkg-docs/).

Another advantage to installing Anaconda is that you don't need admin rights to install it. Anaconda can install in the user's home directory, which makes it trivial to delete Anaconda if you decide (just delete that folder).

After getting Anaconda installed, the user will have already access to some essential Python packages and will be able to install a functioning goSPL environment by following the directives below.

### Building goSPL-examples environment

The next step consists in downloading the conda environment for goSPL. A conda environment is like a virtualenv that allows you to install a specific flavor of Python and set of libraries. For the development version (`dev` branch, which builds goSPL `dev` from GitHub), download the ``environment.yml`` [file](https://raw.githubusercontent.com/Geodels/goSPL-examples/dev/environment.yml); for the latest release, take it from the `main` branch instead (replace `dev` by `main` in the links below). To do this you can use ``curl``:

```console
  curl https://raw.githubusercontent.com/Geodels/goSPL-examples/dev/environment.yml --output environment.yml
```

or ``wget`` command:

```console
  wget https://raw.githubusercontent.com/Geodels/goSPL-examples/dev/environment.yml
```

This will save the file locally under the same name as it was on github: ``environment.yml``.

Alternatively you can get it from your preferred web browser by clicking on the following link: [environment.yml](https://raw.githubusercontent.com/Geodels/goSPL-examples/dev/environment.yml) and saving it under the following name ``environment.yml``.

>  goSPL is not directly packaged as a [Conda](https://conda.pydata.org/docs/) library because some of its dependencies are not available via this installation. The use of the environment file however provides an easy installation approach.

Once the [environment.yml](https://raw.githubusercontent.com/Geodels/goSPL-examples/dev/environment.yml) file has been downloaded on your system. The following directives provide a step-by-step guide to create a local conda environment for goSPL.

Navigate to the directory containing the [environment.yml](https://raw.githubusercontent.com/Geodels/goSPL-examples/dev/environment.yml) file and create the environment with **`mamba`** (or **`micromamba`**) — these are much faster and more reliable than plain `conda` on goSPL's MPI/geospatial stack:

```console
    mamba env create -f environment.yml       # or:  micromamba create -f environment.yml
```

This will create an environment with the dependencies and packages required to run goSPL-examples.

To put your self inside this environment run::


```console
    mamba activate gospl-smoke                 # or:  micromamba activate gospl-smoke
```

To install other packages, jupyter for example::

```console
    mamba install jupyter
```

> If you only have `conda`, first enable the fast solver — `conda install -n base conda-libmamba-solver && conda config --set solver libmamba` — otherwise the classic solver can fail to resolve this environment.

After your environment has been activated, you can either use VS-code or jupyter for running those examples on your local computer. 

## Repository structure

Each example lives in its own folder and follows the same three-stage workflow:

1. **`build_inputs.ipynb`** / **`model_setup.ipynb`** — build the mesh and the forcing fields (elevation, rainfall, tectonics, sea level) and export them as the `.npz` / `netCDF` files goSPL reads.
2. **`gospl -i input-*.yml`** — run the model from its YAML configuration with the `gospl` console command, optionally under MPI (`mpirun -np N gospl -i input-*.yml`).
3. **`view_Results.ipynb`** — post-process the HDF5 outputs with the `gospl-*` tools (remap to a regular grid / NetCDF, extract elevation, erosion–deposition `erodep`, flow accumulation, per-basin flux, stratigraphy) and visualise the results.

Mesh-building helpers shared across examples live in [`shared_scripts/umeshFcts.py`](shared_scripts) (`ufcts`); the post-processing that used to sit in `shared_scripts` is now provided by goSPL's installed `gospl-*` console tools (see below).

### Global examples

| Example | What it demonstrates |
|---|---|
| [`continental_flux`](Global-examples/continental_flux) | Global continental erosion–deposition and sediment flux to the oceans over 1 Myr on a coastline-refined mesh. The 250 Ma paleo-bathymetry is cleaned before the mesh is saved (`scripts/clean_bathymetry.py`: spikes and holes down to -25 km removed, seafloor clipped at -6500 m). |
| [`erodep_1My`](Global-examples/erodep_1My) | Global 1 Myr run coupling stream-power erosion, marine deposition and flexural isostasy. |
| [`plate_mvt`](Global-examples/plate_mvt) | Global landscape evolution driven by horizontal plate motion (advection) together with vertical tectonics. |
| [`continental_geochem`](Global-examples/continental_geochem) | Global climate-zoned solute geochemistry: latitudinal provinces each shed a characteristic species (tropical iron/ferricrete, subtropical-arid carbonate/calcrete, temperate silica/silcrete) under temperature-driven (Arrhenius) weathering, with a capillary-fringe duricrust and per-basin / per-species dissolved-load delivery to the ocean. |
| [`provenance_through_time`](Global-examples/provenance_through_time) | Post-processing: sediment provenance on the `continental_geochem` run with a geological map that changes at every output (`gospl-provenance --maps`), where each rock's sediment goes and the budget of each rock through time, on the mesh and on NetCDF grids. No new simulation. |
| [`gravity_currents_global`](Global-examples/gravity_currents_global) | Gravity currents on the global `erodep_1My` model (1 Myr, dual lithology and stratigraphy added), with the fraction of each river's load computed from hyperpycnal floods: gravity budget, global maps of the deposits, one margin, and filled stratigraphic sections (fine fraction and facies) across it, compared with the same run without gravity currents. Reuses the `erodep_1My` inputs; needs goSPL with the gravity module. |
| [`carbonate_global`](Global-examples/carbonate_global) | A global carbonate system on the 250 Ma mesh of `continental_flux`: carbonate factories limited by a sea-surface temperature map, pelagic carbonate above the CCD and hemipelagic clay, wave energy from the zonal wind belts with coastal erosion, and the burial limited by the dissolved carbonate of the continental geochemistry (`carbonate_supply`). Four runs (reference, shallow CCD, waves, geochemistry), maps, zonal profiles, budgets, NetCDF export and stratigraphic sections. Needs goSPL with the gravity, carbonate and karst modules (`feat/gravity-carbonates-karst`). |

### Local examples

| Example | What it demonstrates |
|---|---|
| [`generate_2Dmesh`](Local-examples/generate_2Dmesh) | Building 2D unstructured (Voronoi / UGRID) meshes and goSPL input files, including from a GeoTIFF DEM. |
| [`flow_direction`](Local-examples/flow_direction) | Comparison of flow-routing schemes — single-flow (SFD), two-neighbour and multiple-flow-direction (MFD). |
| [`implicit_timestepping`](Local-examples/implicit_timestepping) | Sensitivity of the implicit solver to the time step Δt (500 yr → 5 kyr): stability versus accuracy. |
| [`hillslope_channels`](Local-examples/hillslope_channels) | Hillslope diffusion and river channels: with diffusion on every cell the channel steepness of an uplifted block grows as the mesh is refined (30 → 65 m at 200 → 50 m); `diffusion: channelQ` holds the river cells out of the diffusion and keeps it at U/K = 25 m at every resolution. |
| [`gravity_currents`](Local-examples/gravity_currents) | Marine gravity currents (hyperpycnal flows, turbidity currents) on the `dual_lithology` margin, with and without the `gravity:` block: part of the river load bypasses the shelf and the foresets and builds mixed bottomsets and finer lobes on the basin floor, beyond the clinoform wedge. Map views, strike and stratigraphic dip sections, and the per-step gravity budget. Needs goSPL with the gravity module (`feat/gravity-carbonates-karst`). |
| [`carbonate_terraces`](Local-examples/carbonate_terraces) | Carbonate reef terraces on a cross-shore strip under the Spratt & Lisiecki (2016) glacial sea level: stable, subsiding and uplifting coasts, the wave control and coastal erosion (with reef rubble), and the effect of the mesh resolution (50, 100, 200 m). Needs goSPL with the gravity, carbonate and karst modules (`feat/gravity-carbonates-karst`). |
| [`carbonate_atoll`](Local-examples/carbonate_atoll) | Darwin's sequence on a sinking volcanic island (fringing reef, barrier, atoll) and the control of the wave direction (one, two, eight directions, refraction), coastal erosion, a glacial sea level that drowns the atoll, and karst dissolution of the platform exposed at the lowstands. Needs goSPL with the gravity, carbonate and karst modules (`feat/gravity-carbonates-karst`). |
| [`mixed_carbonate_clastic`](Local-examples/mixed_carbonate_clastic) | A mixed carbonate-clastic margin: river deltas and carbonate platforms on the same shelf, carbonate production limited by the clastic deposition rate and by the turbidity of the river mud in transit, waves, coastal erosion and gravity currents; lithology sections and ParaView volumes. Needs goSPL with the gravity, carbonate and karst modules (`feat/gravity-carbonates-karst`). |
| [`escarpment_retreat`](Local-examples/escarpment_retreat) | Retreat of a rifted-margin escarpment under fluvial incision, hillslope diffusion, orographic rain and flexure. |
| [`glacial_erosion`](Local-examples/glacial_erosion) | Glacial erosion coupled with river/soil transport and critical-slope diffusion. |
| [`soil_generation`](Local-examples/soil_generation) | Soil production from bedrock weathering coupled with river transport and hillslope diffusion. |
| [`stratigraphic_record`](Local-examples/stratigraphic_record) | Building a passive-margin model that records stratigraphy, then extracting stratal architecture and a Wheeler (chronostratigraphic) chart. |
| [`dual_lithology`](Local-examples/dual_lithology) | Dual-lithology (coarse/fine) erosion–deposition with sediment-provenance tracking — attributes deposited sediment back to its source region. |
| [`groundwater_geochem`](Local-examples/groundwater_geochem) | Water table + capillary-fringe duricrust (erodibility armoring) + conservative solute geochemistry (two tracers: dissolution → transport → precipitation → river/ocean export). |
| [`ferricrete_inversion`](Local-examples/ferricrete_inversion) | Two-stage tropical laterite relief inversion: a broad iron ferricrete cuirasse blankets a wet plain (water table + capillary-fringe duricrust, *relative accumulation*), then base-level fall dissects it and the armoured divides are left standing as ferricrete-capped mesas (relief grows ~50 → ~570 m). |
| [`volcanic_field`](Local-examples/volcanic_field) | Volcanic units from a polygon file and a table emplaced during a run: as an uplift rate (`upsub`, no flexural load) against `volcanic` events that load the plate (67 m more subsidence under a 300 m basalt plateau at 1 Myr), then recorded as their own lithologies with their own in-place erodibility, provenance classes traced into the basin, and weathering chemistry (the basalt releases magnesium). Needs goSPL `feat/gravity-carbonates-karst`. |
| [`valley_ferricrete`](Local-examples/valley_ferricrete) | Absolute-accumulation valley ferricrete: the `discharge_gate` confines the crust to groundwater discharge zones (valley floors, footslopes) so it tracks the drainage network instead of blanketing the plain, while the un-precipitated dissolved iron is exported down the rivers — the lateral-accumulation counterpart to `ferricrete_inversion`. |

### Run times

Every input run on 4 MPI ranks of a laptop (Apple M4 Max) with the goSPL of this
branch (November 2026), one run at a time, set-up and outputs included. Each
example's README gives the time of each of its inputs. All 66 inputs take about
107 minutes.

| Example | Inputs | Nodes | Per input | All inputs |
|---|---:|---:|---:|---:|
| [`carbonate_global`](Global-examples/carbonate_global) | 4 | 473,582 | 4.2 to 6.7 min | 19.7 min |
| [`continental_flux`](Global-examples/continental_flux) | 1 | 473,582 | 1.5 min | 1.5 min |
| [`continental_geochem`](Global-examples/continental_geochem) | 1 | 473,582 | 4.6 min | 4.6 min |
| [`erodep_1My`](Global-examples/erodep_1My) | 1 | 370,830 | 1.5 min | 1.5 min |
| [`gravity_currents_global`](Global-examples/gravity_currents_global) | 3 | 370,830 | 1.7 to 1.9 min | 5.5 min |
| [`plate_mvt`](Global-examples/plate_mvt) | 1 | 658,605 | 1.2 min | 1.2 min |
| [`carbonate_atoll`](Local-examples/carbonate_atoll) | 8 | 23,064 | 2.3 to 2.7 min | 19.7 min |
| [`carbonate_terraces`](Local-examples/carbonate_terraces) | 9 | 676 to 8,935 | 0.5 to 1.6 min | 7.4 min |
| [`dual_lithology`](Local-examples/dual_lithology) | 2 | 52,805 | 0.7 to 0.9 min | 1.7 min |
| [`escarpment_retreat`](Local-examples/escarpment_retreat) | 2 | 104,449 | 0.9 to 1.4 min | 2.3 min |
| [`ferricrete_inversion`](Local-examples/ferricrete_inversion) | 1 | 32,761 | 3.3 min | 3.3 min |
| [`flow_direction`](Local-examples/flow_direction) | 3 | 288,467 | 0.8 to 1.5 min | 3.6 min |
| [`glacial_erosion`](Local-examples/glacial_erosion) | 1 | 228,573 | 0.5 min | 0.5 min |
| [`gravity_currents`](Local-examples/gravity_currents) | 3 | 52,805 | 0.7 to 0.8 min | 2.4 min |
| [`groundwater_geochem`](Local-examples/groundwater_geochem) | 1 | 228,573 | 1.7 min | 1.7 min |
| [`hillslope_channels`](Local-examples/hillslope_channels) | 6 | 10,201 to 160,801 | 0.2 to 0.9 min | 3.0 min |
| [`implicit_timestepping`](Local-examples/implicit_timestepping) | 4 | 290,007 | 0.3 to 0.6 min | 1.6 min |
| [`mixed_carbonate_clastic`](Local-examples/mixed_carbonate_clastic) | 7 | 47,672 | 1.3 to 2.8 min | 15.5 min |
| [`soil_generation`](Local-examples/soil_generation) | 1 | 228,573 | 0.6 min | 0.6 min |
| [`stratigraphic_record`](Local-examples/stratigraphic_record) | 3 | 47,672 | 0.5 to 0.7 min | 1.8 min |
| [`valley_ferricrete`](Local-examples/valley_ferricrete) | 1 | 32,761 | 3.0 min | 3.0 min |
| [`volcanic_field`](Local-examples/volcanic_field) | 3 | 30,351 | 1.0 to 3.3 min | 5.3 min |

## Running via GitHub Codespaces

For a zero-install option, this repo has a [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) that builds the same `gospl-smoke` environment straight from the [`Dockerfile`](Dockerfile) and launches JupyterLab automatically — no local Docker or conda needed.

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/Geodels/goSPL-examples)

> **Billing.** Codespaces usage here is billed to the account that creates the codespace (not the `Geodels` org), using that account's own included quota/plan — this repo doesn't have organization-level prebuilds or spending configured.

##### Starting a Codespace

Click the badge above, or from the repo's green **Code** button choose the **Codespaces** tab → **Create codespace on main**. GitHub builds the container (a few minutes on first launch — the `mamba env create` step is the same one described under [Installation via Docker](#installation-via-docker)) and opens a browser-based VS Code with the repo mounted at `/work`.

> **First-launch time.** Codespaces builds the container directly from the [`Dockerfile`](Dockerfile) on every fresh launch — there's no prebuild caching on this repo, so expect the full `mamba env create` solve (several minutes, same as the first `docker pull`/build described under [Installation via Docker](#installation-via-docker)) before JupyterLab is reachable. Once created, a given Codespace can be **stopped and restarted** without re-running the build (see the stopping/costs note further below), so this wait is only on first creation, not every time you resume.

Once the container is running, JupyterLab is already active on port `8888` in the background, but it won't auto-open — you land directly in the Codespaces/VS Code interface. To use JupyterLab, open the **Ports** tab (bottom panel), find port `8888`, and click the globe icon to open it in a browser; the `http://.../lab?token=…` URL (with token) is available there or in the container log if you'd rather copy it directly (View ▸ Output).

The `gospl-smoke` environment is already active — same as the Docker image, no `conda activate` needed — and every example is visible under `/work`. Follow the same three-stage workflow described in [Running goSPL-examples](#running-gospl-examples): build inputs, run `gospl` under MPI from a terminal, then post-process in `view_Results.ipynb`.

> **Compute.** `hostRequirements` in the devcontainer requests a 4-core / 8GB machine. Free/personal GitHub accounts may be capped at smaller machine types regardless — check your Codespaces billing plan if launches get capped to 2 cores, since some of the global examples are memory-hungry.

> **Stopping / costs.** Codespaces bill by compute-hour while running. Stop the Codespace from the [codespace list](https://github.com/codespaces) (or it auto-suspends after a period of inactivity) to avoid unnecessary usage.

## Running goSPL-examples

The examples target the goSPL version given by [`environment.yml`](environment.yml): goSPL `dev` on the `dev` branch, the latest release on `main` and on each tag (see [Versions](#versions-branches-and-tags)) and consist of simple local and global models that illustrate the main capabilities of the code. If you are new to goSPL, start with the local example [`stratigraphic_record`](Local-examples/stratigraphic_record) and the global example [`continental_flux`](Global-examples/continental_flux).

A typical run, from an activated environment, builds the inputs in the relevant notebook, then launches the model from a terminal with the `gospl` command, and finally post-processes the outputs in `view_Results.ipynb`:

```bash
mamba activate gospl-smoke          # or: micromamba activate gospl-smoke
cd Local-examples/stratigraphic_record
mpirun -np 4 gospl -i input-strati.yml
```

`gospl` is the console entry point installed with the package. Replace `4` with the number of MPI processes to use and `input-strati.yml` with the example's input file. Add `-v` for verbose output; `gospl --help` lists all options (`--log`, `--profile`, `--version`).

<span id="post-processing-with-the-gospl-tools"></span>
### Post-processing with the `gospl-*` tools

Installing goSPL also installs a set of console commands for post-processing the HDF5 outputs — these are what the `view_Results.ipynb` notebooks call under the hood, and they can also be run standalone from a terminal. Append `--help` to any of them for the full option list.

| Command | Purpose & example |
|---|---|
| `gospl-grid` | Remap goSPL outputs onto a regular grid / NetCDF (elevation, `erodep`, flow accumulation, chi, and any other output field such as `carbProd` or `waveE`; flat or longitude-latitude grids). From Python: `gospl.analyse.gridexport.to_netcdf`. <br>`gospl-grid --h5dir out/h5 --mesh mesh.npz --out surface.nc` |
| `gospl-section` | Stratigraphic cross-sections, depth slices, synthetic wells and Wheeler (chronostratigraphic) diagrams, on flat and global meshes, coloured by deposition elevation, thickness, porosity, age, facies, provenance, sand/mud, or (with several lithologies) the dominant lithology (`lithologies`: river sand and mud, carbonate sand and mud, reef) and the carbonate share (`carbonate`). <br>`gospl-section --h5dir out/h5 --mesh mesh.npz --kind cross --along y --at 50000 --color-by lithologies --out section.pdf` |
| `gospl-strata-volume` | Export the stratigraphy as a 3-D volume of prisms for ParaView (one VTU per output, or the last one), with per-layer thickness, elevation, porosity, and the fraction of every lithology, the dominant one and the carbonate share (`--field lithologies`) or the provenance (`--field provenance`). <br>`gospl-strata-volume --h5dir out/h5 --outdir strata --field lithologies` (with MPI: `mpirun -np 4 gospl-strata-volume ...`) |
| `gospl-vtu` | Write a run as one merged `.vtu` file per output step on its input mesh (every field or a chosen list), plus a `.pvd` collection for ParaView, to hand a run to another program or a colleague. <br>`gospl-vtu --mesh mesh.npz --h5dir out/h5 --name "{myr:g}.vtu" --outdir out_vtu` |
| `gospl-catchment` | Per-basin water and sediment outflow from a gridded NetCDF. <br>`gospl-catchment -i surface.nc -o catchments.nc` |
| `gospl-provenance` | Sediment-provenance attribution (source rocks → deposits) after a run: per-node source mix, transport distance, per-class budget, optional per-basin shares and NetCDF grids. The source map can change through time (one map per output step from NetCDF grids or mesh arrays, `--maps`). <br>`gospl-provenance --mesh-npz mesh.npz:v --cells mesh.npz:c --h5dir out/h5 --steps 0:50 --source source.npz:rock`, or `... --maps "geology/geol_*.nc" --map-var rock --grid 0.25 --out-prefix prov/rocks` |
| `gospl-ela` | Equilibrium-line-altitude (ELA) field from a temperature map. <br>`gospl-ela --temperature temp.npz` |
| `gospl-inspect` | Quick look at a run: field ranges per output, the volume budget, the in-model sediment sources (carbonate, pelagic rain, coastal erosion, gravity currents), a comparison with another run, or the per-step `--summary` file (solver events, budgets of the carbonate, pelagic, gravity, karst and coastal-erosion steps). <br>`gospl-inspect out --budget`, `gospl-inspect out --compare other_out`, `gospl-inspect --summary run.jsonl` |
