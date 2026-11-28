# Global gravity currents

goSPL's optional marine gravity currents (hyperpycnal flows and turbidity currents) on
the global model of [`erodep_1My`](../erodep_1My) (a virtual planet at 251 Ma, 370,830
nodes, 1 Myr, marine deposition, global flexure), with dual lithology and stratigraphy
added. The run with gravity currents (`input-gravity.yml`) is compared with the same
model without them (`input-nogravity.yml`) and with them plus slope failure
(`input-failure.yml`).

1. Run `../erodep_1My/build_inputs.ipynb` (this example reuses its `vars_40` inputs).
2. `./run_all.sh` (three runs side by side, 4 ranks each; about 2 minutes each, see the
   run times below).
3. Open `view_Results.ipynb`: gravity budget, global maps, one margin, filled
   stratigraphic sections (fine fraction and depositional facies) across it, and
   the effect of slope failure.

**Run time** on 4 MPI ranks of a laptop (Apple M4 Max) with the goSPL of this branch (November 2026),
set-up and outputs included:

| Input | Nodes | Steps | Run time | Time per step |
|---|---:|---:|---:|---:|
| `input-failure.yml` | 370,830 | 20 | 1.9 min | 4.15 s |
| `input-gravity.yml` | 370,830 | 20 | 1.9 min | 4.14 s |
| `input-nogravity.yml` | 370,830 | 20 | 1.7 min | 3.83 s |


Needs a goSPL with the gravity-current module (the `environment.yml` of this branch
builds it). The regional example `Local-examples/gravity_currents` explains the module
in more detail.
