# External Solver Protocol (`job.json` → CLI → result JSON)

The workbench can hand a model to any external command-line solver and read
back a nodal scalar field for the 3D contour/slice renderer. This makes it
straightforward to connect Elmer, FEniCSx, or a custom C++/CUDA solver.

## 1. Exported job file

In **研究 (Study) → 外部求解器**, set the command and the `job.json` path, then
click **导出 job.json** (or **运行外部求解器**, which exports the job first).
If no mesh exists yet, the workbench generates one with the current preset.

`job.json` is UTF-8 pretty-printed JSON. Important fields:

| Field | Meaning |
| --- | --- |
| `format` | `"multifield-workbench-job"` |
| `version` | `1` |
| `result_file` | Absolute path where the solver should write its result JSON |
| `physics.kind` | `"heat_transfer"` or `"electrostatics"` |
| `physics.field`, `physics.unit` | `T`/`K` or `V`/`V` |
| `physics.equation` | Human-readable weak/strong form summary |
| `parameters` | Resolved parameter map (name → numeric value) |
| `geometry` | Resolved domains: type, centre, half extents/radius, material index, bbox |
| `project` | Full serializable project (parameters, materials, physics BCs, study settings) |
| `mesh.nodes` | `[[x, y, z], ...]` in metres, global node numbering |
| `mesh.tets` | `[[n0, n1, n2, n3], ...]` 4-node tetrahedra |
| `mesh.tet_domain` | Domain index for each tetrahedron |
| `mesh.boundary_faces` | `[{"nodes": [a,b,c], "boundary_id": id, "domain": d}, ...]` |
| `mesh.boundary_info` | Boundary id, domain, human name and area |
| `mesh.domains` | Domain names, material indices, node offsets |

Boundary ids follow `domain * 6 + bin + 1` for bins
`-X, +X, -Y, +Y, -Z, +Z` (1-based). Boundary conditions are stored in
`project.physics.heat.boundaries` / `project.physics.electro.boundaries`.
Source expressions may reference `x`, `y`, `z` and `parameters`.

## 2. Command line

The command is split like a shell command (single/double quotes supported).
Every occurrence of `{job}` in an argument is replaced by the absolute
`job.json` path. If no argument contains `{job}`, the job path is appended.

```text
python external/example_solver.py {job}
"C:\solvers\my_solver.exe" --job {job} --threads 4
```

The process runs without a console window on Windows and can be cancelled from
the UI (the child process is killed). Its stdout and stderr are streamed to the
**消息与收敛** panel prefixed with `[外部]` / `[外部 stderr]`.

## 3. Progress and message lines on stdout

The workbench accepts either plain text lines or JSON lines:

```text
PROGRESS 12 3.4e-02            # iteration, relative residual (optional 3rd token: max_iter)
PROGRESS iter=12 residual=3.4e-02 max_iter=500
LOG starting assembly
RESULT C:\path\to\result.json  # optional; defaults to `result_file` from job.json
ERROR something went wrong
```

Equivalent JSON lines:

```json
{"type":"progress","iter":12,"residual":0.034}
{"type":"log","message":"starting assembly"}
{"type":"result","path":"C:/path/to/result.json"}
```

Any other non-empty line is shown as a log line. `PROGRESS` lines feed the live
progress bar and the log-scale convergence plot.

## 4. Result JSON

By default the solver writes to the `result_file` path from `job.json` (the
workbench uses `<job-stem>.result.json` next to the job file). A `RESULT <path>`
line can point elsewhere; relative paths are resolved against the job directory.

```json
{
  "format": "comsolui-field-v1",
  "field": "T",
  "unit": "K",
  "values": [293.15, 294.02, 301.7, "..."],
  "stats": {"iterations": 30, "final_rel_residual": 1e-8, "time_ms": 42.0}
}
```

- `values` (required): one finite number per node, in the same order as
  `mesh.nodes` in `job.json`.
- `field`, `unit` (optional): override the displayed symbol/unit.
- `mesh` (optional): `{"nodes": [[x,y,z], ...], "tets": [[a,b,c,d], ...]}`.
  If present and different from the exported mesh, the workbench renders the
  returned mesh instead (boundary tags are then derived automatically). When
  omitted, the exported mesh is reused and all picking/boundary links work.
- `stats` (optional): displayed in the study panel.

When the process exits with code 0, the workbench reads this file and renders
the field using the active colormap, slice plane, probes and cut line.

## 5. Bundled example (protocol demo only)

`example_solver.py` is a standard-library-only Python script that produces a
smooth synthetic field. It is **not** a finite-element solver; it exists so the
full external pipeline can be verified immediately:

```text
python external/example_solver.py {job}
```

Replace `solve_heat` / `solve_electrostatics` with a real solver call (or write
a new solver that follows sections 3–4) for production use.
