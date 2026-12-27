#!/usr/bin/env python3
"""Example external solver for the Multiphysics Workbench CLI protocol.

This is a *protocol demonstration* written with the Python standard library
only. It reads the exported job.json, emits PROGRESS/LOG lines, and writes a
smooth synthetic scalar field to the result file so the workbench can exercise
its external-solver pipeline without installing a real FEM package.

Replace `solve_heat` / `solve_electrostatics` with a call to Elmer, FEniCSx,
or your own C++/CUDA solver to perform a real computation.

Usage:
    python external/example_solver.py path/to/job.json
"""

import json
import math
import os
import sys
import time


def emit(kind, message):
    print(f"{kind} {message}", flush=True)


def bbox(nodes):
    xs = [p[0] for p in nodes]
    ys = [p[1] for p in nodes]
    zs = [p[2] for p in nodes]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def solve_heat(job, nodes):
    params = job.get("parameters", {})
    t_base = float(params.get("T_base", params.get("T_amb", 293.15)))
    (x0, y0, z0), (x1, y1, z1) = bbox(nodes)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    span = max(x1 - x0, y1 - y0, 1e-12)
    sigma = 0.18 * span
    for x, y, z in nodes:
        # Smooth synthetic hot spot, intentionally unrelated to FEM accuracy.
        r2 = (x - cx) ** 2 + (y - cy) ** 2
        tz = (z - z0) / max(z1 - z0, 1e-12)
        yield t_base + 28.0 * math.exp(-r2 / (2.0 * sigma * sigma)) * (0.35 + 0.65 * tz)


def solve_electro(job, nodes):
    params = job.get("parameters", {})
    v0 = float(params.get("V0", 10.0))
    (x0, _, _), (x1, _, _) = bbox(nodes)
    for x, _, _ in nodes:
        yield v0 * (x - x0) / max(x1 - x0, 1e-12)


def main():
    if len(sys.argv) < 2:
        emit("ERROR", "usage: example_solver.py <job.json>")
        return 2
    job_path = sys.argv[1]
    with open(job_path, "r", encoding="utf-8") as fh:
        job = json.load(fh)
    kind = job.get("physics", {}).get("kind", "heat_transfer")
    nodes = job.get("mesh", {}).get("nodes", [])
    if not nodes:
        emit("ERROR", "job.json contains no mesh.nodes")
        return 1
    emit("LOG", f"loaded {len(nodes)} nodes, physics={kind}")
    emit("LOG", "this is the bundled protocol demo; replace with your real solver")

    if kind == "electrostatics":
        field, unit = "V", "V"
        generator = solve_electro(job, nodes)
    else:
        field, unit = "T", "K"
        generator = solve_heat(job, nodes)

    values = []
    total = len(nodes)
    started = time.time()
    for idx, value in enumerate(generator):
        values.append(value)
        if idx % max(1, total // 24) == 0:
            step = 1 + (idx * 24) // max(1, total)
            residual = max(1e-9, 10.0 ** (-0.32 * step))
            emit("PROGRESS", f"{step} {residual:.6e}")
    for step in range(26, 31):
        time.sleep(0.01)
        emit("PROGRESS", f"{step} {10.0 ** (-0.32 * step):.6e}")

    result_path = job.get("result_file") or os.path.splitext(job_path)[0] + ".result.json"
    result = {
        "format": "comsolui-field-v1",
        "field": field,
        "unit": unit,
        "values": [round(v, 9) for v in values],
        "stats": {
            "iterations": 30,
            "final_rel_residual": 1.0e-8,
            "time_ms": (time.time() - started) * 1000.0,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(result_path)), exist_ok=True)
    with open(result_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh)
    emit("RESULT", result_path)
    emit("LOG", f"wrote synthetic field to {result_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
