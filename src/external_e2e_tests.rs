//! Real-binary end-to-end verification tests for external tools:
//! - Gmsh (parametric .geo meshing + STEP CAD unit-closed-loop import + FEM solve on Gmsh mesh)
//! - CalculiX `ccx` (uniaxial tension & P2 cantilever eigenfrequency vs analytical benchmarks)
//! - OpenFOAM (`simpleFoam` laminar & kOmegaSST RANS + `pimpleFoam` transient duct flow end-to-end)
//! - Elmer (`ElmerSolver` 1D steady heat conduction vs internal FEM, auto-skipped if not installed)
//!
//! Each test probes for the corresponding binary via the crate's own finder and skips cleanly
//! when that tool is not installed in the host environment.

use crate::calculix::{find_calculix_solver, spawn_calculix_solver, write_calculix_case, CalculixOptions};
use crate::fem::benchmarks::{bnd_by_tag, box_project};
use crate::fem::{solve_case, CaseSolution, SolverMsg};
use crate::geometry::resolve_features;
use crate::gmsh::{find_gmsh_binary, run_gmsh_mesher, GmshOptions, GmshSource};
use crate::mesh::{generate_mesh, MeshData};
use crate::model::{
    evaluate_project_parameters, ElementOrder, FluidBc, FluidBcKind,
    HeatBc, HeatBcKind, MeshPreset, PhysicsKind, Project, SolidBc, SolidBcKind, StudyKind,
};
use crate::openfoam::{
    find_openfoam_solver, openfoam_solver_name, spawn_openfoam_solver, write_openfoam_case,
    OpenFoamOptions, OpenFoamTurbulence,
};
use crate::sif::{find_elmer_solver, spawn_elmer_solver, write_elmer_case_with_options, ElmerExportOptions};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .filter(|v| !v.is_empty())
            .map(|v| std::env::current_dir().expect("resolve Cargo target directory").join(v))
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target"))
            .join("e2e_tmp");
        let dir = base.join(format!(
            "pc_e2e_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp e2e dir");
        Self(dir)
    }
}
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn collect_cases(rx: std::sync::mpsc::Receiver<SolverMsg>) -> Result<Vec<Arc<CaseSolution>>, String> {
    let mut cases = Vec::new();
    let mut logs = Vec::new();
    for msg in rx {
        match msg {
            SolverMsg::CaseDone { solution, .. } => cases.push(solution),
            SolverMsg::Failed { message } => {
                let tail: String = logs.iter().rev().take(25).rev().cloned().collect::<Vec<_>>().join("
");
                return Err(if tail.is_empty() { message } else { format!("{message}
--- solver log tail ---
{tail}") });
            }
            SolverMsg::Cancelled => return Err("solver cancelled".into()),
            SolverMsg::Finished { .. } => break,
            SolverMsg::Log(line) => logs.push(line),
            SolverMsg::Progress { .. } => {}
        }
    }
    Ok(cases)
}

fn require_external_solvers() -> bool {
    std::env::var("PHYSICSCRAFT_REQUIRE_EXTERNAL_SOLVERS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes"))
        .unwrap_or(false)
}

fn resolve_solver_or_skip(name: &str, res: Result<String, String>) -> Option<String> {
    match res {
        Ok(bin) => Some(bin),
        Err(err) => {
            if require_external_solvers() {
                panic!(
                    "PHYSICSCRAFT_REQUIRE_EXTERNAL_SOLVERS is set, but `{name}` binary was not found: {err}"
                );
            }
            eprintln!("[skip] {name} binary not installed; skipping E2E ({err})");
            None
        }
    }
}

fn boundary_by_extreme_x(mesh: &MeshData, pick_max: bool) -> u32 {
    let avg_x = |bid: u32| -> f64 {
        let (mut s, mut c) = (0.0, 0usize);
        for bf in mesh.boundary_faces.iter().filter(|f| f.boundary_id == bid) {
            s += (mesh.nodes[bf.tri[0] as usize][0]
                + mesh.nodes[bf.tri[1] as usize][0]
                + mesh.nodes[bf.tri[2] as usize][0])
                / 3.0;
            c += 1;
        }
        assert!(c > 0, "boundary {bid} has no faces");
        s / c as f64
    };
    if pick_max {
        mesh.boundaries
            .iter()
            .max_by(|a, b| avg_x(a.id).total_cmp(&avg_x(b.id)))
            .expect("mesh must have boundaries")
            .id
    } else {
        mesh.boundaries
            .iter()
            .min_by(|a, b| avg_x(a.id).total_cmp(&avg_x(b.id)))
            .expect("mesh must have boundaries")
            .id
    }
}

#[test]
fn e2e_gmsh_parametric_meshing_step_cad_units_and_fem_solve() {
    let Some(gmsh_bin) = resolve_solver_or_skip("gmsh", find_gmsh_binary("")) else {
        return;
    };
    let tmp = TempDirGuard::new("gmsh");

    // 1. Parametric 3D box meshed by real Gmsh
    let mut p = box_project("0.20", "0.08", "0.04", PhysicsKind::HeatTransfer, MeshPreset::Coarser);
    p.physics.heat.domain_sources.clear();
    p.materials[0].k = "100.0".into();
    let params = evaluate_project_parameters(&p).0;
    let opts = GmshOptions {
        gmsh_bin_override: gmsh_bin.clone(),
        ..GmshOptions::default()
    };
    let (mesh, msh_path, _warnings) =
        run_gmsh_mesher(&p, &params, &tmp.0, &opts).expect("real gmsh parametric meshing failed");
    assert!(msh_path.exists(), "generated .msh file must exist");
    assert!(mesh.nodes.len() >= 8 && !mesh.tets.is_empty(), "mesh must contain nodes and tets");
    let ext = mesh.bbox.extents();
    assert!(
        (ext.x - 0.20).abs() < 1e-3 && (ext.y - 0.08).abs() < 1e-3 && (ext.z - 0.04).abs() < 1e-3,
        "Gmsh parametric box extents mismatch: got ({:.4}, {:.4}, {:.4})",
        ext.x, ext.y, ext.z
    );
    assert_eq!(mesh.boundaries.len(), 6, "box should yield 6 feature-angle boundary groups");

    // Find -X and +X boundary IDs by face centroid X coordinate and solve 1D linear conduction on Gmsh mesh
    let mut bx0 = 0u32;
    let mut bx1 = 0u32;
    for b in &mesh.boundaries {
        let mut x_sum = 0.0;
        let mut cnt = 0usize;
        for bf in &mesh.boundary_faces {
            if bf.boundary_id == b.id {
                x_sum += (mesh.nodes[bf.tri[0] as usize][0]
                    + mesh.nodes[bf.tri[1] as usize][0]
                    + mesh.nodes[bf.tri[2] as usize][0])
                    / 3.0;
                cnt += 1;
            }
        }
        let x_avg = x_sum / cnt.max(1) as f64;
        if (x_avg + 0.10).abs() < 1e-3 {
            bx0 = b.id;
        } else if (x_avg - 0.10).abs() < 1e-3 {
            bx1 = b.id;
        }
    }
    assert!(bx0 > 0 && bx1 > 0, "failed to locate -X/+X boundaries on Gmsh mesh");
    p.physics.heat.boundaries = vec![
        HeatBc {
            id: 1,
            boundary: bx0,
            kind: HeatBcKind::Temperature,
            value: "300".into(),
            h: "0".into(),
            t_inf: "0".into(),
            selection: None,
            named_selection_id: None,
        },
        HeatBc {
            id: 2,
            boundary: bx1,
            kind: HeatBcKind::Temperature,
            value: "400".into(),
            h: "0".into(),
            t_inf: "0".into(),
            selection: None,
            named_selection_id: None,
        },
    ];
    let features = resolve_features(&p, &params).unwrap();
    let (res, stats, _) =
        solve_case(&p, &params, &mesh, &features, &AtomicBool::new(false), &mut |_, _, _| {})
            .expect("FEM solve on Gmsh mesh failed");
    assert!(stats.converged, "FEM solve on Gmsh mesh did not converge");
    assert_eq!(res.values.len(), mesh.nodes.len(), "Gmsh FEM result length mismatch");
    assert!(res.values.iter().all(|v| v.is_finite()), "Gmsh FEM result contains non-finite values");
    // Analytical linear profile T(x) = 350 + 500*x
    let max_err = mesh
        .nodes
        .iter()
        .enumerate()
        .map(|(i, pt)| (res.values[i] - (350.0 + 500.0 * pt[0])).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_err < 1e-2,
        "1D linear conduction on Gmsh mesh should match exact T(x) within 0.01 K, got max_err={max_err:.4e}"
    );

    // 2. STEP CAD unit round-trip: export a 100mm x 50mm x 20mm STEP file via Gmsh (in mm)
    // and verify our CAD import pipeline converts it cleanly to metres (0.10 x 0.05 x 0.02 m).
    let step_geo = tmp.0.join("make_step.geo");
    let step_file = tmp.0.join("block_mm.step");
    std::fs::write(
        &step_geo,
        format!(
            "SetFactory(\"OpenCASCADE\");\nGeometry.OCCTargetUnit = \"MM\";\nBox(1) = {{0, 0, 0, 100, 50, 20}};\nSave \"{}\";\n",
            step_file.to_string_lossy().replace('\\', "/")
        ),
    )
    .unwrap();
    let st = std::process::Command::new(&gmsh_bin)
        .args(["-0", step_geo.to_str().unwrap()])
        .output()
        .expect("run gmsh to create test STEP");
    assert!(
        st.status.success() && step_file.exists(),
        "failed to create STEP fixture: {}",
        String::from_utf8_lossy(&st.stderr)
    );

    let cad_dir = tmp.0.join("cad_out");
    std::fs::create_dir_all(&cad_dir).unwrap();
    let cad_opts = GmshOptions {
        gmsh_bin_override: gmsh_bin,
        source: GmshSource::CadFile(step_file),
        target_size: Some(0.025),
        ..GmshOptions::default()
    };
    let (cad_mesh, _, _) =
        run_gmsh_mesher(&p, &params, &cad_dir, &cad_opts).expect("real gmsh STEP CAD meshing failed");
    let cext = cad_mesh.bbox.extents();
    assert!(
        (cext.x - 0.10).abs() < 2e-3 && (cext.y - 0.05).abs() < 2e-3 && (cext.z - 0.02).abs() < 2e-3,
        "STEP mm->m unit conversion failed: expected (0.10, 0.05, 0.02) m, got ({:.4}, {:.4}, {:.4})",
        cext.x, cext.y, cext.z
    );
}

#[test]
fn e2e_gmsh_step_preserves_native_volume_surface_curve_groups() {
    let Some(gmsh_bin) = resolve_solver_or_skip("gmsh", find_gmsh_binary("")) else {
        return;
    };
    let tmp = TempDirGuard::new("gmsh_step_topo");
    let step_geo = tmp.0.join("split_box.geo");
    let step_file = tmp.0.join("split_box.step");
    std::fs::write(
        &step_geo,
        format!(
            "SetFactory(\"OpenCASCADE\");\n\
             Geometry.OCCTargetUnit = \"M\";\n\
             Box(1) = {{0, 0, 0, 0.05, 0.04, 0.03}};\n\
             Box(2) = {{0.05, 0, 0, 0.05, 0.04, 0.03}};\n\
             Coherence;\n\
             Save \"{}\";\n",
            step_file.to_string_lossy().replace('\\', "/")
        ),
    )
    .unwrap();
    let st = std::process::Command::new(&gmsh_bin)
        .args(["-0", step_geo.to_str().unwrap()])
        .output()
        .expect("run gmsh to create split-box STEP");
    assert!(
        st.status.success() && step_file.exists(),
        "failed to create split-box STEP fixture: {}",
        String::from_utf8_lossy(&st.stderr)
    );

    let p = box_project("0.10", "0.04", "0.03", PhysicsKind::HeatTransfer, MeshPreset::Coarser);
    let params = evaluate_project_parameters(&p).0;
    let cad_dir = tmp.0.join("cad_out");
    std::fs::create_dir_all(&cad_dir).unwrap();
    let cad_opts = GmshOptions {
        gmsh_bin_override: gmsh_bin,
        source: GmshSource::CadFile(step_file),
        target_size: Some(0.02),
        ..GmshOptions::default()
    };
    let (cad_mesh, _, _) =
        run_gmsh_mesher(&p, &params, &cad_dir, &cad_opts).expect("real gmsh split STEP meshing failed");

    let vols = cad_mesh.topology.entities_of_dim(crate::topology::EntityDim::Domain);
    let surfs = cad_mesh.topology.entities_of_dim(crate::topology::EntityDim::Face);
    let curves = cad_mesh.topology.entities_of_dim(crate::topology::EntityDim::Edge);
    assert!(
        vols.len() >= 2 && vols.iter().all(|v| v.signature.native_tag.is_some()),
        "expected >= 2 native volumes from split STEP, got {}",
        vols.len()
    );
    assert!(
        surfs.len() >= 10 && surfs.iter().all(|s| s.signature.native_tag.is_some()),
        "expected >= 10 native surfaces (including coplanar split faces), got {}",
        surfs.len()
    );
    assert!(
        !curves.is_empty() && curves.iter().all(|c| c.signature.native_tag.is_some()),
        "expected native 1D curves from split STEP, got {}",
        curves.len()
    );
    let sels = cad_mesh.topology.native_group_selections();
    assert!(
        !sels.is_empty(),
        "native_group_selections should emit initial SelectionRule::NativeGroup entries"
    );
}

fn run_calculix_e2e(
    ccx_bin: &str,
    case_dir: &std::path::Path,
    project: &Project,
    params: &std::collections::HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: Arc<Vec<crate::geometry::ResolvedFeature>>,
    label: &str,
) -> Vec<Arc<CaseSolution>> {
    write_calculix_case(project, params, mesh, case_dir, &CalculixOptions::default())
        .unwrap_or_else(|e| panic!("write_calculix_case {label} failed: {e}"));
    let (tx, rx) = std::sync::mpsc::channel();
    spawn_calculix_solver(
        ccx_bin,
        case_dir,
        mesh.clone(),
        features,
        project.physics.kind,
        project.study.kind,
        project.mesh.element_order == ElementOrder::QuadraticP2,
        tx,
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap_or_else(|e| panic!("spawn_calculix_solver {label} failed: {e}"));
    let cases = collect_cases(rx)
        .unwrap_or_else(|e| panic!("real CalculiX {label} solve failed: {e}"));
    assert!(!cases.is_empty(), "CalculiX {label} returned no cases");
    cases
}

fn steel_solid_box(w: &str, d: &str, h: &str, order: ElementOrder, e_val: f64, nu: f64) -> Project {
    let mut p = box_project(w, d, h, PhysicsKind::SolidMechanics, MeshPreset::Coarser);
    p.mesh.element_order = order;
    p.materials[0].youngs_modulus = format!("{e_val}");
    p.materials[0].poisson_ratio = format!("{nu}");
    p.materials[0].rho = "7850".into();
    p
}

#[test]
fn e2e_calculix_uniaxial_tension_and_eigenfrequency_analytical() {
    let Some(ccx_bin) = resolve_solver_or_skip("ccx", find_calculix_solver("")) else {
        return;
    };
    let tmp = TempDirGuard::new("ccx");

    // 1. Uniaxial tension bar (free Poisson contraction via symmetry rollers)
    let (l, e_val, nu, sigma) = (0.10f64, 200e9f64, 0.30f64, 100e6f64);
    let mut p = steel_solid_box("0.10", "0.02", "0.02", ElementOrder::LinearP1, e_val, nu);
    let params = evaluate_project_parameters(&p).0;
    let features = Arc::new(resolve_features(&p, &params).unwrap());
    let mesh = generate_mesh(&p, &params).unwrap();
    p.physics.solid.boundaries = vec![
        SolidBc { id: 1, boundary: bnd_by_tag(&mesh, "-X"), kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
        SolidBc { id: 2, boundary: bnd_by_tag(&mesh, "-Y"), kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, true, false], selection: None, named_selection_id: None },
        SolidBc { id: 3, boundary: bnd_by_tag(&mesh, "-Z"), kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None, named_selection_id: None },
        SolidBc { id: 4, boundary: bnd_by_tag(&mesh, "+X"), kind: SolidBcKind::BoundaryLoad, values: [format!("{sigma}"), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
    ];

    let cases = run_calculix_e2e(&ccx_bin, &tmp.0.join("static"), &p, &params, &mesh, features, "static");
    assert_eq!(cases.len(), 1);
    let disp = cases[0].result.displacement.as_ref().expect("ccx displacement missing");
    assert_eq!(disp.len(), mesh.nodes.len());
    let (mut ux_sum, mut cnt) = (0.0, 0usize);
    for (i, pt) in mesh.nodes.iter().enumerate() {
        if (pt[0] - 0.5 * l).abs() < 1e-6 {
            ux_sum += disp[i][0];
            cnt += 1;
        }
    }
    assert!(cnt > 0, "uniaxial +X sample set must be non-empty");
    let ux_ccx = ux_sum / cnt as f64;
    let ux_exact = sigma * l / e_val;
    assert!(
        ((ux_ccx - ux_exact) / ux_exact).abs() < 0.02,
        "CalculiX uniaxial u_x={ux_ccx:.6e} vs exact={ux_exact:.6e}"
    );
    let vm = cases[0].result.von_mises.as_ref().expect("ccx von Mises missing");
    assert_eq!(vm.len(), mesh.nodes.len());
    let vm_avg = vm.iter().sum::<f64>() / vm.len() as f64;
    assert!(
        ((vm_avg - sigma) / sigma).abs() < 0.02,
        "CalculiX von Mises={vm_avg:.3e} vs exact={sigma:.3e}"
    );

    // 2. Eigenfrequency modal run with real ccx
    let mut p_eig = steel_solid_box("0.50", "0.05", "0.05", ElementOrder::QuadraticP2, e_val, nu);
    p_eig.study.kind = StudyKind::Eigenfrequency;
    p_eig.study.eigen_modes = 2;
    let params_e = evaluate_project_parameters(&p_eig).0;
    let features_e = Arc::new(resolve_features(&p_eig, &params_e).unwrap());
    let mesh_e = generate_mesh(&p_eig, &params_e).unwrap();
    p_eig.physics.solid.boundaries = vec![SolidBc {
        id: 1,
        boundary: bnd_by_tag(&mesh_e, "-X"),
        kind: SolidBcKind::FixedConstraint,
        values: ["0".into(), "0".into(), "0".into()],
        mask: [true, true, true],
        selection: None,
        named_selection_id: None,
    }];
    let eig_cases = run_calculix_e2e(&ccx_bin, &tmp.0.join("eigen"), &p_eig, &params_e, &mesh_e, features_e, "eigenfrequency");
    let f1 = eig_cases[0].result.eigenfrequency_hz.expect("eigenfrequency_hz missing");
    // Euler-Bernoulli 1st cantilever bending mode for 0.5 x 0.05 x 0.05 steel beam: ~163 Hz
    let i_y = 0.05f64 * 0.05f64.powi(3) / 12.0;
    let f1_eb = (1.8751f64.powi(2) / (2.0 * std::f64::consts::PI * 0.25))
        * (200e9 * i_y / (7850.0 * 0.05 * 0.05)).sqrt();
    assert!(
        ((f1 - f1_eb) / f1_eb).abs() < 0.10,
        "CalculiX P2 1st eigenfrequency {f1:.2} Hz vs Euler-Bernoulli {f1_eb:.2} Hz"
    );
}

fn run_openfoam_e2e(
    solver_bin: &str,
    case_dir: &std::path::Path,
    project: &Project,
    params: &std::collections::HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: Arc<Vec<crate::geometry::ResolvedFeature>>,
    opts: &OpenFoamOptions,
    label: &str,
) -> Vec<Arc<CaseSolution>> {
    let summary = write_openfoam_case(project, params, mesh, case_dir, opts)
        .unwrap_or_else(|e| panic!("write_openfoam_case {label} failed: {e}"));
    let (tx, rx) = std::sync::mpsc::channel();
    spawn_openfoam_solver(
        solver_bin,
        case_dir,
        mesh.clone(),
        features,
        project.physics.kind,
        project.study.kind,
        summary.rho,
        summary.max_steps,
        tx,
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap_or_else(|e| panic!("spawn_openfoam_solver {label} failed: {e}"));
    let cases = collect_cases(rx)
        .unwrap_or_else(|e| panic!("real OpenFOAM {label} solve failed: {e}"));
    assert!(!cases.is_empty(), "OpenFOAM {label} returned no cases");
    for case in &cases {
        let vel = case
            .result
            .velocity
            .as_ref()
            .unwrap_or_else(|| panic!("OpenFOAM {label} velocity missing"));
        let pres = case
            .result
            .pressure
            .as_ref()
            .unwrap_or_else(|| panic!("OpenFOAM {label} pressure missing"));
        assert_eq!(vel.len(), mesh.nodes.len(), "OpenFOAM {label} velocity length mismatch");
        assert_eq!(pres.len(), mesh.nodes.len(), "OpenFOAM {label} pressure length mismatch");
        assert!(
            vel.iter().all(|v| v[0].is_finite() && v[1].is_finite() && v[2].is_finite()),
            "OpenFOAM {label} velocity contains non-finite values"
        );
        assert!(
            pres.iter().all(|&pr| pr.is_finite()),
            "OpenFOAM {label} pressure contains non-finite values"
        );
    }
    cases
}

fn duct_pressure_drop(mesh: &MeshData, pres: &[f64], half_len: f64) -> f64 {
    let (mut p_in, mut n_in, mut p_out, mut n_out) = (0.0, 0usize, 0.0, 0usize);
    for (i, pt) in mesh.nodes.iter().enumerate() {
        if (pt[0] + half_len).abs() < 1e-4 {
            p_in += pres[i];
            n_in += 1;
        } else if (pt[0] - half_len).abs() < 1e-4 {
            p_out += pres[i];
            n_out += 1;
        }
    }
    assert!(n_in > 0 && n_out > 0, "duct inlet/outlet sample sets must be non-empty ({n_in}, {n_out})");
    p_in / n_in as f64 - p_out / n_out as f64
}

#[test]
fn e2e_openfoam_simplefoam_rans_and_pimplefoam_roundtrip() {
    let solver_lam = openfoam_solver_name(PhysicsKind::LaminarFlow, StudyKind::Stationary).unwrap();
    let Some(simple_bin) = resolve_solver_or_skip(solver_lam, find_openfoam_solver(solver_lam, "")) else {
        return;
    };
    let tmp = TempDirGuard::new("openfoam");

    // 1. Steady laminar duct flow with real simpleFoam
    let mut p = box_project("0.20", "0.04", "0.04", PhysicsKind::LaminarFlow, MeshPreset::Coarser);
    p.materials[0].rho = "1000".into();
    p.materials[0].mu = "0.05".into();
    p.materials[0].k = "0.6".into();
    p.materials[0].cp = "4180".into();
    let params = evaluate_project_parameters(&p).0;
    let features = Arc::new(resolve_features(&p, &params).unwrap());
    let mesh = generate_mesh(&p, &params).unwrap();
    let bx0 = bnd_by_tag(&mesh, "-X");
    let bx1 = bnd_by_tag(&mesh, "+X");
    p.physics.fluid.boundaries = vec![
        FluidBc { id: 1, boundary: bx0, kind: FluidBcKind::Inlet, velocity: ["0.02".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 2, boundary: bx1, kind: FluidBcKind::Outlet, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 3, boundary: bnd_by_tag(&mesh, "-Y"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 4, boundary: bnd_by_tag(&mesh, "+Y"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 5, boundary: bnd_by_tag(&mesh, "-Z"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 6, boundary: bnd_by_tag(&mesh, "+Z"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
    ];

    let opts = OpenFoamOptions {
        max_iterations: 60,
        ..OpenFoamOptions::default()
    };
    let cases = run_openfoam_e2e(&simple_bin, &tmp.0.join("laminar"), &p, &params, &mesh, features.clone(), &opts, "laminar");
    assert_eq!(cases.len(), 1);
    let vel = cases[0].result.velocity.as_ref().unwrap();
    let pres = cases[0].result.pressure.as_ref().unwrap();
    let dp = duct_pressure_drop(&mesh, pres, 0.10);
    assert!(dp > 0.0, "OpenFOAM laminar duct must have positive pressure drop, got {dp}");
    let (mut u_center_max, mut center_cnt) = (f64::NEG_INFINITY, 0usize);
    for (i, pt) in mesh.nodes.iter().enumerate() {
        if pt[1].abs() < 1e-4 && pt[2].abs() < 1e-4 && pt[0].abs() < 0.09 {
            u_center_max = u_center_max.max(vel[i][0]);
            center_cnt += 1;
        }
    }
    assert!(center_cnt > 0, "duct interior centerline sample set must be non-empty");
    assert!(
        u_center_max > 0.02,
        "OpenFOAM centerline velocity {u_center_max} should exceed inlet 0.02 m/s"
    );

    // 2. Turbulent kOmegaSST steady duct flow with real simpleFoam
    let rans_opts = OpenFoamOptions {
        max_iterations: 60,
        turbulence: OpenFoamTurbulence::KOmegaSst,
        ..OpenFoamOptions::default()
    };
    let rans_cases = run_openfoam_e2e(&simple_bin, &tmp.0.join("rans_kw"), &p, &params, &mesh, features.clone(), &rans_opts, "kOmegaSST");
    assert_eq!(rans_cases.len(), 1);
    let r_dp = duct_pressure_drop(&mesh, rans_cases[0].result.pressure.as_ref().unwrap(), 0.10);
    assert!(r_dp > 0.0, "OpenFOAM kOmegaSST duct must have positive pressure drop, got {r_dp}");

    // 3. Transient laminar duct flow with real pimpleFoam (multi-step time-series readback)
    let solver_tr = openfoam_solver_name(PhysicsKind::LaminarFlow, StudyKind::Transient).unwrap();
    let Some(pimple_bin) = resolve_solver_or_skip(solver_tr, find_openfoam_solver(solver_tr, "")) else {
        return;
    };
    p.study.kind = StudyKind::Transient;
    p.study.time_step = "0.02".into();
    p.study.time_steps = 5;
    let tr_cases = run_openfoam_e2e(&pimple_bin, &tmp.0.join("transient"), &p, &params, &mesh, features, &opts, "pimpleFoam");
    assert!(
        tr_cases.len() >= 2,
        "pimpleFoam transient should return multiple time snapshots, got {}",
        tr_cases.len()
    );
    let mut prev_t = f64::NEG_INFINITY;
    for c in &tr_cases {
        let t_val = c.param_value.expect("pimpleFoam snapshot missing time value");
        assert!(t_val > prev_t, "pimpleFoam timestamps must strictly increase ({prev_t} -> {t_val})");
        prev_t = t_val;
    }
    assert!(prev_t > 0.0, "pimpleFoam final timestamp must advance beyond t=0, got {prev_t}");
    let tr_dp = duct_pressure_drop(&mesh, tr_cases.last().unwrap().result.pressure.as_ref().unwrap(), 0.10);
    assert!(tr_dp > 0.0, "pimpleFoam final step must have positive pressure drop, got {tr_dp}");
}

#[test]
fn e2e_elmer_heat_matches_internal_if_installed() {
    let Some(elmer_bin) = resolve_solver_or_skip("ElmerSolver", find_elmer_solver()) else {
        return;
    };
    let tmp = TempDirGuard::new("elmer");
    let mut p = box_project("0.10", "0.04", "0.04", PhysicsKind::HeatTransfer, MeshPreset::Coarser);
    p.physics.heat.domain_sources.clear();
    p.materials[0].k = "100.0".into();
    let params = evaluate_project_parameters(&p).0;
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let bx0 = bnd_by_tag(&mesh, "-X");
    let bx1 = bnd_by_tag(&mesh, "+X");
    p.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: bx0, kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
        HeatBc { id: 2, boundary: bx1, kind: HeatBcKind::Temperature, value: "400".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
    ];
    let opts = ElmerExportOptions::default();
    write_elmer_case_with_options(&p, &params, &mesh, &tmp.0, &opts)
        .expect("write_elmer_case failed");
    let (tx, rx) = std::sync::mpsc::channel();
    spawn_elmer_solver(
        &elmer_bin,
        &tmp.0,
        mesh.clone(),
        features.clone(),
        p.physics.kind,
        p.study.kind,
        opts,
        tx,
        Arc::new(AtomicBool::new(false)),
    )
    .expect("spawn_elmer_solver failed");
    let cases = collect_cases(rx).expect("real ElmerSolver heat solve failed");
    assert_eq!(cases.len(), 1);
    let (internal_res, ..) =
        solve_case(&p, &params, &mesh, &features, &AtomicBool::new(false), &mut |_, _, _| {})
            .unwrap();
    assert_eq!(
        cases[0].result.values.len(),
        internal_res.values.len(),
        "ElmerSolver result length mismatch"
    );
    assert_eq!(cases[0].result.values.len(), mesh.nodes.len());
    assert!(
        cases[0].result.values.iter().all(|v| v.is_finite()),
        "ElmerSolver result contains non-finite values"
    );
    let max_diff = cases[0]
        .result
        .values
        .iter()
        .zip(internal_res.values.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_diff < 1e-2,
        "ElmerSolver vs internal FEM max temp diff={max_diff:.4e} K"
    );
}

fn max_scalar_diff_strict(a: &[f64], b: &[f64], expected_len: usize, label: &str) -> f64 {
    assert!(expected_len > 0, "{label}: expected_len must be > 0");
    assert_eq!(a.len(), expected_len, "{label}: lhs len mismatch");
    assert_eq!(b.len(), expected_len, "{label}: rhs len mismatch");
    let mut max_diff = 0.0_f64;
    for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        assert!(va.is_finite() && vb.is_finite(), "{label}: non-finite value at node {i}: lhs={va}, rhs={vb}");
        let d = (va - vb).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    max_diff
}

fn max_vec3_diff_strict(a: &[[f64; 3]], b: &[[f64; 3]], expected_len: usize, label: &str) -> f64 {
    assert!(expected_len > 0, "{label}: expected_len must be > 0");
    assert_eq!(a.len(), expected_len, "{label}: lhs len mismatch");
    assert_eq!(b.len(), expected_len, "{label}: rhs len mismatch");
    let mut max_diff = 0.0_f64;
    for (i, (va, vb)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            va.iter().all(|x| x.is_finite()) && vb.iter().all(|x| x.is_finite()),
            "{label}: non-finite vector at node {i}: lhs={va:?}, rhs={vb:?}"
        );
        let d = ((va[0] - vb[0]).powi(2) + (va[1] - vb[1]).powi(2) + (va[2] - vb[2]).powi(2)).sqrt();
        if d > max_diff {
            max_diff = d;
        }
    }
    max_diff
}

#[test]
fn e2e_calculix_oblique_roller_transform_and_nonlinear_k_matches_internal() {
    let Some(ccx_bin) = resolve_solver_or_skip("ccx", find_calculix_solver("")) else {
        return;
    };
    let tmp = TempDirGuard::new("ccx_adv");

    // 1. Oblique roller (*TRANSFORM + local *CLOAD) on a 30°-rotated planar box mesh
    let mut p_obl = steel_solid_box("0.10", "0.04", "0.04", ElementOrder::LinearP1, 200e9, 0.30);
    let params_o = evaluate_project_parameters(&p_obl).0;
    let features_o = Arc::new(resolve_features(&p_obl, &params_o).unwrap());
    let base_mesh = generate_mesh(&p_obl, &params_o).unwrap();
    let theta = 30.0_f64.to_radians();
    let (ct, st) = (theta.cos(), theta.sin());
    let mut rot_mesh = (*base_mesh).clone();
    for n in &mut rot_mesh.nodes {
        let (x, y) = (n[0], n[1]);
        n[0] = x * ct - y * st;
        n[1] = x * st + y * ct;
    }
    let mesh_o = Arc::new(rot_mesh);
    let bx0 = bnd_by_tag(&mesh_o, "-X");
    let b_oblique = bnd_by_tag(&mesh_o, "+X");
    let oblique_normal = glam::DVec3::new(ct, st, 0.0);
    p_obl.physics.solid.boundaries = vec![
        SolidBc {
            id: 1,
            boundary: bx0,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        },
        SolidBc {
            id: 2,
            boundary: b_oblique,
            kind: SolidBcKind::Roller,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        },
        SolidBc {
            id: 3,
            boundary: b_oblique,
            kind: SolidBcKind::BoundaryLoad,
            values: ["0".into(), "5e6".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        },
    ];
    let obl_dir = tmp.0.join("oblique");
    let ccx_obl = run_calculix_e2e(&ccx_bin, &obl_dir, &p_obl, &params_o, &mesh_o, features_o.clone(), "oblique_roller");
    let inp_text = std::fs::read_to_string(obl_dir.join("case.inp")).unwrap();
    assert!(inp_text.contains("*TRANSFORM"), "expected *TRANSFORM in oblique roller case.inp");
    let disp_ccx = ccx_obl[0].result.displacement.as_ref().expect("ccx oblique displacement missing");
    assert_eq!(disp_ccx.len(), mesh_o.nodes.len(), "ccx oblique displacement len mismatch");
    // Verify zero normal displacement u · n ≈ 0 on every node of the oblique roller face
    let mut oblique_nodes = std::collections::HashSet::new();
    for bf in mesh_o.boundary_faces.iter().filter(|f| f.boundary_id == b_oblique) {
        for &ni in &bf.tri {
            oblique_nodes.insert(ni as usize);
        }
    }
    assert!(!oblique_nodes.is_empty(), "oblique roller boundary must contain at least one node");
    let mut max_u_mag = 0.0_f64;
    for (i, u) in disp_ccx.iter().enumerate() {
        assert!(u.iter().all(|c| c.is_finite()), "ccx oblique displacement non-finite at node {i}: {u:?}");
        let mag = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        if mag > max_u_mag {
            max_u_mag = mag;
        }
    }
    assert!(max_u_mag > 1e-9, "oblique roller tangential load should produce nonzero displacement");
    for &ni in &oblique_nodes {
        let u = glam::DVec3::from_array(disp_ccx[ni]);
        let un = u.dot(oblique_normal).abs();
        assert!(
            un <= 1e-3 * max_u_mag + 1e-12,
            "oblique roller normal penetration too large at node {ni}: |u·n|={un:.3e}, max|u|={max_u_mag:.3e}"
        );
    }
    // Cross-check against internal FEM solver on the exact same rotated mesh
    let (int_obl, _, _) = solve_case(&p_obl, &params_o, &mesh_o, &features_o, &AtomicBool::new(false), &mut |_, _, _| {}).unwrap();
    let int_disp = int_obl.displacement.as_ref().expect("internal oblique displacement missing");
    let max_disp_diff = max_vec3_diff_strict(disp_ccx, int_disp, mesh_o.nodes.len(), "ccx_oblique_disp");
    assert!(
        max_disp_diff <= 0.05 * max_u_mag,
        "CalculiX *TRANSFORM + local *CLOAD vs internal FEM max displacement diff={max_disp_diff:.3e} vs max|u|={max_u_mag:.3e}"
    );

    // 2. Temperature-dependent *CONDUCTIVITY in ThermalStress vs internal nonlinear FEM
    let mut p_nl = box_project("0.10", "0.04", "0.04", PhysicsKind::ThermalStress, MeshPreset::Coarser);
    p_nl.physics.heat.domain_sources.clear();
    p_nl.materials[0].k = "50.0".into();
    p_nl.materials[0].k_temp_coeff = "0.005".into();
    p_nl.materials[0].ref_temp = "293.15".into();
    p_nl.materials[0].youngs_modulus = "200e9".into();
    p_nl.materials[0].poisson_ratio = "0.30".into();
    p_nl.materials[0].thermal_expansion = "1.2e-5".into();
    let params_nl = evaluate_project_parameters(&p_nl).0;
    let features_nl = Arc::new(resolve_features(&p_nl, &params_nl).unwrap());
    let mesh_nl = generate_mesh(&p_nl, &params_nl).unwrap();
    p_nl.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: bnd_by_tag(&mesh_nl, "-X"), kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
        HeatBc { id: 2, boundary: bnd_by_tag(&mesh_nl, "+X"), kind: HeatBcKind::Temperature, value: "500".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
    ];
    p_nl.physics.solid.boundaries = vec![
        SolidBc { id: 1, boundary: bnd_by_tag(&mesh_nl, "-X"), kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
    ];
    let nl_dir = tmp.0.join("nl_k");
    let ccx_nl = run_calculix_e2e(&ccx_bin, &nl_dir, &p_nl, &params_nl, &mesh_nl, features_nl.clone(), "nonlinear_k");
    let ccx_temp = ccx_nl[0].result.temperature.as_ref().expect("ccx thermal stress temperature missing");
    let (int_res, _, _) = solve_case(&p_nl, &params_nl, &mesh_nl, &features_nl, &AtomicBool::new(false), &mut |_, _, _| {}).unwrap();
    let int_temp = int_res.temperature.as_ref().expect("internal thermal stress temperature missing");
    let max_t_diff = max_scalar_diff_strict(ccx_temp, int_temp, mesh_nl.nodes.len(), "ccx_nl_temp");
    assert!(
        max_t_diff < 1.5,
        "CalculiX nonlinear *CONDUCTIVITY max temp diff vs internal FEM = {max_t_diff:.3} K"
    );
}

#[test]
fn e2e_elmer_nonlinear_k_matc_joule_and_coupled_harmonic() {
    let Some(elmer_bin) = resolve_solver_or_skip("ElmerSolver", find_elmer_solver()) else {
        return;
    };
    let tmp = TempDirGuard::new("elmer_adv");

    // 1. 4-point nonlinear k(T) table vs internal FEM
    let mut p_k = box_project("0.10", "0.04", "0.04", PhysicsKind::HeatTransfer, MeshPreset::Coarser);
    p_k.physics.heat.domain_sources.clear();
    p_k.materials[0].k = "50.0".into();
    p_k.materials[0].k_temp_coeff = "0.005".into();
    p_k.materials[0].ref_temp = "293.15".into();
    let params_k = evaluate_project_parameters(&p_k).0;
    let features_k = resolve_features(&p_k, &params_k).unwrap();
    let mesh_k = generate_mesh(&p_k, &params_k).unwrap();
    p_k.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: bnd_by_tag(&mesh_k, "-X"), kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
        HeatBc { id: 2, boundary: bnd_by_tag(&mesh_k, "+X"), kind: HeatBcKind::Temperature, value: "500".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
    ];
    let dir_k = tmp.0.join("nl_k");
    let opts = ElmerExportOptions::default();
    write_elmer_case_with_options(&p_k, &params_k, &mesh_k, &dir_k, &opts).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    spawn_elmer_solver(&elmer_bin, &dir_k, mesh_k.clone(), features_k.clone(), p_k.physics.kind, p_k.study.kind, opts.clone(), tx, Arc::new(AtomicBool::new(false))).unwrap();
    let elmer_k = collect_cases(rx).expect("Elmer nonlinear k(T) failed");
    let (int_k, _, _) = solve_case(&p_k, &params_k, &mesh_k, &features_k, &AtomicBool::new(false), &mut |_, _, _| {}).unwrap();
    let max_k_diff = max_scalar_diff_strict(&elmer_k[0].result.values, &int_k.values, mesh_k.nodes.len(), "elmer_nl_k");
    assert!(max_k_diff < 0.5, "Elmer 4-point k(T) vs internal FEM max diff = {max_k_diff:.4} K");

    // 2. MATC sigma(T) in JouleHeating — high enough voltage (0.25 V) that nonlinear sigma(T)
    //    shifts peak temperature by >10 K relative to a constant-sigma control.
    let mut p_jh = box_project("0.10", "0.04", "0.04", PhysicsKind::JouleHeating, MeshPreset::Coarser);
    p_jh.physics.heat.domain_sources.clear();
    p_jh.materials[0].k = "100.0".into();
    p_jh.materials[0].sigma = "1e6".into();
    p_jh.materials[0].sigma_temp_coeff = "0.004".into();
    p_jh.materials[0].ref_temp = "293.15".into();
    let params_jh = evaluate_project_parameters(&p_jh).0;
    let features_jh = resolve_features(&p_jh, &params_jh).unwrap();
    let mesh_jh = generate_mesh(&p_jh, &params_jh).unwrap();
    p_jh.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: bnd_by_tag(&mesh_jh, "-X"), kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
        HeatBc { id: 2, boundary: bnd_by_tag(&mesh_jh, "+X"), kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
    ];
    p_jh.physics.current.boundaries = vec![
        crate::model::CurrentBc { id: 1, boundary: bnd_by_tag(&mesh_jh, "-X"), kind: crate::model::CurrentBcKind::Ground, value: "0".into(), selection: None, named_selection_id: None },
        crate::model::CurrentBc { id: 2, boundary: bnd_by_tag(&mesh_jh, "+X"), kind: crate::model::CurrentBcKind::Potential, value: "0.25".into(), selection: None, named_selection_id: None },
    ];
    let dir_jh = tmp.0.join("matc_jh");
    write_elmer_case_with_options(&p_jh, &params_jh, &mesh_jh, &dir_jh, &opts).unwrap();
    let jh_sif = std::fs::read_to_string(dir_jh.join("case.sif")).unwrap();
    assert!(
        jh_sif.contains("Electric Conductivity = Variable Temperature") && jh_sif.contains("MATC"),
        "expected MATC Electric Conductivity expression in JouleHeating case.sif"
    );
    let (tx, rx) = std::sync::mpsc::channel();
    spawn_elmer_solver(&elmer_bin, &dir_jh, mesh_jh.clone(), features_jh.clone(), p_jh.physics.kind, p_jh.study.kind, opts.clone(), tx, Arc::new(AtomicBool::new(false))).unwrap();
    let elmer_jh = collect_cases(rx).expect("Elmer MATC sigma(T) JouleHeating failed");
    let (int_jh, _, _) = solve_case(&p_jh, &params_jh, &mesh_jh, &features_jh, &AtomicBool::new(false), &mut |_, _, _| {}).unwrap();
    let max_jh_diff = max_scalar_diff_strict(&elmer_jh[0].result.values, &int_jh.values, mesh_jh.nodes.len(), "elmer_matc_jh");
    // Constant-sigma control proves Elmer actually evaluated the nonlinear MATC sigma(T) law
    let mut p_jh_const = p_jh.clone();
    p_jh_const.materials[0].sigma_temp_coeff = "0.0".into();
    let (int_jh_const, _, _) = solve_case(&p_jh_const, &params_jh, &mesh_jh, &features_jh, &AtomicBool::new(false), &mut |_, _, _| {}).unwrap();
    let nl_vs_const_shift = max_scalar_diff_strict(&elmer_jh[0].result.values, &int_jh_const.values, mesh_jh.nodes.len(), "elmer_jh_vs_const");
    assert!(
        nl_vs_const_shift > 10.0,
        "MATC sigma(T) must shift temperature well above tolerance vs constant-sigma control: shift={nl_vs_const_shift:.3} K"
    );
    assert!(
        max_jh_diff < 1.5,
        "Elmer MATC sigma(T) JouleHeating max temp diff vs internal FEM = {max_jh_diff:.4} K (nonlinear shift={nl_vs_const_shift:.3} K)"
    );

    // 3. Coupled ThermalStress single-point FrequencyDomain harmonic export & VTU readback
    let mut p_hf = box_project("0.10", "0.04", "0.04", PhysicsKind::ThermalStress, MeshPreset::Coarser);
    p_hf.study.kind = StudyKind::FrequencyDomain;
    p_hf.study.freq_start_hz = "50.0".into();
    p_hf.study.freq_steps = 1;
    p_hf.study.damping_alpha = "1.0".into();
    p_hf.study.damping_beta = "1e-5".into();
    p_hf.physics.heat.domain_sources.clear();
    p_hf.materials[0].k = "100.0".into();
    p_hf.materials[0].youngs_modulus = "200e9".into();
    p_hf.materials[0].poisson_ratio = "0.30".into();
    p_hf.materials[0].rho = "7850".into();
    p_hf.materials[0].thermal_expansion = "1.2e-5".into();
    let params_hf = evaluate_project_parameters(&p_hf).0;
    let features_hf = resolve_features(&p_hf, &params_hf).unwrap();
    let mesh_hf = generate_mesh(&p_hf, &params_hf).unwrap();
    p_hf.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: bnd_by_tag(&mesh_hf, "-X"), kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
        HeatBc { id: 2, boundary: bnd_by_tag(&mesh_hf, "+X"), kind: HeatBcKind::Temperature, value: "350".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
    ];
    p_hf.physics.solid.boundaries = vec![
        SolidBc { id: 1, boundary: bnd_by_tag(&mesh_hf, "-X"), kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
        SolidBc { id: 2, boundary: bnd_by_tag(&mesh_hf, "+X"), kind: SolidBcKind::BoundaryLoad, values: ["1e6".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
    ];
    let dir_hf = tmp.0.join("coupled_harm");
    write_elmer_case_with_options(&p_hf, &params_hf, &mesh_hf, &dir_hf, &opts).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    spawn_elmer_solver(&elmer_bin, &dir_hf, mesh_hf.clone(), features_hf, p_hf.physics.kind, p_hf.study.kind, opts, tx, Arc::new(AtomicBool::new(false))).unwrap();
    let elmer_hf = collect_cases(rx).expect("Elmer coupled ThermalStress FrequencyDomain failed");
    assert_eq!(elmer_hf.len(), 1);
    let r_hf = &elmer_hf[0].result;
    let disp_re = r_hf.displacement.as_ref().expect("coupled harmonic must read back real displacement");
    assert_eq!(disp_re.len(), mesh_hf.nodes.len(), "coupled harmonic real displacement len mismatch");
    assert!(disp_re.iter().flatten().all(|v| v.is_finite()), "coupled harmonic real displacement contains non-finite value");
    let disp_im = r_hf.displacement_imag.as_ref().expect("coupled harmonic must read back imaginary displacement");
    assert_eq!(disp_im.len(), mesh_hf.nodes.len(), "coupled harmonic imaginary displacement len mismatch");
    assert!(disp_im.iter().flatten().all(|v| v.is_finite()), "coupled harmonic imaginary displacement contains non-finite value");
    assert!(disp_im.iter().flatten().any(|&v| v.abs() > 0.0), "damped harmonic response must have nonzero imaginary displacement");
    assert_eq!(r_hf.values.len(), mesh_hf.nodes.len(), "coupled harmonic values len mismatch");
    assert!(r_hf.values.iter().all(|v| v.is_finite()), "coupled harmonic values contain non-finite value");
    assert!(r_hf.values.iter().any(|&v| v > 0.0), "coupled harmonic displacement must be nonzero");
    let t_hf = r_hf.temperature.as_ref().expect("coupled harmonic must read back steady temperature");
    assert_eq!(t_hf.len(), mesh_hf.nodes.len(), "coupled harmonic temperature len mismatch");
    assert!(t_hf.iter().all(|v| v.is_finite()), "coupled harmonic temperature contains non-finite value");
    let t_min = t_hf.iter().copied().fold(f64::INFINITY, f64::min);
    let t_max = t_hf.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!((t_min - 300.0).abs() < 1.0 && (t_max - 350.0).abs() < 1.0, "expected steady T in [300, 350], got [{t_min}, {t_max}]");
}

#[test]
fn e2e_openfoam_fvoptions_body_force_reduces_duct_pressure_drop() {
    let solver_lam = openfoam_solver_name(PhysicsKind::LaminarFlow, StudyKind::Stationary).unwrap();
    let Some(simple_bin) = resolve_solver_or_skip(solver_lam, find_openfoam_solver(solver_lam, "")) else {
        return;
    };
    let tmp = TempDirGuard::new("openfoam_fvopt");

    let mut p = box_project("0.20", "0.04", "0.04", PhysicsKind::LaminarFlow, MeshPreset::Coarser);
    p.materials[0].rho = "1000".into();
    p.materials[0].mu = "0.05".into();
    p.materials[0].k = "0.6".into();
    p.materials[0].cp = "4180".into();
    let params = evaluate_project_parameters(&p).0;
    let features = Arc::new(resolve_features(&p, &params).unwrap());
    let mesh = generate_mesh(&p, &params).unwrap();
    p.physics.fluid.boundaries = vec![
        FluidBc { id: 1, boundary: bnd_by_tag(&mesh, "-X"), kind: FluidBcKind::Inlet, velocity: ["0.02".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 2, boundary: bnd_by_tag(&mesh, "+X"), kind: FluidBcKind::Outlet, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 3, boundary: bnd_by_tag(&mesh, "-Y"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 4, boundary: bnd_by_tag(&mesh, "+Y"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 5, boundary: bnd_by_tag(&mesh, "-Z"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 6, boundary: bnd_by_tag(&mesh, "+Z"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
    ];
    let opts = OpenFoamOptions {
        max_iterations: 60,
        ..OpenFoamOptions::default()
    };

    // Baseline without body force
    let base_cases = run_openfoam_e2e(&simple_bin, &tmp.0.join("base"), &p, &params, &mesh, features.clone(), &opts, "fvopt_base");
    let dp_base = duct_pressure_drop(&mesh, base_cases[0].result.pressure.as_ref().unwrap(), 0.10);

    // Assisting +X uniform body force via system/fvOptions (500 N/m^3 over 0.20 m -> ~100 Pa assist)
    p.physics.fluid.domain_sources = vec![crate::model::DomainCondition {
        domain: 0,
        expression: "500, 0, 0".into(),
    }];
    let bf_dir = tmp.0.join("body_force");
    let bf_cases = run_openfoam_e2e(&simple_bin, &bf_dir, &p, &params, &mesh, features, &opts, "fvopt_bf");
    assert!(bf_dir.join("system").join("fvOptions").exists(), "system/fvOptions must be generated");
    let dp_bf = duct_pressure_drop(&mesh, bf_cases[0].result.pressure.as_ref().unwrap(), 0.10);
    assert!(
        dp_bf < dp_base - 10.0,
        "assisting +X fvOptions body force should reduce inlet pressure drop: dp_base={dp_base:.2} Pa, dp_bf={dp_bf:.2} Pa"
    );
}

#[test]
fn e2e_openfoam_kepsilon_rans_and_symmetry_bc() {
    let solver_lam = openfoam_solver_name(PhysicsKind::LaminarFlow, StudyKind::Stationary).unwrap();
    let Some(simple_bin) = resolve_solver_or_skip(solver_lam, find_openfoam_solver(solver_lam, "")) else {
        return;
    };
    let tmp = TempDirGuard::new("openfoam_keps_sym");

    let mut p = box_project("0.20", "0.04", "0.04", PhysicsKind::LaminarFlow, MeshPreset::Coarser);
    p.materials[0].rho = "1000".into();
    p.materials[0].mu = "0.001".into();
    p.materials[0].k = "0.6".into();
    p.materials[0].cp = "4180".into();
    let params = evaluate_project_parameters(&p).0;
    let features = Arc::new(resolve_features(&p, &params).unwrap());
    let mesh = generate_mesh(&p, &params).unwrap();
    let bx0 = bnd_by_tag(&mesh, "-X");
    let bx1 = bnd_by_tag(&mesh, "+X");
    let by0 = bnd_by_tag(&mesh, "-Y");
    let by1 = bnd_by_tag(&mesh, "+Y");
    let bz0 = bnd_by_tag(&mesh, "-Z");
    let bz1 = bnd_by_tag(&mesh, "+Z");
    p.physics.fluid.boundaries = vec![
        FluidBc { id: 1, boundary: bx0, kind: FluidBcKind::Inlet, velocity: ["0.5".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 2, boundary: bx1, kind: FluidBcKind::Outlet, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 3, boundary: by0, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 4, boundary: by1, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 5, boundary: bz0, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 6, boundary: bz1, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
    ];
    let opts_keps = OpenFoamOptions {
        turbulence: OpenFoamTurbulence::KEpsilon,
        max_iterations: 60,
        ..OpenFoamOptions::default()
    };

    // 1. Full-wall duct with kEpsilon RANS
    let wall_dir = tmp.0.join("keps_wall");
    let wall_cases = run_openfoam_e2e(&simple_bin, &wall_dir, &p, &params, &mesh, features.clone(), &opts_keps, "keps_wall");
    let turb_txt = std::fs::read_to_string(wall_dir.join("constant").join("turbulenceProperties")).unwrap();
    assert!(turb_txt.contains("kEpsilon"), "expected kEpsilon RASModel in turbulenceProperties");
    assert!(wall_dir.join("0").join("epsilon").is_file(), "expected 0/epsilon field for kEpsilon RANS");
    let p_wall = wall_cases[0].result.pressure.as_ref().expect("kEpsilon wall pressure missing");
    assert_eq!(p_wall.len(), mesh.nodes.len());
    assert!(p_wall.iter().all(|v| v.is_finite()), "kEpsilon wall pressure contains non-finite value");
    let dp_wall = duct_pressure_drop(&mesh, p_wall, 0.10);
    assert!(dp_wall.is_finite() && dp_wall > 0.0, "full-wall kEpsilon duct should have positive pressure drop, got {dp_wall}");

    // 2. Replace +Y and +Z walls with Symmetry planes -> strictly lower wall shear & pressure drop
    p.physics.fluid.boundaries[3].kind = FluidBcKind::Symmetry;
    p.physics.fluid.boundaries[5].kind = FluidBcKind::Symmetry;
    let sym_dir = tmp.0.join("keps_sym");
    let sym_cases = run_openfoam_e2e(&simple_bin, &sym_dir, &p, &params, &mesh, features, &opts_keps, "keps_sym");
    let u_txt = std::fs::read_to_string(sym_dir.join("0").join("U")).unwrap();
    assert!(u_txt.contains("type            symmetry;"), "expected symmetry BC in 0/U");
    let p_sym = sym_cases[0].result.pressure.as_ref().expect("kEpsilon symmetry pressure missing");
    assert_eq!(p_sym.len(), mesh.nodes.len());
    assert!(p_sym.iter().all(|v| v.is_finite()), "kEpsilon symmetry pressure contains non-finite value");
    let dp_sym = duct_pressure_drop(&mesh, p_sym, 0.10);
    assert!(
        dp_sym.is_finite() && dp_sym > 0.0 && dp_sym < dp_wall,
        "symmetry planes on +Y/+Z must reduce turbulent duct pressure drop vs full-wall: dp_sym={dp_sym:.2} Pa, dp_wall={dp_wall:.2} Pa"
    );
}

#[test]
fn e2e_openfoam_cht_robin_convection_roundtrip() {
    let solver_cht = openfoam_solver_name(PhysicsKind::ConjugateHeatTransfer, StudyKind::Stationary).unwrap();
    let Some(cht_bin) = resolve_solver_or_skip(solver_cht, find_openfoam_solver(solver_cht, "")) else {
        return;
    };
    let tmp = TempDirGuard::new("openfoam_cht_robin");

    // 1D steady conduction + Robin convection limit (stagnant fluid, zero thermal expansion):
    // T(-X) = 350 K, -k dT/dx = h (T - 290 K) at +X, adiabatic on Y/Z.
    // Analytical: Bi = h * L / k = 20 * 0.10 / 1.0 = 2.0 => T(+X) = (350 + 2*290)/3 = 310 K.
    let mut p = box_project("0.10", "0.04", "0.04", PhysicsKind::ConjugateHeatTransfer, MeshPreset::Coarser);
    p.study.initial_temp = "320".into();
    p.materials[0].rho = "1000".into();
    p.materials[0].mu = "0.01".into();
    p.materials[0].k = "1.0".into();
    p.materials[0].cp = "1000".into();
    p.materials[0].thermal_expansion = "0".into();
    p.physics.heat.domain_sources.clear();
    let params = evaluate_project_parameters(&p).0;
    let features = Arc::new(resolve_features(&p, &params).unwrap());
    let mesh = generate_mesh(&p, &params).unwrap();
    let bx0 = bnd_by_tag(&mesh, "-X");
    let bx1 = bnd_by_tag(&mesh, "+X");
    p.physics.fluid.boundaries = vec![
        FluidBc { id: 1, boundary: bx0, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 2, boundary: bx1, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 3, boundary: bnd_by_tag(&mesh, "-Y"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 4, boundary: bnd_by_tag(&mesh, "+Y"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 5, boundary: bnd_by_tag(&mesh, "-Z"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
        FluidBc { id: 6, boundary: bnd_by_tag(&mesh, "+Z"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None, named_selection_id: None },
    ];
    p.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: bx0, kind: HeatBcKind::Temperature, value: "350".into(), h: "0".into(), t_inf: "290".into(), selection: None, named_selection_id: None },
        HeatBc { id: 2, boundary: bx1, kind: HeatBcKind::Convection, value: "0".into(), h: "20".into(), t_inf: "290".into(), selection: None, named_selection_id: None },
    ];
    let opts = OpenFoamOptions {
        max_iterations: 200,
        ..OpenFoamOptions::default()
    };
    let case_dir = tmp.0.join("cht_robin");
    let cases = run_openfoam_e2e(&cht_bin, &case_dir, &p, &params, &mesh, features, &opts, "cht_robin");
    assert_eq!(cases.len(), 1);
    let t_txt = std::fs::read_to_string(case_dir.join("0").join("T")).unwrap();
    assert!(t_txt.contains("type            mixed;"));
    assert!(t_txt.contains("valueFraction   nonuniform List<scalar>"));
    assert!(!case_dir.join("0").join("kappa").exists());

    let temp = &cases[0].result.values;
    assert_eq!(temp.len(), mesh.nodes.len());
    assert!(temp.iter().all(|v| v.is_finite()), "OpenFOAM CHT Robin temperatures must be finite");
    let (mut t_robin_sum, mut n_robin) = (0.0f64, 0usize);
    for (i, pt) in mesh.nodes.iter().enumerate() {
        if pt[0] > 0.045 {
            t_robin_sum += temp[i];
            n_robin += 1;
        }
    }
    assert!(n_robin > 0, "expected nodes near +X Robin boundary");
    let t_robin_avg = t_robin_sum / n_robin as f64;
    let t_exact = 310.0;
    assert!(
        (t_robin_avg - t_exact).abs() < 6.0,
        "OpenFOAM CHT Robin +X mean T ({t_robin_avg:.2} K) should match analytical {t_exact:.2} K"
    );
}

#[test]
fn e2e_calculix_buckling_and_j2_plasticity_matches_internal() {
    let Some(ccx_bin) = resolve_solver_or_skip("ccx", find_calculix_solver("")) else {
        return;
    };
    let tmp = TempDirGuard::new("ccx_buckle_j2");

    // 1. Linear buckling (*BUCKLE) on a slender cantilever column vs internal FEM
    let mut p_buck = steel_solid_box("0.40", "0.04", "0.04", ElementOrder::LinearP1, 200e9, 0.30);
    p_buck.study.kind = StudyKind::LinearBuckling;
    p_buck.study.buckling_modes = 2;
    let params_b = evaluate_project_parameters(&p_buck).0;
    let features_b = Arc::new(resolve_features(&p_buck, &params_b).unwrap());
    let mesh_b = generate_mesh(&p_buck, &params_b).unwrap();
    p_buck.physics.solid.boundaries = vec![
        SolidBc { id: 1, boundary: bnd_by_tag(&mesh_b, "-X"), kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
        SolidBc { id: 2, boundary: bnd_by_tag(&mesh_b, "+X"), kind: SolidBcKind::BoundaryLoad, values: ["-1e6".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
    ];
    let buck_dir = tmp.0.join("buckle");
    let ccx_buck = run_calculix_e2e(&ccx_bin, &buck_dir, &p_buck, &params_b, &mesh_b, features_b.clone(), "buckle");
    let buck_inp = std::fs::read_to_string(buck_dir.join("case.inp")).unwrap();
    assert!(buck_inp.contains("*BUCKLE"), "expected *BUCKLE in buckling case.inp");
    assert!(!ccx_buck.is_empty(), "CalculiX buckling must return at least 1 mode");
    let lam_ccx = ccx_buck[0].result.buckling_factor.expect("ccx buckling_factor missing");
    assert!(lam_ccx.is_finite() && lam_ccx > 0.0, "ccx buckling factor must be positive finite, got {lam_ccx}");
    let int_buck_cases = crate::fem::buckling::solve_linear_buckling_cases(
        &p_buck,
        &params_b,
        &mesh_b,
        &features_b,
        &AtomicBool::new(false),
        |_, _, _| {},
    )
    .unwrap();
    let lam_int = int_buck_cases[0].result.buckling_factor.expect("internal buckling_factor missing");
    assert!(lam_int.is_finite() && lam_int > 0.0, "internal buckling factor must be positive finite, got {lam_int}");
    let rel_buck = (lam_ccx - lam_int).abs() / lam_int;
    assert!(
        rel_buck < 0.15,
        "CalculiX *BUCKLE vs internal FEM critical factor mismatch: ccx={lam_ccx:.4}, internal={lam_int:.4}, rel={rel_buck:.3}"
    );

    // 2. P2 J2 elastoplasticity (*PLASTIC) uniaxial tension past yield vs elastic control & internal FEM
    let mut p_pl = steel_solid_box("0.10", "0.04", "0.04", ElementOrder::QuadraticP2, 200e9, 0.30);
    p_pl.materials[0].yield_stress = "200e6".into();
    p_pl.materials[0].hardening_modulus = "2e9".into();
    let params_p = evaluate_project_parameters(&p_pl).0;
    let features_p = Arc::new(resolve_features(&p_pl, &params_p).unwrap());
    let mesh_p = generate_mesh(&p_pl, &params_p).unwrap();
    // Pure uniaxial tension (symmetry rollers on -X, -Y, -Z) avoids lateral clamping locking
    p_pl.physics.solid.boundaries = vec![
        SolidBc { id: 1, boundary: bnd_by_tag(&mesh_p, "-X"), kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
        SolidBc { id: 2, boundary: bnd_by_tag(&mesh_p, "-Y"), kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
        SolidBc { id: 3, boundary: bnd_by_tag(&mesh_p, "-Z"), kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
        SolidBc { id: 4, boundary: bnd_by_tag(&mesh_p, "+X"), kind: SolidBcKind::BoundaryLoad, values: ["240e6".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
    ];
    let pl_dir = tmp.0.join("plastic");
    let ccx_pl = run_calculix_e2e(&ccx_bin, &pl_dir, &p_pl, &params_p, &mesh_p, features_p.clone(), "j2_plastic");
    let pl_inp = std::fs::read_to_string(pl_dir.join("case.inp")).unwrap();
    assert!(pl_inp.contains("*PLASTIC"), "expected *PLASTIC in J2 plasticity case.inp");
    assert!(ccx_pl[0].result.is_p2, "expected QuadraticP2 result flag");
    let disp_pl = ccx_pl[0].result.displacement.as_ref().expect("ccx plastic displacement missing");
    assert_eq!(disp_pl.len(), mesh_p.nodes.len());
    assert!(disp_pl.iter().flatten().all(|v| v.is_finite()), "ccx plastic displacement contains non-finite value");
    let max_ux_pl = disp_pl.iter().map(|u| u[0]).fold(f64::NEG_INFINITY, f64::max);

    // Elastic control (no yield_stress) must show much smaller elongation
    let mut p_el = p_pl.clone();
    p_el.materials[0].yield_stress.clear();
    p_el.materials[0].hardening_modulus.clear();
    let ccx_el = run_calculix_e2e(&ccx_bin, &tmp.0.join("elastic"), &p_el, &params_p, &mesh_p, features_p.clone(), "elastic_ctrl");
    let disp_el = ccx_el[0].result.displacement.as_ref().expect("ccx elastic displacement missing");
    assert_eq!(disp_el.len(), mesh_p.nodes.len());
    assert!(disp_el.iter().flatten().all(|v| v.is_finite()));
    let max_ux_el = disp_el.iter().map(|u| u[0]).fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max_ux_pl > 2.0 * max_ux_el,
        "J2 plastic yielding past 200 MPa should produce >2x elastic elongation: ux_pl={max_ux_pl:.4e}, ux_el={max_ux_el:.4e}"
    );
    // Cross-check against internal J2 elastoplastic FEM (internal J2 uses LinearP1)
    let mut p_pl_int = p_pl.clone();
    p_pl_int.mesh.element_order = ElementOrder::LinearP1;
    let (int_pl, _, _) = solve_case(&p_pl_int, &params_p, &mesh_p, &features_p, &AtomicBool::new(false), &mut |_, _, _| {}).unwrap();
    let int_disp_pl = int_pl.displacement.as_ref().expect("internal plastic displacement missing");
    let max_pl_diff = max_vec3_diff_strict(disp_pl, int_disp_pl, mesh_p.nodes.len(), "ccx_j2_disp");
    assert!(
        max_pl_diff <= 0.15 * max_ux_pl,
        "CalculiX P2 *PLASTIC vs internal J2 FEM diff={max_pl_diff:.4e} vs max_ux={max_ux_pl:.4e}"
    );
}

#[test]
fn e2e_elmer_mortar_assembly_and_electrostatics_matches_internal() {
    let Some(elmer_bin) = resolve_solver_or_skip("ElmerSolver", find_elmer_solver()) else {
        return;
    };
    let tmp = TempDirGuard::new("elmer_mortar_es");
    let opts = ElmerExportOptions::default();

    // 1. FormAssembly Mortar BC heat conduction across two touching blocks
    let mut p_m = Project::demo();
    p_m.physics.kind = PhysicsKind::HeatTransfer;
    p_m.study.kind = StudyKind::Stationary;
    p_m.mesh.preset = MeshPreset::Coarser;
    p_m.geometry_finalization = crate::model::GeometryFinalization::FormAssembly;
    p_m.physics.heat.domain_sources.clear();
    p_m.materials[0].k = "100.0".into();
    p_m.materials[0].k_temp_coeff.clear();
    p_m.geometry = vec![
        crate::model::GeometryFeature {
            name: "LeftBlock".into(),
            material: 0,
            kind: crate::model::GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0.0".into(), "0.0".into(), "0.0".into()],
        },
        crate::model::GeometryFeature {
            name: "RightBlock".into(),
            material: 0,
            kind: crate::model::GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0.05".into(), "0.0".into(), "0.0".into()],
        },
    ];
    let params_m = evaluate_project_parameters(&p_m).0;
    let features_m = resolve_features(&p_m, &params_m).unwrap();
    let mesh_m = generate_mesh(&p_m, &params_m).unwrap();
    assert!(!mesh_m.identity_pairs.is_empty(), "FormAssembly two touching blocks must detect identity pair");
    let b_left = boundary_by_extreme_x(&mesh_m, false);
    let b_right = boundary_by_extreme_x(&mesh_m, true);
    p_m.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: b_left, kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
        HeatBc { id: 2, boundary: b_right, kind: HeatBcKind::Temperature, value: "400".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
    ];
    let dir_m = tmp.0.join("mortar");
    write_elmer_case_with_options(&p_m, &params_m, &mesh_m, &dir_m, &opts).unwrap();
    let sif_m = std::fs::read_to_string(dir_m.join("case.sif")).unwrap();
    assert!(sif_m.contains("Mortar BC"), "expected Mortar BC in FormAssembly case.sif");
    let (tx, rx) = std::sync::mpsc::channel();
    spawn_elmer_solver(&elmer_bin, &dir_m, mesh_m.clone(), features_m.clone(), p_m.physics.kind, p_m.study.kind, opts.clone(), tx, Arc::new(AtomicBool::new(false))).unwrap();
    let elmer_m = collect_cases(rx).expect("Elmer Mortar BC assembly solve failed");
    let (int_m, _, _) = solve_case(&p_m, &params_m, &mesh_m, &features_m, &AtomicBool::new(false), &mut |_, _, _| {}).unwrap();
    let max_m_diff = max_scalar_diff_strict(&elmer_m[0].result.values, &int_m.values, mesh_m.nodes.len(), "elmer_mortar");
    assert!(
        max_m_diff < 1.5,
        "Elmer FormAssembly Mortar BC vs internal FEM max temp diff = {max_m_diff:.4} K"
    );

    // 2. Electrostatics (StatElecSolve) parallel-plate potential vs analytical & internal FEM
    let mut p_es = box_project("0.10", "0.04", "0.04", PhysicsKind::Electrostatics, MeshPreset::Coarser);
    p_es.physics.electro.domain_sources.clear();
    p_es.materials[0].eps_r = "4.0".into();
    let params_es = evaluate_project_parameters(&p_es).0;
    let features_es = resolve_features(&p_es, &params_es).unwrap();
    let mesh_es = generate_mesh(&p_es, &params_es).unwrap();
    p_es.physics.electro.boundaries = vec![
        crate::model::ElectroBc { id: 1, boundary: bnd_by_tag(&mesh_es, "-X"), kind: crate::model::ElectroBcKind::Ground, value: "0".into(), selection: None, named_selection_id: None },
        crate::model::ElectroBc { id: 2, boundary: bnd_by_tag(&mesh_es, "+X"), kind: crate::model::ElectroBcKind::Potential, value: "100".into(), selection: None, named_selection_id: None },
    ];
    let dir_es = tmp.0.join("statelec");
    write_elmer_case_with_options(&p_es, &params_es, &mesh_es, &dir_es, &opts).unwrap();
    let sif_es = std::fs::read_to_string(dir_es.join("case.sif")).unwrap();
    assert!(sif_es.contains("StatElecSolve"), "expected StatElecSolve in Electrostatics case.sif");
    let (tx, rx) = std::sync::mpsc::channel();
    spawn_elmer_solver(&elmer_bin, &dir_es, mesh_es.clone(), features_es.clone(), p_es.physics.kind, p_es.study.kind, opts, tx, Arc::new(AtomicBool::new(false))).unwrap();
    let elmer_es = collect_cases(rx).expect("Elmer StatElecSolve failed");
    let (int_es, _, _) = solve_case(&p_es, &params_es, &mesh_es, &features_es, &AtomicBool::new(false), &mut |_, _, _| {}).unwrap();
    let max_es_diff = max_scalar_diff_strict(&elmer_es[0].result.values, &int_es.values, mesh_es.nodes.len(), "elmer_statelec");
    assert!(max_es_diff < 0.1, "Elmer StatElec vs internal FEM max potential diff = {max_es_diff:.4e} V");
    let x_min = mesh_es.bbox.min.x as f64;
    let x_len = (mesh_es.bbox.max.x - mesh_es.bbox.min.x) as f64;
    let analytical: Vec<f64> = mesh_es.nodes.iter().map(|n| 100.0 * (n[0] - x_min) / x_len).collect();
    let max_ana_diff = max_scalar_diff_strict(&elmer_es[0].result.values, &analytical, mesh_es.nodes.len(), "elmer_statelec_ana");
    assert!(max_ana_diff < 0.1, "Elmer StatElec vs analytical linear V(x) max diff = {max_ana_diff:.4e} V");
}

#[test]
fn e2e_gmsh_form_union_fragment_multimaterial_conformal_solve() {
    let Some(gmsh_bin) = resolve_solver_or_skip("gmsh", find_gmsh_binary("")) else {
        return;
    };
    let tmp = TempDirGuard::new("gmsh_union_mm");

    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::HeatTransfer;
    p.study.kind = StudyKind::Stationary;
    p.mesh.preset = MeshPreset::Coarser;
    p.geometry_finalization = crate::model::GeometryFinalization::FormUnion;
    p.physics.heat.domain_sources.clear();
    let mut mat0 = p.materials[0].clone();
    mat0.k = "50.0".into();
    mat0.k_temp_coeff.clear();
    let mut mat1 = mat0.clone();
    mat1.name = "HighK".into();
    mat1.k = "150.0".into();
    p.materials = vec![mat0, mat1];
    p.geometry = vec![
        crate::model::GeometryFeature {
            name: "LeftBlock".into(),
            material: 0,
            kind: crate::model::GeometryKind::Box { width: "0.10".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0.05".into(), "0.02".into(), "0.02".into()],
        },
        crate::model::GeometryFeature {
            name: "RightBlock".into(),
            material: 1,
            kind: crate::model::GeometryKind::Box { width: "0.10".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0.15".into(), "0.02".into(), "0.02".into()],
        },
    ];
    p.mesh.domain_size_factors = vec![(1, 0.7)];
    let params = evaluate_project_parameters(&p).0;
    let opts = GmshOptions {
        gmsh_bin_override: gmsh_bin,
        ..GmshOptions::default()
    };
    let (mesh, msh_path, _warnings) =
        run_gmsh_mesher(&p, &params, &tmp.0, &opts).expect("real gmsh FormUnion BooleanFragments failed");
    assert!(msh_path.exists());
    assert!(mesh.tet_domain.iter().any(|&d| d == 0), "Gmsh FormUnion mesh missing domain 0");
    assert!(mesh.tet_domain.iter().any(|&d| d == 1), "Gmsh FormUnion mesh missing domain 1");

    // Verify conformal welding: domain 0 and domain 1 must share exact node indices at x = 0.10
    let mut d0_nodes = std::collections::HashSet::new();
    let mut d1_nodes = std::collections::HashSet::new();
    for (ti, tet) in mesh.tets.iter().enumerate() {
        let set = if mesh.tet_domain[ti] == 0 { &mut d0_nodes } else { &mut d1_nodes };
        for &ni in tet {
            set.insert(ni);
        }
    }
    let shared_count = d0_nodes.intersection(&d1_nodes).count();
    assert!(shared_count >= 4, "FormUnion BooleanFragments must conformally weld shared interface nodes, got {shared_count}");

    // Solve 1D two-material series conduction: k0=50, k1=150, T(0)=300, T(0.20)=400 => T_mid = 375 K
    let b_xmin = boundary_by_extreme_x(&mesh, false);
    let b_xmax = boundary_by_extreme_x(&mesh, true);
    p.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: b_xmin, kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
        HeatBc { id: 2, boundary: b_xmax, kind: HeatBcKind::Temperature, value: "400".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
    ];
    let features = resolve_features(&p, &params).unwrap();
    let (sol, _, _) = solve_case(&p, &params, &mesh, &features, &AtomicBool::new(false), &mut |_, _, _| {}).unwrap();
    let x_min = mesh.bbox.min.x as f64;
    let x_max = mesh.bbox.max.x as f64;
    let x_mid = 0.5 * (x_min + x_max);
    let half_l = 0.5 * (x_max - x_min);
    let analytical: Vec<f64> = mesh.nodes.iter().map(|n| {
        let x = n[0];
        if x <= x_mid {
            300.0 + 75.0 * ((x - x_min) / half_l)
        } else {
            375.0 + 25.0 * ((x - x_mid) / half_l)
        }
    }).collect();
    let max_diff = max_scalar_diff_strict(&sol.values, &analytical, mesh.nodes.len(), "gmsh_mm_conduction");
    assert!(
        max_diff < 1.0,
        "Gmsh FormUnion 2-material composite conduction vs analytical (T_mid=375 K) max diff = {max_diff:.4} K"
    );
}

#[test]
fn e2e_gmsh_binary_and_tet10_roundtrip_and_fem_solve() {
    let Some(gmsh_bin) = resolve_solver_or_skip("gmsh", find_gmsh_binary("")) else {
        return;
    };
    let tmp = TempDirGuard::new("gmsh_bin_tet10");
    let mut p = box_project("0.20", "0.08", "0.04", PhysicsKind::HeatTransfer, MeshPreset::Coarser);
    p.physics.heat.domain_sources.clear();
    p.materials[0].k = "100.0".into();
    let params = evaluate_project_parameters(&p).0;
    let opts = GmshOptions {
        gmsh_bin_override: gmsh_bin,
        binary_msh: true,
        element_order: 2,
        ..GmshOptions::default()
    };
    let (mesh, msh_path, _warnings) =
        run_gmsh_mesher(&p, &params, &tmp.0, &opts).expect("real gmsh binary Tet10 meshing failed");
    assert!(msh_path.exists());
    let raw_head = std::fs::read(&msh_path).unwrap();
    let head_str = String::from_utf8_lossy(&raw_head[..raw_head.len().min(64)]);
    assert!(
        head_str.contains("4.1 1 8"),
        "expected binary v4.1 header in .msh, got: {head_str:?}"
    );
    assert!(mesh.nodes.len() >= 8 && !mesh.tets.is_empty());

    let b_xmin = boundary_by_extreme_x(&mesh, false);
    let b_xmax = boundary_by_extreme_x(&mesh, true);
    p.physics.heat.boundaries = vec![
        HeatBc {
            id: 1,
            boundary: b_xmin,
            kind: HeatBcKind::Temperature,
            value: "300".into(),
            h: "0".into(),
            t_inf: "0".into(),
            selection: None,
            named_selection_id: None,
        },
        HeatBc {
            id: 2,
            boundary: b_xmax,
            kind: HeatBcKind::Temperature,
            value: "400".into(),
            h: "0".into(),
            t_inf: "0".into(),
            selection: None,
            named_selection_id: None,
        },
    ];
    let features = resolve_features(&p, &params).unwrap();
    let (res, stats, _) =
        solve_case(&p, &params, &mesh, &features, &AtomicBool::new(false), &mut |_, _, _| {})
            .expect("FEM solve on binary Tet10 Gmsh mesh failed");
    assert!(stats.converged);
    let x_min = mesh.bbox.min.x as f64;
    let x_max = mesh.bbox.max.x as f64;
    let span = (x_max - x_min).max(1e-12);
    let max_err = mesh
        .nodes
        .iter()
        .enumerate()
        .map(|(i, pt)| (res.values[i] - (300.0 + 100.0 * (pt[0] - x_min) / span)).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_err < 1e-2,
        "1D conduction on binary Tet10 Gmsh mesh max_err={max_err:.4e}"
    );
}

#[test]
fn e2e_elmer_p2_510_solid_tension_matches_analytical() {
    let Some(elmer_bin) = resolve_solver_or_skip("ElmerSolver", find_elmer_solver()) else {
        return;
    };
    let tmp = TempDirGuard::new("elmer_p2_510");
    let mut p = box_project("0.20", "0.04", "0.04", PhysicsKind::SolidMechanics, MeshPreset::Coarser);
    p.mesh.element_order = ElementOrder::QuadraticP2;
    p.materials[0].youngs_modulus = "200e9".into();
    p.materials[0].poisson_ratio = "0.3".into();
    p.materials[0].rho = "7850".into();
    let params = evaluate_project_parameters(&p).0;
    let mesh = generate_mesh(&p, &params).unwrap();
    let features = resolve_features(&p, &params).unwrap();
    let b_xmin = bnd_by_tag(&mesh, "-X");
    let b_xmax = bnd_by_tag(&mesh, "+X");
    p.physics.solid.boundaries = vec![
        SolidBc {
            id: 1,
            boundary: b_xmin,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        },
        SolidBc {
            id: 2,
            boundary: b_xmax,
            kind: SolidBcKind::BoundaryLoad,
            values: ["1e7".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        },
    ];

    let opts = ElmerExportOptions::default();
    write_elmer_case_with_options(&p, &params, &mesh, &tmp.0, &opts)
        .expect("write_elmer_case P2 failed");
    let header = std::fs::read_to_string(tmp.0.join("mesh").join("mesh.header")).unwrap();
    assert!(header.contains("510 ") && header.contains("306 "));

    let (tx, rx) = std::sync::mpsc::channel();
    spawn_elmer_solver(
        &elmer_bin,
        &tmp.0,
        mesh.clone(),
        features,
        p.physics.kind,
        p.study.kind,
        opts,
        tx,
        Arc::new(AtomicBool::new(false)),
    )
    .expect("spawn_elmer_solver P2 failed");
    let cases = collect_cases(rx).expect("ElmerSolver P2 solid tension failed");
    assert_eq!(cases.len(), 1);
    let sol = &cases[0];
    assert!(sol.result.is_p2, "Elmer P2 (510) result must preserve is_p2 = true");
    let disp = sol.result.displacement.as_ref().expect("displacement missing");
    assert_eq!(disp.len(), mesh.nodes.len());
    assert!(disp.iter().all(|u| u.iter().all(|v| v.is_finite())));

    // Average +X face displacement vs analytical u_x = sigma * L / E = 1e7 * 0.20 / 200e9 = 1e-5 m
    let x_max = mesh.bbox.max.x as f64;
    let mut sum_ux = 0.0;
    let mut cnt = 0usize;
    for (i, pt) in mesh.nodes.iter().enumerate() {
        if (pt[0] - x_max).abs() < 1e-6 {
            sum_ux += disp[i][0];
            cnt += 1;
        }
    }
    assert!(cnt > 0);
    let avg_ux = sum_ux / cnt as f64;
    let analytical_ux = 1e7 * 0.20 / 200e9;
    let rel_err = ((avg_ux - analytical_ux) / analytical_ux).abs();
    assert!(
        rel_err < 0.05,
        "Elmer P2 (510) uniaxial tension tip u_x={avg_ux:.4e} vs analytical={analytical_ux:.4e} (rel_err={rel_err:.4})"
    );
}

#[test]
fn e2e_calculix_2d_plane_stress_and_plane_strain_benchmarks() {
    use crate::fem::solve_case;
    use crate::model::SolidFormulation;

    let Some(ccx_bin) = resolve_solver_or_skip("ccx", find_calculix_solver("")) else {
        return;
    };
    let tmp = TempDirGuard::new("ccx_2d_plane");

    let (l, h, e_val, nu, sigma) = (0.10f64, 0.04f64, 200e9f64, 0.30f64, 100e6f64);
    let cancel = Arc::new(AtomicBool::new(false));

    // 1. PlaneStress (CPS6) uniaxial tension vs analytical & internal solver
    let mut p_ps = steel_solid_box("0.10", "0.04", "0.005", ElementOrder::QuadraticP2, e_val, nu);
    p_ps.physics.solid.formulation = SolidFormulation::PlaneStress;
    let params = evaluate_project_parameters(&p_ps).0;
    let features = Arc::new(resolve_features(&p_ps, &params).unwrap());
    let mesh = generate_mesh(&p_ps, &params).unwrap();
    p_ps.physics.solid.boundaries = vec![
        SolidBc { id: 1, boundary: bnd_by_tag(&mesh, "-X"), kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None, named_selection_id: None },
        SolidBc { id: 2, boundary: bnd_by_tag(&mesh, "-Y"), kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, true, false], selection: None, named_selection_id: None },
        SolidBc { id: 3, boundary: bnd_by_tag(&mesh, "+X"), kind: SolidBcKind::BoundaryLoad, values: [format!("{sigma}"), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
    ];

    let ccx_ps = run_calculix_e2e(&ccx_bin, &tmp.0.join("plane_stress"), &p_ps, &params, &mesh, features.clone(), "CPS6");
    let int_ps = solve_case(&p_ps, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
    let d_ccx = ccx_ps[0].result.displacement.as_ref().unwrap();
    let d_int = int_ps.0.displacement.as_ref().unwrap();
    assert_eq!(d_ccx.len(), mesh.nodes.len());
    assert!(d_ccx.iter().all(|u| u[2].abs() < 1e-15));

    let (mut ux_c, mut ux_i, mut n_x) = (0.0, 0.0, 0usize);
    let (mut uy_c, mut n_y) = (0.0, 0usize);
    for (i, pt) in mesh.nodes.iter().enumerate() {
        if (pt[0] - 0.5 * l).abs() < 1e-6 {
            ux_c += d_ccx[i][0];
            ux_i += d_int[i][0];
            n_x += 1;
        }
        if (pt[1] - 0.5 * h).abs() < 1e-6 {
            uy_c += d_ccx[i][1];
            n_y += 1;
        }
    }
    let ux_ccx = ux_c / n_x as f64;
    let ux_int = ux_i / n_x as f64;
    let uy_ccx = uy_c / n_y as f64;
    let ux_exact_ps = sigma * l / e_val;
    let uy_exact_ps = -nu * (sigma / e_val) * h;
    assert!(((ux_ccx - ux_exact_ps) / ux_exact_ps).abs() < 0.005, "CPS6 ux={ux_ccx:.6e} vs exact={ux_exact_ps:.6e}");
    assert!(((uy_ccx - uy_exact_ps) / uy_exact_ps).abs() < 0.005, "CPS6 uy={uy_ccx:.6e} vs exact={uy_exact_ps:.6e}");
    assert!(((ux_ccx - ux_int) / ux_int).abs() < 0.005, "CPS6 ccx={ux_ccx:.6e} vs internal={ux_int:.6e}");
    let vm_ps = ccx_ps[0].result.von_mises.as_ref().unwrap();
    let vm_ps_avg = vm_ps.iter().sum::<f64>() / vm_ps.len() as f64;
    assert!(((vm_ps_avg - sigma) / sigma).abs() < 0.005, "CPS6 vm={vm_ps_avg:.4e} vs exact={sigma:.4e}");

    // 2. PlaneStrain (CPE6) uniaxial tension vs analytical & internal solver
    let mut p_pe = p_ps.clone();
    p_pe.physics.solid.formulation = SolidFormulation::PlaneStrain;
    let ccx_pe = run_calculix_e2e(&ccx_bin, &tmp.0.join("plane_strain"), &p_pe, &params, &mesh, features.clone(), "CPE6");
    let int_pe = solve_case(&p_pe, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
    let d_ccx_pe = ccx_pe[0].result.displacement.as_ref().unwrap();
    let d_int_pe = int_pe.0.displacement.as_ref().unwrap();
    let (mut ux_c2, mut ux_i2, mut n_x2) = (0.0, 0.0, 0usize);
    for (i, pt) in mesh.nodes.iter().enumerate() {
        if (pt[0] - 0.5 * l).abs() < 1e-6 {
            ux_c2 += d_ccx_pe[i][0];
            ux_i2 += d_int_pe[i][0];
            n_x2 += 1;
        }
    }
    let ux_ccx_pe = ux_c2 / n_x2 as f64;
    let ux_int_pe = ux_i2 / n_x2 as f64;
    let ux_exact_pe = (1.0 - nu * nu) * sigma * l / e_val;
    assert!(((ux_ccx_pe - ux_exact_pe) / ux_exact_pe).abs() < 0.005, "CPE6 ux={ux_ccx_pe:.6e} vs exact={ux_exact_pe:.6e}");
    assert!(((ux_ccx_pe - ux_int_pe) / ux_int_pe).abs() < 0.005, "CPE6 ccx={ux_ccx_pe:.6e} vs internal={ux_int_pe:.6e}");
    let vm_pe = ccx_pe[0].result.von_mises.as_ref().unwrap();
    let vm_pe_avg = vm_pe.iter().sum::<f64>() / vm_pe.len() as f64;
    let vm_exact_pe = sigma * (1.0 - nu + nu * nu).sqrt();
    assert!(((vm_pe_avg - vm_exact_pe) / vm_exact_pe).abs() < 0.005, "CPE6 vm={vm_pe_avg:.4e} vs exact={vm_exact_pe:.4e}");
}

#[test]
fn e2e_calculix_axisymmetric_lame_heat_and_thermal_stress_benchmarks() {
    use crate::fem::solve_case;
    use crate::model::{GeometryFeature, GeometryKind, HeatBc, HeatBcKind, SolidFormulation};

    let Some(ccx_bin) = resolve_solver_or_skip("ccx", find_calculix_solver("")) else {
        return;
    };
    let tmp = TempDirGuard::new("ccx_axi");
    let cancel = Arc::new(AtomicBool::new(false));

    // Hollow cylinder meridian: r in [a=0.05, b=0.10], z in [-0.02, +0.02], virtual y in [-0.0025, +0.0025]
    let (a, b, e_val, nu, p_i) = (0.05f64, 0.10f64, 200e9f64, 0.30f64, 100e6f64);
    let make_axi_ring = |phys: PhysicsKind, order: ElementOrder| {
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.mesh.element_order = order;
        p.physics.kind = phys;
        p.physics.heat.domain_sources.clear();
        p.materials[0].youngs_modulus = format!("{e_val}");
        p.materials[0].poisson_ratio = format!("{nu}");
        p.materials[0].rho = "7850".into();
        p.materials[0].k = "50".into();
        p.materials[0].thermal_expansion = "1.2e-5".into();
        p.geometry = vec![GeometryFeature {
            name: "AxiRing".into(),
            kind: GeometryKind::Box {
                width: "0.05".into(),
                depth: "0.005".into(),
                height: "0.04".into(),
            },
            position: ["0.075".into(), "0".into(), "0".into()],
            material: 0,
        }];
        p
    };

    // 1. Axisymmetric Lamé thick-walled cylinder (CAX6) vs analytical & internal solver
    let mut p_lame = make_axi_ring(PhysicsKind::SolidMechanics, ElementOrder::QuadraticP2);
    p_lame.physics.solid.formulation = SolidFormulation::Axisymmetric2D;
    let params = evaluate_project_parameters(&p_lame).0;
    let features = Arc::new(resolve_features(&p_lame, &params).unwrap());
    let mesh = generate_mesh(&p_lame, &params).unwrap();
    p_lame.physics.solid.boundaries = vec![
        SolidBc { id: 1, boundary: bnd_by_tag(&mesh, "-Z"), kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None, named_selection_id: None },
        SolidBc { id: 2, boundary: bnd_by_tag(&mesh, "-X"), kind: SolidBcKind::BoundaryLoad, values: [format!("{p_i}"), "0".into(), "0".into()], mask: [true, true, true], selection: None, named_selection_id: None },
    ];

    let ccx_lame = run_calculix_e2e(&ccx_bin, &tmp.0.join("axi_lame"), &p_lame, &params, &mesh, features.clone(), "CAX6 Lame");
    let int_lame = solve_case(&p_lame, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
    let d_ccx = ccx_lame[0].result.displacement.as_ref().unwrap();
    let d_int = int_lame.0.displacement.as_ref().unwrap();
    assert_eq!(d_ccx.len(), mesh.nodes.len());
    assert!(d_ccx.iter().all(|u| u[1].abs() < 1e-15), "Axisymmetric u_y must be 0");

    let (mut ur_a_c, mut ur_a_i, mut na) = (0.0, 0.0, 0usize);
    let (mut ur_b_c, mut nb) = (0.0, 0usize);
    for (i, pt) in mesh.nodes.iter().enumerate() {
        if (pt[0] - a).abs() < 1e-6 {
            ur_a_c += d_ccx[i][0];
            ur_a_i += d_int[i][0];
            na += 1;
        }
        if (pt[0] - b).abs() < 1e-6 {
            ur_b_c += d_ccx[i][0];
            nb += 1;
        }
    }
    let ur_a_ccx = ur_a_c / na as f64;
    let ur_a_int = ur_a_i / na as f64;
    let ur_b_ccx = ur_b_c / nb as f64;
    // Open-ended (σ_zz = 0) Lamé analytical radial displacement:
    // u_r(r) = (p_i * a^2) / (E * (b^2 - a^2)) * ((1 - nu) * r + (1 + nu) * b^2 / r)
    let lame_ur = |r: f64| (p_i * a * a) / (e_val * (b * b - a * a)) * ((1.0 - nu) * r + (1.0 + nu) * b * b / r);
    let exact_ur_a = lame_ur(a);
    let exact_ur_b = lame_ur(b);
    assert!(((ur_a_ccx - exact_ur_a) / exact_ur_a).abs() < 0.01, "CAX6 Lame u_r(a)={ur_a_ccx:.6e} vs exact={exact_ur_a:.6e}");
    assert!(((ur_b_ccx - exact_ur_b) / exact_ur_b).abs() < 0.01, "CAX6 Lame u_r(b)={ur_b_ccx:.6e} vs exact={exact_ur_b:.6e}");
    assert!(((ur_a_ccx - ur_a_int) / ur_a_int).abs() < 0.015, "CAX6 Lame ccx={ur_a_ccx:.6e} vs internal={ur_a_int:.6e}");

    // 2. Axisymmetric radial heat conduction (CAX3) vs analytical T(r) = Ta + (Tb - Ta) ln(r/a)/ln(b/a)
    let mut p_heat = make_axi_ring(PhysicsKind::HeatTransfer, ElementOrder::LinearP1);
    p_heat.physics.heat.axisymmetric = true;
    p_heat.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: bnd_by_tag(&mesh, "-X"), kind: HeatBcKind::Temperature, value: "400".into(), h: "0".into(), t_inf: "293.15".into(), selection: None, named_selection_id: None },
        HeatBc { id: 2, boundary: bnd_by_tag(&mesh, "+X"), kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "293.15".into(), selection: None, named_selection_id: None },
    ];
    let ccx_heat = run_calculix_e2e(&ccx_bin, &tmp.0.join("axi_heat"), &p_heat, &params, &mesh, features.clone(), "CAX3 Heat");
    let t_ccx = ccx_heat[0].result.temperature.as_ref().unwrap();
    assert_eq!(t_ccx.len(), mesh.nodes.len());
    let mut max_t_err = 0.0f64;
    for (i, pt) in mesh.nodes.iter().enumerate() {
        let r = pt[0];
        let t_exact = 400.0 + (300.0 - 400.0) * (r / a).ln() / (b / a).ln();
        max_t_err = max_t_err.max((t_ccx[i] - t_exact).abs());
    }
    assert!(max_t_err < 1.5, "CAX3 radial heat max |T - T_exact| = {max_t_err:.3} K");

    // 3. Axisymmetric free thermal expansion (CAX6 ThermalStress): u_r = alpha * dT * r, von Mises ~ 0
    let mut p_ts = make_axi_ring(PhysicsKind::ThermalStress, ElementOrder::QuadraticP2);
    p_ts.physics.solid.formulation = SolidFormulation::Axisymmetric2D;
    p_ts.physics.solid.ref_temperature = "293.15".into();
    p_ts.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: bnd_by_tag(&mesh, "-X"), kind: HeatBcKind::Temperature, value: "393.15".into(), h: "0".into(), t_inf: "293.15".into(), selection: None, named_selection_id: None },
        HeatBc { id: 2, boundary: bnd_by_tag(&mesh, "+X"), kind: HeatBcKind::Temperature, value: "393.15".into(), h: "0".into(), t_inf: "293.15".into(), selection: None, named_selection_id: None },
    ];
    p_ts.physics.solid.boundaries = vec![
        SolidBc { id: 1, boundary: bnd_by_tag(&mesh, "-Z"), kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None, named_selection_id: None },
    ];
    let ccx_ts = run_calculix_e2e(&ccx_bin, &tmp.0.join("axi_ts"), &p_ts, &params, &mesh, features, "CAX6 ThermalStress");
    let d_ts = ccx_ts[0].result.displacement.as_ref().unwrap();
    let vm_ts = ccx_ts[0].result.von_mises.as_ref().unwrap();
    let alpha_dt = 1.2e-5 * 100.0;
    let z_min = mesh.bbox.min.z as f64;
    let mut max_ur_err = 0.0f64;
    let mut max_uz_err = 0.0f64;
    for (i, pt) in mesh.nodes.iter().enumerate() {
        let ur_exact = alpha_dt * pt[0];
        let uz_exact = alpha_dt * (pt[2] - z_min);
        max_ur_err = max_ur_err.max((d_ts[i][0] - ur_exact).abs());
        max_uz_err = max_uz_err.max((d_ts[i][2] - uz_exact).abs());
    }
    assert!(max_ur_err < 1e-7, "CAX6 free thermal expansion max |u_r - alpha*dT*r| = {max_ur_err:.3e}");
    assert!(max_uz_err < 1e-7, "CAX6 free thermal expansion max |u_z - alpha*dT*(z-z_min)| = {max_uz_err:.3e}");
    let max_vm_ts = vm_ts.iter().copied().fold(0.0f64, f64::max);
    // CalculiX expands CAX6 into a 2-degree 3D wedge internally, leaving ~0.1% of E*alpha*dT (~240 MPa) chordal residual.
    let thermal_stress_scale = e_val * alpha_dt;
    assert!(
        max_vm_ts < 0.005 * thermal_stress_scale,
        "CAX6 free thermal expansion von Mises should be << E*alpha*dT ({thermal_stress_scale:.3e} Pa), got {max_vm_ts:.3e} Pa"
    );
}


#[test]
fn e2e_elmer_binary_vtu_matches_internal_if_installed() {
    let Some(elmer_bin) = resolve_solver_or_skip("ElmerSolver", find_elmer_solver()) else {
        return;
    };
    let tmp = TempDirGuard::new("elmer_bin_vtu");
    let mut p = box_project("0.10", "0.04", "0.04", PhysicsKind::HeatTransfer, MeshPreset::Coarser);
    p.physics.heat.domain_sources.clear();
    p.materials[0].k = "100.0".into();
    let params = evaluate_project_parameters(&p).0;
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let bx0 = bnd_by_tag(&mesh, "-X");
    let bx1 = bnd_by_tag(&mesh, "+X");
    p.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: bx0, kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
        HeatBc { id: 2, boundary: bx1, kind: HeatBcKind::Temperature, value: "400".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
    ];
    let opts = ElmerExportOptions {
        binary_vtu: true,
        ..Default::default()
    };
    let sif_path = write_elmer_case_with_options(&p, &params, &mesh, &tmp.0, &opts)
        .expect("write_elmer_case binary_vtu failed");
    let sif = std::fs::read_to_string(&sif_path).unwrap();
    assert!(sif.contains("Binary Output = Logical True"));

    let (tx, rx) = std::sync::mpsc::channel();
    spawn_elmer_solver(
        &elmer_bin,
        &tmp.0,
        mesh.clone(),
        features.clone(),
        p.physics.kind,
        p.study.kind,
        opts,
        tx,
        Arc::new(AtomicBool::new(false)),
    )
    .expect("spawn_elmer_solver failed");
    let cases = collect_cases(rx).expect("real ElmerSolver binary VTU heat solve failed");
    assert_eq!(cases.len(), 1);
    let vtu_path = crate::sif::find_latest_vtu(&tmp.0, "case")
        .or_else(|| crate::sif::find_latest_vtu(&tmp.0.join("mesh"), "case"))
        .expect("real ElmerSolver should write a .vtu file");
    let vtu_bytes = std::fs::read(&vtu_path).expect("read generated VTU");
    let vtu_lossy = String::from_utf8_lossy(&vtu_bytes).to_ascii_lowercase();
    assert!(
        vtu_lossy.contains(r#"format="binary""#) || vtu_lossy.contains(r#"format="appended""#),
        "expected binary or appended VTU output from ElmerSolver, got header: {}",
        &vtu_lossy[..vtu_lossy.len().min(600)]
    );
    let (internal_res, ..) =
        solve_case(&p, &params, &mesh, &features, &AtomicBool::new(false), &mut |_, _, _| {})
            .unwrap();
    let max_diff = cases[0]
        .result
        .values
        .iter()
        .zip(internal_res.values.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-2,
        "Elmer binary VTU temperature diverged from internal solver: max_diff={max_diff}"
    );
}

#[test]
fn e2e_elmer_umfpack_matches_internal_if_installed() {
    let Some(elmer_bin) = resolve_solver_or_skip("ElmerSolver", find_elmer_solver()) else {
        return;
    };
    let tmp = TempDirGuard::new("elmer_umfpack");
    let mut p = box_project("0.10", "0.04", "0.04", PhysicsKind::HeatTransfer, MeshPreset::Coarser);
    p.physics.heat.domain_sources.clear();
    p.materials[0].k = "100.0".into();
    let params = evaluate_project_parameters(&p).0;
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let bx0 = bnd_by_tag(&mesh, "-X");
    let bx1 = bnd_by_tag(&mesh, "+X");
    p.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: bx0, kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
        HeatBc { id: 2, boundary: bx1, kind: HeatBcKind::Temperature, value: "400".into(), h: "0".into(), t_inf: "0".into(), selection: None, named_selection_id: None },
    ];
    let opts = ElmerExportOptions {
        linear_solver: crate::model::ElmerLinearSolver::Umfpack,
        ..Default::default()
    };
    let sif_path = write_elmer_case_with_options(&p, &params, &mesh, &tmp.0, &opts)
        .expect("write_elmer_case umfpack failed");
    let sif = std::fs::read_to_string(&sif_path).unwrap();
    assert!(sif.contains("Linear System Solver = Direct"));
    assert!(sif.contains("Linear System Direct Method = UMFPACK"));

    let (tx, rx) = std::sync::mpsc::channel();
    spawn_elmer_solver(
        &elmer_bin,
        &tmp.0,
        mesh.clone(),
        features.clone(),
        p.physics.kind,
        p.study.kind,
        opts,
        tx,
        Arc::new(AtomicBool::new(false)),
    )
    .expect("spawn_elmer_solver umfpack failed");
    let cases = collect_cases(rx).expect("real ElmerSolver UMFPACK heat solve failed");
    assert_eq!(cases.len(), 1);
    let (internal_res, ..) =
        solve_case(&p, &params, &mesh, &features, &AtomicBool::new(false), &mut |_, _, _| {})
            .unwrap();
    let max_diff = cases[0]
        .result
        .values
        .iter()
        .zip(internal_res.values.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-2,
        "Elmer UMFPACK temperature diverged from internal solver: max_diff={max_diff}"
    );
}

#[test]
fn e2e_elmer_multi_frequency_harmonic_sweep_if_installed() {
    let Some(elmer_bin) = resolve_solver_or_skip("ElmerSolver", find_elmer_solver()) else {
        return;
    };
    let tmp = TempDirGuard::new("elmer_freq_sweep");
    let mut p = box_project("0.10", "0.02", "0.02", PhysicsKind::SolidMechanics, MeshPreset::Coarser);
    p.study.kind = StudyKind::FrequencyDomain;
    p.study.freq_start_hz = "10.0".into();
    p.study.freq_end_hz = "50.0".into();
    p.study.freq_steps = 3;
    p.study.freq_log_scale = false;
    p.study.damping_alpha = "0.0".into();
    p.study.damping_beta = "0.0".into();
    let params = evaluate_project_parameters(&p).0;
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let bx0 = bnd_by_tag(&mesh, "-X");
    let bx1 = bnd_by_tag(&mesh, "+X");
    p.physics.solid.boundaries = vec![
        SolidBc {
            id: 1,
            boundary: bx0,
            selection: None,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true; 3],
            named_selection_id: None,
        },
        SolidBc {
            id: 2,
            boundary: bx1,
            selection: None,
            kind: SolidBcKind::BoundaryLoad,
            values: ["1e5".into(), "0".into(), "0".into()],
            mask: [true; 3],
            named_selection_id: None,
        },
    ];
    let opts = ElmerExportOptions::default();
    write_elmer_case_with_options(&p, &params, &mesh, &tmp.0, &opts)
        .expect("write_elmer_case multi-frequency failed");
    let (tx, rx) = std::sync::mpsc::channel();
    spawn_elmer_solver(
        &elmer_bin,
        &tmp.0,
        mesh,
        features,
        p.physics.kind,
        p.study.kind,
        opts,
        tx,
        Arc::new(AtomicBool::new(false)),
    )
    .expect("spawn_elmer_solver multi-frequency failed");
    let cases = collect_cases(rx).expect("real ElmerSolver multi-frequency sweep failed");
    assert_eq!(cases.len(), 3, "expected 3 harmonic frequency sweep cases");
    let expected = [10.0_f64, 30.0, 50.0];
    for (idx, (c, exp_f)) in cases.iter().zip(expected.iter()).enumerate() {
        let f_got = c.param_value.expect("missing frequency param_value");
        assert!(
            (f_got - exp_f).abs() < 1e-3,
            "case #{idx} expected f={exp_f} Hz, got {f_got} Hz"
        );
        assert!(c.result.max > 0.0 && c.result.max.is_finite());
    }
}

#[test]
fn e2e_elmer_multi_segment_transient_if_installed() {
    let Some(elmer_bin) = resolve_solver_or_skip("ElmerSolver", find_elmer_solver()) else {
        return;
    };
    let tmp = TempDirGuard::new("elmer_multi_seg_tr");
    let mut p = box_project("0.05", "0.02", "0.02", PhysicsKind::HeatTransfer, MeshPreset::Coarser);
    p.physics.heat.domain_sources.clear();
    p.study.kind = StudyKind::Transient;
    p.study.initial_temp = "300.0".into();
    p.study.elmer_transient_segments = vec![
        crate::model::ElmerTransientSegment {
            timestep_size: "0.05".into(),
            timestep_intervals: 4,
            output_interval: 2,
        },
        crate::model::ElmerTransientSegment {
            timestep_size: "0.2".into(),
            timestep_intervals: 2,
            output_interval: 1,
        },
    ];
    let params = evaluate_project_parameters(&p).0;
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let bx0 = bnd_by_tag(&mesh, "-X");
    p.physics.heat.boundaries = vec![HeatBc {
        id: 1,
        boundary: bx0,
        kind: HeatBcKind::Temperature,
        value: "400".into(),
        h: "0".into(),
        t_inf: "0".into(),
        selection: None,
        named_selection_id: None,
    }];
    let time = crate::sif::eval_elmer_transient_segments(&p.study.elmer_transient_segments, &params, 2)
        .unwrap();
    let opts = ElmerExportOptions {
        mode: crate::sif::ElmerPhysicsMode::HeatTransfer,
        time,
        ..Default::default()
    };
    write_elmer_case_with_options(&p, &params, &mesh, &tmp.0, &opts)
        .expect("write_elmer_case multi-segment transient failed");
    let (tx, rx) = std::sync::mpsc::channel();
    spawn_elmer_solver(
        &elmer_bin,
        &tmp.0,
        mesh.clone(),
        features.clone(),
        p.physics.kind,
        p.study.kind,
        opts,
        tx,
        Arc::new(AtomicBool::new(false)),
    )
    .expect("spawn_elmer_solver multi-segment transient failed");
    let cases = collect_cases(rx).expect("real ElmerSolver multi-segment transient failed");
    assert_eq!(cases.len(), 4, "expected 4 transient snapshot frames");
    let expected_t = [0.05_f64, 0.15, 0.40, 0.60];
    let mut prev_mean_t = 300.0_f64;
    for (idx, (c, exp_t)) in cases.iter().zip(expected_t.iter()).enumerate() {
        let t_got = c.param_value.expect("missing transient timestamp");
        assert!(
            (t_got - exp_t).abs() < 1e-6,
            "frame #{idx} expected t={exp_t} s, got {t_got} s"
        );
        assert!(c.result.max > 300.0 && c.result.max <= 400.5);
        assert!(c.result.min >= 299.5, "frame #{idx} min temp below initial 300 K: {}", c.result.min);
        let mean_t = c.result.values.iter().copied().sum::<f64>() / (c.result.values.len().max(1) as f64);
        assert!(
            mean_t > prev_mean_t,
            "frame #{idx} mean temperature did not rise monotonically: prev={prev_mean_t:.3}, cur={mean_t:.3}"
        );
        prev_mean_t = mean_t;
    }

    // Uneven segment boundary (per-segment reset): seg1 (3 steps, o=2) + seg2 (4 steps, o=2) -> [0.05, 0.15, 0.35, 0.75, 0.95]
    let tmp2 = TempDirGuard::new("elmer_multi_seg_uneven");
    p.study.elmer_transient_segments = vec![
        crate::model::ElmerTransientSegment {
            timestep_size: "0.05".into(),
            timestep_intervals: 3,
            output_interval: 2,
        },
        crate::model::ElmerTransientSegment {
            timestep_size: "0.2".into(),
            timestep_intervals: 4,
            output_interval: 2,
        },
    ];
    let time2 = crate::sif::eval_elmer_transient_segments(&p.study.elmer_transient_segments, &params, 2)
        .unwrap();
    let opts2 = ElmerExportOptions {
        mode: crate::sif::ElmerPhysicsMode::HeatTransfer,
        time: time2,
        ..Default::default()
    };
    write_elmer_case_with_options(&p, &params, &mesh, &tmp2.0, &opts2)
        .expect("write_elmer_case uneven multi-segment failed");
    let (tx2, rx2) = std::sync::mpsc::channel();
    spawn_elmer_solver(
        &elmer_bin,
        &tmp2.0,
        mesh,
        features,
        p.physics.kind,
        p.study.kind,
        opts2,
        tx2,
        Arc::new(AtomicBool::new(false)),
    )
    .expect("spawn_elmer_solver uneven multi-segment failed");
    let cases2 = collect_cases(rx2).expect("real ElmerSolver uneven multi-segment failed");
    let expected_t2 = [0.05_f64, 0.15, 0.35, 0.75, 0.95];
    assert_eq!(cases2.len(), expected_t2.len(), "expected 5 uneven transient snapshot frames");
    for (idx, (c, exp_t)) in cases2.iter().zip(expected_t2.iter()).enumerate() {
        let t_got = c.param_value.expect("missing uneven transient timestamp");
        assert!(
            (t_got - exp_t).abs() < 1e-6,
            "uneven frame #{idx} expected t={exp_t} s, got {t_got} s"
        );
    }
}


#[test]
fn e2e_elmer_mpi_parallel_mumps_and_iterative_match_serial() {
    let Some(elmer_bin) = resolve_solver_or_skip("ElmerSolver", find_elmer_solver()) else {
        return;
    };
    let mpi_tools = crate::sif::find_elmer_mpi_tools(Some(&elmer_bin));
    if !mpi_tools.is_ready() {
        if require_external_solvers() {
            panic!(
                "PHYSICSCRAFT_REQUIRE_EXTERNAL_SOLVERS=1 but Elmer MPI tools are incomplete: missing {:?}",
                mpi_tools.missing_components()
            );
        }
        eprintln!(
            "[e2e skip] Elmer MPI components missing ({:?}); skipping parallel MPI E2E",
            mpi_tools.missing_components()
        );
        return;
    }

    let mut p = box_project("0.10", "0.04", "0.04", PhysicsKind::HeatTransfer, MeshPreset::Coarser);
    p.materials[0].k = "100.0".into();
    p.physics.heat.domain_sources.clear();
    let params = evaluate_project_parameters(&p).0;
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let bx0 = bnd_by_tag(&mesh, "-X");
    let bx1 = bnd_by_tag(&mesh, "+X");
    p.physics.heat.boundaries = vec![
        HeatBc {
            id: 1,
            boundary: bx0,
            kind: HeatBcKind::Temperature,
            value: "300".into(),
            h: "0".into(),
            t_inf: "0".into(),
            selection: None,
            named_selection_id: None,
        },
        HeatBc {
            id: 2,
            boundary: bx1,
            kind: HeatBcKind::Temperature,
            value: "400".into(),
            h: "0".into(),
            t_inf: "0".into(),
            selection: None,
            named_selection_id: None,
        },
    ];

    let run_case = |tag: &str, opts: ElmerExportOptions| -> Arc<crate::fem::CaseSolution> {
        let tmp = TempDirGuard::new(tag);
        write_elmer_case_with_options(&p, &params, &mesh, &tmp.0, &opts)
            .expect("write_elmer_case_with_options failed");
        let (tx, rx) = std::sync::mpsc::channel();
        spawn_elmer_solver(
            &elmer_bin,
            &tmp.0,
            mesh.clone(),
            features.clone(),
            p.physics.kind,
            p.study.kind,
            opts,
            tx,
            Arc::new(AtomicBool::new(false)),
        )
        .expect("spawn_elmer_solver failed");
        collect_cases(rx).unwrap_or_else(|e| panic!("[{tag}] Elmer run failed: {e}")).into_iter().next().unwrap()
    };

    // 1. Serial reference
    let serial_sol = run_case(
        "elmer_mpi_ref_serial",
        ElmerExportOptions {
            linear_solver: crate::model::ElmerLinearSolver::Iterative,
            mpi_procs: 1,
            ..ElmerExportOptions::default()
        },
    );
    assert!(serial_sol.stats.converged, "serial Elmer reference did not converge");

    // 2. Parallel MPI×2 with MUMPS direct solver
    let mumps_sol = run_case(
        "elmer_mpi_mumps_np2",
        ElmerExportOptions {
            linear_solver: crate::model::ElmerLinearSolver::Mumps,
            mpi_procs: 2,
            ..ElmerExportOptions::default()
        },
    );
    assert!(mumps_sol.stats.converged, "MPI MUMPS solve did not converge");
    assert!(
        mumps_sol.case_label.contains("MPI×2"),
        "expected MPI×2 in case_label, got: {}",
        mumps_sol.case_label
    );
    let mumps_max_diff = serial_sol
        .result
        .values
        .iter()
        .zip(mumps_sol.result.values.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        mumps_max_diff < 1e-4,
        "MPI×2 MUMPS diverged from serial reference: max |ΔT| = {mumps_max_diff:.3e} K"
    );

    // 3. Parallel MPI×2 with parallel-safe Iterative solver (Diagonal + Optimize Bandwidth = False)
    let iter_sol = run_case(
        "elmer_mpi_iter_np2",
        ElmerExportOptions {
            linear_solver: crate::model::ElmerLinearSolver::Iterative,
            mpi_procs: 2,
            ..ElmerExportOptions::default()
        },
    );
    assert!(iter_sol.stats.converged, "MPI Iterative solve did not converge");
    assert!(
        iter_sol.case_label.contains("MPI×2"),
        "expected MPI×2 in case_label, got: {}",
        iter_sol.case_label
    );
    let iter_max_diff = serial_sol
        .result
        .values
        .iter()
        .zip(iter_sol.result.values.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        iter_max_diff < 1e-3,
        "MPI×2 Iterative diverged from serial reference: max |ΔT| = {iter_max_diff:.3e} K"
    );
}

#[test]
fn e2e_gmsh_local_size_field_and_curvature_refinement() {
    let Some(gmsh_bin) = resolve_solver_or_skip("gmsh", find_gmsh_binary("")) else {
        return;
    };
    let tmp = TempDirGuard::new("gmsh_local_curv");

    // 1. Box with local size control on -X face (h_min = 0.004, dist_max = 0.04)
    let mut p = box_project("0.20", "0.08", "0.04", PhysicsKind::HeatTransfer, MeshPreset::Coarser);
    p.named_selections.push(crate::model::NamedSelection {
        id: "ns_left".into(),
        name: "LeftFace".into(),
        dim: crate::topology::EntityDim::Face,
        rule: crate::model::SelectionRule::BoundingBox {
            min: ["-0.105".into(), "-0.05".into(), "-0.03".into()],
            max: ["-0.095".into(), "0.05".into(), "0.03".into()],
        },
        resolved_ids: Vec::new(),
        status: crate::topology::RebindStatus::Unresolved,
        status_message: None,
    });
    p.mesh.local_size_rules.push(crate::model::LocalSizeRule {
        id: "lsr_left".into(),
        name: "LeftFaceFine".into(),
        enabled: true,
        target: crate::model::LocalSizeTarget::NamedSelection {
            selection_id: "ns_left".into(),
        },
        h_min: 0.004,
        dist_max: 0.04,
    });
    let params = evaluate_project_parameters(&p).0;
    let opts = GmshOptions {
        source: GmshSource::ParametricGeometry,
        target_size: Some(0.025),
        feature_angle_deg: 35.0,
        gmsh_bin_override: gmsh_bin.clone(),
        binary_msh: false,
        element_order: 1,
        reference_topology: None,
    };
    let (m_local, _msh_path, _logs) =
        run_gmsh_mesher(&p, &params, &tmp.0.join("box_local"), &opts).unwrap();

    let avg_edge = |m: &crate::mesh::MeshData, x_pred: fn(f64) -> bool| -> f64 {
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for &t in &m.tets {
            let p0 = glam::DVec3::from_array(m.nodes[t[0] as usize]);
            let p1 = glam::DVec3::from_array(m.nodes[t[1] as usize]);
            let p2 = glam::DVec3::from_array(m.nodes[t[2] as usize]);
            let p3 = glam::DVec3::from_array(m.nodes[t[3] as usize]);
            let cx = (p0.x + p1.x + p2.x + p3.x) * 0.25;
            if x_pred(cx) {
                let lmax = p0
                    .distance(p1)
                    .max(p0.distance(p2))
                    .max(p0.distance(p3))
                    .max(p1.distance(p2))
                    .max(p1.distance(p3))
                    .max(p2.distance(p3));
                sum += lmax;
                cnt += 1;
            }
        }
        assert!(cnt > 0, "expected tets in sampled region");
        sum / cnt as f64
    };
    let near_h = avg_edge(&m_local, |x| x < -0.07);
    let far_h = avg_edge(&m_local, |x| x > 0.04);
    assert!(
        near_h < far_h * 0.65,
        "Gmsh near-field edge {near_h:.5} should be < 0.65 * far-field {far_h:.5}"
    );
    let rep_local = crate::mesh_quality::evaluate_mesh(&m_local);
    assert_eq!(rep_local.inverted_count, 0);
    assert!(rep_local.scaled_jacobian.min > 0.15);
    p.resolve_named_selections(&m_local.topology, m_local.bbox, &params);
    assert_eq!(p.named_selections[0].status, crate::topology::RebindStatus::Resolved);

    // 2. Cylinder curvature refinement comparison
    let mut p_cyl = Project::blank();
    p_cyl.mesh.preset = MeshPreset::Coarser;
    p_cyl.geometry = vec![crate::model::GeometryFeature {
        name: "Cyl".into(),
        kind: crate::model::GeometryKind::Cylinder {
            radius: "0.04".into(),
            height: "0.10".into(),
        },
        position: ["0".into(), "0".into(), "0".into()],
        material: 0,
    }];
    let (m_cyl_base, _, _) =
        run_gmsh_mesher(&p_cyl, &std::collections::HashMap::new(), &tmp.0.join("cyl_base"), &opts)
            .unwrap();
    p_cyl.mesh.curvature_refinement = crate::model::CurvatureRefinement {
        enabled: true,
        elements_per_2pi: 36,
        min_size: 0.002,
    };
    let (m_cyl_curv, _, _) =
        run_gmsh_mesher(&p_cyl, &std::collections::HashMap::new(), &tmp.0.join("cyl_curv"), &opts)
            .unwrap();
    assert!(
        m_cyl_curv.tets.len() * 10 > m_cyl_base.tets.len() * 11,
        "Gmsh curvature refinement should noticeably refine cylinder tets ({} vs {})",
        m_cyl_curv.tets.len(),
        m_cyl_base.tets.len()
    );
    let rep_curv = crate::mesh_quality::evaluate_mesh(&m_cyl_curv);
    assert_eq!(rep_curv.inverted_count, 0);
    assert!(
        rep_curv.scaled_jacobian.min > 0.15,
        "Gmsh curvature-refined cylinder min SJ {:.3} too low",
        rep_curv.scaled_jacobian.min
    );

    // 3. CadFile + target_size: None + local size rule (exercises dynamic BoundingBox Volume{pc_vols[]} in real Gmsh)
    let step_geo = tmp.0.join("make_cad_lsr.geo");
    let step_file = tmp.0.join("cad_lsr.step");
    std::fs::write(
        &step_geo,
        format!(
            "SetFactory(\"OpenCASCADE\");\nGeometry.OCCTargetUnit = \"MM\";\nBox(1) = {{0, 0, 0, 100, 50, 20}};\nSave \"{}\";\n",
            step_file.to_string_lossy().replace('\\', "/")
        ),
    )
    .unwrap();
    let st = std::process::Command::new(&gmsh_bin)
        .args(["-0", step_geo.to_str().unwrap()])
        .output()
        .expect("run gmsh to create STEP fixture for local size test");
    assert!(st.status.success() && step_file.exists());

    let mut p_cad = Project::blank();
    p_cad.mesh.preset = MeshPreset::Coarser;
    p_cad.named_selections.push(crate::model::NamedSelection {
        id: "ns_cad_left".into(),
        name: "CadLeft".into(),
        dim: crate::topology::EntityDim::Face,
        rule: crate::model::SelectionRule::BoundingBox {
            min: ["-0.005".into(), "-0.005".into(), "-0.005".into()],
            max: ["0.005".into(), "0.055".into(), "0.025".into()],
        },
        resolved_ids: Vec::new(),
        status: crate::topology::RebindStatus::Unresolved,
        status_message: None,
    });
    p_cad.mesh.local_size_rules = vec![crate::model::LocalSizeRule {
        id: "lsr_cad_e2e".into(),
        name: "CadLeftFine".into(),
        enabled: true,
        target: crate::model::LocalSizeTarget::NamedSelection {
            selection_id: "ns_cad_left".into(),
        },
        h_min: 0.004,
        dist_max: 0.025,
    }];
    let cad_opts = GmshOptions {
        gmsh_bin_override: gmsh_bin,
        source: GmshSource::CadFile(step_file),
        target_size: None,
        ..GmshOptions::default()
    };
    let (m_cad, _, _) = run_gmsh_mesher(
        &p_cad,
        &std::collections::HashMap::new(),
        &tmp.0.join("cad_lsr_out"),
        &cad_opts,
    )
    .expect("real gmsh CadFile + target_size=None + local size rule must succeed");
    assert!(!m_cad.tets.is_empty());
    let rep_cad = crate::mesh_quality::evaluate_mesh(&m_cad);
    assert_eq!(rep_cad.inverted_count, 0);
    assert!(rep_cad.scaled_jacobian.min > 0.15);
}
