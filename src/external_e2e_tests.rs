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
    for msg in rx {
        match msg {
            SolverMsg::CaseDone { solution, .. } => cases.push(solution),
            SolverMsg::Failed { message } => return Err(message),
            SolverMsg::Cancelled => return Err("solver cancelled".into()),
            SolverMsg::Finished { .. } => break,
            SolverMsg::Progress { .. } | SolverMsg::Log(_) => {}
        }
    }
    Ok(cases)
}

#[test]
fn e2e_gmsh_parametric_meshing_step_cad_units_and_fem_solve() {
    let Ok(gmsh_bin) = find_gmsh_binary("") else {
        eprintln!("[skip] gmsh binary not installed; skipping e2e_gmsh test");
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
        },
        HeatBc {
            id: 2,
            boundary: bx1,
            kind: HeatBcKind::Temperature,
            value: "400".into(),
            h: "0".into(),
            t_inf: "0".into(),
            selection: None,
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
    let Ok(ccx_bin) = find_calculix_solver("") else {
        eprintln!("[skip] calculix ccx binary not installed; skipping e2e_calculix test");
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
        SolidBc { id: 1, boundary: bnd_by_tag(&mesh, "-X"), kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true, false, false], selection: None },
        SolidBc { id: 2, boundary: bnd_by_tag(&mesh, "-Y"), kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, true, false], selection: None },
        SolidBc { id: 3, boundary: bnd_by_tag(&mesh, "-Z"), kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [false, false, true], selection: None },
        SolidBc { id: 4, boundary: bnd_by_tag(&mesh, "+X"), kind: SolidBcKind::BoundaryLoad, values: [format!("{sigma}"), "0".into(), "0".into()], mask: [true, true, true], selection: None },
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
    let Ok(simple_bin) = find_openfoam_solver(solver_lam, "") else {
        eprintln!("[skip] OpenFOAM simpleFoam binary not installed; skipping e2e_openfoam test");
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
        FluidBc { id: 1, boundary: bx0, kind: FluidBcKind::Inlet, velocity: ["0.02".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None },
        FluidBc { id: 2, boundary: bx1, kind: FluidBcKind::Outlet, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None },
        FluidBc { id: 3, boundary: bnd_by_tag(&mesh, "-Y"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None },
        FluidBc { id: 4, boundary: bnd_by_tag(&mesh, "+Y"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None },
        FluidBc { id: 5, boundary: bnd_by_tag(&mesh, "-Z"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None },
        FluidBc { id: 6, boundary: bnd_by_tag(&mesh, "+Z"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None },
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
    let Ok(pimple_bin) = find_openfoam_solver(solver_tr, "") else {
        eprintln!("[skip] OpenFOAM pimpleFoam binary not installed; skipping transient sub-test");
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
    let Ok(elmer_bin) = find_elmer_solver() else {
        eprintln!("[skip] ElmerSolver binary not installed; skipping e2e_elmer test");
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
        HeatBc { id: 1, boundary: bx0, kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), selection: None },
        HeatBc { id: 2, boundary: bx1, kind: HeatBcKind::Temperature, value: "400".into(), h: "0".into(), t_inf: "0".into(), selection: None },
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
    let (internal_res, _, _) =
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
    let Ok(ccx_bin) = find_calculix_solver("") else {
        eprintln!("[skip] calculix ccx binary not installed; skipping oblique/nonlinear ccx E2E");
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
        },
        SolidBc {
            id: 2,
            boundary: b_oblique,
            kind: SolidBcKind::Roller,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
        },
        SolidBc {
            id: 3,
            boundary: b_oblique,
            kind: SolidBcKind::BoundaryLoad,
            values: ["0".into(), "5e6".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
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
        HeatBc { id: 1, boundary: bnd_by_tag(&mesh_nl, "-X"), kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), selection: None },
        HeatBc { id: 2, boundary: bnd_by_tag(&mesh_nl, "+X"), kind: HeatBcKind::Temperature, value: "500".into(), h: "0".into(), t_inf: "0".into(), selection: None },
    ];
    p_nl.physics.solid.boundaries = vec![
        SolidBc { id: 1, boundary: bnd_by_tag(&mesh_nl, "-X"), kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None },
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
    let Ok(elmer_bin) = find_elmer_solver() else {
        eprintln!("[skip] ElmerSolver binary not installed; skipping advanced Elmer E2E");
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
        HeatBc { id: 1, boundary: bnd_by_tag(&mesh_k, "-X"), kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), selection: None },
        HeatBc { id: 2, boundary: bnd_by_tag(&mesh_k, "+X"), kind: HeatBcKind::Temperature, value: "500".into(), h: "0".into(), t_inf: "0".into(), selection: None },
    ];
    let dir_k = tmp.0.join("nl_k");
    let opts = ElmerExportOptions::default();
    write_elmer_case_with_options(&p_k, &params_k, &mesh_k, &dir_k, &opts).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    spawn_elmer_solver(&elmer_bin, &dir_k, mesh_k.clone(), features_k.clone(), p_k.physics.kind, p_k.study.kind, opts, tx, Arc::new(AtomicBool::new(false))).unwrap();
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
        HeatBc { id: 1, boundary: bnd_by_tag(&mesh_jh, "-X"), kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), selection: None },
        HeatBc { id: 2, boundary: bnd_by_tag(&mesh_jh, "+X"), kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), selection: None },
    ];
    p_jh.physics.current.boundaries = vec![
        crate::model::CurrentBc { id: 1, boundary: bnd_by_tag(&mesh_jh, "-X"), kind: crate::model::CurrentBcKind::Ground, value: "0".into(), selection: None },
        crate::model::CurrentBc { id: 2, boundary: bnd_by_tag(&mesh_jh, "+X"), kind: crate::model::CurrentBcKind::Potential, value: "0.25".into(), selection: None },
    ];
    let dir_jh = tmp.0.join("matc_jh");
    write_elmer_case_with_options(&p_jh, &params_jh, &mesh_jh, &dir_jh, &opts).unwrap();
    let jh_sif = std::fs::read_to_string(dir_jh.join("case.sif")).unwrap();
    assert!(
        jh_sif.contains("Electric Conductivity = Variable Temperature") && jh_sif.contains("MATC"),
        "expected MATC Electric Conductivity expression in JouleHeating case.sif"
    );
    let (tx, rx) = std::sync::mpsc::channel();
    spawn_elmer_solver(&elmer_bin, &dir_jh, mesh_jh.clone(), features_jh.clone(), p_jh.physics.kind, p_jh.study.kind, opts, tx, Arc::new(AtomicBool::new(false))).unwrap();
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
        HeatBc { id: 1, boundary: bnd_by_tag(&mesh_hf, "-X"), kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "0".into(), selection: None },
        HeatBc { id: 2, boundary: bnd_by_tag(&mesh_hf, "+X"), kind: HeatBcKind::Temperature, value: "350".into(), h: "0".into(), t_inf: "0".into(), selection: None },
    ];
    p_hf.physics.solid.boundaries = vec![
        SolidBc { id: 1, boundary: bnd_by_tag(&mesh_hf, "-X"), kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None },
        SolidBc { id: 2, boundary: bnd_by_tag(&mesh_hf, "+X"), kind: SolidBcKind::BoundaryLoad, values: ["1e6".into(), "0".into(), "0".into()], mask: [true, true, true], selection: None },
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
    let Ok(simple_bin) = find_openfoam_solver(solver_lam, "") else {
        eprintln!("[skip] OpenFOAM simpleFoam binary not installed; skipping fvOptions E2E");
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
        FluidBc { id: 1, boundary: bnd_by_tag(&mesh, "-X"), kind: FluidBcKind::Inlet, velocity: ["0.02".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None },
        FluidBc { id: 2, boundary: bnd_by_tag(&mesh, "+X"), kind: FluidBcKind::Outlet, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None },
        FluidBc { id: 3, boundary: bnd_by_tag(&mesh, "-Y"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None },
        FluidBc { id: 4, boundary: bnd_by_tag(&mesh, "+Y"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None },
        FluidBc { id: 5, boundary: bnd_by_tag(&mesh, "-Z"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None },
        FluidBc { id: 6, boundary: bnd_by_tag(&mesh, "+Z"), kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), selection: None },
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
