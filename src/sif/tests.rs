use super::*;
use crate::mesh::generate_mesh;
use crate::model::{MeshPreset, Project};

fn demo_case() -> (Project, HashMap<String, f64>, MeshData) {
    let mut project = Project::demo();
    project.mesh.preset = MeshPreset::Coarser;
    let params = project.param_map();
    let mesh = generate_mesh(&project, &params).unwrap();
    (project, params, (*mesh).clone())
}

#[test]
fn elmer_case_exports_sif_and_native_mesh() {
    let (project, params, mesh) = demo_case();
    let dir = std::env::temp_dir().join("physiccraft_elmer_export");
    let _ = std::fs::remove_dir_all(&dir);
    let sif = write_elmer_case(&project, &params, &mesh, &dir).unwrap();
    assert!(sif.exists());
    assert!(dir.join("ELMERSOLVER_STARTINFO").exists());
    let deck = std::fs::read_to_string(&sif).unwrap();
    assert!(deck.contains("Procedure = \"HeatSolve\" \"HeatSolver\""));
    assert!(deck.contains("Equation = Heat"));
    assert!(deck.contains("CHECK KEYWORDS Warn"));
    assert!(deck.contains("Initial Condition = 1"));
    assert!(deck.contains("Heat Conductivity = Real "));
    assert!(deck.contains("Heat Source = Variable Coordinate"));
    assert!(deck.contains("Real MATC \""));
    assert!(deck.contains("tx(0)"));
    assert!(deck.contains("tx(1)"));
    assert!(deck.contains("Heat Transfer Coefficient = Real "));
    assert!(deck.contains("External Temperature = Real "));
    assert!(deck.contains("Boundary Condition"));
    assert!(deck.contains("Target Boundaries(1)"));
    assert!(deck.contains("ResultOutputSolver"));
    assert!(deck.contains("Ascii Output = Logical True"));
    assert!(!deck.contains(" REAL\n"));

    let header = std::fs::read_to_string(dir.join("mesh").join("mesh.header")).unwrap();
    let mut lines = header.lines();
    let first = lines.next().unwrap().split_whitespace().collect::<Vec<_>>();
    assert_eq!(first[0], mesh.nodes.len().to_string());
    assert_eq!(first[1], mesh.tets.len().to_string());
    assert_eq!(lines.next().unwrap().trim(), "2");
    let elements = std::fs::read_to_string(dir.join("mesh").join("mesh.elements")).unwrap();
    assert_eq!(elements.lines().count(), mesh.tets.len());
    assert!(elements.lines().all(|l| l.split_whitespace().nth(2) == Some("504")));
    let boundary = std::fs::read_to_string(dir.join("mesh").join("mesh.boundary")).unwrap();
    assert_eq!(boundary.lines().count(), mesh.boundary_faces.len());
    assert!(boundary.lines().all(|l| l.split_whitespace().nth(4) == Some("303")));
    // Every boundary triangle carries at least one parent bulk element.
    assert!(boundary.lines().all(|l| {
        let f: Vec<&str> = l.split_whitespace().collect();
        f[2] != "0"
    }));
    assert!(std::fs::read_to_string(dir.join("mesh").join("mesh.names")).unwrap().contains('$'));
}

#[test]
fn spatial_expr_translates_to_matc() {
    let mut params = HashMap::new();
    params.insert("Q0".into(), 4.0e7);
    params.insert("Rq".into(), 0.016);
    let ast = crate::expr::parse("Q0*exp(-(x^2+y^2)/(2*Rq^2))").unwrap();
    assert!(uses_spatial_coords(&ast));
    let matc = expr_to_matc(&ast, &params).unwrap();
    assert!(matc.contains("tx(0)"));
    assert!(matc.contains("tx(1)"));
    assert!(matc.contains("exp("));
    assert!(matc.contains("40000000"));
    assert!(matc.contains("0.016"));

    let ln_ast = crate::expr::parse("ln(x + 1)").unwrap();
    assert_eq!(expr_to_matc(&ln_ast, &params).unwrap(), "log((tx(0) + 1))");

    let log_ast = crate::expr::parse("log(x + 1)").unwrap();
    assert_eq!(
        expr_to_matc(&log_ast, &params).unwrap(),
        "(log((tx(0) + 1)) / log(10))"
    );

    let log2_ast = crate::expr::parse("log2(x + 1)").unwrap();
    assert_eq!(
        expr_to_matc(&log2_ast, &params).unwrap(),
        "(log((tx(0) + 1)) / log(2))"
    );

    let step_ast = crate::expr::parse("step(x)").unwrap();
    assert_eq!(
        expr_to_matc(&step_ast, &params).unwrap(),
        "(if (tx(0) >= 0) 1; else 0;)"
    );

    // Relational/logical/if post-processing operators are rejected cleanly by MATC translator.
    for expr_s in ["x > 0", "x == 0 && y > 0", "!x", "if(x > 0, 1, 0)"] {
        let ast = crate::expr::parse(expr_s).unwrap();
        assert!(
            expr_to_matc(&ast, &params).is_err(),
            "expected MATC translator to reject '{expr_s}'"
        );
    }
}

#[test]
fn unsupported_spatial_source_returns_error() {
    let (mut project, params, mesh) = demo_case();
    project.physics.heat.domain_sources[0].expression = "min(x, 1)".into();
    let dir = std::env::temp_dir().join("physiccraft_elmer_unsupported_src");
    let err = write_elmer_case(&project, &params, &mesh, &dir).unwrap_err();
    assert!(err.contains("MATC"));
}

#[test]
fn elmer_export_electrostatics_generates_statelec_sif() {
    use crate::model::{DomainCondition, ElectroBc, ElectroBcKind};
    let (mut project, params, mesh) = demo_case();
    project.physics.kind = PhysicsKind::Electrostatics;
    project.physics.electro.domain_sources = vec![DomainCondition {
        domain: 0,
        expression: "1e-6 * (1 + x)".into(),
    }];
    project.physics.electro.boundaries = vec![
        ElectroBc {
            id: 1,
            boundary: 1,
            kind: ElectroBcKind::Ground,
            value: "0".into(),
            selection: None,
            named_selection_id: None,
        },
        ElectroBc {
            id: 2,
            boundary: 2,
            kind: ElectroBcKind::Potential,
            value: "12.5 + 2*y".into(),
            selection: None,
            named_selection_id: None,
        },
        ElectroBc {
            id: 3,
            boundary: 3,
            kind: ElectroBcKind::SurfaceCharge,
            value: "1e-9".into(),
            selection: None,
            named_selection_id: None,
        },
    ];
    let dir = std::env::temp_dir().join("physiccraft_elmer_export_es");
    let _ = std::fs::remove_dir_all(&dir);
    let sif_path = write_elmer_case(&project, &params, &mesh, &dir).unwrap();
    let deck = std::fs::read_to_string(&sif_path).unwrap();
    assert!(deck.contains("Constants"));
    assert!(deck.contains("Permittivity of Vacuum = Real 8.8541878128e-12"));
    assert!(deck.contains("Relative Permittivity = Real "));
    assert!(deck.contains("Procedure = \"StatElecSolve\" \"StatElecSolver\""));
    assert!(deck.contains("Variable = Potential"));
    assert!(deck.contains("Calculate Electric Field = Logical True"));
    assert!(deck.contains("Charge Density = Variable Coordinate"));
    let ic_start = deck.find("Initial Condition 1").expect("Initial Condition 1 missing");
    let ic_end = deck[ic_start..].find("
End
").expect("IC End missing") + ic_start;
    let ic_block = &deck[ic_start..ic_end];
    assert!(
        ic_block.contains("Potential = Real 0.0") && !ic_block.contains("Variable Coordinate"),
        "body-wide Initial Condition must use Real 0.0 instead of spatial BC expression: {ic_block}"
    );
    assert!(deck.contains("Potential = Variable Coordinate"));
    assert!(deck.contains("Surface Charge Density = Real 1.0000000000e-9"));
    assert!(deck.contains("! Default zero charge"));
}

#[test]
fn elmer_export_electric_currents_generates_statcurrent_sif() {
    use crate::model::{CurrentBc, CurrentBcKind, DomainCondition};
    let (mut project, params, mesh) = demo_case();
    project.physics.kind = PhysicsKind::ElectricCurrents;
    project.physics.current.boundaries = vec![
        CurrentBc {
            id: 1,
            boundary: 1,
            kind: CurrentBcKind::Ground,
            value: "0".into(),
            selection: None,
            named_selection_id: None,
        },
        CurrentBc {
            id: 2,
            boundary: 2,
            kind: CurrentBcKind::Potential,
            value: "3.3".into(),
            selection: None,
            named_selection_id: None,
        },
        CurrentBc {
            id: 3,
            boundary: 3,
            kind: CurrentBcKind::NormalCurrentDensity,
            value: "1.5e4".into(),
            selection: None,
            named_selection_id: None,
        },
    ];
    // Auto mode with PhysicsKind::ElectricCurrents resolves directly to StatCurrentSolve.
    let deck = build_sif(&project, &params, &mesh).unwrap();
    assert!(deck.contains("Procedure = \"StatCurrentSolve\" \"StatCurrentSolver\""));
    assert!(deck.contains("Electric Conductivity = Real "));
    assert!(deck.contains("Calculate Volume Current = Logical True"));
    assert!(deck.contains("Calculate Joule Heating = Logical True"));
    assert!(deck.contains("Potential = Real 3.300000000"));
    assert!(deck.contains("Current Density = Real 15000.000000000"));
    assert!(!deck.contains("Body Force 1"));

    // Non-zero volumetric current source emits Body Force with Current Source.
    project.physics.current.domain_sources = vec![DomainCondition {
        domain: 0,
        expression: "2500".into(),
    }];
    let deck_src = build_sif(&project, &params, &mesh).unwrap();
    assert!(deck_src.contains("Body Force 1"));
    assert!(deck_src.contains("Current Source = Real 2500.000000000"));

    // Conflicting Dirichlet + NormalCurrentDensity on same boundary must be rejected.
    project.physics.current.boundaries.push(CurrentBc {
        id: 4,
        boundary: 2,
        kind: CurrentBcKind::NormalCurrentDensity,
        value: "100".into(),
        selection: None,
        named_selection_id: None,
    });
    assert!(build_sif(&project, &params, &mesh).is_err());

    // Blank configured volumetric current source must fail loudly.
    project.physics.current.boundaries.pop();
    project.physics.current.domain_sources = vec![DomainCondition {
        domain: 0,
        expression: "   ".into(),
    }];
    let blank_err = build_sif(&project, &params, &mesh).unwrap_err();
    assert!(blank_err.contains("体电流源"), "unexpected err: {blank_err}");
    project.physics.current.domain_sources.clear();

    // Conflicting Dirichlet values on adjacent boundaries sharing an edge must be rejected.
    project.physics.current.boundaries = vec![
        CurrentBc {
            id: 1,
            boundary: 1,
            kind: CurrentBcKind::Ground,
            value: "0".into(),
            selection: None,
            named_selection_id: None,
        },
        CurrentBc {
            id: 2,
            boundary: 3,
            kind: CurrentBcKind::Potential,
            value: "5.0".into(),
            selection: None,
            named_selection_id: None,
        },
    ];
    let conflict_err = build_sif(&project, &params, &mesh).unwrap_err();
    assert!(conflict_err.contains("冲突"), "unexpected err: {conflict_err}");

    // Electrical export with no Ground/Potential Dirichlet BC must be rejected.
    project.physics.current.boundaries.clear();
    assert!(build_sif(&project, &params, &mesh).is_err());

    // Disconnected two-block model with only one block grounded must be rejected.
    let mut p_disc = Project::demo();
    p_disc.physics.kind = PhysicsKind::ElectricCurrents;
    p_disc.mesh.preset = MeshPreset::Coarser;
    p_disc.geometry = vec![
        crate::model::GeometryFeature {
            name: "块1".into(),
            material: 0,
            kind: crate::model::GeometryKind::Box {
                width: "0.04".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.0".into(), "0.0".into(), "0.0".into()],
        },
        crate::model::GeometryFeature {
            name: "块2".into(),
            material: 0,
            kind: crate::model::GeometryKind::Box {
                width: "0.04".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.12".into(), "0.0".into(), "0.0".into()],
        },
    ];
    p_disc.physics.current.domain_sources.clear();
    let params_disc = p_disc.param_map();
    let mesh_disc = generate_mesh(&p_disc, &params_disc).unwrap();
    let b1 = mesh_disc
        .boundaries
        .iter()
        .find(|b| b.domain == 0)
        .unwrap()
        .id;
    p_disc.physics.current.boundaries = vec![CurrentBc {
        id: 1,
        boundary: b1,
        kind: CurrentBcKind::Ground,
        value: "0".into(),
        selection: None,
        named_selection_id: None,
    }];
    let float_err = build_sif(&p_disc, &params_disc, &mesh_disc).unwrap_err();
    assert!(float_err.contains("连通域"), "unexpected err: {float_err}");
}

#[test]
fn elmer_export_joule_heating_couples_solvers_and_merges_bcs() {
    use crate::model::{CurrentBc, CurrentBcKind, HeatBc, HeatBcKind};
    let (mut project, params, mesh) = demo_case();
    // Boundary 1 carries BOTH electrical ground and thermal convection.
    project.physics.current.boundaries = vec![
        CurrentBc {
            id: 1,
            boundary: 1,
            kind: CurrentBcKind::Ground,
            value: "0".into(),
            selection: None,
            named_selection_id: None,
        },
        CurrentBc {
            id: 2,
            boundary: 2,
            kind: CurrentBcKind::Potential,
            value: "5.0".into(),
            selection: None,
            named_selection_id: None,
        },
    ];
    project.physics.heat.boundaries = vec![HeatBc {
        id: 1,
        boundary: 1,
        kind: HeatBcKind::Convection,
        value: "0".into(),
        h: "25".into(),
        t_inf: "293.15".into(),
        selection: None,
        named_selection_id: None,
    }];
    let opts = ElmerExportOptions {
        mode: ElmerPhysicsMode::JouleHeating,
        time: ElmerTimeMode::SteadyState,
        ..Default::default()
    };
    let deck = build_sif_with_options(&project, &params, &mesh, &opts).unwrap();
    assert!(deck.contains("Active Solvers(2) = 1 2"));
    assert!(deck.contains("Solver 1\n  Equation = Static Current"));
    assert!(deck.contains("Solver 2\n  Equation = Heat"));
    assert!(deck.contains("Solver 3\n  Exec Solver = After Saving"));
    assert!(deck.contains("Joule Heat = Logical True"));
    assert!(deck.contains("Electric Conductivity = Real "));
    assert!(deck.contains("Heat Conductivity = Real "));
    assert!(deck.contains("Potential = Real 5.000000000\n  Temperature = Real 293.150000000"));

    // Verify boundary 1 merged both Potential = Real 0.0 and Heat Transfer Coefficient in one BC block.
    let bc_pos = deck.find("Target Boundaries(1) = 1\n").expect("boundary 1 BC");
    let bc_end = deck[bc_pos..].find("End\n").unwrap() + bc_pos;
    let bc_block = &deck[bc_pos..bc_end];
    assert!(bc_block.contains("Potential = Real 0.0"));
    assert!(bc_block.contains("Heat Transfer Coefficient = Real 25.000000000"));
    assert!(bc_block.contains("External Temperature = Real 293.150000000"));
}

#[test]
fn elmer_export_transient_bdf_and_validation() {
    let (mut project, params, mesh) = demo_case();
    let transient_heat = ElmerExportOptions {
        mode: ElmerPhysicsMode::HeatTransfer,
        time: ElmerTimeMode::Transient {
            timestep_size: 0.25,
            timestep_intervals: 40,
            output_interval: 2,
            bdf_order: 2,
        },
        ..Default::default()
    };
    let deck = build_sif_with_options(&project, &params, &mesh, &transient_heat).unwrap();
    assert!(deck.contains("Simulation Type = Transient"));
    assert!(deck.contains("Timestepping Method = BDF"));
    assert!(deck.contains("BDF Order = 2"));
    assert!(deck.contains("Timestep Sizes(1) = 0.250000000"));
    assert!(deck.contains("Timestep Intervals(1) = 40"));
    assert!(deck.contains("Output Intervals(1) = 2"));
    assert!(deck.contains("Steady State Max Iterations = 1"));

    // Transient on pure Electrostatics must be rejected.
    let transient_es = ElmerExportOptions {
        mode: ElmerPhysicsMode::Electrostatics,
        time: transient_heat.time,
        ..Default::default()
    };
    assert!(build_sif_with_options(&project, &params, &mesh, &transient_es).is_err());

    // Non-positive dt must be rejected.
    let bad_dt = ElmerExportOptions {
        mode: ElmerPhysicsMode::HeatTransfer,
        time: ElmerTimeMode::Transient {
            timestep_size: 0.0,
            timestep_intervals: 10,
            output_interval: 1,
            bdf_order: 2,
        },
        ..Default::default()
    };
    assert!(build_sif_with_options(&project, &params, &mesh, &bad_dt).is_err());

    // Non-positive sigma in JouleHeating must be rejected.
    let mid = mesh.domains[0].material; project.materials[mid].sigma = "0".into();
    let jh = ElmerExportOptions {
        mode: ElmerPhysicsMode::JouleHeating,
        time: ElmerTimeMode::SteadyState,
        ..Default::default()
    };
    assert!(build_sif_with_options(&project, &params, &mesh, &jh).is_err());
}

#[test]
fn elmer_export_electrostatics_and_joule_mortar_bc() {
    use crate::mesh::generate_mesh;
    use crate::model::{
        ElectroBc, ElectroBcKind, GeometryFeature, GeometryFinalization, GeometryKind,
        HeatBc, HeatBcKind,
    };
    let mut p = Project::demo();
    p.geometry_finalization = GeometryFinalization::FormAssembly;
    p.geometry = vec![
        GeometryFeature {
            name: "左块".into(),
            material: 0,
            kind: GeometryKind::Box {
                width: "0.05".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.0".into(), "0.0".into(), "0.0".into()],
        },
        GeometryFeature {
            name: "右块".into(),
            material: 0,
            kind: GeometryKind::Box {
                width: "0.05".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.05".into(), "0.0".into(), "0.0".into()],
        },
    ];
    p.physics.electro.boundaries = vec![
        ElectroBc {
            id: 1,
            boundary: 1,
            kind: ElectroBcKind::Ground,
            value: "0".into(),
            selection: None,
            named_selection_id: None,
        },
        ElectroBc {
            id: 2,
            boundary: 8,
            kind: ElectroBcKind::Potential,
            value: "10".into(),
            selection: None,
            named_selection_id: None,
        },
    ];
    p.physics.current.boundaries = vec![
        crate::model::CurrentBc {
            id: 1,
            boundary: 1,
            kind: CurrentBcKind::Ground,
            value: "0".into(),
            selection: None,
            named_selection_id: None,
        },
        crate::model::CurrentBc {
            id: 2,
            boundary: 8,
            kind: CurrentBcKind::Potential,
            value: "10".into(),
            selection: None,
            named_selection_id: None,
        },
    ];
    p.physics.heat.boundaries = vec![HeatBc {
        id: 1,
        boundary: 1,
        kind: HeatBcKind::Temperature,
        value: "300".into(),
        h: "0".into(),
        t_inf: "300".into(),
        selection: None,
        named_selection_id: None,
    }];
    p.mesh.preset = MeshPreset::Coarser;
    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();
    assert_eq!(mesh.identity_pairs.len(), 1);
    p.sync_identity_pairs(mesh.identity_pairs.clone());

    let es_sif = build_sif_with_options(
        &p,
        &params,
        mesh.as_ref(),
        &ElmerExportOptions {
            mode: ElmerPhysicsMode::Electrostatics,
            time: ElmerTimeMode::SteadyState,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(es_sif.matches("Apply Mortar BCs = Logical True").count(), 1);
    assert!(es_sif.contains("Mortar BC = Integer "));

    let jh_sif = build_sif_with_options(
        &p,
        &params,
        mesh.as_ref(),
        &ElmerExportOptions {
            mode: ElmerPhysicsMode::JouleHeating,
            time: ElmerTimeMode::SteadyState,
            ..Default::default()
        },
    )
    .unwrap();
    // Both StatCurrentSolver (Solver 1) and HeatSolver (Solver 2) enable Mortar BCs.
    assert_eq!(jh_sif.matches("Apply Mortar BCs = Logical True").count(), 2);
    assert!(jh_sif.contains("Mortar BC = Integer "));

    // Setting a thermal BC on only one field of a JouleHeating contact face must fail loudly.
    let contact_bid = mesh.identity_pairs[0].source_boundaries[0];
    p.physics.heat.boundaries.push(HeatBc {
        id: 2,
        boundary: contact_bid,
        kind: HeatBcKind::Temperature,
        value: "350".into(),
        h: "0".into(),
        t_inf: "300".into(),
        selection: None,
        named_selection_id: None,
    });
    assert!(build_sif_with_options(
        &p,
        &params,
        mesh.as_ref(),
        &ElmerExportOptions {
            mode: ElmerPhysicsMode::JouleHeating,
            time: ElmerTimeMode::SteadyState,
            ..Default::default()
        },
    )
    .is_err());
}

#[test]
fn elmer_export_strict_validation_and_multi_bc_merging() {
    use crate::model::{ElectroBc, ElectroBcKind, HeatBc, HeatBcKind};
    let (mut project, params, mesh) = demo_case();

    // 1. Multiple HeatFlux + Convection BCs on the same boundary must all be preserved.
    project.physics.heat.boundaries = vec![
        HeatBc {
            id: 1,
            boundary: 1,
            kind: HeatBcKind::Temperature,
            value: "320 + 10*x".into(),
            h: "0".into(),
            t_inf: "293.15".into(),
            selection: None,
            named_selection_id: None,
        },
        HeatBc {
            id: 2,
            boundary: 2,
            kind: HeatBcKind::HeatFlux,
            value: "100".into(),
            h: "0".into(),
            t_inf: "293.15".into(),
            selection: None,
            named_selection_id: None,
        },
        HeatBc {
            id: 3,
            boundary: 2,
            kind: HeatBcKind::HeatFlux,
            value: "50".into(),
            h: "0".into(),
            t_inf: "293.15".into(),
            selection: None,
            named_selection_id: None,
        },
        HeatBc {
            id: 4,
            boundary: 2,
            kind: HeatBcKind::Convection,
            value: "0".into(),
            h: "20".into(),
            t_inf: "300".into(),
            selection: None,
            named_selection_id: None,
        },
    ];
    let deck = build_sif(&project, &params, &mesh).unwrap();
    // Spatial initial temperature must be preserved via MATC, not substituted with 293.15.
    assert!(deck.contains("Initial Condition 1\n  Temperature = Variable Coordinate"));
    let bc2_pos = deck.find("Target Boundaries(1) = 2\n").unwrap();
    let bc2_end = deck[bc2_pos..].find("End\n").unwrap() + bc2_pos;
    let bc2 = &deck[bc2_pos..bc2_end];
    assert!(bc2.contains("Heat Flux = Real 150.000000000"));
    assert!(bc2.contains("Heat Transfer Coefficient = Real 20.000000000"));

    // 2. Multiple SurfaceCharge BCs on one boundary accumulate in Electrostatics.
    project.physics.kind = PhysicsKind::Electrostatics;
    project.physics.electro.boundaries = vec![
        ElectroBc { id: 1, boundary: 1, kind: ElectroBcKind::Ground, value: "0".into(), selection: None, named_selection_id: None },
        ElectroBc { id: 2, boundary: 2, kind: ElectroBcKind::SurfaceCharge, value: "1e-9".into(), selection: None, named_selection_id: None },
        ElectroBc { id: 3, boundary: 2, kind: ElectroBcKind::SurfaceCharge, value: "2e-9".into(), selection: None, named_selection_id: None },
    ];
    let es_deck = build_sif(&project, &params, &mesh).unwrap();
    assert!(es_deck.contains("Surface Charge Density = Real 3.0000000000e-9"));

    // 3. Spatial material expression must be rejected instead of falling back to 1.0.
    let mid = mesh.domains[0].material;
    project.materials[mid].eps_r = "2 + x".into();
    assert!(build_sif(&project, &params, &mesh).is_err());
    project.materials[mid].eps_r = "1.0".into();

    // 4. Undefined parameter in non-spatial BC must fail instead of falling back to default.
    project.physics.electro.boundaries[1].value = "missing_param".into();
    assert!(build_sif(&project, &params, &mesh).is_err());

    // 5. Spatial remainder (%) must be rejected because MATC lacks a valid inline signed-rem expression.
    let rem_ast = crate::expr::parse("(x - 1) % 2").unwrap();
    assert!(expr_to_matc(&rem_ast, &params).is_err());

    // 6. Negative convection coefficient must be rejected.
    project.physics.kind = PhysicsKind::HeatTransfer;
    project.physics.heat.boundaries = vec![HeatBc {
        id: 1,
        boundary: 1,
        kind: HeatBcKind::Convection,
        value: "0".into(),
        h: "-10".into(),
        t_inf: "300".into(),
        selection: None,
        named_selection_id: None,
    }];
    assert!(build_sif(&project, &params, &mesh).is_err());

    // 7. Combining a spatial flux with an unevaluable scalar flux (1 / 0) must be rejected.
    project.physics.heat.boundaries = vec![
        HeatBc {
            id: 1,
            boundary: 1,
            kind: HeatBcKind::HeatFlux,
            value: "10*x".into(),
            h: "0".into(),
            t_inf: "300".into(),
            selection: None,
            named_selection_id: None,
        },
        HeatBc {
            id: 2,
            boundary: 1,
            kind: HeatBcKind::HeatFlux,
            value: "1 / 0".into(),
            h: "0".into(),
            t_inf: "300".into(),
            selection: None,
            named_selection_id: None,
        },
    ];
    assert!(build_sif(&project, &params, &mesh).is_err());

    // 8. Mixing Dirichlet Temperature + HeatFlux on the same boundary must be rejected.
    project.physics.heat.boundaries = vec![
        HeatBc {
            id: 1,
            boundary: 1,
            kind: HeatBcKind::Temperature,
            value: "300".into(),
            h: "0".into(),
            t_inf: "300".into(),
            selection: None,
            named_selection_id: None,
        },
        HeatBc {
            id: 2,
            boundary: 1,
            kind: HeatBcKind::HeatFlux,
            value: "50".into(),
            h: "0".into(),
            t_inf: "300".into(),
            selection: None,
            named_selection_id: None,
        },
    ];
    assert!(build_sif(&project, &params, &mesh).is_err());

    // 9. Spatial convection coefficient with built-in constant (pi) must succeed,
    //    while one evaluating negative on the boundary must be rejected.
    project.physics.heat.boundaries = vec![HeatBc {
        id: 1,
        boundary: 1,
        kind: HeatBcKind::Convection,
        value: "0".into(),
        h: "10 + sin(pi*x)".into(),
        t_inf: "300".into(),
        selection: None,
        named_selection_id: None,
    }];
    assert!(build_sif(&project, &params, &mesh).is_ok());

    project.physics.heat.boundaries[0].h = "-10 + 0*x".into();
    assert!(build_sif(&project, &params, &mesh).is_err());

    // 10. Overflowing sum of finite boundary loads must be rejected.
    project.physics.heat.boundaries = vec![
        HeatBc {
            id: 1,
            boundary: 1,
            kind: HeatBcKind::HeatFlux,
            value: "1e308".into(),
            h: "0".into(),
            t_inf: "300".into(),
            selection: None,
            named_selection_id: None,
        },
        HeatBc {
            id: 2,
            boundary: 1,
            kind: HeatBcKind::HeatFlux,
            value: "1e308".into(),
            h: "0".into(),
            t_inf: "300".into(),
            selection: None,
            named_selection_id: None,
        },
    ];
    assert!(build_sif(&project, &params, &mesh).is_err());
}

#[test]
fn scalar_results_are_parsed() {
    let dir = std::env::temp_dir().join("physiccraft_elmer_scalars");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("scalar_results");
    std::fs::write(&p, "Temperature 301.25\nMaxTemperature 344.7\n").unwrap();
    let parsed = parse_elmer_scalar_results(&p).unwrap();
    assert_eq!(parsed.len(), 2);
    assert_eq!(
        parsed[0],
        ElmerScalar { name: "Temperature".into(), value: 301.25 }
    );
    assert!(std::fs::remove_file(&p).is_ok());
    assert!(parse_elmer_scalar_results(&p).is_none());
}

#[test]
fn residual_and_iteration_lines_are_parsed() {
    assert_eq!(
        parse_elmer_line("    10   1.23456E-04"),
        Some(ElmerLine::Residual(10, 1.23456e-4))
    );
    assert_eq!(parse_elmer_line("MAIN: Steady state iteration: 3"), Some(ElmerLine::Iteration(3)));
    assert_eq!(
        parse_elmer_line("MAIN: Time:   1/20   1.0000000E-01"),
        Some(ElmerLine::TimeStep("1/20   1.0000000E-01".into()))
    );
    assert!(matches!(parse_elmer_line("random text"), Some(ElmerLine::Other(_))));
    assert_eq!(parse_elmer_line("   "), None);
    assert_eq!(parse_elmer_line("1 2 3"), Some(ElmerLine::Other("1 2 3".into())));
}

#[test]
fn ascii_vtu_scalar_is_read() {
    let dir = std::env::temp_dir().join("physiccraft_vtu");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("case_t0001.vtu");
    std::fs::write(
        &p,
        r#"<VTKFile type="UnstructuredGrid">
 <UnstructuredGrid>
  <Piece NumberOfPoints="3">
   <PointData Scalars="temperature">
<DataArray Name="Temperature" type="Float64" format="ascii">300.0 310.5 320.25</DataArray>
   </PointData>
  </Piece>
 </UnstructuredGrid>
</VTKFile>"#,
    )
    .unwrap();
    let v = read_vtu_scalar(&p, "temperature", 3).unwrap();
    assert_eq!(v, vec![300.0, 310.5, 320.25]);
    assert!(read_vtu_scalar(&p, "velocity", 3).is_err());
    assert!(read_vtu_scalar(&p, "temperature", 2).is_err());
}

#[test]
fn latest_vtu_is_found() {
    let dir = std::env::temp_dir().join("physiccraft_vtu_pick");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for n in ["case_t0001.vtu", "case_t0010.vtu", "case.sif"] {
        std::fs::write(dir.join(n), b"x").unwrap();
    }
    let found = find_latest_vtu(&dir, "case").unwrap();
    assert!(found.to_string_lossy().ends_with("case_t0010.vtu"));
    assert!(find_latest_vtu(&dir, "other").is_none());
}

fn require_elmer_solver() -> Option<String> {
    match find_elmer_solver() {
        Ok(s) => Some(s),
        Err(e) => {
            let is_truthy = |key: &str| {
                std::env::var(key)
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes"))
                    .unwrap_or(false)
            };
            if is_truthy("REQUIRE_ELMER") || is_truthy("PHYSICSCRAFT_REQUIRE_EXTERNAL_SOLVERS") {
                panic!("REQUIRE_ELMER / PHYSICSCRAFT_REQUIRE_EXTERNAL_SOLVERS is set but ElmerSolver was not found: {e}");
            }
            eprintln!("skip: {e} (set REQUIRE_ELMER=1 or PHYSICSCRAFT_REQUIRE_EXTERNAL_SOLVERS=1 to fail instead of skipping)");
            None
        }
    }
}

fn run_elmer_and_internal(project: &Project, tag: &str) -> Option<(f64, f64, f64, f64)> {
    let solver = require_elmer_solver()?;
    use crate::fem::solve_case;
    use crate::geometry::resolve_features;
    use crate::mesh::generate_mesh;
    let params = project.param_map();
    let features = resolve_features(project, &params).unwrap();
    let mesh = generate_mesh(project, &params).unwrap();
    let dir = std::env::temp_dir().join(format!("physiccraft_elmer_{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    write_elmer_case(project, &params, mesh.as_ref(), &dir).unwrap();
    let status = std::process::Command::new(&solver)
        .arg("case.sif")
        .current_dir(&dir)
        .output()
        .expect("run ElmerSolver");
    assert!(
        status.status.success(),
        "ElmerSolver failed: {}",
        String::from_utf8_lossy(&status.stderr)
    );
    let vtu = find_latest_vtu(&dir, "case")
        .or_else(|| find_latest_vtu(&dir.join("mesh"), "case"))
        .expect("ResultOutputSolver wrote a VTU");
    let elmer = read_vtu_scalar(&vtu, "temperature", mesh.nodes.len()).expect("read Temperature");
    let internal = solve_case(
        project,
        &params,
        mesh.as_ref(),
        &features,
        &std::sync::atomic::AtomicBool::new(false),
        &mut |_, _, _| {},
    )
    .expect("internal solve");
    let (min_e, max_e) = elmer
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
    Some((min_e, max_e, internal.0.min, internal.0.max))
}

/// Run a constant-source case through ElmerSolver and assert tight (< 1e-3 K)
/// agreement with the internal solver (exact quadrature match on linear tets).
#[test]
fn elmer_solver_matches_internal_constant_source() {
    let mut project = Project::demo();
    project.mesh.preset = MeshPreset::Coarser;
    project.physics.heat.domain_sources[0].expression = "Q0 * 0.1".into();
    let Some((min_e, max_e, min_i, max_i)) = run_elmer_and_internal(&project, "const") else {
        return;
    };
    assert!(max_e > min_e + 0.5, "Elmer returned a flat field: {min_e}..{max_e}");
    assert!(
        (min_e - min_i).abs() < 1e-3 && (max_e - max_i).abs() < 1e-3,
        "constant-source min/max differ: elmer {min_e}/{max_e} vs internal {min_i}/{max_i}"
    );
}

/// Run the spatial Gaussian demo case through ElmerSolver. Because the
/// internal solver integrates `Q(x,y,z)` at tet centroids while Elmer uses
/// higher-order Gauss quadrature, a coarser mesh exhibits a small quadrature
/// delta on the peak temperature.
#[test]
fn elmer_solver_matches_the_internal_solve() {
    let mut project = Project::demo();
    project.mesh.preset = MeshPreset::Coarser;
    let Some((min_e, max_e, min_i, max_i)) = run_elmer_and_internal(&project, "demo") else {
        return;
    };
    let delta_i = (max_i - min_i).max(1.0);
    assert!(max_e > min_e + 0.5, "Elmer returned a flat field: {min_e}..{max_e}");
    assert!(
        (min_e - min_i).abs() < 1e-3 && (max_e - max_i).abs() / delta_i < 0.05,
        "spatial demo min/max differ: elmer {min_e}/{max_e} vs internal {min_i}/{max_i}"
    );
}

#[test]
fn elmer_export_emits_mortar_bc_for_enabled_identity_pair() {
    use crate::mesh::generate_mesh;
    use crate::model::{
        GeometryFeature, GeometryFinalization, GeometryKind, HeatBc, HeatBcKind,
    };
    let mut p = Project::demo();
    p.geometry_finalization = GeometryFinalization::FormAssembly;
    p.geometry = vec![
        GeometryFeature {
            name: "左块".into(),
            material: 0,
            kind: GeometryKind::Box {
                width: "0.05".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.0".into(), "0.0".into(), "0.0".into()],
        },
        GeometryFeature {
            name: "右块".into(),
            material: 0,
            kind: GeometryKind::Box {
                width: "0.05".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.05".into(), "0.0".into(), "0.0".into()],
        },
    ];
    p.physics.heat.boundaries = vec![
        HeatBc {
            id: 1,
            selection: None,
            boundary: 1,
            kind: HeatBcKind::Temperature,
            value: "300".into(),
            h: "0".into(),
            t_inf: "300".into(),
            named_selection_id: None,
        },
        HeatBc {
            id: 2,
            selection: None,
            boundary: 8,
            kind: HeatBcKind::Temperature,
            value: "400".into(),
            h: "0".into(),
            t_inf: "300".into(),
            named_selection_id: None,
        },
    ];
    p.mesh.preset = MeshPreset::Coarser;
    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();
    assert_eq!(mesh.identity_pairs.len(), 1);
    p.sync_identity_pairs(mesh.identity_pairs.clone());

    let sif_on = build_sif(&p, &params, mesh.as_ref()).unwrap();
    assert!(sif_on.contains("Apply Mortar BCs = Logical True"));
    assert!(sif_on.contains(r#"Name = "ap1 destination""#));
    assert!(sif_on.contains(r#"Name = "ap1 source""#));
    assert!(sif_on.contains("Mortar BC = Integer "));

    // Disabled pair must emit neither Apply Mortar BCs nor Mortar BC.
    p.identity_pairs[0].enabled = false;
    let sif_off = build_sif(&p, &params, mesh.as_ref()).unwrap();
    assert!(!sif_off.contains("Apply Mortar BCs"));
    assert!(!sif_off.contains("Mortar BC"));
}

#[test]
fn elmer_export_preserves_multiple_contacts_on_shared_boundary() {
    use crate::mesh::generate_mesh;
    use crate::model::{
        GeometryFeature, GeometryFinalization, GeometryKind, HeatBc, HeatBcKind,
    };
    let mut p = Project::demo();
    p.geometry_finalization = GeometryFinalization::FormAssembly;
    // Large block A (+X face = boundary 2) touched by two separated blocks B and C.
    p.geometry = vec![
        GeometryFeature {
            name: "母块A".into(),
            material: 0,
            kind: GeometryKind::Box { width: "0.05".into(), depth: "0.12".into(), height: "0.04".into() },
            position: ["0.0".into(), "0.0".into(), "0.0".into()],
        },
        GeometryFeature {
            name: "子块B".into(),
            material: 0,
            kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0.05".into(), "-0.04".into(), "0.0".into()],
        },
        GeometryFeature {
            name: "子块C".into(),
            material: 0,
            kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0.05".into(), "0.04".into(), "0.0".into()],
        },
    ];
    p.physics.heat.boundaries = vec![
        HeatBc {
            id: 1,
            boundary: 1,
            selection: None,
            kind: HeatBcKind::Temperature,
            value: "300".into(),
            h: "0".into(),
            t_inf: "300".into(),
            named_selection_id: None,
        },
    ];
    p.mesh.preset = MeshPreset::Coarser;
    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();
    assert_eq!(mesh.identity_pairs.len(), 2, "expected 2 pairs sharing A's +X boundary");
    p.sync_identity_pairs(mesh.identity_pairs.clone());

    let sif = build_sif(&p, &params, mesh.as_ref()).unwrap();
    assert!(sif.contains("Apply Mortar BCs = Logical True"));
    assert!(sif.contains(r#"Name = "ap1 destination""#));
    assert!(sif.contains(r#"Name = "ap1 source""#));
    assert!(sif.contains(r#"Name = "ap2 destination""#));
    assert!(sif.contains(r#"Name = "ap2 source""#));
    assert_eq!(sif.matches("Mortar BC = Integer ").count(), 2);
}

#[test]
fn joule_heating_physics_auto_emits_coupled_elmer_solvers() {
    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::JouleHeating;
    p.mesh.preset = MeshPreset::Coarser;
    p.physics.current.boundaries = vec![
        crate::model::CurrentBc {
            id: 1,
            boundary: 1,
            selection: None,
            kind: crate::model::CurrentBcKind::Ground,
            value: "0".into(),
            named_selection_id: None,
        },
        crate::model::CurrentBc {
            id: 2,
            boundary: 2,
            selection: None,
            kind: crate::model::CurrentBcKind::Potential,
            value: "5".into(),
            named_selection_id: None,
        },
    ];
    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();
    let sif = build_sif(&p, &params, mesh.as_ref()).unwrap();
    assert!(sif.contains("StatCurrentSolve"), "missing StatCurrentSolve in JouleHeating SIF");
    assert!(sif.contains("HeatSolve"), "missing HeatSolve in JouleHeating SIF");
    assert!(sif.contains("Joule Heating = Logical True"), "missing Joule Heating flag in SIF");

    // Transient export preserves project.study.initial_temp.
    p.study.initial_temp = "315.5".into();
    let trans_opts = ElmerExportOptions {
        mode: ElmerPhysicsMode::Auto,
        time: ElmerTimeMode::Transient {
            timestep_size: 0.5,
            timestep_intervals: 5,
            output_interval: 1,
            bdf_order: 1,
        },
        ..Default::default()
    };
    let trans_sif = build_sif_with_options(&p, &params, mesh.as_ref(), &trans_opts).unwrap();
    assert!(trans_sif.contains("Temperature = Real 315.500000000"), "transient SIF must use study.initial_temp");

    // Scalar variable named `x` must be evaluated as a scalar parameter, not MATC coordinate tx(0).
    p.study.initial_temp = "x".into();
    assert!(build_sif_with_options(&p, &params, mesh.as_ref(), &trans_opts).is_err());
    let mut params_with_x = params.clone();
    params_with_x.insert("x".into(), 315.0);
    let trans_sif_x = build_sif_with_options(&p, &params_with_x, mesh.as_ref(), &trans_opts).unwrap();
    assert!(trans_sif_x.contains("Temperature = Real 315.000000000"));
    assert!(!trans_sif_x.contains("Temperature = Variable Coordinate"));

    // Blank additional heat source in JouleHeating must be rejected like internal FEM.
    p.physics.heat.domain_sources = vec![crate::model::DomainCondition {
        domain: 0,
        expression: "   ".into(),
    }];
    assert!(build_sif(&p, &params, mesh.as_ref()).is_err());
}

#[test]
fn elmer_export_solid_mechanics_generates_stress_solve_sif() {
    use crate::model::{
        DomainCondition, GeometryFeature, GeometryFinalization, GeometryKind, SolidBc,
        SolidBcKind,
    };

    let mk_bc = |id, boundary, kind, values: [&str; 3]| SolidBc {
        id,
        boundary,
        selection: None,
        kind,
        values: [values[0].into(), values[1].into(), values[2].into()],
        mask: [true; 3],
        named_selection_id: None,
    };

    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.mesh.preset = MeshPreset::Coarser;
    p.geometry = vec![GeometryFeature {
        name: "结构件".into(),
        material: 6,
        kind: GeometryKind::Box { width: "0.10".into(), depth: "0.04".into(), height: "0.04".into() },
        position: ["0.05".into(), "0.0".into(), "0.0".into()],
    }];
    p.physics.solid.domain_sources = vec![DomainCondition {
        domain: 0,
        expression: "0, 0, -1000*(1 + z)".into(),
    }];
    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();
    let bid = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
    p.physics.solid.boundaries = vec![
        mk_bc(1, bid("-X"), SolidBcKind::FixedConstraint, ["0", "0", "0"]),
        mk_bc(2, bid("+X"), SolidBcKind::BoundaryLoad, ["0", "0", "-1e6"]),
        mk_bc(3, bid("+X"), SolidBcKind::BoundaryLoad, ["0", "0", "-2e6"]),
        mk_bc(4, bid("-Y"), SolidBcKind::Roller, ["0", "0", "0"]),
    ];

    let deck = build_sif(&p, &params, mesh.as_ref()).unwrap();
    assert!(deck.contains("Procedure = \"StressSolve\" \"StressSolver\""));
    assert!(deck.contains("Variable = -dofs 3 Displacement"));
    assert!(deck.contains("Variable DOFs = 3"));
    assert!(deck.contains("Calculate Stresses = Logical True"));
    assert!(deck.contains("Youngs modulus = Real "));
    assert!(deck.contains("Poisson ratio = Real "));
    assert!(deck.contains("Stress Bodyforce 3 = Variable Coordinate"));
    assert!(deck.contains("Displacement 1 = Real 0.0"));
    assert!(deck.contains("Displacement 2 = Real 0.0"));
    assert!(deck.contains("Force 3 = Real -3000000"));
    assert_eq!(deck.matches("Force 3 =").count(), 1);

    // Zero Poisson ratio (valid in (-0.99, 0.4999)) must succeed, while 0.5 must fail.
    p.materials[6].poisson_ratio = "0.0".into();
    assert!(build_sif(&p, &params, mesh.as_ref()).is_ok());
    p.materials[6].poisson_ratio = "0.5".into();
    assert!(build_sif(&p, &params, mesh.as_ref()).is_err());
    p.materials[6].poisson_ratio = "0.30".into();

    // Malformed body force must fail instead of silently zeroing.
    p.physics.solid.domain_sources[0].expression = "0, bad_param".into();
    assert!(build_sif(&p, &params, mesh.as_ref()).is_err());

    // 3-component VTU displacement parsing.
    let dir = std::env::temp_dir().join("physiccraft_vtu_vec3");
    std::fs::create_dir_all(&dir).unwrap();
    let vp = dir.join("solid_t0001.vtu");
    std::fs::write(
        &vp,
        r#"<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece NumberOfPoints="2"><PointData><DataArray Name="displacement" NumberOfComponents="3" type="Float64" format="ascii">1.0 2.0 3.0 4.0 5.0 6.0</DataArray></PointData></Piece></UnstructuredGrid></VTKFile>"#,
    )
    .unwrap();
    let disp_vtu = read_vtu_vector3(&vp, "displacement", 2).unwrap();
    assert_eq!(disp_vtu, vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);

    // FormAssembly solid mechanics Mortar BC + explicit BC exclusion on contact face.
    let mut pa = Project::demo();
    pa.physics.kind = PhysicsKind::SolidMechanics;
    pa.geometry_finalization = GeometryFinalization::FormAssembly;
    pa.mesh.preset = MeshPreset::Coarser;
    pa.geometry = vec![
        GeometryFeature {
            name: "左块".into(),
            material: 6,
            kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0.025".into(), "0.0".into(), "0.0".into()],
        },
        GeometryFeature {
            name: "右块".into(),
            material: 6,
            kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0.075".into(), "0.0".into(), "0.0".into()],
        },
    ];
    pa.physics.solid.domain_sources.clear();
    let params_a = pa.param_map();
    let mesh_a = generate_mesh(&pa, &params_a).unwrap();
    pa.sync_identity_pairs(mesh_a.identity_pairs.clone());
    let lx = mesh_a.boundaries.iter().find(|b| b.domain == 0 && b.name.contains("-X")).unwrap().id;
    let rx = mesh_a.boundaries.iter().find(|b| b.domain == 1 && b.name.contains("+X")).unwrap().id;
    pa.physics.solid.boundaries = vec![
        mk_bc(1, lx, SolidBcKind::FixedConstraint, ["0", "0", "0"]),
        mk_bc(2, rx, SolidBcKind::BoundaryLoad, ["1e7", "0", "0"]),
    ];
    let deck_a = build_sif(&pa, &params_a, mesh_a.as_ref()).unwrap();
    assert!(deck_a.contains("Apply Mortar BCs = Logical True"));
    assert!(deck_a.contains("Mortar BC = Integer "));
}

#[test]
fn elmer_export_thermal_stress_electro_thermal_and_eigenfrequency() {
    use crate::model::{CurrentBc, CurrentBcKind, HeatBc, HeatBcKind, SolidBc, SolidBcKind, StudyKind};

    let mut p = Project::demo();
    p.mesh.preset = MeshPreset::Coarser;
    p.physics.kind = PhysicsKind::ThermalStress;
    p.physics.solid.ref_temperature = "293.15".into();
    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();
    let bx0 = mesh.boundaries.iter().find(|b| b.name.contains("-X")).unwrap().id;
    let bx1 = mesh.boundaries.iter().find(|b| b.name.contains("+X")).unwrap().id;

    p.physics.heat.boundaries = vec![HeatBc {
        id: 1,
        boundary: bx0,
        kind: HeatBcKind::Temperature,
        value: "350".into(),
        h: "10".into(),
        t_inf: "293.15".into(),
        selection: None,
        named_selection_id: None,
    }];
    p.physics.solid.boundaries = vec![SolidBc {
        id: 1,
        boundary: bx0,
        kind: SolidBcKind::FixedConstraint,
        values: ["0".into(), "0".into(), "0".into()],
        mask: [true, true, true],
        selection: None,
        named_selection_id: None,
    }];
    let deck_ts = build_sif(&p, &params, mesh.as_ref()).unwrap();
    assert!(deck_ts.contains("Active Solvers(2) = 1 2"));
    assert!(deck_ts.contains("Procedure = \"HeatSolve\" \"HeatSolver\""));
    assert!(deck_ts.contains("Procedure = \"StressSolve\" \"StressSolver\""));
    assert!(deck_ts.contains("Heat Expansion Coefficient = Real "));
    assert!(deck_ts.contains("Reference Temperature = Real 293.15"));
    assert!(deck_ts.contains("Displacement 1 = Real 0.0"));
    assert!(deck_ts.contains("Temperature = Real 350"));

    // ElectroThermalStress (3-way coupling)
    p.physics.kind = PhysicsKind::ElectroThermalStress;
    p.physics.current.boundaries = vec![
        CurrentBc { id: 1, boundary: bx0, kind: CurrentBcKind::Ground, value: "0".into(), selection: None, named_selection_id: None },
        CurrentBc { id: 2, boundary: bx1, kind: CurrentBcKind::Potential, value: "1.0".into(), selection: None, named_selection_id: None },
    ];
    let deck_ets = build_sif(&p, &params, mesh.as_ref()).unwrap();
    assert!(deck_ets.contains("Active Solvers(3) = 1 2 3"));
    assert!(deck_ets.contains("Procedure = \"StatCurrentSolve\" \"StatCurrentSolver\""));
    assert!(deck_ets.contains("Joule Heat = Logical True"));

    // Eigenfrequency study
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.study.kind = StudyKind::Eigenfrequency;
    p.study.eigen_modes = 5;
    p.study.eigen_shift_hz = "50.0".into();
    let deck_eig = build_sif(&p, &params, mesh.as_ref()).unwrap();
    assert!(deck_eig.contains("Eigen Analysis = Logical True"));
    assert!(deck_eig.contains("Eigen System Values = Integer 5"));
    assert!(deck_eig.contains("Eigen System Select = Smallest Magnitude"));
    assert!(deck_eig.contains("Eigen System Shift = Real "));
    assert!(!deck_eig.contains("Quasi Stationary = Logical True"));

    // Invalid / negative eigen_shift_hz must fail instead of silently dropping shift
    p.study.eigen_shift_hz = "-10.0".into();
    assert!(build_sif(&p, &params, mesh.as_ref()).is_err());
    p.study.eigen_shift_hz = "undefined_f0".into();
    assert!(build_sif(&p, &params, mesh.as_ref()).is_err());
    p.study.eigen_shift_hz = "0.0".into();
    let deck_eig0 = build_sif(&p, &params, mesh.as_ref()).unwrap();
    assert!(!deck_eig0.contains("Eigen System Shift ="));

    // Coupled ThermalStress in Eigenfrequency resolves to structural-only modal export
    // without requiring heat/current BCs.
    p.physics.kind = PhysicsKind::ThermalStress;
    p.physics.heat.boundaries.clear();
    p.physics.current.boundaries.clear();
    let deck_coupled_eig = build_sif(&p, &params, mesh.as_ref()).unwrap();
    assert!(deck_coupled_eig.contains("Active Solvers(1) = 1"));
    assert!(deck_coupled_eig.contains("Eigen Analysis = Logical True"));
    assert!(!deck_coupled_eig.contains("HeatSolve"));

    // Transient ThermalStress emits Quasi Stationary = Logical True on StressSolver
    p.study.kind = StudyKind::Stationary;
    p.physics.heat.boundaries = vec![HeatBc {
        id: 1,
        boundary: bx0,
        kind: HeatBcKind::Temperature,
        value: "350".into(),
        h: "10".into(),
        t_inf: "293.15".into(),
        selection: None,
        named_selection_id: None,
    }];
    let transient_opts = ElmerExportOptions {
        mode: ElmerPhysicsMode::Auto,
        time: ElmerTimeMode::Transient {
            timestep_size: 1.0,
            timestep_intervals: 5,
            output_interval: 1,
            bdf_order: 2,
        },
        ..Default::default()
    };
    let deck_tr = build_sif_with_options(&p, &params, mesh.as_ref(), &transient_opts).unwrap();
    assert!(deck_tr.contains("Quasi Stationary = Logical True"));

    // Spatial thermal expansion must use Variable Coordinate / MATC even if a global
    // variable shares a coordinate name like `x`.
    let mut params_with_x = params.clone();
    params_with_x.insert("x".into(), 2.0);
    p.materials[mesh.domains[0].material].thermal_expansion = "1e-5*(1 + x)".into();
    let deck_spatial_cte = build_sif(&p, &params_with_x, mesh.as_ref()).unwrap();
    assert!(deck_spatial_cte.contains("Heat Expansion Coefficient = Variable Coordinate"));
}

#[test]
fn elmer_export_laminar_flow_conjugate_heat_and_frequency_domain() {
    use crate::model::{FluidBc, FluidBcKind, HeatBc, HeatBcKind, SolidBc, SolidBcKind, StudyKind};

    let mut p = Project::demo();
    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();
    let bx0 = mesh.boundaries.iter().find(|b| b.name.contains("-X")).unwrap().id;
    let bx1 = mesh.boundaries.iter().find(|b| b.name.contains("+X")).unwrap().id;

    // 1. LaminarFlow SIF
    p.physics.kind = PhysicsKind::LaminarFlow;
    p.study.kind = StudyKind::Stationary;
    p.physics.fluid.boundaries = vec![
        FluidBc { id: 1, boundary: bx0, selection: None, kind: FluidBcKind::Inlet, velocity: ["0.05".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
        FluidBc { id: 2, boundary: bx1, selection: None, kind: FluidBcKind::Outlet, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
    ];
    let deck_flow = build_sif(&p, &params, mesh.as_ref()).unwrap();
    assert!(deck_flow.contains("Procedure = \"FlowSolve\" \"FlowSolver\""));
    assert!(deck_flow.contains("Viscosity = Real "));
    assert!(deck_flow.contains("Velocity 1 = Real 0.05"));
    assert!(deck_flow.contains("Pressure = Real 0"));
    assert!(deck_flow.contains("Noslip wall BC = Logical True"));

    // 2. ConjugateHeatTransfer SIF
    p.physics.kind = PhysicsKind::ConjugateHeatTransfer;
    p.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: bx0, selection: None, kind: HeatBcKind::Temperature, value: "350".into(), h: "10".into(), t_inf: "293.15".into(), named_selection_id: None },
    ];
    let deck_cht = build_sif(&p, &params, mesh.as_ref()).unwrap();
    assert!(deck_cht.contains("Active Solvers(2) = 1 2"));
    assert!(deck_cht.contains("Procedure = \"FlowSolve\" \"FlowSolver\""));
    assert!(deck_cht.contains("Procedure = \"HeatSolve\" \"HeatSolver\""));
    assert!(deck_cht.contains("Convection = Computed"));

    // 3. FrequencyDomain SIF (single-frequency supported; multi-frequency rejected; negative damping rejected)
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.study.kind = StudyKind::FrequencyDomain;
    p.study.freq_start_hz = "120".into();
    p.study.freq_end_hz = "500".into();
    p.study.freq_steps = 5;
    p.study.damping_alpha = "0.5".into();
    p.study.damping_beta = "1e-5".into();
    p.physics.solid.boundaries = vec![
        SolidBc { id: 1, boundary: bx0, selection: None, kind: SolidBcKind::FixedConstraint, values: ["0".into(), "0".into(), "0".into()], mask: [true; 3], named_selection_id: None },
        SolidBc { id: 2, boundary: bx1, selection: None, kind: SolidBcKind::BoundaryLoad, values: ["1e5".into(), "0".into(), "0".into()], mask: [true; 3], named_selection_id: None },
    ];
    let deck_sweep = build_sif(&p, &params, mesh.as_ref()).expect("multi-point freq sweep should export Scanning SIF");
    assert!(deck_sweep.contains("Simulation Type = Scanning"));
    assert!(deck_sweep.contains("Timestep Intervals(1) = 5"));
    assert!(deck_sweep.contains("Harmonic Analysis = Logical True"));
    assert!(deck_sweep.contains("Frequency = Variable Time"));
    p.study.freq_steps = 1;
    let deck_freq = build_sif(&p, &params, mesh.as_ref()).unwrap();
    assert!(deck_freq.contains("Harmonic Analysis = Logical True"));
    assert!(deck_freq.contains("Frequency = Real 120"));
    assert!(deck_freq.contains("Rayleigh Damping = Logical True"));
    assert!(deck_freq.contains("Rayleigh Damping Alpha = Real 0.5"));
    assert!(deck_freq.contains("Rayleigh Damping Beta = Real 1.0000000000e-5"));

    p.study.damping_alpha = "-0.1".into();
    assert!(build_sif(&p, &params, mesh.as_ref()).is_err(), "negative damping should error");
    p.study.damping_alpha = "0.5".into();

    // 4. QuadraticP2 solid export is supported (emits 510/306 native mesh)
    p.mesh.element_order = crate::model::ElementOrder::QuadraticP2;
    assert!(build_sif(&p, &params, mesh.as_ref()).is_ok(), "QuadraticP2 should succeed on Elmer export");
}

#[test]
fn elmer_export_rejects_buckling_and_validates_j2_yield_stress() {
    let mut p = Project::demo_cantilever_frf();
    p.mesh.element_order = crate::model::ElementOrder::LinearP1;
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.mesh.preset = crate::model::MeshPreset::Coarser;
    let params = crate::model::evaluate_project_parameters(&p).0;
    let mesh = crate::mesh::generate_mesh(&p, &params).unwrap();
    let tmp = std::env::temp_dir().join("physiccraft_sif_buckling_j2_test");
    let _ = std::fs::remove_dir_all(&tmp);

    // 1. LinearBuckling must be rejected.
    p.study.kind = crate::model::StudyKind::LinearBuckling;
    let err_buck = write_elmer_case_with_options(&p, &params, &mesh, &tmp, &ElmerExportOptions::default()).unwrap_err();
    assert!(err_buck.contains("线性屈曲"), "expected buckling rejection, got: {err_buck}");

    let mat_idx = mesh.domains[0].material;

    // 2. Positive yield_stress must be rejected on solid export.
    p.study.kind = crate::model::StudyKind::Stationary;
    p.materials[mat_idx].yield_stress = "250e6".into();
    let err_pos = write_elmer_case_with_options(&p, &params, &mesh, &tmp, &ElmerExportOptions::default()).unwrap_err();
    assert!(err_pos.contains("J2 弹塑性"), "expected J2 rejection, got: {err_pos}");

    // 3. Negative yield_stress must be rejected as invalid.
    p.materials[mat_idx].yield_stress = "-1".into();
    let err_neg = write_elmer_case_with_options(&p, &params, &mesh, &tmp, &ElmerExportOptions::default()).unwrap_err();
    assert!(err_neg.contains("非负"), "expected negative yield_stress rejection, got: {err_neg}");

    // 4. Zero or blank yield_stress must succeed as linear elasticity.
    p.materials[mat_idx].yield_stress = "0".into();
    write_elmer_case_with_options(&p, &params, &mesh, &tmp, &ElmerExportOptions::default()).unwrap();
    p.materials[mat_idx].yield_stress.clear();
    write_elmer_case_with_options(&p, &params, &mesh, &tmp, &ElmerExportOptions::default()).unwrap();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn elmer_export_rejects_2d_solid_formulations_and_allows_inactive_heat_only() {
    use crate::mesh::generate_mesh;
    use crate::model::{PhysicsKind, SolidFormulation};

    let tmp = std::env::temp_dir().join("physiccraft_test_elmer_2d_guard");
    let _ = std::fs::remove_dir_all(&tmp);
    let mut p = Project::demo();
    p.mesh.preset = MeshPreset::Coarser;
    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();

    for formulation in [
        SolidFormulation::PlaneStress,
        SolidFormulation::PlaneStrain,
        SolidFormulation::Axisymmetric2D,
    ] {
        for kind in [PhysicsKind::SolidMechanics, PhysicsKind::ThermalStress] {
            let mut p2 = p.clone();
            p2.physics.kind = kind;
            p2.physics.solid.formulation = formulation;
            let err = write_elmer_case_with_options(
                &p2,
                &params,
                &mesh,
                &tmp,
                &ElmerExportOptions::default(),
            )
            .expect_err("Elmer 3D export must reject 2D structural formulations");
            assert!(err.contains("2D"), "unexpected error: {err}");
        }
    }

    // Heat-only export must succeed even when inactive solid.formulation is 2D
    let mut p_heat = p.clone();
    p_heat.physics.kind = PhysicsKind::HeatTransfer;
    p_heat.physics.solid.formulation = SolidFormulation::PlaneStress;
    write_elmer_case_with_options(
        &p_heat,
        &params,
        &mesh,
        &tmp,
        &ElmerExportOptions::default(),
    )
    .expect("HeatTransfer export should ignore inactive 2D solid formulation");

    // Active axisymmetric HeatTransfer must be rejected by Elmer 3D export
    p_heat.physics.heat.axisymmetric = true;
    let axi_err = write_elmer_case_with_options(
        &p_heat,
        &params,
        &mesh,
        &tmp,
        &ElmerExportOptions::default(),
    )
    .expect_err("Elmer 3D export must reject active axisymmetric HeatTransfer");
    assert!(axi_err.contains("2D"), "unexpected error: {axi_err}");

    // Axisymmetric JouleHeating with explicit ElectricCurrents-only override must also be rejected
    let mut p_joule = p_heat.clone();
    p_joule.physics.kind = PhysicsKind::JouleHeating;
    let mut ec_opts = ElmerExportOptions::default();
    ec_opts.mode = ElmerPhysicsMode::ElectricCurrents;
    let ec_err = write_elmer_case_with_options(&p_joule, &params, &mesh, &tmp, &ec_opts)
        .expect_err("Elmer ElectricCurrents override must reject active axisymmetric JouleHeating");
    assert!(ec_err.contains("2D"), "unexpected error: {ec_err}");

    // Dormant heat.axisymmetric = true must NOT block 3D SolidMechanics export
    let mut p_solid3d = p.clone();
    p_solid3d.physics.kind = PhysicsKind::SolidMechanics;
    p_solid3d.physics.solid.formulation = SolidFormulation::default();
    p_solid3d.physics.heat.axisymmetric = true;
    write_elmer_case_with_options(
        &p_solid3d,
        &params,
        &mesh,
        &tmp,
        &ElmerExportOptions::default(),
    )
    .expect("3D SolidMechanics export should ignore dormant heat.axisymmetric");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn elmer_eigen_and_harmonic_vtu_readback() {
    // 1. Eigenvalue stdout parsing
    assert_eq!(
        parse_elmer_eigenvalue_line("EigenSolve:     1:  ( 3.94784176E+05,  0.00000000E+00 )"),
        Some((1, 3.94784176e5))
    );
    assert_eq!(
        parse_elmer_eigenvalue_line("EigenSolve:   2: 1.5791367E+06"),
        Some((2, 1.5791367e6))
    );
    assert_eq!(
        parse_elmer_line("EigenSolve:     1:  ( 3.94784176E+05,  0.00000000E+00 )"),
        Some(ElmerLine::Eigenvalue(1, 3.94784176e5))
    );

    let dir = std::env::current_dir().unwrap().join("target").join(format!("physiccraft_elmer_eig_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 2. Multi-file eigenmode VTUs (case_t0001.vtu, case_t0002.vtu)
    let vtu1 = dir.join("case_t0001.vtu");
    let vtu2 = dir.join("case_t0002.vtu");
    std::fs::write(
        &vtu1,
        r#"<VTKFile><UnstructuredGrid><Piece><PointData>
        <DataArray type="Float64" Name="displacement" NumberOfComponents="3" format="ascii">
        0 0 0  3 4 0
        </DataArray>
        <DataArray type="Float64" Name="vonmises" format="ascii">10.0 20.0</DataArray>
        </PointData></Piece></UnstructuredGrid></VTKFile>"#,
    )
    .unwrap();
    std::fs::write(
        &vtu2,
        r#"<VTKFile><UnstructuredGrid><Piece><PointData>
        <DataArray type="Float64" Name="displacement" NumberOfComponents="3" format="ascii">
        0 0 0  0 0 12
        </DataArray>
        </PointData></Piece></UnstructuredGrid></VTKFile>"#,
    )
    .unwrap();
    let vtus = find_all_vtus(&dir, "case");
    assert_eq!(vtus.len(), 2);
    let modes = load_elmer_eigen_vtu_results(&vtus, 2, PhysicsKind::SolidMechanics).unwrap();
    assert_eq!(modes.len(), 2);
    assert_eq!(modes[0].0, 1);
    assert!((modes[0].1.values[1] - 5.0).abs() < 1e-12);
    assert!(modes[0].1.von_mises.is_some());
    assert_eq!(modes[1].0, 2);
    assert!((modes[1].1.values[1] - 12.0).abs() < 1e-12);

    // 3. Single-file multi-mode VTU using Elmer's actual `displacement EigenMode1`/`EigenMode2` naming
    let vtu_single = dir.join("single_t0001.vtu");
    std::fs::write(
        &vtu_single,
        r#"<VTKFile><UnstructuredGrid><Piece><PointData>
        <DataArray type="Float64" Name="displacement EigenMode1" NumberOfComponents="3" format="ascii">
        1 0 0  0 2 0
        </DataArray>
        <DataArray type="Float64" Name="vonmises EigenMode1" format="ascii">11.0 22.0</DataArray>
        <DataArray type="Float64" Name="displacement EigenMode2" NumberOfComponents="3" format="ascii">
        0 0 3  4 0 0
        </DataArray>
        </PointData></Piece></UnstructuredGrid></VTKFile>"#,
    )
    .unwrap();
    let single_modes = load_elmer_eigen_vtu_results(&[(1, vtu_single)], 2, PhysicsKind::SolidMechanics).unwrap();
    assert_eq!(single_modes.len(), 2);
    assert!((single_modes[0].1.values[1] - 2.0).abs() < 1e-12);
    assert!(single_modes[0].1.von_mises.is_some());
    assert!((single_modes[1].1.values[0] - 3.0).abs() < 1e-12);

    // 3b. Multi-file numeric ordering (t0002 before t0010) and file-index mode numbering (gap preserves index 10)
    let vtu10 = dir.join("case_t0010.vtu");
    std::fs::write(
        &vtu10,
        r#"<VTKFile><UnstructuredGrid><Piece><PointData>
        <DataArray type="Float64" Name="displacement" NumberOfComponents="3" format="ascii">
        0 0 0  0 6 0
        </DataArray>
        </PointData></Piece></UnstructuredGrid></VTKFile>"#,
    )
    .unwrap();
    let vtus_gap = find_all_vtus(&dir, "case");
    assert_eq!(vtus_gap.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![1, 2, 10]);
    let modes_gap = load_elmer_eigen_vtu_results(&vtus_gap, 2, PhysicsKind::SolidMechanics).unwrap();
    assert_eq!(modes_gap[2].0, 10, "Mode index must follow actual VTU file index 10, not sequential 3");

    // 4. Harmonic complex VTU (`displacement re` + `displacement im`) must preserve displacement_imag
    let vtu_harm = dir.join("harm_t0001.vtu");
    std::fs::write(
        &vtu_harm,
        r#"<VTKFile><UnstructuredGrid><Piece><PointData>
        <DataArray type="Float64" Name="displacement re" NumberOfComponents="3" format="ascii">
        3 0 0  0 0 0
        </DataArray>
        <DataArray type="Float64" Name="displacement im" NumberOfComponents="3" format="ascii">
        0 4 0  0 0 5
        </DataArray>
        <DataArray type="Float64" Name="vonmises re" format="ascii">30.0 0.0</DataArray>
        <DataArray type="Float64" Name="vonmises im" format="ascii">40.0 10.0</DataArray>
        </PointData></Piece></UnstructuredGrid></VTKFile>"#,
    )
    .unwrap();
    let harm = load_elmer_harmonic_vtu_result(&vtu_harm, 2, PhysicsKind::SolidMechanics).unwrap();
    assert!((harm.values[0] - 5.0).abs() < 1e-12, "Complex RSS amplitude must be 5.0");
    assert!((harm.values[1] - 5.0).abs() < 1e-12);
    let disp_im = harm.displacement_imag.as_deref().expect("displacement_imag must be populated");
    assert!((disp_im[0][1] - 4.0).abs() < 1e-12);
    assert!((disp_im[1][2] - 5.0).abs() < 1e-12);
    let vm = harm.von_mises.as_deref().unwrap();
    assert!((vm[0] - 50.0).abs() < 1e-12);
    assert!((vm[1] - 10.0).abs() < 1e-12);

    // 5. VTU <CellData> isolation, binary format rejection, and malformed optional array error propagation
    let vtu_celldata = dir.join("celldata_only.vtu");
    std::fs::write(
        &vtu_celldata,
        r#"<VTKFile><UnstructuredGrid><Piece><PointData></PointData><CellData>
        <DataArray type="Float64" Name="displacement" NumberOfComponents="3" format="ascii">
        1 2 3  4 5 6
        </DataArray>
        </CellData></Piece></UnstructuredGrid></VTKFile>"#,
    )
    .unwrap();
    assert!(read_vtu_vector3(&vtu_celldata, "displacement", 2).is_err(), "Must not read <CellData> as nodal <PointData>");

    let vtu_binary_fmt = dir.join("binary_fmt.vtu");
    std::fs::write(
        &vtu_binary_fmt,
        r#"<VTKFile><UnstructuredGrid><Piece><PointData>
        <DataArray type="Float64" Name="displacement" NumberOfComponents="3" format="binary">
        AAAAAA==
        </DataArray>
        </PointData></Piece></UnstructuredGrid></VTKFile>"#,
    )
    .unwrap();
    let bin_err = read_vtu_vector3(&vtu_binary_fmt, "displacement", 2).unwrap_err();
    assert!(bin_err.contains("二进制字节数不匹配"), "unexpected error: {bin_err}");

    let vtu_bad_im = dir.join("harm_bad_im.vtu");
    std::fs::write(
        &vtu_bad_im,
        r#"<VTKFile><UnstructuredGrid><Piece><PointData>
        <DataArray type="Float64" Name="displacement re" NumberOfComponents="3" format="ascii">
        3 0 0  0 0 0
        </DataArray>
        <DataArray type="Float64" Name="displacement im" NumberOfComponents="3" format="ascii">
        0 4 0
        </DataArray>
        </PointData></Piece></UnstructuredGrid></VTKFile>"#,
    )
    .unwrap();
    assert!(
        load_elmer_harmonic_vtu_result(&vtu_bad_im, 2, PhysicsKind::SolidMechanics).is_err(),
        "Truncated displacement im must fail instead of silently falling back to zeros"
    );

    // 6. Elmer literal harmonic VTU naming (`displacement HarmonicMode1` + `displacement Im HarmonicMode1`)
    //    plus leading self-closing `<DataArray ... />` tag must not swallow subsequent arrays
    let vtu_elmer_harm = dir.join("harm_elmer_literal.vtu");
    std::fs::write(
        &vtu_elmer_harm,
        r#"<VTKFile><UnstructuredGrid><Piece><PointData>
        <DataArray type="Float64" Name="empty_meta" format="ascii" />
        <DataArray type="Float64" Name="displacement HarmonicMode1" NumberOfComponents="3" format="ascii">
        3 0 0  0 0 0
        </DataArray>
        <DataArray type="Float64" Name="displacement Im HarmonicMode1" NumberOfComponents="3" format="ascii">
        0 4 0  0 0 5
        </DataArray>
        <DataArray type="Float64" Name="vonmises HarmonicMode1" format="ascii">30.0 0.0</DataArray>
        <DataArray type="Float64" Name="vonmises Im HarmonicMode1" format="ascii">40.0 10.0</DataArray>
        </PointData></Piece></UnstructuredGrid></VTKFile>"#,
    )
    .unwrap();
    let harm_lit = load_elmer_harmonic_vtu_result(&vtu_elmer_harm, 2, PhysicsKind::SolidMechanics).unwrap();
    assert!((harm_lit.values[0] - 5.0).abs() < 1e-12);
    assert!((harm_lit.values[1] - 5.0).abs() < 1e-12);
    assert!((harm_lit.displacement_imag.as_deref().unwrap()[0][1] - 4.0).abs() < 1e-12);
    assert!((harm_lit.von_mises.as_deref().unwrap()[0] - 50.0).abs() < 1e-12);

    // Self-closing matching array must fail when expected_len > 0
    assert!(read_vtu_scalar(&vtu_elmer_harm, "empty_meta", 2).is_err());

    // 7. Verify FrequencyDomain SIF emits `Eigen Vector Component = String "complex"` in ResultOutputSolver
    let mut p_freq = Project::demo();
    p_freq.physics.kind = PhysicsKind::SolidMechanics;
    p_freq.study.kind = crate::model::StudyKind::FrequencyDomain;
    p_freq.study.freq_start_hz = "50.0".into();
    p_freq.study.freq_steps = 1;
    let params = p_freq.param_map();
    let mesh = crate::mesh::generate_mesh(&p_freq, &params).unwrap();
    let sif_freq = build_sif_with_options(&p_freq, &params, &mesh, &ElmerExportOptions::default()).unwrap();
    assert!(
        sif_freq.contains(r#"Eigen Vector Component = String "complex""#),
        "FrequencyDomain ResultOutputSolver must request complex harmonic VTU output"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn elmer_export_supports_temperature_dependent_nonlinear_materials() {
    // 1. HeatTransfer with nonlinear k(T)
    let (mut p_heat, params, mesh) = demo_case();
    p_heat.physics.kind = PhysicsKind::HeatTransfer;
    let mat_idx = p_heat.geometry[0].material;
    p_heat.materials[mat_idx].k_temp_coeff = "2.0e-3".into();
    let deck_heat = build_sif(&p_heat, &params, &mesh).unwrap();
    assert!(
        deck_heat.contains("Heat Conductivity = Variable Temperature")
            && deck_heat.contains("Real"),
        "expected Variable Temperature piecewise Real table for k(T):\n{deck_heat}"
    );

    // 2. JouleHeating with nonlinear k(T) and clamped sigma(T)
    let mut p_jh = p_heat.clone();
    p_jh.physics.kind = PhysicsKind::JouleHeating;
    p_jh.materials[mat_idx].sigma_temp_coeff = "3.9e-3".into();
    let deck_jh = build_sif(&p_jh, &params, &mesh).unwrap();
    assert!(
        deck_jh.contains("Heat Conductivity = Variable Temperature"),
        "JouleHeating must emit variable k(T)"
    );
    assert!(
        deck_jh.contains("Electric Conductivity = Variable Temperature")
            && deck_jh.contains("Real MATC")
            && deck_jh.contains("50.05"),
        "JouleHeating must emit clamped MATC variable sigma(T):
{deck_jh}"
    );

    // 3. ConjugateHeatTransfer with clamped nonlinear mu(T)
    let mut p_cht = p_heat.clone();
    p_cht.physics.kind = PhysicsKind::ConjugateHeatTransfer;
    p_cht.materials[mat_idx].mu_temp_coeff = "0.015".into();
    let deck_cht = build_sif(&p_cht, &params, &mesh).unwrap();
    assert!(
        deck_cht.contains("Viscosity = Variable Temperature")
            && deck_cht.contains("Real MATC")
            && deck_cht.contains("3.0"),
        "CHT must emit clamped MATC variable mu(T):
{deck_cht}"
    );

    // 3b. Subnormal/underflowing ak = 1e-305 must fall back to constant Real k without emitting inf
    let mut p_tiny_ak = p_heat.clone();
    p_tiny_ak.materials[mat_idx].k_temp_coeff = "1e-308".into();
    let deck_tiny = build_sif(&p_tiny_ak, &params, &mesh).unwrap();
    assert!(
        deck_tiny.contains("Heat Conductivity = Real ") && !deck_tiny.contains("inf"),
        "subnormal ak must fall back to constant Real k without inf:\n{deck_tiny}"
    );

    // 4. Negative k_temp_coeff must succeed with 4-point flat-clamped table
    let mut p_neg = p_heat.clone();
    p_neg.materials[mat_idx].k_temp_coeff = "-2.0e-3".into();
    let deck_neg = build_sif(&p_neg, &params, &mesh).unwrap();
    assert!(
        deck_neg.contains("Heat Conductivity = Variable Temperature"),
        "negative k_temp_coeff must emit Variable Temperature table:
{deck_neg}"
    );

    // 5. Explicit "0" temp coeff + stale ref_temp must export constant k without error
    let mut p_zero = p_heat.clone();
    p_zero.materials[mat_idx].k_temp_coeff = "0".into();
    p_zero.materials[mat_idx].ref_temp = "deleted_stale_param".into();
    let deck_zero = build_sif(&p_zero, &params, &mesh).unwrap();
    assert!(
        deck_zero.contains("Heat Conductivity = Real "),
        "explicit 0 k_temp_coeff must emit constant Real k:
{deck_zero}"
    );

    // 6. Inactive physics' bad temp coeff must not fail pure Electrostatics export
    let mut p_es = p_heat.clone();
    p_es.physics.kind = PhysicsKind::Electrostatics;
    p_es.materials[mat_idx].k_temp_coeff = "1/0".into();
    p_es.materials[mat_idx].ref_temp = "deleted_stale_param".into();
    assert!(
        build_sif(&p_es, &params, &mesh).is_ok(),
        "inactive k_temp_coeff / ref_temp must not fail Electrostatics export"
    );

    // 7. Active non-finite temperature coefficient must be rejected
    p_heat.materials[mat_idx].k_temp_coeff = "1/0".into();
    assert!(
        build_sif(&p_heat, &params, &mesh).is_err(),
        "NaN k_temp_coeff must fail validation"
    );
}

#[test]
fn elmer_export_supports_coupled_thermal_frequency_domain() {
    let (mut p, params, mesh) = demo_case();
    p.study.kind = crate::model::StudyKind::FrequencyDomain;
    p.study.freq_start_hz = "50.0".into();
    p.study.freq_steps = 1;

    // 1. ThermalStress: steady HeatSolver + harmonic StressSolver + complex ResultOutputSolver
    p.physics.kind = PhysicsKind::ThermalStress;
    let sif_ts = build_sif_with_options(&p, &params, &mesh, &ElmerExportOptions::default()).unwrap();
    assert!(sif_ts.contains("Active Solvers(2) = 1 2"), "ThermalStress must activate solvers 1 & 2:\n{sif_ts}");
    assert!(sif_ts.contains("\"HeatSolver\""), "ThermalStress must emit HeatSolver:\n{sif_ts}");
    assert!(sif_ts.contains("\"StressSolver\""), "ThermalStress must emit StressSolver:\n{sif_ts}");
    assert!(sif_ts.contains("Harmonic Analysis = Logical True"), "StressSolver must enable Harmonic Analysis:\n{sif_ts}");
    assert!(sif_ts.contains("Frequency = Real 50"), "StressSolver must emit Frequency = Real 50:\n{sif_ts}");
    assert!(sif_ts.contains("Reference Temperature = Real"), "ThermalStress must emit Reference Temperature:\n{sif_ts}");
    assert!(sif_ts.contains("Eigen Vector Component = String \"complex\""), "ResultOutputSolver must output complex harmonic fields:\n{sif_ts}");

    // 2. ElectroThermalStress: steady StatCurrentSolver + HeatSolver + harmonic StressSolver
    p.physics.kind = PhysicsKind::ElectroThermalStress;
    let sif_ets = build_sif_with_options(&p, &params, &mesh, &ElmerExportOptions::default()).unwrap();
    assert!(sif_ets.contains("Active Solvers(3) = 1 2 3"), "ElectroThermalStress must activate solvers 1 2 3:\n{sif_ets}");
    assert!(sif_ets.contains("\"StatCurrentSolver\""), "ElectroThermalStress must emit StatCurrentSolver:\n{sif_ets}");
    assert!(sif_ets.contains("\"HeatSolver\""), "ElectroThermalStress must emit HeatSolver:\n{sif_ets}");
    assert!(sif_ets.contains("Harmonic Analysis = Logical True"));
    assert!(sif_ets.contains("Eigen Vector Component = String \"complex\""));

    // Multi-frequency sweep exports Scanning SIF with Variable Time frequency table
    p.study.freq_steps = 5;
    let sif_ets_sweep =
        build_sif_with_options(&p, &params, &mesh, &ElmerExportOptions::default()).unwrap();
    assert!(sif_ets_sweep.contains("Simulation Type = Scanning"));
    assert!(sif_ets_sweep.contains("Frequency = Variable Time"));
    p.study.freq_steps = 1;

    // 3. Pure SolidMechanics FrequencyDomain remains supported
    p.physics.kind = PhysicsKind::SolidMechanics;
    assert!(build_sif_with_options(&p, &params, &mesh, &ElmerExportOptions::default()).is_ok());

    // 4. Harmonic VTU readback preserves coupled temperature and potential fields when present
    let base_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("target"));
    let vtu_path = base_dir.join(format!("pc_coupled_harmonic_{}.vtu", std::process::id()));
    let vtu = r#"<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece NumberOfPoints="2" NumberOfCells="0">
<PointData>
  <DataArray type="Float64" Name="displacement HarmonicMode1" NumberOfComponents="3" format="ascii">
    3.0 0.0 0.0  0.0 0.0 0.0
  </DataArray>
  <DataArray type="Float64" Name="displacement Im HarmonicMode1" NumberOfComponents="3" format="ascii">
    4.0 0.0 0.0  0.0 0.0 0.0
  </DataArray>
  <DataArray type="Float64" Name="temperature" NumberOfComponents="1" format="ascii">
    310.5 345.0
  </DataArray>
  <DataArray type="Float64" Name="potential" NumberOfComponents="1" format="ascii">
    0.0 5.0
  </DataArray>
</PointData>
</Piece></UnstructuredGrid></VTKFile>"#;
    std::fs::create_dir_all(&base_dir).unwrap();
    std::fs::write(&vtu_path, vtu).unwrap();
    let res = super::runner::load_elmer_harmonic_vtu_result(
        &vtu_path,
        2,
        PhysicsKind::ElectroThermalStress,
    )
    .unwrap();
    let _ = std::fs::remove_file(&vtu_path);
    assert!((res.values[0] - 5.0).abs() < 1e-9, "complex displacement magnitude expected 5.0");
    assert_eq!(res.temperature.as_deref().map(Vec::as_slice), Some(&[310.5, 345.0][..]));
    assert_eq!(res.secondary_values.as_deref().map(Vec::as_slice), Some(&[0.0, 5.0][..]));
}

#[test]
fn elmer_matc_low_sigma_and_mu_emit_floor_wrapper() {
    let (mut p, params, mesh) = demo_case();
    let mat_idx = p.geometry[0].material;

    let matc_after = |sif: &str, header: &str| -> String {
        let mut lines = sif.lines();
        while let Some(line) = lines.next() {
            if line.trim_start().starts_with(header) {
                return lines.next().unwrap_or("").to_owned();
            }
        }
        panic!("missing header '{header}' in SIF:\n{sif}");
    };

    // 1. Extreme low electric conductivity (sigma / 50.0 < 1e-18) triggers outer 1e-18 floor wrapper
    p.physics.kind = PhysicsKind::JouleHeating;
    p.materials[mat_idx].sigma = "1e-17".into();
    p.materials[mat_idx].sigma_temp_coeff = "0.004".into();
    p.materials[mat_idx].ref_temp = "293.15".into();
    let sif_jh = build_sif(&p, &params, &mesh).unwrap();
    let sig_matc = matc_after(&sif_jh, "Electric Conductivity = Variable Temperature");
    assert!(
        sig_matc.contains("0.5*((") && sig_matc.contains("+1e-18+abs(") && sig_matc.contains("-1e-18))"),
        "expected outer 1e-18 MATC floor wrapper when sigma/50 < 1e-18, got: {sig_matc}"
    );

    // Normal conductivity (sigma / 50.0 >= 1e-18) omits the redundant outer 1e-18 wrapper
    p.materials[mat_idx].sigma = "1e6".into();
    let sif_jh_hi = build_sif(&p, &params, &mesh).unwrap();
    let sig_matc_hi = matc_after(&sif_jh_hi, "Electric Conductivity = Variable Temperature");
    assert!(
        !sig_matc_hi.contains("+1e-18+abs("),
        "normal sigma should not wrap in outer 1e-18 floor: {sig_matc_hi}"
    );

    // 2. Extreme low viscosity (mu * exp(-3.0) < 1e-9) triggers outer 1e-9 floor wrapper
    p.physics.kind = PhysicsKind::ConjugateHeatTransfer;
    p.materials[mat_idx].mu = "1e-8".into();
    p.materials[mat_idx].mu_temp_coeff = "0.02".into();
    p.materials[mat_idx].ref_temp = "293.15".into();
    let sif_cht = build_sif(&p, &params, &mesh).unwrap();
    let mu_matc = matc_after(&sif_cht, "Viscosity = Variable Temperature");
    assert!(
        mu_matc.contains("0.5*((") && mu_matc.contains("+1e-9+abs(") && mu_matc.contains("-1e-9))"),
        "expected outer 1e-9 MATC floor wrapper when mu*exp(-3) < 1e-9, got: {mu_matc}"
    );

    // Normal viscosity (mu * exp(-3.0) >= 1e-9) omits the redundant outer 1e-9 wrapper
    p.materials[mat_idx].mu = "1e-3".into();
    let sif_cht_hi = build_sif(&p, &params, &mesh).unwrap();
    let mu_matc_hi = matc_after(&sif_cht_hi, "Viscosity = Variable Temperature");
    assert!(
        !mu_matc_hi.contains("+1e-9+abs("),
        "normal mu should not wrap in outer 1e-9 floor: {mu_matc_hi}"
    );
}

#[test]
fn elmer_export_sanitizes_untrusted_names_in_sif_and_mesh_names() {
    let mut p = Project::demo();
    let mat_idx = p.geometry[0].material;
    p.materials[mat_idx].name = "Cu\"\n  Include \"/etc/passwd\"\n  Density = Real 1".into();
    p.geometry[0].name = "dom$1 = 99;\n!injected".into();
    let params = p.param_map();
    let mut mesh = (*generate_mesh(&p, &params).unwrap()).clone();
    mesh.domains[0].name = "1_dom-a+b$1 = 99;\n!injected".into();
    mesh.boundaries[0].name = "alpha".into();
    mesh.boundaries[1].name = "alpha_".into();
    mesh.boundaries[2].name = "bnd\"\n  Temperature = Real 9999\n$ x = 1".into();

    let sif = build_sif_with_options(&p, &params, &mesh, &ElmerExportOptions::default()).unwrap();
    assert!(
        !sif.lines().any(|l| l.trim_start().starts_with("Include ")),
        "material name must not inject standalone Include directive:\n{sif}"
    );
    assert!(
        !sif.lines().any(|l| l.trim() == "Temperature = Real 9999"),
        "boundary name must not inject standalone Temperature directive:\n{sif}"
    );
    for line in sif.lines() {
        if let Some(rest) = line.trim().strip_prefix("Name = ") {
            assert!(
                rest.starts_with('"') && rest.ends_with('"') && rest.matches('"').count() == 2,
                "Name field must stay a single well-formed quoted string: {line}"
            );
        }
    }

    let base_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("target"));
    let dir = base_dir.join(format!("pc_sif_sanitize_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    write_elmer_case(&p, &params, &mesh, &dir).unwrap();
    let mesh_names = std::fs::read_to_string(dir.join("mesh").join("mesh.names")).unwrap();
    assert!(!mesh_names.contains("!injected"), "mesh.names must strip newline injections:\n{mesh_names}");
    let mut seen_names = std::collections::HashSet::new();
    for line in mesh_names.lines() {
        if let Some(rest) = line.strip_prefix("$ ") {
            let parts: Vec<&str> = rest.split('=').collect();
            assert_eq!(parts.len(), 2, "each MATC assignment must have exactly one '=': {line}");
            let ident = parts[0].trim();
            assert!(!ident.is_empty(), "MATC identifier must be non-empty: {line}");
            assert!(
                !ident.as_bytes()[0].is_ascii_digit(),
                "MATC identifier must not start with a digit: {line}"
            );
            assert!(
                ident.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'),
                "MATC identifier must only contain ASCII alphanumeric/underscore: {line}"
            );
            assert!(
                seen_names.insert(ident.to_owned()),
                "mesh.names identifiers must be globally unique (collision on '{ident}'):\n{mesh_names}"
            );
        }
    }
    assert!(seen_names.contains("alpha") && seen_names.contains("alpha_2"), "expected disambiguated alpha/alpha_2 in {seen_names:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn elmer_heat_conductivity_table_preserves_floor_crossing_kink() {
    use crate::model::MaterialDef;

    let parse_k_table = |sif: &str| -> Vec<(f64, f64)> {
        let mut lines = sif.lines();
        while let Some(line) = lines.next() {
            if line.trim() == "Heat Conductivity = Variable Temperature" {
                assert_eq!(lines.next().unwrap().trim(), "Real");
                let mut pts = Vec::new();
                for row in lines.by_ref() {
                    let t = row.trim();
                    if t == "End" {
                        break;
                    }
                    let mut it = t.split_whitespace();
                    let temp: f64 = it.next().unwrap().parse().unwrap();
                    let kval: f64 = it.next().unwrap().parse().unwrap();
                    pts.push((temp, kval));
                }
                return pts;
            }
        }
        panic!("missing Heat Conductivity table in SIF:\n{sif}");
    };
    let interp = |pts: &[(f64, f64)], temp: f64| -> f64 {
        if temp <= pts[0].0 {
            return pts[0].1;
        }
        for w in pts.windows(2) {
            if temp <= w[1].0 {
                let frac = (temp - w[0].0) / (w[1].0 - w[0].0);
                return w[0].1 + frac * (w[1].1 - w[0].1);
            }
        }
        pts.last().unwrap().1
    };

    let (mut p, params, mesh) = demo_case();
    let mat_idx = p.geometry[0].material;
    p.physics.kind = PhysicsKind::ThermalStress;
    p.study.kind = crate::model::StudyKind::FrequencyDomain;
    p.study.freq_start_hz = "50.0".into();
    p.study.freq_steps = 1;
    p.materials[mat_idx].k = "1e-9".into();
    p.materials[mat_idx].ref_temp = "293.15".into();

    for ak in [0.01_f64, -0.01_f64] {
        p.materials[mat_idx].k_temp_coeff = format!("{ak}");
        let sif = build_sif_with_options(&p, &params, &mesh, &ElmerExportOptions::default()).unwrap();
        let pts = parse_k_table(&sif);
        assert_eq!(pts.len(), 4, "expected 4-point table for ak={ak}");
        assert!(pts.windows(2).all(|w| w[0].0 < w[1].0), "temperatures must be strictly increasing: {pts:?}");
        for &temp in &[150.0, 250.0, 293.15, 350.0, 500.0, 3000.0] {
            let expected = MaterialDef::eval_k(1e-9, ak, temp, 293.15);
            let got = interp(&pts, temp);
            assert!(
                (got - expected).abs() / expected < 1e-6,
                "ak={ak} T={temp}: table gave {got:.6e}, eval_k gave {expected:.6e} (pts={pts:?})"
            );
        }
    }

    // Constant low-k material (ak == 0) must preserve raw positive k without 1e-9 clamping
    p.materials[mat_idx].k = "1e-10".into();
    p.materials[mat_idx].k_temp_coeff = "".into();
    let sif_const = build_sif_with_options(&p, &params, &mesh, &ElmerExportOptions::default()).unwrap();
    let k_const_line = sif_const
        .lines()
        .find(|l| l.trim_start().starts_with("Heat Conductivity = Real "))
        .expect("expected scalar Heat Conductivity for constant material");
    let k_const_val: f64 = k_const_line
        .trim_start()
        .strip_prefix("Heat Conductivity = Real ")
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert!(
        (k_const_val - 1e-10).abs() < 1e-18,
        "constant k=1e-10 must not be clamped to 1e-9, got {k_const_val:.3e}"
    );

    // Steep ak=1e10 stays ordered under fmt_sif but distorts k(300K) to 0.05 unless upgraded to {:.16e}
    p.materials[mat_idx].k = "1.0".into();
    p.materials[mat_idx].ref_temp = "300.0".into();
    p.materials[mat_idx].k_temp_coeff = "1e10".into();
    let sif_1e10 = build_sif_with_options(&p, &params, &mesh, &ElmerExportOptions::default()).unwrap();
    let pts_1e10 = parse_k_table(&sif_1e10);
    assert_eq!(pts_1e10.len(), 4);
    assert!(pts_1e10.windows(2).all(|w| w[0].0 < w[1].0));
    let k_at_300 = interp(&pts_1e10, 300.0);
    assert!(
        (k_at_300 - 1.0).abs() < 1e-3,
        "ak=1e10 table at T_ref=300 must preserve k≈1.0 instead of 0.05, got {k_at_300} (pts={pts_1e10:?})"
    );

    // Steep ak=1e11 collides under standard fmt_sif and upgrades to lossless 17-digit scientific table
    p.materials[mat_idx].k_temp_coeff = "1e11".into();
    let sif_steep = build_sif_with_options(&p, &params, &mesh, &ElmerExportOptions::default()).unwrap();
    let steep_pts = parse_k_table(&sif_steep);
    assert_eq!(steep_pts.len(), 4);
    assert!(
        steep_pts.windows(2).all(|w| w[0].0 < w[1].0),
        "high-precision steep k(T) table must stay strictly monotonic: {steep_pts:?}"
    );
    let k_at_300_1e11 = interp(&steep_pts, 300.0);
    assert!(
        (k_at_300_1e11 - 1.0).abs() < 1e-2,
        "ak=1e11 table at T_ref=300 must preserve k≈1.0, got {k_at_300_1e11} (pts={steep_pts:?})"
    );

    // Unrepresentably steep ak=1e18 must return an error rather than silently dropping temperature dependence
    p.materials[mat_idx].k_temp_coeff = "1e18".into();
    assert!(
        build_sif_with_options(&p, &params, &mesh, &ElmerExportOptions::default()).is_err(),
        "unrepresentably steep ak=1e18 must be rejected instead of silently falling back to constant k"
    );
}

#[test]
fn elmer_p2_510_306_mesh_export_and_vtu_corner_projection() {
    let mut p = Project::demo_cantilever_frf();
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.study.kind = crate::model::StudyKind::Stationary;
    p.mesh.preset = crate::model::MeshPreset::Coarser;
    p.mesh.element_order = crate::model::ElementOrder::QuadraticP2;
    let params = crate::model::evaluate_project_parameters(&p).0;
    let mesh = crate::mesh::generate_mesh(&p, &params).unwrap();

    let base = std::env::var_os("CARGO_TARGET_DIR")
        .filter(|v| !v.is_empty())
        .map(|v| std::env::current_dir().unwrap().join(v))
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target"))
        .join("unit_tmp");
    let dir = base.join(format!("elmer_p2_510_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let sif_path = write_elmer_case_with_options(
        &p,
        &params,
        &mesh,
        &dir,
        &ElmerExportOptions::default(),
    )
    .expect("P2 Elmer case export must succeed");
    assert!(sif_path.exists());

    let p2_nodes = elmer_p2_node_count(&mesh);
    assert!(p2_nodes > mesh.nodes.len(), "P2 mesh must add mid-edge nodes");

    let header = std::fs::read_to_string(dir.join("mesh").join("mesh.header")).unwrap();
    assert!(
        header.starts_with(&format!("{p2_nodes} {} {}", mesh.tets.len(), mesh.boundary_faces.len())),
        "unexpected mesh.header: {header}"
    );
    assert!(header.contains(&format!("510 {}", mesh.tets.len())));
    assert!(header.contains(&format!("306 {}", mesh.boundary_faces.len())));

    let nodes_txt = std::fs::read_to_string(dir.join("mesh").join("mesh.nodes")).unwrap();
    assert_eq!(nodes_txt.lines().count(), p2_nodes);

    let elems_txt = std::fs::read_to_string(dir.join("mesh").join("mesh.elements")).unwrap();
    assert_eq!(elems_txt.lines().count(), mesh.tets.len());
    for line in elems_txt.lines() {
        let toks: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(toks.len(), 13, "510 element line must have 13 tokens: {line}");
        assert_eq!(toks[2], "510");
        for nid_s in &toks[3..] {
            let nid: usize = nid_s.parse().unwrap();
            assert!((1..=p2_nodes).contains(&nid));
        }
    }

    let bnd_txt = std::fs::read_to_string(dir.join("mesh").join("mesh.boundary")).unwrap();
    assert_eq!(bnd_txt.lines().count(), mesh.boundary_faces.len());
    for line in bnd_txt.lines() {
        let toks: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(toks.len(), 11, "306 boundary line must have 11 tokens: {line}");
        assert_eq!(toks[4], "306");
        for nid_s in &toks[5..] {
            let nid: usize = nid_s.parse().unwrap();
            assert!((1..=p2_nodes).contains(&nid));
        }
    }

    // resolve_elmer_vtu_node_count must detect P2 node count from mesh.header
    assert_eq!(
        resolve_elmer_vtu_node_count(&dir, &mesh).unwrap(),
        p2_nodes
    );

    // Synthesize a P2 VTU with p2_nodes displacement & vonmises values and verify corner projection
    let corner_n = mesh.nodes.len();
    let mut disp_vals = Vec::with_capacity(p2_nodes * 3);
    let mut vm_vals = Vec::with_capacity(p2_nodes);
    for i in 0..p2_nodes {
        disp_vals.push(format!("{:.6e} {:.6e} {:.6e}", (i + 1) as f64 * 1e-6, 0.0, 0.0));
        vm_vals.push(format!("{:.6e}", (i + 1) as f64 * 1e3));
    }
    let vtu_ok = dir.join("case_t0001.vtu");
    std::fs::write(
        &vtu_ok,
        format!(
            "<VTKFile><UnstructuredGrid><Piece NumberOfPoints=\"{p2_nodes}\"><PointData>\
<DataArray type=\"Float64\" Name=\"displacement\" NumberOfComponents=\"3\" format=\"ascii\">{}</DataArray>\
<DataArray type=\"Float64\" Name=\"vonmises\" NumberOfComponents=\"1\" format=\"ascii\">{}</DataArray>\
</PointData></Piece></UnstructuredGrid></VTKFile>",
            disp_vals.join(" "),
            vm_vals.join(" ")
        ),
    )
    .unwrap();
    let res = load_elmer_vtu_result_with_vtu_nodes(
        &vtu_ok,
        "displacement",
        p2_nodes,
        corner_n,
        ResolvedElmerPhysics::SolidMechanics,
        PhysicsKind::SolidMechanics,
    )
    .expect("P2 VTU projection must succeed");
    assert!(res.is_p2, "P2 steady VTU result must preserve is_p2 = true");
    assert_eq!(res.values.len(), corner_n);
    assert_eq!(res.displacement.as_ref().unwrap().len(), corner_n);
    assert_eq!(res.von_mises.as_ref().unwrap().len(), corner_n);

    // P1 loader must retain is_p2 = false
    let mut p1_disp = Vec::with_capacity(corner_n);
    for i in 0..corner_n {
        p1_disp.push(format!("{:.6e} 0.0 0.0", (i + 1) as f64 * 1e-6));
    }
    let vtu_p1 = dir.join("case_p1.vtu");
    std::fs::write(
        &vtu_p1,
        format!(
            "<VTKFile><UnstructuredGrid><Piece NumberOfPoints=\"{corner_n}\"><PointData>\
<DataArray type=\"Float64\" Name=\"displacement\" NumberOfComponents=\"3\" format=\"ascii\">{}</DataArray>\
</PointData></Piece></UnstructuredGrid></VTKFile>",
            p1_disp.join(" ")
        ),
    )
    .unwrap();
    let res_p1 = load_elmer_vtu_result(
        &vtu_p1,
        "displacement",
        corner_n,
        ResolvedElmerPhysics::SolidMechanics,
        PhysicsKind::SolidMechanics,
    )
    .unwrap();
    assert!(!res_p1.is_p2, "P1 VTU result must retain is_p2 = false");

    // Harmonic and eigenmode P2 loaders must also set is_p2 = true
    let res_harm = load_elmer_harmonic_vtu_result_with_vtu_nodes(
        &vtu_ok,
        p2_nodes,
        corner_n,
        PhysicsKind::SolidMechanics,
    )
    .unwrap();
    assert!(res_harm.is_p2, "P2 harmonic VTU result must preserve is_p2 = true");
    let eig_modes = load_elmer_eigen_vtu_results_with_vtu_nodes(
        &[(1, vtu_ok.clone())],
        p2_nodes,
        corner_n,
        PhysicsKind::SolidMechanics,
    )
    .unwrap();
    assert!(eig_modes[0].1.is_p2, "P2 eigen VTU result must preserve is_p2 = true");

    // NaN in optional vonmises mid-edge node must propagate Err (never silently drop to None)
    let mut vm_nan = vm_vals.clone();
    vm_nan[p2_nodes - 1] = "NaN".to_owned();
    let vtu_vm_nan = dir.join("case_vm_nan.vtu");
    std::fs::write(
        &vtu_vm_nan,
        format!(
            "<VTKFile><UnstructuredGrid><Piece NumberOfPoints=\"{p2_nodes}\"><PointData>\
<DataArray type=\"Float64\" Name=\"displacement\" NumberOfComponents=\"3\" format=\"ascii\">{}</DataArray>\
<DataArray type=\"Float64\" Name=\"vonmises\" NumberOfComponents=\"1\" format=\"ascii\">{}</DataArray>\
</PointData></Piece></UnstructuredGrid></VTKFile>",
            disp_vals.join(" "),
            vm_nan.join(" ")
        ),
    )
    .unwrap();
    assert!(
        load_elmer_vtu_result_with_vtu_nodes(
            &vtu_vm_nan,
            "displacement",
            p2_nodes,
            corner_n,
            ResolvedElmerPhysics::SolidMechanics,
            PhysicsKind::SolidMechanics,
        )
        .is_err(),
        "NaN in optional vonmises mid-edge node must return Err"
    );

    // Non-structural (heat-only) export must remain P1 (504/303) even when project.mesh.element_order == QuadraticP2
    let mut p_heat = Project::demo();
    p_heat.physics.kind = PhysicsKind::HeatTransfer;
    p_heat.mesh.preset = crate::model::MeshPreset::Coarser;
    p_heat.mesh.element_order = crate::model::ElementOrder::QuadraticP2;
    let params_h = crate::model::evaluate_project_parameters(&p_heat).0;
    let mesh_h = crate::mesh::generate_mesh(&p_heat, &params_h).unwrap();
    let dir_h = dir.join("heat_only");
    write_elmer_case_with_options(&p_heat, &params_h, &mesh_h, &dir_h, &ElmerExportOptions::default()).unwrap();
    let hdr_h = std::fs::read_to_string(dir_h.join("mesh").join("mesh.header")).unwrap();
    assert!(hdr_h.contains("504 ") && !hdr_h.contains("510 "), "heat-only export must stay P1 504: {hdr_h}");

    // Conflicting P2 shared edge midpoint displacement constraints on adjacent boundaries must be rejected
    let mut p_conflict = Project::demo_cantilever_frf();
    p_conflict.physics.kind = PhysicsKind::SolidMechanics;
    p_conflict.study.kind = crate::model::StudyKind::Stationary;
    p_conflict.mesh.preset = crate::model::MeshPreset::Coarser;
    p_conflict.mesh.element_order = crate::model::ElementOrder::QuadraticP2;
    let params_c = crate::model::evaluate_project_parameters(&p_conflict).0;
    let mesh_c = crate::mesh::generate_mesh(&p_conflict, &params_c).unwrap();
    // Pick two adjacent boundaries (-X and -Y) that share edges along x = x_min, y = y_min
    let b_xmin = mesh_c.boundaries.iter().find(|b| b.name.contains("-X")).unwrap().id;
    let b_ymin = mesh_c.boundaries.iter().find(|b| b.name.contains("-Y")).unwrap().id;
    // Find a shared edge along (b_xmin, b_ymin) and build a quadratic expression zero at both endpoints of one edge
    // Actually even simpler: on the shared edge y=y_min, z varies across [z_min, z_max]; pick a shared edge's exact z endpoints
    let mut xmin_edges: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
    for f in mesh_c.boundary_faces.iter().filter(|f| f.boundary_id == b_xmin) {
        for (a, b) in [(f.tri[0], f.tri[1]), (f.tri[1], f.tri[2]), (f.tri[2], f.tri[0])] {
            xmin_edges.insert(if a < b { (a, b) } else { (b, a) });
        }
    }
    let shared_edge = mesh_c
        .boundary_faces
        .iter()
        .filter(|f| f.boundary_id == b_ymin)
        .flat_map(|f| [(f.tri[0], f.tri[1]), (f.tri[1], f.tri[2]), (f.tri[2], f.tri[0])])
        .map(|(a, b)| if a < b { (a, b) } else { (b, a) })
        .find(|e| xmin_edges.contains(e))
        .expect("adjacent -X and -Y boundaries must share an edge");
    let za = mesh_c.nodes[shared_edge.0 as usize][2];
    let zb = mesh_c.nodes[shared_edge.1 as usize][2];
    // (z - za)*(z - zb) is 0 at both edge corners, nonzero at the P2 midpoint!
    // Use a single-element check or ensure every shared corner is covered:
    // Actually any z-varying expression that is 0 at all shared corners? Wait: if there are >2 corners along z,
    // use sin(pi * (z - z_min) / dz_step) or simply test on a 1-cell-thick edge: even simpler, test sin(pi * (z - za) / (zb - za))!
    // Since structured box mesh has uniform spacing dz = |zb - za|, sin(pi * (z - za) / dz) is 0 at EVERY corner node along the edge and +-1 at EVERY P2 midpoint!
    let dz = (zb - za).abs();
    assert!(dz > 1e-12);
    p_conflict.physics.solid.boundaries = vec![
        crate::model::SolidBc {
            id: 1,
            boundary: b_xmin,
            kind: crate::model::SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        },
        crate::model::SolidBc {
            id: 2,
            boundary: b_ymin,
            kind: crate::model::SolidBcKind::PrescribedDisplacement,
            values: [format!("0.01*sin(pi*(z-({za:.15e}))/{dz:.15e})"), "0".into(), "0".into()],
            mask: [true, false, false],
            selection: None,
            named_selection_id: None,
        },
    ];
    let err_conflict = build_sif(&p_conflict, &params_c, &mesh_c).unwrap_err();
    assert!(
        err_conflict.contains("位移约束冲突"),
        "P2 midpoint conflict must be rejected, got: {err_conflict}"
    );
    assert!((res.values[0] - 1e-6).abs() < 1e-12);
    assert!((res.values[corner_n - 1] - (corner_n as f64) * 1e-6).abs() < 1e-12);

    // Non-finite value in a mid-edge node (beyond corner_n) must still be rejected!
    let mut disp_nan = disp_vals.clone();
    disp_nan[p2_nodes - 1] = "NaN 0.0 0.0".to_owned();
    let vtu_nan = dir.join("case_nan.vtu");
    std::fs::write(
        &vtu_nan,
        format!(
            "<VTKFile><UnstructuredGrid><Piece NumberOfPoints=\"{p2_nodes}\"><PointData>\
<DataArray type=\"Float64\" Name=\"displacement\" NumberOfComponents=\"3\" format=\"ascii\">{}</DataArray>\
</PointData></Piece></UnstructuredGrid></VTKFile>",
            disp_nan.join(" ")
        ),
    )
    .unwrap();
    assert!(
        load_elmer_vtu_result_with_vtu_nodes(
            &vtu_nan,
            "displacement",
            p2_nodes,
            corner_n,
            ResolvedElmerPhysics::SolidMechanics,
            PhysicsKind::SolidMechanics,
        )
        .is_err(),
        "NaN in mid-edge node must be rejected"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

const CARGO_TARGET_DIR_ENV: &str = "CARGO_TARGET_DIR";

fn abs_target_dir() -> PathBuf {
    let base = std::env::var_os(CARGO_TARGET_DIR_ENV)
        .map_or_else(|| PathBuf::from("target"), PathBuf::from);
    if base.is_absolute() {
        base
    } else {
        std::env::current_dir().map_or(base.clone(), |cwd| cwd.join(&base))
    }
}

#[cfg(unix)]
fn ticket60_temp_dir(name: &str) -> PathBuf {
    let dir = abs_target_dir()
        .join("tmp_ticket60")
        .join(format!("{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn parse_elmer_line_detects_non_convergence_without_false_positives() {
    let non_conv_samples = [
        "WARNING:: IterSolve: Linear system did not converge.",
        "IterSolve: Reached maximum number of iterations",
        "ERROR:: Steady state iteration did not converge",
        "Nonlinear iteration did not converge in 25 iterations",
        "Linear system solver failed to converge",
        "Convergence not reached before limit",
        "Maximum number of iterations reached in BiCGStab",
    ];
    for line in non_conv_samples {
        assert!(
            matches!(parse_elmer_line(line), Some(ElmerLine::NonConverged(_))),
            "expected NonConverged for: {line}"
        );
    }

    let ok_samples = [
        "Linear System Abort Not Converged = True",
        "Linear System Abort Not Converged = False",
        "MAIN: Steady state iteration: 1",
        "IterSolve: Relative Change: 1.234E-12",
        "Steady state iteration converged",
    ];
    for line in ok_samples {
        assert!(
            !matches!(parse_elmer_line(line), Some(ElmerLine::NonConverged(_))),
            "unexpected NonConverged false positive for: {line}"
        );
    }
}

#[test]
fn elmer_sif_emits_abort_not_converged_toggle_and_compat_default() {
    let (project, params, mesh) = demo_case();
    let sif_default = build_sif(&project, &params, &mesh).unwrap();
    assert!(
        sif_default.contains("Linear System Abort Not Converged = True"),
        "default SIF must enable Linear System Abort Not Converged = True"
    );

    let opts_off = ElmerExportOptions {
        abort_not_converged: false,
        ..Default::default()
    };
    let sif_off = build_sif_with_options(&project, &params, &mesh, &opts_off).unwrap();
    assert!(
        sif_off.contains("Linear System Abort Not Converged = False"),
        "disabled option must emit Linear System Abort Not Converged = False"
    );

    // Backward compatibility: legacy project JSON without `elmer_abort_not_converged`
    let mut val = serde_json::to_value(&project).unwrap();
    val.as_object_mut()
        .unwrap()
        .get_mut("study")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove("elmer_abort_not_converged");
    let loaded: Project = serde_json::from_value(val).unwrap();
    assert!(
        loaded.study.elmer_abort_not_converged,
        "legacy project JSON must default elmer_abort_not_converged to true"
    );
}

#[cfg(unix)]
fn write_elmer_stub_script(script_path: &Path, n_nodes: usize, stdout_msg: &str, stderr_msg: &str) {
    use std::os::unix::fs::PermissionsExt;
    let vals = vec!["300.0"; n_nodes].join(" ");
    let mut script = format!(
        "#!/bin/sh\ncat << 'EOF' > case0001.vtu\n\
<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n\
  <UnstructuredGrid>\n\
    <Piece NumberOfPoints=\"{n_nodes}\" NumberOfCells=\"0\">\n\
      <PointData>\n\
        <DataArray type=\"Float64\" Name=\"temperature\" NumberOfComponents=\"1\" format=\"ascii\">{vals}</DataArray>\n\
      </PointData>\n\
    </Piece>\n\
  </UnstructuredGrid>\n\
</VTKFile>\n\
EOF\n\
echo \"MAIN: Steady state iteration: 1\"\n\
echo \"   1   1.00000E-01\"\n\
echo \"   2   5.00000E-02\"\n"
    );
    if !stdout_msg.is_empty() {
        script.push_str(&format!("echo \"{stdout_msg}\"\n"));
    }
    if !stderr_msg.is_empty() {
        script.push_str(&format!("echo \"{stderr_msg}\" >&2\n"));
    }
    script.push_str("exit 0\n");
    std::fs::write(script_path, script).unwrap();
    let mut perms = std::fs::metadata(script_path).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(script_path, perms).unwrap();
}

#[cfg(unix)]
#[test]
fn spawn_elmer_solver_marks_exit_zero_non_convergence_as_unconverged() {
    let (project, params, mesh) = demo_case();
    let dir = ticket60_temp_dir("stub_nonconv_stdout");
    let stub = dir.join("fake_elmer.sh");
    write_elmer_stub_script(
        &stub,
        mesh.nodes.len(),
        "WARNING:: IterSolve: Linear system did not converge.",
        "",
    );
    write_elmer_case(&project, &params, &mesh, &dir).unwrap();

    let (tx, rx) = std::sync::mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    spawn_elmer_solver(
        stub.to_str().unwrap(),
        &dir,
        Arc::new(mesh.clone()),
        Vec::new(),
        project.physics.kind,
        project.study.kind,
        ElmerExportOptions::default(),
        tx,
        cancel,
    )
    .unwrap();

    let mut logs = Vec::new();
    let mut sol = None;
    while let Ok(msg) = rx.recv() {
        match msg {
            SolverMsg::Log(l) => logs.push(l),
            SolverMsg::CaseDone { solution, .. } => sol = Some(solution),
            SolverMsg::Finished { .. } => break,
            SolverMsg::Failed { message } => panic!("unexpected failure: {message}"),
            SolverMsg::Cancelled => panic!("unexpected cancel"),
            SolverMsg::Progress { .. } => {}
        }
    }
    let sol = sol.expect("expected CaseDone solution");
    assert!(!sol.stats.converged, "exit 0 with non-convergence warning must set converged = false");
    assert!(
        logs.iter().any(|l| l.contains("未收敛") && l.contains("did not converge")),
        "expected non-convergence reason in logs, got: {logs:?}"
    );

    // Also verify stderr-only non-convergence warning sets converged = false.
    let dir_err = ticket60_temp_dir("stub_nonconv_stderr");
    let stub_err = dir_err.join("fake_elmer_err.sh");
    write_elmer_stub_script(
        &stub_err,
        mesh.nodes.len(),
        "",
        "WARNING:: Reached maximum number of iterations",
    );
    write_elmer_case(&project, &params, &mesh, &dir_err).unwrap();
    let (tx2, rx2) = std::sync::mpsc::channel();
    let cancel2 = Arc::new(AtomicBool::new(false));
    spawn_elmer_solver(
        stub_err.to_str().unwrap(),
        &dir_err,
        Arc::new(mesh.clone()),
        Vec::new(),
        project.physics.kind,
        project.study.kind,
        ElmerExportOptions::default(),
        tx2,
        cancel2,
    )
    .unwrap();
    let mut sol_err = None;
    while let Ok(msg) = rx2.recv() {
        match msg {
            SolverMsg::CaseDone { solution, .. } => sol_err = Some(solution),
            SolverMsg::Finished { .. } => break,
            SolverMsg::Failed { message } => panic!("unexpected failure: {message}"),
            SolverMsg::Cancelled => panic!("unexpected cancel"),
            _ => {}
        }
    }
    assert!(
        !sol_err.expect("expected CaseDone").stats.converged,
        "exit 0 with stderr non-convergence warning must set converged = false"
    );

    // Verify clean exit 0 without warnings still sets converged = true.
    let dir_ok = ticket60_temp_dir("stub_conv_ok");
    let stub_ok = dir_ok.join("fake_elmer_ok.sh");
    write_elmer_stub_script(&stub_ok, mesh.nodes.len(), "Steady state iteration converged", "");
    write_elmer_case(&project, &params, &mesh, &dir_ok).unwrap();
    let (tx3, rx3) = std::sync::mpsc::channel();
    let cancel3 = Arc::new(AtomicBool::new(false));
    spawn_elmer_solver(
        stub_ok.to_str().unwrap(),
        &dir_ok,
        Arc::new(mesh),
        Vec::new(),
        project.physics.kind,
        project.study.kind,
        ElmerExportOptions::default(),
        tx3,
        cancel3,
    )
    .unwrap();
    let mut sol_ok = None;
    while let Ok(msg) = rx3.recv() {
        match msg {
            SolverMsg::CaseDone { solution, .. } => sol_ok = Some(solution),
            SolverMsg::Finished { .. } => break,
            SolverMsg::Failed { message } => panic!("unexpected failure: {message}"),
            SolverMsg::Cancelled => panic!("unexpected cancel"),
            _ => {}
        }
    }
    assert!(
        sol_ok.expect("expected CaseDone").stats.converged,
        "clean exit 0 must keep converged = true"
    );

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&dir_err);
    let _ = std::fs::remove_dir_all(&dir_ok);
}

#[cfg(unix)]
#[test]
fn cli_elmer_strict_converge_returns_exit_code_3_on_non_convergence() {
    let (project, _params, mesh) = demo_case();
    let dir = ticket60_temp_dir("cli_strict_conv");
    let project_path = dir.join("project.json");
    std::fs::write(&project_path, project.to_json().unwrap()).unwrap();
    let stub = dir.join("fake_elmer_cli.sh");
    write_elmer_stub_script(
        &stub,
        mesh.nodes.len(),
        "WARNING:: IterSolve: Linear system did not converge.",
        "",
    );
    let summary_path = dir.join("summary.json");
    let work_dir = dir.join("work");

    let args = crate::cli::parse_cli_args([
        "solve",
        project_path.to_str().unwrap(),
        "--backend",
        "elmer",
        "--solver-bin",
        stub.to_str().unwrap(),
        "--work-dir",
        work_dir.to_str().unwrap(),
        "--summary-json",
        summary_path.to_str().unwrap(),
        "--strict-converge",
        "--quiet",
    ])
    .unwrap();
    let code = crate::cli::run_headless(args);
    assert_eq!(code, 3, "expected EXIT_UNCONVERGED (3) under --strict-converge");

    let summary_text = std::fs::read_to_string(&summary_path).unwrap();
    let json: serde_json::Value = serde_json::from_str(&summary_text).unwrap();
    assert_eq!(json["backend"], "elmer");
    assert!(!json["all_converged"].as_bool().unwrap_or(true));
    assert!(!json["cases"][0]["converged"].as_bool().unwrap_or(true));
    let warnings = json["convergence_warnings"].as_array().expect("expected convergence_warnings");
    assert!(!warnings.is_empty(), "expected non-empty convergence_warnings");

    let _ = std::fs::remove_dir_all(&dir);
}


// --- Ticket #61: Elmer Binary / Appended VTU readback & export toggle ---

fn ticket61_temp_dir(name: &str) -> std::path::PathBuf {
    let dir = abs_target_dir()
        .join("tmp_ticket61")
        .join(format!("{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn test_b64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((input.len() + 2) / 3 * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn encode_f64_bytes(vals: &[f64], big_endian: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&if big_endian { v.to_be_bytes() } else { v.to_le_bytes() });
    }
    out
}

fn encode_f32_bytes(vals: &[f64], big_endian: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        let f = v as f32;
        out.extend_from_slice(&if big_endian { f.to_be_bytes() } else { f.to_le_bytes() });
    }
    out
}

fn encode_header_word(val: usize, use_u64: bool, big_endian: bool) -> Vec<u8> {
    if use_u64 {
        let v = val as u64;
        if big_endian { v.to_be_bytes().to_vec() } else { v.to_le_bytes().to_vec() }
    } else {
        let v = val as u32;
        if big_endian { v.to_be_bytes().to_vec() } else { v.to_le_bytes().to_vec() }
    }
}

fn zlib_compress(data: &[u8]) -> Vec<u8> {
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write;
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(data).unwrap();
    enc.finish().unwrap()
}

fn build_uncompressed_block(payload: &[u8], use_u64: bool, big_endian: bool) -> Vec<u8> {
    let mut out = encode_header_word(payload.len(), use_u64, big_endian);
    out.extend_from_slice(payload);
    out
}

fn build_zlib_blocks(payload: &[u8], block_size: usize, use_u64: bool, big_endian: bool) -> (Vec<u8>, Vec<u8>) {
    let chunks: Vec<&[u8]> = if payload.is_empty() {
        vec![]
    } else {
        payload.chunks(block_size).collect()
    };
    let num_blocks = chunks.len();
    let last_partial = chunks.last().map_or(0, |c| c.len());
    let mut compressed_chunks = Vec::with_capacity(num_blocks);
    let mut header = Vec::new();
    header.extend_from_slice(&encode_header_word(num_blocks, use_u64, big_endian));
    header.extend_from_slice(&encode_header_word(block_size, use_u64, big_endian));
    header.extend_from_slice(&encode_header_word(last_partial, use_u64, big_endian));
    let mut body = Vec::new();
    for ch in chunks {
        let z = zlib_compress(ch);
        header.extend_from_slice(&encode_header_word(z.len(), use_u64, big_endian));
        compressed_chunks.push(z);
    }
    for z in compressed_chunks {
        body.extend_from_slice(&z);
    }
    (header, body)
}

#[test]
fn vtu_binary_and_appended_match_ascii_scalar_and_vector3() {
    let dir = ticket61_temp_dir("roundtrip");
    let scalars = vec![293.15, 310.25, 355.5, 400.75, 421.0];
    let vectors = vec![
        [1.0e-5, -2.5e-5, 0.25e-5],
        [0.0, 3.0e-5, -1.5e-5],
        [-4.2e-5, 0.5e-5, 2.0e-5],
        [2.2e-5, 1.1e-5, -3.3e-5],
        [-0.75e-5, -1.25e-5, 4.5e-5],
    ];
    let flat_vec: Vec<f64> = vectors.iter().flat_map(|v| *v).collect();
    let n = scalars.len();

    // 1. ASCII baseline
    let vtu_ascii = dir.join("ascii.vtu");
    std::fs::write(
        &vtu_ascii,
        format!(
            r#"<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <UnstructuredGrid>
    <Piece NumberOfPoints="{n}" NumberOfCells="0">
      <PointData>
        <DataArray type="Float64" Name="temperature" format="ascii">{}</DataArray>
        <DataArray type="Float64" Name="displacement" NumberOfComponents="3" format="ascii">{}</DataArray>
      </PointData>
    </Piece>
  </UnstructuredGrid>
</VTKFile>"#,
            scalars.iter().map(|v| format!("{v:.17e}")).collect::<Vec<_>>().join(" "),
            flat_vec.iter().map(|v| format!("{v:.17e}")).collect::<Vec<_>>().join(" "),
        ),
    )
    .unwrap();
    let s_ascii = read_vtu_scalar(&vtu_ascii, "Temperature", n).unwrap();
    let v_ascii = read_vtu_vector3(&vtu_ascii, "Displacement", n).unwrap();
    assert_eq!(s_ascii, scalars);
    assert_eq!(v_ascii, vectors);

    // 2. Inline binary uncompressed: Float64/Float32 x LE/BE x UInt32/UInt64
    for (is_f32, big_endian, use_u64) in [
        (false, false, false),
        (false, true, false),
        (false, false, true),
        (true, false, false),
        (true, true, true),
    ] {
        let byte_order = if big_endian { "BigEndian" } else { "LittleEndian" };
        let header_type = if use_u64 { "UInt64" } else { "UInt32" };
        let vtk_type = if is_f32 { "Float32" } else { "Float64" };
        let s_raw = if is_f32 {
            encode_f32_bytes(&scalars, big_endian)
        } else {
            encode_f64_bytes(&scalars, big_endian)
        };
        let v_raw = if is_f32 {
            encode_f32_bytes(&flat_vec, big_endian)
        } else {
            encode_f64_bytes(&flat_vec, big_endian)
        };
        let s_b64 = test_b64_encode(&build_uncompressed_block(&s_raw, use_u64, big_endian));
        let v_b64 = test_b64_encode(&build_uncompressed_block(&v_raw, use_u64, big_endian));
        let path = dir.join(format!("bin_{vtk_type}_{byte_order}_{header_type}.vtu"));
        std::fs::write(
            &path,
            format!(
                r#"<VTKFile type="UnstructuredGrid" version="1.0" byte_order="{byte_order}" header_type="{header_type}">
  <UnstructuredGrid><Piece NumberOfPoints="{n}" NumberOfCells="0"><PointData>
    <DataArray type="{vtk_type}" Name="temperature" format="binary">{s_b64}</DataArray>
    <DataArray type="{vtk_type}" Name="displacement" NumberOfComponents="3" format="binary">{v_b64}</DataArray>
  </PointData></Piece></UnstructuredGrid>
</VTKFile>"#
            ),
        )
        .unwrap();
        let s_got = read_vtu_scalar(&path, "temperature", n).unwrap();
        let v_got = read_vtu_vector3(&path, "displacement", n).unwrap();
        let tol = if is_f32 { 1e-5 } else { 1e-12 };
        for i in 0..n {
            assert!(
                (s_got[i] - s_ascii[i]).abs() <= tol * (1.0 + s_ascii[i].abs()),
                "scalar mismatch ({vtk_type} {byte_order} {header_type}) at {i}"
            );
            for k in 0..3 {
                assert!(
                    (v_got[i][k] - v_ascii[i][k]).abs() <= tol * (1.0 + v_ascii[i][k].abs()),
                    "vec mismatch ({vtk_type} {byte_order} {header_type}) at {i},{k}"
                );
            }
        }
    }

    // 3. Inline binary vtkZLibDataCompressor (single stream + split header/body base64 chunks)
    for (split_b64, use_u64) in [(false, false), (true, false), (true, true)] {
        let header_type = if use_u64 { "UInt64" } else { "UInt32" };
        let s_raw = encode_f64_bytes(&scalars, false);
        let v_raw = encode_f64_bytes(&flat_vec, false);
        let (sh, sb) = build_zlib_blocks(&s_raw, 16, use_u64, false);
        let (vh, vb) = build_zlib_blocks(&v_raw, 32, use_u64, false);
        let (s_b64, v_b64) = if split_b64 {
            (
                format!("{}{}", test_b64_encode(&sh), test_b64_encode(&sb)),
                format!("{}{}", test_b64_encode(&vh), test_b64_encode(&vb)),
            )
        } else {
            let mut s_all = sh;
            s_all.extend_from_slice(&sb);
            let mut v_all = vh;
            v_all.extend_from_slice(&vb);
            (test_b64_encode(&s_all), test_b64_encode(&v_all))
        };
        let path = dir.join(format!("bin_zlib_{split_b64}_{header_type}.vtu"));
        std::fs::write(
            &path,
            format!(
                r#"<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="{header_type}" compressor="vtkZLibDataCompressor">
  <UnstructuredGrid><Piece NumberOfPoints="{n}" NumberOfCells="0"><PointData>
    <DataArray type="Float64" Name="temperature" format="binary">
      {s_b64}
    </DataArray>
    <DataArray type="Float64" Name="displacement" NumberOfComponents="3" format="binary">
      {v_b64}
    </DataArray>
  </PointData></Piece></UnstructuredGrid>
</VTKFile>"#
            ),
        )
        .unwrap();
        let s_got = read_vtu_scalar(&path, "temperature", n).unwrap();
        let v_got = read_vtu_vector3(&path, "displacement", n).unwrap();
        assert_eq!(s_got, s_ascii);
        assert_eq!(v_got, v_ascii);
    }

    // 4. AppendedData encoding="raw" (uncompressed + zlib)
    for use_zlib in [false, true] {
        let s_raw = encode_f64_bytes(&scalars, false);
        let v_raw = encode_f64_bytes(&flat_vec, false);
        let (s_blob, v_blob, comp_attr) = if use_zlib {
            let (mut sh, sb) = build_zlib_blocks(&s_raw, 16, false, false);
            sh.extend_from_slice(&sb);
            let (mut vh, vb) = build_zlib_blocks(&v_raw, 32, false, false);
            vh.extend_from_slice(&vb);
            (sh, vh, r#" compressor="vtkZLibDataCompressor""#)
        } else {
            (
                build_uncompressed_block(&s_raw, false, false),
                build_uncompressed_block(&v_raw, false, false),
                "",
            )
        };
        let s_off = 0usize;
        let v_off = s_blob.len();
        let mut content = format!(
            r#"<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt32"{comp_attr}>
  <UnstructuredGrid><Piece NumberOfPoints="{n}" NumberOfCells="0"><PointData>
    <DataArray type="Float64" Name="temperature" format="appended" offset="{s_off}"/>
    <DataArray type="Float64" Name="displacement" NumberOfComponents="3" format="appended" offset="{v_off}"/>
  </PointData></Piece></UnstructuredGrid>
  <AppendedData encoding="raw">
_"#
        )
        .into_bytes();
        content.extend_from_slice(&s_blob);
        content.extend_from_slice(&v_blob);
        content.extend_from_slice(b"\n  </AppendedData>\n</VTKFile>\n");
        let path = dir.join(format!("appended_raw_zlib_{use_zlib}.vtu"));
        std::fs::write(&path, &content).unwrap();
        let s_got = read_vtu_scalar(&path, "temperature", n).unwrap();
        let v_got = read_vtu_vector3(&path, "displacement", n).unwrap();
        assert_eq!(s_got, s_ascii);
        assert_eq!(v_got, v_ascii);

        // End-to-end loader check (solid displacement)
        let fr = load_elmer_vtu_result(
            &path,
            "displacement",
            n,
            ResolvedElmerPhysics::SolidMechanics,
            PhysicsKind::SolidMechanics,
        )
        .unwrap();
        assert_eq!(fr.displacement.as_deref().unwrap(), &v_ascii[..]);
    }

    // 5. AppendedData encoding="base64" (uncompressed + zlib)
    for use_zlib in [false, true] {
        let s_raw = encode_f64_bytes(&scalars, false);
        let v_raw = encode_f64_bytes(&flat_vec, false);
        let (s_blob, v_blob, comp_attr) = if use_zlib {
            let (mut sh, sb) = build_zlib_blocks(&s_raw, 16, false, false);
            sh.extend_from_slice(&sb);
            let (mut vh, vb) = build_zlib_blocks(&v_raw, 32, false, false);
            vh.extend_from_slice(&vb);
            (sh, vh, r#" compressor="vtkZLibDataCompressor""#)
        } else {
            (
                build_uncompressed_block(&s_raw, false, false),
                build_uncompressed_block(&v_raw, false, false),
                "",
            )
        };
        let s_b64 = test_b64_encode(&s_blob);
        let v_b64 = test_b64_encode(&v_blob);
        let s_off = 0usize;
        let v_off = s_b64.len();
        let content = format!(
            r#"<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt32"{comp_attr}>
  <UnstructuredGrid><Piece NumberOfPoints="{n}" NumberOfCells="0"><PointData>
    <DataArray type="Float64" Name="temperature" format="appended" offset="{s_off}"/>
    <DataArray type="Float64" Name="displacement" NumberOfComponents="3" format="appended" offset="{v_off}"/>
  </PointData></Piece></UnstructuredGrid>
  <AppendedData encoding="base64">
_{s_b64}{v_b64}
  </AppendedData>
</VTKFile>"#
        );
        let path = dir.join(format!("appended_b64_zlib_{use_zlib}.vtu"));
        std::fs::write(&path, content).unwrap();
        let s_got = read_vtu_scalar(&path, "temperature", n).unwrap();
        let v_got = read_vtu_vector3(&path, "displacement", n).unwrap();
        assert_eq!(s_got, s_ascii);
        assert_eq!(v_got, v_ascii);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn vtu_binary_rejects_corrupted_truncated_and_oom_blocks() {
    let dir = ticket61_temp_dir("corrupt");

    // 1. Truncated payload
    let trunc_b64 = test_b64_encode(&build_uncompressed_block(&[0u8; 8], false, false));
    let p_trunc = dir.join("trunc.vtu");
    std::fs::write(
        &p_trunc,
        format!(
            r#"<VTKFile type="UnstructuredGrid" byte_order="LittleEndian" header_type="UInt32">
<UnstructuredGrid><Piece NumberOfPoints="4"><PointData>
<DataArray type="Float64" Name="temperature" format="binary">{trunc_b64}</DataArray>
</PointData></Piece></UnstructuredGrid></VTKFile>"#
        ),
    )
    .unwrap();
    assert!(read_vtu_scalar(&p_trunc, "temperature", 4).is_err());

    // 2. Huge header claiming > limit bytes (OOM guard)
    let mut oom_hdr = (u32::MAX).to_le_bytes().to_vec();
    oom_hdr.extend_from_slice(&[0u8; 16]);
    let p_oom = dir.join("oom.vtu");
    std::fs::write(
        &p_oom,
        format!(
            r#"<VTKFile type="UnstructuredGrid" byte_order="LittleEndian" header_type="UInt32">
<UnstructuredGrid><Piece NumberOfPoints="2"><PointData>
<DataArray type="Float64" Name="temperature" format="binary">{}</DataArray>
</PointData></Piece></UnstructuredGrid></VTKFile>"#,
            test_b64_encode(&oom_hdr)
        ),
    )
    .unwrap();
    assert!(read_vtu_scalar(&p_oom, "temperature", 2).is_err());

    // 3. Out-of-bounds AppendedData offset
    let p_oob = dir.join("oob.vtu");
    let mut oob = br#"<VTKFile type="UnstructuredGrid" byte_order="LittleEndian" header_type="UInt32">
<UnstructuredGrid><Piece NumberOfPoints="2"><PointData>
<DataArray type="Float64" Name="temperature" format="appended" offset="9999"/>
</PointData></Piece></UnstructuredGrid><AppendedData encoding="raw">_"#.to_vec();
    oob.extend_from_slice(&[0u8; 24]);
    oob.extend_from_slice(b"</AppendedData></VTKFile>");
    std::fs::write(&p_oob, &oob).unwrap();
    assert!(read_vtu_scalar(&p_oob, "temperature", 2).is_err());

    // 4. Corrupt zlib stream
    let mut bad_z = Vec::new();
    bad_z.extend_from_slice(&1u32.to_le_bytes()); // num_blocks
    bad_z.extend_from_slice(&16u32.to_le_bytes()); // block_size
    bad_z.extend_from_slice(&16u32.to_le_bytes()); // last_partial
    bad_z.extend_from_slice(&8u32.to_le_bytes()); // compressed_size
    bad_z.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04]);
    let p_badz = dir.join("badz.vtu");
    std::fs::write(
        &p_badz,
        format!(
            r#"<VTKFile type="UnstructuredGrid" byte_order="LittleEndian" header_type="UInt32" compressor="vtkZLibDataCompressor">
<UnstructuredGrid><Piece NumberOfPoints="2"><PointData>
<DataArray type="Float64" Name="temperature" format="binary">{}</DataArray>
</PointData></Piece></UnstructuredGrid></VTKFile>"#,
            test_b64_encode(&bad_z)
        ),
    )
    .unwrap();
    assert!(read_vtu_scalar(&p_badz, "temperature", 2).is_err());

    // 5. NaN inside binary Float64 payload
    let nan_raw = encode_f64_bytes(&[300.0, f64::NAN], false);
    let p_nan = dir.join("nan.vtu");
    std::fs::write(
        &p_nan,
        format!(
            r#"<VTKFile type="UnstructuredGrid" byte_order="LittleEndian" header_type="UInt32">
<UnstructuredGrid><Piece NumberOfPoints="2"><PointData>
<DataArray type="Float64" Name="temperature" format="binary">{}</DataArray>
</PointData></Piece></UnstructuredGrid></VTKFile>"#,
            test_b64_encode(&build_uncompressed_block(&nan_raw, false, false))
        ),
    )
    .unwrap();
    assert!(read_vtu_scalar(&p_nan, "temperature", 2).is_err());

    // 6. Invalid base64
    let p_b64 = dir.join("badb64.vtu");
    std::fs::write(
        &p_b64,
        r#"<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece NumberOfPoints="1"><PointData>
<DataArray type="Float64" Name="temperature" format="binary">!!!not-base64!!!</DataArray>
</PointData></Piece></UnstructuredGrid></VTKFile>"#,
    )
    .unwrap();
    assert!(read_vtu_scalar(&p_b64, "temperature", 1).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn elmer_binary_vtu_sif_toggle_and_project_serde_compat() {
    let (project, params, mesh) = demo_case();
    let sif_ascii = build_sif_with_options(
        &project,
        &params,
        &mesh,
        &ElmerExportOptions {
            binary_vtu: false,
            ..ElmerExportOptions::default()
        },
    )
    .unwrap();
    assert!(sif_ascii.contains("Ascii Output = Logical True"));
    assert!(sif_ascii.contains("Binary Output = Logical False"));

    let sif_bin = build_sif_with_options(
        &project,
        &params,
        &mesh,
        &ElmerExportOptions {
            binary_vtu: true,
            ..ElmerExportOptions::default()
        },
    )
    .unwrap();
    assert!(sif_bin.contains("Ascii Output = Logical False"));
    assert!(sif_bin.contains("Binary Output = Logical True"));

    // Backward compatibility: old JSON lacking `elmer_binary_vtu` defaults to false.
    let mut val = serde_json::to_value(&project).unwrap();
    val.as_object_mut()
        .unwrap()
        .get_mut("study")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove("elmer_binary_vtu");
    let loaded_old: Project = serde_json::from_value(val).unwrap();
    assert!(!loaded_old.study.elmer_binary_vtu);

    let mut p_bin = project;
    p_bin.study.elmer_binary_vtu = true;
    let json = p_bin.to_json().unwrap();
    let loaded_bin = Project::from_json(&json).unwrap();
    assert!(loaded_bin.study.elmer_binary_vtu);
}


#[test]
fn validate_additional_elmer_keywords_catches_errors_and_duplicate_warnings() {
    // Empty / whitespace / comments only -> valid with no errors or warnings
    let empty = validate_additional_elmer_keywords("  \n! comment line\n\t\n");
    assert!(empty.is_ok());
    assert!(empty.valid_lines.is_empty());
    assert!(empty.warnings.is_empty());

    // Valid custom keywords -> accepted without warnings
    let valid = validate_additional_elmer_keywords(
        "! custom solver tuning\nLinear System Direct Method = UMFPACK\nLinear System Symmetric = Logical True\n",
    );
    assert!(valid.is_ok(), "unexpected errors: {:?}", valid.errors);
    assert_eq!(valid.valid_lines.len(), 2);
    assert!(valid.warnings.is_empty());

    // Empty key (`= val`) -> blocked
    let empty_key = validate_additional_elmer_keywords("= UMFPACK");
    assert!(!empty_key.is_ok());
    assert!(empty_key.errors.iter().any(|e| e.contains("键为空")));

    // Missing `=` on non-comment line -> blocked
    let no_eq = validate_additional_elmer_keywords("Linear System Symmetric");
    assert!(!no_eq.is_ok());
    assert!(no_eq.errors.iter().any(|e| e.contains("缺少 '='")));

    // Empty value (`Key =`) -> blocked
    let empty_val = validate_additional_elmer_keywords("Linear System Direct Method =   ");
    assert!(!empty_val.is_ok());
    assert!(empty_val.errors.iter().any(|e| e.contains("值为空")));

    // Control character (NUL) -> blocked
    let nul_err = validate_additional_elmer_keywords("Linear System Direct Method = UMFPACK\0");
    assert!(!nul_err.is_ok());
    assert!(nul_err.errors.iter().any(|e| e.contains("控制字符")));

    // `End` block closure / section injection -> blocked
    let end_bare = validate_additional_elmer_keywords("End");
    assert!(!end_bare.is_ok());
    assert!(end_bare.errors.iter().any(|e| e.contains("End")));

    let end_kv = validate_additional_elmer_keywords("End = Logical True");
    assert!(!end_kv.is_ok());
    assert!(end_kv.errors.iter().any(|e| e.contains("End")));

    let end_solver = validate_additional_elmer_keywords("End Solver = 1");
    assert!(!end_solver.is_ok());
    assert!(end_solver.errors.iter().any(|e| e.contains("End")));

    // Duplicate of built-in solver keywords -> non-blocking warnings
    let dup = validate_additional_elmer_keywords(
        "linear system solver = Direct\nLinear System Preconditioning = ILU1\nLinear System Abort Not Converged = False\n",
    );
    assert!(dup.is_ok(), "duplicate warnings must be non-blocking: {:?}", dup.errors);
    assert_eq!(dup.warnings.len(), 3, "expected 3 warnings, got: {:?}", dup.warnings);

    // Duplicate user key within additional keywords -> non-blocking warning
    let self_dup = validate_additional_elmer_keywords(
        "Linear System Direct Method = UMFPACK\nlinear system direct method = MUMPS\n",
    );
    assert!(self_dup.is_ok());
    assert_eq!(self_dup.warnings.len(), 1);
}

#[test]
fn additional_elmer_keywords_append_into_solver_block_and_reject_invalid() {
    let p = Project::demo();
    let params = crate::model::evaluate_project_parameters(&p).0;
    let mesh = crate::mesh::generate_mesh(&p, &params).unwrap();

    let opts = ElmerExportOptions {
        mode: ElmerPhysicsMode::HeatTransfer,
        time: ElmerTimeMode::SteadyState,
        additional_keywords: "Linear System Direct Method = UMFPACK\nLinear System Symmetric = Logical True\n".into(),
        ..Default::default()
    };
    let sif = build_sif_text_with_options(&p, &params, &mesh, &opts).unwrap();
    let solver_start = sif.find("Solver 1\n").expect("Solver 1 block missing");
    let solver_tail = &sif[solver_start..];
    let solver_end = solver_tail.find("\nEnd\n").expect("Solver 1 End missing");
    let solver_block = &solver_tail[..=solver_end];
    assert!(
        solver_block.contains("  Linear System Direct Method = UMFPACK\n"),
        "custom keyword missing inside Solver 1:\n{solver_block}"
    );
    assert!(
        solver_block.contains("  Linear System Symmetric = Logical True\n"),
        "second custom keyword missing inside Solver 1:\n{solver_block}"
    );

    // Invalid keywords must fail SIF generation
    let bad_opts = ElmerExportOptions {
        mode: ElmerPhysicsMode::HeatTransfer,
        time: ElmerTimeMode::SteadyState,
        additional_keywords: "End\nSolver 99\n".into(),
        ..Default::default()
    };
    assert!(build_sif_text_with_options(&p, &params, &mesh, &bad_opts).is_err());
}



#[test]
fn vtu_binary_uncompressed_two_chunk_padded_base64_decodes_cleanly() {
    let dir = ticket61_temp_dir("two_chunk_b64");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let temps = [300.25_f64, 345.75_f64, 399.5_f64];
    let mut payload = Vec::new();
    for v in temps {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    let header_bytes = (payload.len() as u32).to_le_bytes();
    // Standard VTK uncompressed inline binary encodes header and payload as two separate padded Base64 blocks.
    let two_chunk_b64 = format!("{}{}", test_b64_encode(&header_bytes), test_b64_encode(&payload));
    let xml = format!(
        r#"<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian" header_type="UInt32">
  <UnstructuredGrid>
    <Piece NumberOfPoints="3" NumberOfCells="0">
      <PointData>
        <DataArray type="Float64" Name="temperature" NumberOfComponents="1" format="binary">
          {two_chunk_b64}
        </DataArray>
      </PointData>
    </Piece>
  </UnstructuredGrid>
</VTKFile>"#
    );
    let p = dir.join("two_chunk.vtu");
    std::fs::write(&p, xml).unwrap();
    let got = read_vtu_scalar(&p, "temperature", temps.len()).expect("two-chunk b64 decode");
    for (a, b) in got.iter().zip(temps.iter()) {
        assert!((a - b).abs() < 1e-12, "mismatch: {a} vs {b}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn build_sif_text_preview_enforces_same_validation_as_export() {
    let mut project = Project::demo();
    project.physics.kind = PhysicsKind::SolidMechanics;
    project.physics.solid.formulation = crate::model::SolidFormulation::PlaneStress;
    let params = crate::model::evaluate_project_parameters(&project).0;
    let mesh = crate::mesh::generate_mesh(&project, &params).unwrap();
    let opts = ElmerExportOptions::default();

    let err_2d = build_sif_text_with_options(&project, &params, &mesh, &opts).unwrap_err();
    assert!(
        err_2d.contains("不支持") && err_2d.contains("CalculiX"),
        "preview 2D rejection should use unified contract: {err_2d}"
    );

    project.physics.solid.formulation = crate::model::SolidFormulation::default();
    let mat_idx = mesh.domains[0].material;
    project.materials[mat_idx].yield_stress = "250e6".to_owned();
    let err_j2 = build_sif_text_with_options(&project, &params, &mesh, &opts).unwrap_err();
    assert!(
        err_j2.contains("J2") && err_j2.contains("CalculiX"),
        "preview J2 plasticity rejection should match export: {err_j2}"
    );
}


#[test]
fn validate_additional_elmer_keywords_blocks_semicolon_injection_and_core_overrides() {
    let res = validate_additional_elmer_keywords(
        "Linear System Max Iterations = 500; End; Solver 99\n\
         Procedure = \"evil_lib\" \"evil_entry\"\n\
         Equation = Hacked\n\
         Variable = -dofs 1 Foo\n\
         Variable DOFs = 1\n\
         Stabilize = Logical True\n\
         Custom Tag = \"a;b\"\n",
    );
    assert!(!res.is_ok(), "semicolon injection and core overrides must be rejected");
    assert!(
        res.errors.iter().any(|e| e.contains("';'")),
        "expected semicolon injection error, got: {:?}",
        res.errors
    );
    for forbidden in ["Procedure", "Equation", "Variable", "Variable DOFs"] {
        assert!(
            res.errors.iter().any(|e| e.contains(forbidden)),
            "expected forbidden override error for {forbidden}, got: {:?}",
            res.errors
        );
    }
    assert!(
        res.valid_lines.iter().any(|l| l.contains("Custom Tag = \"a;b\"")),
        "quoted semicolon should remain valid: {:?}",
        res.valid_lines
    );
}

#[test]
fn vtu_zlib_exact_block_multiple_last_partial_zero_decodes_cleanly() {
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write;

    let dir = ticket61_temp_dir("zlib_last_partial_zero");
    let temps = [300.0_f64, 325.5, 350.25, 375.75]; // 32 bytes = exact 2 * 16-byte blocks
    let mut raw_payload = Vec::new();
    for v in temps {
        raw_payload.extend_from_slice(&v.to_le_bytes());
    }
    let block_size = 16usize;
    let chunks: Vec<&[u8]> = raw_payload.chunks(block_size).collect();
    assert_eq!(chunks.len(), 2);
    let mut compressed_chunks = Vec::new();
    for ch in &chunks {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(ch).unwrap();
        compressed_chunks.push(enc.finish().unwrap());
    }
    // Per VTK XML spec, last_partial == 0 when payload is an exact multiple of block_size.
    let mut block = Vec::new();
    block.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    block.extend_from_slice(&(block_size as u32).to_le_bytes());
    block.extend_from_slice(&0u32.to_le_bytes());
    for cc in &compressed_chunks {
        block.extend_from_slice(&(cc.len() as u32).to_le_bytes());
    }
    for cc in &compressed_chunks {
        block.extend_from_slice(cc);
    }
    let b64 = test_b64_encode(&block);
    let xml = format!(
        r#"<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian" header_type="UInt32" compressor="vtkZLibDataCompressor">
  <UnstructuredGrid>
    <Piece NumberOfPoints="4" NumberOfCells="0">
      <PointData>
        <DataArray type="Float64" Name="temperature" NumberOfComponents="1" format="binary">
          {b64}
        </DataArray>
      </PointData>
    </Piece>
  </UnstructuredGrid>
</VTKFile>"#
    );
    let vtu = dir.join("exact_multiple.vtu");
    std::fs::write(&vtu, xml).unwrap();
    let got = read_vtu_scalar(&vtu, "temperature", temps.len()).expect("exact-block zlib decode");
    for (a, b) in got.iter().zip(temps.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn vtu_appended_base64_multi_array_unpadded_vector3_no_overread() {
    let dir = ticket61_temp_dir("appended_b64_multi");
    // 2 nodes x 3 components x 8 bytes = 48 bytes (exact multiple of 3 -> NO '=' Base64 padding!)
    let disp = [
        [1.0_f64, -2.5, 3.25],
        [4.5, 5.75, -6.125],
    ];
    let mut vec_payload = Vec::new();
    for v in &disp {
        for c in v {
            vec_payload.extend_from_slice(&c.to_le_bytes());
        }
    }
    let vec_hdr = (vec_payload.len() as u32).to_le_bytes();
    let vec_b64 = format!("{}{}", test_b64_encode(&vec_hdr), test_b64_encode(&vec_payload));
    assert!(!test_b64_encode(&vec_payload).contains('='));

    let temps = [310.0_f64, 390.0];
    let mut t_payload = Vec::new();
    for v in temps {
        t_payload.extend_from_slice(&v.to_le_bytes());
    }
    let t_hdr = (t_payload.len() as u32).to_le_bytes();
    let t_b64 = format!("{}{}", test_b64_encode(&t_hdr), test_b64_encode(&t_payload));

    let offset_t = vec_b64.len();
    // Append invalid Base64 garbage after the second array to prove neither array over-reads.
    let appended = format!("{vec_b64}{t_b64}@@@CORRUPT_TAIL@@@");
    let xml = format!(
        r#"<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian" header_type="UInt32">
  <UnstructuredGrid>
    <Piece NumberOfPoints="2" NumberOfCells="0">
      <PointData>
        <DataArray type="Float64" Name="displacement" NumberOfComponents="3" format="appended" offset="0"/>
        <DataArray type="Float64" Name="temperature" NumberOfComponents="1" format="appended" offset="{offset_t}"/>
      </PointData>
    </Piece>
  </UnstructuredGrid>
  <AppendedData encoding="base64">
   _{appended}
  </AppendedData>
</VTKFile>"#
    );
    let vtu = dir.join("multi_b64.vtu");
    std::fs::write(&vtu, xml).unwrap();

    let got_disp = read_vtu_vector3(&vtu, "displacement", 2).expect("unpadded vector3 appended b64");
    for (a, b) in got_disp.iter().zip(disp.iter()) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-12);
        }
    }
    let got_t = read_vtu_scalar(&vtu, "temperature", 2).expect("second scalar appended b64");
    for (a, b) in got_t.iter().zip(temps.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn vtu_appended_raw_containing_closing_tag_bytes_decodes_cleanly() {
    let dir = ticket61_temp_dir("appended_raw_tag_bytes");
    // 16 bytes literally containing b"</AppendedData>!" -> two valid finite Float64 values.
    let raw_payload = b"</AppendedData>!";
    let expected = [
        f64::from_le_bytes(raw_payload[0..8].try_into().unwrap()),
        f64::from_le_bytes(raw_payload[8..16].try_into().unwrap()),
    ];
    assert!(expected[0].is_finite() && expected[1].is_finite());

    let mut bytes = Vec::new();
    bytes.extend_from_slice(
        br#"<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian" header_type="UInt32">
  <UnstructuredGrid>
    <Piece NumberOfPoints="2" NumberOfCells="0">
      <PointData>
        <DataArray type="Float64" Name="temperature" NumberOfComponents="1" format="appended" offset="0"/>
      </PointData>
    </Piece>
  </UnstructuredGrid>
  <AppendedData encoding="raw">
_"#,
    );
    bytes.extend_from_slice(&(raw_payload.len() as u32).to_le_bytes());
    bytes.extend_from_slice(raw_payload);
    bytes.extend_from_slice(b"\n  </AppendedData>\n</VTKFile>\n");

    let vtu = dir.join("raw_tag_bytes.vtu");
    std::fs::write(&vtu, bytes).unwrap();
    let got = read_vtu_scalar(&vtu, "temperature", 2).expect("raw payload with closing tag bytes");
    assert_eq!(got[0].to_bits(), expected[0].to_bits());
    assert_eq!(got[1].to_bits(), expected[1].to_bits());
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn cli_elmer_strict_converge_nonzero_abort_emits_json_and_exit_code_3() {
    use std::os::unix::fs::PermissionsExt;

    let dir = ticket60_temp_dir("cli_strict_nonzero_abort");
    let work_dir = dir.join("work_abort");
    let summary_path = dir.join("summary_abort.json");
    let stub = dir.join("fake_elmer_abort.sh");
    let script = "#!/bin/sh\necho 'WARNING:: IterSolve: Linear system did not converge.'\necho 'ERROR:: Aborting because Linear System Abort Not Converged = True' >&2\nexit 1\n";
    std::fs::write(&stub, script).unwrap();
    std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();

    let args = vec![
        "solve".to_owned(),
        "--library".to_owned(),
        "heat-block".to_owned(),
        "--backend".to_owned(),
        "elmer".to_owned(),
        "--solver-bin".to_owned(),
        stub.to_string_lossy().into_owned(),
        "--work-dir".to_owned(),
        work_dir.to_string_lossy().into_owned(),
        "--summary-json".to_owned(),
        summary_path.to_string_lossy().into_owned(),
        "--strict-converge".to_owned(),
        "--quiet".to_owned(),
    ];
    let parsed = crate::cli::parse_cli_args(args.iter().map(|s| s.as_str())).unwrap();
    let code = crate::cli::run_headless(parsed);
    assert_eq!(code, 3, "expected EXIT_UNCONVERGED (3) on diagnosed non-convergence abort");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&summary_path).unwrap()).unwrap();
    assert!(!json["all_converged"].as_bool().unwrap_or(true));
    assert!(!json["convergence_warnings"].as_array().unwrap().is_empty());

    // Same diagnosed non-convergence abort with --summary-json but WITHOUT --strict-converge
    // must still write the diagnostic JSON AND exit non-zero (1), never EXIT_OK (0).
    let non_strict_summary = dir.join("summary_abort_non_strict.json");
    let non_strict_work = dir.join("work_abort_non_strict");
    let non_strict_args = vec![
        "solve".to_owned(),
        "--library".to_owned(),
        "heat-block".to_owned(),
        "--backend".to_owned(),
        "elmer".to_owned(),
        "--solver-bin".to_owned(),
        stub.to_string_lossy().into_owned(),
        "--work-dir".to_owned(),
        non_strict_work.to_string_lossy().into_owned(),
        "--summary-json".to_owned(),
        non_strict_summary.to_string_lossy().into_owned(),
        "--quiet".to_owned(),
    ];
    let non_strict_parsed =
        crate::cli::parse_cli_args(non_strict_args.iter().map(|s| s.as_str())).unwrap();
    let non_strict_code = crate::cli::run_headless(non_strict_parsed);
    assert_eq!(
        non_strict_code, 1,
        "expected EXIT_RUNTIME_ERROR (1) when --summary-json is used without --strict-converge on non-convergence abort"
    );
    let non_strict_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&non_strict_summary).unwrap()).unwrap();
    assert!(!non_strict_json["all_converged"].as_bool().unwrap_or(true));
    assert_eq!(non_strict_json["case_count"].as_u64(), Some(0));

    // Unrelated crash (exit 1, no convergence diagnostic) must remain distinct (exit code 1, no summary_json).
    let crash_stub = dir.join("fake_elmer_crash.sh");
    let crash_summary = dir.join("summary_crash.json");
    std::fs::write(&crash_stub, "#!/bin/sh\necho 'Segmentation fault' >&2\nexit 1\n").unwrap();
    std::fs::set_permissions(&crash_stub, std::fs::Permissions::from_mode(0o755)).unwrap();
    let crash_args = vec![
        "solve".to_owned(),
        "--library".to_owned(),
        "heat-block".to_owned(),
        "--backend".to_owned(),
        "elmer".to_owned(),
        "--solver-bin".to_owned(),
        crash_stub.to_string_lossy().into_owned(),
        "--work-dir".to_owned(),
        dir.join("work_crash").to_string_lossy().into_owned(),
        "--summary-json".to_owned(),
        crash_summary.to_string_lossy().into_owned(),
        "--strict-converge".to_owned(),
        "--quiet".to_owned(),
    ];
    let crash_parsed = crate::cli::parse_cli_args(crash_args.iter().map(|s| s.as_str())).unwrap();
    let crash_code = crate::cli::run_headless(crash_parsed);
    assert_eq!(crash_code, 1, "unrelated crash should exit with code 1, not 3");
    assert!(!crash_summary.exists(), "unrelated crash should not emit summary JSON");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn elmer_calculix_filtered_alts_respects_study_kind() {
    use crate::model::{StudyKind, TimeStepperKind};

    let ccx = crate::external::ExternalBackend::CalculiX.label();
    let make_proj = |physics: PhysicsKind, study: StudyKind| {
        let mut p = Project::demo();
        p.physics.kind = physics;
        p.study.kind = study;
        p.study.time_stepper = TimeStepperKind::Bdf1;
        p.study.adaptive_time_step = false;
        p
    };

    assert!(elmer_calculix_filtered_alts(&make_proj(
        PhysicsKind::SolidMechanics,
        StudyKind::Stationary
    ))
    .contains(&ccx));
    assert_eq!(
        elmer_calculix_filtered_alts(&make_proj(
            PhysicsKind::ThermalStress,
            StudyKind::Eigenfrequency
        )),
        vec!["内置求解器"]
    );
    assert_eq!(
        elmer_calculix_filtered_alts(&make_proj(
            PhysicsKind::ThermalStress,
            StudyKind::FrequencyDomain
        )),
        vec!["内置求解器"]
    );
    assert!(elmer_calculix_filtered_alts(&make_proj(
        PhysicsKind::SolidMechanics,
        StudyKind::Eigenfrequency
    ))
    .contains(&ccx));
    assert_eq!(
        elmer_calculix_filtered_alts(&make_proj(PhysicsKind::LaminarFlow, StudyKind::Stationary)),
        vec!["内置求解器"]
    );

    // Transient HeatTransfer: BDF1 fixed step allows CalculiX, BDF2 or adaptive blocks it.
    let mut tr_heat = make_proj(PhysicsKind::HeatTransfer, StudyKind::Transient);
    assert!(elmer_calculix_filtered_alts(&tr_heat).contains(&ccx));
    tr_heat.study.time_stepper = TimeStepperKind::Bdf2;
    assert_eq!(elmer_calculix_filtered_alts(&tr_heat), vec!["内置求解器"]);
    tr_heat.study.time_stepper = TimeStepperKind::Bdf1;
    tr_heat.study.adaptive_time_step = true;
    assert_eq!(elmer_calculix_filtered_alts(&tr_heat), vec!["内置求解器"]);
}

#[test]
fn elmer_sif_umfpack_newton_line_search_and_nonlinear_validation() {
    let p = Project::demo();
    let (params, _) = crate::model::evaluate_project_parameters(&p);
    let mesh = generate_mesh(&p, &params).unwrap();

    // Default Iterative mode preserves exact BiCGStab + ILU0 output.
    let sif_iter = build_sif_with_options(&p, &params, &mesh, &ElmerExportOptions::default()).unwrap();
    assert!(sif_iter.contains("Linear System Solver = Iterative"));
    assert!(sif_iter.contains("Linear System Iterative Method = BiCGStab"));
    assert!(sif_iter.contains("Linear System Preconditioning = ILU0"));
    assert!(sif_iter.contains("Linear System Max Iterations = 1000"));
    assert!(sif_iter.contains("Linear System Convergence Tolerance = 1.0e-10"));
    assert!(!sif_iter.contains("Linear System Direct Method = UMFPACK"));
    assert!(!sif_iter.contains("Nonlinear System Linesearch Iterations"));

    // UMFPACK + Newton line search + custom nonlinear controls.
    let umfpack_opts = ElmerExportOptions {
        linear_solver: crate::model::ElmerLinearSolver::Umfpack,
        newton_line_search: true,
        nonlinear_tol: Some(1e-7),
        nonlinear_max_iter: Some(35),
        ..ElmerExportOptions::default()
    };
    let sif_direct = build_sif_with_options(&p, &params, &mesh, &umfpack_opts).unwrap();
    assert!(sif_direct.contains("Linear System Solver = Direct"));
    assert!(sif_direct.contains("Linear System Direct Method = UMFPACK"));
    assert!(sif_direct.contains("Linear System Abort Not Converged = True"));
    assert!(!sif_direct.contains("Linear System Iterative Method"));
    assert!(!sif_direct.contains("Linear System Preconditioning"));
    assert!(!sif_direct.contains("Linear System Max Iterations"));
    assert!(!sif_direct.contains("Linear System Convergence Tolerance"));
    assert!(sif_direct.contains("Nonlinear System Newton After Iterations = Integer 3"));
    assert!(sif_direct.contains("Nonlinear System Newton After Tolerance = Real 1.0e-3"));
    assert!(sif_direct.contains("Nonlinear System Linesearch = Logical True"));
    assert!(sif_direct.contains("Nonlinear System Linesearch Iterations = Integer 5"));
    assert!(sif_direct.contains("Nonlinear System Max Iterations = Integer 35"));
    assert!(sif_direct.contains(&format!(
        "Nonlinear System Convergence Tolerance = Real {}",
        fmt_sif(1e-7)
    )));

    // LaminarFlow with overridden nonlinear tol/max_iter must not duplicate default 25 / 1.0e-5.
    let mut p_flow = p.clone();
    p_flow.physics.kind = PhysicsKind::LaminarFlow;
    let sif_flow = build_sif_with_options(&p_flow, &params, &mesh, &umfpack_opts).unwrap();
    assert_eq!(
        sif_flow.matches("Nonlinear System Max Iterations").count(),
        1,
        "LaminarFlow must emit Nonlinear System Max Iterations once"
    );
    assert_eq!(
        sif_flow.matches("Nonlinear System Convergence Tolerance").count(),
        1,
        "LaminarFlow must emit Nonlinear System Convergence Tolerance once"
    );
    assert!(sif_flow.contains("Nonlinear System Max Iterations = Integer 35"));

    // Invalid nonlinear tolerance and max iterations (including out-of-range bounds) must be rejected honestly.
    for bad_tol in [0.0, -1e-6, 1e-16, 1.5, f64::NAN, f64::INFINITY] {
        let opts = ElmerExportOptions {
            nonlinear_tol: Some(bad_tol),
            ..ElmerExportOptions::default()
        };
        assert!(opts.validate(PhysicsKind::HeatTransfer).is_err());
        assert!(build_sif_with_options(&p, &params, &mesh, &opts).is_err());
    }
    for bad_n in [0, 10_001] {
        let bad_iter = ElmerExportOptions {
            nonlinear_max_iter: Some(bad_n),
            ..ElmerExportOptions::default()
        };
        assert!(bad_iter.validate(PhysicsKind::HeatTransfer).is_err());
        assert!(build_sif_with_options(&p, &params, &mesh, &bad_iter).is_err());
    }

    // Option-aware additional keyword validator warns on collisions with active UMFPACK/Newton keys.
    let warn_check = validate_additional_elmer_keywords_with_options(
        "Linear System Direct Method = MUMPS\nNonlinear System Linesearch = Logical False\nNonlinear System Linesearch Iterations = Integer 8\n",
        crate::model::ElmerLinearSolver::Umfpack,
        1,
        true,
    );
    assert!(warn_check.is_ok());
    assert_eq!(warn_check.warnings.len(), 3);
}

#[test]
fn elmer_multi_frequency_harmonic_sweep_export_parse_and_validate() {
    use crate::model::{SolidBc, SolidBcKind, StudyKind};
    let (mut p, params, mesh) = demo_case();
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.study.kind = StudyKind::FrequencyDomain;
    p.study.freq_start_hz = "10".into();
    p.study.freq_end_hz = "100".into();
    p.study.freq_steps = 4;
    p.study.freq_log_scale = false;
    let bx0 = mesh.boundaries.iter().find(|b| b.name.contains("-X")).unwrap().id;
    let bx1 = mesh.boundaries.iter().find(|b| b.name.contains("+X")).unwrap().id;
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

    let freqs_lin = parse_elmer_frequency_sweep(&p, &params).unwrap();
    assert_eq!(freqs_lin.len(), 4);
    assert!((freqs_lin[0] - 10.0).abs() < 1e-9);
    assert!((freqs_lin[1] - 40.0).abs() < 1e-9);
    assert!((freqs_lin[2] - 70.0).abs() < 1e-9);
    assert!((freqs_lin[3] - 100.0).abs() < 1e-9);

    let sif_lin = build_sif(&p, &params, &mesh).unwrap();
    assert!(sif_lin.contains("Simulation Type = Scanning"));
    assert!(sif_lin.contains("Timestep Intervals(1) = 4"));
    assert!(sif_lin.contains("Timestep Sizes(1) = 1.0"));
    assert!(sif_lin.contains("Harmonic Analysis = Logical True"));
    assert!(sif_lin.contains("Frequency = Variable Time"));

    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp_dir = std::env::temp_dir().join(format!(
        "pc_elmer_freq_parse_{}_{}",
        std::process::id(),
        nonce
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let sif_path = tmp_dir.join("case.sif");
    std::fs::write(&sif_path, &sif_lin).unwrap();
    let parsed_lin = runner::parse_sif_frequencies_hz(&sif_path);
    assert_eq!(parsed_lin.len(), 4);
    for (a, b) in parsed_lin.iter().zip(freqs_lin.iter()) {
        assert!((a - b).abs() < 1e-9);
    }

    // Logarithmic sweep roundtrip
    p.study.freq_log_scale = true;
    p.study.freq_steps = 3;
    let freqs_log = parse_elmer_frequency_sweep(&p, &params).unwrap();
    assert!((freqs_log[0] - 10.0).abs() < 1e-9);
    assert!((freqs_log[1] - 10.0_f64 * 10.0_f64.sqrt()).abs() < 1e-6);
    assert!((freqs_log[2] - 100.0).abs() < 1e-9);
    let sif_log = build_sif(&p, &params, &mesh).unwrap();
    std::fs::write(&sif_path, &sif_log).unwrap();
    let parsed_log = runner::parse_sif_frequencies_hz(&sif_path);
    assert_eq!(parsed_log.len(), 3);
    assert!((parsed_log[1] - freqs_log[1]).abs() < 1e-9);

    // Closely-spaced frequencies must preserve all 17 significant digits in SIF roundtrip.
    p.study.freq_log_scale = false;
    p.study.freq_start_hz = "10000".into();
    p.study.freq_end_hz = "10000.000000000002".into();
    p.study.freq_steps = 2;
    let expected_tight = parse_elmer_frequency_sweep(&p, &params).unwrap();
    assert_eq!(expected_tight, vec![10000.0_f64, 10000.000000000002_f64]);
    let sif_tight = build_sif(&p, &params, &mesh).unwrap();
    std::fs::write(&sif_path, &sif_tight).unwrap();
    let parsed_tight = runner::parse_sif_frequencies_hz(&sif_path);
    assert_eq!(parsed_tight, expected_tight);

    // Single-frequency export also preserves full f64 precision.
    p.study.freq_start_hz = "1.0000000004".into();
    p.study.freq_end_hz = "2.0".into();
    p.study.freq_steps = 1;
    let sif_single = build_sif(&p, &params, &mesh).unwrap();
    std::fs::write(&sif_path, &sif_single).unwrap();
    let parsed_single = runner::parse_sif_frequencies_hz(&sif_path);
    assert_eq!(parsed_single, vec![1.0000000004_f64]);
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // Invalid sequences rejected honestly
    p.study.freq_steps = 0;
    assert!(parse_elmer_frequency_sweep(&p, &params).is_err());
    p.study.freq_steps = 3;
    p.study.freq_start_hz = "0".into();
    assert!(parse_elmer_frequency_sweep(&p, &params).is_err());
    p.study.freq_start_hz = "-5".into();
    assert!(parse_elmer_frequency_sweep(&p, &params).is_err());
    p.study.freq_start_hz = "200".into();
    p.study.freq_end_hz = "100".into();
    assert!(parse_elmer_frequency_sweep(&p, &params).is_err());
}

#[test]
fn elmer_multi_segment_transient_export_timestamps_and_validation() {
    use crate::model::StudyKind;
    let (mut p, params, mesh) = demo_case();
    p.study.kind = StudyKind::Transient;
    let segs = vec![
        crate::model::ElmerTransientSegment {
            timestep_size: "0.05".into(),
            timestep_intervals: 4,
            output_interval: 2,
        },
        crate::model::ElmerTransientSegment {
            timestep_size: "0.2".into(),
            timestep_intervals: 3,
            output_interval: 1,
        },
    ];
    let time = eval_elmer_transient_segments(&segs, &params, 2).unwrap();
    let opts = ElmerExportOptions {
        mode: ElmerPhysicsMode::HeatTransfer,
        time: time.clone(),
        abort_not_converged: true,
        binary_vtu: false,
        additional_keywords: String::default(),
        ..ElmerExportOptions::default()
    };
    let sif = build_sif_text_with_options(&p, &params, &mesh, &opts).unwrap();
    assert!(sif.contains("Simulation Type = Transient"));
    assert!(sif.contains("Timestepping Method = BDF"));
    assert!(sif.contains("Heat Capacity = Real "));
    assert!(!sif.contains("Specific Heat ="));
    assert!(sif.contains("BDF Order = 2"));
    assert!(
        sif.contains(&format!("Timestep Sizes(2) = {} {}", fmt_sif(0.05), fmt_sif(0.2))),
        "unexpected Timestep Sizes line in SIF:\n{sif}"
    );
    assert!(sif.contains("Timestep Intervals(2) = 4 3"));
    assert!(sif.contains("Output Intervals(2) = 2 1"));

    // Verify exact ElmerSolver.F90 cadence ((global_step - 1) % output_interval == 0):
    // seg 1 outputs at global_step 1 (0.05s) and 3 (0.15s);
    // seg 2 outputs at global_step 5 (0.40s), 6 (0.60s), 7 (0.80s).
    let times = compute_elmer_transient_output_times(&time);
    let expected = [0.05, 0.15, 0.40, 0.60, 0.80];
    assert_eq!(times.len(), expected.len());
    for (a, b) in times.iter().zip(expected.iter()) {
        assert!((a - b).abs() < 1e-9, "expected t={b}, got t={a}");
    }
    let (n_frames, total_t) = summarize_elmer_transient_schedule(&time);
    assert_eq!(n_frames, expected.len());
    assert!((total_t - 0.80).abs() < 1e-9);

    // Uneven segment boundary (per-segment reset): seg1 (3 steps, o=2) -> local 1, 3 (0.05, 0.15);
    // seg2 (4 steps, o=2) -> local 1, 3 + forced final 4 (0.35, 0.75, 0.95).
    let uneven_mode = ElmerTimeMode::TransientMulti {
        segments: vec![
            ElmerTimeSegment { timestep_size: 0.05, timestep_intervals: 3, output_interval: 2 },
            ElmerTimeSegment { timestep_size: 0.20, timestep_intervals: 4, output_interval: 2 },
        ],
        bdf_order: 2,
    };
    let uneven_times = compute_elmer_transient_output_times(&uneven_mode);
    let uneven_expected = [0.05, 0.15, 0.35, 0.75, 0.95];
    assert_eq!(uneven_times.len(), uneven_expected.len());
    for (a, b) in uneven_times.iter().zip(uneven_expected.iter()) {
        assert!((a - b).abs() < 1e-9, "uneven expected t={b}, got t={a}");
    }
    let (u_frames, u_total) = summarize_elmer_transient_schedule(&uneven_mode);
    assert_eq!(u_frames, uneven_expected.len());
    assert!((u_total - 0.95).abs() < 1e-9);

    // Forced final save when last step is not saved by modulo (n=4, o=2 -> steps 1, 3, and forced 4).
    let forced_last = ElmerTimeMode::Transient {
        timestep_size: 0.1,
        timestep_intervals: 4,
        output_interval: 2,
        bdf_order: 1,
    };
    let fl_times = compute_elmer_transient_output_times(&forced_last);
    assert_eq!(fl_times.len(), 3);
    assert!((fl_times[0] - 0.1).abs() < 1e-9);
    assert!((fl_times[1] - 0.3).abs() < 1e-9);
    assert!((fl_times[2] - 0.4).abs() < 1e-9);
    assert_eq!(summarize_elmer_transient_schedule(&forced_last).0, 3);

    // DoS / OOM bounds on segment count and cumulative steps
    let too_many_segs: Vec<_> = (0..=MAX_ELMER_TRANSIENT_SEGMENTS)
        .map(|_| crate::model::ElmerTransientSegment {
            timestep_size: "0.1".into(),
            timestep_intervals: 1,
            output_interval: 1,
        })
        .collect();
    assert!(eval_elmer_transient_segments(&too_many_segs, &params, 2).is_err());
    let too_many_steps = vec![crate::model::ElmerTransientSegment {
        timestep_size: "0.1".into(),
        timestep_intervals: (MAX_ELMER_TRANSIENT_STEPS as u32) + 1,
        output_interval: 1,
    }];
    assert!(eval_elmer_transient_segments(&too_many_steps, &params, 2).is_err());

    // Strict validation rejections
    assert!(eval_elmer_transient_segments(&[], &params, 2).is_err());
    assert!(eval_elmer_transient_segments(
        &[crate::model::ElmerTransientSegment {
            timestep_size: "0".into(),
            timestep_intervals: 2,
            output_interval: 1,
        }],
        &params,
        2,
    )
    .is_err());
    assert!(eval_elmer_transient_segments(
        &[crate::model::ElmerTransientSegment {
            timestep_size: "-0.1".into(),
            timestep_intervals: 2,
            output_interval: 1,
        }],
        &params,
        2,
    )
    .is_err());
    assert!(eval_elmer_transient_segments(
        &[crate::model::ElmerTransientSegment {
            timestep_size: "0.1".into(),
            timestep_intervals: 0,
            output_interval: 1,
        }],
        &params,
        2,
    )
    .is_err());
    assert!(eval_elmer_transient_segments(
        &[crate::model::ElmerTransientSegment {
            timestep_size: "0.1".into(),
            timestep_intervals: 2,
            output_interval: 0,
        }],
        &params,
        2,
    )
    .is_err());
    assert!(eval_elmer_transient_segments(
        &[crate::model::ElmerTransientSegment {
            timestep_size: "1e308".into(),
            timestep_intervals: 10,
            output_interval: 1,
        }],
        &params,
        2,
    )
    .is_err());

    // Empty TransientMulti directly in ElmerExportOptions also rejected
    let empty_opts = ElmerExportOptions {
        mode: ElmerPhysicsMode::HeatTransfer,
        time: ElmerTimeMode::TransientMulti {
            segments: Vec::new(),
            bdf_order: 2,
        },
        ..ElmerExportOptions::default()
    };
    assert!(build_sif_text_with_options(&p, &params, &mesh, &empty_opts).is_err());
}


#[test]
fn elmer_mpi_mumps_and_parallel_iterative_sif_options() {
    let p = Project::demo();
    let (params, _) = crate::model::evaluate_project_parameters(&p);
    let mesh = generate_mesh(&p, &params).unwrap();

    // Serial iterative preserves BiCGStab + ILU0 without Optimize Bandwidth = Logical False.
    let serial_iter = build_sif_with_options(
        &p,
        &params,
        &mesh,
        &ElmerExportOptions {
            linear_solver: crate::model::ElmerLinearSolver::Iterative,
            mpi_procs: 1,
            ..ElmerExportOptions::default()
        },
    )
    .unwrap();
    assert!(serial_iter.contains("Linear System Preconditioning = ILU0"));
    assert!(!serial_iter.contains("Optimize Bandwidth = Logical False"));

    // Parallel iterative (mpi_procs > 1) avoids serial-only ILU0 and bandwidth optimization.
    let parallel_iter = build_sif_with_options(
        &p,
        &params,
        &mesh,
        &ElmerExportOptions {
            linear_solver: crate::model::ElmerLinearSolver::Iterative,
            mpi_procs: 4,
            ..ElmerExportOptions::default()
        },
    )
    .unwrap();
    assert!(parallel_iter.contains("Linear System Solver = Iterative"));
    assert!(parallel_iter.contains("Linear System Preconditioning = Diagonal"));
    assert!(parallel_iter.contains("Optimize Bandwidth = Logical False"));
    assert!(!parallel_iter.contains("Linear System Preconditioning = ILU0"));

    // MUMPS direct solver exports cleanly.
    let mumps_sif = build_sif_with_options(
        &p,
        &params,
        &mesh,
        &ElmerExportOptions {
            linear_solver: crate::model::ElmerLinearSolver::Mumps,
            mpi_procs: 2,
            ..ElmerExportOptions::default()
        },
    )
    .unwrap();
    assert!(mumps_sif.contains("Linear System Solver = Direct"));
    assert!(mumps_sif.contains("Linear System Direct Method = MUMPS"));
    assert!(!mumps_sif.contains("Linear System Preconditioning = ILU0"));

    // Elmer v26.2 "Unused keywords" report echoing `linear system abort not converged` must not false-positive.
    assert!(
        detect_elmer_non_convergence("       Solver 1              linear system abort not converged")
            .is_none()
    );

        // MUMPS option-aware keyword validation flags duplicate Linear System Direct Method.
    let kw_check = validate_additional_elmer_keywords_with_options(
        "Linear System Direct Method = UMFPACK\n",
        crate::model::ElmerLinearSolver::Mumps,
        1,
        false,
    );
    assert!(kw_check.is_ok());
    assert!(
        kw_check
            .warnings
            .iter()
            .any(|w| w.contains("Linear System Direct Method")),
        "expected duplicate warning for MUMPS, got: {:?}",
        kw_check.warnings
    );
}

#[test]
fn elmer_pvtu_parallel_merge_reconstructs_global_fields_and_blocks_traversal() {
    let dir = std::env::temp_dir().join(format!(
        "physiccraft_pvtu_merge_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let mesh_dir = dir.join("mesh");
    let part_dir = mesh_dir.join("partitioning.2");
    std::fs::create_dir_all(&part_dir).unwrap();

    // Global mesh has 4 nodes (1..=4); part 1 owns {1, 2, 3}, part 2 owns {2, 3, 4}.
    std::fs::write(
        part_dir.join("part.1.nodes"),
        "1 -1 0 0 0\n2 -1 1 0 0\n3 -1 0 1 0\n",
    )
    .unwrap();
    std::fs::write(
        part_dir.join("part.2.nodes"),
        "2 -1 1 0 0\n3 -1 0 1 0\n4 -1 1 1 0\n",
    )
    .unwrap();

    let vtu1 = r#"<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <UnstructuredGrid>
    <Piece NumberOfPoints="3" NumberOfCells="1">
      <PointData>
        <DataArray type="Float64" Name="temperature" NumberOfComponents="1" format="ascii">
          300.0 325.0 350.0
        </DataArray>
      </PointData>
    </Piece>
  </UnstructuredGrid>
</VTKFile>"#;
    let vtu2 = r#"<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <UnstructuredGrid>
    <Piece NumberOfPoints="3" NumberOfCells="1">
      <PointData>
        <DataArray type="Float64" Name="temperature" NumberOfComponents="1" format="ascii">
          325.0 350.0 400.0
        </DataArray>
      </PointData>
    </Piece>
  </UnstructuredGrid>
</VTKFile>"#;
    let pvtu = r#"<?xml version="1.0"?>
<VTKFile type="PUnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <PUnstructuredGrid>
    <Piece Source="case_2np1_t0001.vtu"/>
    <Piece Source="case_2np2_t0001.vtu"/>
  </PUnstructuredGrid>
</VTKFile>"#;

    std::fs::write(mesh_dir.join("case_2np1_t0001.vtu"), vtu1).unwrap();
    std::fs::write(mesh_dir.join("case_2np2_t0001.vtu"), vtu2).unwrap();
    let pvtu_path = mesh_dir.join("case_t0001.pvtu");
    std::fs::write(&pvtu_path, pvtu).unwrap();

    let res = load_elmer_vtu_result_with_vtu_nodes(
        &pvtu_path,
        "temperature",
        4,
        4,
        ResolvedElmerPhysics::HeatTransfer,
        PhysicsKind::HeatTransfer,
    )
    .expect("PVTU merge should succeed");
    assert_eq!(res.values.as_slice(), &[300.0, 325.0, 350.0, 400.0]);

    // Path traversal in <Piece Source="..."/> must be rejected.
    let bad_pvtu = mesh_dir.join("case_t0002.pvtu");
    std::fs::write(
        &bad_pvtu,
        r#"<VTKFile type="PUnstructuredGrid"><PUnstructuredGrid><Piece Source="../escape.vtu"/></PUnstructuredGrid></VTKFile>"#,
    )
    .unwrap();
    let err = load_elmer_vtu_result_with_vtu_nodes(
        &bad_pvtu,
        "temperature",
        4,
        4,
        ResolvedElmerPhysics::HeatTransfer,
        PhysicsKind::HeatTransfer,
    )
    .unwrap_err();
    assert!(err.contains("非法路径"), "expected traversal error, got: {err}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn elmer_mpi_missing_component_and_umfpack_degrade_honestly_via_stub() {
    use std::os::unix::fs::PermissionsExt;

    let p = Project::demo();
    let (params, _) = crate::model::evaluate_project_parameters(&p);
    let features = crate::geometry::resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let n_nodes = mesh.nodes.len();

    let base_dir = std::env::temp_dir().join(format!(
        "physiccraft_elmer_mpi_degrade_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base_dir);
    std::fs::create_dir_all(&base_dir).unwrap();

    // Stub serial ElmerSolver that writes a valid ASCII VTU and exits 0.
    let stub_solver = base_dir.join("ElmerSolver");
    let vals = vec!["310.5"; n_nodes].join(" ");
    let script = format!(
        "#!/bin/sh\ncat > case0001.vtu << 'VTUEOF'\n<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n  <UnstructuredGrid>\n    <Piece NumberOfPoints=\"{n_nodes}\" NumberOfCells=\"0\">\n      <PointData>\n        <DataArray type=\"Float64\" Name=\"temperature\" NumberOfComponents=\"1\" format=\"ascii\">\n{vals}\n        </DataArray>\n      </PointData>\n    </Piece>\n  </UnstructuredGrid>\n</VTKFile>\nVTUEOF\necho \"ELMER SOLVER FINISHED\"\nexit 0\n"
    );
    std::fs::write(&stub_solver, script).unwrap();
    let mut perms = std::fs::metadata(&stub_solver).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&stub_solver, perms).unwrap();

    let cases: [(&str, ElmerMpiTools, crate::model::ElmerLinearSolver, &str); 4] = [
        (
            "missing_grid",
            ElmerMpiTools {
                elmer_grid: None,
                mpi_launcher: Some("/bin/true".into()),
                elmer_solver_mpi: Some("/bin/true".into()),
            },
            crate::model::ElmerLinearSolver::Iterative,
            "ElmerGrid",
        ),
        (
            "missing_mpi",
            ElmerMpiTools {
                elmer_grid: Some("/bin/true".into()),
                mpi_launcher: None,
                elmer_solver_mpi: Some("/bin/true".into()),
            },
            crate::model::ElmerLinearSolver::Iterative,
            "mpirun",
        ),
        (
            "missing_solver_mpi",
            ElmerMpiTools {
                elmer_grid: Some("/bin/true".into()),
                mpi_launcher: Some("/bin/true".into()),
                elmer_solver_mpi: None,
            },
            crate::model::ElmerLinearSolver::Iterative,
            "ElmerSolver_mpi",
        ),
        (
            "umfpack_serial_only",
            ElmerMpiTools {
                elmer_grid: Some("/bin/true".into()),
                mpi_launcher: Some("/bin/true".into()),
                elmer_solver_mpi: Some("/bin/true".into()),
            },
            crate::model::ElmerLinearSolver::Umfpack,
            "UMFPACK",
        ),
    ];

    for (tag, mpi_tools, linear_solver, expected_token) in cases {
        let case_dir = base_dir.join(tag);
        let opts = ElmerExportOptions {
            linear_solver,
            mpi_procs: 2,
            ..ElmerExportOptions::default()
        };
        write_elmer_case_with_options(&p, &params, &mesh, &case_dir, &opts).unwrap();

        let (tx, rx) = std::sync::mpsc::channel();
        spawn_elmer_solver_with_mpi_tools(
            stub_solver.to_str().unwrap(),
            &case_dir,
            mesh.clone(),
            features.clone(),
            p.physics.kind,
            p.study.kind,
            opts,
            mpi_tools,
            tx,
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let mut logs = Vec::default();
        let mut sol_label = String::default();
        let mut finished = false;
        while let Ok(msg) = rx.recv() {
            match msg {
                SolverMsg::Log(l) => logs.push(l),
                SolverMsg::CaseDone { solution, .. } => {
                    sol_label.clone_from(&solution.case_label);
                    assert!((solution.result.values[0] - 310.5).abs() < 1e-9);
                }
                SolverMsg::Finished { .. } => {
                    finished = true;
                    break;
                }
                SolverMsg::Failed { message } => panic!("[{tag}] unexpected failure: {message}"),
                _ => {}
            }
        }
        assert!(finished, "[{tag}] solver did not finish");
        assert!(
            logs.iter().any(|l| l.contains("降级") && l.contains(expected_token)),
            "[{tag}] expected degradation log mentioning '{expected_token}', got: {logs:?}"
        );
        assert!(
            sol_label.contains("已降级串行") && sol_label.contains(expected_token),
            "[{tag}] expected case_label to mention degradation & '{expected_token}', got: {sol_label}"
        );
    }

    let _ = std::fs::remove_dir_all(&base_dir);
}

#[cfg(unix)]
#[test]
fn elmer_toolchain_probe_and_doctor_report_mpi_components() {
    use std::os::unix::fs::PermissionsExt;

    let dir = std::env::temp_dir().join(format!(
        "physiccraft_elmer_doctor_mpi_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let fake_elmer = dir.join("ElmerSolver");
    std::fs::write(
        &fake_elmer,
        "#!/bin/sh\necho \"ElmerSolver: Version: 26.2 (Rev: stub)\"\nexit 0\n",
    )
    .unwrap();
    let mut perms = std::fs::metadata(&fake_elmer).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&fake_elmer, perms).unwrap();

    // Place co-located ElmerGrid and ElmerSolver_mpi stubs.
    for name in ["ElmerGrid", "ElmerSolver_mpi"] {
        let p = dir.join(name);
        std::fs::write(&p, "#!/bin/sh\nexit 0\n").unwrap();
        let mut pm = std::fs::metadata(&p).unwrap().permissions();
        pm.set_mode(0o755);
        std::fs::set_permissions(&p, pm).unwrap();
    }

    let mpi = find_elmer_mpi_tools(Some(fake_elmer.to_str().unwrap()));
    assert!(mpi.elmer_grid.as_deref().is_some_and(|s| s.contains("ElmerGrid")));
    assert!(mpi
        .elmer_solver_mpi
        .as_deref()
        .is_some_and(|s| s.contains("ElmerSolver_mpi")));

    let report = crate::toolchain::probe_tool(
        crate::toolchain::ToolchainKind::Elmer,
        fake_elmer.to_str().unwrap(),
    );
    let crate::toolchain::ToolHealth::Ready { details, .. } = report.health else {
        panic!("expected Elmer ToolHealth::Ready, got {:?}", report.health);
    };
    assert!(details.iter().any(|d| d.starts_with("ElmerGrid: 可用")));
    assert!(details.iter().any(|d| d.starts_with("MPI 启动器 (mpirun/mpiexec):")));
    assert!(details.iter().any(|d| d.starts_with("ElmerSolver_mpi: 可用")));
    assert!(details.iter().any(|d| d.starts_with("MPI 并行求解:")));

    // Headless `doctor` plain text and JSON both expose the MPI component lines.
    let doc_text = crate::cli::execute_doctor(&crate::cli::DoctorArgs {
        json: false,
        gmsh_bin: String::default(),
        elmer_bin: fake_elmer.to_str().unwrap().to_owned(),
        calculix_bin: String::default(),
        openfoam_bin: String::default(),
    })
    .unwrap();
    assert!(doc_text.contains("ElmerGrid: 可用"), "doctor text missing ElmerGrid: {doc_text}");
    assert!(doc_text.contains("ElmerSolver_mpi: 可用"), "doctor text missing ElmerSolver_mpi: {doc_text}");
    assert!(doc_text.contains("MPI 启动器 (mpirun/mpiexec):"), "doctor text missing MPI launcher: {doc_text}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn elmer_export_options_validates_mpi_procs_and_parallel_optimize_bandwidth_warning() {
    for bad in [0_u32, 65_u32] {
        let opts = ElmerExportOptions {
            mpi_procs: bad,
            ..ElmerExportOptions::default()
        };
        assert!(
            opts.validate(PhysicsKind::HeatTransfer).is_err(),
            "expected mpi_procs={bad} to fail validation"
        );
    }
    let ok_opts = ElmerExportOptions {
        mpi_procs: 4,
        ..ElmerExportOptions::default()
    };
    assert!(ok_opts.validate(PhysicsKind::HeatTransfer).is_ok());

    let par_warn = validate_additional_elmer_keywords_with_options(
        "Optimize Bandwidth = Logical True\n",
        crate::model::ElmerLinearSolver::Iterative,
        2,
        false,
    );
    assert!(par_warn.is_ok());
    assert!(
        par_warn.warnings.iter().any(|w| w.contains("Optimize Bandwidth")),
        "expected Optimize Bandwidth collision warning in parallel iterative mode, got: {:?}",
        par_warn.warnings
    );

    let serial_ok = validate_additional_elmer_keywords_with_options(
        "Optimize Bandwidth = Logical True\n",
        crate::model::ElmerLinearSolver::Iterative,
        1,
        false,
    );
    assert!(serial_ok.warnings.is_empty());
}

#[test]
fn clear_stale_vtu_only_removes_generated_elmer_files() {
    let dir = std::env::temp_dir().join(format!(
        "physiccraft_clear_stale_vtu_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let should_remove = [
        "case.vtu",
        "case0001.vtu",
        "case_t0002.vtu",
        "case.pvtu",
        "case0001.pvtu",
        "case_t0002.pvtu",
        "case_2np1_t0001.vtu",
        "case_4np3_0002.vtu",
        "case_2np2.vtu",
    ];
    let should_keep = [
        "case_reference.pvtu",
        "case_backup_t0001.pvtu",
        "case_notes.vtu",
        "case_user_2np1_extra.vtu",
        "case_1结果.vtu",
        "case_2np1结果.vtu",
        "other_t0001.pvtu",
    ];
    for f in should_remove.iter().chain(should_keep.iter()) {
        std::fs::write(dir.join(f), b"dummy").unwrap();
    }

    clear_stale_vtu(&dir, "case");

    for f in should_remove {
        assert!(!dir.join(f).exists(), "expected {f} to be removed");
    }
    for f in should_keep {
        assert!(dir.join(f).exists(), "expected {f} to be preserved");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn elmer_pvtu_reader_handles_omitted_empty_partition_and_nested_np_dir() {
    let base = std::env::temp_dir().join(format!(
        "physiccraft_pvtu_empty_part_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let part_dir = base.join("mesh").join("partitioning.4");
    let nested_dir = base.join("run_9np8");
    std::fs::create_dir_all(&part_dir).unwrap();
    std::fs::create_dir_all(&nested_dir).unwrap();

    // 4-part partitioning where partition 3 is empty and omitted from PVTU.
    std::fs::write(part_dir.join("part.1.nodes"), "1 -1 0 0 0\n2 -1 1 0 0\n").unwrap();
    std::fs::write(part_dir.join("part.2.nodes"), "3 -1 0 1 0\n").unwrap();
    std::fs::write(part_dir.join("part.4.nodes"), "4 -1 1 1 0\n").unwrap();

    let mk_vtu = |vals: &[f64]| -> String {
        let s: String = vals.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(" ");
        format!(
            r#"<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece NumberOfPoints="{}"><PointData><DataArray type="Float64" Name="temperature" format="ascii">{s}</DataArray></PointData></Piece></UnstructuredGrid></VTKFile>"#,
            vals.len()
        )
    };
    std::fs::write(nested_dir.join("case_4np1_t0001.vtu"), mk_vtu(&[10.0, 20.0])).unwrap();
    std::fs::write(nested_dir.join("case_4np2_t0001.vtu"), mk_vtu(&[30.0])).unwrap();
    std::fs::write(nested_dir.join("case_4np4_t0001.vtu"), mk_vtu(&[40.0])).unwrap();

    let pvtu_path = base.join("case_t0001.pvtu");
    std::fs::write(
        &pvtu_path,
        r#"<VTKFile type="PUnstructuredGrid"><PUnstructuredGrid>
  <Piece Source="run_9np8/case_4np1_t0001.vtu"/>
  <Piece Source="run_9np8/case_4np2_t0001.vtu"/>
  <Piece Source="run_9np8/case_4np4_t0001.vtu"/>
</PUnstructuredGrid></VTKFile>"#,
    )
    .unwrap();

    let res = load_elmer_vtu_result_with_vtu_nodes(
        &pvtu_path,
        "temperature",
        4,
        4,
        ResolvedElmerPhysics::HeatTransfer,
        PhysicsKind::HeatTransfer,
    )
    .expect("PVTU with omitted empty partition and nested *np* dir should load");
    assert_eq!(res.values, vec![10.0, 20.0, 30.0, 40.0]);

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn elmer_mpi_degradation_reports_both_umfpack_and_missing_components() {
    let missing_tools = ElmerMpiTools {
        elmer_grid: None,
        mpi_launcher: Some("/usr/bin/mpirun".to_owned()),
        elmer_solver_mpi: None,
    };
    let (procs, reason) = resolve_elmer_mpi_plan(
        4,
        crate::model::ElmerLinearSolver::Umfpack,
        &missing_tools,
    );
    assert_eq!(procs, 1);
    let msg = reason.expect("expected combined degradation reason");
    assert!(msg.contains("UMFPACK"), "missing UMFPACK reason: {msg}");
    assert!(msg.contains("ElmerGrid"), "missing ElmerGrid reason: {msg}");
    assert!(msg.contains("ElmerSolver_mpi"), "missing ElmerSolver_mpi reason: {msg}");
}

#[cfg(unix)]
#[test]
fn elmer_mpi_discovery_rejects_non_executable_files_and_checks_canonical_parent() {
    use std::os::unix::fs::{symlink, PermissionsExt};

    let base = std::env::temp_dir().join(format!(
        "physiccraft_mpi_exec_perm_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let real_bin = base.join("real_bin");
    let link_bin = base.join("link_bin");
    std::fs::create_dir_all(&real_bin).unwrap();
    std::fs::create_dir_all(&link_bin).unwrap();

    // Non-executable files in link_bin must be skipped.
    let non_exec_mpirun = link_bin.join("mpirun");
    std::fs::write(&non_exec_mpirun, "#!/bin/sh\nexit 0\n").unwrap();
    let mut ro = std::fs::metadata(&non_exec_mpirun).unwrap().permissions();
    ro.set_mode(0o644);
    std::fs::set_permissions(&non_exec_mpirun, ro).unwrap();
    assert!(!is_executable_file(&non_exec_mpirun));

    // Executable ElmerSolver + mpirun in real_bin, symlinked into link_bin.
    let real_solver = real_bin.join("ElmerSolver");
    let real_mpirun = real_bin.join("mpirun");
    for p in [&real_solver, &real_mpirun] {
        std::fs::write(p, "#!/bin/sh\nexit 0\n").unwrap();
        let mut perm = std::fs::metadata(p).unwrap().permissions();
        perm.set_mode(0o755);
        std::fs::set_permissions(p, perm).unwrap();
    }
    let linked_solver = link_bin.join("ElmerSolver");
    symlink(&real_solver, &linked_solver).unwrap();

    let found = find_mpi_launcher_binary(Some(linked_solver.to_str().unwrap()))
        .expect("should find executable mpirun in canonical parent dir");
    assert_eq!(
        std::fs::canonicalize(&found).unwrap(),
        std::fs::canonicalize(&real_mpirun).unwrap()
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[test]
fn wait_child_cancellable_kills_wrapper_process_tree_without_hanging() {
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    let cancel = Arc::new(AtomicBool::new(false));
    let args = vec![
        "-c".to_owned(),
        "sleep 30 & echo READY; wait".to_owned(),
    ];
    let (child, stdout, stderr) =
        spawn_piped_command_with_envs("/bin/sh", &args, None, &[], "test-wrapper").unwrap();

    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let out_h = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if line.trim() == "READY" {
                let _ = ready_tx.send(());
            }
        }
    });
    let err_h = std::thread::spawn(move || {
        for _ in BufReader::new(stderr).lines().map_while(Result::ok) {}
    });

    ready_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("wrapper script should signal READY");
    cancel.store(true, std::sync::atomic::Ordering::Relaxed);

    let t0 = Instant::now();
    let outcome = wait_child_cancellable(child, &cancel, out_h, err_h);
    assert!(matches!(outcome, ChildOutcome::Cancelled));
    assert!(
        t0.elapsed() < Duration::from_secs(3),
        "process-tree cancel hung waiting on descendant pipe holders: {:?}",
        t0.elapsed()
    );
}

#[test]
fn elmer_export_expands_named_selection_bcs_for_overridden_physics_mode() {
    use crate::model::{CurrentBc, HeatBc, NamedSelection, SelectionRule};
    let (mut project, params, mesh) = demo_case();
    // Project itself is set to ElectricCurrents, while Elmer export overrides to JouleHeating.
    project.physics.kind = PhysicsKind::ElectricCurrents;
    project.named_selections = vec![NamedSelection {
        id: "ns_top_bot".into(),
        name: "TopAndBottom".into(),
        dim: crate::topology::EntityDim::Face,
        rule: SelectionRule::ExplicitEntities {
            entities: [1u32, 2u32]
                .into_iter()
                .filter_map(|id| {
                    mesh.topology.entity(crate::topology::EntityDim::Face, id).map(|e| {
                        crate::topology::EntityRef {
                            entity_id: Some(e.id),
                            signature: e.signature.clone(),
                        }
                    })
                })
                .collect(),
        },
        resolved_ids: Vec::new(),
        status: crate::topology::RebindStatus::Unresolved,
        status_message: None,
    }];
    project.physics.current.boundaries = vec![
        CurrentBc {
            id: 1,
            boundary: 1,
            kind: CurrentBcKind::Ground,
            value: "0".into(),
            selection: None,
            named_selection_id: None,
        },
        CurrentBc {
            id: 2,
            boundary: 2,
            kind: CurrentBcKind::Potential,
            value: "5.0".into(),
            selection: None,
            named_selection_id: None,
        },
    ];
    // Heat BC bound to multi-face NamedSelection (stored numeric boundary=99 should be ignored).
    project.physics.heat.boundaries = vec![HeatBc {
        id: 10,
        boundary: 99,
        kind: HeatBcKind::Temperature,
        value: "350.0".into(),
        h: "25".into(),
        t_inf: "293.15".into(),
        selection: None,
        named_selection_id: Some("ns_top_bot".into()),
    }];
    let opts = ElmerExportOptions {
        mode: ElmerPhysicsMode::JouleHeating,
        time: ElmerTimeMode::SteadyState,
        ..Default::default()
    };
    let deck = build_sif_text_with_options(&project, &params, &mesh, &opts)
        .expect("SIF export must expand heat NamedSelection under JouleHeating override");
    assert!(
        !deck.contains("Target Boundaries(1) = 99"),
        "stale stored boundary 99 must be replaced by expanded NamedSelection faces"
    );
    for bid in [1, 2] {
        let target = format!("Target Boundaries(1) = {bid}\n");
        let block = deck
            .split_once(&target)
            .and_then(|(_, rest)| rest.split_once("\nEnd"))
            .map(|(clauses, _)| clauses)
            .unwrap_or_else(|| panic!("missing boundary block for face {bid}"));
        assert!(
            block.contains("Temperature = Real 350.000000000"),
            "expanded NamedSelection must apply Temperature BC to face {bid}"
        );
    }
}
