use super::*;
use crate::fem::solve_case;
use crate::geometry::resolve_features;
use crate::mesh::generate_mesh;
use crate::model::{MeshPreset, Project};
use std::sync::atomic::AtomicBool;

#[test]
fn colormap_stops_match_comsol_tables() {
    let close = |a: [f32; 3], b: [f32; 3]| {
        (0..3).all(|k| (a[k] - b[k]).abs() < 1e-5)
    };
    // data/colortables/Viridis.txt first and last rows.
    assert!(close(colormap_rgb(ColormapKind::Viridis, 0.0), [0.26700, 0.00487, 0.32942]));
    assert!(close(colormap_rgb(ColormapKind::Viridis, 1.0), [0.99325, 0.90616, 0.14394]));
    // data/colortables/Rainbow.txt weighted stops (first, middle, terminal).
    assert!(close(colormap_rgb(ColormapKind::Rainbow, 0.0), [0.10010, 0.09980, 0.50040]));
    assert!(close(colormap_rgb(ColormapKind::Rainbow, 0.5), [0.51981, 1.00000, 0.50000]));
    assert!(close(colormap_rgb(ColormapKind::Rainbow, 1.0), [0.46040, 0.00000, 0.00000]));
    for kind in ColormapKind::ALL {
        for i in 0..=32 {
            let c = colormap_rgb(kind, i as f32 / 32.0);
            assert!(c.iter().all(|v| (0.0..=1.0).contains(v)), "{kind:?} {c:?}");
        }
    }
}

#[test]
fn slice_and_probe_work_on_demo() {
    let mut project = Project::demo();
    project.mesh.preset = MeshPreset::Coarser;
    let params = project.param_map();
    let features = resolve_features(&project, &params).unwrap();
    let mesh = generate_mesh(&project, &params).unwrap();
    let cancel = AtomicBool::new(false);
    let (res, _, _) = solve_case(&project, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
    let slice = build_slice_tris(&mesh, &res.values, ClipAxis::X, 0.0);
    assert!(!slice.is_empty());
    assert!(slice.iter().all(|t| t.boundary_id == 0));
    let probes = evaluate_probes(&project.results.probes, &params, Some(&mesh), Some(&res.values));
    assert_eq!(probes.len(), 1);
    assert!(probes[0].value.is_some(), "{:?}", probes[0]);
    let cut = compute_cut_line(&project.results.cut_line, &params, Some(&mesh), Some(&res.values));
    assert!(cut.points.len() > 20, "{:?}", cut.message);
    assert!(cut.max.unwrap() > 293.15);

    // Exports: CSV, cut-line CSV and legacy VTK.
    let dir = std::env::temp_dir().join("comsolui_export_test");
    std::fs::create_dir_all(&dir).unwrap();
    let csv = dir.join("field.csv");
    let cut_csv = dir.join("cutline.csv");
    let vtk = dir.join("result.vtk");
    export_field_csv(&csv, &mesh, &res).unwrap();
    export_cutline_csv(&cut_csv, &cut, "K").unwrap();
    export_vtk(&vtk, &mesh, &res).unwrap();
    let csv_text = std::fs::read_to_string(&csv).unwrap();
    assert!(csv_text.contains("x,y,z,T_K"));
    assert_eq!(csv_text.lines().filter(|l| !l.starts_with('#')).count(), mesh.nodes.len() + 1);
    let cut_text = std::fs::read_to_string(&cut_csv).unwrap();
    assert!(cut_text.contains("arc_length_m,value_K"));
    let vtk_text = std::fs::read_to_string(&vtk).unwrap();
    assert!(vtk_text.contains("DATASET UNSTRUCTURED_GRID"));
    assert!(vtk_text.contains(&format!("POINTS {} double", mesh.nodes.len())));
    assert!(vtk_text.contains(&format!("CELLS {} {}", mesh.tets.len(), mesh.tets.len() * 5)));
    assert!(vtk_text.contains("SCALARS T double 1"));
}

#[test]
fn dataset_and_plot_group_decoupling_works() {
    use crate::fem::CaseSolution;
    use crate::model::{DatasetDef, DatasetKind, PlotGroupDef, PlotGroupKind};

    let mut project = Project::demo();
    project.mesh.preset = MeshPreset::Coarser;
    project.results.ensure_defaults();
    let params = project.param_map();
    let features = resolve_features(&project, &params).unwrap();
    let mesh = generate_mesh(&project, &params).unwrap();
    let cancel = AtomicBool::new(false);
    let (res, stats, conv) =
        solve_case(&project, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
    let case = Arc::new(CaseSolution {
        mesh: mesh.clone(),
        features: Arc::new(features),
        result: res,
        stats,
        convergence: conv,
        param_value: None,
        param_values: Vec::new(),
        physics: project.physics.kind,
        case_label: "稳态".into(),
        step_index: None,
        step_label: None,
    });
    let cases = vec![case];
    let source = DatasetSource {
        cases: &cases,
        fallback_mesh: Some(mesh.as_ref()),
        sweep_parameter: None,
        axisym_revolve: None,
        custom_field: None,
        plot_quantity_ctx: None,
    };

    // Add an independent Y-axis cut plane dataset and bind a new slice plot group to it.
    project.results.datasets.push(DatasetDef {
        id: "cpl2".into(),
        name: "Y 截面".into(),
        kind: DatasetKind::CutPlane {
            source: "dset1".into(),
            axis: ClipAxis::Y,
            offset: 0.25, mode: crate::model::CutPlaneMode::Orthogonal, arbitrary: crate::model::ArbitraryPlaneDef::default(),
        },
    });
    project.results.plot_groups.push(PlotGroupDef {
        id: "pg5".into(),
        name: "自定义 Y 剖切图".into(),
        dataset_id: "cpl2".into(),
        kind: PlotGroupKind::Slice3D {
            colormap: ColormapKind::Rainbow,
            colorbar: true,
        },
    });

    let pg1 = evaluate_plot_group("pg1", &project.results, &source, &params).unwrap();
    assert_eq!(pg1.mode, DisplayMode::SurfaceContour);
    assert!(matches!(pg1.dataset, ResolvedDataset::Volume { .. }));

    let pg5 = evaluate_plot_group("pg5", &project.results, &source, &params).unwrap();
    assert_eq!(pg5.mode, DisplayMode::SliceContour);
    assert_eq!(pg5.colormap, ColormapKind::Rainbow);
    match &pg5.dataset {
        ResolvedDataset::Slice { axis, tris, .. } => {
            assert_eq!(*axis, ClipAxis::Y);
            assert!(!tris.is_empty());
        }
        other => panic!("expected Slice dataset, got {other:?}"),
    }

    // Cycle detection on dataset sources.
    let cyclic = vec![
        DatasetDef {
            id: "a".into(),
            name: "A".into(),
            kind: DatasetKind::CutPlane { source: "b".into(), axis: ClipAxis::X, offset: 0.0 , mode: crate::model::CutPlaneMode::Orthogonal, arbitrary: crate::model::ArbitraryPlaneDef::default()},
        },
        DatasetDef {
            id: "b".into(),
            name: "B".into(),
            kind: DatasetKind::CutPlane { source: "a".into(), axis: ClipAxis::Y, offset: 0.0 , mode: crate::model::CutPlaneMode::Orthogonal, arbitrary: crate::model::ArbitraryPlaneDef::default()},
        },
    ];
    assert!(evaluate_dataset("a", &cyclic, &source, &params).is_err());
    assert!(evaluate_dataset("missing", &project.results.datasets, &source, &params).is_err());

    // Cycle error must not be swallowed when no solution cases exist.
    let empty_source = DatasetSource {
        cases: &[],
        fallback_mesh: Some(mesh.as_ref()),
        sweep_parameter: None,
        axisym_revolve: None,
        custom_field: None,
        plot_quantity_ctx: None,
    };
    let cyclic_line = vec![
        DatasetDef {
            id: "cln_bad".into(),
            name: "Bad Line".into(),
            kind: DatasetKind::CutLine3D {
                source: "cpl_bad".into(),
                cut_line: project.results.cut_line.clone(),
            },
        },
        DatasetDef {
            id: "cpl_bad".into(),
            name: "Bad Plane".into(),
            kind: DatasetKind::CutPlane {
                source: "cln_bad".into(),
                axis: ClipAxis::Z,
                offset: 0.0, mode: crate::model::CutPlaneMode::Orthogonal, arbitrary: crate::model::ArbitraryPlaneDef::default(),
            },
        },
    ];
    assert!(evaluate_dataset("cln_bad", &cyclic_line, &empty_source, &params).is_err());

    // Out-of-range solution case must error instead of silently clamping.
    let oob_ds = vec![DatasetDef {
        id: "dset_oob".into(),
        name: "OOB".into(),
        kind: DatasetKind::Solution { case_index: 5 },
    }];
    assert!(evaluate_dataset("dset_oob", &oob_ds, &source, &params).is_err());

    // Incompatible plot group -> dataset binding must error.
    project.results.plot_groups.push(PlotGroupDef {
        id: "pg_bad".into(),
        name: "Bad Line".into(),
        dataset_id: "dset1".into(),
        kind: PlotGroupKind::LineGraph1D,
    });
    assert!(evaluate_plot_group("pg_bad", &project.results, &source, &params).is_err());
    assert_eq!(csv_escape("probe,1"), "\"probe,1\"");
}

#[test]
fn derived_values_volume_surface_flux_and_csv_match_analytical() {
    use crate::fem::CaseSolution;
    use crate::model::{
        CurrentBc, CurrentBcKind, DerivedValueDef, DerivedValueKind, GeometryFeature,
        GeometryKind, PhysicsKind,
    };

    // 1. Electric Currents: 0.1 x 0.04 x 0.04 m copper block (sigma = 5.96e7 S/m)
    // V(0) = 0, V(0.1) = 10 V -> V(x) = 100*x, E_x = -100 V/m, J_x = -5.96e9 A/m^2.
    // Cross-section A = 0.04 * 0.04 = 1.6e-3 m^2, Volume = 1.6e-4 m^3.
    // Total current exiting x = 0 (-X face, bid 1, outward n = -x) = +J_x * (-1) * A = +9.536e6 A.
    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::ElectricCurrents;
    p.mesh.preset = MeshPreset::Coarser;
    p.geometry = vec![GeometryFeature {
        name: "铜块".into(),
        material: 0,
        kind: GeometryKind::Box {
            width: "0.1".into(),
            depth: "0.04".into(),
            height: "0.04".into(),
        },
        position: ["0.05".into(), "0.0".into(), "0.0".into()],
    }];
    p.physics.current.domain_sources.clear();
    p.physics.current.boundaries = vec![
        CurrentBc { id: 1, boundary: 1, selection: None, kind: CurrentBcKind::Ground, value: "0".into(), named_selection_id: None },
        CurrentBc { id: 2, boundary: 2, selection: None, kind: CurrentBcKind::Potential, value: "10".into(), named_selection_id: None },
    ];
    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let cancel = AtomicBool::new(false);
    let (res, stats, conv) =
        solve_case(&p, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
    let case = Arc::new(CaseSolution {
        mesh: mesh.clone(),
        features: Arc::new(features),
        result: res,
        stats,
        convergence: conv,
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::ElectricCurrents,
        case_label: "稳态".into(),
        step_index: None,
        step_label: None,
    });

    let defs = vec![
        DerivedValueDef {
            id: "dv1".into(),
            name: "体平均电势".into(),
            kind: DerivedValueKind::VolumeAverage,
            domain: Some(0),
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::default(),
        },
        DerivedValueDef {
            id: "dv2".into(),
            name: "体电势积分".into(),
            kind: DerivedValueKind::VolumeIntegral,
            domain: None,
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::default(),
        },
        DerivedValueDef {
            id: "dv3".into(),
            name: "右端面平均电势".into(),
            kind: DerivedValueKind::SurfaceAverage,
            domain: None,
            boundary: Some(2),
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::default(),
        },
        DerivedValueDef {
            id: "dv4".into(),
            name: "左端面流出电流".into(),
            kind: DerivedValueKind::SurfaceFluxIntegral,
            domain: None,
            boundary: Some(1),
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::default(),
        },
        DerivedValueDef {
            id: "dv5".into(),
            name: "中心点电势".into(),
            kind: DerivedValueKind::PointProbe,
            domain: None,
            boundary: None,
            point: ["0.05".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::default(),
        },
    ];

    let evals = evaluate_derived_values(&defs, &p, &params, &case);
    assert_eq!(evals.len(), 5);
    // Volume average of V(x) = 100*x on [0, 0.1] is 5.0 V.
    assert!((evals[0].value.unwrap() - 5.0).abs() < 1e-3, "vol avg = {:?}", evals[0]);
    assert!((evals[0].measure.unwrap() - 1.6e-4).abs() < 1e-7);
    // Volume integral = 5.0 * 1.6e-4 = 8.0e-4 V*m^3.
    assert!((evals[1].value.unwrap() - 8.0e-4).abs() < 1e-6, "vol int = {:?}", evals[1]);
    assert_eq!(evals[1].unit, "V·m³");
    // Surface average on x = 0.1 (bid 2) is 10.0 V.
    assert!((evals[2].value.unwrap() - 10.0).abs() < 1e-3, "surf avg = {:?}", evals[2]);
    assert!((evals[2].measure.unwrap() - 1.6e-3).abs() < 1e-6);
    // Outward current at x = 0 (bid 1): I = sigma * (10 / 0.1) * 1.6e-3 = 9.536e6 A.
    let exact_i = 5.96e7 * 100.0 * 1.6e-3;
    let rel_err = (evals[3].value.unwrap() - exact_i).abs() / exact_i;
    assert!(rel_err < 1e-3, "flux I = {:?}, exact = {exact_i}", evals[3]);
    assert_eq!(evals[3].unit, "A");
    // Point probe at x = 0.05 is 5.0 V.
    assert!((evals[4].value.unwrap() - 5.0).abs() < 1e-3, "probe = {:?}", evals[4]);

    // CSV export (single-case and multi-case sweep) via in-memory writer.
    let single_rows = evaluate_derived_values_sweep(&defs, &p, &params, &[case.clone()], None);
    let mut single_buf = Vec::new();
    write_derived_values_csv(&mut single_buf, &single_rows).unwrap();
    let single_text = String::from_utf8(single_buf).unwrap();
    assert!(single_text.contains("id,name,kind,scope,value,unit,measure"));
    assert!(single_text.contains("左端面流出电流"));

    let sweep_rows =
        evaluate_derived_values_sweep(&defs, &p, &params, &[case.clone(), case], Some("V0"));
    let mut sweep_buf = Vec::new();
    write_derived_values_csv(&mut sweep_buf, &sweep_rows).unwrap();
    let sweep_text = String::from_utf8(sweep_buf).unwrap();
    assert!(sweep_text.starts_with("case,param_value,"));
    assert_eq!(sweep_text.lines().count(), 3);
}

#[test]
fn derived_values_form_assembly_excludes_internal_contact_faces() {
    use crate::fem::CaseSolution;
    use crate::model::{
        CurrentBc, CurrentBcKind, DerivedValueDef, DerivedValueKind, GeometryFeature,
        GeometryFinalization, GeometryKind, PhysicsKind,
    };

    // Two touching 0.05 x 0.04 x 0.04 m blocks forming a 0.1 x 0.04 x 0.04 m bar.
    // True exterior area = 2*(0.04*0.04) + 4*(0.1*0.04) = 0.0032 + 0.016 = 0.0192 m^2.
    // If internal contact faces were included, area would be 0.0192 + 2*(0.0016) = 0.0224 m^2.
    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::ElectricCurrents;
    p.mesh.preset = MeshPreset::Coarser;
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
            position: ["0.025".into(), "0.0".into(), "0.0".into()],
        },
        GeometryFeature {
            name: "右块".into(),
            material: 0,
            kind: GeometryKind::Box {
                width: "0.05".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.075".into(), "0.0".into(), "0.0".into()],
        },
    ];
    p.physics.current.domain_sources.clear();
    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    p.sync_identity_pairs(mesh.identity_pairs.clone());
    assert!(!p.active_identity_pairs(&mesh.identity_pairs).is_empty());

    let left_bid = mesh
        .boundaries
        .iter()
        .find(|b| b.domain == 0 && b.name.contains("-X"))
        .unwrap()
        .id;
    let right_bid = mesh
        .boundaries
        .iter()
        .find(|b| b.domain == 1 && b.name.contains("+X"))
        .unwrap()
        .id;
    p.physics.current.boundaries = vec![
        CurrentBc { id: 1, boundary: left_bid, selection: None, kind: CurrentBcKind::Ground, value: "0".into(), named_selection_id: None },
        CurrentBc { id: 2, boundary: right_bid, selection: None, kind: CurrentBcKind::Potential, value: "10".into(), named_selection_id: None },
    ];
    let cancel = AtomicBool::new(false);
    let (res, stats, conv) =
        solve_case(&p, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
    let case = Arc::new(CaseSolution {
        mesh: mesh.clone(),
        features: Arc::new(features),
        result: res,
        stats,
        convergence: conv,
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::ElectricCurrents,
        case_label: "稳态".into(),
        step_index: None,
        step_label: None,
    });

    let defs = vec![DerivedValueDef {
        id: "dv_ext".into(),
        name: "外表面平均电势".into(),
        kind: DerivedValueKind::SurfaceAverage,
        domain: None,
        boundary: None,
        point: ["0".into(), "0".into(), "0".into()],
        expression: None,
        custom_unit: String::new(),
        filter_enabled: false,
        filter_expr: String::default(),
    }];
    let evals = evaluate_derived_values(&defs, &p, &params, &case);
    let area = evals[0].measure.unwrap();
    assert!(
        (area - 0.0192).abs() < 1e-5,
        "expected exterior area ~0.0192 m^2 (excluding internal contact seam), got {area}"
    );

    // Partial contact: small 0.02 x 0.02 x 0.02 m block touching part of a 0.05 x 0.04 x 0.04 m block.
    // Total surface area of big block = 2*(0.05*0.04 + 0.05*0.04 + 0.04*0.04) = 0.0112 m^2.
    // Total surface area of small block = 6*(0.02*0.02) = 0.0024 m^2.
    // Contact area = 0.02*0.02 = 0.0004 m^2 (removed from BOTH sides -> 2*0.0004 = 0.0008 m^2).
    // True exterior area = 0.0112 + 0.0024 - 0.0008 = 0.0128 m^2.
    let mut p2 = Project::demo();
    p2.physics.kind = PhysicsKind::ElectricCurrents;
    p2.mesh.preset = MeshPreset::Coarser;
    p2.geometry_finalization = GeometryFinalization::FormAssembly;
    p2.geometry = vec![
        GeometryFeature {
            name: "大块".into(),
            material: 0,
            kind: GeometryKind::Box {
                width: "0.05".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.025".into(), "0.0".into(), "0.0".into()],
        },
        GeometryFeature {
            name: "小块".into(),
            material: 0,
            kind: GeometryKind::Box {
                width: "0.02".into(),
                depth: "0.02".into(),
                height: "0.02".into(),
            },
            position: ["0.06".into(), "0.0".into(), "0.0".into()],
        },
    ];
    p2.physics.current.domain_sources.clear();
    let params2 = p2.param_map();
    let features2 = resolve_features(&p2, &params2).unwrap();
    let mesh2 = generate_mesh(&p2, &params2).unwrap();
    p2.sync_identity_pairs(mesh2.identity_pairs.clone());
    let left_bid2 = mesh2
        .boundaries
        .iter()
        .find(|b| b.domain == 0 && b.name.contains("-X"))
        .unwrap()
        .id;
    let right_bid2 = mesh2
        .boundaries
        .iter()
        .find(|b| b.domain == 1 && b.name.contains("+X"))
        .unwrap()
        .id;
    p2.physics.current.boundaries = vec![
        CurrentBc { id: 1, boundary: left_bid2, selection: None, kind: CurrentBcKind::Ground, value: "0".into(), named_selection_id: None },
        CurrentBc { id: 2, boundary: right_bid2, selection: None, kind: CurrentBcKind::Potential, value: "10".into(), named_selection_id: None },
    ];
    let (res2, stats2, conv2) =
        solve_case(&p2, &params2, &mesh2, &features2, &cancel, &mut |_, _, _| {}).unwrap();
    let case2 = Arc::new(CaseSolution {
        mesh: mesh2.clone(),
        features: Arc::new(features2),
        result: res2,
        stats: stats2,
        convergence: conv2,
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::ElectricCurrents,
        case_label: "稳态".into(),
        step_index: None,
        step_label: None,
    });
    let evals2 = evaluate_derived_values(&defs, &p2, &params2, &case2);
    let area2 = evals2[0].measure.unwrap();
    assert!(
        (area2 - 0.0128).abs() < 1e-4,
        "expected partial-contact exterior area ~0.0128 m^2, got {area2}"
    );

    // Verify covered triangle vertex is excluded from exposed SurfaceMax/SurfaceMin.
    let tri = [
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(1.0, 0.0, 0.0),
        DVec3::new(0.0, 1.0, 0.0),
    ];
    // Contact covers the corner around (0,0) with u=10 up to x+y <= 0.5; max on exposed part is 5.0.
    let contact = vec![
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(0.5, 0.0, 0.0),
        DVec3::new(0.0, 0.5, 0.0),
    ];
    let (exp_a, _exp_i, exp_min, exp_max) =
        exposed_triangle_contribution(tri, [10.0, 0.0, 0.0], 0.5, &[contact], 1e-9, None)
            .unwrap()
            .unwrap();
    assert!((exp_a - 0.375).abs() < 1e-9, "exp_a={exp_a}");
    assert!((exp_min - 0.0).abs() < 1e-9, "exp_min={exp_min}");
    assert!((exp_max - 5.0).abs() < 1e-9, "exp_max={exp_max}");
}

#[test]
fn derived_nodal_flux_and_vector_arrows_match_analytical() {
    use crate::fem::CaseSolution;
    use crate::model::{
        CurrentBc, CurrentBcKind, GeometryFeature, GeometryKind, HeatBc, HeatBcKind,
        PhysicsKind, PlotQuantity,
    };

    // 0.1 x 0.04 x 0.04 m copper block, JouleHeating:
    // V(0) = 0, V(0.1) = 1.0 V -> |∇V| = 10 V/m.
    // T(0) = 300 K, T(0.1) = 400 K -> linear T gradient + small Joule heating.
    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::JouleHeating;
    p.mesh.preset = MeshPreset::Coarser;
    p.geometry = vec![GeometryFeature {
        name: "铜块".into(),
        material: 0,
        kind: GeometryKind::Box {
            width: "0.1".into(),
            depth: "0.04".into(),
            height: "0.04".into(),
        },
        position: ["0.05".into(), "0.0".into(), "0.0".into()],
    }];
    p.physics.heat.domain_sources.clear();
    p.physics.current.domain_sources.clear();
    p.physics.current.boundaries = vec![
        CurrentBc { id: 1, boundary: 1, selection: None, kind: CurrentBcKind::Ground, value: "0".into(), named_selection_id: None },
        CurrentBc { id: 2, boundary: 2, selection: None, kind: CurrentBcKind::Potential, value: "0.001".into(), named_selection_id: None },
    ];
    p.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: 1, selection: None, kind: HeatBcKind::Temperature, value: "300".into(), h: "10".into(), t_inf: "293.15".into(), named_selection_id: None },
        HeatBc { id: 2, boundary: 2, selection: None, kind: HeatBcKind::Temperature, value: "400".into(), h: "10".into(), t_inf: "293.15".into(), named_selection_id: None },
    ];
    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let cancel = AtomicBool::new(false);
    let (res, stats, conv) =
        solve_case(&p, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
    let case = CaseSolution {
        mesh: mesh.clone(),
        features: Arc::new(features),
        result: res,
        stats,
        convergence: conv,
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::JouleHeating,
        case_label: "稳态".into(),
        step_index: None,
        step_label: None,
    };

    let (v_vals, v_lbl, v_unit) =
        compute_plot_nodal_values(&case, &p, &params, PlotQuantity::ElectricPotential).unwrap();
    assert_eq!(v_vals.len(), mesh.nodes.len());
    assert_eq!(v_unit, "V");
    assert!(v_lbl.contains("电势"));
    assert!((v_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max) - 0.001).abs() < 1e-5);

    let (g_vals, _, g_unit) =
        compute_plot_nodal_values(&case, &p, &params, PlotQuantity::GradientMagnitude).unwrap();
    assert_eq!(g_unit, "K/m");
    let avg_g = g_vals.iter().sum::<f64>() / g_vals.len() as f64;
    assert!((avg_g - 1000.0).abs() / 1000.0 < 0.05, "avg |∇T| = {avg_g}");

    let (f_vals, _, f_unit) =
        compute_plot_nodal_values(&case, &p, &params, PlotQuantity::FluxMagnitude).unwrap();
    assert_eq!(f_unit, "W/m²");
    let avg_f = f_vals.iter().sum::<f64>() / f_vals.len() as f64;
    // Copper k = 400 W/(m*K), |q| ~ 400 * 1000 = 4.0e5 W/m^2.
    assert!((avg_f - 4.0e5).abs() / 4.0e5 < 0.05, "avg |q| = {avg_f}");

    let arrows = build_vector_arrows(&case, &p, &params, 1.0, 200).unwrap();
    assert!(!arrows.is_empty());
    assert_eq!(arrows.len() % 3, 0);
    // Heat flows from x=0.1 (400K) to x=0 (300K), so shaft dx < 0.
    let shaft = arrows[0];
    assert!(shaft.1[0] < shaft.0[0], "expected -X heat flux arrow, got {shaft:?}");
}

#[test]
fn deformed_mesh_solid_quantities_and_surface_traction_work() {
    use crate::fem::CaseSolution;
    use crate::model::{
        DerivedValueDef, DerivedValueKind, GeometryFeature, GeometryKind, PhysicsKind,
        PlotQuantity, SolidBc, SolidBcKind,
    };

    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::SolidMechanics;
    p.mesh.preset = MeshPreset::Coarser;
    p.geometry = vec![GeometryFeature {
        name: "悬臂梁".into(),
        material: 6,
        kind: GeometryKind::Box { width: "0.10".into(), depth: "0.02".into(), height: "0.02".into() },
        position: ["0.05".into(), "0.0".into(), "0.0".into()],
    }];
    p.physics.solid.domain_sources.clear();
    let params = p.param_map();
    let features = resolve_features(&p, &params).unwrap();
    let mesh = generate_mesh(&p, &params).unwrap();
    let bid = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
    p.physics.solid.boundaries = vec![
        SolidBc { id: 1, boundary: bid("-X"), selection: None, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true; 3], named_selection_id: None },
        SolidBc { id: 2, boundary: bid("-Y"), selection: None, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true; 3], named_selection_id: None },
        SolidBc { id: 3, boundary: bid("-Z"), selection: None, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true; 3], named_selection_id: None },
        SolidBc { id: 4, boundary: bid("+X"), selection: None, kind: SolidBcKind::BoundaryLoad, values: ["1e8".into(), "0".into(), "0".into()], mask: [true; 3], named_selection_id: None },
    ];
    let cancel = AtomicBool::new(false);
    let (res, stats, conv) =
        solve_case(&p, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
    let disp = res.displacement.as_ref().unwrap().clone();
    let scale = compute_auto_deform_scale(&mesh, &disp);
    assert!(scale > 1.0 && scale.is_finite());
    assert_eq!(resolve_deform_scale(&mesh, &disp, 0.0), scale);
    assert_eq!(resolve_deform_scale(&mesh, &disp, 25.0), 25.0);

    let orig_tris = mesh.surface_tris(&features, Some(&res.values));
    let def_tris = build_deformed_surface_tris(&mesh, &features, &res.values, &disp, scale);
    assert_eq!(orig_tris.len(), def_tris.len());
    let max_shift = orig_tris
        .iter()
        .zip(def_tris.iter())
        .flat_map(|(a, b)| (0..3).map(move |k| (a.p[k], b.p[k])))
        .map(|(va, vb)| ((vb[0] - va[0]).powi(2) + (vb[1] - va[1]).powi(2) + (vb[2] - va[2]).powi(2)).sqrt())
        .fold(0.0_f32, f32::max);
    assert!(max_shift > 1e-4);
    assert_eq!(build_deformed_wire_segments(&mesh, &disp, scale).len(), mesh.edges.len());

    let case = CaseSolution {
        mesh: mesh.clone(),
        features: Arc::new(features),
        result: res,
        stats,
        convergence: conv,
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::SolidMechanics,
        case_label: "稳态".into(),
        step_index: None,
        step_label: None,
    };
    let (vm_vals, vm_lbl, vm_unit) =
        compute_plot_nodal_values(&case, &p, &params, PlotQuantity::VonMisesStress).unwrap();
    assert_eq!(vm_vals.len(), mesh.nodes.len());
    assert_eq!(vm_unit, "Pa");
    assert!(vm_lbl.contains("Mises"));

    let (ux_vals, _, ux_unit) =
        compute_plot_nodal_values(&case, &p, &params, PlotQuantity::DisplacementX).unwrap();
    assert_eq!(ux_unit, "m");
    assert!(ux_vals.iter().copied().fold(0.0_f64, f64::max) > 1e-5);

    let dv = vec![DerivedValueDef {
        id: "fn".into(),
        name: "右端面法向拉力".into(),
        kind: DerivedValueKind::SurfaceFluxIntegral,
        domain: None,
        boundary: Some(bid("+X")),
        point: ["0".into(), "0".into(), "0".into()],
        expression: None,
        custom_unit: String::new(),
        filter_enabled: false,
        filter_expr: String::default(),
    }];
    let evals = evaluate_derived_values(&dv, &p, &params, &case);
    let f_n = evals[0].value.unwrap();
    assert!((f_n - 4.0e4).abs() / 4.0e4 < 1e-2, "expected F_n ~ 40000 N, got {f_n}");

    let sl = build_streamline_segments(&case, &p, &params, ColormapKind::Rainbow, 12, 40).unwrap();
    assert!(!sl.is_empty());
    assert!(sl.iter().all(|(a, b, c)| {
        a.iter().all(|v| v.is_finite())
            && b.iter().all(|v| v.is_finite())
            && c.iter().all(|v| (0.0..=1.0).contains(v))
    }));
}

#[test]
fn isosurface_marching_tetrahedra_and_thin_plate_streamlines_work() {
    use crate::fem::CaseSolution;
    use crate::model::{GeometryFeature, GeometryKind, HeatBc, HeatBcKind, PhysicsKind};

    let mut p = Project::demo();
    p.mesh.preset = MeshPreset::Coarser;
    p.geometry = vec![GeometryFeature {
        name: "测试块".into(),
        material: 0,
        kind: GeometryKind::Box { width: "0.10".into(), depth: "0.04".into(), height: "0.04".into() },
        position: ["0.05".into(), "0.0".into(), "0.0".into()],
    }];
    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();
    let linear_x: Vec<f64> = mesh.nodes.iter().map(|pt| pt[0]).collect();

    let levels = compute_auto_iso_levels(&linear_x, 3);
    assert_eq!(levels.len(), 3);
    assert!(levels[0] > 0.0 && levels[0] < levels[1] && levels[1] < levels[2] && levels[2] < 0.10);

    let tris = build_isosurface_tris(&mesh, &linear_x, &[0.05], None);
    assert!(!tris.is_empty());
    let mut total_area = 0.0_f64;
    for t in &tris {
        for v in &t.p {
            assert!((v[0] as f64 - 0.05).abs() < 1e-5);
        }
        let a = DVec3::new(t.p[0][0] as f64, t.p[0][1] as f64, t.p[0][2] as f64);
        let b = DVec3::new(t.p[1][0] as f64, t.p[1][1] as f64, t.p[1][2] as f64);
        let c = DVec3::new(t.p[2][0] as f64, t.p[2][1] as f64, t.p[2][2] as f64);
        total_area += 0.5 * (b - a).cross(c - a).length();
    }
    assert!((total_area - 0.0016).abs() < 1e-5, "area={total_area}");

    let shift_disp = vec![[0.01_f64, 0.0, 0.0]; mesh.nodes.len()];
    let def_tris = build_isosurface_tris(&mesh, &linear_x, &[0.05], Some((&shift_disp, 2.0)));
    assert_eq!(def_tris.len(), tris.len());
    assert!(def_tris.iter().all(|t| t.p.iter().all(|v| (v[0] as f64 - 0.07).abs() < 1e-5)));

    let mut thin = Project::demo();
    thin.mesh.preset = MeshPreset::Coarser;
    thin.geometry = vec![GeometryFeature {
        name: "薄板".into(),
        material: 0,
        kind: GeometryKind::Box { width: "0.10".into(), depth: "0.10".into(), height: "0.002".into() },
        position: ["0.0".into(), "0.0".into(), "0.0".into()],
    }];
    thin.physics.heat.domain_sources.clear();
    let tparams = thin.param_map();
    let tfeatures = resolve_features(&thin, &tparams).unwrap();
    let tmesh = generate_mesh(&thin, &tparams).unwrap();
    let bz_lo = tmesh.boundaries.iter().find(|b| b.name.contains("-Z")).unwrap().id;
    let bz_hi = tmesh.boundaries.iter().find(|b| b.name.contains("+Z")).unwrap().id;
    thin.physics.heat.boundaries = vec![
        HeatBc { id: 1, boundary: bz_lo, selection: None, kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "300".into(), named_selection_id: None },
        HeatBc { id: 2, boundary: bz_hi, selection: None, kind: HeatBcKind::Temperature, value: "400".into(), h: "0".into(), t_inf: "300".into(), named_selection_id: None },
    ];
    let cancel = AtomicBool::new(false);
    let (tres, tstats, tconv) =
        solve_case(&thin, &tparams, &tmesh, &tfeatures, &cancel, &mut |_, _, _| {}).unwrap();
    let tcase = CaseSolution {
        mesh: tmesh,
        features: Arc::new(tfeatures),
        result: tres,
        stats: tstats,
        convergence: tconv,
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::HeatTransfer,
        case_label: "稳态".into(),
        step_index: None,
        step_label: None,
    };
    let thin_sl = build_streamline_segments(&tcase, &thin, &tparams, ColormapKind::Viridis, 12, 40).unwrap();
    assert!(!thin_sl.is_empty(), "expected non-empty streamlines in thin plate");
}

#[test]
fn exposed_triangle_axisymmetric_partial_contact_integrates_exact_radial_moments() {
    // Triangle in z=0 plane: (1,0,0), (3,0,0), (1,1,0), area = 1.0.
    // Contact partner covers r >= 2, leaving trapezoid (1,0)-(2,0)-(2,0.5)-(1,1) of area 0.75.
    // Exact ∫_exposed r dA = ∫_1^2 r * (3 - r)/2 dr = 13/12.
    // For linear field u(r) = r, exact ∫_exposed r * u dA = ∫_1^2 r^2 * (3 - r)/2 dr = 13/8.
    let tri = [
        DVec3::new(1.0, 0.0, 0.0),
        DVec3::new(3.0, 0.0, 0.0),
        DVec3::new(1.0, 1.0, 0.0),
    ];
    let covered = vec![
        DVec3::new(2.0, 0.0, 0.0),
        DVec3::new(3.0, 0.0, 0.0),
        DVec3::new(2.0, 0.5, 0.0),
    ];
    let (r_area, r_int, mn, mx) =
        exposed_triangle_contribution(tri, [1.0, 3.0, 1.0], 1.0, &[covered], 1e-9, Some(1.0))
            .unwrap()
            .expect("exposed portion must be non-empty");
    assert!((r_area - 13.0 / 12.0).abs() < 1e-10, "r_area={r_area}, exact={}", 13.0 / 12.0);
    assert!((r_int - 13.0 / 8.0).abs() < 1e-10, "r_int={r_int}, exact={}", 13.0 / 8.0);
    assert!((mn - 1.0).abs() < 1e-10 && (mx - 2.0).abs() < 1e-10);
}

#[test]
fn axisymmetric_revolved_3d_view_generates_cutaway_and_full_revolution_meshes() {
    use crate::mesh::generate_mesh;
    use crate::model::{GeometryFeature, GeometryKind, MeshPreset, PhysicsKind, Project, SolidFormulation};

    // Annular cylinder cross-section: r in [0.02, 0.05], z in [0.0, 0.08], thin slab in Y.
    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::HeatTransfer;
    p.physics.solid.formulation = SolidFormulation::Axisymmetric2D;
    p.mesh.preset = MeshPreset::Coarser;
    p.geometry = vec![GeometryFeature {
        name: "annulus".into(),
        kind: GeometryKind::Box {
            width: "0.03".into(),
            depth: "0.005".into(),
            height: "0.08".into(),
        },
        position: ["0.035".into(), "0".into(), "0.04".into()],
        material: 0,
    }];
    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();
    let feats = crate::geometry::resolve_features(&p, &params).unwrap();
    // Linear radial temperature field T(r) = 300 + 1000 * r
    let scalars: Vec<f64> = mesh.nodes.iter().map(|n| 300.0 + 1000.0 * n[0]).collect();

    // 1. 270° cutaway revolution (includes 2 cross-section caps + revolved perimeter)
    let (tris_270, bbox_270) = build_axisymmetric_revolved_tris(&mesh, &feats, &scalars, None, 270.0, 36);
    assert!(!tris_270.is_empty());
    assert!((bbox_270.max.x - 0.05).abs() < 1e-3, "max x={}", bbox_270.max.x);
    assert!((bbox_270.min.x - (-0.05)).abs() < 1e-3, "min x={}", bbox_270.min.x);
    assert!((bbox_270.max.y - 0.05).abs() < 1e-3, "max y={}", bbox_270.max.y);
    assert!((bbox_270.min.y - (-0.05)).abs() < 1e-3, "min y={}", bbox_270.min.y);
    assert!((bbox_270.min.z - 0.0).abs() < 1e-3);
    assert!((bbox_270.max.z - 0.08).abs() < 1e-3);
    // All scalars preserved in [320, 350]
    assert!(tris_270.iter().all(|t| t.scalar.iter().all(|&s| (319.0..=351.0).contains(&s))));

    // 2. 360° full revolution (no cutaway caps -> fewer triangles than 270° + caps when same segs,
    //    specifically no triangles with normal [0, -1, 0] on y=0 interior cap)
    let (tris_360, bbox_360) = build_axisymmetric_revolved_tris(&mesh, &feats, &scalars, None, 360.0, 36);
    assert!(!tris_360.is_empty());
    assert!((bbox_360.max.x - 0.05).abs() < 1e-3);
    assert!(tris_360.len() < tris_270.len(), "360° omits the 2 cutaway caps");

    // Perimeter triangles must carry real physical boundary IDs (never the virtual ±Y slab face IDs)
    let y_bids: std::collections::HashSet<u32> = mesh
        .boundaries
        .iter()
        .filter(|b| b.name.contains("-Y") || b.name.contains("+Y"))
        .map(|b| b.id)
        .collect();
    assert!(
        tris_360.iter().all(|t| t.boundary_id != 0 && !y_bids.contains(&t.boundary_id)),
        "revolved perimeter walls must carry physical boundary IDs instead of virtual ±Y IDs"
    );
    // Near-full angle (359.7°) snaps to closed 360° (TAU) with no cutaway caps
    let (tris_snap, _) = build_axisymmetric_revolved_tris(&mesh, &feats, &scalars, None, 359.7, 36);
    assert_eq!(tris_snap.len(), tris_360.len());

    // 3. Deformed radial expansion (+0.01 m radial shift) enlarges outer radius to 0.06 m
    let disp = vec![[0.01, 0.0, 0.0]; mesh.nodes.len()];
    let (_tris_def, bbox_def) = build_axisymmetric_revolved_tris(&mesh, &feats, &scalars, Some((&disp, 1.0)), 360.0, 36);
    assert!((bbox_def.max.x - 0.06).abs() < 1e-3, "deformed outer radius expected 0.06, got {}", bbox_def.max.x);
}

#[test]
fn axisymmetric_revolved_slice_tris_fill_clip_planes() {
    use crate::mesh::generate_mesh;
    use crate::model::{GeometryFeature, GeometryKind, MeshPreset, PhysicsKind, Project, SolidFormulation};

    // Annular cylinder cross-section: r in [0.02, 0.05], z in [0.0, 0.08], thin slab in Y.
    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::HeatTransfer;
    p.physics.solid.formulation = SolidFormulation::Axisymmetric2D;
    p.mesh.preset = MeshPreset::Coarser;
    p.geometry = vec![GeometryFeature {
        name: "annulus".into(),
        kind: GeometryKind::Box {
            width: "0.03".into(),
            depth: "0.005".into(),
            height: "0.08".into(),
        },
        position: ["0.035".into(), "0".into(), "0.04".into()],
        material: 0,
    }];

    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();
    let feats = crate::geometry::resolve_features(&p, &params).unwrap();
    // Linear field T(r, z) = 300 + 1000 * z so mid-plane z = 0.04 interpolates to ~340.
    let scalars: Vec<f64> = mesh.nodes.iter().map(|n| 300.0 + 1000.0 * n[2]).collect();

    let (_tris_360, bbox_360) =
        build_axisymmetric_revolved_tris(&mesh, &feats, &scalars, None, 360.0, 24);

    // 1. Z mid-plane (offset 0.0 -> z = 0.04) across 360° annulus
    let z_slice = build_axisymmetric_revolved_slice_tris(
        &mesh,
        &scalars,
        None,
        360.0,
        24,
        bbox_360,
        ClipAxis::Z,
        0.0,
    );
    assert!(!z_slice.is_empty(), "Z mid-plane must produce filled slice triangles");
    let mut total_area = 0.0f64;
    for tri in &z_slice {
        assert_eq!(tri.boundary_id, 0, "slice triangles must use boundary_id 0");
        let a = glam::DVec3::new(tri.p[0][0] as f64, tri.p[0][1] as f64, tri.p[0][2] as f64);
        let b = glam::DVec3::new(tri.p[1][0] as f64, tri.p[1][1] as f64, tri.p[1][2] as f64);
        let c = glam::DVec3::new(tri.p[2][0] as f64, tri.p[2][1] as f64, tri.p[2][2] as f64);
        total_area += 0.5 * (b - a).cross(c - a).length();
        for pt in &tri.p {
            assert!((pt[2] - 0.04).abs() < 1e-4, "slice vertex must lie on z=0.04, got {}", pt[2]);
            let r = (pt[0] * pt[0] + pt[1] * pt[1]).sqrt();
            assert!((0.019..=0.051).contains(&r), "annulus radius out of range: {r}");
        }
        for &s in &tri.scalar {
            assert!((s - 340.0).abs() < 0.5, "linear field on z=0.04 expected ~340, got {s}");
        }
    }
    let expected_area = 0.5
        * 24.0
        * (std::f64::consts::TAU / 24.0).sin()
        * (0.05_f64 * 0.05 - 0.02_f64 * 0.02);
    assert!(
        (total_area - expected_area).abs() / expected_area < 1e-3,
        "Z-slice filled area {total_area:.6e} must match 24-gon annulus {expected_area:.6e}"
    );

    // 2. X and Y clip planes also produce non-empty slices on the exact plane
    let x_slice = build_axisymmetric_revolved_slice_tris(
        &mesh,
        &scalars,
        None,
        270.0,
        24,
        bbox_360,
        ClipAxis::X,
        0.0,
    );
    assert!(!x_slice.is_empty(), "X=0 clip plane must produce filled slice triangles");
    assert!(x_slice.iter().all(|t| t.boundary_id == 0 && t.p.iter().all(|pt| pt[0].abs() < 1e-4)));

    let y_slice = build_axisymmetric_revolved_slice_tris(
        &mesh,
        &scalars,
        None,
        270.0,
        24,
        bbox_360,
        ClipAxis::Y,
        0.0,
    );
    assert!(!y_slice.is_empty(), "Y=0 clip plane must produce filled slice triangles");
    assert!(y_slice.iter().all(|t| t.boundary_id == 0 && t.p.iter().all(|pt| pt[1].abs() < 1e-4)));

    // 3. Deformed radial expansion (+0.01 m) shifts outer slice radius to ~0.06 m
    let disp = vec![[0.01, 0.0, 0.0]; mesh.nodes.len()];
    let (_tris_def, bbox_def) =
        build_axisymmetric_revolved_tris(&mesh, &feats, &scalars, Some((&disp, 1.0)), 360.0, 24);
    let def_slice = build_axisymmetric_revolved_slice_tris(
        &mesh,
        &scalars,
        Some((&disp, 1.0)),
        360.0,
        24,
        bbox_def,
        ClipAxis::Z,
        0.0,
    );
    let max_r = def_slice
        .iter()
        .flat_map(|t| t.p.iter())
        .map(|pt| (pt[0] * pt[0] + pt[1] * pt[1]).sqrt())
        .fold(0.0f32, f32::max);
    assert!((max_r - 0.06).abs() < 2e-3, "deformed slice outer radius expected ~0.06, got {max_r}");

    // 4. Non-finite offset safely returns empty
    let nan_slice = build_axisymmetric_revolved_slice_tris(
        &mesh,
        &scalars,
        None,
        360.0,
        24,
        bbox_360,
        ClipAxis::Z,
        f32::NAN,
    );
    assert!(nan_slice.is_empty());
}

#[test]
fn cutplane_dataset_matches_revolved_axisymmetric_bounds_and_csv_export() {
    use crate::fem::FieldResult;
    use crate::mesh::generate_mesh;
    use crate::model::{
        DatasetDef, DatasetKind, GeometryFeature, GeometryKind, MeshPreset, PhysicsKind, Project,
        SolidFormulation,
    };
    use std::sync::Arc;

    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::HeatTransfer;
    p.physics.solid.formulation = SolidFormulation::Axisymmetric2D;
    p.mesh.preset = MeshPreset::Coarser;
    p.geometry = vec![GeometryFeature {
        name: "annulus".into(),
        kind: GeometryKind::Box {
            width: "0.03".into(),
            depth: "0.005".into(),
            height: "0.08".into(),
        },
        position: ["0.035".into(), "0".into(), "0.04".into()],
        material: 0,
    }];
    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();
    let feats = Arc::new(crate::geometry::resolve_features(&p, &params).unwrap());
    let scalars: Vec<f64> = mesh.nodes.iter().map(|n| 300.0 + 1000.0 * n[2]).collect();
    let result = FieldResult::from_values(scalars, PhysicsKind::HeatTransfer).unwrap();
    let case = Arc::new(CaseSolution {
        mesh: mesh.clone(),
        features: feats,
        result,
        stats: crate::fem::SolveStats {
            iterations: 1,
            final_rel_residual: 0.0,
            initial_residual: 1.0,
            time_ms: 1.0,
            dof: mesh.nodes.len(),
            nnz: mesh.nodes.len(),
            dirichlet_nodes: 0,
            converged: true,
            max_iterations: 100,
            external: false,
            ..Default::default()
        },
        convergence: Vec::new(),
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::HeatTransfer,
        case_label: "axisym".into(),
        step_index: None,
        step_label: None,
    });
    let datasets = vec![
        DatasetDef {
            id: "dset1".into(),
            name: "Solution".into(),
            kind: DatasetKind::Solution { case_index: 0 },
        },
        DatasetDef {
            id: "cpl1".into(),
            name: "X=0 Cut".into(),
            kind: DatasetKind::CutPlane {
                source: "dset1".into(),
                axis: ClipAxis::X,
                offset: 0.0, mode: crate::model::CutPlaneMode::Orthogonal, arbitrary: crate::model::ArbitraryPlaneDef::default(),
            },
        },
    ];

    // Revolved CutPlane slices the 3D revolved annulus at x = 0 (center of rev_bbox [-0.05, 0.05])
    let rev_source = DatasetSource {
        cases: std::slice::from_ref(&case),
        fallback_mesh: Some(&mesh),
        sweep_parameter: None,
        axisym_revolve: Some((360.0, 24)),
        custom_field: None,
        plot_quantity_ctx: None,
    };
    let rev_ds = evaluate_dataset("cpl1", &datasets, &rev_source, &params).unwrap();
    match &rev_ds {
        ResolvedDataset::Slice { tris, .. } => {
            assert!(!tris.is_empty(), "revolved X=0 cutplane must produce triangles");
            assert!(
                tris.iter().all(|t| t.p.iter().all(|pt| pt[0].abs() < 1e-4)),
                "revolved X=0 cutplane vertices must lie on x=0"
            );
        }
        other => panic!("expected Slice dataset, got {other:?}"),
    }

    // Without revolution, CutPlane retains the original 2D slab cut at x = 0.035
    let slab_source = DatasetSource {
        cases: std::slice::from_ref(&case),
        fallback_mesh: Some(&mesh),
        sweep_parameter: None,
        axisym_revolve: None,
        custom_field: None,
        plot_quantity_ctx: None,
    };
    let slab_ds = evaluate_dataset("cpl1", &datasets, &slab_source, &params).unwrap();
    match &slab_ds {
        ResolvedDataset::Slice { tris, .. } => {
            assert!(!tris.is_empty(), "slab cutplane must produce triangles");
            assert!(
                tris.iter().all(|t| t.p.iter().all(|pt| (pt[0] - 0.035).abs() < 1e-3)),
                "slab cutplane vertices must stay on x=0.035"
            );
        }
        other => panic!("expected Slice dataset, got {other:?}"),
    }
}

#[test]
fn axisymmetric_revolved_vector_arrows_preserve_meridian_geometry_and_deform() {
    use crate::fem::FieldResult;
    use crate::mesh::generate_mesh;
    use crate::model::{
        GeometryFeature, GeometryKind, MeshPreset, PhysicsKind, Project, SolidFormulation,
    };
    use std::sync::Arc;

    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::HeatTransfer;
    p.physics.solid.formulation = SolidFormulation::Axisymmetric2D;
    p.mesh.preset = MeshPreset::Coarser;
    p.geometry = vec![GeometryFeature {
        name: "annulus".into(),
        kind: GeometryKind::Box {
            width: "0.03".into(),
            depth: "0.005".into(),
            height: "0.08".into(),
        },
        position: ["0.035".into(), "0".into(), "0.04".into()],
        material: 0,
    }];
    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();
    let feats = Arc::new(crate::geometry::resolve_features(&p, &params).unwrap());
    // Linear field T(r, z) = 300 + 2000*r + 1000*z => flux q = -k*(2000, 1000) in (r, z).
    let scalars: Vec<f64> = mesh
        .nodes
        .iter()
        .map(|n| 300.0 + 2000.0 * n[0] + 1000.0 * n[2])
        .collect();
    let result = FieldResult::from_values(scalars, PhysicsKind::HeatTransfer).unwrap();
    let case = CaseSolution {
        mesh: mesh.clone(),
        features: feats.clone(),
        result,
        stats: crate::fem::SolveStats {
            iterations: 1,
            final_rel_residual: 0.0,
            initial_residual: 1.0,
            time_ms: 1.0,
            dof: mesh.nodes.len(),
            nnz: mesh.nodes.len(),
            dirichlet_nodes: 0,
            converged: true,
            max_iterations: 100,
            external: false,
            ..Default::default()
        },
        convergence: Vec::new(),
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::HeatTransfer,
        case_label: "axisym_heat".into(),
        step_index: None,
        step_label: None,
    };

    // 1. 270-deg cutaway thermal flux arrows
    let segs_270 = build_axisymmetric_revolved_vector_arrows(
        &case, &p, &params, None, 270.0, 1.0, 240,
    )
    .unwrap();
    assert!(!segs_270.is_empty());
    assert_eq!(segs_270.len() % 3, 0);
    assert!(segs_270.len() / 3 <= 240);
    let mut saw_theta_0 = false;
    let mut saw_theta_270 = false;
    for chunk in segs_270.chunks_exact(3) {
        let (a, b) = chunk[0]; // arrow shaft
        for pt in [a, b, chunk[1].0, chunk[1].1, chunk[2].0, chunk[2].1] {
            assert!(pt.iter().all(|v| v.is_finite()));
        }
        let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];
        let r_mid = mid[0].hypot(mid[1]);
        assert!(r_mid > 1e-4);
        let (c, s) = (mid[0] / r_mid, mid[1] / r_mid);
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v_theta = -s * d[0] + c * d[1];
        let v_r = c * d[0] + s * d[1];
        let v_z = d[2];
        assert!(
            v_theta.abs() < 1e-4,
            "revolved arrow must have zero tangential component, got v_theta={v_theta}"
        );
        assert!(v_r < 0.0 && v_z < 0.0, "flux must point toward -r and -z, got ({v_r}, {v_z})");
        assert!(
            ((v_r / v_z) - 2.0).abs() < 0.15,
            "expected v_r/v_z ~ 2.0, got {}",
            v_r / v_z
        );
        // No arrow center in the open cutaway wedge (270 deg, 360 deg): x > 0, y < 0
        assert!(
            !(mid[0] > 1e-3 && mid[1] < -1e-3),
            "270-deg cutaway must not place arrows in open wedge: mid={mid:?}"
        );
        if mid[0] > 0.01 && mid[1].abs() < 1e-4 {
            saw_theta_0 = true;
        }
        if mid[0].abs() < 1e-4 && mid[1] < -0.01 {
            saw_theta_270 = true;
        }
    }
    assert!(saw_theta_0 && saw_theta_270, "both cutaway faces (0° and 270°) must have arrows");

    // 2. 360-deg full revolution spans all 4 quadrants; NaN angle/scale safely fall back
    let segs_360 = build_axisymmetric_revolved_vector_arrows(
        &case, &p, &params, None, 360.0, 1.0, 240,
    )
    .unwrap();
    let mut quad = [false; 4];
    for chunk in segs_360.chunks_exact(3) {
        let (a, b) = chunk[0];
        let mx = 0.5 * (a[0] + b[0]);
        let my = 0.5 * (a[1] + b[1]);
        if mx > 1e-4 && my > 1e-4 { quad[0] = true; }
        if mx < -1e-4 && my > 1e-4 { quad[1] = true; }
        if mx < -1e-4 && my < -1e-4 { quad[2] = true; }
        if mx > 1e-4 && my < -1e-4 { quad[3] = true; }
    }
    assert!(quad.iter().all(|&q| q), "360-deg arrows must span all 4 quadrants: {quad:?}");

    let segs_nan = build_axisymmetric_revolved_vector_arrows(
        &case, &p, &params, None, f32::NAN, f32::NAN, 120,
    )
    .unwrap();
    assert!(!segs_nan.is_empty());
    assert!(segs_nan.iter().all(|(a, b)| a.iter().chain(b.iter()).all(|v| v.is_finite())));

    // 3. Structural displacement arrows ignore virtual u_y and shift radially under deformation
    let mut p_sol = p.clone();
    p_sol.physics.kind = PhysicsKind::SolidMechanics;
    let disp = vec![[0.01, 0.05, 0.0]; mesh.nodes.len()];
    let mut sol_res =
        FieldResult::from_values(vec![0.01; mesh.nodes.len()], PhysicsKind::SolidMechanics)
            .unwrap();
    sol_res.displacement = Some(Arc::new(disp.clone()));
    let sol_case = CaseSolution {
        mesh: mesh.clone(),
        features: feats,
        result: sol_res,
        stats: case.stats.clone(),
        convergence: Vec::new(),
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::SolidMechanics,
        case_label: "axisym_solid".into(),
        step_index: None,
        step_label: None,
    };
    let def_segs = build_axisymmetric_revolved_vector_arrows(
        &sol_case,
        &p_sol,
        &params,
        Some((&disp, 1.0)),
        360.0,
        1.0,
        240,
    )
    .unwrap();
    assert!(!def_segs.is_empty());
    let mut max_r = 0.0f32;
    let mut min_r = f32::INFINITY;
    for chunk in def_segs.chunks_exact(3) {
        let (a, b) = chunk[0];
        let dir = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        // start = center - 0.4*len*dir, tip = center + 0.6*len*dir => center = a + 0.4*dir
        let cx = a[0] + 0.4 * dir[0];
        let cy = a[1] + 0.4 * dir[1];
        let r = cx.hypot(cy);
        max_r = max_r.max(r);
        min_r = min_r.min(r);
        let (c, s) = (cx / r, cy / r);
        let v_r = c * dir[0] + s * dir[1];
        let v_theta = -s * dir[0] + c * dir[1];
        assert!(v_r > 0.0, "pure +r displacement arrow must point radially outward");
        assert!(v_theta.abs() < 1e-4 && dir[2].abs() < 1e-4);
    }
    assert!(
        (max_r - 0.06).abs() < 3e-3 && (min_r - 0.03).abs() < 3e-3,
        "deformed arrow centers expected in r∈[0.03, 0.06], got [{min_r}, {max_r}]"
    );
}

#[test]
fn axisymmetric_revolved_streamlines_follow_meridians_and_respect_cutaway() {
    use crate::fem::FieldResult;
    use crate::mesh::generate_mesh;
    use crate::model::{
        ColormapKind, GeometryFeature, GeometryKind, MeshPreset, PhysicsKind, Project,
        SolidFormulation,
    };
    use std::sync::Arc;

    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::HeatTransfer;
    p.physics.solid.formulation = SolidFormulation::Axisymmetric2D;
    p.mesh.preset = MeshPreset::Coarser;
    p.geometry = vec![GeometryFeature {
        name: "annulus".into(),
        kind: GeometryKind::Box {
            width: "0.03".into(),
            depth: "0.005".into(),
            height: "0.08".into(),
        },
        position: ["0.035".into(), "0".into(), "0.04".into()],
        material: 0,
    }];
    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();
    let feats = Arc::new(crate::geometry::resolve_features(&p, &params).unwrap());
    let scalars: Vec<f64> = mesh
        .nodes
        .iter()
        .map(|n| 300.0 + 1000.0 * n[2] + 500.0 * n[0])
        .collect();
    let result = FieldResult::from_values(scalars, PhysicsKind::HeatTransfer).unwrap();
    let case = CaseSolution {
        mesh,
        features: feats,
        result,
        stats: crate::fem::SolveStats {
            iterations: 1,
            final_rel_residual: 0.0,
            initial_residual: 1.0,
            time_ms: 1.0,
            dof: 1,
            nnz: 1,
            dirichlet_nodes: 0,
            converged: true,
            max_iterations: 100,
            external: false,
            ..Default::default()
        },
        convergence: Vec::new(),
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::HeatTransfer,
        case_label: "axisym_stream".into(),
        step_index: None,
        step_label: None,
    };

    let segs_270 = build_axisymmetric_revolved_streamline_segments(
        &case,
        &p,
        &params,
        None,
        ColormapKind::Rainbow,
        270.0,
        16,
        120,
    )
    .unwrap();
    assert!(!segs_270.is_empty(), "revolved streamlines must be non-empty");
    let mut saw_theta_0 = false;
    let mut saw_theta_270 = false;
    for &(a, b, col) in &segs_270 {
        assert!(a.iter().chain(b.iter()).chain(col.iter()).all(|v| v.is_finite()));
        assert!((col[3] - 0.95).abs() < 1e-6);
        for pt in [a, b] {
            assert!(
                !(pt[0] > 1e-3 && pt[1] < -1e-3),
                "270-deg cutaway streamline must not enter open wedge: {pt:?}"
            );
            if pt[0] > 0.01 && pt[1].abs() < 1e-4 {
                saw_theta_0 = true;
            }
            if pt[0].abs() < 1e-4 && pt[1] < -0.01 {
                saw_theta_270 = true;
            }
        }
    }
    assert!(saw_theta_0 && saw_theta_270, "both cutaway faces must carry streamlines");

    let segs_360 = build_axisymmetric_revolved_streamline_segments(
        &case,
        &p,
        &params,
        None,
        ColormapKind::Viridis,
        360.0,
        16,
        120,
    )
    .unwrap();
    assert!(segs_360.len() > segs_270.len());
    let mut quad = [false; 4];
    for &(a, _, _) in &segs_360 {
        if a[0] > 1e-4 && a[1] > 1e-4 { quad[0] = true; }
        if a[0] < -1e-4 && a[1] > 1e-4 { quad[1] = true; }
        if a[0] < -1e-4 && a[1] < -1e-4 { quad[2] = true; }
        if a[0] > 1e-4 && a[1] < -1e-4 { quad[3] = true; }
    }
    assert!(quad.iter().all(|&q| q), "360-deg streamlines must span all 4 quadrants: {quad:?}");

    // 3. 2D (r, z) seeding covers outer radial band (r > 0.04) even for purely axial flux at count=16,
    // and count=100 honors the full UI slider range above 80.
    let axial_scalars: Vec<f64> = case.mesh.nodes.iter().map(|n| 300.0 + 1000.0 * n[2]).collect();
    let axial_case = CaseSolution {
        result: FieldResult::from_values(axial_scalars, PhysicsKind::HeatTransfer).unwrap(),
        ..case.clone()
    };
    let segs_axial_16 = build_axisymmetric_revolved_streamline_segments(
        &axial_case,
        &p,
        &params,
        None,
        ColormapKind::Rainbow,
        360.0,
        16,
        120,
    )
    .unwrap();
    let max_r_16 = segs_axial_16
        .iter()
        .map(|&(a, _, _)| a[0].hypot(a[1]))
        .fold(0.0f32, f32::max);
    assert!(
        max_r_16 > 0.04,
        "2D (r,z) seeding at count=16 must cover outer radial band (>0.04), got max_r={max_r_16}"
    );
    let segs_80 = build_axisymmetric_revolved_streamline_segments(
        &axial_case,
        &p,
        &params,
        None,
        ColormapKind::Rainbow,
        360.0,
        80,
        80,
    )
    .unwrap();
    let segs_100 = build_axisymmetric_revolved_streamline_segments(
        &axial_case,
        &p,
        &params,
        None,
        ColormapKind::Rainbow,
        360.0,
        100,
        80,
    )
    .unwrap();
    assert!(
        segs_100.len() > segs_80.len(),
        "count=100 must honor UI slider beyond 80 (got {} vs {})",
        segs_100.len(),
        segs_80.len()
    );

    // 4. Deformed revolved streamlines shift radially with active displacement
    let disp = vec![[0.01, 0.0, 0.0]; axial_case.mesh.nodes.len()];
    let segs_def = build_axisymmetric_revolved_streamline_segments(
        &axial_case,
        &p,
        &params,
        Some((&disp, 1.0)),
        ColormapKind::Rainbow,
        360.0,
        16,
        120,
    )
    .unwrap();
    assert!(!segs_def.is_empty());
    let mut def_min_r = f32::INFINITY;
    let mut def_max_r = 0.0f32;
    for &(a, b, _) in &segs_def {
        for pt in [a, b] {
            assert!(pt.iter().all(|v| v.is_finite()));
            let r = pt[0].hypot(pt[1]);
            def_min_r = def_min_r.min(r);
            def_max_r = def_max_r.max(r);
        }
    }
    assert!(
        def_min_r >= 0.028 && def_max_r > 0.05,
        "deformed streamlines expected in r∈[0.03, 0.06], got [{def_min_r}, {def_max_r}]"
    );
}

#[test]
fn axisymmetric_revolved_isosurfaces_match_analytical_cylinder_plane_and_deform() {
    use crate::mesh::generate_mesh;
    use crate::model::{
        GeometryFeature, GeometryKind, MeshPreset, PhysicsKind, Project, SolidFormulation,
    };

    let mut p = Project::demo();
    p.physics.kind = PhysicsKind::HeatTransfer;
    p.physics.solid.formulation = SolidFormulation::Axisymmetric2D;
    p.mesh.preset = MeshPreset::Coarser;
    p.geometry = vec![GeometryFeature {
        name: "annulus".into(),
        kind: GeometryKind::Box {
            width: "0.03".into(),
            depth: "0.005".into(),
            height: "0.08".into(),
        },
        position: ["0.035".into(), "0".into(), "0.04".into()],
        material: 0,
    }];
    let params = p.param_map();
    let mesh = generate_mesh(&p, &params).unwrap();

    // 1. Purely radial scalar s = r, iso = 0.035 => exact cylinder r = 0.035
    let s_radial: Vec<f64> = mesh.nodes.iter().map(|n| n[0]).collect();
    let (cyl_tris, bbox_360) = build_axisymmetric_revolved_isosurface_tris(
        &mesh,
        &s_radial,
        &[0.035],
        None,
        360.0,
        24,
    );
    assert!(!cyl_tris.is_empty(), "radial isosurface must produce triangles");
    for t in &cyl_tris {
        assert_eq!(t.boundary_id, 0);
        assert!(t.scalar.iter().all(|&v| (v - 0.035).abs() < 1e-6));
        for pt in &t.p {
            assert!(pt.iter().all(|v| v.is_finite()));
            let r = pt[0].hypot(pt[1]);
            assert!((r - 0.035).abs() < 1e-4, "expected cylindrical iso-radius 0.035, got {r}");
            assert!(pt[2] >= -1e-4 && pt[2] <= 0.0801);
        }
    }
    assert!((bbox_360.max.x - 0.05).abs() < 1e-3 && (bbox_360.min.x + 0.05).abs() < 1e-3);

    // 2. Purely axial scalar s = z, iso = 0.04, 270-deg cutaway => annulus at z = 0.04
    let s_axial: Vec<f64> = mesh.nodes.iter().map(|n| n[2]).collect();
    let (plane_tris, _bbox_270) = build_axisymmetric_revolved_isosurface_tris(
        &mesh,
        &s_axial,
        &[0.04],
        None,
        270.0,
        24,
    );
    assert!(!plane_tris.is_empty(), "axial isosurface must produce triangles");
    for t in &plane_tris {
        for pt in &t.p {
            assert!((pt[2] - 0.04).abs() < 1e-4, "expected planar iso-height z=0.04, got {}", pt[2]);
            let r = pt[0].hypot(pt[1]);
            assert!(r >= 0.0199 && r <= 0.0501);
            assert!(
                !(pt[0] > 1e-4 && pt[1] < -1e-4),
                "270-deg cutaway isosurface must not enter open wedge: {pt:?}"
            );
        }
    }

    // 3. Deformed radial expansion (+0.01 m) shifts cylindrical isosurface r=0.035 to r=0.045
    let disp = vec![[0.01, 0.0, 0.0]; mesh.nodes.len()];
    let (def_tris, bbox_def) = build_axisymmetric_revolved_isosurface_tris(
        &mesh,
        &s_radial,
        &[0.035],
        Some((&disp, 1.0)),
        360.0,
        24,
    );
    assert!(!def_tris.is_empty());
    for t in &def_tris {
        for pt in &t.p {
            let r = pt[0].hypot(pt[1]);
            assert!((r - 0.045).abs() < 1e-4, "expected deformed iso-radius 0.045, got {r}");
        }
    }
    assert!((bbox_def.max.x - 0.06).abs() < 1e-3);

    // 4. Non-finite level safely yields empty triangles with valid revolved bounds
    let (nan_tris, nan_bbox) = build_axisymmetric_revolved_isosurface_tris(
        &mesh,
        &s_radial,
        &[f64::NAN],
        None,
        360.0,
        24,
    );
    assert!(nan_tris.is_empty());
    assert!(!nan_bbox.is_empty());

    // 5. Hollow 60-deg cutaway isosurface rev_bbox matches revolved surface rev_bbox (min.x ~ 0.01, not 0.0)
    let feats = crate::geometry::resolve_features(&p, &params).unwrap();
    let (_surf_60, surf_bbox_60) =
        build_axisymmetric_revolved_tris(&mesh, &feats, &s_radial, None, 60.0, 24);
    let (_iso_60, iso_bbox_60) = build_axisymmetric_revolved_isosurface_tris(
        &mesh,
        &s_radial,
        &[0.035],
        None,
        60.0,
        24,
    );
    assert!(
        (iso_bbox_60.min.x - surf_bbox_60.min.x).abs() < 1e-4
            && (iso_bbox_60.min.x - 0.01).abs() < 1e-3,
        "60-deg hollow cutaway iso rev_bbox.min.x must match surface (~0.01), got iso={} vs surf={}",
        iso_bbox_60.min.x,
        surf_bbox_60.min.x
    );

    // 6. NaN radial displacement on a node incident to BOTH the r=0.035 contour and z=0.04 slice
    // is rejected cleanly across surface, slice, and isosurface builders while retaining valid geometry.
    let y_max = mesh
        .nodes
        .iter()
        .map(|n| n[1])
        .fold(f64::NEG_INFINITY, f64::max);
    let target_node = mesh
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| (n[1] - y_max).abs() < 1e-6)
        .min_by(|(_, a), (_, b)| {
            let da = (a[0] - 0.035).hypot(a[2] - 0.04);
            let db = (b[0] - 0.035).hypot(b[2] - 0.04);
            da.total_cmp(&db)
        })
        .map(|(i, _)| i)
        .expect("must find a +Y cross-section node near (r=0.035, z=0.04)");
    assert!(
        (mesh.nodes[target_node][0] - 0.035).abs() < 0.01
            && (mesh.nodes[target_node][2] - 0.04).abs() < 0.01,
        "selected node {:?} must lie near tested contour/slice",
        mesh.nodes[target_node]
    );
    let mut nan_disp = vec![[0.0, 0.0, 0.0]; mesh.nodes.len()];
    nan_disp[target_node][0] = f64::NAN;
    let (surf_nan_d, _) = build_axisymmetric_revolved_tris(
        &mesh,
        &feats,
        &s_radial,
        Some((&nan_disp, 1.0)),
        270.0,
        16,
    );
    let (iso_nan_d, _) = build_axisymmetric_revolved_isosurface_tris(
        &mesh,
        &s_radial,
        &[0.035],
        Some((&nan_disp, 1.0)),
        270.0,
        16,
    );
    let slice_nan_d = build_axisymmetric_revolved_slice_tris(
        &mesh,
        &s_radial,
        Some((&nan_disp, 1.0)),
        270.0,
        16,
        bbox_360,
        ClipAxis::Z,
        0.0,
    );
    for (label, tris) in [
        ("surface", &surf_nan_d),
        ("isosurface", &iso_nan_d),
        ("slice", &slice_nan_d),
    ] {
        assert!(!tris.is_empty(), "{label} must retain valid geometry when one node has NaN");
        for t in tris {
            for pt in &t.p {
                assert!(
                    pt.iter().all(|v| v.is_finite()),
                    "{label} emitted non-finite vertex under NaN radial displacement: {pt:?}"
                );
                let r = pt[0].hypot(pt[1]);
                assert!(
                    r >= 0.015,
                    "{label} clamped NaN radial displacement onto axis r={r}: {pt:?}"
                );
            }
        }
    }
}


#[test]
fn custom_expression_nodal_cutline_point_probe_and_derived_values() {
    use crate::mesh::generate_mesh;
    use crate::model::{
        CutLineDef, DatasetDef, DatasetKind, DerivedValueDef, DerivedValueKind, FunctionDef,
        GeometryFeature, GeometryKind, MeshPreset, Parameter, PhysicsKind, PlotQuantity, ProbeDef,
        Project,
    };

    let mut project = Project::demo();
    project.physics.kind = PhysicsKind::HeatTransfer;
    project.mesh.preset = MeshPreset::Coarser;
    project.parameters.push(Parameter {
        name: "T_ref".into(),
        expression: "293.15".into(),
        description: "ref".into(),
    });
    project.functions.push(FunctionDef {
        name: "shift".into(),
        args: vec!["v".into(), "r".into()],
        expression: "v - r".into(),
        description: "Celsius".into(),
    });
    // Box centered at (0.5, 0.5, 0.5) with size 1x1x1 => [0, 1]^3
    project.geometry = vec![GeometryFeature {
        name: "Box".into(),
        kind: GeometryKind::Box {
            width: "1".into(),
            depth: "1".into(),
            height: "1".into(),
        },
        position: ["0.5".into(), "0.5".into(), "0.5".into()],
        material: 0,
    }];
    let params = project.param_map();
    let mesh = generate_mesh(&project, &params).unwrap();
    let feats = Arc::new(crate::geometry::resolve_features(&project, &params).unwrap());
    // Linear temperature field: T(x, y, z) = 300 + 100 * x
    let t_vals: Vec<f64> = mesh.nodes.iter().map(|n| 300.0 + 100.0 * n[0]).collect();
    let result = FieldResult::from_values(t_vals, PhysicsKind::HeatTransfer).unwrap();
    let case = Arc::new(CaseSolution {
        mesh: mesh.clone(),
        features: feats,
        result,
        stats: crate::fem::SolveStats {
            iterations: 1,
            final_rel_residual: 0.0,
            initial_residual: 1.0,
            time_ms: 1.0,
            dof: mesh.nodes.len(),
            nnz: mesh.nodes.len(),
            dirichlet_nodes: 0,
            converged: true,
            max_iterations: 100,
            external: false,
            ..Default::default()
        },
        convergence: Vec::new(),
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::HeatTransfer,
        case_label: "base".into(),
        step_index: None,
        step_label: None,
    });

    // 1. Custom expression nodal evaluation with relational/logical ops + user function + grad_mag
    project.results.custom_expr = "if(T > 350 && x >= 0.5, shift(T, T_ref), 0)".into();
    project.results.custom_expr_unit = "°C".into();
    let (vals, lbl, unit) =
        compute_plot_nodal_values(&case, &project, &params, PlotQuantity::CustomExpression)
            .unwrap();
    assert_eq!(vals.len(), mesh.nodes.len());
    assert_eq!(unit, "°C");
    assert!(lbl.contains("shift(T, T_ref)"));
    for (i, node) in mesh.nodes.iter().enumerate() {
        let t = 300.0 + 100.0 * node[0];
        let expected = if t > 350.0 && node[0] >= 0.5 {
            t - 293.15
        } else {
            0.0
        };
        assert!(
            (vals[i] - expected).abs() < 1e-9,
            "node {i}: got {} expected {expected}",
            vals[i]
        );
    }

    // grad_mag & flux_mag lazy evaluation on linear T = 300 + 100*x => |grad T| = 100, |q| = k * 100
    project.results.custom_expr = "grad_mag".into();
    let (gvals, ..) =
        compute_plot_nodal_values(&case, &project, &params, PlotQuantity::CustomExpression)
            .unwrap();
    let avg_g: f64 = gvals.iter().sum::<f64>() / gvals.len() as f64;
    assert!((avg_g - 100.0).abs() < 1e-3, "expected |grad T| ~= 100, got {avg_g}");

    let k_mat = crate::expr::eval(&project.materials[0].k, &params).unwrap();
    project.results.custom_expr = "flux_mag".into();
    let (fvals, ..) =
        compute_plot_nodal_values(&case, &project, &params, PlotQuantity::CustomExpression)
            .unwrap();
    let avg_f: f64 = fvals.iter().sum::<f64>() / fvals.len() as f64;
    assert!(
        (avg_f - k_mat * 100.0).abs() / (k_mat * 100.0) < 1e-3,
        "expected |q| ~= {}, got {avg_f}",
        k_mat * 100.0
    );

    // Short-circuit if(0, flux_mag, 42) must NOT evaluate flux_mag even on invalid material k.
    let mut bad_proj = project.clone();
    bad_proj.materials[0].k = "1 / 0".into();
    bad_proj.results.custom_expr = "if(0, flux_mag, 42)".into();
    let (sc_vals, ..) =
        compute_plot_nodal_values(&case, &bad_proj, &params, PlotQuantity::CustomExpression)
            .unwrap();
    assert!(sc_vals.iter().all(|&v| (v - 42.0).abs() < 1e-12));

    // 2. CutLine3D & CutPoint3D datasets using custom_field
    project.results.custom_expr = "T - T_ref".into();
    let (cvals, csym, cunit) =
        compute_plot_nodal_values(&case, &project, &params, PlotQuantity::CustomExpression)
            .unwrap();
    let datasets = vec![
        DatasetDef {
            id: "dset1".into(),
            name: "Sol".into(),
            kind: DatasetKind::Solution { case_index: 0 },
        },
        DatasetDef {
            id: "cln1".into(),
            name: "Line".into(),
            kind: DatasetKind::CutLine3D {
                source: "dset1".into(),
                cut_line: CutLineDef {
                    start: ["0.1".into(), "0.5".into(), "0.5".into()],
                    end: ["0.9".into(), "0.5".into(), "0.5".into()],
                    samples: 9,
                },
            },
        },
        DatasetDef {
            id: "cpt1".into(),
            name: "Pts".into(),
            kind: DatasetKind::CutPoint3D {
                source: "dset1".into(),
                probes: vec![ProbeDef {
                    name: "mid".into(),
                    x: "0.5".into(),
                    y: "0.5".into(),
                    z: "0.5".into(),
                }],
            },
        },
    ];
    let src = DatasetSource {
        cases: std::slice::from_ref(&case),
        fallback_mesh: Some(&mesh),
        sweep_parameter: None,
        axisym_revolve: None,
        custom_field: Some((&cvals, &csym, &cunit)),
        plot_quantity_ctx: None,
    };
    match evaluate_dataset("cln1", &datasets, &src, &params).unwrap() {
        ResolvedDataset::CutLine { cut, .. } => {
            assert_eq!(cut.points.len(), 9);
            assert!((cut.points[0][1] - (310.0 - 293.15)).abs() < 1e-4);
            assert!((cut.points[8][1] - (390.0 - 293.15)).abs() < 1e-4);
        }
        other => panic!("expected CutLine, got {other:?}"),
    }
    match evaluate_dataset("cpt1", &datasets, &src, &params).unwrap() {
        ResolvedDataset::Probes { evals, .. } => {
            assert_eq!(evals.len(), 1);
            assert!((evals[0].value.unwrap() - (350.0 - 293.15)).abs() < 1e-4);
        }
        other => panic!("expected Probes, got {other:?}"),
    }

    // 3. DerivedValues with custom expression (VolumeIntegral, PointProbe nonlinear T^2, SurfaceFluxIntegral fail-closed)
    let defs = vec![
        DerivedValueDef {
            id: "dv_vi".into(),
            name: "VolInt".into(),
            kind: DerivedValueKind::VolumeIntegral,
            domain: None,
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: Some("T - T_ref".into()),
            custom_unit: "°C·m³".into(),
            filter_enabled: false,
            filter_expr: String::default(),
        },
        DerivedValueDef {
            id: "dv_pt".into(),
            name: "PtSq".into(),
            kind: DerivedValueKind::PointProbe,
            domain: None,
            boundary: None,
            point: ["0.5".into(), "0.5".into(), "0.5".into()],
            expression: Some("T * T".into()),
            custom_unit: "K²".into(),
            filter_enabled: false,
            filter_expr: String::default(),
        },
        DerivedValueDef {
            id: "dv_flux".into(),
            name: "FluxReject".into(),
            kind: DerivedValueKind::SurfaceFluxIntegral,
            domain: None,
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: Some("T".into()),
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::default(),
        },
    ];
    let evals = evaluate_derived_values(&defs, &project, &params, &case);
    // Integral of (300 + 100x - 293.15) over [0,1]^3 = 6.85 + 50 = 56.85
    assert!((evals[0].value.unwrap() - 56.85).abs() < 1e-2, "got {:?}", evals[0]);
    assert_eq!(evals[0].unit, "°C·m³");
    // Exact nonlinear point evaluation at x=0.5: T=350 => T^2 = 122500
    assert!((evals[1].value.unwrap() - 122_500.0).abs() < 1e-2, "got {:?}", evals[1]);
    assert_eq!(evals[1].unit, "K²");
    // SurfaceFluxIntegral rejects custom expression fail-closed
    assert!(evals[2].value.is_none());
    assert!(evals[2].message.as_deref().unwrap_or("").contains("不支持"));

    // 4. Fail-closed on empty, syntax error, unknown var, div-by-zero, non-finite
    for bad in ["", "   ", "T + * 2", "unknown_xyz", "T / 0", "sqrt(-1)"] {
        project.results.custom_expr = bad.into();
        let res = compute_plot_nodal_values(&case, &project, &params, PlotQuantity::CustomExpression);
        assert!(res.is_err(), "expected error for custom expr `{bad}`, got {res:?}");
    }
}

#[test]
fn custom_expression_axisymmetric_2pi_r_integral() {
    use crate::mesh::generate_mesh;
    use crate::model::{
        DerivedValueDef, DerivedValueKind, GeometryFeature, GeometryKind, MeshPreset, PhysicsKind,
        Project,
    };

    let mut project = Project::demo();
    project.physics.kind = PhysicsKind::HeatTransfer;
    project.physics.heat.axisymmetric = true;
    project.mesh.preset = MeshPreset::Coarser;
    // Annulus r in [0.1, 0.3], z in [0, 0.5] => center (0.2, 0, 0.25), size (0.2, 0.01, 0.5)
    project.geometry = vec![GeometryFeature {
        name: "Annulus".into(),
        kind: GeometryKind::Box {
            width: "0.2".into(),
            depth: "0.01".into(),
            height: "0.5".into(),
        },
        position: ["0.2".into(), "0".into(), "0.25".into()],
        material: 0,
    }];
    let params = project.param_map();
    let mesh = generate_mesh(&project, &params).unwrap();
    let feats = Arc::new(crate::geometry::resolve_features(&project, &params).unwrap());
    let result = FieldResult::from_values(vec![300.0; mesh.nodes.len()], PhysicsKind::HeatTransfer).unwrap();
    let case = Arc::new(CaseSolution {
        mesh: mesh.clone(),
        features: feats,
        result,
        stats: crate::fem::SolveStats {
            iterations: 1,
            final_rel_residual: 0.0,
            initial_residual: 1.0,
            time_ms: 1.0,
            dof: mesh.nodes.len(),
            nnz: mesh.nodes.len(),
            dirichlet_nodes: 0,
            converged: true,
            max_iterations: 100,
            external: false,
            ..Default::default()
        },
        convergence: Vec::new(),
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::HeatTransfer,
        case_label: "axi".into(),
        step_index: None,
        step_label: None,
    });
    let defs = vec![DerivedValueDef {
        id: "dv_axi".into(),
        name: "AxiInt".into(),
        kind: DerivedValueKind::VolumeIntegral,
        domain: None,
        boundary: None,
        point: ["0".into(), "0".into(), "0".into()],
        expression: Some("2 * r + 1".into()),
        custom_unit: "m³".into(),
        filter_enabled: false,
        filter_expr: String::default(),
    }];
    let evals = evaluate_derived_values(&defs, &project, &params, &case);
    // Exact: H * 2*pi * int_{0.1}^{0.3} (2r^2 + r) dr
    let expected = std::f64::consts::PI
        * (2.0 / 3.0 * (0.3_f64.powi(3) - 0.1_f64.powi(3))
            + 0.5 * (0.3_f64.powi(2) - 0.1_f64.powi(2)));
    let got = evals[0].value.unwrap();
    assert!(
        (got - expected).abs() / expected < 1e-2,
        "axisymmetric 2pi*r integral mismatch: got {got}, expected {expected}"
    );
}

#[test]
fn arbitrary_cut_plane_45_degree_area_interpolation_deformed_and_axisym() {
    use crate::mesh::generate_mesh;
    use crate::model::{
        ArbitraryPlaneDef, CutPlaneMode, DatasetDef, DatasetKind, GeometryFeature, GeometryKind,
        MeshPreset, PhysicsKind, Project, SolidFormulation,
    };

    let mut project = Project::demo();
    project.physics.kind = PhysicsKind::HeatTransfer;
    project.mesh.preset = MeshPreset::Coarser;
    // Unit cube [0, 1]^3
    project.geometry = vec![GeometryFeature {
        name: "Cube".into(),
        kind: GeometryKind::Box {
            width: "1".into(),
            depth: "1".into(),
            height: "1".into(),
        },
        position: ["0.5".into(), "0.5".into(), "0.5".into()],
        material: 0,
    }];
    let params = project.param_map();
    let mesh = generate_mesh(&project, &params).unwrap();
    let feats = Arc::new(crate::geometry::resolve_features(&project, &params).unwrap());
    // Linear field u = 10*x + 20*y + 30*z
    let vals: Vec<f64> = mesh
        .nodes
        .iter()
        .map(|n| 10.0 * n[0] + 20.0 * n[1] + 30.0 * n[2])
        .collect();

    // 45-degree diagonal plane x + y = 1 (passes through (0.5, 0.5, 0.5), normal = (1, 1, 0))
    let arb = ArbitraryPlaneDef {
        point: ["0.5".into(), "0.5".into(), "0.5".into()],
        normal: ["1".into(), "1".into(), "0".into()],
    };
    let plane = ResolvedClipPlane::from_arbitrary(&arb, &params).unwrap();
    assert!((plane.normal.length() - 1.0).abs() < 1e-12);

    let tris = build_slice_tris_plane(&mesh, &vals, plane);
    assert!(!tris.is_empty(), "45-deg cut plane must produce triangles");

    // Verify total cross-section area == sqrt(2) and linear interpolation exactness
    let mut total_area = 0.0f64;
    for t in &tris {
        let a = DVec3::new(t.p[0][0] as f64, t.p[0][1] as f64, t.p[0][2] as f64);
        let b = DVec3::new(t.p[1][0] as f64, t.p[1][1] as f64, t.p[1][2] as f64);
        let c = DVec3::new(t.p[2][0] as f64, t.p[2][1] as f64, t.p[2][2] as f64);
        total_area += 0.5 * (b - a).cross(c - a).length();
        for (v_idx, pt) in [a, b, c].iter().enumerate() {
            let dist = (pt.dot(plane.normal) - plane.d).abs();
            assert!(dist < 1e-5, "slice vertex off plane by {dist}");
            let expected_s = (10.0 * pt.x + 20.0 * pt.y + 30.0 * pt.z) as f32;
            assert!(
                (t.scalar[v_idx] - expected_s).abs() < 1e-3,
                "slice scalar mismatch: got {}, expected {expected_s}",
                t.scalar[v_idx]
            );
        }
    }
    let expected_area = std::f64::consts::SQRT_2;
    assert!(
        (total_area - expected_area).abs() < 1e-2,
        "45-deg cube diagonal area should be sqrt(2)={expected_area}, got {total_area}"
    );

    // Deformed mesh oblique cut plane under uniform translation (+0.2, 0, 0)
    let disp = vec![[0.2, 0.0, 0.0]; mesh.nodes.len()];
    let shifted_plane = ResolvedClipPlane::from_arbitrary(
        &ArbitraryPlaneDef {
            point: ["0.7".into(), "0.5".into(), "0.5".into()],
            normal: ["1".into(), "1".into(), "0".into()],
        },
        &params,
    )
    .unwrap();
    let def_tris = build_deformed_slice_tris_plane(&mesh, &vals, shifted_plane, &disp, 1.0);
    assert!(!def_tris.is_empty());
    assert!(def_tris.iter().all(|t| t.p.iter().all(|pt| {
        let p = DVec3::new(pt[0] as f64, pt[1] as f64, pt[2] as f64);
        (p.dot(shifted_plane.normal) - shifted_plane.d).abs() < 1e-4
    })));

    // Camera-oriented clip half-space parity (flips sign across plane)
    let (n_pos, d_pos) = plane.oriented_for_camera(glam::Vec3::new(3.0, 3.0, 0.5), mesh.bbox.center());
    let (n_neg, d_neg) = plane.oriented_for_camera(glam::Vec3::new(-2.0, -2.0, 0.5), mesh.bbox.center());
    assert!((n_pos + n_neg).length() < 1e-5, "opposite camera sides must flip normal");
    assert!((d_pos + d_neg).abs() < 1e-5, "opposite camera sides must flip d");

    // Zero-normal and invalid-expression fail-closed
    assert!(ResolvedClipPlane::from_arbitrary(
        &ArbitraryPlaneDef {
            point: ["0".into(), "0".into(), "0".into()],
            normal: ["0".into(), "0".into(), "0".into()],
        },
        &params
    )
    .is_err());
    assert!(ResolvedClipPlane::from_arbitrary(
        &ArbitraryPlaneDef {
            point: ["0".into(), "0".into(), "0".into()],
            normal: ["1/0".into(), "0".into(), "0".into()],
        },
        &params
    )
    .is_err());

    // DatasetKind::CutPlane Arbitrary mode through evaluate_dataset
    let result = FieldResult::from_values(vals, PhysicsKind::HeatTransfer).unwrap();
    let case = Arc::new(CaseSolution {
        mesh: mesh.clone(),
        features: feats,
        result,
        stats: crate::fem::SolveStats {
            iterations: 1,
            final_rel_residual: 0.0,
            initial_residual: 1.0,
            time_ms: 1.0,
            dof: mesh.nodes.len(),
            nnz: mesh.nodes.len(),
            dirichlet_nodes: 0,
            converged: true,
            max_iterations: 100,
            external: false,
            ..Default::default()
        },
        convergence: Vec::new(),
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::HeatTransfer,
        case_label: "cube".into(),
        step_index: None,
        step_label: None,
    });
    let datasets = vec![
        DatasetDef {
            id: "dset1".into(),
            name: "Sol".into(),
            kind: DatasetKind::Solution { case_index: 0 },
        },
        DatasetDef {
            id: "cpl_arb".into(),
            name: "Diag45".into(),
            kind: DatasetKind::CutPlane {
                source: "dset1".into(),
                axis: ClipAxis::Z,
                offset: 0.0,
                mode: CutPlaneMode::Arbitrary,
                arbitrary: arb,
            },
        },
    ];
    let src = DatasetSource {
        cases: std::slice::from_ref(&case),
        fallback_mesh: Some(&mesh),
        sweep_parameter: None,
        axisym_revolve: None,
        custom_field: None,
        plot_quantity_ctx: None,
    };
    match evaluate_dataset("cpl_arb", &datasets, &src, &params).unwrap() {
        ResolvedDataset::Slice { mode, tris: ds_tris, .. } => {
            assert_eq!(mode, CutPlaneMode::Arbitrary);
            assert_eq!(ds_tris.len(), tris.len());
        }
        other => panic!("expected Slice, got {other:?}"),
    }

    // 2D axisymmetric revolved oblique cut plane
    let mut axi_proj = Project::demo();
    axi_proj.physics.kind = PhysicsKind::HeatTransfer;
    axi_proj.physics.solid.formulation = SolidFormulation::Axisymmetric2D;
    axi_proj.mesh.preset = MeshPreset::Coarser;
    axi_proj.geometry = vec![GeometryFeature {
        name: "Ann".into(),
        kind: GeometryKind::Box {
            width: "0.03".into(),
            depth: "0.005".into(),
            height: "0.05".into(),
        },
        position: ["0.035".into(), "0".into(), "0.025".into()],
        material: 0,
    }];
    let axi_params = axi_proj.param_map();
    let axi_mesh = generate_mesh(&axi_proj, &axi_params).unwrap();
    let axi_vals: Vec<f64> = axi_mesh.nodes.iter().map(|n| 300.0 + 100.0 * n[2]).collect();
    let axi_plane = ResolvedClipPlane::from_arbitrary(
        &ArbitraryPlaneDef {
            point: ["0".into(), "0".into(), "0.025".into()],
            normal: ["1".into(), "0".into(), "1".into()],
        },
        &axi_params,
    )
    .unwrap();
    let axi_tris = build_axisymmetric_revolved_slice_tris_plane(
        &axi_mesh,
        &axi_vals,
        None,
        360.0,
        24,
        axi_plane,
    );
    assert!(!axi_tris.is_empty(), "axisym revolved oblique slice must produce triangles");
    assert!(axi_tris.iter().all(|t| t.p.iter().all(|pt| {
        let p = DVec3::new(pt[0] as f64, pt[1] as f64, pt[2] as f64);
        (p.dot(axi_plane.normal) - axi_plane.d).abs() < 1e-4
    })));
}


#[test]
fn cutplane_custom_field_csv_and_nonlinear_probe_consistency() {
    use crate::model::{GeometryFeature, GeometryKind};
    let mut project = Project::demo();
    project.geometry = vec![GeometryFeature {
        name: "Box".into(),
        kind: GeometryKind::Box {
            width: "1".into(),
            depth: "1".into(),
            height: "1".into(),
        },
        position: ["0.5".into(), "0.5".into(), "0.5".into()],
        material: 0,
    }];
    project.mesh.preset = MeshPreset::Coarser;
    let params = project.param_map();
    let mesh = generate_mesh(&project, &params).unwrap();
    let values: Vec<f64> = mesh.nodes.iter().map(|n| 10.0 + 20.0 * n[0]).collect();
    let res = FieldResult::from_values(values, PhysicsKind::HeatTransfer).unwrap();
    let case = Arc::new(CaseSolution {
        mesh: mesh.clone(),
        features: Arc::new(crate::geometry::resolve_features(&project, &params).unwrap()),
        result: res,
        stats: crate::fem::SolveStats {
            iterations: 1,
            final_rel_residual: 0.0,
            initial_residual: 1.0,
            time_ms: 1.0,
            dof: mesh.nodes.len(),
            nnz: mesh.nodes.len(),
            dirichlet_nodes: 0,
            converged: true,
            max_iterations: 100,
            external: false,
            ..Default::default()
        },
        convergence: Vec::new(),
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::HeatTransfer,
        case_label: "稳态".into(),
        step_index: None,
        step_label: None,
    });

    // 1. CutPlane + custom_field + CSV export preserves custom label & empty unit, fails closed on mismatch
    project.results.plot_quantity = PlotQuantity::CustomExpression;
    project.results.custom_expr = "T^2".into();
    project.results.custom_expr_unit = String::default();
    let datasets = vec![
        DatasetDef {
            id: "dset1".into(),
            name: "Sol".into(),
            kind: DatasetKind::Solution { case_index: 0 },
        },
        DatasetDef {
            id: "cpl1".into(),
            name: "Diag".into(),
            kind: DatasetKind::CutPlane {
                source: "dset1".into(),
                axis: ClipAxis::X,
                offset: 0.0,
                mode: CutPlaneMode::Arbitrary,
                arbitrary: ArbitraryPlaneDef {
                    point: ["0.5".into(), "0.5".into(), "0.5".into()],
                    normal: ["1".into(), "0".into(), "0".into()],
                },
            },
        },
    ];
    let src = DatasetSource {
        cases: std::slice::from_ref(&case),
        fallback_mesh: Some(&mesh),
        sweep_parameter: None,
        axisym_revolve: None,
        custom_field: None,
        plot_quantity_ctx: Some((&project, PlotQuantity::CustomExpression)),
    };
    let resolved = evaluate_dataset("cpl1", &datasets, &src, &params).unwrap();
    // Verify ResolvedDataset::Slice synced result.values with T^2 (Major #4)
    if let ResolvedDataset::Slice { ref result, .. } = resolved {
        for (i, &v) in result.values.iter().enumerate() {
            let expected_v = case.result.values[i].powi(2);
            assert!((v - expected_v).abs() < 1e-6);
        }
    } else {
        panic!("expected ResolvedDataset::Slice");
    }
    let test_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("target"))
        .join("test_tmp");
    std::fs::create_dir_all(&test_dir).unwrap();
    let csv_path = test_dir.join(format!("cutplane_custom_{}.csv", std::process::id()));
    export_resolved_dataset_csv(&csv_path, &resolved).unwrap();
    let csv_text = std::fs::read_to_string(&csv_path).unwrap();
    let _ = std::fs::remove_file(&csv_path);
    assert_eq!(csv_text.lines().next().unwrap(), "x,y,z,T^2");
    // Verify numeric value on x=0.5 plane is (10 + 20*0.5)^2 = 400.0
    let first_data = csv_text.lines().nth(1).unwrap();
    let cols: Vec<f64> = first_data.split(',').map(|s| s.parse::<f64>().unwrap()).collect();
    assert!((cols[3] - 400.0).abs() < 1e-3, "unexpected slice CSV value: {first_data}");

    // Also verify non-empty custom unit header in CutPlane CSV
    project.results.custom_expr_unit = "K^2".into();
    let src_u = DatasetSource {
        cases: std::slice::from_ref(&case),
        fallback_mesh: Some(&mesh),
        sweep_parameter: None,
        axisym_revolve: None,
        custom_field: None,
        plot_quantity_ctx: Some((&project, PlotQuantity::CustomExpression)),
    };
    let resolved_u = evaluate_dataset("cpl1", &datasets, &src_u, &params).unwrap();
    let csv_path_u = test_dir.join(format!("cutplane_custom_unit_{}.csv", std::process::id()));
    export_resolved_dataset_csv(&csv_path_u, &resolved_u).unwrap();
    let csv_text_u = std::fs::read_to_string(&csv_path_u).unwrap();
    let _ = std::fs::remove_file(&csv_path_u);
    assert_eq!(csv_text_u.lines().next().unwrap(), "x,y,z,T^2_K^2");
    project.results.custom_expr_unit = String::default();

    // Node-count mismatch on custom_field fails closed instead of falling back to primary field.
    let bad_vals = vec![1.0; 2];
    let bad_src = DatasetSource {
        cases: std::slice::from_ref(&case),
        fallback_mesh: Some(&mesh),
        sweep_parameter: None,
        axisym_revolve: None,
        custom_field: Some((&bad_vals, "bad", "")),
        plot_quantity_ctx: None,
    };
    assert!(evaluate_dataset("cpl1", &datasets, &bad_src, &params).is_err());

    // 2. Nonlinear T^2 consistency: evaluate_probes_expression matches DerivedValueKind::PointProbe exactly
    let probe = ProbeDef {
        name: "p".into(),
        x: "0.37".into(),
        y: "0.5".into(),
        z: "0.5".into(),
    };
    let p_evals = evaluate_probes_expression(
        std::slice::from_ref(&probe),
        &case,
        &project,
        &params,
        "T^2",
    )
    .unwrap();
    let dv = DerivedValueDef {
        id: "dv_p".into(),
        name: "P".into(),
        kind: DerivedValueKind::PointProbe,
        domain: None,
        boundary: None,
        point: ["0.37".into(), "0.5".into(), "0.5".into()],
        expression: Some("T^2".into()),
        custom_unit: String::default(),
        filter_enabled: false,
        filter_expr: String::default(),
    };
    let dv_evals = evaluate_derived_values(std::slice::from_ref(&dv), &project, &params, &case);
    let expected = (10.0 + 20.0 * 0.37_f64).powi(2);
    assert!((p_evals[0].value.unwrap() - expected).abs() < 1e-6);
    assert!((p_evals[0].value.unwrap() - dv_evals[0].value.unwrap()).abs() < 1e-12);

    // 2b. Nonlinear T^2 consistency for compute_cut_line_expression
    let cut_def = CutLineDef {
        start: ["0".into(), "0.5".into(), "0.5".into()],
        end: ["1".into(), "0.5".into(), "0.5".into()],
        samples: 3,
    };
    let cut_res = compute_cut_line_expression(&cut_def, &case, &project, &params, "T^2").unwrap();
    assert_eq!(cut_res.points.len(), 3);
    assert!((cut_res.points[1][1] - 400.0).abs() < 1e-4);

    // 3. Normal-flip invariance on interior (x=0.5) AND both exterior coplanar boundaries (x=0.0, x=1.0)
    let tri_area = |tris: &[SurfaceTri]| -> f64 {
        tris.iter()
            .map(|t| {
                let a = DVec3::new(t.p[0][0] as f64, t.p[0][1] as f64, t.p[0][2] as f64);
                let b = DVec3::new(t.p[1][0] as f64, t.p[1][1] as f64, t.p[1][2] as f64);
                let c = DVec3::new(t.p[2][0] as f64, t.p[2][1] as f64, t.p[2][2] as f64);
                0.5 * (b - a).cross(c - a).length()
            })
            .sum()
    };
    for x_plane in [0.0, 0.5, 1.0] {
        let pl_pos = ResolvedClipPlane {
            normal: DVec3::X,
            d: x_plane,
            point: DVec3::new(x_plane, 0.5, 0.5),
        };
        let pl_neg = ResolvedClipPlane {
            normal: -DVec3::X,
            d: -x_plane,
            point: DVec3::new(x_plane, 0.5, 0.5),
        };
        let t_pos = build_slice_tris_plane(&mesh, &case.result.values, pl_pos);
        let t_neg = build_slice_tris_plane(&mesh, &case.result.values, pl_neg);
        assert_eq!(t_pos.len(), t_neg.len(), "normal-flip mismatch at x={x_plane}");
        assert!(!t_pos.is_empty(), "empty coplanar slice at x={x_plane}");
        let area_pos = tri_area(&t_pos);
        let area_neg = tri_area(&t_neg);
        assert!((area_pos - 1.0).abs() < 1e-4, "expected area 1.0 at x={x_plane}, got {area_pos}");
        assert!((area_neg - 1.0).abs() < 1e-4, "expected area 1.0 at x={x_plane}, got {area_neg}");
    }

    // 3b. ResolvedClipPlane::from_arbitrary edge cases (tiny/overflow normal, non-finite d, oversized expr)
    let tiny_n = ArbitraryPlaneDef {
        point: ["0".into(), "0".into(), "0".into()],
        normal: ["1e-20".into(), "0".into(), "0".into()],
    };
    assert!(ResolvedClipPlane::from_arbitrary(&tiny_n, &params).is_err());
    let overflow_n = ArbitraryPlaneDef {
        point: ["0".into(), "0".into(), "0".into()],
        normal: ["1e200".into(), "1e200".into(), "0".into()],
    };
    assert!(ResolvedClipPlane::from_arbitrary(&overflow_n, &params).is_err());
    let nonfinite_d = ArbitraryPlaneDef {
        point: ["1.5e308".into(), "1.5e308".into(), "0".into()],
        normal: ["1".into(), "1".into(), "0".into()],
    };
    assert!(ResolvedClipPlane::from_arbitrary(&nonfinite_d, &params).is_err());
    let mut nan_params = params.clone();
    nan_params.insert("nan_p".into(), f64::NAN);
    let nan_plane = ArbitraryPlaneDef {
        point: ["nan_p".into(), "0".into(), "0".into()],
        normal: ["1".into(), "0".into(), "0".into()],
    };
    assert!(ResolvedClipPlane::from_arbitrary(&nan_plane, &nan_params).is_err());
    let too_long = ArbitraryPlaneDef {
        point: ["1+".repeat(70) + "0", "0".into(), "0".into()],
        normal: ["1".into(), "0".into(), "0".into()],
    };
    assert!(ResolvedClipPlane::from_arbitrary(&too_long, &params).is_err());

    // 3c. VolumeMax/VolumeMin/SurfaceMax/SurfaceMin fail closed on partial NaN
    let mut nan_case = (*case).clone();
    nan_case.result.values[0] = f64::NAN;
    let nan_case = Arc::new(nan_case);
    for kind in [
        DerivedValueKind::VolumeMax,
        DerivedValueKind::VolumeMin,
        DerivedValueKind::SurfaceMax,
        DerivedValueKind::SurfaceMin,
    ] {
        let dv_nan = DerivedValueDef {
            id: "dv_nan".into(),
            name: "NanCheck".into(),
            kind,
            domain: None,
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::default(),
            filter_enabled: false,
            filter_expr: String::default(),
        };
        let evs = evaluate_derived_values(std::slice::from_ref(&dv_nan), &project, &params, &nan_case);
        assert!(evs[0].value.is_none(), "{kind:?} should fail closed on partial NaN");
        assert!(evs[0].message.is_some());
    }

    // 4. Scoped surface derived value does not fail on out-of-boundary division by zero (x == 0)
    let target_bid = mesh
        .boundary_faces
        .iter()
        .find(|f| f.tri.iter().all(|&ni| mesh.nodes[ni as usize][0] > 0.99))
        .unwrap()
        .boundary_id;
    let dv_scoped = DerivedValueDef {
        id: "dv_sc".into(),
        name: "Scoped".into(),
        kind: DerivedValueKind::SurfaceAverage,
        domain: None,
        boundary: Some(target_bid),
        point: ["0".into(), "0".into(), "0".into()],
        expression: Some("T / x".into()),
        custom_unit: "K/m".into(),
        filter_enabled: false,
        filter_expr: String::default(),
    };
    let sc_evals =
        evaluate_derived_values(std::slice::from_ref(&dv_scoped), &project, &params, &case);
    assert!(
        sc_evals[0].value.is_some(),
        "expected scoped surface average to succeed without evaluating x==0 nodes, got {:?}",
        sc_evals[0].message
    );
    assert!((sc_evals[0].value.unwrap() - 30.0).abs() < 1e-4);

    // 5. Axisymmetric 2*pi*r volume integral with custom expression referencing T
    project.physics.heat.axisymmetric = true;
    let dv_ax = DerivedValueDef {
        id: "dv_ax".into(),
        name: "AxisymT".into(),
        kind: DerivedValueKind::VolumeIntegral,
        domain: None,
        boundary: None,
        point: ["0".into(), "0".into(), "0".into()],
        expression: Some("T".into()),
        custom_unit: "K*m^3".into(),
        filter_enabled: false,
        filter_expr: String::default(),
    };
    let ax_evals = evaluate_derived_values(std::slice::from_ref(&dv_ax), &project, &params, &case);
    // Integral of (10 + 20*r) * 2*pi*r dr dz over r in [0,1], z in [0,1] = 2*pi*(10/2 + 20/3) = 2*pi*(35/3)
    let expected_ax = 2.0 * std::f64::consts::PI * (35.0 / 3.0);
    let got_ax = ax_evals[0].value.unwrap();
    assert!(
        (got_ax - expected_ax).abs() / expected_ax < 0.03,
        "axisymmetric integral of T: got {got_ax}, expected {expected_ax}"
    );

    // 6. OpenFOAM & CalculiX transient labels expose `t`, while bare stationary sweep `t = 0.25` does not
    let mut of_case = (*case).clone();
    of_case.case_label = "t = 2.5000e-01 s (OpenFOAM)".into();
    of_case.param_value = Some(0.25);
    let of_vals = evaluate_nodal_expression(&of_case, &project, &params, "t * 4").unwrap();
    assert!((of_vals[0] - 1.0).abs() < 1e-12);
    of_case.case_label = "CalculiX t = 0.25 s".into();
    let ccx_vals = evaluate_nodal_expression(&of_case, &project, &params, "t * 4").unwrap();
    assert!((ccx_vals[0] - 1.0).abs() < 1e-12);
    of_case.case_label = "t = 0.25".into();
    assert!(evaluate_nodal_expression(&of_case, &project, &params, "t * 4").is_err());

    // 7. Untracked slice_tet_by_plane emits positive-side coplanar face and skips NaN coords
    let mut untracked_out = Vec::new();
    let plane_x0 = ResolvedClipPlane { point: DVec3::ZERO, normal: DVec3::X, d: 0.0 };
    fields::slice_tet_by_plane(
        [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(0.0, 0.0, 1.0),
            DVec3::new(1.0, 0.0, 0.0),
        ],
        [1.0, 2.0, 3.0, 4.0],
        plane_x0,
        0,
        &mut untracked_out,
    );
    assert_eq!(untracked_out.len(), 1);
    let mut nan_out = Vec::new();
    fields::slice_tet_by_plane(
        [
            DVec3::new(f64::NAN, 0.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(0.0, 0.0, 1.0),
            DVec3::new(1.0, 0.0, 0.0),
        ],
        [1.0, 2.0, 3.0, 4.0],
        plane_x0,
        0,
        &mut nan_out,
    );
    assert!(nan_out.is_empty());

    // 8. CutLine3D dataset keeps raw field_label separate from unit (no duplicate [unit])
    let cl_datasets = vec![
        DatasetDef {
            id: "dset1".into(),
            name: "解 1".into(),
            kind: DatasetKind::Solution { case_index: 0 },
        },
        DatasetDef {
            id: "cl1".into(),
            name: "截线 1".into(),
            kind: DatasetKind::CutLine3D {
                source: "dset1".into(),
                cut_line: CutLineDef {
                    start: ["0.0".into(), "0.5".into(), "0.5".into()],
                    end: ["1.0".into(), "0.5".into(), "0.5".into()],
                    samples: 5,
                },
            },
        },
    ];
    project.results.custom_expr = "T - 273.15".into();
    project.results.custom_expr_unit = "°C".into();
    let cl_src = DatasetSource {
        cases: std::slice::from_ref(&case),
        fallback_mesh: Some(&mesh),
        sweep_parameter: None,
        axisym_revolve: None,
        custom_field: None,
        plot_quantity_ctx: Some((&project, PlotQuantity::CustomExpression)),
    };
    let cl_res = evaluate_dataset("cl1", &cl_datasets, &cl_src, &params).unwrap();
    if let ResolvedDataset::CutLine { unit, field_label, .. } = cl_res {
        assert_eq!(unit, "°C");
        assert_eq!(field_label, "T - 273.15");
    } else {
        panic!("expected ResolvedDataset::CutLine");
    }

    // 9. MATC spatial translation enforces AST depth limit consistently with eval_ast
    let deep_expr = format!("x{}", " + 1".repeat(140));
    let deep_ast = crate::expr::parse(&deep_expr).unwrap();
    assert!(crate::sif::expr_to_matc(&deep_ast, &params).is_err());
}

#[test]
fn conditional_filter_3d_surface_slice_deformed_and_fail_closed() {
    use crate::fem::{CaseSolution, FieldResult, SolveStats};
    use crate::geometry::resolve_features;
    use crate::mesh::generate_mesh;
    use crate::model::{ArbitraryPlaneDef, GeometryFeature, GeometryKind, MeshPreset, PhysicsKind, Project};
    use std::sync::Arc;

    let mut proj = Project::blank();
    proj.mesh.preset = MeshPreset::Coarser;
    proj.geometry = vec![GeometryFeature {
        name: "Block".into(),
        kind: GeometryKind::Box {
            width: "1.0".into(), depth: "0.2".into(), height: "0.2".into(),
        },
        position: ["0.5".into(), "0.1".into(), "0.1".into()],
        material: 0,
    }];
    let params = crate::model::evaluate_project_parameters(&proj).0;
    let feats = resolve_features(&proj, &params).unwrap();
    let mesh = generate_mesh(&proj, &params).unwrap();
    // Linear field T(x) = 300 + 100 * x on x in [0, 1]
    let values: Vec<f64> = mesh.nodes.iter().map(|p| 300.0 + 100.0 * p[0]).collect();
    let disp: Vec<[f64; 3]> = vec![[0.5, 0.0, 0.0]; mesh.nodes.len()];
    let mut fr = FieldResult::from_values(values.clone(), PhysicsKind::HeatTransfer).unwrap();
    fr.displacement = Some(Arc::new(disp.clone()));
    let case = CaseSolution {
        case_label: "test".into(),
        step_index: None,
        step_label: None,
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::HeatTransfer,
        mesh: mesh.clone(),
        features: Arc::new(feats.clone()),
        result: fr,
        stats: SolveStats {
            iterations: 1,
            initial_residual: 0.0,
            final_rel_residual: 0.0,
            time_ms: 1.0,
            dof: mesh.nodes.len(),
            nnz: mesh.nodes.len(),
            dirichlet_nodes: 0,
            converged: true,
            max_iterations: 100,
            external: false,
            ..Default::default()
        },
        convergence: Vec::new(),
    };

    // 1. Undeformed 3D surface filtering + colorbar rescaling
    let surf_tris = mesh.surface_tris(&feats, Some(&values));
    let (kept, stats) = filter_tris_by_expression(
        &surf_tris,
        &case,
        &proj,
        &params,
        "x > 0.5",
        false,
        None,
    )
    .unwrap();
    assert!(stats.kept > 0 && stats.kept < stats.total);
    for t in &kept {
        let cx = (t.p[0][0] + t.p[1][0] + t.p[2][0]) as f64 / 3.0;
        assert!(cx > 0.5 - 1e-5, "filtered centroid x={cx} should be > 0.5");
    }
    let (lo, hi) = tris_scalar_minmax(&kept).unwrap();
    assert!(
        lo >= 335.0 && hi <= 400.1,
        "rescaled range ({lo}, {hi}) should reflect x > 0.5"
    );

    // 2. Arbitrary oblique slice filtering
    let plane = ResolvedClipPlane::from_arbitrary(
        &ArbitraryPlaneDef {
            point: ["0.5".into(), "0.1".into(), "0.1".into()],
            normal: ["0.3".into(), "1.0".into(), "0.0".into()],
        },
        &params,
    )
    .unwrap();
    let slice_tris = build_slice_tris_plane(&mesh, &values, plane);
    assert!(!slice_tris.is_empty());
    let (slice_kept, slice_stats) = filter_tris_by_expression(
        &slice_tris,
        &case,
        &proj,
        &params,
        "T > 350",
        false,
        None,
    )
    .unwrap();
    assert!(slice_stats.kept > 0 && slice_stats.kept < slice_stats.total);
    assert_eq!(slice_kept.len(), slice_stats.kept);

    // 3. Deformed mesh filtering maps deformed centroids back to undeformed material coords
    let def_tris = build_deformed_surface_tris(&mesh, &feats, &values, &disp, 1.0);
    let (def_kept, def_stats) = filter_tris_by_expression(
        &def_tris,
        &case,
        &proj,
        &params,
        "x < 0.5",
        false,
        Some((&disp, 1.0)),
    )
    .unwrap();
    assert!(def_stats.kept > 0 && def_stats.kept < def_stats.total);
    for t in &def_kept {
        let cx = (t.p[0][0] + t.p[1][0] + t.p[2][0]) as f64 / 3.0;
        assert!(
            cx < 1.0 + 1e-4,
            "deformed centroid x={cx} should map from undeformed x < 0.5"
        );
    }

    // 4. Empty hit returns 0 kept cleanly without error
    let (empty_kept, empty_stats) = filter_tris_by_expression(
        &surf_tris,
        &case,
        &proj,
        &params,
        "T > 99999",
        false,
        None,
    )
    .unwrap();
    assert!(empty_kept.is_empty());
    assert_eq!(empty_stats.kept, 0);
    assert_eq!(empty_stats.total, surf_tris.len());

    // 5. Empty expression when enabled & unavailable variable must fail closed
    assert!(filter_tris_by_expression(&surf_tris, &case, &proj, &params, "   ", false, None).is_err());
    assert!(filter_tris_by_expression(&surf_tris, &case, &proj, &params, "vm > 10", false, None).is_err());
    assert!(validate_filter_expression(&case, &proj, &params, "").is_err());
    assert!(validate_filter_expression(&case, &proj, &params, "vm > 10").is_err());
}

#[test]
fn conditional_filter_derived_values_analytical_axisym_scoped_singularity_and_empty() {
    use crate::fem::{CaseSolution, FieldResult, SolveStats};
    use crate::geometry::resolve_features;
    use crate::mesh::generate_mesh;
    use crate::model::{
        DerivedValueDef, DerivedValueKind, GeometryFeature, GeometryKind, MeshPreset, PhysicsKind,
        Project,
    };
    use std::sync::Arc;

    // 2D axisymmetric annular slab: r in [0.1, 0.3], y in [0, 0.05], z in [0, 1.0]
    let mut proj = Project::blank();
    proj.mesh.preset = MeshPreset::Normal;
    proj.physics.kind = PhysicsKind::HeatTransfer;
    proj.physics.heat.axisymmetric = true;
    proj.geometry = vec![GeometryFeature {
        name: "Annulus".into(),
        kind: GeometryKind::Box {
            width: "0.2".into(), depth: "0.05".into(), height: "1.0".into(),
        },
        position: ["0.2".into(), "0.025".into(), "0.5".into()],
        material: 0,
    }];
    let params = crate::model::evaluate_project_parameters(&proj).0;
    let feats = resolve_features(&proj, &params).unwrap();
    let mesh = generate_mesh(&proj, &params).unwrap();
    // T(r, z) = 300 + 100 * z
    let values: Vec<f64> = mesh.nodes.iter().map(|p| 300.0 + 100.0 * p[2]).collect();
    let case = CaseSolution {
        case_label: "axi".into(),
        step_index: None,
        step_label: None,
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::HeatTransfer,
        mesh: mesh.clone(),
        features: Arc::new(feats.clone()),
        result: FieldResult::from_values(values.clone(), PhysicsKind::HeatTransfer).unwrap(),
        stats: SolveStats {
            iterations: 1,
            initial_residual: 0.0,
            final_rel_residual: 0.0,
            time_ms: 1.0,
            dof: mesh.nodes.len(),
            nnz: mesh.nodes.len(),
            dirichlet_nodes: 0,
            converged: true,
            max_iterations: 100,
            external: false,
            ..Default::default()
        },
        convergence: Vec::new(),
    };

    // Revolved 3D view filtering
    let (rev_tris, _) = build_axisymmetric_revolved_tris(&mesh, &feats, &values, None, 270.0, 24);
    let (rev_kept, rev_stats) = filter_tris_by_expression(
        &rev_tris,
        &case,
        &proj,
        &params,
        "z > 0.5",
        true,
        None,
    )
    .unwrap();
    assert!(rev_stats.kept > 0 && rev_stats.kept < rev_stats.total);
    assert_eq!(rev_kept.len(), rev_stats.kept);
    for tri in &rev_kept {
        let cz = (tri.p[0][2] + tri.p[1][2] + tri.p[2][2]) as f64 / 3.0;
        assert!(cz > 0.5 - 1e-4, "kept revolved tri centroid z={cz} must satisfy z > 0.5");
    }

    let full_vol = std::f64::consts::PI * (0.3_f64.powi(2) - 0.1_f64.powi(2)) * 1.0;
    let defs = vec![
        DerivedValueDef {
            id: "dv_vol_avg".into(),
            name: "UpperHalfAvg".into(),
            kind: DerivedValueKind::VolumeAverage,
            domain: None,
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::default(),
            filter_enabled: true,
            filter_expr: "z > 0.5".into(),
        },
        DerivedValueDef {
            id: "dv_scoped_sing".into(),
            name: "ScopedSingularity".into(),
            kind: DerivedValueKind::VolumeAverage,
            domain: None,
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: Some("1 / z".into()),
            custom_unit: "1/m".into(),
            filter_enabled: true,
            filter_expr: "z > 0.5".into(),
        },
        DerivedValueDef {
            id: "dv_empty".into(),
            name: "EmptyHit".into(),
            kind: DerivedValueKind::VolumeIntegral,
            domain: None,
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::default(),
            filter_enabled: true,
            filter_expr: "T > 99999".into(),
        },
        DerivedValueDef {
            id: "dv_probe_miss".into(),
            name: "ProbeMiss".into(),
            kind: DerivedValueKind::PointProbe,
            domain: None,
            boundary: None,
            point: ["0.2".into(), "0.025".into(), "0.2".into()],
            expression: None,
            custom_unit: String::default(),
            filter_enabled: true,
            filter_expr: "z > 0.5".into(),
        },
    ];
    let evals = evaluate_derived_values(&defs, &proj, &params, &case);
    // 1. Axisymmetric upper half: volume ~ 0.5 * full_vol, avg(T) ~ 375 K
    let v_avg = evals[0].value.expect("filtered avg should succeed");
    let v_meas = evals[0].measure.expect("filtered measure should exist");
    assert!(
        (v_meas - 0.5 * full_vol).abs() < 0.08 * full_vol,
        "v_meas={v_meas} vs {}",
        0.5 * full_vol
    );
    assert!((v_avg - 375.0).abs() < 5.0, "v_avg={v_avg}");

    // 2. Scoped singularity (1/z with z > 0.5) must succeed without being poisoned by z = 0
    let v_sing = evals[1].value.expect("scoped singularity outside filter must succeed");
    assert!(v_sing.is_finite() && v_sing > 1.0 && v_sing < 2.0, "v_sing={v_sing}");

    // 3. Empty hit returns explicit diagnostic with measure=0.0, never NaN
    assert!(evals[2].value.is_none());
    assert_eq!(evals[2].measure, Some(0.0));
    assert!(evals[2]
        .message
        .as_deref()
        .unwrap_or("")
        .starts_with(EMPTY_FILTER_HIT_PREFIX));

    // 4. PointProbe failing filter returns explicit empty diagnostic (measure=None for 0D probe)
    assert!(evals[3].value.is_none());
    assert_eq!(evals[3].measure, None);
    assert!(evals[3]
        .message
        .as_deref()
        .unwrap_or("")
        .starts_with(EMPTY_FILTER_HIT_PREFIX));
}

#[test]
fn conditional_filter_round2_deformed_multi_tet_non_dyadic_nan_and_fail_closed_scopes() {
    use crate::fem::{CaseSolution, FieldResult, SolveStats};
    use crate::geometry::resolve_features;
    use crate::mesh::generate_mesh;
    use crate::model::{
        DerivedValueDef, DerivedValueKind, GeometryFeature, GeometryKind, MeshPreset, PhysicsKind,
        Project,
    };
    use std::sync::Arc;

    // Non-dyadic box [0, 0.6] x [0, 0.4] x [0, 0.3] to exercise f32 -> f64 boundary rounding
    let mut proj = Project::blank();
    proj.mesh.preset = MeshPreset::Normal;
    proj.physics.kind = PhysicsKind::HeatTransfer;
    proj.geometry = vec![GeometryFeature {
        name: "Block".into(),
        kind: GeometryKind::Box {
            width: "0.6".into(),
            depth: "0.4".into(),
            height: "0.3".into(),
        },
        position: ["0.3".into(), "0.2".into(), "0.15".into()],
        material: 0,
    }];
    let params = crate::model::evaluate_project_parameters(&proj).0;
    let feats = resolve_features(&proj, &params).unwrap();
    let mesh = generate_mesh(&proj, &params).unwrap();
    assert!(mesh.tets.len() > 20, "expected multi-tet mesh");

    // T(x) = 300 + 200 * x
    let values: Vec<f64> = mesh.nodes.iter().map(|p| 300.0 + 200.0 * p[0]).collect();
    let mut res = FieldResult::from_values(values.clone(), PhysicsKind::HeatTransfer).unwrap();
    // Uniform translation displacement u = (0.5, 0.25, -0.1) so deformed mesh is completely shifted
    let disp: Vec<[f64; 3]> = vec![[0.5, 0.25, -0.1]; mesh.nodes.len()];
    res.displacement = Some(Arc::new(disp.clone()));
    let case = CaseSolution {
        case_label: "r2".into(),
        step_index: None,
        step_label: None,
        param_value: None,
        param_values: Vec::new(),
        physics: PhysicsKind::HeatTransfer,
        mesh: mesh.clone(),
        features: Arc::new(feats.clone()),
        result: res,
        stats: SolveStats {
            iterations: 1,
            initial_residual: 0.0,
            final_rel_residual: 0.0,
            time_ms: 1.0,
            dof: mesh.nodes.len(),
            nnz: mesh.nodes.len(),
            dirichlet_nodes: 0,
            converged: true,
            max_iterations: 100,
            external: false,
            ..Default::default()
        },
        convergence: Vec::new(),
    };

    // 1. Non-dyadic boundary f32 rounding: filter "1" must retain 100% of surface triangles
    let surf_tris = mesh.surface_tris(&feats, Some(&values));
    let (all_kept, all_stats) =
        filter_tris_by_expression(&surf_tris, &case, &proj, &params, "1", false, None).unwrap();
    assert_eq!(all_stats.kept, surf_tris.len());
    assert_eq!(all_kept.len(), surf_tris.len());

    // 2. Multi-tet deformed inverse mapping must retain the exact same subset count as undeformed
    let (undef_kept, _) =
        filter_tris_by_expression(&surf_tris, &case, &proj, &params, "x < 0.3", false, None)
            .unwrap();
    let def_tris = build_deformed_surface_tris(&mesh, &feats, &values, &disp, 1.0);
    let (def_kept, _) = filter_tris_by_expression(
        &def_tris,
        &case,
        &proj,
        &params,
        "x < 0.3",
        false,
        Some((&disp, 1.0)),
    )
    .unwrap();
    assert_eq!(
        def_kept.len(),
        undef_kept.len(),
        "deformed multi-tet filter must retain the complete undeformed subset ({} vs {})",
        def_kept.len(),
        undef_kept.len()
    );
    for tri in &def_kept {
        let cx_def = (tri.p[0][0] + tri.p[1][0] + tri.p[2][0]) as f64 / 3.0;
        assert!(cx_def < 0.8 + 1e-3, "deformed cx={cx_def} should come from x < 0.3");
    }

    // 3. NaN / Inf filter expressions must fail closed
    assert!(filter_tris_by_expression(&surf_tris, &case, &proj, &params, "0 / 0", false, None).is_err());
    assert!(filter_tris_by_expression(&surf_tris, &case, &proj, &params, "1 / (x - x)", false, None).is_err());
    assert!(validate_filter_expression(&case, &proj, &params, "0 / 0").is_err());

    // 4. Invalid domain / boundary with filter_enabled must NOT return EMPTY_FILTER_HIT_PREFIX
    let defs = vec![
        DerivedValueDef {
            id: "bad_dom".into(),
            name: "BadDom".into(),
            kind: DerivedValueKind::VolumeAverage,
            domain: Some(99),
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::default(),
            filter_enabled: true,
            filter_expr: "T > 0".into(),
        },
        DerivedValueDef {
            id: "bad_bnd".into(),
            name: "BadBnd".into(),
            kind: DerivedValueKind::SurfaceAverage,
            domain: None,
            boundary: Some(999),
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::default(),
            filter_enabled: true,
            filter_expr: "T > 0".into(),
        },
        DerivedValueDef {
            id: "bad_bnd_var".into(),
            name: "BadBndVar".into(),
            kind: DerivedValueKind::SurfaceAverage,
            domain: None,
            boundary: Some(999),
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::default(),
            filter_enabled: true,
            filter_expr: "missing_var > 0".into(),
        },
        DerivedValueDef {
            id: "surf_ok".into(),
            name: "SurfHalf".into(),
            kind: DerivedValueKind::SurfaceAverage,
            domain: None,
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::default(),
            filter_enabled: true,
            filter_expr: "x > 0.3".into(),
        },
    ];
    let evals = evaluate_derived_values(&defs, &proj, &params, &case);
    for idx in 0..3 {
        assert!(evals[idx].value.is_none());
        let msg = evals[idx].message.as_deref().unwrap_or("");
        assert!(
            !msg.starts_with(EMPTY_FILTER_HIT_PREFIX),
            "def {} must preserve domain/boundary/var error, got: {msg}",
            defs[idx].id
        );
    }
    assert!(
        evals[2].message.as_deref().unwrap_or("").contains("条件过滤表达式错误"),
        "zero-candidate scope must still validate unknown variables, got: {:?}",
        evals[2].message
    );
    let surf_val = evals[3].value.expect("surface conditional filter should succeed");
    assert!(surf_val > 360.0 && surf_val <= 420.0 + 1e-6, "surf_val={surf_val}");

    // 5. Curved/oblique boundary slight outside hit projects inside via locate_nearest_within
    //    and lossless f64::to_string round-trips cleanly back into mesh.interpolate.
    let outside_eps = glam::DVec3::new(0.60000005, 0.2, 0.15);
    let (_, _, proj_pt) = mesh
        .locate_nearest_within(outside_eps, 1e-4)
        .expect("slightly outside boundary hit should snap onto nearest tet");
    let rt = glam::DVec3::new(
        proj_pt.x.to_string().parse::<f64>().unwrap(),
        proj_pt.y.to_string().parse::<f64>().unwrap(),
        proj_pt.z.to_string().parse::<f64>().unwrap(),
    );
    let interp = mesh
        .interpolate(&values, rt)
        .expect("lossless round-tripped projected probe must locate inside mesh");
    assert!((interp - 420.0).abs() < 1e-3, "interp={interp}");
}
