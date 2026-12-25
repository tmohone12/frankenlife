//! Headless Metal offscreen integration tests for the live V7/V6/V5/V4/V3 cellular Studio
//! viewport (`flife_studio::cellular_live`).

use std::num::NonZeroU32;
use std::path::PathBuf;

use flife_backend_metal::ControllerChoice;
use flife_core::{CoreError, ValidatedConfig};
use flife_manim::Look;
use flife_studio::Surface;
use flife_studio::cellular_live::{
    CellularColorMode, CellularFieldLayer, CellularKind, CellularStudioOptions,
    detect_cellular_input, run_cellular_studio,
};

#[expect(clippy::expect_used, reason = "test helper")]
fn check_backend(report: &flife_studio::cellular_live::CellularSessionReport, model: &str) {
    let api = if cfg!(windows) {
        if let Some(device) = flife_backend_metal::cellular_device("auto").expect("auto") {
            assert_eq!(report.device, device.device());
            device.api()
        } else {
            "cpu"
        }
    } else {
        "metal"
    };
    assert_eq!(report.backend, format!("{api}-{model}"));
    assert_eq!(report.renderer, api);
}

fn repo_preset(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../presets")
        .join(name)
}

#[test]
fn detect_cellular_input_distinguishes_v7_through_v3_and_v1() {
    assert_eq!(
        detect_cellular_input(&repo_preset("baffles-ecosystem-v7.toml")).expect("detect v7"),
        Some(CellularKind::V7Config)
    );
    assert_eq!(
        detect_cellular_input(&repo_preset("protoplasm-v6.toml")).expect("detect v6"),
        Some(CellularKind::V6Config)
    );
    assert_eq!(
        detect_cellular_input(&repo_preset("genesis-v5.toml")).expect("detect v5"),
        Some(CellularKind::V5Config)
    );
    assert_eq!(
        detect_cellular_input(&repo_preset("genesis-v4.toml")).expect("detect v4"),
        Some(CellularKind::V4Config)
    );
    assert_eq!(
        detect_cellular_input(&repo_preset("biosphere-v3.toml")).expect("detect v3"),
        Some(CellularKind::V3Config)
    );
    assert_eq!(
        detect_cellular_input(&repo_preset("reference-small-world.toml")).expect("detect v1"),
        None
    );

    // V4 field-layer cycle must only visit populated V4 planes (barriers -> energy -> morphogens).
    assert_eq!(
        CellularFieldLayer::BarriersOnly.next(true),
        CellularFieldLayer::Energy
    );
    assert_eq!(
        CellularFieldLayer::Energy.next(true),
        CellularFieldLayer::Morphogens
    );
    assert_eq!(
        CellularFieldLayer::Morphogens.next(true),
        CellularFieldLayer::BarriersOnly
    );
}

#[test]
fn cellular_studio_offscreen_runs_live_metal_v4_and_renders_non_empty_frames() {
    let preset = repo_preset("genesis-v4.toml");
    let opts = CellularStudioOptions {
        size: Some([512, 512]),
        resizable: false,
        run_on_open: true,
        controllers: ControllerChoice::Auto,
        look: Look::Sphere,
        surface: Surface::Offscreen {
            scale: NonZeroU32::new(1).expect("1"),
        },
        offscreen_seconds: Some(0.45),
        ab_switches: vec!["hidden=12".to_owned()],
        preparation_threads: None,
        quiet: true,
        ..CellularStudioOptions::default()
    };

    let report = match run_cellular_studio(&preset, CellularKind::V4Config, &opts) {
        Ok(r) => r,
        Err(CoreError::MissingCapability { .. }) => return, // Skip cleanly on non-Metal CI hosts
        Err(err) => panic!("V4 cellular studio offscreen failed: {err}"),
    };

    eprintln!(
        "[Studio V4 offscreen] backend={} device={} ticks={} pop={} frames={} non_black={:?} elapsed={:.2}s",
        report.backend,
        report.device,
        report.ticks_committed,
        report.final_population,
        report.frames_drawn,
        report.non_black_pixels,
        report.elapsed_seconds
    );
    assert_eq!(report.model, "field-ecology-v4");
    #[cfg(windows)]
    check_backend(&report, "v4");
    assert!(
        report.ticks_committed > 0,
        "V4 cellular studio must advance committed ticks on background worker"
    );
    assert!(
        report.frames_drawn > 0,
        "V4 cellular studio must render live Metal 3D frames"
    );
    assert!(
        report.final_population > 0,
        "V4 ecology must remain populated"
    );
    assert!(
        report.non_black_pixels.unwrap_or(0) > 1000,
        "Rendered Metal frame must contain visible colored organisms and HUD (got {:?})",
        report.non_black_pixels
    );
}

#[test]
fn cellular_studio_offscreen_runs_live_metal_v3_and_renders_non_empty_frames() {
    let preset = repo_preset("biosphere-v3.toml");
    let opts = CellularStudioOptions {
        size: Some([512, 512]),
        resizable: false,
        run_on_open: true,
        controllers: ControllerChoice::Auto,
        look: Look::Glow,
        surface: Surface::Offscreen {
            scale: NonZeroU32::new(1).expect("1"),
        },
        offscreen_seconds: Some(0.45),
        ab_switches: Vec::new(),
        preparation_threads: None,
        quiet: true,
        ..CellularStudioOptions::default()
    };

    let report = match run_cellular_studio(&preset, CellularKind::V3Config, &opts) {
        Ok(r) => r,
        Err(CoreError::MissingCapability { .. }) => return,
        Err(err) => panic!("V3 cellular studio offscreen failed: {err}"),
    };

    eprintln!(
        "[Studio V3 offscreen] backend={} device={} ticks={} pop={} frames={} non_black={:?} elapsed={:.2}s",
        report.backend,
        report.device,
        report.ticks_committed,
        report.final_population,
        report.frames_drawn,
        report.non_black_pixels,
        report.elapsed_seconds
    );
    assert_eq!(report.model, "field-ecology-v3");
    #[cfg(windows)]
    check_backend(&report, "v3");
    assert!(report.ticks_committed > 0);
    assert!(report.frames_drawn > 0);
    assert!(report.final_population > 0);
    assert!(report.non_black_pixels.unwrap_or(0) > 1000);
}

#[test]
fn cellular_studio_offscreen_runs_live_v7_and_renders_non_empty_frames() {
    let preset = repo_preset("baffles-ecosystem-v7.toml");
    let opts = CellularStudioOptions {
        size: Some([512, 512]),
        resizable: false,
        run_on_open: true,
        controllers: ControllerChoice::Auto,
        look: Look::Sphere,
        surface: Surface::Offscreen {
            scale: NonZeroU32::new(1).expect("1"),
        },
        offscreen_seconds: Some(0.50),
        ab_switches: vec!["k_pl=16.0".to_owned()],
        preparation_threads: None,
        quiet: true,
        ..CellularStudioOptions::default()
    };

    let report = match run_cellular_studio(&preset, CellularKind::V7Config, &opts) {
        Ok(r) => r,
        Err(CoreError::MissingCapability { .. }) if !cfg!(windows) => return,
        Err(err) => panic!("V7 cellular studio offscreen failed: {err}"),
    };

    eprintln!(
        "[Studio V7 offscreen] backend={} device={} ticks={} pop={} frames={} non_black={:?} elapsed={:.2}s",
        report.backend,
        report.device,
        report.ticks_committed,
        report.final_population,
        report.frames_drawn,
        report.non_black_pixels,
        report.elapsed_seconds
    );
    assert_eq!(report.model, "field-ecology-v7");
    check_backend(&report, "v7");
    assert!(
        report.ticks_committed > 0,
        "V7 cellular studio must advance committed ticks on background worker"
    );
    assert!(
        report.frames_drawn > 0,
        "V7 cellular studio must render live frames"
    );
    assert!(
        report.final_population > 0,
        "V7 ecology must remain populated"
    );
    assert!(
        report.non_black_pixels.unwrap_or(0) > 1000,
        "Rendered V7 Studio frame must contain visible organisms and HUD (got {:?})",
        report.non_black_pixels
    );

    // Also verify a widescreen raw view (beveled Voronoi on Metal).
    // (`Look::Raw` -> `V7RenderStyle::OrganicVoronoi`, `color_override`, `show_barriers_override`).
    let vor_opts = CellularStudioOptions {
        size: Some([640, 360]),
        look: Look::Raw,
        color_override: Some(CellularColorMode::Trophic),
        show_barriers_override: Some(true),
        offscreen_seconds: Some(0.35),
        ..opts
    };
    let vor_report = run_cellular_studio(&preset, CellularKind::V7Config, &vor_opts)
        .expect("V7 Studio widescreen offscreen must succeed");
    check_backend(&vor_report, "v7");
    assert!(vor_report.ticks_committed > 0);
    assert!(vor_report.frames_drawn > 0);
    assert!(vor_report.final_population > 0);
    assert!(
        vor_report.non_black_pixels.unwrap_or(0) > 1000,
        "Widescreen Studio frame must render visible cellular geometry (got {:?})",
        vor_report.non_black_pixels
    );
}

#[test]
fn cellular_studio_offscreen_runs_live_v6_and_renders_non_empty_frames() {
    let preset = repo_preset("protoplasm-v6.toml");
    let opts = CellularStudioOptions {
        size: Some([512, 512]),
        resizable: false,
        run_on_open: true,
        controllers: ControllerChoice::Auto,
        look: Look::Sphere,
        surface: Surface::Offscreen {
            scale: NonZeroU32::new(1).expect("1"),
        },
        offscreen_seconds: Some(0.45),
        quiet: true,
        ..CellularStudioOptions::default()
    };
    let report = match run_cellular_studio(&preset, CellularKind::V6Config, &opts) {
        Ok(r) => r,
        Err(CoreError::MissingCapability { .. }) if !cfg!(windows) => return,
        Err(err) => panic!("V6 cellular studio offscreen failed: {err}"),
    };
    assert_eq!(report.model, "field-ecology-v6");
    check_backend(&report, "v6");
    assert!(report.ticks_committed > 0);
    assert!(report.frames_drawn > 0);
    assert!(report.final_population > 0);
    assert!(report.non_black_pixels.unwrap_or(0) > 1000);
}

#[test]
fn cellular_studio_offscreen_runs_live_v5_and_renders_non_empty_frames() {
    let preset = repo_preset("genesis-v5.toml");
    let opts = CellularStudioOptions {
        size: Some([512, 512]),
        resizable: false,
        run_on_open: true,
        controllers: ControllerChoice::Auto,
        look: Look::Sphere,
        surface: Surface::Offscreen {
            scale: NonZeroU32::new(1).expect("1"),
        },
        offscreen_seconds: Some(0.45),
        quiet: true,
        ..CellularStudioOptions::default()
    };
    let report = match run_cellular_studio(&preset, CellularKind::V5Config, &opts) {
        Ok(r) => r,
        Err(CoreError::MissingCapability { .. }) if !cfg!(windows) => return,
        Err(err) => panic!("V5 cellular studio offscreen failed: {err}"),
    };
    assert_eq!(report.model, "field-ecology-v5");
    check_backend(&report, "v5");
    assert!(report.ticks_committed > 0);
    assert!(report.frames_drawn > 0);
    assert!(report.final_population > 0);
    assert!(report.non_black_pixels.unwrap_or(0) > 1000);
}

#[test]
fn every_preset_in_repo_validates_and_routes_cleanly() {
    let presets_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../presets");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&presets_dir)
        .expect("read presets/")
        .filter_map(|e| e.ok().map(|d| d.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("toml"))
        .collect();
    paths.sort();
    assert!(
        paths.len() >= 36,
        "expected at least 36 presets in presets/, found {}",
        paths.len()
    );
    for path in paths {
        let raw = std::fs::read_to_string(&path).expect("read preset TOML");
        let validated = ValidatedConfig::from_toml(&raw)
            .unwrap_or_else(|e| panic!("preset {} failed validation: {e}", path.display()));
        let model = validated.config().model.as_str();
        let detected = detect_cellular_input(&path)
            .unwrap_or_else(|e| panic!("preset {} failed detect: {e}", path.display()));
        let expected = if model.starts_with("field-ecology-v8") {
            Some(CellularKind::V8Config)
        } else if model.starts_with("field-ecology-v7") {
            Some(CellularKind::V7Config)
        } else if model.starts_with("field-ecology-v6") {
            Some(CellularKind::V6Config)
        } else if model.starts_with("field-ecology-v5") {
            Some(CellularKind::V5Config)
        } else if model.starts_with("field-ecology-v4") {
            Some(CellularKind::V4Config)
        } else if model.starts_with("field-ecology-v3") {
            Some(CellularKind::V3Config)
        } else {
            None
        };
        assert_eq!(
            detected,
            expected,
            "preset {} (model={model}) routed unexpectedly",
            path.display()
        );
    }
}

#[test]
#[cfg(windows)]
fn windows_v8_runs_and_draws_the_live_ecology() {
    let opts = CellularStudioOptions {
        size: Some([512, 512]),
        run_on_open: true,
        controllers: ControllerChoice::Auto,
        surface: Surface::Offscreen {
            scale: NonZeroU32::MIN,
        },
        offscreen_seconds: Some(0.6),
        ab_switches: [
            "world.width=64.0",
            "world.height=64.0",
            "world.grid_width=64",
            "world.grid_height=64",
            "population.initial_count=1024",
            "population.maximum_count=2048",
        ]
        .map(str::to_owned)
        .to_vec(),
        quiet: true,
        ..CellularStudioOptions::default()
    };
    let report = run_cellular_studio(
        &repo_preset("organs-lamps-v8.toml"),
        CellularKind::V8Config,
        &opts,
    )
    .expect("V8 studio");
    check_backend(&report, "v8");
    assert!(report.ticks_committed > 0);
    assert!(report.frames_drawn > 0);
    assert!(report.non_black_pixels.unwrap_or(0) > 1000);
}

#[test]
fn cellular_studio_refuses_zero_size_and_paused_offscreen_commits_zero_ticks() {
    let preset = repo_preset("genesis-v4.toml");
    let bad_opts = CellularStudioOptions {
        size: Some([0, 512]),
        surface: Surface::Offscreen {
            scale: NonZeroU32::new(1).expect("1"),
        },
        offscreen_seconds: Some(0.1),
        quiet: true,
        ..CellularStudioOptions::default()
    };
    let err = run_cellular_studio(&preset, CellularKind::V4Config, &bad_opts)
        .expect_err("zero width must be refused up front");
    assert!(matches!(err, CoreError::InvalidConfig(_)));

    let paused_opts = CellularStudioOptions {
        size: Some([256, 256]),
        run_on_open: false,
        controllers: ControllerChoice::Auto,
        surface: Surface::Offscreen {
            scale: NonZeroU32::new(1).expect("1"),
        },
        offscreen_seconds: Some(0.25),
        ab_switches: vec!["hidden=12".to_owned()],
        quiet: true,
        ..CellularStudioOptions::default()
    };
    let report = match run_cellular_studio(&preset, CellularKind::V4Config, &paused_opts) {
        Ok(r) => r,
        Err(CoreError::MissingCapability { .. }) => return,
        Err(err) => panic!("paused offscreen studio failed: {err}"),
    };
    assert_eq!(report.ticks_committed, 0);
    assert_eq!(report.final_tick, 0);
    assert!(report.frames_drawn > 0);
}
