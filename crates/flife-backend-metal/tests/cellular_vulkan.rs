//! Compare complete live checkpoints, including recurrent state and fields.
#![cfg(windows)]
use flife_backend_metal::cellular_device;
use flife_core::{CoreError, RunConfig, validate};
use flife_engine::{
    v3_world::V3World, v4_world::V4World, v5_world::V5World, v6_world::V6World, v7_world::V7World,
    v8_world::V8World,
};

macro_rules! check_world {
    ($test:ident,$preset:literal,$world:ident,$encode:ident) => {
        #[test]
        fn $test() {
            for api in ["vulkan", "dx12"] {
                let mut gpu = match cellular_device(api) {
                    Err(CoreError::MissingCapability { .. }) => continue,
                    result => result.expect("open"),
                };
                let mut cfg = RunConfig::from_toml(include_str!(concat!(
                    "../../../presets/",
                    $preset,
                    ".toml"
                )))
                .expect("preset");
                cfg.population.initial_count = 1024;
                cfg.population.maximum_count = 2048;
                let cfg = validate(cfg).expect("config");
                let mut reference = $world::new(cfg.clone()).expect("reference");
                let mut accelerated = $world::new(cfg).expect("candidate");
                for tick in 1..=8 {
                    let _ = reference.step().expect("CPU tick");
                    let _ = accelerated.step_with(&mut gpu).expect("GPU tick");
                    if tick == 1 || tick == 8 {
                        assert!(
                            reference.$encode() == accelerated.$encode(),
                            "checkpoint mismatch at {tick}"
                        );
                    }
                }
                assert!(gpu.as_ref().expect("GPU").evaluations() > 0);
            }
        }
    };
}
check_world!(v3, "biosphere-v3", V3World, encode_checkpoint_v4);
check_world!(v4, "genesis-v4", V4World, encode_checkpoint_v6);
check_world!(v5, "genesis-v5", V5World, encode_checkpoint_v7);
check_world!(v6, "protoplasm-v6", V6World, encode_checkpoint_v8);
check_world!(v7, "neural-kimchi-v7", V7World, encode_checkpoint_bytes);

#[test]
fn v8() {
    for api in ["vulkan", "dx12"] {
        let mut gpu = match cellular_device(api) {
            Err(CoreError::MissingCapability { .. }) => continue,
            result => result.expect("open"),
        };
        let mut cfg = RunConfig::from_toml(include_str!("../../../presets/organs-lamps-v8.toml"))
            .expect("preset");
        cfg.world.width = 64.0;
        cfg.world.height = 64.0;
        cfg.world.grid_width = 64;
        cfg.world.grid_height = 64;
        cfg.population.initial_count = 1024;
        cfg.population.maximum_count = 2048;
        let cfg = validate(cfg).expect("config");
        let mut reference = V8World::new(cfg.clone()).expect("reference");
        let mut accelerated = V8World::new(cfg).expect("candidate");
        for _ in 0..16 {
            assert_eq!(
                reference.step().expect("CPU tick"),
                accelerated.step_with(&mut gpu).expect("GPU tick")
            );
        }
        assert_eq!(reference.digest(), accelerated.digest());
        assert!(gpu.as_ref().expect("GPU").evaluations() > 0);
    }
}
