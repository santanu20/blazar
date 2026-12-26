//! sglang engine lane argv tests: tool-call detector derivation from
//! the arch row against the parser names the installed engine admits
//! (upstream `auto` cannot see qwen2-family templates, and a parser
//! name upstream renames must not kill the spawn), and the base spawn
//! shape (forced loopback, served-model-name).
#![allow(non_snake_case)] // house test-naming: unit__subject__behavior

use blazar_core::profile::{CapacityStatus, Endpoint, Profile};
use blazar_core::store::ModelRow;
use blazar_runtime::engine_impl::sglang_argv;

/// Parser names sglang 1.0 admits (subset; `qwen` is its Qwen2.5 detector).
const SGLANG_ONE: &[&str] = &[
    "llama3",
    "mistral",
    "pythonic",
    "qwen",
    "qwen3_coder",
    "qwen4",
];
/// Parser names a pre-1.0 sglang admits (subset).
const SGLANG_PRE_ONE: &[&str] = &["llama3", "mistral", "pythonic", "qwen25", "qwen3_coder"];

fn model(arch: Option<&str>) -> ModelRow {
    ModelRow {
        name: "m".into(),
        repo: "o/r".into(),
        quant: "Q4_K_M".into(),
        path: "/models/m.d".into(),
        bytes: 1000,
        sha256: None,
        mmproj_path: None,
        components: vec![],
        shards: 1,
        arch: arch.map(str::to_string),
        params: None,
        ctx_train: None,
        pulled_at: 0,
        last_used_at: 0,

        license: None,
    }
}

fn profile() -> Profile {
    Profile {
        argv: Vec::new(),
        warnings: Vec::new(),
        ctx: 0,
        gpu: "auto",
        vram_mib: 0,
        kv_est_bytes: None,
        vram_overhead_bytes: 0,
        ctx_autofit: None,
        capacity: CapacityStatus::default(),
    }
}

fn endpoint() -> Endpoint {
    Endpoint::Tcp {
        host: "127.0.0.1".into(),
        port: 41809,
    }
}

fn argv(arch: Option<&str>, admitted: &[&str]) -> Vec<String> {
    let admitted: Vec<String> = admitted.iter().copied().map(str::to_string).collect();
    sglang_argv(&model(arch), &profile(), &endpoint(), Some(&admitted))
}

fn parser_value(argv: &[String]) -> String {
    let i = argv
        .iter()
        .position(|a| a == "--tool-call-parser")
        .expect("flag present");
    argv[i + 1].clone()
}

#[test]
fn unit__sglang_argv__base_shape_forced_loopback() {
    let argv = argv(Some("llama"), SGLANG_ONE);
    let host = argv
        .windows(2)
        .find(|w| w[0] == "--host")
        .map(|w| w[1].clone())
        .expect("host flag");
    assert_eq!(host, "127.0.0.1");
    assert!(
        argv.windows(2)
            .any(|w| w[0] == "--served-model-name" && w[1] == "m")
    );
}

#[test]
fn unit__sglang_argv__qwen2_family_takes_the_detector_sgl_1_0_admits() {
    for arch in ["qwen2", "Qwen2ForCausalLM", "Qwen2.5ForCausalLM"] {
        assert_eq!(
            parser_value(&argv(Some(arch), SGLANG_ONE)),
            "qwen",
            "{arch}"
        );
    }
}

#[test]
fn unit__sglang_argv__qwen2_family_keeps_qwen25_where_the_engine_admits_it() {
    for arch in ["qwen2", "Qwen2ForCausalLM", "Qwen2.5ForCausalLM"] {
        assert_eq!(
            parser_value(&argv(Some(arch), SGLANG_PRE_ONE)),
            "qwen25",
            "{arch}"
        );
    }
}

#[test]
fn unit__sglang_argv__qwen3_family_maps_to_qwen() {
    for arch in [
        "qwen3",
        "Qwen3ForCausalLM",
        "qwen35",
        "qwen3vl",
        "Qwen3_5ForConditionalGeneration",
    ] {
        assert_eq!(
            parser_value(&argv(Some(arch), SGLANG_ONE)),
            "qwen",
            "{arch}"
        );
    }
}

#[test]
fn unit__sglang_argv__qwen3_coder_maps_to_dedicated_detector() {
    for admitted in [SGLANG_ONE, SGLANG_PRE_ONE] {
        assert_eq!(
            parser_value(&argv(Some("qwen3coder"), admitted)),
            "qwen3_coder"
        );
        assert_eq!(
            parser_value(&argv(Some("qwen3_coder"), admitted)),
            "qwen3_coder"
        );
    }
}

#[test]
fn unit__sglang_argv__unknown_llama_none_keep_auto() {
    for arch in [Some("llama"), None, Some("GemmaForCausalLM"), Some("qwen")] {
        assert_eq!(parser_value(&argv(arch, SGLANG_ONE)), "auto", "{arch:?}");
    }
}

#[test]
fn unit__sglang_argv__unrecorded_parser_list_falls_back_to_auto() {
    let admitted = None;
    let argv = sglang_argv(
        &model(Some("Qwen2.5ForCausalLM")),
        &profile(),
        &endpoint(),
        admitted,
    );
    assert_eq!(parser_value(&argv), "auto");
}

#[test]
fn unit__sglang_argv__family_parser_missing_from_the_engine_falls_back_to_auto() {
    assert_eq!(
        parser_value(&argv(Some("Qwen2.5ForCausalLM"), &["llama3", "mistral"])),
        "auto"
    );
}

#[test]
fn unit__sglang_argv__tool_parser_emitted_exactly_once() {
    let argv = argv(Some("qwen2"), SGLANG_ONE);
    assert_eq!(
        argv.iter().filter(|a| *a == "--tool-call-parser").count(),
        1
    );
}
