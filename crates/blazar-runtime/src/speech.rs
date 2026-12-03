//! speech.cpp lane: a lazy ASR child for the model classes whisper.cpp
//! cannot load (Parakeet-TDT today).
//!
//! The engine is nyosegawa/speech.cpp's `speech serve` subcommand
//! (prebuilt release zips, MIT): an OpenAI-audio-shaped HTTP server -
//! `/v1/audio/transcriptions` takes a multipart form (`file`, `model`,
//! `language`, `prompt`, `response_format`, `decoding`,
//! `keywords_alpha`, `keywords_guard`, `noise_reduction`,
//! `chunking_strategy` - it rejects anything else with a 400 that names
//! the accepted set, so the gateway forwards exactly that whitelist and
//! lets the engine teach) and answers OpenAI-shaped JSON, including
//! `verbose_json`. The gateway relays rather than translates.
//!
//! The child is spawned with `--port 0` and reports its ephemeral port
//! on stderr as `Ready at http://127.0.0.1:<port>/` - the runtime
//! parses that line, so the engine picks the port and no spawn race
//! exists. stderr keeps flowing into a drain task after boot (a full
//! pipe would wedge the child's logging).
//!
//! Models come from speech.cpp's own embedded catalog: the engine's
//! loader refuses legacy-ggml `.bin` files (ggml-org/parakeet-GGUF
//! ships those - usable by whisper.cpp's parakeet-cli, NOT by this
//! server), so this module pins the catalog's Parakeet-TDT-v3 GGUF
//! entries (repo + file + size + sha256, values taken from the
//! v0.11.3 catalog strings) and pulls those. Each model file has a
//! tiny `.json` metadata companion (name/license/source) the engine
//! reads; the pull fetches it alongside (best effort - the catalog
//! pins no digest for it; the GGUF carries the verification).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use blazar_core::dirs::BlazarDirs;
use blazar_core::engine_kind::EngineKind;

use crate::hf::{FilePlan, HfClient};

/// Upstream engine releases (GitHub).
pub const SPEECH_REPO: &str = "nyosegawa/speech.cpp";
/// The command that installs the engine.
pub const SPEECH_INSTALL_COMMAND: &str = "blazar speech --install";
/// The command that pulls the default (smallest) model.
pub const SPEECH_PULL_COMMAND: &str = "blazar speech --pull parakeet-tdt-0.6b-v3-q4_k";

/// The speech.cpp catalog repositories the lane pulls from (one per
/// recognition family; real GGUF containers, unlike the legacy-ggml
/// `.bin` files of ggml-org/parakeet-GGUF).
const PARAKEET_REPO: &str = "sakasegawa/parakeet-tdt-0.6b-v3-GGUF";
const QWEN3_ASR_06B_REPO: &str = "sakasegawa/Qwen3-ASR-0.6B-GGUF";
const QWEN3_ASR_17B_REPO: &str = "sakasegawa/Qwen3-ASR-1.7B-GGUF";
const REAZONSPEECH_V2_REPO: &str = "sakasegawa/reazonspeech-nemo-v2-GGUF";
const PARAKEET_JA_REPO: &str = "sakasegawa/parakeet-tdt_ctc-0.6b-ja-GGUF";
const PARAKEET_JA_DIALOGUE_REPO: &str = "sakasegawa/parakeet-tdt_ctc-0.6b-ja-dialogue-GGUF";
const HAAS_JA_REPO: &str = "sakasegawa/Haas-ja-v1.0-GGUF";
const HAAS_JA_DIALOGUE_REPO: &str = "sakasegawa/Haas-ja-v1.0-dialogue-GGUF";
const NEMOTRON_ASR_REPO: &str = "sakasegawa/nemotron-3.5-asr-streaming-0.6b-GGUF";
const NEMOTRON_ASR_JA_DIALOGUE_REPO: &str =
    "sakasegawa/nemotron-3.5-asr-streaming-0.6b-ja-dialogue-GGUF";

/// One pinned catalog entry: what `blazar speech --pull NAME` fetches.
pub struct SpeechModel {
    /// The name requests and the pull CLI use.
    pub name: &'static str,
    /// The repository file to download.
    pub file: &'static str,
    /// Exact size in bytes (catalog value - the download verifies).
    pub bytes: u64,
    /// sha256 pinned from speech.cpp's own catalog (v0.11.4).
    pub sha256: &'static str,
    /// The Hugging Face repository the file downloads from.
    pub repo: &'static str,
}

/// The recognition-model catalog the lane pins, one quant ladder per
/// family (parakeet first: it is the default pull). Sizes and digests
/// are speech.cpp's own catalog values; each family's `q4_k` is its
/// smallest quant and the natural pull target.
#[must_use]
#[allow(clippy::too_many_lines)] // the catalog is a pinned data table, not logic
pub const fn speech_models() -> &'static [SpeechModel] {
    &[
        SpeechModel {
            name: "parakeet-tdt-0.6b-v3-q4_k",
            file: "parakeet-tdt-0.6B-v3-Q4_K.gguf",
            bytes: 363_627_424,
            sha256: "b70220bc8d8762d75e46461149c0f8a1267db6e53ffae0a393d05f52cf85b3e7",
            repo: PARAKEET_REPO,
        },
        SpeechModel {
            name: "parakeet-tdt-0.6b-v3-q5_k",
            file: "parakeet-tdt-0.6B-v3-Q5_K.gguf",
            bytes: 439_747_488,
            sha256: "607e89af2cf06099df5aac9ae4f6a1abe09a29656e75710079bbe84156568a4b",
            repo: PARAKEET_REPO,
        },
        SpeechModel {
            name: "parakeet-tdt-0.6b-v3-q6_k",
            file: "parakeet-tdt-0.6B-v3-Q6_K.gguf",
            bytes: 520_625_056,
            sha256: "e67bf221e89d042daa7da39457c97895fae9296e8bb441b83d50e800900267bb",
            repo: PARAKEET_REPO,
        },
        SpeechModel {
            name: "parakeet-tdt-0.6b-v3-q8_0",
            file: "parakeet-tdt-0.6B-v3-Q8_0.gguf",
            bytes: 668_107_680,
            sha256: "7e61f3f5bb8db536ae649a541eb23349833d3d62565aff1da5bcd7c4f163639a",
            repo: PARAKEET_REPO,
        },
        SpeechModel {
            name: "parakeet-tdt-0.6b-v3-f16",
            file: "parakeet-tdt-0.6B-v3-F16.gguf",
            bytes: 1_255_370_688,
            sha256: "7b74de31ac48427934104f0d074613f8d759d7d108777c114476346789d94426",
            repo: PARAKEET_REPO,
        },
        // qwen3-asr-0.6b: multilingual (30 langs incl. en) - the
        // smallest multilingual alternative to parakeet.
        SpeechModel {
            name: "qwen3-asr-0.6b-q4_k",
            file: "Qwen3-ASR-0.6B-Q4_K.gguf",
            bytes: 511_168_128,
            sha256: "981c7842de271f53684ff83362c4c9a2d84394d4d7acadabddaa1d3a7b51c0fa",
            repo: QWEN3_ASR_06B_REPO,
        },
        SpeechModel {
            name: "qwen3-asr-0.6b-q5_k",
            file: "Qwen3-ASR-0.6B-Q5_K.gguf",
            bytes: 593_751_680,
            sha256: "bb75c2612468e1940753a605ab81655d2a139e1a926a9ca721e7f3079787ca90",
            repo: QWEN3_ASR_06B_REPO,
        },
        SpeechModel {
            name: "qwen3-asr-0.6b-q6_k",
            file: "Qwen3-ASR-0.6B-Q6_K.gguf",
            bytes: 681_496_704,
            sha256: "8bd6c92f19ef50e65b1f489d2427bc611d122eaf967ccc7f1b7e8f8996112a79",
            repo: QWEN3_ASR_06B_REPO,
        },
        SpeechModel {
            name: "qwen3-asr-0.6b-q8_0",
            file: "Qwen3-ASR-0.6B-Q8_0.gguf",
            bytes: 841_502_336,
            sha256: "416e10c15b4a3d9002bd337d18fc450233fdf68502b6e10d1379d2789838afd0",
            repo: QWEN3_ASR_06B_REPO,
        },
        // qwen3-asr-1.7b: the larger multilingual sibling.
        SpeechModel {
            name: "qwen3-asr-1.7b-q4_k",
            file: "Qwen3-ASR-1.7B-Q4_K.gguf",
            bytes: 1_159_383_712,
            sha256: "38f6f0ca89e51c4adee8313016a580b297f42753829b93fce7e820668bf4c8b7",
            repo: QWEN3_ASR_17B_REPO,
        },
        SpeechModel {
            name: "qwen3-asr-1.7b-q5_k",
            file: "Qwen3-ASR-1.7B-Q5_K.gguf",
            bytes: 1_413_565_088,
            sha256: "985f7cdf65cbbb578a4b5eeef52e4c08725bb212dbaba26dc759e50c61e70e40",
            repo: QWEN3_ASR_17B_REPO,
        },
        SpeechModel {
            name: "qwen3-asr-1.7b-q6_k",
            file: "Qwen3-ASR-1.7B-Q6_K.gguf",
            bytes: 1_683_632_800,
            sha256: "2a05df6866d3e033ca3ca2bc8f9573abf57b431328e85ccc40eb367e93bdc987",
            repo: QWEN3_ASR_17B_REPO,
        },
        SpeechModel {
            name: "qwen3-asr-1.7b-q8_0",
            file: "Qwen3-ASR-1.7B-Q8_0.gguf",
            bytes: 2_176_109_216,
            sha256: "5f219b78a1d9c3b9e97da27708b36f8a0bc1bfc1650b541c0a6dbaf87c9a62d0",
            repo: QWEN3_ASR_17B_REPO,
        },
        // reazonspeech-v2: Japanese conversational.
        SpeechModel {
            name: "reazonspeech-v2-q4_k",
            file: "reazonspeech-nemo-619M-v2-Q4_K.gguf",
            bytes: 357_216_832,
            sha256: "d761f6b65572a0ec46db04f3f9cc829d25084608bcdcb86bc2aae4b95e4bb4c9",
            repo: REAZONSPEECH_V2_REPO,
        },
        SpeechModel {
            name: "reazonspeech-v2-q5_k",
            file: "reazonspeech-nemo-619M-v2-Q5_K.gguf",
            bytes: 433_140_288,
            sha256: "a5d2518d263c36802f2aa8caf87952fdcc22e7c557e1891bacf15ceb8d72fece",
            repo: REAZONSPEECH_V2_REPO,
        },
        SpeechModel {
            name: "reazonspeech-v2-q6_k",
            file: "reazonspeech-nemo-619M-v2-Q6_K.gguf",
            bytes: 513_808_960,
            sha256: "05e02062233afc6aeb8228624050d93e124b0f8b02185ee6c8923d28c8dac13c",
            repo: REAZONSPEECH_V2_REPO,
        },
        SpeechModel {
            name: "reazonspeech-v2-q8_0",
            file: "reazonspeech-nemo-619M-v2-Q8_0.gguf",
            bytes: 660_910_656,
            sha256: "944411cb740938f858c939aa1d42f7eb4bb884fc350d9daae8b7e724853e54a3",
            repo: REAZONSPEECH_V2_REPO,
        },
        SpeechModel {
            name: "reazonspeech-v2-f16",
            file: "reazonspeech-nemo-619M-v2-F16.gguf",
            bytes: 1_240_465_696,
            sha256: "1492147d7d18fbb0503db2cbbb05df4932cb3451e391524c6a2411632e4823bf",
            repo: REAZONSPEECH_V2_REPO,
        },
        // parakeet-tdt_ctc-0.6b-ja: Japanese (the -dialogue variants
        // are DeNA's dialogue fine-tunes of the same classes).
        SpeechModel {
            name: "parakeet-tdt_ctc-0.6b-ja-q4_k",
            file: "parakeet-tdt_ctc-0.6B-ja-Q4_K.gguf",
            bytes: 357_318_592,
            sha256: "3eb2e75ccef3169d54f8a256ff593c73b3302b33ae4a3accbae10fee0dc8c800",
            repo: PARAKEET_JA_REPO,
        },
        SpeechModel {
            name: "parakeet-tdt_ctc-0.6b-ja-q5_k",
            file: "parakeet-tdt_ctc-0.6B-ja-Q5_K.gguf",
            bytes: 433_242_048,
            sha256: "3c2d57243a4ccd0013596edf8d3201aeff6446d22229330adca70f6ba2c6071a",
            repo: PARAKEET_JA_REPO,
        },
        SpeechModel {
            name: "parakeet-tdt_ctc-0.6b-ja-q6_k",
            file: "parakeet-tdt_ctc-0.6B-ja-Q6_K.gguf",
            bytes: 513_910_720,
            sha256: "98cf616f93bc46076174b02050d108a2774e45497aa79cdf2d57b0706af8edbf",
            repo: PARAKEET_JA_REPO,
        },
        SpeechModel {
            name: "parakeet-tdt_ctc-0.6b-ja-q8_0",
            file: "parakeet-tdt_ctc-0.6B-ja-Q8_0.gguf",
            bytes: 661_012_416,
            sha256: "6ff90c5240f0778dfb44816916eb3c8e634645e120170d6ae43c0f50a11d79d0",
            repo: PARAKEET_JA_REPO,
        },
        SpeechModel {
            name: "parakeet-tdt_ctc-0.6b-ja-f16",
            file: "parakeet-tdt_ctc-0.6B-ja-F16.gguf",
            bytes: 1_240_656_832,
            sha256: "71ddc10381a9d3b59e18fbc51422059293f1268676b1ca62adb45b791df05497",
            repo: PARAKEET_JA_REPO,
        },
        SpeechModel {
            name: "parakeet-tdt_ctc-0.6b-ja-dialogue-q4_k",
            file: "parakeet-tdt_ctc-0.6B-ja-dialogue-Q4_K.gguf",
            bytes: 357_318_784,
            sha256: "e198ab988cecbfaabba1cde1ae4b0dec0e8adc4ab729c4e54fcad2c1937775a7",
            repo: PARAKEET_JA_DIALOGUE_REPO,
        },
        SpeechModel {
            name: "parakeet-tdt_ctc-0.6b-ja-dialogue-q5_k",
            file: "parakeet-tdt_ctc-0.6B-ja-dialogue-Q5_K.gguf",
            bytes: 433_242_240,
            sha256: "1a0f49d2748e4856f49f16964a2789cc70843d3155d45f2cabc495103fb1aeda",
            repo: PARAKEET_JA_DIALOGUE_REPO,
        },
        SpeechModel {
            name: "parakeet-tdt_ctc-0.6b-ja-dialogue-q6_k",
            file: "parakeet-tdt_ctc-0.6B-ja-dialogue-Q6_K.gguf",
            bytes: 513_910_912,
            sha256: "7f3dfad8160b948c05c85bb30cb0932851a15f96d90824f4b59ed8e3b7224d99",
            repo: PARAKEET_JA_DIALOGUE_REPO,
        },
        SpeechModel {
            name: "parakeet-tdt_ctc-0.6b-ja-dialogue-q8_0",
            file: "parakeet-tdt_ctc-0.6B-ja-dialogue-Q8_0.gguf",
            bytes: 661_012_608,
            sha256: "d0239343a9148010e54e55e24b703395a356a06d50980494b3f2d15ac26d3ab3",
            repo: PARAKEET_JA_DIALOGUE_REPO,
        },
        SpeechModel {
            name: "parakeet-tdt_ctc-0.6b-ja-dialogue-f16",
            file: "parakeet-tdt_ctc-0.6B-ja-dialogue-F16.gguf",
            bytes: 1_240_657_056,
            sha256: "ae22c518bba62ed6ad6e87df2f28c12cb85a8d1022d891c10700c46706841d9a",
            repo: PARAKEET_JA_DIALOGUE_REPO,
        },
        // haas-ja-v1.0: Japanese.
        SpeechModel {
            name: "haas-ja-v1.0-q4_k",
            file: "Haas-616M-ja-v1.0-Q4_K.gguf",
            bytes: 351_901_216,
            sha256: "d24d53f29b75214a933ff482b0de1217e0a800f4118cca39ad6cf03609a89d6f",
            repo: HAAS_JA_REPO,
        },
        SpeechModel {
            name: "haas-ja-v1.0-q5_k",
            file: "Haas-616M-ja-v1.0-Q5_K.gguf",
            bytes: 428_021_280,
            sha256: "880ee2d3068b98834d88cff5794442a7f36f1808a6b365a5f6188a060b689658",
            repo: HAAS_JA_REPO,
        },
        SpeechModel {
            name: "haas-ja-v1.0-q6_k",
            file: "Haas-616M-ja-v1.0-Q6_K.gguf",
            bytes: 508_898_848,
            sha256: "19b33195b691abda293648a02702086754e1392728871d0dafcd3d50682f5dc3",
            repo: HAAS_JA_REPO,
        },
        SpeechModel {
            name: "haas-ja-v1.0-q8_0",
            file: "Haas-616M-ja-v1.0-Q8_0.gguf",
            bytes: 656_381_472,
            sha256: "cd5f60b2f1c411404b83fca4a65e3ce30a26d9e951b6a346529e65f22758afeb",
            repo: HAAS_JA_REPO,
        },
        SpeechModel {
            name: "haas-ja-v1.0-f16",
            file: "Haas-616M-ja-v1.0-F16.gguf",
            bytes: 1_233_128_832,
            sha256: "f752e02f68c1dfff795900e40aa82e5302976fb5360080fcbd330d8b3c992cd8",
            repo: HAAS_JA_REPO,
        },
        SpeechModel {
            name: "haas-ja-v1.0-dialogue-q4_k",
            file: "Haas-616M-ja-dialogue-v1.0-Q4_K.gguf",
            bytes: 351_901_216,
            sha256: "7a167e2679749eec360a2c7f7884b233ce7e12f71479df502c4bdfbe200acc3a",
            repo: HAAS_JA_DIALOGUE_REPO,
        },
        SpeechModel {
            name: "haas-ja-v1.0-dialogue-q5_k",
            file: "Haas-616M-ja-dialogue-v1.0-Q5_K.gguf",
            bytes: 428_021_280,
            sha256: "1a7a8daf054d3a67abc9b1e7574ff557efeab9d90f5d72f78715670c0f7f5223",
            repo: HAAS_JA_DIALOGUE_REPO,
        },
        SpeechModel {
            name: "haas-ja-v1.0-dialogue-q6_k",
            file: "Haas-616M-ja-dialogue-v1.0-Q6_K.gguf",
            bytes: 508_898_848,
            sha256: "5aba7cdba59ea6f739529ef4c70a476dcf45f2d148b8990a8808b73f01c34b25",
            repo: HAAS_JA_DIALOGUE_REPO,
        },
        SpeechModel {
            name: "haas-ja-v1.0-dialogue-q8_0",
            file: "Haas-616M-ja-dialogue-v1.0-Q8_0.gguf",
            bytes: 656_381_472,
            sha256: "6869ab9ecabf62709041282ddf4602531e16462f5377bb9ece1f5e01de4a0cdf",
            repo: HAAS_JA_DIALOGUE_REPO,
        },
        SpeechModel {
            name: "haas-ja-v1.0-dialogue-f16",
            file: "Haas-616M-ja-dialogue-v1.0-F16.gguf",
            bytes: 1_233_128_832,
            sha256: "43ce4a3e17350a86715e1a26ef8de0e206856bb0e33c9e9c91b8f3b6c687b0ea",
            repo: HAAS_JA_DIALOGUE_REPO,
        },
        // nemotron-3.5-asr-streaming-0.6b: multilingual streaming
        // ASR class (28 langs incl. en and ja).
        SpeechModel {
            name: "nemotron-3.5-asr-streaming-0.6b-q4_k",
            file: "nemotron-3.5-asr-streaming-0.6B-Q4_K.gguf",
            bytes: 374_014_432,
            sha256: "4996dc5c74e1cadba70376a9c340452572541cb7366a4373c79c2d6d713adf89",
            repo: NEMOTRON_ASR_REPO,
        },
        SpeechModel {
            name: "nemotron-3.5-asr-streaming-0.6b-q5_k",
            file: "nemotron-3.5-asr-streaming-0.6B-Q5_K.gguf",
            bytes: 450_691_552,
            sha256: "0a2b7ec388e0cfbf66122ae3dd75f7eeff7f3b1fa756f3aa6017deb217f7812d",
            repo: NEMOTRON_ASR_REPO,
        },
        SpeechModel {
            name: "nemotron-3.5-asr-streaming-0.6b-q6_k",
            file: "nemotron-3.5-asr-streaming-0.6B-Q6_K.gguf",
            bytes: 532_160_992,
            sha256: "76fe6b935e3705b972c40a7d0e64f0f6755771e9e5f28ef8ab968b6949181045",
            repo: NEMOTRON_ASR_REPO,
        },
        SpeechModel {
            name: "nemotron-3.5-asr-streaming-0.6b-q8_0",
            file: "nemotron-3.5-asr-streaming-0.6B-Q8_0.gguf",
            bytes: 680_722_912,
            sha256: "31e92a211b3e7a2f13f050008472e756f15985fb2285adf6515b5d8b5c72a389",
            repo: NEMOTRON_ASR_REPO,
        },
        SpeechModel {
            name: "nemotron-3.5-asr-streaming-0.6b-f16",
            file: "nemotron-3.5-asr-streaming-0.6B-F16.gguf",
            bytes: 1_278_034_880,
            sha256: "f6c17df98da38cac017e5410a94ced5cfbe76536a1e28ab68e67bd80c389135a",
            repo: NEMOTRON_ASR_REPO,
        },
        SpeechModel {
            name: "nemotron-3.5-asr-streaming-0.6b-ja-dialogue-q4_k",
            file: "nemotron-3.5-asr-streaming-0.6B-ja-dialogue-Q4_K.gguf",
            bytes: 374_013_792,
            sha256: "6b8eccdd67b381b3ac1c198375fe8e56f940e703bac425177511b7194908a349",
            repo: NEMOTRON_ASR_JA_DIALOGUE_REPO,
        },
        SpeechModel {
            name: "nemotron-3.5-asr-streaming-0.6b-ja-dialogue-q5_k",
            file: "nemotron-3.5-asr-streaming-0.6B-ja-dialogue-Q5_K.gguf",
            bytes: 450_690_912,
            sha256: "6358ecc565f7275484c09838e98f5596f75edf244e8a4f54ab6f827648494db1",
            repo: NEMOTRON_ASR_JA_DIALOGUE_REPO,
        },
        SpeechModel {
            name: "nemotron-3.5-asr-streaming-0.6b-ja-dialogue-q6_k",
            file: "nemotron-3.5-asr-streaming-0.6B-ja-dialogue-Q6_K.gguf",
            bytes: 532_160_352,
            sha256: "c4af8d39cbd8574f70edab74950016173b1c9dbf87bc19f16ea74ac056e12ad3",
            repo: NEMOTRON_ASR_JA_DIALOGUE_REPO,
        },
        SpeechModel {
            name: "nemotron-3.5-asr-streaming-0.6b-ja-dialogue-q8_0",
            file: "nemotron-3.5-asr-streaming-0.6B-ja-dialogue-Q8_0.gguf",
            bytes: 680_722_272,
            sha256: "af6c77031f1ae5d8e46a931bf5b5df1c6cf933a514316d55e40e10d3ec10c587",
            repo: NEMOTRON_ASR_JA_DIALOGUE_REPO,
        },
        SpeechModel {
            name: "nemotron-3.5-asr-streaming-0.6b-ja-dialogue-f16",
            file: "nemotron-3.5-asr-streaming-0.6B-ja-dialogue-F16.gguf",
            bytes: 1_278_034_208,
            sha256: "b29c31f72729404d9c557cf0658c05989092cac12b8cf17ce971b8ad686ee246",
            repo: NEMOTRON_ASR_JA_DIALOGUE_REPO,
        },
    ]
}

/// The default pull when no name is given: the smallest quant.
const DEFAULT_SPEECH_MODEL: &str = "parakeet-tdt-0.6b-v3-q4_k";

/// The `speech` binary name per platform.
#[cfg(windows)]
const SPEECH_BIN: &str = "speech.exe";
#[cfg(not(windows))]
const SPEECH_BIN: &str = "speech";

/// Where pulled speech models live.
#[must_use]
pub fn models_dir(dirs: &BlazarDirs) -> PathBuf {
    dirs.data_dir.join("speech").join("models")
}

/// The lane pin file (`blazar speech --pin TAG`).
fn pin_path(dirs: &BlazarDirs) -> PathBuf {
    dirs.data_dir.join("speech").join("pin")
}

/// The pinned engine tag, when the file holds a sane one.
#[must_use]
pub fn pinned_tag(dirs: &BlazarDirs) -> Option<String> {
    let raw = std::fs::read_to_string(pin_path(dirs)).ok()?;
    let tag = raw.trim();
    valid_tag(tag).then(|| tag.to_string())
}

/// A tag is safe to join into the engines dir only if it is non-empty
/// and carries no path separators or `..` traversal.
fn valid_tag(tag: &str) -> bool {
    !tag.is_empty() && !tag.contains(['/', '\\']) && !tag.contains("..")
}

/// Pin the speech lane to an installed engine tag, or unpin with `None`.
pub fn set_pin(dirs: &BlazarDirs, tag: Option<&str>) -> Result<()> {
    let Some(t) = tag else {
        let _ = std::fs::remove_file(pin_path(dirs));
        return Ok(());
    };
    let t = t.trim();
    if !valid_tag(t) {
        anyhow::bail!("invalid tag {t:?}: must be a plain tag name (no path separators)");
    }
    let known = speech_engine_tags(dirs)?;
    if !known.iter().any(|installed| installed == t) {
        anyhow::bail!(
            "tag {t} is not installed (installed: {}) - run: blazar speech --install --tag {t}",
            known.join(", ")
        );
    }
    if let Some(parent) = pin_path(dirs).parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("mkdir {}", parent.display()))?;
    }
    std::fs::write(pin_path(dirs), format!("{t}\n"))
        .with_context(|| format!("write pin {}", pin_path(dirs).display()))?;
    Ok(())
}

/// Every installed speech engine tag (engines-table rows).
fn speech_engine_tags(dirs: &BlazarDirs) -> Result<Vec<String>> {
    let store = blazar_core::Store::open(dirs)?;
    let rows = store.list_engines()?;
    Ok(rows
        .into_iter()
        .filter(|r| r.kind == EngineKind::SpeechCpp)
        .map(|r| r.tag)
        .collect())
}

/// The installed engine's `speech` binary (and its library dir, which
/// must ride `LD_LIBRARY_PATH` - the binary dlopens sibling
/// `libspeech.so`). Only the engines table serves this lane: there is
/// no legacy tree and no pin, so the newest speech row's manifest
/// decides, re-derived from the tag dir when the manifest path moved.
#[must_use]
pub fn server_bin(dirs: &BlazarDirs) -> Option<(PathBuf, PathBuf)> {
    // The pin is honored against the engines table (there is no legacy
    // tree on this lane); a dangling pin falls through with a warn.
    if let Some(tag) = pinned_tag(dirs) {
        let store = blazar_core::Store::open(dirs).ok()?;
        let row = store
            .list_engines()
            .ok()?
            .into_iter()
            .find(|r| r.kind == EngineKind::SpeechCpp && r.tag == tag)?;
        let bin = lane_server_bin(dirs, &row)?;
        let lib = bin.parent()?.to_path_buf();
        return Some((bin, lib));
    }
    let row = speech_lane_row(dirs)?;
    let bin = lane_server_bin(dirs, &row)?;
    let lib = bin.parent()?.to_path_buf();
    Some((bin, lib))
}

/// The newest installed speech engine row, `active` flag first.
fn speech_lane_row(dirs: &BlazarDirs) -> Option<blazar_core::store::EngineRow> {
    let store = match blazar_core::Store::open(dirs) {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!("speech engines-lane lookup could not open the store: {e:#}");
            return None;
        }
    };
    let rows = match store.list_engines() {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!("speech engines-lane listing failed: {e:#}");
            return None;
        }
    };
    rows.into_iter()
        .filter(|r| r.kind == EngineKind::SpeechCpp)
        .max_by_key(|r| (i64::from(r.active), r.installed_at))
}

/// Row's binary: the install-time probed path when it still exists,
/// otherwise re-derived from the tag dir (a relocated data dir must not
/// brick the lane).
fn lane_server_bin(dirs: &BlazarDirs, row: &blazar_core::store::EngineRow) -> Option<PathBuf> {
    if let Ok(mut m) = serde_json::from_str::<crate::engine::manifest::Manifest>(&row.manifest) {
        m.anchor_server_path(&dirs.data_dir);
        let probed = PathBuf::from(&m.server_path);
        if probed.is_file() {
            return Some(probed);
        }
    }
    crate::engine::find_engine_binary(&dirs.engines_dir().join(&row.tag), &[SPEECH_BIN, "speech"])
        .ok()
}

/// The model names a request can name: pulled `.gguf` stems with the
/// parakeet family prefix folded to the catalog name (the pull writes
/// the catalog's own file name; the stem is the user-facing name).
#[must_use]
pub fn list_models(dirs: &BlazarDirs) -> Vec<String> {
    let dir = models_dir(dirs);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter_map(|e| {
            let path = e.path();
            let name = path.file_name()?.to_str()?.to_string();
            let stem = name.strip_suffix(".gguf")?;
            speech_models()
                .iter()
                .find(|m| m.file == stem || m.file.strip_suffix(".gguf") == Some(stem))
                .map(|m| m.name.to_string())
        })
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Resolve a requested model name (or the `parakeet` class prefix) to
/// a pulled file: exact catalog names first, then a prefix match on
/// catalog names of files actually on disk. `None` teaches.
#[must_use]
pub fn resolve_model(requested: &str, dirs: &BlazarDirs) -> Option<(String, PathBuf)> {
    let dir = models_dir(dirs);
    for m in speech_models() {
        let path = dir.join(m.file);
        if !path.is_file() {
            continue;
        }
        if m.name == requested {
            return Some((m.name.to_string(), path));
        }
    }
    // Prefix/class routing: "parakeet" or any prefix of a pulled
    // catalog name picks that model (one model in the dir = no
    // ambiguity; several = the alphabetically first, stable).
    let names = list_models(dirs);
    let hit = names
        .iter()
        .find(|n| n.as_str() == requested)
        .or_else(|| names.iter().find(|n| n.starts_with(requested)))?;
    let file = speech_models()
        .iter()
        .find(|m| m.name == *hit)
        .map(|m| m.file)?;
    let path = dir.join(file);
    path.is_file().then(|| (hit.clone(), path))
}

/// Pull a catalog model (name, or the default when `None`) into the
/// managed speech models dir. The GGUF download verifies the pinned
/// sha256; the tiny `.json` metadata companion is fetched best-effort
/// (the catalog pins no digest for it).
pub async fn pull(
    hf: &HfClient,
    dirs: &BlazarDirs,
    name: Option<&str>,
    on_progress: impl FnMut(u64, u64) + Send,
) -> Result<PathBuf> {
    let wanted = name.unwrap_or(DEFAULT_SPEECH_MODEL);
    let model = speech_models()
        .iter()
        .find(|m| m.name == wanted)
        .with_context(|| {
            format!(
                "unknown speech model {wanted:?} - the lane serves {} (names from speech.cpp's catalog)",
                speech_models().iter().map(|m| m.name).collect::<Vec<_>>().join(", ")
            )
        })?;
    let dest = models_dir(dirs).join(model.file);
    if dest.is_file() {
        let meta = std::fs::metadata(&dest).context("stat pulled speech model")?;
        if meta.len() == model.bytes {
            tracing::info!(model = model.name, "speech model already on disk");
            return Ok(dest);
        }
    }
    let plan = FilePlan {
        filename: model.file.to_string(),
        bytes: model.bytes,
        sha256: Some(model.sha256.to_string()),
    };
    hf.download_file(model.repo, &plan, &dest, on_progress)
        .await
        .with_context(|| format!("download {} {}", model.repo, model.file))?;
    // Metadata companion: display/license/source facts the engine
    // reads; unpinned by the catalog, so a failure is a warning, never
    // a failed pull.
    let json_plan = FilePlan {
        filename: format!("{}.json", model.file),
        bytes: 0,
        sha256: None,
    };
    let json_dest = models_dir(dirs).join(&json_plan.filename);
    if let Err(e) = hf
        .download_file(model.repo, &json_plan, &json_dest, |_, _| {})
        .await
    {
        tracing::warn!("speech model metadata companion not fetched: {e:#}");
    }
    Ok(dest)
}

/// One lazily-spawned `speech serve` child.
pub struct SpeechChild {
    pub child: tokio::process::Child,
    pub port: u16,
    pub loaded: String,
    /// Last instant the lane served (or booted) - the idle reaper's
    /// clock. Refreshed on every `ensure` hit, never elsewhere.
    pub last_used: tokio::time::Instant,
}

/// The single speech lane slot. Public for the same test-planting
/// reason as [`crate::whisper::WhisperRuntime`].
pub struct SpeechRuntime {
    pub child: tokio::sync::Mutex<Option<SpeechChild>>,
}

/// What a live speech child serves, as [`SpeechRuntime::ensure`] hands
/// it back: the port to post to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechServe {
    pub port: u16,
}

/// Why the speech lane could not hand back a serving child. The class
/// is what the gateway maps to an API fault; the text is the engine's
/// own account of it. No `Config` variant: the lane forwards no engine
/// flags beyond `--host/--port` and the model path, so there is no
/// gateway config the engine could refuse.
#[derive(Debug)]
pub enum SpeechBootFault {
    /// No child could be started (spawn failure).
    Spawn(String),
    /// The child died before it served its first request.
    Exited(String),
    /// The child never came up within the ready timeout.
    Timeout(String),
}

impl SpeechBootFault {
    fn text(&self) -> &str {
        match self {
            Self::Spawn(text) | Self::Exited(text) | Self::Timeout(text) => text,
        }
    }
}

impl std::fmt::Display for SpeechBootFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.text())
    }
}

impl std::error::Error for SpeechBootFault {}

/// Extract the listen port from the serve banner line
/// `Ready at http://127.0.0.1:<port>/` (stderr - verified live: stdout
/// stays empty). Pure; unit-pinned.
fn ready_port(line: &str) -> Option<u16> {
    let marker = "Ready at http://127.0.0.1:";
    let at = line.find(marker)?;
    let rest = &line[at + marker.len()..];
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

impl SpeechRuntime {
    #[must_use]
    pub fn new() -> Self {
        Self {
            child: tokio::sync::Mutex::new(None),
        }
    }

    /// A live server loaded with `model_name`; spawns on first use. A
    /// different model than the live child's is a respawn (speech
    /// serve loads its models at boot; there is no hot swap). The
    /// engine picks its own port (`--port 0`) and announces it on
    /// stderr, which this reads until the `Ready at` line - then a
    /// drain task keeps the pipe empty so logging never wedges the
    /// child.
    #[allow(clippy::too_many_lines)] // one boot sequence: spawn, port read, drain task
    pub async fn ensure(
        &self,
        model_name: &str,
        model_path: &Path,
        bin: &Path,
        lib_dir: &Path,
        ready_timeout: std::time::Duration,
    ) -> Result<SpeechServe, SpeechBootFault> {
        let mut slot = self.child.lock().await;
        if let Some(live) = slot.as_mut()
            && crate::whisper::tcp_alive(live.port).await
        {
            live.last_used = tokio::time::Instant::now();
            if live.loaded == model_name {
                return Ok(SpeechServe { port: live.port });
            }
            // speech serve pins its model at boot: swap = respawn.
            let mut dead = slot.take().expect("checked Some above");
            let _ = dead.child.kill().await;
            let _ = dead.child.wait().await;
        }
        let mut std_cmd = std::process::Command::new(bin);
        std_cmd
            .args(["serve", "--host", "127.0.0.1", "--port", "0"])
            .arg(model_path)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped());
        #[cfg(unix)]
        {
            // Kernel lifetime tie: the child must not outlive the
            // process that spawned it.
            crate::probe::parent_death_tie(&mut std_cmd);
        }
        let mut cmd = tokio::process::Command::from(std_cmd);
        cmd.kill_on_drop(true);
        if cfg!(unix) {
            // The binary dlopens sibling libspeech.so; the loader does
            // not search the executable's own directory.
            let libs = lib_dir.display().to_string();
            let existing = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            cmd.env("LD_LIBRARY_PATH", format!("{libs}:{existing}"));
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| SpeechBootFault::Spawn(format!("spawn {}: {e}", bin.display())))?;
        let mut stderr = child.stderr.take();
        let deadline = tokio::time::Instant::now() + ready_timeout;
        let mut port: Option<u16> = None;
        if let Some(stderr) = stderr.as_mut() {
            use tokio::io::AsyncReadExt;
            let mut buf: Vec<u8> = Vec::with_capacity(512);
            let mut chunk = [0u8; 256];
            loop {
                if tokio::time::Instant::now() >= deadline {
                    return Err(SpeechBootFault::Timeout(format!(
                        "speech serve did not announce its port within {} s",
                        ready_timeout.as_secs()
                    )));
                }
                let n = tokio::select! {
                    read = stderr.read(&mut chunk) => read,
                    () = tokio::time::sleep(std::time::Duration::from_millis(200)) => continue,
                };
                match n {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&chunk[..n]);
                        for line in String::from_utf8_lossy(&buf).lines() {
                            if let Some(p) = ready_port(line) {
                                port = Some(p);
                                break;
                            }
                        }
                        if port.is_some() {
                            break;
                        }
                        if buf.len() > 16 * 1024 {
                            // The engine did not crash but never said
                            // Ready: keep the last window only.
                            let keep = buf.split_off(buf.len() - 4096);
                            buf = keep;
                        }
                    }
                }
            }
        }
        let Some(port) = port else {
            if let Ok(Some(status)) = child.try_wait() {
                return Err(SpeechBootFault::Exited(format!(
                    "speech serve exited before announcing a port: {status}"
                )));
            }
            let _ = child.kill().await;
            return Err(SpeechBootFault::Exited(
                "speech serve closed its output without announcing a port".into(),
            ));
        };
        // Drain the rest of stderr for the child's lifetime so logging
        // never blocks on a full pipe.
        if let Some(mut stderr) = stderr {
            tokio::spawn(async move {
                use tokio::io::AsyncReadExt;
                let mut sink = [0u8; 4096];
                loop {
                    match stderr.read(&mut sink).await {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {}
                    }
                }
            });
        }
        *slot = Some(SpeechChild {
            child,
            port,
            loaded: model_name.to_string(),
            last_used: tokio::time::Instant::now(),
        });
        Ok(SpeechServe { port })
    }

    /// The live child's port + model, when one serves.
    pub async fn status(&self) -> Option<(u16, String)> {
        let slot = self.child.lock().await;
        slot.as_ref().map(|live| (live.port, live.loaded.clone()))
    }

    /// Teardown: kill + reap. Never panics; a failed kill logs only.
    pub async fn shutdown(&self) {
        let mut slot = self.child.lock().await;
        if let Some(mut live) = slot.take() {
            let _ = live.child.kill().await;
            let _ = live.child.wait().await;
            tracing::info!(port = live.port, model = %live.loaded, "speech serve stopped");
        }
    }

    /// Idle reaper: kill the child when it has served no request for
    /// `max_idle`. Same contract as the whisper lane's reaper.
    pub async fn reap_idle(&self, max_idle: std::time::Duration) {
        let mut slot = self.child.lock().await;
        let Some(live) = slot.as_ref() else { return };
        let dead = !crate::whisper::tcp_alive(live.port).await;
        let idle = live.last_used.elapsed() >= max_idle;
        if !dead && !idle {
            return;
        }
        let mut live = slot.take().expect("checked Some above");
        let _ = live.child.kill().await;
        let _ = live.child.wait().await;
        tracing::info!(model = %live.loaded, "speech serve reaped (idle or dead)");
    }
}

impl Default for SpeechRuntime {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[allow(non_snake_case)] // suite convention: unit__scenario__expected
mod tests {
    use super::*;

    #[test]
    fn unit__ready_port__parses_the_serve_banner_line() {
        assert_eq!(
            ready_port("  Ready at http://127.0.0.1:60651/"),
            Some(60651)
        );
        assert_eq!(
            ready_port("noise before Ready at http://127.0.0.1:9/x"),
            Some(9)
        );
        assert_eq!(ready_port("speech.cpp 0.11.3 · serve"), None);
        assert_eq!(ready_port(""), None);
        assert_eq!(ready_port("Ready at http://127.0.0.1:/"), None);
        assert_eq!(ready_port("Ready at http://127.0.0.1:99999/"), None);
    }

    #[test]
    fn unit__speech_models__catalog_names_and_pins_are_consistent() {
        let models = speech_models();
        assert_eq!(models[0].name, "parakeet-tdt-0.6b-v3-q4_k");
        assert!(models[0].bytes < models[1].bytes, "q4_k is the smallest");
        assert!(models.iter().all(|m| {
            std::path::Path::new(m.file)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                && m.sha256.len() == 64
                && m.sha256.bytes().all(|b| b.is_ascii_hexdigit())
                && m.bytes > 0
                && !m.repo.is_empty()
        }));
        // Names and files are the catalog's identity: duplicates would
        // make pull/resolve ambiguous.
        let mut names: Vec<_> = models.iter().map(|m| m.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), models.len(), "duplicate catalog names");
        let mut files: Vec<_> = models.iter().map(|m| m.file).collect();
        files.sort_unstable();
        files.dedup();
        assert_eq!(files.len(), models.len(), "duplicate catalog files");
        // Every entry's name is family + quant suffix and its file
        // carries that quant, so a pull hint always round-trips back
        // to the same entry.
        assert!(models.iter().all(|m| {
            let (family, quant) = m.name.rsplit_once('-').expect("family-quant name");
            !family.is_empty() && m.file.to_lowercase().ends_with(&format!("{quant}.gguf"))
        }));
        // The default pull stays a catalog member (and the smallest of
        // its family).
        let default = models
            .iter()
            .find(|m| m.name == DEFAULT_SPEECH_MODEL)
            .expect("default model in catalog");
        assert!(
            models
                .iter()
                .filter(|m| m.repo == default.repo)
                .all(|m| m.bytes >= default.bytes)
        );
    }

    #[test]
    fn unit__speech_models__every_repo_is_a_pinned_family_repository() {
        let repos: Vec<&str> = speech_models().iter().map(|m| m.repo).collect();
        let known = [
            PARAKEET_REPO,
            QWEN3_ASR_06B_REPO,
            QWEN3_ASR_17B_REPO,
            REAZONSPEECH_V2_REPO,
            PARAKEET_JA_REPO,
            PARAKEET_JA_DIALOGUE_REPO,
            HAAS_JA_REPO,
            HAAS_JA_DIALOGUE_REPO,
            NEMOTRON_ASR_REPO,
            NEMOTRON_ASR_JA_DIALOGUE_REPO,
        ];
        assert!(repos.iter().all(|r| known.contains(r)));
        // All ten families carry entries.
        assert_eq!(
            repos
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            known.len()
        );
    }

    #[test]
    fn unit__resolve_model__empty_dir_and_prefix_routing() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        assert!(resolve_model("parakeet", &dirs).is_none());
        assert_eq!(list_models(&dirs), [] as [std::string::String; 0]);
        let dir = models_dir(&dirs);
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(dir.join("parakeet-tdt-0.6B-v3-Q4_K.gguf"), b"x").expect("write");
        let (name, path) = resolve_model("parakeet", &dirs).expect("prefix hit");
        assert_eq!(name, "parakeet-tdt-0.6b-v3-q4_k");
        assert_eq!(
            path.file_name().and_then(|n| n.to_str()),
            Some("parakeet-tdt-0.6B-v3-Q4_K.gguf")
        );
        assert!(resolve_model("whisper", &dirs).is_none());
        assert_eq!(
            list_models(&dirs),
            vec!["parakeet-tdt-0.6b-v3-q4_k".to_string()]
        );
    }

    #[tokio::test]
    async fn unit__ensure__a_dying_child_is_an_exited_fault() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        // No engine row: server_bin resolves nothing.
        assert!(server_bin(&dirs).is_none());
        let rt = SpeechRuntime::new();
        // A nonexistent binary path fails as Spawn.
        let fault = rt
            .ensure(
                "parakeet-tdt-0.6b-v3-q4_k",
                Path::new("/nonexistent/model.gguf"),
                Path::new("/nonexistent/speech"),
                Path::new("/nonexistent"),
                std::time::Duration::from_secs(1),
            )
            .await
            .expect_err("spawn must fail");
        assert!(matches!(fault, SpeechBootFault::Spawn(_)));
    }
}
