//! Compare native GGUF raw tokenization with published tokenizer JSON cases.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use nextora_engine::{
    gguf::{Gguf, Value},
    tokenizer::Tokenizer,
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufRead, BufReader, Read},
    path::PathBuf,
};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    /// Explicit validation-only rule selection, recorded alongside the source rule.
    #[arg(long)]
    pre_tokenizer_override: Option<String>,
    #[arg(long)]
    cases: PathBuf,
    #[arg(long)]
    report: PathBuf,
}
#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
    decoded: String,
}
fn hash(path: &PathBuf) -> Result<String> {
    let mut source = File::open(path)?;
    let mut hash = Sha256::new();
    let mut block = [0u8; 65536];
    loop {
        let n = source.read(&mut block)?;
        if n == 0 {
            break;
        }
        hash.update(&block[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}
fn main() -> Result<()> {
    let args = Args::parse();
    let mut source = Gguf::open(&args.model)?;
    let source_pre = source
        .meta
        .get("tokenizer.ggml.pre")
        .and_then(Value::as_str)
        .context("missing source pre-tokenizer")?
        .to_owned();
    if let Some(pre) = &args.pre_tokenizer_override {
        source
            .meta
            .insert("tokenizer.ggml.pre".to_owned(), Value::String(pre.clone()));
    }
    let tokenizer = Tokenizer::from_gguf(&source)?;
    let mut cases = 0usize;
    let mut encoding_errors = 0usize;
    let mut decoding_errors = 0usize;
    let mut examples = Vec::new();
    for line in BufReader::new(File::open(&args.cases)?).lines() {
        let line = line?;
        ensure!(line.len() <= 4 * 1024 * 1024, "reference case exceeds4MiB");
        let case: Case =
            serde_json::from_str(&line).with_context(|| format!("case{}", cases + 1))?;
        let ids = tokenizer.encode(&case.text)?;
        let decoded = tokenizer.decode(&case.ids)?;
        let encoding = ids != case.ids;
        let decoding = decoded != case.decoded;
        encoding_errors += usize::from(encoding);
        decoding_errors += usize::from(decoding);
        if (encoding || decoding) && examples.len() < 20 {
            examples.push(
                json!({"text":case.text,"expected_ids":case.ids,"native_ids":ids,
                "expected_decoded":case.decoded,"native_decoded":decoded}),
            );
        }
        cases += 1;
    }
    ensure!(cases > 0, "reference corpus is empty");
    let result = json!({"engine_version":env!("CARGO_PKG_VERSION"),
        "source_pre_tokenizer":source_pre,"pre_tokenizer":tokenizer.pre_tokenizer(),
        "pre_tokenizer_override":args.pre_tokenizer_override,
        "vocabulary_entries":tokenizer.vocab_size(),
        "cases":cases,"encoding_mismatches":encoding_errors,"decoding_mismatches":decoding_errors,
        "passed":encoding_errors==0&&decoding_errors==0,
        "cases_sha256":hash(&args.cases)?,"gguf_metadata_sha256":hash(&args.model)?,
        "automatic_bos_eos":false,"mismatch_examples":examples,
        "scope":"published full-vocabulary raw tokenizer parity; no model-weight inference"});
    std::fs::write(&args.report, serde_json::to_vec_pretty(&result)?)?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    ensure!(
        encoding_errors == 0 && decoding_errors == 0,
        "published/native tokenizer mismatch"
    );
    Ok(())
}
