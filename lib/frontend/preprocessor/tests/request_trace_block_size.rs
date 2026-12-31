// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Error;
use dynamo_frontend_protocols::openai::{
    chat_completions::NvCreateChatCompletionRequest, completions::NvCreateCompletionRequest,
};
use dynamo_frontend_protocols::worker::{
    llm_backend::BackendOutput, preprocessor::PreprocessedRequest,
};
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_preprocessor::OpenAIPreprocessor;
use dynamo_runtime::pipeline::{
    AsyncEngine, AsyncEngineContextProvider, Context, ManyOut, Operator, ResponseStream, SingleIn,
    async_trait,
};
use dynamo_runtime::protocols::annotated::Annotated;
use dynamo_telemetry::request_trace;
use futures::StreamExt;
use serde_json::json;
use tokio_util::sync::CancellationToken;

const KV_CACHE_BLOCK_SIZE: u32 = 512;

struct OneToken;

#[async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>
    for OneToken
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<BackendOutput>>, Error> {
        let output: BackendOutput = serde_json::from_value(json!({
            "token_ids": [1], "tokens": ["a"], "text": "a", "finish_reason": "stop",
        }))?;
        Ok(ResponseStream::new(
            Box::pin(futures::stream::iter([Annotated::from_data(output)])),
            request.context(),
        ))
    }
}

fn capture(setting: Option<&str>, expected: usize) {
    let dir = tempfile::tempdir().unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap());
    child
        .args([
            "--exact",
            "chat_and_completions",
            "--ignored",
            "--nocapture",
        ])
        .env("DYN_REQUEST_TRACE", "1")
        .env("DYN_REQUEST_TRACE_RECORDS", "request_end")
        .env("DYN_REQUEST_TRACE_SINKS", "file")
        .env("DYN_REQUEST_TRACE_FILE_PATH", dir.path().join("trace"))
        .env("EXPECTED_BLOCK_SIZE", expected.to_string())
        .env_remove("DYN_REQUEST_TRACE_BLOCK_SIZE");
    if let Some(value) = setting {
        child.env("DYN_REQUEST_TRACE_BLOCK_SIZE", value);
    }
    let output = child.output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{setting:?}: {stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn unset_uses_the_kv_cache_block_size() {
    capture(None, KV_CACHE_BLOCK_SIZE as usize);
}

#[test]
fn setting_changes_the_trace_block_size() {
    capture(Some("128"), 128);
}

#[test]
fn invalid_settings_keep_tracing_at_the_kv_cache_block_size() {
    for value in ["0", "-1", "abc"] {
        capture(Some(value), KV_CACHE_BLOCK_SIZE as usize);
    }
}

#[tokio::test]
#[ignore = "run by the other tests in a child process with the trace environment set"]
async fn chat_and_completions() {
    let expected: usize = std::env::var("EXPECTED_BLOCK_SIZE")
        .unwrap()
        .parse()
        .unwrap();
    request_trace::init_from_env_with_shutdown(CancellationToken::new())
        .await
        .unwrap();
    let mut records = request_trace::subscribe();

    let mut card =
        ModelDeploymentCard::load_from_disk("../llm/tests/data/sample-models/TinyLlama_v1.1", None)
            .unwrap();
    card.kv_cache_block_size = KV_CACHE_BLOCK_SIZE;
    let preprocessor = OpenAIPreprocessor::new(card).unwrap();
    let text = "one two three four ".repeat(400);

    let chat: NvCreateChatCompletionRequest = serde_json::from_value(json!({
        "model": "m", "stream": true, "messages": [{"role": "user", "content": text}],
    }))
    .unwrap();
    let stream = Operator::generate(
        preprocessor.as_ref(),
        Context::new(chat),
        Arc::new(OneToken),
    )
    .await
    .unwrap();
    stream.collect::<Vec<_>>().await;

    let completion: NvCreateCompletionRequest =
        serde_json::from_value(json!({"model": "m", "stream": true, "prompt": text})).unwrap();
    let stream = Operator::generate(
        preprocessor.as_ref(),
        Context::new(completion),
        Arc::new(OneToken),
    )
    .await
    .unwrap();
    stream.collect::<Vec<_>>().await;

    for endpoint in ["chat", "completions"] {
        let record = tokio::time::timeout(Duration::from_secs(10), records.recv())
            .await
            .unwrap()
            .unwrap();
        let replay = record.request.unwrap().replay.unwrap();
        assert!(
            replay.input_length > 1024,
            "{endpoint}: {}",
            replay.input_length
        );
        assert_eq!(replay.trace_block_size, expected, "{endpoint}");
        assert_eq!(
            replay.input_sequence_hashes.len(),
            replay.input_length.div_ceil(expected),
            "{endpoint}"
        );
    }
}
