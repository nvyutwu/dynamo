// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::pin::Pin;
use std::sync::Arc;

use dynamo_runtime::engine::{AsyncEngineContext, AsyncEngineContextProvider};
use dynamo_runtime::pipeline::Context;
use dynamo_runtime::protocols::annotated::Annotated;
use futures::{Stream, StreamExt};

use crate::request_trace::lifecycle::{self, ParkedRequestEnd, RequestOutcome};
use crate::request_trace::{
    AgentContextTraceState, ReplayOmittedReason, RequestReplayMetrics, RequestTraceMultimodal,
    SharedFinishReasonMetadata,
};
use dynamo_frontend_protocols::openai::{
    chat_completions::NvCreateChatCompletionStreamResponse, completions::NvCreateCompletionResponse,
};
use dynamo_frontend_protocols::request_state::tracker::RequestTracker;
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;

struct RequestTraceRequestEndState {
    request_tracker: Arc<RequestTracker>,
    replay_metrics: Option<Arc<RequestReplayMetrics>>,
    replay_omitted_reason: Option<ReplayOmittedReason>,
    multimodal: Option<RequestTraceMultimodal>,
    model: String,
    x_request_id: Option<String>,
}

pub struct RequestEndTraceState {
    agent: Option<AgentContextTraceState>,
    request: Option<RequestTraceRequestEndState>,
    request_id: String,
    request_context: Arc<dyn AsyncEngineContext>,
}

fn replay_omission(common_request: &PreprocessedRequest) -> Option<ReplayOmittedReason> {
    if common_request.prompt_embeds.is_some() {
        return Some(ReplayOmittedReason::PromptEmbeds);
    }
    if common_request.multi_modal_data.is_some() {
        return Some(ReplayOmittedReason::Multimodal);
    }
    if common_request.sampling_options.n.unwrap_or(1) > 1 {
        return Some(ReplayOmittedReason::MultipleChoices);
    }
    if common_request.sampling_options.best_of.unwrap_or(1) > 1 {
        return Some(ReplayOmittedReason::BestOf);
    }
    None
}

fn multimodal_summary(common_request: &PreprocessedRequest) -> Option<RequestTraceMultimodal> {
    let media = common_request.multi_modal_data.as_ref()?;
    let items_by_modality: std::collections::BTreeMap<String, u64> = media
        .iter()
        .map(|(modality, items)| (modality.clone(), items.len() as u64))
        .collect();
    Some(RequestTraceMultimodal {
        item_count: items_by_modality.values().sum(),
        items_by_modality,
        image_tokens: None,
    })
}

fn shared_replay_metrics(
    token_ids: &[dynamo_frontend_protocols::TokenIdType],
    trace_block_size: usize,
) -> Option<Arc<RequestReplayMetrics>> {
    if trace_block_size == 0 {
        return None;
    }
    super::replay_metrics(token_ids, trace_block_size).map(Arc::new)
}

pub fn build_request_end_trace_state(
    common_request: &PreprocessedRequest,
    tracker: &Option<Arc<RequestTracker>>,
    context: &Context<()>,
    trace_block_size: usize,
) -> Option<RequestEndTraceState> {
    build_request_end_trace_state_for_policy(
        common_request,
        tracker,
        context,
        trace_block_size,
        super::policy().emit_request_end_records(),
    )
}

fn build_request_end_trace_state_for_policy(
    common_request: &PreprocessedRequest,
    tracker: &Option<Arc<RequestTracker>>,
    context: &Context<()>,
    trace_block_size: usize,
    request_trace_enabled: bool,
) -> Option<RequestEndTraceState> {
    let has_agent_context = common_request.agent_context.is_some();

    if !request_trace_enabled {
        return None;
    }

    let request_id = context.id();
    let request_tracker = match tracker {
        Some(tracker) => tracker.clone(),
        None => {
            tracing::warn!(
                %request_id,
                "request trace skipped because the request tracker is unavailable"
            );
            return None;
        }
    };

    let (replay_metrics, replay_omitted_reason) = match replay_omission(common_request) {
        Some(reason) => (None, Some(reason)),
        None => match shared_replay_metrics(&common_request.token_ids, trace_block_size) {
            Some(metrics) => (Some(metrics), None),
            None => {
                tracing::warn!(
                    %request_id,
                    "request trace omits replay hashes because the KV cache block size is unavailable"
                );
                (None, Some(ReplayOmittedReason::BlockSizeUnavailable))
            }
        },
    };

    let model = common_request.model.clone();
    let x_request_id = super::x_request_id_from_context(context);
    let agent = has_agent_context
        .then(|| {
            super::build_agent_context_trace_state(
                common_request,
                tracker,
                context,
                model.clone(),
                x_request_id.clone(),
            )
        })
        .flatten();

    let request = RequestTraceRequestEndState {
        request_tracker,
        replay_metrics,
        replay_omitted_reason,
        multimodal: multimodal_summary(common_request),
        model,
        x_request_id,
    };

    lifecycle::trace_built(request_id);
    Some(RequestEndTraceState {
        agent,
        request: Some(request),
        request_id: request_id.to_string(),
        request_context: context.context(),
    })
}

impl RequestEndTraceState {
    pub fn set_image_tokens(&mut self, image_tokens: Option<usize>) {
        if let Some(multimodal) = self
            .request
            .as_mut()
            .and_then(|request| request.multimodal.as_mut())
        {
            multimodal.image_tokens = image_tokens.map(|tokens| tokens as u64);
        }
    }

    fn take_request_end(&mut self) -> Option<ParkedRequestEnd> {
        let request_state = self.request.take()?;
        let (agent_context, mut request) = match self.agent.take() {
            Some(agent_state) => {
                let (agent_context, request) =
                    super::request_metrics_from_agent_state(agent_state, self.request_id.clone());
                (Some(agent_context), request)
            }
            None => (
                None,
                super::request_metrics(
                    self.request_id.clone(),
                    request_state.x_request_id,
                    request_state.model,
                    Some(&request_state.request_tracker),
                ),
            ),
        };
        request.replay = request_state
            .replay_metrics
            .map(super::into_owned_replay_metrics);
        request.replay_omitted_reason = request_state.replay_omitted_reason;
        request.multimodal = request_state.multimodal;
        Some(ParkedRequestEnd {
            agent_context,
            request,
        })
    }

    fn finish(&mut self, fallback: Option<RequestOutcome>) {
        if let Some(parked) = self.take_request_end() {
            lifecycle::finish_trace(&self.request_id, parked, fallback);
        }
    }

    fn emit(&mut self) {
        self.finish(None);
    }
}

impl Drop for RequestEndTraceState {
    fn drop(&mut self) {
        let Some(request) = &self.request else {
            return;
        };
        request.request_tracker.record_finish_if_missing();
        let fallback = if self.request_context.is_killed() {
            RequestOutcome::cancelled()
        } else {
            RequestOutcome::error_without_type()
        };
        self.finish(Some(fallback));
    }
}

#[inline]
pub fn finish_reason_metadata_handle(
    trace_state: &Option<RequestEndTraceState>,
) -> Option<SharedFinishReasonMetadata> {
    trace_state
        .as_ref()
        .and_then(|state| state.agent.as_ref())
        .map(|state| state.finish_reason_metadata.clone())
}

fn wrap_request_end_stream<Resp>(
    stream: Pin<Box<dyn Stream<Item = Annotated<Resp>> + Send>>,
    trace_state: Option<RequestEndTraceState>,
) -> Pin<Box<dyn Stream<Item = Annotated<Resp>> + Send>>
where
    Resp: Send + 'static,
{
    let Some(mut trace_state) = trace_state else {
        return stream;
    };

    let (stream, done) = crate::stream::notify_on_completion(stream);
    tokio::spawn(async move {
        done.await;
        trace_state.emit();
    });
    stream
}

pub fn wrap_chat_request_end_stream(
    stream: Pin<Box<dyn Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send>>,
    trace_state: Option<RequestEndTraceState>,
) -> Pin<Box<dyn Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send>> {
    let Some(finish_reason_metadata) = finish_reason_metadata_handle(&trace_state) else {
        return wrap_request_end_stream(stream, trace_state);
    };

    let stream = stream.map(move |response| {
        super::record_chat_finish_reason_metadata(&finish_reason_metadata, &response);
        response
    });
    wrap_request_end_stream(Box::pin(stream), trace_state)
}

pub fn wrap_completion_request_end_stream(
    stream: Pin<Box<dyn Stream<Item = Annotated<NvCreateCompletionResponse>> + Send>>,
    trace_state: Option<RequestEndTraceState>,
) -> Pin<Box<dyn Stream<Item = Annotated<NvCreateCompletionResponse>> + Send>> {
    let Some(finish_reason_metadata) = finish_reason_metadata_handle(&trace_state) else {
        return wrap_request_end_stream(stream, trace_state);
    };

    let stream = stream.map(move |response| {
        super::record_completion_finish_reason_metadata(&finish_reason_metadata, &response);
        response
    });
    wrap_request_end_stream(Box::pin(stream), trace_state)
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use std::task::{Context as TaskContext, Poll};
    use std::time::{Duration, Instant};

    use super::*;
    use crate::request_trace::BUS;
    use crate::request_trace::RequestTraceEventSource;
    use dynamo_frontend_protocols::worker::preprocessor::{AgentContext, InputTrigger};
    use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions, StopConditions};

    struct TrackerDropStream {
        tracker: Arc<RequestTracker>,
        dropped: Arc<AtomicBool>,
    }

    impl Stream for TrackerDropStream {
        type Item = Annotated<NvCreateCompletionResponse>;

        fn poll_next(self: Pin<&mut Self>, _cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
            Poll::Pending
        }
    }

    impl Drop for TrackerDropStream {
        fn drop(&mut self) {
            self.tracker.record_osl(9);
            self.tracker.record_finish();
            self.dropped.store(true, Ordering::Release);
        }
    }

    fn preprocessed_request(sampling_options: SamplingOptions) -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("test-model".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(StopConditions::default())
            .sampling_options(sampling_options)
            .output_options(OutputOptions::default())
            .eos_token_ids(vec![])
            .annotations(vec![])
            .build()
            .unwrap()
    }

    fn request_end_state(
        request_id: &str,
        tracker: Arc<RequestTracker>,
    ) -> (RequestEndTraceState, Arc<dyn AsyncEngineContext>) {
        let context = Context::new(()).context();
        (
            RequestEndTraceState {
                agent: None,
                request: Some(RequestTraceRequestEndState {
                    request_tracker: tracker,
                    replay_metrics: Some(Arc::new(RequestReplayMetrics {
                        trace_block_size: 2,
                        input_length: 2,
                        input_sequence_hashes: vec![11],
                    })),
                    replay_omitted_reason: None,
                    multimodal: None,
                    model: "test-model".to_string(),
                    x_request_id: None,
                }),
                request_id: request_id.to_string(),
                request_context: context.clone(),
            },
            context,
        )
    }

    fn drain_request_records(
        receiver: &mut tokio::sync::broadcast::Receiver<crate::request_trace::RequestTraceRecord>,
        request_id: &str,
    ) -> Vec<crate::request_trace::RequestTraceRecord> {
        let mut records = Vec::new();
        loop {
            match receiver.try_recv() {
                Ok(record)
                    if record
                        .request
                        .as_ref()
                        .is_some_and(|request| request.request_id == request_id) =>
                {
                    records.push(record);
                }
                Ok(_) | Err(tokio::sync::broadcast::error::TryRecvError::Lagged(_)) => {}
                Err(tokio::sync::broadcast::error::TryRecvError::Empty)
                | Err(tokio::sync::broadcast::error::TryRecvError::Closed) => break,
            }
        }
        records
    }

    #[test]
    fn replay_omission_reasons() {
        let mut request = preprocessed_request(SamplingOptions {
            n: Some(2),
            ..Default::default()
        });
        assert_eq!(
            replay_omission(&request),
            Some(ReplayOmittedReason::MultipleChoices)
        );

        request.sampling_options.n = Some(1);
        request.sampling_options.best_of = Some(2);
        assert_eq!(replay_omission(&request), Some(ReplayOmittedReason::BestOf));

        request.sampling_options.best_of = Some(1);
        request.prompt_embeds = Some("embedding".to_string());
        assert_eq!(
            replay_omission(&request),
            Some(ReplayOmittedReason::PromptEmbeds)
        );

        request.prompt_embeds = None;
        request.multi_modal_data = Some(Default::default());
        assert_eq!(
            replay_omission(&request),
            Some(ReplayOmittedReason::Multimodal)
        );

        request.multi_modal_data = None;
        assert_eq!(replay_omission(&request), None);
    }

    fn built_state(
        request: &PreprocessedRequest,
        trace_block_size: usize,
    ) -> (RequestEndTraceState, Arc<RequestTracker>, String) {
        let tracker = Arc::new(RequestTracker::new());
        let context = Context::new(());
        let request_id = context.id().to_string();
        let state = build_request_end_trace_state_for_policy(
            request,
            &Some(tracker.clone()),
            &context,
            trace_block_size,
            true,
        )
        .expect("request trace state");
        (state, tracker, request_id)
    }

    #[test]
    fn unreplayable_requests_emit_request_end_without_replay() {
        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        let mut embeds = preprocessed_request(SamplingOptions::default());
        embeds.prompt_embeds = Some("embedding".to_string());
        let cases = [
            (
                preprocessed_request(SamplingOptions {
                    n: Some(3),
                    ..Default::default()
                }),
                2,
                ReplayOmittedReason::MultipleChoices,
            ),
            (
                preprocessed_request(SamplingOptions {
                    best_of: Some(2),
                    ..Default::default()
                }),
                2,
                ReplayOmittedReason::BestOf,
            ),
            (embeds, 2, ReplayOmittedReason::PromptEmbeds),
            (
                preprocessed_request(SamplingOptions::default()),
                0,
                ReplayOmittedReason::BlockSizeUnavailable,
            ),
        ];
        for (request, trace_block_size, reason) in cases {
            let (mut state, tracker, request_id) = built_state(&request, trace_block_size);
            tracker.record_osl(5);
            tracker.record_finish();
            state.emit();

            let records = drain_request_records(&mut receiver, &request_id);
            assert_eq!(records.len(), 1, "{reason:?}");
            let request = records[0].request.as_ref().unwrap();
            assert!(request.replay.is_none(), "{reason:?}");
            assert_eq!(request.replay_omitted_reason, Some(reason));
            assert_eq!(request.output_tokens, Some(5));
            assert!(request.total_time_ms.is_some());
            assert!(request.multimodal.is_none());
        }
    }

    #[test]
    fn multimodal_request_end_counts_media_and_image_tokens() {
        use dynamo_frontend_protocols::worker::preprocessor::MultimodalData;

        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        let mut request = preprocessed_request(SamplingOptions::default());
        let image = || MultimodalData::RawUrl("https://example.com/a.png".to_string());
        request.multi_modal_data = Some(Arc::new(std::collections::HashMap::from([
            ("image_url".to_string(), vec![image(), image()]),
            (
                "video_url".to_string(),
                vec![MultimodalData::RawUrl(
                    "https://example.com/v.mp4".to_string(),
                )],
            ),
        ])));
        let (mut state, tracker, request_id) = built_state(&request, 2);
        state.set_image_tokens(Some(512));
        tracker.record_finish();
        state.emit();

        let records = drain_request_records(&mut receiver, &request_id);
        assert_eq!(records.len(), 1);
        let request = records[0].request.as_ref().unwrap();
        assert!(request.replay.is_none());
        assert_eq!(
            request.replay_omitted_reason,
            Some(ReplayOmittedReason::Multimodal)
        );
        let multimodal = request.multimodal.as_ref().unwrap();
        assert_eq!(multimodal.item_count, 3);
        assert_eq!(multimodal.items_by_modality["image_url"], 2);
        assert_eq!(multimodal.items_by_modality["video_url"], 1);
        assert_eq!(multimodal.image_tokens, Some(512));

        let json = serde_json::to_value(&records[0]).unwrap();
        assert_eq!(json["request"]["replay_omitted_reason"], "multimodal");
        assert!(json["request"].get("replay").is_none());
    }

    #[test]
    fn replay_hashing_requires_block_size() {
        assert!(shared_replay_metrics(&[1, 2, 3], 0).is_none());

        let replay = shared_replay_metrics(&[1, 2, 3], 2).unwrap();
        assert_eq!(replay.input_sequence_hashes.len(), 2);
    }

    #[test]
    fn long_isl_hashing_reports_mode_costs_without_threshold() {
        let token_ids = (0..131_072_u32).collect::<Vec<_>>();

        let started = Instant::now();
        let request_only = shared_replay_metrics(&token_ids, 64).unwrap();
        let request_elapsed = started.elapsed();

        let started = Instant::now();
        let repeated = shared_replay_metrics(&token_ids, 64).unwrap();
        let repeated_elapsed = started.elapsed();

        eprintln!(
            "long-ISL replay hashing: request_only={request_elapsed:?}, repeated={repeated_elapsed:?}"
        );
        assert_eq!(request_only.input_sequence_hashes.len(), 2_048);
        assert_eq!(
            request_only.input_sequence_hashes,
            repeated.input_sequence_hashes
        );
    }

    #[test]
    fn cancellation_before_response_stream_emits_request_end() {
        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        let tracker = Arc::new(RequestTracker::new());
        tracker.record_isl(2, None);
        let (state, context) = request_end_state("req-pre-stream-cancel", tracker);

        context.kill();
        drop(state);

        let records = drain_request_records(&mut receiver, "req-pre-stream-cancel");
        assert_eq!(records.len(), 1);
        let record = &records[0];
        let request = record.request.as_ref().expect("request payload");
        assert_eq!(request.input_tokens, Some(2));
        assert_eq!(request.output_tokens, Some(0));
        assert_eq!(request.status.as_deref(), Some("cancelled"));
    }

    #[test]
    fn agent_cancellation_finalizes_missing_timing_and_preserves_existing_finish() {
        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        for already_finished in [false, true] {
            let request_id = format!("req-agent-cancel-{already_finished}");
            let tracker = Arc::new(RequestTracker::new());
            let (mut state, context) = request_end_state(&request_id, tracker.clone());
            state.agent = Some(AgentContextTraceState {
                agent_context: AgentContext {
                    session_id: "cancel-timing".to_string(),
                    parent_session_id: None,
                    session_final: None,
                    agent_headers: Default::default(),
                    input_trigger: None,
                },
                request_model: "test-model".to_string(),
                request_tracker: Some(tracker.clone()),
                x_request_id: None,
                finish_reason_metadata: Default::default(),
                client_tool_call_ids: None,
                client_tool_names: None,
            });
            if already_finished {
                tracker.record_finish();
            }
            let original_total = tracker.total_time_ms();
            std::thread::sleep(Duration::from_millis(20));
            context.kill();
            drop(state);

            let records = drain_request_records(&mut receiver, &request_id);
            assert_eq!(records.len(), 1);
            let record = &records[0];
            let request = record.request.as_ref().unwrap();
            let total = request.total_time_ms.expect("cancellation finish timing");
            if let Some(original_total) = original_total {
                assert_eq!(total, original_total);
            } else {
                assert!(total >= 20.0);
            }
            assert_eq!(
                record.event_time_unix_ms,
                request.request_received_ms.unwrap() + total.round() as u64
            );
        }
    }

    #[test]
    fn early_error_without_frontend_emits_error_request_end() {
        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        let (state, _context) =
            request_end_state("req-pre-stream-error", Arc::new(RequestTracker::new()));

        drop(state);

        let records = drain_request_records(&mut receiver, "req-pre-stream-error");
        assert_eq!(records.len(), 1);
        let request = records[0].request.as_ref().unwrap();
        assert_eq!(request.status.as_deref(), Some("error"));
        assert!(request.error_type.is_none());
        assert!(request.replay.is_some());
        assert!(request.total_time_ms.is_some());
    }

    fn finish_at<'a>(
        request_id: &'a str,
        endpoint: &'a &'static str,
        status: &'a str,
        error_type: &'a str,
    ) -> lifecycle::RequestFinish<'a> {
        lifecycle::RequestFinish {
            request_id,
            model: "test-model",
            endpoint,
            status,
            error_type,
            elapsed: Duration::from_millis(40),
        }
    }

    fn finish<'a>(
        request_id: &'a str,
        status: &'a str,
        error_type: &'a str,
    ) -> lifecycle::RequestFinish<'a> {
        finish_at(request_id, &"chat_completions", status, error_type)
    }

    #[test]
    fn pre_stream_failure_waits_for_frontend_outcome() {
        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        let tracker = Arc::new(RequestTracker::new());
        tracker.record_isl(2, None);
        lifecycle::start_for_test("req-router-503");
        let (state, _context) = request_end_state("req-router-503", tracker);

        drop(state);
        assert!(drain_request_records(&mut receiver, "req-router-503").is_empty());

        lifecycle::request_finished(&finish("req-router-503", "error", "unavailable"));

        let records = drain_request_records(&mut receiver, "req-router-503");
        assert_eq!(records.len(), 1);
        let request = records[0].request.as_ref().unwrap();
        assert_eq!(request.status.as_deref(), Some("error"));
        assert_eq!(request.error_type.as_deref(), Some("unavailable"));
        assert_eq!(request.endpoint.as_deref(), Some("chat_completions"));
        assert_eq!(request.input_tokens, Some(2));
        assert_eq!(request.replay.as_ref().unwrap().input_length, 2);
        assert!(!lifecycle::tracked("req-router-503"));
    }

    #[test]
    fn frontend_rejection_before_preprocessing_emits_request_end() {
        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        lifecycle::start_for_test("req-queue-full");

        lifecycle::request_finished(&finish("req-queue-full", "error", "overload"));

        let records = drain_request_records(&mut receiver, "req-queue-full");
        assert_eq!(records.len(), 1);
        let record = &records[0];
        let request = record.request.as_ref().unwrap();
        assert_eq!(request.model.as_deref(), Some("test-model"));
        assert_eq!(request.status.as_deref(), Some("error"));
        assert_eq!(request.error_type.as_deref(), Some("overload"));
        assert_eq!(request.endpoint.as_deref(), Some("chat_completions"));
        assert_eq!(request.output_tokens, Some(0));
        assert_eq!(request.total_time_ms, Some(40.0));
        assert!(request.replay.is_none());
        assert_eq!(
            request.replay_omitted_reason,
            Some(ReplayOmittedReason::NotPreprocessed)
        );
        assert_eq!(
            record.event_time_unix_ms,
            request.request_received_ms.unwrap() + 40
        );
        assert!(!lifecycle::tracked("req-queue-full"));
    }

    #[test]
    fn frontend_success_without_trace_state_emits_nothing() {
        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        lifecycle::start_for_test("req-embeddings-ok");

        lifecycle::request_finished(&finish("req-embeddings-ok", "success", ""));

        assert!(drain_request_records(&mut receiver, "req-embeddings-ok").is_empty());
        assert!(!lifecycle::tracked("req-embeddings-ok"));
    }

    async fn recv_request(
        receiver: &mut tokio::sync::broadcast::Receiver<crate::request_trace::RequestTraceRecord>,
        request_id: &str,
    ) -> crate::request_trace::RequestTraceRecord {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match receiver.recv().await {
                    Ok(record)
                        if record
                            .request
                            .as_ref()
                            .is_some_and(|request| request.request_id == request_id) =>
                    {
                        break record;
                    }
                    Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                    Err(error) => panic!("{error}"),
                }
            }
        })
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn streamed_request_carries_frontend_outcome_in_either_order() {
        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        for frontend_first in [true, false] {
            let request_id = format!("req-streamed-{frontend_first}");
            let tracker = Arc::new(RequestTracker::new());
            lifecycle::start_for_test(&request_id);
            lifecycle::trace_built(&request_id);
            let (state, _context) = request_end_state(&request_id, tracker.clone());
            let wrapped = wrap_request_end_stream(
                Box::pin(TrackerDropStream {
                    tracker,
                    dropped: Arc::new(AtomicBool::new(false)),
                }),
                Some(state),
            );
            let (status, error_type) = if frontend_first {
                ("error", "internal")
            } else {
                ("success", "")
            };

            if frontend_first {
                lifecycle::request_finished(&finish(&request_id, status, error_type));
                drop(wrapped);
            } else {
                drop(wrapped);
                tokio::time::timeout(Duration::from_secs(5), async {
                    while !lifecycle::parked(&request_id) {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                })
                .await
                .unwrap();
                assert!(drain_request_records(&mut receiver, &request_id).is_empty());
                lifecycle::request_finished(&finish(&request_id, status, error_type));
            }

            let record = recv_request(&mut receiver, &request_id).await;
            let request = record.request.as_ref().unwrap();
            assert_eq!(request.status.as_deref(), Some(status));
            assert_eq!(
                request.error_type.as_deref(),
                (!error_type.is_empty()).then_some(error_type)
            );
            assert_eq!(request.endpoint.as_deref(), Some("chat_completions"));
            assert_eq!(request.output_tokens, Some(9));
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(drain_request_records(&mut receiver, &request_id).is_empty());
            assert!(!lifecycle::tracked(&request_id));
        }
    }

    #[test]
    fn kill_before_frontend_end_waits_for_frontend_outcome() {
        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        lifecycle::start_for_test("req-deadline");
        lifecycle::trace_built("req-deadline");
        let (state, context) = request_end_state("req-deadline", Arc::new(RequestTracker::new()));

        context.kill();
        drop(state);
        assert!(drain_request_records(&mut receiver, "req-deadline").is_empty());

        lifecycle::request_finished(&finish("req-deadline", "error", "response_timeout"));

        let records = drain_request_records(&mut receiver, "req-deadline");
        assert_eq!(records.len(), 1);
        let request = records[0].request.as_ref().unwrap();
        assert_eq!(request.status.as_deref(), Some("error"));
        assert_eq!(request.error_type.as_deref(), Some("response_timeout"));
        assert!(!lifecycle::tracked("req-deadline"));
    }

    #[test]
    fn batch_parent_without_trace_emits_no_synthetic_row() {
        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        lifecycle::start_for_test("req-batch");
        lifecycle::trace_built("req-batch-1");

        lifecycle::request_finished(&finish("req-batch", "error", "unavailable"));

        assert!(drain_request_records(&mut receiver, "req-batch").is_empty());
        assert!(!lifecycle::tracked("req-batch"));
    }

    #[test]
    fn non_generation_endpoint_errors_emit_no_row() {
        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        lifecycle::start_for_test("req-embeddings-err");

        lifecycle::request_finished(&finish_at(
            "req-embeddings-err",
            &"embeddings",
            "error",
            "validation",
        ));

        assert!(drain_request_records(&mut receiver, "req-embeddings-err").is_empty());
        assert!(!lifecycle::tracked("req-embeddings-err"));
    }

    #[test]
    fn cancellation_after_frontend_end_uses_frontend_outcome() {
        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        let request = preprocessed_request(SamplingOptions::default());
        let tracker = Arc::new(RequestTracker::new());
        let context = Context::new(());
        let request_id = context.id().to_string();
        lifecycle::start_for_test(&request_id);
        let state =
            build_request_end_trace_state_for_policy(&request, &Some(tracker), &context, 2, true)
                .unwrap();

        lifecycle::request_finished(&finish(&request_id, "cancelled", "cancelled"));
        assert!(drain_request_records(&mut receiver, &request_id).is_empty());
        assert!(lifecycle::tracked(&request_id));

        context.context().kill();
        drop(state);

        let records = drain_request_records(&mut receiver, &request_id);
        assert_eq!(records.len(), 1);
        let request = records[0].request.as_ref().unwrap();
        assert_eq!(request.status.as_deref(), Some("cancelled"));
        assert_eq!(request.error_type.as_deref(), Some("cancelled"));
        assert_eq!(request.endpoint.as_deref(), Some("chat_completions"));
        assert!(!lifecycle::tracked(&request_id));
    }

    #[test]
    fn explicit_emit_followed_by_drop_emits_once() {
        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        let (mut state, context) =
            request_end_state("req-emit-once", Arc::new(RequestTracker::new()));

        state.emit();
        context.kill();
        drop(state);

        assert_eq!(
            drain_request_records(&mut receiver, "req-emit-once").len(),
            1
        );
    }

    #[tokio::test]
    async fn cancellation_after_response_stream_reads_tracker_after_inner_drop() {
        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        let tracker = Arc::new(RequestTracker::new());
        let dropped = Arc::new(AtomicBool::new(false));
        let (state, _context) = request_end_state("req-drop", tracker.clone());
        let stream = TrackerDropStream {
            tracker,
            dropped: dropped.clone(),
        };

        let wrapped = wrap_request_end_stream(Box::pin(stream), Some(state));
        drop(wrapped);

        let record = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let Ok(record) = receiver.recv().await else {
                    continue;
                };
                if record
                    .request
                    .as_ref()
                    .is_some_and(|request| request.request_id == "req-drop")
                {
                    break record;
                }
            }
        })
        .await
        .unwrap();
        let request = record.request.as_ref().expect("request payload");
        assert!(dropped.load(Ordering::Acquire));
        assert_eq!(request.output_tokens, Some(9));
    }

    #[tokio::test]
    async fn agent_context_emits_enriched_request_trace_row() {
        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        let tracker = Arc::new(RequestTracker::new());
        let dropped = Arc::new(AtomicBool::new(false));
        let mut request = preprocessed_request(SamplingOptions::default());
        request.agent_context = Some(AgentContext {
            session_id: "root".to_string(),
            parent_session_id: None,
            session_final: None,
            agent_headers: std::collections::BTreeMap::from([(
                "x-codex-turn-metadata".into(),
                vec![r#"{"request_kind":"compaction","future":true}"#.into()],
            )])
            .into(),
            input_trigger: Some(InputTrigger::ToolResult),
        });
        let mut context = Context::new(());
        context.insert(
            crate::request_trace::X_REQUEST_ID_CONTEXT_KEY,
            "llm-call-1".to_string(),
        );
        let expected_request_id = context.id().to_string();
        let state = build_request_end_trace_state_for_policy(
            &request,
            &Some(tracker.clone()),
            &context,
            2,
            true,
        )
        .unwrap();
        let stream = TrackerDropStream {
            tracker,
            dropped: dropped.clone(),
        };

        let wrapped = wrap_request_end_stream(Box::pin(stream), Some(state));
        drop(wrapped);

        let record = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let Ok(record) = receiver.recv().await else {
                    continue;
                };
                if record
                    .request
                    .as_ref()
                    .is_some_and(|request| request.request_id == expected_request_id)
                {
                    break record;
                }
            }
        })
        .await
        .unwrap();
        assert!(dropped.load(Ordering::Acquire));
        assert_eq!(record.event_source, Some(RequestTraceEventSource::Dynamo));
        let agent_context = record.agent_context.as_ref().expect("agent context");
        assert_eq!(agent_context.session_id, "root");
        assert_eq!(agent_context.input_trigger, Some(InputTrigger::ToolResult));
        assert_eq!(
            agent_context.agent_headers["x-codex-turn-metadata"],
            [r#"{"request_kind":"compaction","future":true}"#]
        );
        let request = record.request.as_ref().expect("request payload");
        assert_eq!(request.model.as_deref(), Some("test-model"));
        assert_eq!(request.x_request_id.as_deref(), Some("llm-call-1"));
        assert_eq!(request.output_tokens, Some(9));
        assert_eq!(
            request
                .replay
                .as_ref()
                .expect("replay metrics")
                .input_length,
            3
        );
    }

    #[tokio::test]
    async fn plain_request_end_carries_x_request_id_and_model() {
        BUS.init(4096);
        let mut receiver = BUS.subscribe();
        let tracker = Arc::new(RequestTracker::new());
        let request = preprocessed_request(SamplingOptions::default());
        let mut context = Context::new(());
        context.insert(
            crate::request_trace::X_REQUEST_ID_CONTEXT_KEY,
            "client-req-1".to_string(),
        );
        let request_id = context.id().to_string();
        let mut state = build_request_end_trace_state_for_policy(
            &request,
            &Some(tracker.clone()),
            &context,
            2,
            true,
        )
        .unwrap();
        tracker.record_finish();
        state.emit();

        let records = drain_request_records(&mut receiver, &request_id);
        assert_eq!(records.len(), 1);
        let record = &records[0];
        assert!(record.agent_context.is_none());
        let request = record.request.as_ref().expect("request payload");
        assert_eq!(request.x_request_id.as_deref(), Some("client-req-1"));
        assert_eq!(request.model.as_deref(), Some("test-model"));
    }

    #[test]
    fn agent_context_reads_client_tool_names_from_context() {
        let mut request = preprocessed_request(SamplingOptions::default());
        request.agent_context = Some(AgentContext {
            session_id: "root".to_string(),
            parent_session_id: None,
            session_final: None,
            agent_headers: Default::default(),
            input_trigger: None,
        });
        let tracker = Some(Arc::new(RequestTracker::new()));

        let plain = Context::new(());
        let state =
            build_request_end_trace_state_for_policy(&request, &tracker, &plain, 2, true).unwrap();
        assert!(state.agent.as_ref().unwrap().client_tool_names.is_none());

        let mut context = Context::new(());
        context.insert(
            crate::request_trace::CLIENT_TOOL_NAMES_CONTEXT_KEY,
            crate::request_trace::ClientToolNames(Arc::new(Default::default())),
        );
        let state = build_request_end_trace_state_for_policy(&request, &tracker, &context, 2, true)
            .unwrap();
        assert!(state.agent.as_ref().unwrap().client_tool_names.is_some());
    }

    #[test]
    fn agent_context_keeps_rows_without_replay() {
        let mut request = preprocessed_request(SamplingOptions {
            best_of: Some(2),
            ..Default::default()
        });
        request.agent_context = Some(AgentContext {
            session_id: "root".to_string(),
            parent_session_id: None,
            session_final: None,
            agent_headers: Default::default(),
            input_trigger: None,
        });
        let tracker = Some(Arc::new(RequestTracker::new()));
        let context = Context::new(());

        let state = build_request_end_trace_state_for_policy(&request, &tracker, &context, 2, true)
            .expect("agent rows are kept without replay");

        assert!(state.agent.is_some());
        let request_state = state.request.as_ref().unwrap();
        assert!(request_state.replay_metrics.is_none());
        assert_eq!(
            request_state.replay_omitted_reason,
            Some(ReplayOmittedReason::BestOf)
        );
    }
}
