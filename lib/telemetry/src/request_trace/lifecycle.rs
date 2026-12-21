// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::LazyLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;

use dynamo_frontend_protocols::worker::preprocessor::AgentContext;

use super::{ReplayOmittedReason, RequestTraceMetrics};

const SHARDS: usize = 32;

const STATUS_SUCCESS: &str = "success";
const STATUS_ERROR: &str = "error";
const STATUS_CANCELLED: &str = "cancelled";

const GENERATION_ENDPOINTS: [&str; 4] = [
    "completions",
    "chat_completions",
    "responses",
    "anthropic_messages",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestOutcome {
    pub status: String,
    pub error_type: Option<String>,
    pub endpoint: Option<String>,
}

impl RequestOutcome {
    pub(crate) fn error_without_type() -> Self {
        Self {
            status: STATUS_ERROR.to_string(),
            error_type: None,
            endpoint: None,
        }
    }

    pub(crate) fn cancelled() -> Self {
        Self {
            status: STATUS_CANCELLED.to_string(),
            error_type: Some(STATUS_CANCELLED.to_string()),
            endpoint: None,
        }
    }

    pub(crate) fn apply(&self, request: &mut RequestTraceMetrics) {
        request.status = Some(self.status.clone());
        request.error_type = self.error_type.clone();
        if request.endpoint.is_none() {
            request.endpoint = self.endpoint.clone();
        }
    }
}

pub struct RequestFinish<'a> {
    pub request_id: &'a str,
    pub model: &'a str,
    pub endpoint: &'a dyn std::fmt::Display,
    pub status: &'a str,
    pub error_type: &'a str,
    pub elapsed: Duration,
}

impl RequestFinish<'_> {
    fn outcome(&self) -> RequestOutcome {
        RequestOutcome {
            status: self.status.to_string(),
            error_type: (self.status != STATUS_SUCCESS && !self.error_type.is_empty())
                .then(|| self.error_type.to_string()),
            endpoint: Some(self.endpoint.to_string()),
        }
    }
}

pub(crate) struct ParkedRequestEnd {
    pub agent_context: Option<AgentContext>,
    pub request: RequestTraceMetrics,
}

#[derive(Default)]
struct Slot {
    trace_built: bool,
    has_children: bool,
    parked: Option<ParkedRequestEnd>,
    outcome: Option<RequestOutcome>,
}

type Shard = Mutex<HashMap<String, Slot>>;

static SLOTS: LazyLock<[Shard; SHARDS]> =
    LazyLock::new(|| std::array::from_fn(|_| Mutex::new(HashMap::new())));

fn shard(request_id: &str) -> &'static Shard {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    request_id.hash(&mut hasher);
    &SLOTS[(hasher.finish() as usize) % SHARDS]
}

pub(crate) fn active() -> bool {
    super::config::capture_enabled() && super::policy().emit_request_end_records()
}

pub fn request_started(request_id: &str) {
    if !active() {
        return;
    }
    shard(request_id)
        .lock()
        .insert(request_id.to_string(), Slot::default());
}

pub fn request_finished(finish: &RequestFinish<'_>) {
    let (parked, has_children) = {
        let mut slots = shard(finish.request_id).lock();
        let Some(slot) = slots.get_mut(finish.request_id) else {
            return;
        };
        if slot.parked.is_none() && slot.trace_built {
            slot.outcome = Some(finish.outcome());
            return;
        }
        let slot = slots
            .remove(finish.request_id)
            .expect("slot looked up under the same lock");
        (slot.parked, slot.has_children)
    };

    if let Some(mut parked) = parked {
        finish.outcome().apply(&mut parked.request);
        super::record::publish_request_end(parked.agent_context, parked.request);
        return;
    }
    if has_children || finish.status == STATUS_SUCCESS {
        return;
    }
    let endpoint = finish.endpoint.to_string();
    if !GENERATION_ENDPOINTS.contains(&endpoint.as_str()) {
        return;
    }
    super::record::publish_request_end(None, unprocessed_request_end(finish));
}

fn unprocessed_request_end(finish: &RequestFinish<'_>) -> RequestTraceMetrics {
    let elapsed_ms = finish.elapsed.as_millis().min(u128::from(u64::MAX)) as u64;
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|now| now.as_millis().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0);
    let mut request = RequestTraceMetrics {
        request_id: finish.request_id.to_string(),
        x_request_id: dynamo_runtime::logging::get_distributed_tracing_context()
            .and_then(|context| context.x_request_id),
        model: Some(finish.model.to_string()),
        output_tokens: Some(0),
        request_received_ms: Some(now_ms.saturating_sub(elapsed_ms)),
        total_time_ms: Some(finish.elapsed.as_secs_f64() * 1000.0),
        replay_omitted_reason: Some(ReplayOmittedReason::NotPreprocessed),
        ..Default::default()
    };
    finish.outcome().apply(&mut request);
    request
}

fn parent_request_id(request_id: &str) -> Option<&str> {
    let (parent, index) = request_id.rsplit_once('-')?;
    (!parent.is_empty() && !index.is_empty() && index.bytes().all(|b| b.is_ascii_digit()))
        .then_some(parent)
}

pub(crate) fn trace_built(request_id: &str) {
    if let Some(slot) = shard(request_id).lock().get_mut(request_id) {
        slot.trace_built = true;
        return;
    }
    if let Some(parent) = parent_request_id(request_id)
        && let Some(slot) = shard(parent).lock().get_mut(parent)
    {
        slot.has_children = true;
    }
}

pub(crate) fn finish_trace(
    request_id: &str,
    mut parked: ParkedRequestEnd,
    fallback: Option<RequestOutcome>,
) {
    let outcome = {
        let mut slots = shard(request_id).lock();
        match slots.get_mut(request_id) {
            Some(slot) if slot.outcome.is_none() => {
                slot.parked = Some(parked);
                return;
            }
            Some(_) => slots.remove(request_id).and_then(|slot| slot.outcome),
            None => fallback,
        }
    };
    if let Some(outcome) = outcome {
        outcome.apply(&mut parked.request);
    }
    super::record::publish_request_end(parked.agent_context, parked.request);
}

#[cfg(test)]
pub(crate) fn tracked(request_id: &str) -> bool {
    shard(request_id).lock().contains_key(request_id)
}

#[cfg(test)]
pub(crate) fn parked(request_id: &str) -> bool {
    shard(request_id)
        .lock()
        .get(request_id)
        .is_some_and(|slot| slot.parked.is_some())
}

#[cfg(test)]
pub(crate) fn start_for_test(request_id: &str) {
    shard(request_id)
        .lock()
        .insert(request_id.to_string(), Slot::default());
}
