// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in routing-decision trace: the candidate table behind one worker selection.
//!
//! Disabled by default. When `DYN_ROUTER_DECISION_TRACE_ENABLED` is unset the selector reads one
//! cached flag per selection and builds nothing, so normal serving has no extra work or trace
//! volume.

use std::collections::HashMap;
use std::sync::LazyLock;

use dynamo_truthy::env_is_truthy;

use dynamo_router_protocol::worker::WorkerId;
use dynamo_worker_selection::{PickDecision, SelectionTraceRow, WorkerInputs};

use super::worker_input_row;
use crate::protocols::{RoutingDecisionCandidate, RoutingDecisionTrace, WorkerConfigLike};
use crate::types::SchedulingRequest;

const DECISION_TRACE_ENABLED_ENV: &str = "DYN_ROUTER_DECISION_TRACE_ENABLED";
const DECISION_TRACE_SAMPLE_RATE_ENV: &str = "DYN_ROUTER_DECISION_TRACE_SAMPLE_RATE";

static ROUTER_DECISION_TRACE_ENABLED: LazyLock<bool> =
    LazyLock::new(|| env_is_truthy(DECISION_TRACE_ENABLED_ENV));

pub(crate) fn router_decision_trace_enabled() -> bool {
    *ROUTER_DECISION_TRACE_ENABLED
}

pub(crate) fn router_decision_trace_sample_rate() -> f64 {
    static SAMPLE_RATE: LazyLock<f64> = LazyLock::new(|| {
        let Some(value) = std::env::var_os(DECISION_TRACE_SAMPLE_RATE_ENV) else {
            return 1.0;
        };
        let value = value.to_string_lossy();
        match value.parse::<f64>() {
            Ok(rate) if rate.is_finite() && (0.0..=1.0).contains(&rate) => rate,
            _ => {
                tracing::warn!(
                    value = %value,
                    "Ignoring invalid DYN_ROUTER_DECISION_TRACE_SAMPLE_RATE; expected 0 through 1"
                );
                0.0
            }
        }
    });
    *SAMPLE_RATE
}

/// Deterministic per-request sampling, so every router hop of one request agrees.
fn sampled_request(request_id: &str, sample_rate: f64) -> bool {
    if sample_rate <= 0.0 {
        return false;
    }
    if sample_rate >= 1.0 {
        return true;
    }
    let sample = dynamo_tokens::compute_hash_v2(request_id.as_bytes(), 0) as f64 / u64::MAX as f64;
    sample < sample_rate
}

pub(super) fn traced_request(request: &SchedulingRequest, sample_rate: f64) -> bool {
    request
        .mode
        .request_id()
        .is_some_and(|request_id| sampled_request(request_id, sample_rate))
}

/// Build the trace for one composed-policy selection. Called only after a pick, only when
/// the flag is on, and never for a pinned selection (the host, not the policy, chose it).
///
/// Every candidate's cache and load inputs are read from the request snapshot the policy
/// scored on, whatever inputs the picker itself declared. `total_cost_blocks` is the policy's
/// summed scorer cost for that row.
pub(super) fn decision_trace_for_selection<C: WorkerConfigLike>(
    worker_type: &'static str,
    workers: &HashMap<WorkerId, C>,
    request: &SchedulingRequest,
    block_size: u32,
    decision: PickDecision,
) -> Option<RoutingDecisionTrace> {
    let PickDecision { row, rows: scored } = decision;
    let selected = scored.get(row)?.worker;
    let mut candidates: Vec<RoutingDecisionCandidate> = scored
        .iter()
        .enumerate()
        .map(|(index, candidate)| decision_candidate(workers, request, candidate, index == row))
        .collect();
    let selected_overlap = candidates[row].effective_overlap_blocks;
    let max_row = (0..candidates.len()).max_by(|a, b| {
        candidates[*a]
            .effective_overlap_blocks
            .total_cmp(&candidates[*b].effective_overlap_blocks)
    })?;
    let max_overlap_worker = scored[max_row].worker;
    let max_overlap_blocks = candidates[max_row].effective_overlap_blocks;
    candidates[max_row].max_overlap = true;
    candidates.sort_unstable_by_key(|candidate| (candidate.worker_id, candidate.dp_rank));
    Some(RoutingDecisionTrace {
        schema: "dynamo.router.decision.v1".to_string(),
        worker_type: worker_type.to_owned(),
        policy: "custom".to_string(),
        selection_reason: "custom_picker".to_string(),
        candidate_scope: "eligible_workers_only".to_string(),
        block_size,
        request_blocks: request.request_blocks(block_size),
        track_prefill_tokens: request.track_prefill_tokens,
        selected_worker_id: selected.worker_id,
        selected_dp_rank: selected.dp_rank,
        max_overlap_worker_id: max_overlap_worker.worker_id,
        max_overlap_dp_rank: max_overlap_worker.dp_rank,
        avoidable_prefill_token_equivalents: (max_overlap_blocks - selected_overlap)
            * block_size as f64,
        overlap_score_credit: 0.0,
        overlap_score_credit_decay: 0.0,
        prefill_load_scale: 0.0,
        host_cache_hit_weight: 0.0,
        disk_cache_hit_weight: 0.0,
        shared_cache_multiplier: 0.0,
        decode_active_request_weight: 0.0,
        router_temperature: request
            .router_config_override
            .as_ref()
            .and_then(|config| config.router_temperature)
            .unwrap_or(0.0),
        candidates,
    })
}

fn decision_candidate<C: WorkerConfigLike>(
    workers: &HashMap<WorkerId, C>,
    request: &SchedulingRequest,
    candidate: &SelectionTraceRow,
    selected: bool,
) -> RoutingDecisionCandidate {
    let worker = candidate.worker;
    let row = worker_input_row(
        request,
        worker,
        None,
        WorkerInputs::CACHE | WorkerInputs::LOAD,
        |effective, reported| {
            if request.has_tier_matches() {
                reported
            } else {
                effective
            }
        },
    );
    let shared_beyond_device_blocks = request.shared_cache_hits.as_ref().map_or(0, |hits| {
        hits.hits_beyond(row.cache.device_overlap_blocks.round().max(0.0) as u32)
    });
    let preferred_taint_multiplier = workers.get(&worker.worker_id).and_then(|config| {
        request
            .routing_constraints
            .preferred_taint_multiplier(config.taints())
    });
    RoutingDecisionCandidate {
        worker_id: worker.worker_id,
        dp_rank: worker.dp_rank,
        eligible: true,
        selected,
        max_overlap: false,
        total_cost_blocks: candidate.cost,
        effective_overlap_blocks: row.cache.effective_overlap_blocks,
        device_overlap_blocks: row.cache.device_overlap_blocks,
        host_overlap_blocks: row.cache.host_overlap_blocks,
        disk_overlap_blocks: row.cache.disk_overlap_blocks,
        shared_beyond_device_blocks,
        raw_prefill_blocks: 0.0,
        active_prefill_tokens: row.load.active_prefill_tokens(),
        prefill_cost_blocks: 0.0,
        decode_cost_blocks: row.load.decode_cost_blocks(),
        active_requests: row.load.active_requests(),
        active_request_cost_blocks: 0.0,
        overlap_credit_blocks: 0.0,
        overlap_credit_decay: 1.0,
        effective_overlap_score_credit: 0.0,
        adjusted_prefill_blocks: 0.0,
        base_score_blocks: candidate.cost,
        preferred_taint_multiplier,
        decode_overlap_formula: false,
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::base_request;
    use super::*;
    use crate::selector::{WorkerSelectionInput, WorkerSelectionPolicy, WorkerSelector};
    use crate::test_utils::SimpleWorkerConfig;
    use dynamo_router_protocol::worker::WorkerWithDpRank;
    use dynamo_worker_selection::{
        WorkerInputView, WorkerPicker, WorkerSelectionPolicyError, WorkerSelectionRequest,
    };

    fn scored(worker_id: u64, cost: f64) -> SelectionTraceRow {
        SelectionTraceRow {
            worker: WorkerWithDpRank::from_worker_id(worker_id),
            cost,
        }
    }

    /// Worker 1 holds the longest prefix (4 device + 2 host blocks); worker 2 was picked.
    fn request_with_overlap() -> SchedulingRequest {
        let mut request = base_request(128);
        let warm = WorkerWithDpRank::from_worker_id(1);
        let cold = WorkerWithDpRank::from_worker_id(2);
        request.overlap.tier_overlap_blocks.device.insert(warm, 4);
        request
            .overlap
            .tier_overlap_blocks
            .host_pinned
            .insert(warm, 2);
        request.overlap.effective_overlap_blocks.insert(warm, 5.0);
        request.overlap.effective_overlap_blocks.insert(cold, 1.0);
        request.overlap.tier_overlap_blocks.device.insert(cold, 1);
        request.worker_loads.insert(
            warm,
            dynamo_slot_tracker::WorkerLoadProjection {
                active_requests: 3,
                active_prefill_tokens: 64,
                ..Default::default()
            },
        );
        request.worker_loads.insert(
            cold,
            dynamo_slot_tracker::WorkerLoadProjection {
                active_requests: 1,
                ..Default::default()
            },
        );
        request
    }

    fn workers() -> HashMap<WorkerId, SimpleWorkerConfig> {
        HashMap::from([
            (1, SimpleWorkerConfig::default()),
            (2, SimpleWorkerConfig::default()),
        ])
    }

    #[test]
    fn sampling_is_deterministic_and_bounded() {
        assert!(!sampled_request("req", 0.0));
        assert!(sampled_request("req", 1.0));
        let first = sampled_request("req-sampled", 0.5);
        assert_eq!(first, sampled_request("req-sampled", 0.5));
    }

    #[test]
    fn trace_reports_inputs_selected_and_max_overlap_rows() {
        let request = request_with_overlap();
        let workers = workers();
        // Rows deliberately out of worker order: the trace sorts by worker id.
        let decision = PickDecision {
            row: 0,
            rows: vec![scored(2, 1.5), scored(1, 7.0)],
        };
        let trace = decision_trace_for_selection("aggregated", &workers, &request, 16, decision)
            .expect("a picked row keeps the trace");

        assert_eq!(trace.selected_worker_id, 2);
        assert_eq!(trace.max_overlap_worker_id, 1);
        assert_eq!(trace.request_blocks, 8);
        // (5 - 1) effective blocks the router chose not to reuse, in tokens.
        assert_eq!(trace.avoidable_prefill_token_equivalents, 64.0);
        assert_eq!(
            trace
                .candidates
                .iter()
                .map(|candidate| candidate.worker_id)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
        let warm = &trace.candidates[0];
        let cold = &trace.candidates[1];
        assert!(warm.max_overlap && !warm.selected);
        assert!(cold.selected && !cold.max_overlap);
        assert_eq!(
            (warm.device_overlap_blocks, warm.host_overlap_blocks),
            (4.0, 2.0)
        );
        assert_eq!(warm.effective_overlap_blocks, 5.0);
        assert_eq!((warm.active_requests, warm.active_prefill_tokens), (3, 64));
        assert_eq!(warm.total_cost_blocks, 7.0);
        assert_eq!(cold.total_cost_blocks, 1.5);
    }

    #[test]
    fn trace_needs_a_request_id_and_a_sample() {
        let mut request = request_with_overlap();
        assert!(traced_request(&request, 1.0));
        assert!(!traced_request(&request, 0.0));
        request.mode = crate::ScheduleMode::QueryOnly { request_id: None };
        assert!(!traced_request(&request, 1.0));
    }

    struct FirstRow;

    impl WorkerPicker for FirstRow {
        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            _input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            Ok(0)
        }
    }

    /// The flag is a process-wide `LazyLock` and this crate's unit tests never set it, so a
    /// real selection must carry no trace and build nothing.
    #[test]
    fn selection_without_the_flag_carries_no_trace() {
        assert!(!router_decision_trace_enabled());
        let request = request_with_overlap();
        let workers = workers();
        let policy = WorkerSelectionPolicy::new("aggregated", Vec::new(), Box::new(FirstRow));
        let result = policy
            .select_worker(WorkerSelectionInput::configured(
                &workers,
                &request,
                request.eligibility(),
                16,
            ))
            .unwrap();
        assert!(result.decision_trace.is_none());
    }
}
