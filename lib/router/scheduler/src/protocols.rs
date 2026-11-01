// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The router-local request vocabulary: what a host hands the scheduler kernel
//! (`RoutingConstraints`, the worker-config view `WorkerConfigLike`) and what comes back
//! (`PotentialLoad`, `WorkerSelectionResult`), plus the event sink hosts implement. Owned by
//! the kernel.

use crate::kv_hints::{KvTransferSourceChoice, WorkerKvTransferKeys, WorkerKvTransferKeysExt};
use dynamo_kv_events::event::RouterEvent;
use dynamo_kv_hints::{KvHintTransferWorkerMetadata, KvTransferEnforcement};
use dynamo_router_protocol::worker::{DpRank, WorkerId, WorkerWithDpRank};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::sync::LazyLock;

/// Trait abstracting the worker configuration fields needed by the scheduling layer.
///
/// `ModelRuntimeConfig` (in `lib/frontend/llm`) implements this directly so no adapter type is needed.
pub trait WorkerConfigLike {
    fn data_parallel_start_rank(&self) -> u32;
    fn data_parallel_size(&self) -> u32;
    fn max_num_batched_tokens(&self) -> Option<u64>;
    /// Engine `max_num_seqs` (concurrent sequence slots per DP rank), if the worker reports it.
    /// The bounded router queue treats a rank as busy once router-tracked active requests
    /// reach it. `None` disables that slot check.
    fn max_num_seqs(&self) -> Option<u64> {
        None
    }
    fn total_kv_blocks(&self) -> Option<u64>;

    /// TRANSFER capability and source metadata for a specific global DP rank.
    ///
    /// `None` means this worker/rank does not support TRANSFER. Backends that
    /// support TRANSFER but cannot serve as a source may return `Some` with
    /// `source_control_endpoint: None`. Capability and `worker_type` are the
    /// same for every rank of a worker; only the source endpoint may differ.
    fn kv_hint_transfer_metadata_for_dp_rank(
        &self,
        _dp_rank: DpRank,
    ) -> Option<KvHintTransferWorkerMetadata<'_>> {
        None
    }

    /// Host-pinned capacity, in blocks, of the cache owner (KVCR instance) attached
    /// to each data-parallel rank of this worker, if advertised.
    fn cache_owner_capacity_blocks(&self) -> Option<u64> {
        None
    }

    fn taints(&self) -> &HashSet<String> {
        &EMPTY_WORKER_TAINTS
    }

    /// Returns the worker's topology domain labels (e.g. {"zone": "us-east-1a", "rack": "rack1"}).
    /// Topology-aware routing turns these labels into canonical worker taints such as
    /// `dynamo.topology/zone=us-east-1a`.
    /// Returns `None` by default for backward compatibility.
    fn topology_domains(&self) -> Option<&HashMap<String, String>> {
        None
    }

    /// Returns the topology domain to enforce for KV-cache transfers (e.g. "zone").
    /// When set, decode worker selection is constrained to workers sharing the same
    /// topology domain value as the prefill worker.
    fn kv_transfer_domain(&self) -> Option<&str> {
        None
    }

    /// Returns the KV transfer topology enforcement mode.
    fn kv_transfer_enforcement(&self) -> Option<KvTransferEnforcement> {
        None
    }

    /// This worker's router-hint identity with hashed labels, used to choose
    /// KV fetch sources. Configs read by many selections should cache it.
    fn kv_transfer_keys(&self) -> Cow<'_, WorkerKvTransferKeys> {
        Cow::Owned(WorkerKvTransferKeys::of(self))
    }
}

/// Request-level taint constraints evaluated against each worker's published taints.
///
/// Topology-aware routing uses the same fields with canonical taints such as
/// `dynamo.topology/zone=us-east-1a`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct RoutingConstraints {
    #[serde(default, skip_serializing_if = "HashSet::is_empty")]
    pub required_taints: HashSet<String>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub preferred_taints: HashMap<String, f32>,
}

impl RoutingConstraints {
    pub fn is_empty(&self) -> bool {
        self.required_taints.is_empty() && self.preferred_taints.is_empty()
    }

    pub fn has_hard_constraints(&self) -> bool {
        !self.required_taints.is_empty()
    }

    pub fn is_compatible_with_worker_taints(&self, worker_taints: &HashSet<String>) -> bool {
        if self.required_taints.is_empty() {
            return true;
        }

        self.required_taints
            .iter()
            .all(|taint| worker_taints.contains(taint))
    }

    pub fn preferred_taint_matches(&self, worker_taints: &HashSet<String>) -> usize {
        if self.preferred_taints.is_empty() {
            return 0;
        }

        self.preferred_taints
            .keys()
            .filter(|taint| worker_taints.contains(*taint))
            .count()
    }

    pub fn preferred_taint_multiplier(&self, worker_taints: &HashSet<String>) -> Option<f64> {
        if self.preferred_taints.is_empty() {
            return None;
        }

        // Use exp(-tanh(sum)) so equal-magnitude positive and negative preferences
        // have reciprocal effect around the neutral multiplier 1.0, while keeping the
        // multiplier strictly positive and bounded to [exp(-1), exp(1)] ~= [0.368, 2.718]
        // for numerically stable composition with the existing linear work score.
        let bias = self
            .preferred_taints
            .iter()
            .filter(|(taint, _)| worker_taints.contains(*taint))
            .map(|(_, weight)| f64::from(*weight))
            .sum::<f64>()
            .tanh();

        Some((-bias).exp())
    }
}

static EMPTY_WORKER_TAINTS: LazyLock<HashSet<String>> = LazyLock::new(HashSet::new);

/// Transport abstraction for publishing batched router-visible KV cache events.
pub trait RouterEventSink: Send + Sync {
    fn publish_event(&self, event: &RouterEvent)
    -> impl Future<Output = anyhow::Result<()>> + Send;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PotentialLoad {
    pub worker_id: WorkerId,
    pub dp_rank: DpRank,
    pub potential_prefill_tokens: usize,
    pub potential_decode_blocks: usize,
    #[serde(default)]
    pub active_requests: usize,
}

#[derive(Debug)]
pub struct WorkerSelectionResult {
    /// The full worker information including dp_rank
    pub worker: WorkerWithDpRank,

    /// The total number of blocks required to prefill the request
    pub required_blocks: u64,

    /// Approximate effective cache hit on the selected worker in fractional blocks.
    /// Use `.round() as u32` for a block-count approximation.
    pub effective_overlap_blocks: f64,

    /// Approximate cached-token count derived from the weighted cache hit.
    pub cached_tokens: usize,

    /// Greatest raw router-visible overlap among eligible workers, in tokens,
    /// for tracked requests.
    pub max_raw_cached_tokens: Option<usize>,

    /// Selected worker's raw router-visible overlap, in tokens, for tracked requests.
    pub selected_raw_cached_tokens: Option<usize>,

    /// Selected worker's projected decode load after adding this request's
    /// prompt blocks, in scheduler-tracked block units.
    pub potential_decode_blocks: usize,

    /// The source the selected worker fetches its KV prefix from, chosen with
    /// the same rule that credited the fetch during selection.
    pub kv_transfer_source: Option<KvTransferSourceChoice>,

    /// Fields for the routing task's "Selected worker" log line. Set by
    /// [`crate::selector::WorkerSelectionPolicy`]; `None` from selectors that do not log
    /// their selection.
    pub log_fields: Option<SelectionLogFields>,

    /// Opt-in, request-scoped explanation of the router choice. This is absent
    /// unless `DYN_ROUTER_DECISION_TRACE_ENABLED=true`; an unset sampling rate
    /// then defaults to 1.0, while an explicit 0.0 disables sampling.
    pub decision_trace: Option<Box<RoutingDecisionTrace>>,
}

/// A bounded explanation of one KV-router worker selection.
///
/// This intentionally contains only numerical routing state — no prompt text,
/// token IDs, cache keys, or user headers. It can therefore be attached to a
/// request-end trace when explicitly enabled for a diagnostic deployment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingDecisionTrace {
    pub schema: String,
    pub worker_type: String,
    pub policy: String,
    pub selection_reason: String,
    pub candidate_scope: String,
    pub block_size: u32,
    pub request_blocks: u64,
    pub track_prefill_tokens: bool,
    pub selected_worker_id: WorkerId,
    pub selected_dp_rank: DpRank,
    pub max_overlap_worker_id: WorkerId,
    pub max_overlap_dp_rank: DpRank,
    pub avoidable_prefill_token_equivalents: f64,
    pub overlap_score_credit: f64,
    pub overlap_score_credit_decay: f64,
    pub prefill_load_scale: f64,
    pub host_cache_hit_weight: f64,
    pub disk_cache_hit_weight: f64,
    pub shared_cache_multiplier: f64,
    pub decode_active_request_weight: f64,
    pub router_temperature: f64,
    /// Parameters the policy reports for this decision (empty when it explains nothing).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub policy_parameters: Vec<RoutingDecisionParameter>,
    pub candidates: Vec<RoutingDecisionCandidate>,
}

/// One named numeric parameter or derived quantity a policy attaches to its decision trace.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RoutingDecisionParameter {
    pub name: String,
    pub value: f64,
}

/// The router inputs and policy cost for one eligible worker.
///
/// Policies are composed from plugin scorers, so the host sees each scorer's
/// total cost but not its internal terms. The default-formula breakdown fields
/// (`prefill_cost_blocks`, `active_request_cost_blocks`, `overlap_credit_blocks`,
/// `effective_overlap_score_credit`, `adjusted_prefill_blocks`, `raw_prefill_blocks`)
/// are therefore zero, and `overlap_credit_decay` is 1.0.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingDecisionCandidate {
    pub worker_id: WorkerId,
    pub dp_rank: DpRank,
    pub eligible: bool,
    pub selected: bool,
    pub max_overlap: bool,
    pub total_cost_blocks: f64,
    pub effective_overlap_blocks: f64,
    pub device_overlap_blocks: f64,
    pub host_overlap_blocks: f64,
    pub disk_overlap_blocks: f64,
    pub shared_beyond_device_blocks: u32,
    pub raw_prefill_blocks: f64,
    pub active_prefill_tokens: usize,
    pub prefill_cost_blocks: f64,
    pub decode_cost_blocks: f64,
    pub active_requests: usize,
    pub active_request_cost_blocks: f64,
    pub overlap_credit_blocks: f64,
    pub overlap_credit_decay: f64,
    pub effective_overlap_score_credit: f64,
    pub adjusted_prefill_blocks: f64,
    pub base_score_blocks: f64,
    pub preferred_taint_multiplier: Option<f64>,
    pub decode_overlap_formula: bool,
}

/// The selection facts the "Selected worker" log line reports beyond the
/// scheduling response's own fields. The scheduler actor copies them so the
/// routing task can format the line after the scheduler replies.
#[derive(Debug, Clone, Copy)]
pub struct SelectionLogFields {
    /// The policy's worker label, e.g. `"decode"` or `"prefill"`.
    pub worker_type: &'static str,
    /// The selected candidate's cost.
    pub logit: f64,
    /// Whether the request pinned the selected worker and rank.
    pub pinned: bool,
    /// Whether the selected worker matches the request's session affinity target.
    pub session_affinity: bool,
    /// Host-pinned overlap reported for the selected rank, in blocks.
    pub host_pinned_blocks: usize,
    /// Disk overlap reported for the selected rank, in blocks.
    pub disk_blocks: usize,
    /// The selected worker's KV capacity as its configuration reports it.
    pub total_kv_blocks: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_potential_load_defaults_active_requests() {
        let load = serde_json::from_str::<PotentialLoad>(
            r#"{"worker_id":1,"dp_rank":0,"potential_prefill_tokens":16,"potential_decode_blocks":4}"#,
        )
        .unwrap();

        assert_eq!(load.worker_id, 1);
        assert_eq!(load.dp_rank, 0);
        assert_eq!(load.potential_prefill_tokens, 16);
        assert_eq!(load.potential_decode_blocks, 4);
        assert_eq!(load.active_requests, 0);
    }

    #[test]
    fn test_potential_load_serializes_active_requests() {
        let load = PotentialLoad {
            worker_id: 1,
            dp_rank: 0,
            potential_prefill_tokens: 16,
            potential_decode_blocks: 4,
            active_requests: 2,
        };

        assert_eq!(
            serde_json::to_string(&load).unwrap(),
            r#"{"worker_id":1,"dp_rank":0,"potential_prefill_tokens":16,"potential_decode_blocks":4,"active_requests":2}"#
        );
    }
}
