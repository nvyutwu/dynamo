// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod support;

use std::collections::HashMap;

use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::worker_selection::*;
use dynamo_scheduler::host::{SchedulingRequest, WorkerSelector};
use dynamo_slot_tracker::WorkerLoadProjection;
use support::{TestWorker, fixture, selection_input};

const PD_POLICY_YAML: &str = r#"
worker_selection:
  prefill:
    type: dynamo-two-tier-cost-fn
    parameters:
      cache_threshold: 0.0
      balance_abs_threshold: 1000000
      balance_rel_threshold: 1.1
  decode:
    type: dynamo-default-cost-fn
default_policy_class: standard
policy_classes:
  - name: standard
    quantum: 8192
    queue_policy: wspt
    prefill_busy_threshold_frac: 1.0
    request_queue_limit_per_worker: 8
"#;

const BLOCK_SIZE: u32 = 16;
const PROMPT_BLOCKS: usize = 8;

struct Rank {
    worker: WorkerWithDpRank,
    device_blocks: usize,
    host_blocks: usize,
    active_requests: usize,
    active_decode_blocks: usize,
}

fn rank(
    id: u64,
    dp_rank: u32,
    device_blocks: usize,
    host_blocks: usize,
    active_requests: usize,
    active_decode_blocks: usize,
) -> Rank {
    Rank {
        worker: WorkerWithDpRank::new(id, dp_rank),
        device_blocks,
        host_blocks,
        active_requests,
        active_decode_blocks,
    }
}

fn request(
    ranks: &[Rank],
    host_cache_hit_weight: f64,
) -> (HashMap<u64, TestWorker>, SchedulingRequest) {
    let (workers, mut request) = fixture(2, PROMPT_BLOCKS * BLOCK_SIZE as usize);
    request.overlap = Default::default();
    request.worker_loads.clear();
    for rank in ranks {
        let overlap = rank.device_blocks as f64 + host_cache_hit_weight * rank.host_blocks as f64;
        let tiers = &mut request.overlap.tier_overlap_blocks;
        tiers.device.insert(rank.worker, rank.device_blocks);
        tiers.host_pinned.insert(rank.worker, rank.host_blocks);
        request
            .overlap
            .effective_overlap_blocks
            .insert(rank.worker, overlap);
        request
            .overlap
            .effective_cached_tokens
            .insert(rank.worker, (overlap * BLOCK_SIZE as f64) as usize);
        request.worker_loads.insert(
            rank.worker,
            WorkerLoadProjection {
                active_requests: rank.active_requests,
                active_decode_blocks: rank.active_decode_blocks,
                ..Default::default()
            },
        );
    }
    (workers, request)
}

fn select(
    yaml: Option<&str>,
    worker_type: WorkerType,
    host_cache_hit_weight: f64,
    ranks: &[Rank],
) -> WorkerWithDpRank {
    let policy_file = tempfile::NamedTempFile::new().unwrap();
    let mut config = KvRouterConfig {
        host_cache_hit_weight,
        ..Default::default()
    };
    if let Some(yaml) = yaml {
        std::fs::write(policy_file.path(), yaml).unwrap();
        config.router_policy_config = Some(policy_file.path().display().to_string());
    }
    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    let factory = registry
        .resolve(&config)
        .expect("policy file must resolve")
        .expect("registry must produce a factory");
    let policy = factory(WorkerSelectionPolicyContext::new(
        &SelectionConfig::from(&config),
        worker_type,
        RoutingPartitionRef::new("model", "default"),
    ));
    let (workers, request) = request(ranks, host_cache_hit_weight);
    policy
        .select_worker(selection_input(&workers, &request, BLOCK_SIZE))
        .unwrap()
        .worker
}

#[test]
fn prefill_role_follows_host_weighted_cache_despite_load() {
    let ranks = [
        rank(0, 0, 0, 0, 0, 0),
        rank(0, 1, 2, 6, 40, 0),
        rank(1, 0, 4, 0, 1, 0),
        rank(1, 1, 0, 0, 0, 0),
    ];
    let prefill = |weight| select(Some(PD_POLICY_YAML), WorkerType::Prefill, weight, &ranks);
    assert_eq!(prefill(0.75), WorkerWithDpRank::new(0, 1));
    assert_eq!(prefill(0.0), WorkerWithDpRank::new(1, 0));
}

#[test]
fn prefill_role_without_cache_goes_to_the_least_loaded_rank() {
    let ranks = [
        rank(0, 0, 0, 0, 3, 0),
        rank(0, 1, 0, 0, 2, 0),
        rank(1, 0, 0, 0, 1, 0),
        rank(1, 1, 0, 0, 4, 0),
    ];
    assert_eq!(
        select(Some(PD_POLICY_YAML), WorkerType::Prefill, 0.75, &ranks),
        WorkerWithDpRank::new(1, 0)
    );
}

#[test]
fn decode_role_uses_the_default_policy() {
    let ranks = [
        rank(0, 0, 0, 0, 0, 90),
        rank(0, 1, 0, 0, 0, 40),
        rank(1, 0, 0, 0, 0, 70),
        rank(1, 1, 0, 0, 0, 5),
    ];
    for yaml in [Some(PD_POLICY_YAML), None] {
        assert_eq!(
            select(yaml, WorkerType::Decode, 0.75, &ranks),
            WorkerWithDpRank::new(1, 1)
        );
    }
}

#[test]
fn default_policy_weighs_host_cache() {
    let ranks = [
        rank(0, 0, 0, 0, 0, 0),
        rank(0, 1, 2, 6, 0, 0),
        rank(1, 0, 4, 0, 0, 0),
        rank(1, 1, 0, 0, 0, 0),
    ];
    let aggregated = |weight| select(None, WorkerType::Aggregated, weight, &ranks);
    assert_eq!(aggregated(0.75), WorkerWithDpRank::new(0, 1));
    assert_eq!(aggregated(0.0), WorkerWithDpRank::new(1, 0));
}
