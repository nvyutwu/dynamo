// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{
    FindBestMatchAdmission,
    routing_host::{kv_selection::SelectionOutcome, request_guard::RouteObservation},
};
use dynamo_frontend_protocols::request_state::tracker::{
    RoutingDecisionCandidate, RoutingDecisionParameter, RoutingDecisionTrace,
};

/// Caps `routing_decision.candidates` in request traces; unset or 0 keeps every eligible worker.
const DECISION_TRACE_MAX_CANDIDATES_ENV: &str = "DYN_ROUTER_DECISION_TRACE_MAX_CANDIDATES";

fn decision_trace_max_candidates() -> usize {
    static MAX: std::sync::LazyLock<usize> =
        std::sync::LazyLock::new(|| match std::env::var(DECISION_TRACE_MAX_CANDIDATES_ENV) {
            Err(_) => 0,
            Ok(value) => value.trim().parse::<usize>().unwrap_or_else(|_| {
                tracing::warn!(
                    %value,
                    env = DECISION_TRACE_MAX_CANDIDATES_ENV,
                    "Ignoring invalid decision-trace candidate cap; expected a non-negative integer"
                );
                0
            }),
        });
    *MAX
}

/// Keeps the candidates needed to explain one decision: the selected and max-overlap workers
/// (always, even beyond `max`), then the least-loaded worker, then the highest effective overlap,
/// up to `max` rows. Input order is preserved. The second value is the uncapped count, `None`
/// when nothing was dropped.
fn cap_decision_candidates(
    candidates: Vec<RoutingDecisionCandidate>,
    max: usize,
) -> (Vec<RoutingDecisionCandidate>, Option<u64>) {
    if max == 0 || candidates.len() <= max {
        return (candidates, None);
    }
    let total = candidates.len() as u64;
    let load = |c: &RoutingDecisionCandidate| {
        (
            c.active_prefill_tokens,
            c.active_requests,
            c.worker_id,
            c.dp_rank,
        )
    };
    let mut keep: Vec<bool> = candidates
        .iter()
        .map(|c| c.selected || c.max_overlap)
        .collect();
    let mut kept = keep.iter().filter(|k| **k).count();
    let mut by_overlap: Vec<usize> = (0..candidates.len()).collect();
    by_overlap.sort_by(|&a, &b| {
        candidates[b]
            .effective_overlap_blocks
            .total_cmp(&candidates[a].effective_overlap_blocks)
            .then_with(|| load(&candidates[a]).cmp(&load(&candidates[b])))
    });
    let least_loaded = (0..candidates.len()).min_by_key(|&i| load(&candidates[i]));
    for i in least_loaded.into_iter().chain(by_overlap) {
        if kept >= max {
            break;
        }
        if !keep[i] {
            keep[i] = true;
            kept += 1;
        }
    }
    if kept == candidates.len() {
        return (candidates, None);
    }
    let capped = candidates
        .into_iter()
        .zip(keep)
        .filter_map(|(candidate, keep)| keep.then_some(candidate))
        .collect();
    (capped, Some(total))
}

fn request_trace_routing_decision(
    trace: dynamo_scheduler::host::RoutingDecisionTrace,
) -> RoutingDecisionTrace {
    let candidates = trace
        .candidates
        .into_iter()
        .map(|candidate| RoutingDecisionCandidate {
            worker_id: candidate.worker_id,
            dp_rank: candidate.dp_rank,
            eligible: candidate.eligible,
            selected: candidate.selected,
            max_overlap: candidate.max_overlap,
            total_cost_blocks: candidate.total_cost_blocks,
            effective_overlap_blocks: candidate.effective_overlap_blocks,
            device_overlap_blocks: candidate.device_overlap_blocks,
            host_overlap_blocks: candidate.host_overlap_blocks,
            disk_overlap_blocks: candidate.disk_overlap_blocks,
            shared_beyond_device_blocks: candidate.shared_beyond_device_blocks,
            raw_prefill_blocks: candidate.raw_prefill_blocks,
            active_prefill_tokens: candidate.active_prefill_tokens,
            prefill_cost_blocks: candidate.prefill_cost_blocks,
            decode_cost_blocks: candidate.decode_cost_blocks,
            active_requests: candidate.active_requests,
            active_request_cost_blocks: candidate.active_request_cost_blocks,
            overlap_credit_blocks: candidate.overlap_credit_blocks,
            overlap_credit_decay: candidate.overlap_credit_decay,
            effective_overlap_score_credit: candidate.effective_overlap_score_credit,
            adjusted_prefill_blocks: candidate.adjusted_prefill_blocks,
            base_score_blocks: candidate.base_score_blocks,
            preferred_taint_multiplier: candidate.preferred_taint_multiplier,
            decode_overlap_formula: candidate.decode_overlap_formula,
        })
        .collect();
    let (candidates, candidates_total) =
        cap_decision_candidates(candidates, decision_trace_max_candidates());
    RoutingDecisionTrace {
        schema: trace.schema,
        worker_type: trace.worker_type,
        policy: trace.policy,
        selection_reason: trace.selection_reason,
        candidate_scope: trace.candidate_scope,
        block_size: trace.block_size,
        request_blocks: trace.request_blocks,
        track_prefill_tokens: trace.track_prefill_tokens,
        selected_worker_id: trace.selected_worker_id,
        selected_dp_rank: trace.selected_dp_rank,
        max_overlap_worker_id: trace.max_overlap_worker_id,
        max_overlap_dp_rank: trace.max_overlap_dp_rank,
        avoidable_prefill_token_equivalents: trace.avoidable_prefill_token_equivalents,
        overlap_score_credit: trace.overlap_score_credit,
        overlap_score_credit_decay: trace.overlap_score_credit_decay,
        prefill_load_scale: trace.prefill_load_scale,
        host_cache_hit_weight: trace.host_cache_hit_weight,
        disk_cache_hit_weight: trace.disk_cache_hit_weight,
        shared_cache_multiplier: trace.shared_cache_multiplier,
        decode_active_request_weight: trace.decode_active_request_weight,
        router_temperature: trace.router_temperature,
        policy_parameters: trace
            .policy_parameters
            .into_iter()
            .map(|parameter| RoutingDecisionParameter {
                name: parameter.name,
                value: parameter.value,
            })
            .collect(),
        candidates,
        candidates_total,
    }
}

impl RoutingHost {
    #[allow(clippy::too_many_arguments)]
    async fn select_request_outcome(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        phase: RequestPhase,
        is_query_only: bool,
        affinity_target: Option<AffinityTarget>,
        planned_worker: Option<WorkerWithDpRank>,
        admission: FindBestMatchAdmission,
        budget: &CleanupBudget,
    ) -> Result<SelectionOutcome, Error> {
        let context_id = request.context().id().to_string();
        let staged_kv = StagedKv::for_request(request.content());
        let policy_class = request.metadata().get("policy-class").cloned();
        let session_context = request
            .agent_context
            .as_ref()
            .map(to_worker_selection_session_context);
        let routing_parts = RoutingRequestParts::new(request);
        let request_context = request.context().clone();
        let selection_future = self
            .select_worker_outcome(
                &context_id,
                request,
                routing_parts,
                phase,
                is_query_only,
                SelectionOptions {
                    pinned_target: match self.session_affinity_mode {
                        SessionAffinityMode::Hard => affinity_target,
                        SessionAffinityMode::Soft => None,
                    },
                    affinity_target: match self.session_affinity_mode {
                        SessionAffinityMode::Hard => None,
                        SessionAffinityMode::Soft => affinity_target,
                    },
                    planned_worker,
                    policy_class,
                    session_context,
                    admission,
                },
            )
            .instrument(tracing::info_span!("kv_router.select_worker"));

        let outcome = await_with_cleanup_policy(
            request_context.as_ref(),
            phase,
            staged_kv,
            "kv.select_worker",
            budget,
            selection_future,
        )
        .await??;
        if let SelectionOutcome::Routed(selection) = &outcome {
            self.check_current_kv_candidate(request, selection.worker.worker_id)?;
        }
        Ok(outcome)
    }

    async fn select_request(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        phase: RequestPhase,
        is_query_only: bool,
        affinity_target: Option<AffinityTarget>,
        budget: &CleanupBudget,
    ) -> Result<WorkerSelection, Error> {
        self.select_request_outcome(
            request,
            phase,
            is_query_only,
            affinity_target,
            None,
            FindBestMatchAdmission::WithAdmission,
            budget,
        )
        .await?
        .into_result()
    }

    pub(super) async fn select_with_affinity(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        phase: RequestPhase,
        is_query_only: bool,
        budget: &CleanupBudget,
    ) -> Result<(WorkerSelection, Option<Hold>), Error> {
        self.validate_explicit_worker(request.content(), phase)?;
        let select = || {
            self.select_with_session_affinity(request, phase, is_query_only, budget, |target| {
                self.select_request(request, phase, is_query_only, target, budget)
            })
        };
        if is_query_only {
            return select().await;
        }
        self.select_with_request_lifecycle(request, phase, select)
            .await
    }

    /// Claim or begin the classifier lifecycle for `request`, run the selection
    /// future built by `select` under it, and attach it to the selection.
    /// Selection failures either park the lifecycle for a migration retry or
    /// abort it with the cause.
    ///
    /// `select` is a constructor rather than a future so the selection future
    /// lives in exactly one slot: taking it by value gave the caller's future a
    /// second copy, and in debug builds that doubled footprint overflowed the
    /// test-thread stack under `block_on`.
    async fn select_with_request_lifecycle<Fut>(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        phase: RequestPhase,
        select: impl FnOnce() -> Fut,
    ) -> Result<(WorkerSelection, Option<Hold>), Error>
    where
        Fut: Future<Output = Result<(WorkerSelection, Option<Hold>), Error>>,
    {
        // Decode/aggregated routing owns the logical request's classifier.
        // A retry can run prefill again with the same MigrationState; that hop
        // must leave the parked decode lifecycle for the decode host to resume.
        match phase {
            RequestPhase::Prefill => return select().await,
            RequestPhase::Decode | RequestPhase::Aggregated => {}
        }
        let mut lifecycle = request
            .migration_state
            .as_ref()
            .and_then(|state| state.take_request_lifecycle());
        if lifecycle.is_none() {
            lifecycle = self
                .kv_router()
                .begin_request_lifecycle(request.context().id())
                .map_err(|error| classifier_failure_response(request.context().id(), &error))?
                .map(Box::new);
        }

        let (mut selection, affinity) = match select().await {
            Ok(selection) => selection,
            Err(error) => {
                if let Some(mut lifecycle) = lifecycle.take() {
                    if let Some(classifier_error) = classification_failure(&error) {
                        lifecycle.abort(Some(classifier_abort_error(classifier_error)));
                        return Err(classifier_failure_response(
                            request.context().id(),
                            classifier_error,
                        ));
                    }
                    if crate::migration::is_migratable(error.as_ref())
                        && crate::routing_policy::execution_requirements(request).allows_replay
                        && let Some(state) = request.migration_state.as_ref()
                    {
                        lifecycle.prepare_retry();
                        state.store_request_lifecycle(lifecycle);
                    } else {
                        lifecycle.abort(Some(
                            dynamo_frontend_protocols::request_state::migration::owned_abort_error(
                                error.as_ref(),
                            ),
                        ));
                    }
                }
                return Err(error);
            }
        };
        if let Some(lifecycle) = lifecycle.as_mut() {
            lifecycle.selected(selection.worker);
        }
        selection.request_lifecycle = lifecycle;
        Ok((selection, affinity))
    }

    fn route_signals(&self, selection: &WorkerSelection) -> RoutePlanSignals {
        let total_kv_blocks = match selection.selected_worker_load {
            Some(load) => load
                .total_kv_blocks
                .and_then(|blocks| blocks.try_into().ok()),
            None => self
                .kv_router()
                .workers_with_configs
                .borrow()
                .get(&selection.worker.worker_id)
                .and_then(WorkerConfigLike::total_kv_blocks),
        };
        RoutePlanSignals {
            worker: selection.worker,
            overlap_blocks: selection.overlap_amount,
            cached_tokens: selection.cached_tokens,
            potential_decode_blocks: selection.potential_decode_blocks,
            total_kv_blocks,
        }
    }

    pub(crate) async fn preview_kv_route(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        phase: RequestPhase,
    ) -> Result<RoutePreview, Error> {
        // The conditional route's first stage. The budget travels with the
        // preview into the plan and on into dispatch, so the whole route shares
        // one deadline.
        let budget = CleanupBudget::default();
        if self.kv_router_if_enabled().is_none() {
            return Err(anyhow::anyhow!("KV route previews require KV routing"));
        }
        self.validate_explicit_worker(request.content(), phase)?;

        let phase_label = phase.to_string();
        let route_guard = StageGuard::new(STAGE_ROUTE, &phase_label);
        let (outcome, _) = self
            .select_with_session_affinity(request, phase, true, &budget, |target| {
                self.select_request_outcome(
                    request,
                    phase,
                    true,
                    target,
                    None,
                    FindBestMatchAdmission::WithoutAdmission,
                    &budget,
                )
            })
            .await?;
        let selection = outcome.into_result()?;
        let signals = self.route_signals(&selection);
        drop(route_guard);
        Ok(RoutePreview {
            request_id: request.context().id().to_string(),
            phase,
            signals,
            budget,
        })
    }

    /// Select, admit and book a worker for `request` in `phase`: the one booking
    /// step every KV route takes, direct or previewed.
    ///
    /// `planned_worker` pins the worker a [`RoutePreview`] chose; the explicit
    /// worker check already ran for that preview, so it runs here only for a
    /// route without one. The returned plan owns the booking until
    /// [`Self::dispatch_kv_plan`] moves it into the request guard, or
    /// [`RoutePlan::abort`] releases it.
    pub(super) async fn plan_kv_route(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        phase: RequestPhase,
        planned_worker: Option<WorkerWithDpRank>,
        budget: CleanupBudget,
    ) -> Result<RoutePlan, Error> {
        if self.kv_router_if_enabled().is_none() {
            return Err(anyhow::anyhow!("KV route plans require KV routing"));
        }
        if planned_worker.is_none() {
            self.validate_explicit_worker(request.content(), phase)?;
        }

        let phase_label = phase.to_string();
        let route_guard = StageGuard::new(STAGE_ROUTE, &phase_label);
        let select = || {
            self.select_with_session_affinity(request, phase, false, &budget, |target| {
                let budget = &budget;
                async move {
                    self.select_request_outcome(
                        request,
                        phase,
                        false,
                        target,
                        planned_worker,
                        FindBestMatchAdmission::WithAdmission,
                        budget,
                    )
                    .await?
                    .into_result()
                }
            })
        };
        let (mut selection, affinity) = self
            .select_with_request_lifecycle(request, phase, select)
            .await?;
        drop(route_guard);
        Ok(RoutePlan {
            phase,
            cleanup: KvRequestCleanup::new(
                Arc::clone(self.kv_router()),
                request.context().id().to_string(),
                selection.worker,
                selection.booking.take(),
            ),
            selection,
            affinity,
            budget,
        })
    }

    pub(crate) async fn plan_kv_route_from_preview(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        preview: RoutePreview,
    ) -> Result<RoutePlan, Error> {
        if request.context().id() != preview.request_id {
            return Err(anyhow::anyhow!(
                "KV route preview belongs to request {}, not {}",
                preview.request_id,
                request.context().id(),
            ));
        }
        // Inherited, not restarted: this stage continues the route the preview
        // opened, on the preview's budget.
        self.plan_kv_route(
            request,
            preview.phase,
            Some(preview.signals.worker),
            preview.budget,
        )
        .await
    }

    pub(crate) async fn dispatch_kv_plan(
        &self,
        request: SingleIn<PreprocessedRequest>,
        plan: RoutePlan,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        self.dispatch_kv_plan_with_validation(request, plan, || async { Ok(()) })
            .await
    }

    pub(crate) async fn dispatch_kv_plan_with_validation<Fut>(
        &self,
        request: SingleIn<PreprocessedRequest>,
        plan: RoutePlan,
        validate: impl FnOnce() -> Fut + Send,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error>
    where
        Fut: Future<Output = Result<(), Error>> + Send,
    {
        let RoutePlan {
            phase,
            mut selection,
            cleanup,
            affinity,
            budget,
            ..
        } = plan;
        let mut guard = self
            .track_planned_selection(&request, &mut selection, phase, cleanup, &budget)
            .await?;
        if let Err(error) = validate().await {
            guard.abort(Some(error.as_ref())).await;
            return Err(error);
        }
        self.dispatch_selection(request, selection, phase, guard, &budget, affinity)
            .await
    }

    pub(crate) async fn prefill_worker_busy(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        threshold: f64,
    ) -> Result<bool, Error> {
        // A local budget is sound here and only here: the probe is pinned to
        // `RequestPhase::Prefill`, which never selects `DispatchWhenStopped`, so
        // nothing it runs can arm or spend a budget.
        let budget = CleanupBudget::default();
        if self.kv_router_if_enabled().is_none() {
            return Err(anyhow::anyhow!("prefill load probe requires KV routing"));
        }

        let (outcome, _) = self
            .select_with_session_affinity(request, RequestPhase::Prefill, true, &budget, |target| {
                self.select_request_outcome(
                    request,
                    RequestPhase::Prefill,
                    true,
                    target,
                    None,
                    FindBestMatchAdmission::WithoutAdmission,
                    &budget,
                )
            })
            .await?;
        match outcome {
            SelectionOutcome::Routed(selection) => selection
                .selected_worker_load
                .map(|load| load.prefill_load_exceeds(threshold))
                .ok_or_else(|| anyhow::anyhow!("advisory prefill selection returned no load")),
            SelectionOutcome::QueueRejected(_) => Ok(true),
        }
    }

    /// Move a plan's booking into a [`RequestGuard`] and record the routing
    /// decision for `phase`.
    pub(super) async fn track_planned_selection(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        selection: &mut WorkerSelection,
        phase: RequestPhase,
        cleanup: KvRequestCleanup,
        budget: &CleanupBudget,
    ) -> Result<RequestGuard, Error> {
        let context_id = request.context().id().to_string();
        let staged_kv = StagedKv::for_request(request.content());
        let request_context = request.context().clone();
        let routing_parts = RoutingRequestParts::new(request);
        let chooser = self.kv_router();
        let block_size = chooser.block_size() as usize;
        let selected_worker = selection.worker;
        let kv_route = selection
            .max_raw_cached_tokens
            .zip(selection.selected_raw_cached_tokens)
            .map(
                |(max_raw_cached_tokens, selected_raw_cached_tokens)| RouteObservation {
                    prompt_tokens: routing_parts.token_ids.len() as u64,
                    best_router_tokens: max_raw_cached_tokens as u64,
                    selected_router_tokens: selected_raw_cached_tokens as u64,
                },
            );
        let mut guard = RequestGuard::new_kv_with_cleanup(
            self.request_metrics.clone(),
            cleanup,
            request,
            phase,
            kv_route,
            selection.request_lifecycle.take(),
        );

        let record_result: Result<(), Error> = async {
            if chooser.indexer().records_routing_decisions() {
                let worker = selected_worker;
                let hashes = if let Some(hashes) = selection.routing_hashes.take() {
                    hashes
                } else {
                    let routing = request.routing.as_ref();
                    let mut tokens_with_hashes = TokensWithHashes::new(
                        routing_parts.token_ids.to_vec(),
                        chooser.block_size(),
                    )
                    .with_lookahead_tokens(chooser.lookahead_tokens());
                    if let Some(infos) = routing_parts.block_mm_infos {
                        tokens_with_hashes = tokens_with_hashes.with_mm_infos(infos.to_vec());
                    }
                    if let Some(lora_name) = routing.and_then(|r| r.lora_name.clone()) {
                        tokens_with_hashes = tokens_with_hashes.with_lora_name(lora_name);
                    }
                    if let Some(cache_namespace) = routing.and_then(|r| r.cache_namespace.clone()) {
                        tokens_with_hashes =
                            tokens_with_hashes.with_cache_namespace(cache_namespace);
                    }
                    let local_hashes = tokens_with_hashes.get_or_compute_block_hashes().to_vec();
                    let sequence_hashes = tokens_with_hashes.get_or_compute_seq_hashes().to_vec();
                    dynamo_kv_indexer::host::RoutingDecisionHashes {
                        local_hashes,
                        sequence_hashes,
                    }
                };
                let record_result = if guard.has_approximate_lru() {
                    await_with_cleanup_policy(
                        request_context.as_ref(),
                        phase,
                        staged_kv,
                        "kv.record_routing_decision",
                        budget,
                        guard.acquire_approximate_lru(hashes),
                    )
                    .await?
                } else {
                    await_with_cleanup_policy(
                        request_context.as_ref(),
                        phase,
                        staged_kv,
                        "kv.record_routing_decision",
                        budget,
                        chooser.record_routing_decision_hashes(hashes, worker),
                    )
                    .await?
                };
                if let Err(error) = record_result {
                    tracing::warn!(
                        request_id = %context_id,
                        worker_id = selection.worker.worker_id,
                        dp_rank = selection.worker.dp_rank,
                        error = %error,
                        "Failed to record routing decision"
                    );
                }
            }

            if let Some(ref tracker) = request.tracker {
                if let Some(trace) = selection.decision_trace.take() {
                    tracker.record_routing_decision_trace(request_trace_routing_decision(*trace));
                }
                let isl_blocks = routing_parts.token_ids.len().div_ceil(block_size);
                tracker.record_kv_hit(selection.effective_overlap_blocks, isl_blocks);
                tracker.record_isl(routing_parts.token_ids.len(), Some(selection.cached_tokens));
                tracker.record_worker(
                    selection.worker.worker_id,
                    Some(selection.worker.dp_rank),
                    chooser.worker_type(),
                );
                tracker.record_router_queue_depth(chooser.pending_count());
                if let Some(hit_rate) = tracker.kv_hit_rate() {
                    guard.request_metrics().kv_hit_rate.observe(hit_rate);
                }
            }
            guard
                .request_metrics()
                .input_sequence_tokens
                .with_label_values(&[phase.as_str(), &request.model])
                .observe(request.token_ids.len() as f64);
            Ok(())
        }
        .await;

        if let Err(error) = record_result {
            guard.abort(Some(error.as_ref())).await;
            return Err(error);
        }
        Ok(guard)
    }

    /// Send a tracked selection in `phase` and hand the response stream to its
    /// guard. On success the session-affinity hold, if any, is committed to the
    /// worker and its lease moves into the guard; a failed send under hard
    /// affinity invalidates a hold whose target is no longer valid.
    pub(super) async fn dispatch_selection(
        &self,
        request: SingleIn<PreprocessedRequest>,
        selection: WorkerSelection,
        phase: RequestPhase,
        mut guard: RequestGuard,
        budget: &CleanupBudget,
        affinity: Option<Hold>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        let context_id = request.context().id().to_string();
        let request_context = request.context().clone();
        let route_trace_context = get_route_trace_context(&request);
        let staged_kv = StagedKv::for_request(request.content());
        let phase_label = phase.to_string();
        let worker = selection.worker;
        if let Err(error) = self.check_current_kv_candidate(&request, worker.worker_id) {
            guard.abort(Some(error.as_ref())).await;
            return Err(error);
        }
        self.warn_if_output_replay_annotation_ignored(&request, &selection);

        let (mut backend_input, context) = request.into_parts();
        backend_input.routing_mut().dp_rank = Some(selection.worker.dp_rank);
        // The router owns the KV hint: the selection's hint policies composed it for this attempt
        // and worker, so it replaces any hint the request carried, and a retry replaces it again.
        backend_input.kv_hint = selection.kv_hint;
        // Stamped after admission, so the request's time in the router queue counts too.
        backend_input.stamp_elapsed_since_arrival();
        if let Some(priority) = selection.backend_priority {
            backend_input.routing_mut().priority = Some(priority);
        }
        let updated_request = context.map(|_| backend_input);
        guard.begin_dispatch(&phase_label, updated_request.content());

        let dispatch = self
            .inner
            .dispatch_kv_admitted(updated_request, selection.worker.worker_id);
        let route_span = tracing::info_span!(
            target: "request_span",
            "kv_router.route_request",
            otel.kind = "client",
            request_id = %context_id,
            worker_id = tracing::field::Empty,
            dp_rank = selection.worker.dp_rank,
            overlap_blocks = selection.overlap_amount,
            phase = ?phase,
            "request.attempt" = tracing::field::Empty,
            "request.outcome" = tracing::field::Empty,
            "migration.is_retry" = tracing::field::Empty,
            "migration.reason" = tracing::field::Empty,
            "migration.from_worker_id" = tracing::field::Empty,
            "migration.tokens_completed" = tracing::field::Empty,
            "cancellation.signal" = tracing::field::Empty,
            "error.type" = tracing::field::Empty,
            otel.status_code = tracing::field::Empty,
            otel.status_description = tracing::field::Empty,
        );
        record_route_span_start(
            &route_span,
            route_trace_context.as_deref(),
            selection.worker.worker_id,
        );
        let dispatch_result = await_with_cleanup_policy(
            request_context.as_ref(),
            phase,
            staged_kv,
            "kv.dispatch",
            budget,
            dispatch.instrument(route_span.clone()),
        )
        .await
        .and_then(|result| result);
        let response_stream = match dispatch_result {
            Ok(stream) => stream,
            Err(error) => {
                record_route_error(&route_span, error.as_ref());
                if self.session_affinity_mode == SessionAffinityMode::Hard
                    && !self.affinity_target_is_valid(route_target(worker))
                    && let Some(hold) = affinity
                {
                    hold.invalidate();
                }
                let typed_error = error
                    .chain()
                    .find_map(|cause| cause.downcast_ref::<DynamoError>().cloned());
                guard.record_migration_failure(typed_error);
                if !crate::migration::is_migratable(error.as_ref())
                    || !guard.release_for_retry().await
                {
                    guard.abort(Some(error.as_ref())).await;
                }
                return Err(error);
            }
        };

        if let Err(error) = self
            .accept_dispatch(
                &mut guard,
                affinity,
                route_target(worker),
                &response_stream.context(),
            )
            .await
        {
            record_route_error(&route_span, error.as_ref());
            return Err(error);
        }
        Ok(wrap_route_span(
            into_monitored_response(response_stream, guard),
            route_span,
        ))
    }

    fn warn_if_output_replay_annotation_ignored(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        selection: &WorkerSelection,
    ) {
        let Some(replay_key) = request.get_annotation_value(OUTPUT_REPLAY_ID_ANNOTATION_KEY) else {
            return;
        };
        let consumes_replay = self
            .kv_router()
            .workers_with_configs
            .borrow()
            .get(&selection.worker.worker_id)
            .and_then(|config| {
                config
                    .get_engine_specific::<bool>(OUTPUT_REPLAY_CONSUMER_RUNTIME_KEY)
                    .ok()
                    .flatten()
            })
            .unwrap_or(false);
        if consumes_replay {
            return;
        }

        tracing::warn!(
            replay_key,
            worker_id = selection.worker.worker_id,
            dp_rank = selection.worker.dp_rank,
            "request has output token replay annotation but selected worker has not declared replay-token consumption"
        );
    }

    /// The prefill leg: book a prefill worker, let `prepare` rewrite the request
    /// for it, then send. A failed `prepare` gives the booking back.
    pub(super) async fn select_and_dispatch_kv_prefill<M, F>(
        &self,
        mut request: SingleIn<PreprocessedRequest>,
        prepare: F,
    ) -> Result<PrefillDispatch<M>, Error>
    where
        F: FnOnce(&mut PreprocessedRequest, AffinityTarget) -> Result<M, Error>,
    {
        let plan = self
            .plan_kv_route(
                &request,
                RequestPhase::Prefill,
                None,
                CleanupBudget::default(),
            )
            .await?;
        let metadata = match prepare(&mut request, route_target(plan.worker())) {
            Ok(metadata) => metadata,
            Err(error) => {
                plan.abort(Some(&error)).await;
                return Err(error);
            }
        };
        let booking = plan.attempt_release();
        let stream = self.dispatch_kv_plan(request, plan).await?;
        Ok(PrefillDispatch {
            metadata,
            stream,
            booking,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(
        worker_id: u64,
        effective_overlap_blocks: f64,
        active_prefill_tokens: usize,
        active_requests: usize,
    ) -> RoutingDecisionCandidate {
        RoutingDecisionCandidate {
            worker_id,
            dp_rank: 0,
            eligible: true,
            selected: false,
            max_overlap: false,
            total_cost_blocks: 0.0,
            effective_overlap_blocks,
            device_overlap_blocks: effective_overlap_blocks,
            host_overlap_blocks: 0.0,
            disk_overlap_blocks: 0.0,
            shared_beyond_device_blocks: 0,
            raw_prefill_blocks: 0.0,
            active_prefill_tokens,
            prefill_cost_blocks: 0.0,
            decode_cost_blocks: 0.0,
            active_requests,
            active_request_cost_blocks: 0.0,
            overlap_credit_blocks: 0.0,
            overlap_credit_decay: 1.0,
            effective_overlap_score_credit: 1.0,
            adjusted_prefill_blocks: 0.0,
            base_score_blocks: 0.0,
            preferred_taint_multiplier: None,
            decode_overlap_formula: false,
        }
    }

    /// Ten workers: 2 holds the longest prefix, 7 was selected, 5 is the least loaded,
    /// and 4 and 8 tie for the next-longest prefix (8 is less loaded).
    fn ten_candidates() -> Vec<RoutingDecisionCandidate> {
        let mut candidates = vec![
            candidate(0, 1.0, 900, 3),
            candidate(1, 0.0, 800, 3),
            candidate(2, 9.0, 5000, 6),
            candidate(3, 3.0, 700, 2),
            candidate(4, 8.0, 600, 4),
            candidate(5, 1.0, 0, 0),
            candidate(6, 2.0, 400, 1),
            candidate(7, 2.0, 100, 1),
            candidate(8, 8.0, 300, 2),
            candidate(9, 0.0, 200, 1),
        ];
        candidates[2].max_overlap = true;
        candidates[7].selected = true;
        candidates
    }

    fn worker_ids(candidates: &[RoutingDecisionCandidate]) -> Vec<u64> {
        candidates.iter().map(|c| c.worker_id).collect()
    }

    fn trace(
        candidates: Vec<RoutingDecisionCandidate>,
        candidates_total: Option<u64>,
    ) -> RoutingDecisionTrace {
        RoutingDecisionTrace {
            schema: "dynamo.router.decision.v1".to_string(),
            worker_type: "aggregated".to_string(),
            policy: "default".to_string(),
            selection_reason: "minimum_cost".to_string(),
            candidate_scope: "eligible_workers_only".to_string(),
            block_size: 256,
            request_blocks: 10,
            track_prefill_tokens: true,
            selected_worker_id: 7,
            selected_dp_rank: 0,
            max_overlap_worker_id: 2,
            max_overlap_dp_rank: 0,
            avoidable_prefill_token_equivalents: 0.0,
            overlap_score_credit: 1.0,
            overlap_score_credit_decay: 1.0,
            prefill_load_scale: 1.0,
            host_cache_hit_weight: 0.0,
            disk_cache_hit_weight: 0.0,
            shared_cache_multiplier: 0.0,
            decode_active_request_weight: 0.0,
            router_temperature: 0.0,
            policy_parameters: Vec::new(),
            candidates,
            candidates_total,
        }
    }

    #[test]
    fn cap_decision_candidates_keeps_all_without_cap_or_when_within_cap() {
        let (kept, total) = cap_decision_candidates(ten_candidates(), 0);
        assert_eq!(worker_ids(&kept), (0..10).collect::<Vec<u64>>());
        assert_eq!(total, None);

        let (kept, total) = cap_decision_candidates(ten_candidates(), 10);
        assert_eq!(kept.len(), 10);
        assert_eq!(total, None);

        let (kept, total) = cap_decision_candidates(ten_candidates(), 64);
        assert_eq!(kept.len(), 10);
        assert_eq!(total, None);
    }

    #[test]
    fn cap_decision_candidates_keeps_decision_rows_in_input_order() {
        // Selected (7) and max-overlap (2) first, then the least-loaded worker (5).
        let (kept, total) = cap_decision_candidates(ten_candidates(), 3);
        assert_eq!(worker_ids(&kept), vec![2, 5, 7]);
        assert_eq!(total, Some(10));
        assert!(kept.iter().any(|c| c.selected && c.worker_id == 7));
        assert!(kept.iter().any(|c| c.max_overlap && c.worker_id == 2));

        // Then the longest remaining prefix; the 4/8 tie goes to the less-loaded worker 8.
        let (kept, total) = cap_decision_candidates(ten_candidates(), 4);
        assert_eq!(worker_ids(&kept), vec![2, 5, 7, 8]);
        assert_eq!(total, Some(10));

        let (kept, _) = cap_decision_candidates(ten_candidates(), 5);
        assert_eq!(worker_ids(&kept), vec![2, 4, 5, 7, 8]);
    }

    #[test]
    fn cap_decision_candidates_fills_by_overlap_when_selected_is_least_loaded() {
        let mut candidates = ten_candidates();
        candidates[5].active_prefill_tokens = 1000;
        // Worker 7 (selected, 100 prefill tokens) is now the least loaded; the third row
        // comes from the overlap ranking instead.
        let (kept, total) = cap_decision_candidates(candidates, 3);
        assert_eq!(worker_ids(&kept), vec![2, 7, 8]);
        assert_eq!(total, Some(10));
    }

    #[test]
    fn cap_decision_candidates_keeps_must_keep_rows_beyond_cap() {
        let (kept, total) = cap_decision_candidates(ten_candidates(), 1);
        assert_eq!(worker_ids(&kept), vec![2, 7]);
        assert_eq!(total, Some(10));

        let (kept, total) = cap_decision_candidates(ten_candidates(), 2);
        assert_eq!(worker_ids(&kept), vec![2, 7]);
        assert_eq!(total, Some(10));

        // Two workers, one selected and the other holding the longest prefix: a cap of 1
        // drops nothing, so the list is complete and carries no total.
        let mut two = vec![candidate(0, 4.0, 900, 2), candidate(1, 0.0, 0, 0)];
        two[0].max_overlap = true;
        two[1].selected = true;
        let (kept, total) = cap_decision_candidates(two, 1);
        assert_eq!(worker_ids(&kept), vec![0, 1]);
        assert_eq!(total, None);

        // Same worker selected and max-overlap: a cap of 1 keeps that row only.
        let mut two = vec![candidate(0, 4.0, 900, 2), candidate(1, 0.0, 0, 0)];
        two[0].max_overlap = true;
        two[0].selected = true;
        let (kept, total) = cap_decision_candidates(two, 1);
        assert_eq!(worker_ids(&kept), vec![0]);
        assert_eq!(total, Some(2));
    }

    #[test]
    fn routing_decision_json_reports_candidates_total_only_when_capped() {
        let (kept, total) = cap_decision_candidates(ten_candidates(), 0);
        let value = serde_json::to_value(trace(kept, total)).unwrap();
        assert!(value.get("candidates_total").is_none());
        assert_eq!(value["candidates"].as_array().unwrap().len(), 10);

        let (kept, total) = cap_decision_candidates(ten_candidates(), 3);
        let value = serde_json::to_value(trace(kept, total)).unwrap();
        assert_eq!(value["candidates_total"], 10);
        assert_eq!(value["candidates"].as_array().unwrap().len(), 3);

        let round_trip: RoutingDecisionTrace = serde_json::from_value(value).unwrap();
        assert_eq!(round_trip.candidates_total, Some(10));
    }
}
