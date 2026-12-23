# SPDX-License-Identifier: Apache-2.0
from functools import cached_property

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.request import Request, RequestStatus

import vllm_gaudi.envs as gaudi_envs
from vllm_gaudi.v1.core.sched.hpu_scheduler import HPUScheduler


class HPUAsyncScheduler(HPUScheduler, AsyncScheduler):

    def schedule(self, throttle_prefills: bool = False):
        """HPU override: fix stale cached-token accounting after preemption.

        After preemption a request is requeued with num_computed_tokens reset.
        On the next schedule() the OffloadingConnector may assign new external
        cache hits, raising num_external_computed_tokens above the stale
        num_cached_tokens (which upstream only refreshes when negative). After
        super().schedule() has advanced num_computed_tokens for this step, we
        post-process running requests to detect this staleness
        (num_cached_tokens < num_external_computed_tokens) and resync
        num_cached_tokens.

        NOTE: only requests that were actually scheduled this step land in
        self.running here; a request requeued by the connector but not yet
        re-scheduled stays in self.waiting and the inconsistency persists
        until it is picked up. The Prometheus clamp in vllm_gaudi/utils.py
        guards the metrics path during that window.

        Args:
            throttle_prefills: Forwarded verbatim to the base scheduler. Added
                upstream by vllm-project/vllm#44558, which made EngineCore call
                ``schedule(self._should_throttle_prefills())`` positionally.
        """
        self._step_prefill_req_ids: set[str] = set()
        output = super().schedule(throttle_prefills)
        for request in self.running:
            # vLLM Request no longer exposes num_cached_tokens on newer
            # branches. Keep the old fix only when the field exists.
            if (hasattr(request, "num_cached_tokens")
                    and request.num_cached_tokens < request.num_external_computed_tokens):
                request.num_cached_tokens = request.num_computed_tokens
        return output

    @cached_property
    def _min_prefill_chunk(self) -> int:
        """``VLLM_HPU_MIN_PREFILL_CHUNK``: smallest first chunk of a new prefill
        that may join a step already carrying another prefill (0 = off)."""
        value = gaudi_envs.VLLM_HPU_MIN_PREFILL_CHUNK.strip()
        if not value:
            return 0
        try:
            return max(int(value), 0)
        except ValueError:
            return 0

    def _clip_prefill_chunk_end(self, request: Request, num_computed_tokens: int, num_new_tokens: int) -> int:
        """HPU override: with ``VLLM_HPU_MIN_PREFILL_CHUNK`` set, defer a waiting
        request whose first chunk would be smaller than
        min(threshold, remaining tokens) while another prefill is in the step.

        The HPU runner executes each prefill of a hybrid model as a separate
        pass, so a small head chunk in the leftover budget costs a full extra
        pass. Returning 0 makes the base scheduler requeue the request for the
        next step. Running requests and lone prefills are never deferred.
        """
        num_new_tokens = super()._clip_prefill_chunk_end(request, num_computed_tokens, num_new_tokens)
        min_chunk = self._min_prefill_chunk
        if min_chunk == 0 or num_new_tokens == 0:
            return num_new_tokens
        remaining = request.num_tokens - num_computed_tokens
        if (request.status != RequestStatus.RUNNING and num_new_tokens < min(min_chunk, remaining)
                and any(r.request_id in self._step_prefill_req_ids for r in self.running)):
            return 0
        if remaining > 1:
            self._step_prefill_req_ids.add(request.request_id)
        return num_new_tokens

    def _update_request_with_output(self, request: Request, new_token_ids: list[int],
                                    **kwargs) -> tuple[list[int], bool]:
        # HPU may complete prompt processing and generate logits for a request
        # even if the scheduler only scheduled a partial chunk (where
        # num_output_placeholders is 0). We must discard these spurious tokens
        # to prevent assertion failures in the base class and to avoid
        # corrupting the request state.
        #
        # **kwargs keeps this override version-agnostic across upstream
        # signature drift. vllm-project/vllm#48245 added an `is_stale: bool`
        # parameter that Scheduler.update_from_output now forwards by keyword
        # (`is_stale=output_is_stale`); older branches call with just
        # (request, new_token_ids). Capturing extra keywords and forwarding
        # them verbatim to super() lets a single override work against both.
        #
        # is_stale=True marks the in-flight output frame of a request that was
        # preempted while that frame was on the device. #48245 zeroes
        # num_output_placeholders at preemption, so such a frame now matches the
        # condition below even though upstream intends to deliver it. Swallowing
        # it forces a regenerate, and under KV pressure the request is
        # re-preempted the step it resumes, multiplying preemptions for the same
        # delivered output. The spurious partial-chunk token above is not a stale
        # delivery, so it stays discarded, and pre-#48245 branches never pass the
        # keyword, making this a no-op there.
        is_stale = kwargs.get("is_stale", False)
        if request.num_output_placeholders == 0 and len(new_token_ids) > 0 and not is_stale:
            # If the discard flag was set (e.g. from preemption), reset it here
            # since we are effectively discarding the token anyway.
            #
            # vLLM removed the Request.discard_latest_async_tokens boolean on
            # newer branches. vllm-project/vllm#48245 replaced the whole
            # forced-preemption discard mechanism with
            # num_stale_output_tokens/drop_stale_output on Request, draining
            # stale in-flight frames inside the base Scheduler via the is_stale
            # path; the pinned SHA follows that lineage, so the attribute no
            # longer exists. getattr keeps this override version-agnostic:
            # reset the legacy flag when present, otherwise skip silently.
            if getattr(request, "discard_latest_async_tokens", False):
                request.discard_latest_async_tokens = False
            return [], False

        return super()._update_request_with_output(request, new_token_ids, **kwargs)
