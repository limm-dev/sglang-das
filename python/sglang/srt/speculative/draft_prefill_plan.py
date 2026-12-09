"""Select completed GLM NextN query rows without changing the KV producers."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.common import is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


@dataclass
class DraftPrefillPlan:
    complete: tuple[bool, ...]
    next_prompt_tokens: tuple[int | None, ...]
    request_indices: torch.Tensor
    local_rows: torch.Tensor
    local_query_lens: list[int]
    max_rank_rows: int
    gather_rows: torch.Tensor

    @property
    def num_queries(self) -> int:
        return self.request_indices.numel()

    @property
    def num_local_queries(self) -> int:
        return self.local_rows.numel()

    @classmethod
    def build(cls, lengths, complete, successors, cp_size, cp_rank, device):
        requests, local_rows, gather_locations = [], [], []
        counts = [0] * cp_size
        query_lens = [0] * len(complete)
        for i, (end, done) in enumerate(zip(accumulate(lengths), complete)):
            if done:
                row, owner = divmod(end - 1, cp_size)
                requests.append(i)
                gather_locations.append((owner, counts[owner]))
                counts[owner] += 1
                if owner == cp_rank:
                    local_rows.append(row)
                    query_lens[i] = 1
        max_rows = max(counts)
        pin = is_pin_memory_available(device)

        def indices(values):
            return torch.tensor(values, dtype=torch.long, pin_memory=pin).to(
                device, non_blocking=True
            )

        return cls(
            tuple(complete),
            tuple(successors),
            indices(requests),
            indices(local_rows),
            query_lens,
            max_rows,
            indices([rank * max_rows + row for rank, row in gather_locations]),
        )

    def select_local(self, value: torch.Tensor) -> torch.Tensor:
        # Gather FP8 as bytes on PyTorch builds without FP8 index_select.
        if value.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            return (
                value.view(torch.uint8)
                .index_select(0, self.local_rows)
                .view(value.dtype)
            )
        return value.index_select(0, self.local_rows)

    def gather(self, value: torch.Tensor) -> torch.Tensor:
        assert value.shape[0] == self.num_local_queries
        if self.num_queries == 0:
            return value
        from sglang.srt.distributed.device_communicators.pynccl_allocator import (
            use_symmetric_memory,
        )
        from sglang.srt.layers.dp_attention import (
            attn_cp_all_gather_into_tensor,
            is_allocation_symmetric,
        )
        from sglang.srt.runtime_context import get_parallel

        group = get_parallel().attn_cp_group
        padded = value.new_zeros((self.max_rank_rows, *value.shape[1:]))
        padded[: value.shape[0]].copy_(value)
        with use_symmetric_memory(group, disabled=not is_allocation_symmetric()):
            gathered = value.new_empty(
                (group.world_size * self.max_rank_rows, *value.shape[1:])
            )
        attn_cp_all_gather_into_tensor(gathered, padded)
        return gathered.index_select(0, self.gather_rows)

    def scatter_requests(self, value: torch.Tensor, fill_value=0) -> torch.Tensor:
        result = value.new_full((len(self.complete), *value.shape[1:]), fill_value)
        return result.index_copy_(0, self.request_indices, value)


def get_draft_prefill_plan(forward_batch) -> DraftPrefillPlan | None:
    return getattr(forward_batch.spec_info, "prefill_plan", None)


def maybe_plan_draft_prefill(
    batch: ScheduleBatch, runner: ModelRunner, *, topk: int, hidden_before_norm: bool
) -> DraftPrefillPlan | None:
    if not envs.SGLANG_GLM_DRAFT_PREFILL_TAIL_ROWS.get():
        return None

    from sglang.srt.eplb.lplb_solver import get_global_lplb_solver
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
    from sglang.srt.layers.cp.interleave import InterleaveCPStrategy
    from sglang.srt.layers.cp.padding import get_cp_padding_align_size
    from sglang.srt.layers.cp.utils import enable_cp_v2, get_cp_strategy
    from sglang.srt.layers.moe.mega_moe import get_hcu_mega_moe_runtime
    from sglang.srt.layers.moe.utils import get_deepep_mode, get_moe_a2a_backend
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.runner.eager_runner import EagerRunner
    from sglang.srt.runtime_context import (
        configured_moe_dp_size,
        get_exec,
        get_parallel,
        get_spec,
    )
    from sglang.srt.utils import is_hcu
    from sglang.srt.utils.common import ceil_align

    model, backend, args = runner.model, runner.attn_backend, runner.server_args
    lengths, complete = batch.extend_lens, batch.draft_prefill_complete
    successors = batch.draft_prefill_next_prompt_tokens
    parallel, spec, execution = get_parallel(), get_spec(), get_exec()
    cp = parallel.attn_cp_size
    if not (
        is_hcu()
        and args.disaggregation_mode == "prefill"
        and type(model).__name__ == "GlmMoeDsaForCausalLMNextN"
        and (model.config.hidden_size, model.config.num_hidden_layers) == (6144, 78)
        and runner.layer_info.num_effective_layers == 1
        and parallel.tp_size == cp == parallel.moe_ep_size == 8
        and parallel.attn_tp_size == parallel.moe_tp_size == parallel.pp_size == 1
        and parallel.attn_dp_size == configured_moe_dp_size() == 1
        and not parallel.dcp_enabled
        and parallel.attn_cp_group.ranks == parallel.moe_ep_group.ranks
        and batch.forward_mode == ForwardMode.EXTEND
        and enable_cp_v2()
        and isinstance(get_cp_strategy(), InterleaveCPStrategy)
        and parallel.dsa_prefill_cp_mode == "round-robin-split"
        # Short requests can disappear from a rank's ragged KV table.
        and complete
        and min(lengths) >= cp
        and not (
            args.enable_torch_compile
            or args.enable_lora
            or execution.overlap.enable_two_batch_overlap
        )
        and (
            runner.prefill_cuda_graph_runner is None
            or isinstance(runner.prefill_cuda_graph_runner, EagerRunner)
        )
        and isinstance(backend, DeepseekSparseAttnBackend)
        and not backend.enable_auto_select_prefill_impl
        and backend.dsa_prefill_impl == "flashmla_sparse"
        and backend.dsa_topk_backend.is_sgl_kernel()
        and backend.hisparse_coordinator is None
        and backend.dsa_kv_cache_store_fp8
        and backend.kv_cache_dim == 656
        and runner.dtype == torch.bfloat16
        and not (
            batch.is_prefill_only
            or hidden_before_norm
            or spec.enable_multi_layer_eagle
            or spec.speculative_use_rejection_sampling
        )
        and topk == 1
        and batch.input_embeds is None
        and not any(req.multimodal_inputs is not None for req in batch.reqs)
        and not (
            execution.features.enable_return_indexer_topk
            or execution.features.enable_return_routed_experts
        )
        and not model.logits_processor.use_tp_lm_head_all_to_all
        and execution.moe.ep_dispatch_algorithm in (None, "static")
        and not (
            execution.moe.enable_eplb or envs.SGLANG_SIMULATED_EXPERT_BALANCE.get()
        )
    ):
        return None

    decoder = model.model.decoder
    experts, a2a = decoder.mlp.experts, get_moe_a2a_backend()
    if a2a.is_megamoe():
        # Keep the same backend as an unpruned prefill batch.
        rank_rows = ceil_align(
            (sum(lengths) + cp - 1) // cp, get_cp_padding_align_size()
        )
        if not (
            getattr(experts, "_mega_moe_weights_built", False)
            and getattr(experts, "_mega_moe_hcu_w4a8_weights", False)
            and get_hcu_mega_moe_runtime() == "megamoe"
            and rank_rows
            <= envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
        ):
            return None
    elif not (a2a.is_deepep() and get_deepep_mode().resolve(True).is_normal()):
        return None
    if (
        get_global_lplb_solver(decoder.mlp.layer_id) is not None
        or not model.model.supports_tail_row_quantization()
    ):
        return None
    return DraftPrefillPlan.build(
        lengths, complete, successors, cp, parallel.attn_cp_rank, batch.input_ids.device
    )
