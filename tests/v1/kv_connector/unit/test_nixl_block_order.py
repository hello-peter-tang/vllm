# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only Pull placement tests using the real block pool and connector metadata."""

import pytest
import torch

from vllm.config import CacheConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.block_order import (
    order_blocks,
    paired_ranges,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import (
    NixlPullConnectorScheduler,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    ManagerConfig,
)
from vllm.v1.request import Request, RequestStatus

SOURCE = [1, 10, 11, 12, 13, 20, 21, 22]
SELECTED = [50, 42, 41, 40, 33, 32, 31, 30]
MATCHED = [50, 30, 31, 32, 33, 40, 41, 42]


def _scheduler(mode, name="NixlPullConnector", trace=False):
    config = VllmConfig(
        cache_config=CacheConfig(block_size=16),
        kv_transfer_config=KVTransferConfig(
            kv_connector=name,
            kv_role="kv_both",
            kv_connector_extra_config={
                "pull_block_order": mode,
                "trace_pull_block_order": trace,
            },
        ),
    )
    group = KVCacheGroup(
        kv_cache_specs={
            "layer": AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16
            )
        },
        manager_config=ManagerConfig(
            FullAttentionManager, FullAttentionManager.Params()
        ),
        block_size=16,
    )
    layout = KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=[group])
    manager = KVCacheManager(
        layout, max_model_len=512, scheduler_block_size=16, hash_block_size=16
    )
    connector = NixlPullConnectorScheduler(config, "test", layout)
    connector.bind_kv_cache_manager(manager)
    return manager, connector


def _fragment_pool(manager):
    pool = manager.block_pool
    held = pool.get_new_blocks(pool.get_num_free_blocks())
    by_id = {b.block_id: b for b in held}
    pool.free_blocks([by_id[i] for i in SELECTED])
    return by_id


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("original", SELECTED), ("ascending", sorted(SELECTED)), ("match", MATCHED)],
)
def test_pull_block_order(mode, expected):
    manager, connector = _scheduler(mode, "NixlConnector")
    pool = manager.block_pool
    by_id = _fragment_pool(manager)
    n = 16 * len(SOURCE) - 3
    prefill = Request("p", [1] * n, SamplingParams(max_tokens=1), None)
    prefill.num_computed_tokens = n
    prefill.kv_transfer_params = {"do_remote_decode": True}
    prefill.status = RequestStatus.FINISHED_LENGTH_CAPPED
    _, params = connector.request_finished(prefill, (SOURCE.copy(),))
    assert params is not None
    assert ("remote_full_block_size" in params) == (mode != "original")
    request = Request("d", [1] * n, SamplingParams(max_tokens=10), None)
    request.kv_transfer_params = params
    assert connector.get_num_new_matched_tokens(request, 0) == (n, True)
    assert (
        manager.allocate_slots(
            request,
            num_new_tokens=0,
            num_external_computed_tokens=n,
            delay_cache_blocks=True,
        )
        is not None
    )
    blocks = manager.get_blocks("d")
    connector.update_state_after_alloc(request, blocks, n)
    meta = connector.build_connector_meta(SchedulerOutput.make_empty()).reqs_to_recv[
        "d"
    ]
    assert meta.local_block_ids[0] == expected
    assert meta.remote is not None
    assert meta.remote.block_ids[0] == SOURCE
    assert [b.block_id for b in blocks.blocks[0]] == expected
    assert all(by_id[i].ref_cnt == 1 for i in SELECTED)
    manager.free(request)
    assert pool.get_num_free_blocks() == len(SELECTED)


def test_cached_prefix_is_not_reordered():
    init_none_hash(sha256)
    manager, connector = _scheduler("match", trace=True)
    hasher = get_request_block_hasher(16, sha256)
    warm = Request(
        "warm", [2] * 16, SamplingParams(max_tokens=1), None, block_hasher=hasher
    )
    assert manager.allocate_slots(warm, num_new_tokens=16) is not None
    prefix_id = manager.get_block_ids("warm")[0][0]

    _fragment_pool(manager)
    n = 16 * (1 + len(SOURCE))
    req = Request("d", [2] * n, SamplingParams(max_tokens=1), None, block_hasher=hasher)
    req.kv_transfer_params = dict(
        do_remote_prefill=True,
        remote_engine_id="p",
        remote_request_id="p",
        remote_host="localhost",
        remote_port=1234,
        remote_block_ids=[[99, *SOURCE]],
        tp_size=1,
        pp_size=1,
        dcp_size=1,
        transfer_mode="pull",
        remote_full_block_size=16,
        remote_num_tokens=n,
    )
    cached, local, _ = manager.get_computed_blocks(req)
    assert local == 16
    external, async_load = connector.get_num_new_matched_tokens(req, local)
    assert async_load and external == n - local
    assert (
        manager.allocate_slots(
            req,
            num_new_tokens=0,
            num_new_computed_tokens=local,
            new_computed_blocks=cached,
            num_external_computed_tokens=external,
            delay_cache_blocks=True,
        )
        is not None
    )
    assert manager.get_block_ids("d")[0] == [prefix_id, *MATCHED]
    connector.update_state_after_alloc(req, manager.get_blocks("d"), external)
    meta = connector.build_connector_meta(SchedulerOutput.make_empty()).reqs_to_recv[
        "d"
    ]
    assert meta.local_block_ids[0] == MATCHED
    assert meta.remote is not None
    assert meta.remote.block_ids[0] == [99, *SOURCE]
    assert meta.local_num_computed_blocks == (1,)
    assert cached.blocks[0][0].ref_cnt == 2
    manager.free(req)
    assert cached.blocks[0][0].ref_cnt == 1
    manager.free(warm)


def test_exact_match_keeps_its_logical_position():
    # Split a leftover four-block run across the two gaps around an exact match.
    source = [1, 2, 10, 11, 12, 20, 21]
    blocks = [KVCacheBlock(i) for i in [30, 31, 32, 33, 50, 51, 52]]
    order_blocks(source, blocks, "match")
    assert [b.block_id for b in blocks] == [30, 31, 50, 51, 52, 32, 33]


def test_equal_length_matching_can_increase_ranges():
    # Matching the first length-two run would cost six ranges instead of five.
    src = [0, 1, 9, 10, 11, 12, 20, 21]
    ids = [0, 8, 16, 24, 25, 26, 34, 35]
    blocks = [KVCacheBlock(i) for i in reversed(ids)]
    order_blocks(src, blocks, "match")
    assert [b.block_id for b in blocks] == ids
    assert paired_ranges(src, ids) == 5


@pytest.mark.parametrize(
    "overrides",
    [
        {"tp_size": 2},
        {"pp_size": 2},
        {"dcp_size": 2},
        {"remote_full_block_size": 32},
        {"remote_full_block_size": None},
        {"remote_block_ids": [SOURCE, SOURCE]},
        {"remote_block_ids": SOURCE},
        {"remote_block_ids": [SOURCE[:-1]]},
        {"remote_num_tokens": 127},
        {"transfer_mode": "push"},
    ],
)
def test_ambiguous_mapping_keeps_allocator_order(overrides):
    manager, _ = _scheduler("match")
    _fragment_pool(manager)
    req = Request("d", [2] * 128, SamplingParams(max_tokens=1), None)
    req.kv_transfer_params = (
        dict(
            do_remote_prefill=True,
            remote_block_ids=[SOURCE],
            tp_size=1,
            pp_size=1,
            dcp_size=1,
            transfer_mode="pull",
            remote_full_block_size=16,
            remote_num_tokens=128,
        )
        | overrides
    )
    assert (
        manager.allocate_slots(
            req,
            num_new_tokens=0,
            num_external_computed_tokens=128,
            delay_cache_blocks=True,
        )
        is not None
    )
    assert manager.get_block_ids("d")[0] == SELECTED
