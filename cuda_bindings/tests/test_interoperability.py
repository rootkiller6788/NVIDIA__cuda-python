# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from cuda_python_test_helpers.mempool import xfail_if_mempool_oom

import cuda.bindings._v2.driver as cuda
import cuda.bindings.runtime as cudart


def supportsMemoryPool():
    err, isSupported = cudart.cudaDeviceGetAttribute(cudart.cudaDeviceAttr.cudaDevAttrMemoryPoolsSupported, 0)
    return err == cudart.cudaError_t.cudaSuccess and isSupported


def test_interop_stream():
    # DRV to RT
    stream = cuda.stream_create(0)
    (err_rt,) = cudart.cudaStreamDestroy(stream)
    assert err_rt == cudart.cudaError_t.cudaSuccess

    # RT to DRV
    err_rt, stream = cudart.cudaStreamCreate()
    assert err_rt == cudart.cudaError_t.cudaSuccess
    cuda.stream_destroy_v2(int(stream))


def test_interop_event():
    # DRV to RT
    event = cuda.event_create(0)
    (err_rt,) = cudart.cudaEventDestroy(event)
    assert err_rt == cudart.cudaError_t.cudaSuccess

    # RT to DRV
    err_rt, event = cudart.cudaEventCreate()
    assert err_rt == cudart.cudaError_t.cudaSuccess
    cuda.event_destroy_v2(int(event))


def test_interop_graph():
    # DRV to RT
    graph = cuda.graph_create(0)
    (err_rt,) = cudart.cudaGraphDestroy(graph)
    assert err_rt == cudart.cudaError_t.cudaSuccess

    # RT to DRV
    err_rt, graph = cudart.cudaGraphCreate(0)
    assert err_rt == cudart.cudaError_t.cudaSuccess
    cuda.graph_destroy(int(graph))


def test_interop_graphNode():
    graph = cuda.graph_create(0)

    # DRV to RT
    node = cuda.graph_add_empty_node(graph, 0, 0)
    (err_rt,) = cudart.cudaGraphDestroyNode(node)
    assert err_rt == cudart.cudaError_t.cudaSuccess

    # RT to DRV
    err_rt, node = cudart.cudaGraphAddEmptyNode(graph, [], 0)
    assert err_rt == cudart.cudaError_t.cudaSuccess
    cuda.graph_destroy_node(int(node))

    (err_rt,) = cudart.cudaGraphDestroy(graph)
    assert err_rt == cudart.cudaError_t.cudaSuccess


# cudaUserObject_t
# TODO


# cudaFunction_t
# TODO


@pytest.mark.skipif(not supportsMemoryPool(), reason="Requires mempool operations")
def test_interop_memPool():
    # DRV to RT
    try:
        pool = cuda.device_get_default_mem_pool(0)
    except cuda.DriverError as e:
        xfail_if_mempool_oom(e, "device_get_default_mem_pool", 0)
        raise
    (err_rt,) = cudart.cudaDeviceSetMemPool(0, pool)
    assert err_rt == cudart.cudaError_t.cudaSuccess

    # RT to DRV
    err_rt, pool = cudart.cudaDeviceGetDefaultMemPool(0)
    xfail_if_mempool_oom(err_rt, "cudaDeviceGetDefaultMemPool", 0)
    assert err_rt == cudart.cudaError_t.cudaSuccess
    cuda.device_set_mem_pool(0, int(pool))


def test_interop_graphExec():
    graph = cuda.graph_create(0)
    cuda.graph_add_empty_node(graph, 0, 0)

    # DRV to RT
    graphExec = cuda.graph_instantiate_with_flags(graph, 0)
    (err_rt,) = cudart.cudaGraphExecDestroy(graphExec)
    assert err_rt == cudart.cudaError_t.cudaSuccess

    # RT to DRV
    err_rt, graphExec = cudart.cudaGraphInstantiate(graph, 0)
    assert err_rt == cudart.cudaError_t.cudaSuccess
    cuda.graph_exec_destroy(int(graphExec))

    (err_rt,) = cudart.cudaGraphDestroy(graph)
    assert err_rt == cudart.cudaError_t.cudaSuccess


def test_interop_deviceptr():
    # Allocate dev memory
    size = 1024 * np.uint8().itemsize
    dptr = cuda.mem_alloc_v2(size)

    # Allocate host memory
    h1 = np.full(size, 1).astype(np.uint8)
    h2 = np.full(size, 2).astype(np.uint8)
    assert np.array_equal(h1, h2) is False

    # Initialize device memory
    (err_rt,) = cudart.cudaMemset(dptr, 1, size)
    assert err_rt == cudart.cudaError_t.cudaSuccess

    # D to h2
    (err_rt,) = cudart.cudaMemcpy(h2, dptr, size, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost)
    assert err_rt == cudart.cudaError_t.cudaSuccess

    # Validate h1 == h2
    assert np.array_equal(h1, h2)

    # Cleanup
    cuda.mem_free_v2(dptr)
