"""Does the mechanism A2e rests on actually behave like memory on this host?

Every assertion here is against the driver, not against a model of it. The
whole point of the API is that the *address* survives while the *bytes* leave,
and neither half can be taken on trust: a mapping that reads back wrong is
silent corruption, and an unmap that does not return the bytes is a release
that buys nothing.
"""

from __future__ import annotations

import pytest
import torch

from muscriptor.modules.device_virtual_memory import (
    DeviceVirtualMemory,
    DeviceVirtualMemoryError,
    granularity,
    supported,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not supported(0),
    reason="virtual memory management needs a CUDA device that supports it",
)


class _CudaArray:
    """The narrowest `__cuda_array_interface__` producer that torch accepts."""

    def __init__(self, pointer: int, elements: int) -> None:
        self.__cuda_array_interface__ = {
            "data": (pointer, False),
            "shape": (elements,),
            "typestr": "<f2",
            "strides": None,
            "version": 3,
        }


def _tensor_over(memory: DeviceVirtualMemory, byte_count: int) -> torch.Tensor:
    return torch.as_tensor(
        _CudaArray(memory.pointer, byte_count // 2), device="cuda"
    )


def _free_bytes() -> int:
    free, _total = torch.cuda.mem_get_info(0)
    return int(free)


def test_a_reservation_reads_back_what_was_written_through_it() -> None:
    unit = granularity(0)
    memory = DeviceVirtualMemory(4 * unit)
    try:
        assert memory.reserved_bytes == 4 * unit
        assert memory.mapped_bytes == 4 * unit
        tensor = _tensor_over(memory, memory.reserved_bytes)
        assert tensor.data_ptr() == memory.pointer

        tensor.fill_(3.0)
        torch.cuda.synchronize()
        assert bool((tensor == 3.0).all().item())
    finally:
        memory.close()


def test_releasing_the_tail_returns_the_bytes_and_leaves_the_head_addressable() -> None:
    """The two halves of the guarantee, asserted separately.

    A release that does not move `mem_get_info` has freed nothing -- that is
    the failure the whole mechanism exists to avoid, and it is invisible from
    inside the process.
    """
    unit = granularity(0)
    # Large enough that `mem_get_info` resolves the change well clear of the
    # background consumer on this shared card; a single granule would not.
    memory = DeviceVirtualMemory(32 * unit)
    try:
        tensor = _tensor_over(memory, memory.reserved_bytes)
        head_elements = (16 * unit) // 2
        tensor[:head_elements] = 5.0
        tensor[head_elements:] = 6.0
        torch.cuda.synchronize()
        head = tensor[:head_elements].clone()

        before = _free_bytes()
        returned = memory.release_from(16 * unit)
        torch.cuda.synchronize()
        after = _free_bytes()

        assert returned == 16 * unit
        assert memory.mapped_bytes == 16 * unit
        # The device really has the bytes back. Compared against what was
        # released rather than to an absolute figure: this card is shared.
        assert after - before >= 16 * unit * 0.9

        # The address did not move and the surviving half is unchanged.
        assert tensor.data_ptr() == memory.pointer
        assert bool((tensor[:head_elements] == head).all().item())
    finally:
        memory.close()


def test_releasing_twice_returns_nothing_the_second_time() -> None:
    """Idempotent, so a caller need not track what it has already given back."""
    unit = granularity(0)
    memory = DeviceVirtualMemory(8 * unit)
    try:
        assert memory.release_from(4 * unit) == 4 * unit
        assert memory.release_from(4 * unit) == 0
        assert memory.mapped_bytes == 4 * unit
    finally:
        memory.close()


def test_an_unaligned_release_is_refused_rather_than_rounded() -> None:
    """Rounding *down* would unmap memory a live page still addresses.

    Refusing is the only safe direction, and silently rounding up would return
    less than the caller asked for while reporting success. `aligned_start` and
    `aligned_end` are how a caller gets a legal boundary at each end.
    """
    unit = granularity(0)
    memory = DeviceVirtualMemory(4 * unit)
    try:
        with pytest.raises(ValueError, match="alignment"):
            memory.release_from(unit + 1)
        assert memory.aligned_start(unit + 1) == 2 * unit
        assert memory.aligned_start(0) == 0
        assert memory.aligned_start(10 * unit) == memory.reserved_bytes
        # The two round opposite ways, and that is the whole point: a release
        # is legal only where **both** ends move inward.
        assert memory.aligned_end(unit + 1) == unit
        assert memory.aligned_end(10 * unit) == memory.reserved_bytes
    finally:
        memory.close()


def test_an_interior_range_is_released_and_the_memory_either_side_survives() -> None:
    """A KV supply releases *two* ranges, and only one reaches the end.

    Storage is `[2, blocks, ...]`, so a block's K and its V are half the
    reservation apart. Releasing the top of the block index space means the top
    of the K half -- an interior range with live memory on both sides -- and the
    top of the V half.
    """
    unit = granularity(0)
    memory = DeviceVirtualMemory(8 * unit)
    try:
        tensor = _tensor_over(memory, memory.reserved_bytes)
        tensor.fill_(1.0)
        torch.cuda.synchronize()

        before = _free_bytes()
        returned = memory.release_range(2 * unit, 3 * unit)
        torch.cuda.synchronize()

        assert returned == 3 * unit
        assert memory.mapped_bytes == 5 * unit
        assert _free_bytes() - before >= 3 * unit * 0.9

        # Both survivors are still addressable, at the original address.
        assert tensor.data_ptr() == memory.pointer
        low = tensor[: (2 * unit) // 2]
        high = tensor[(5 * unit) // 2 :]
        low.fill_(4.0)
        high.fill_(8.0)
        torch.cuda.synchronize()
        assert bool((low == 4.0).all().item())
        assert bool((high == 8.0).all().item())
    finally:
        memory.close()


def test_a_released_range_can_be_mapped_again_and_used() -> None:
    """Release without regrowth would make one release a permanent shrink.

    The pool hands the tail back when the workload is small and takes it again
    when the workload grows, so the two directions are one mechanism, not a
    release with a repair bolted on.
    """
    unit = granularity(0)
    memory = DeviceVirtualMemory(4 * unit)
    try:
        tensor = _tensor_over(memory, memory.reserved_bytes)
        assert memory.release_range(2 * unit, 2 * unit) == 2 * unit
        assert memory.mapped_bytes == 2 * unit

        # Idempotent in both directions: the first two granules are still
        # backed and must not be re-created underneath live data.
        tensor[: unit // 2].fill_(6.0)
        torch.cuda.synchronize()
        assert memory.map_range(0, 4 * unit) == 2 * unit
        assert memory.mapped_bytes == 4 * unit
        assert bool((tensor[: unit // 2] == 6.0).all().item())

        # And the regrown half is usable.
        tensor[(2 * unit) // 2 :].fill_(9.0)
        torch.cuda.synchronize()
        assert bool((tensor[(2 * unit) // 2 :] == 9.0).all().item())
    finally:
        memory.close()


def test_a_reservation_rounds_up_to_a_whole_granule() -> None:
    """A caller sizes in KV pages, and a page is never a granule."""
    unit = granularity(0)
    memory = DeviceVirtualMemory(unit + 1)
    try:
        assert memory.reserved_bytes == 2 * unit
        assert memory.granularity_bytes == unit
    finally:
        memory.close()


def test_a_zero_sized_reservation_is_refused() -> None:
    with pytest.raises(ValueError):
        DeviceVirtualMemory(0)


def test_a_tensor_keeps_its_virtual_reservation_alive() -> None:
    """The undocumented torch behaviour the whole substitution rests on.

    A tensor built from a `__cuda_array_interface__` producer holds a reference
    to that producer, and so do its views. That is what gives a virtual
    reservation exactly `torch.empty` lifetime: `KVBlockPool._release_storage`
    drops the pool's reference while an arena's view is still pointing at the
    range, and the range must stay mapped until that view is gone too.

    Pinned by a test because if a torch release ever changes it, the failure is
    a use-after-free on device memory -- an illegal access at some unrelated
    kernel, not an exception here.
    """
    import gc
    import weakref

    from muscriptor.modules.paged_kv import _VirtualStorage

    unit = granularity(0)
    storage = _VirtualStorage(unit, ordinal=0)
    witness = weakref.ref(storage)
    flat = torch.as_tensor(storage, device="cuda")
    tensor = flat[:unit].view(torch.float16)

    del storage, flat
    gc.collect()

    # The pool's own reference is gone and the reservation is still alive,
    # because the view holds it.
    assert witness() is not None
    tensor.fill_(2.5)
    torch.cuda.synchronize()
    assert bool((tensor == 2.5).all().item())

    del tensor
    gc.collect()
    assert witness() is None


def test_an_unsupported_device_reports_rather_than_crashes() -> None:
    """Every caller needs a `False` path -- CPU is one, an old driver another."""
    assert supported(9999) is False
    with pytest.raises(DeviceVirtualMemoryError, match="does not support"):
        DeviceVirtualMemory(granularity(0), ordinal=9999)
