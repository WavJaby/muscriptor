"""A device allocation whose address is fixed and whose backing can shrink.

For: a KV supply sized to what transcription can use that still hands memory back to the DEVICE -- and so to the separation subprocess sharing the card -- without moving a byte anyone is reading.

Not a `torch.empty` re-allocated smaller, for two hard reasons:
  * a lent page can NEVER be relocated. CUDA Graph capture pins the addresses a decode step reads, so re-basing the supply invalidates every captured graph -- silently, because a moved pointer is still a valid pointer.
  * a copy costs the memory it is trying to free, twice over, at the moment the device is fullest.

CUDA's virtual memory API separates the two things `cudaMalloc` fuses: the ADDRESS RANGE is reserved once and never changes, the PHYSICAL GRANULES behind it are mapped and unmapped independently.
So the tensor keeps its `data_ptr` and shape while the bytes under the unused tail go back to the driver. Same mechanism vLLM's sleep mode uses, same reason.

! GRANULARITY shapes every caller. A granule is 2 MiB on this hardware against a KV page of 48-96 KiB, so ~21-42 pages share one and a range only returns when EVERY page in it is free.
  Callers must align what they release; ignoring it gets `CUDA_ERROR_INVALID_VALUE`, not a silent partial release.

Availability is a device property, not an assumption -- `supported()` answers it and every caller needs a `False` path (CPU, and any driver predating the API).
"""

from __future__ import annotations

import ctypes
import sys
import threading

_CU_MEM_ALLOCATION_TYPE_PINNED = 1
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
_CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1
_CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102


class _CUmemLocation(ctypes.Structure):
    _fields_ = (("type", ctypes.c_int), ("id", ctypes.c_int))


class _CUmemAllocationProp(ctypes.Structure):
    class _AllocFlags(ctypes.Structure):
        _fields_ = (
            ("compressionType", ctypes.c_ubyte),
            ("gpuDirectRDMACapable", ctypes.c_ubyte),
            ("usage", ctypes.c_ushort),
            ("reserved", ctypes.c_ubyte * 4),
        )

    _fields_ = (
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CUmemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", _AllocFlags),
    )


class _CUmemAccessDesc(ctypes.Structure):
    _fields_ = (("location", _CUmemLocation), ("flags", ctypes.c_int))


class DeviceVirtualMemoryError(RuntimeError):
    """A driver call failed. Carries the driver's own name for the code."""


_DRIVER_LOCK = threading.Lock()
_DRIVER: ctypes.CDLL | None = None
_DRIVER_LOADED = False


def _driver() -> ctypes.CDLL | None:
    """The CUDA *driver* library, or None where there is none to load.

    Separate from the runtime torch links against: these entry points are
    driver-level and have no torch equivalent. Loaded once and cached,
    including the failure, so a host without a driver does not pay a failing
    `CDLL` per call.
    """
    global _DRIVER, _DRIVER_LOADED
    with _DRIVER_LOCK:
        if _DRIVER_LOADED:
            return _DRIVER
        _DRIVER_LOADED = True
        name = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
        try:
            library = ctypes.CDLL(name)
        except OSError:
            _DRIVER = None
            return None
        library.cuMemAddressReserve.argtypes = (
            ctypes.POINTER(ctypes.c_ulonglong),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_ulonglong,
            ctypes.c_ulonglong,
        )
        library.cuMemAddressFree.argtypes = (ctypes.c_ulonglong, ctypes.c_size_t)
        library.cuMemCreate.argtypes = (
            ctypes.POINTER(ctypes.c_ulonglong),
            ctypes.c_size_t,
            ctypes.POINTER(_CUmemAllocationProp),
            ctypes.c_ulonglong,
        )
        library.cuMemRelease.argtypes = (ctypes.c_ulonglong,)
        library.cuMemMap.argtypes = (
            ctypes.c_ulonglong,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_ulonglong,
            ctypes.c_ulonglong,
        )
        library.cuMemUnmap.argtypes = (ctypes.c_ulonglong, ctypes.c_size_t)
        library.cuMemSetAccess.argtypes = (
            ctypes.c_ulonglong,
            ctypes.c_size_t,
            ctypes.POINTER(_CUmemAccessDesc),
            ctypes.c_size_t,
        )
        library.cuMemGetAllocationGranularity.argtypes = (
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(_CUmemAllocationProp),
            ctypes.c_int,
        )
        library.cuDeviceGetAttribute.argtypes = (
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        )
        _DRIVER = library
        return _DRIVER


def _check(library: ctypes.CDLL, code: int, call: str) -> None:
    if code == 0:
        return
    name = ctypes.c_char_p()
    try:
        library.cuGetErrorName(code, ctypes.byref(name))
    except Exception:  # noqa: BLE001 - reporting a failure must not fail
        name = ctypes.c_char_p()
    detail = name.value.decode() if name.value else "unknown"
    raise DeviceVirtualMemoryError(f"{call} failed: {code} ({detail})")


def _allocation_property(ordinal: int) -> _CUmemAllocationProp:
    prop = _CUmemAllocationProp()
    prop.type = _CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = int(ordinal)
    return prop


def supported(ordinal: int = 0) -> bool:
    """Whether this device can map and unmap physical granules independently.

    A device property, checked rather than assumed: the API needs a driver new
    enough for it and hardware that implements it, and a caller that guesses
    gets a driver error at the worst moment instead of a fallback.
    """
    library = _driver()
    if library is None:
        return False
    answer = ctypes.c_int(0)
    code = library.cuDeviceGetAttribute(
        ctypes.byref(answer),
        _CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
        int(ordinal),
    )
    return code == 0 and bool(answer.value)


def granularity(ordinal: int = 0) -> int:
    """Bytes in one mappable granule, or 0 where the API is unavailable.

    The recommended granularity rather than the minimum: the minimum is legal
    but maps at a rate the driver does not intend, and every caller here is
    mapping hundreds of megabytes.
    """
    library = _driver()
    if library is None:
        return 0
    value = ctypes.c_size_t(0)
    prop = _allocation_property(ordinal)
    code = library.cuMemGetAllocationGranularity(
        ctypes.byref(value),
        ctypes.byref(prop),
        _CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
    )
    return int(value.value) if code == 0 else 0


class DeviceVirtualMemory:
    """One reserved address range and the granules currently behind it.

    The address is decided at construction and never changes for the life of
    the object -- that is the whole point, and it is what lets a captured CUDA
    Graph keep reading through a supply that has since shrunk.

    Not thread-safe by itself. Callers already serialise their free lists, and
    a second lock here would be a second answer to the same question.
    """

    __slots__ = ("_ordinal", "_pointer", "_size", "_granularity", "_handles")

    def __init__(self, byte_count: int, *, ordinal: int = 0) -> None:
        library = _driver()
        if library is None or not supported(ordinal):
            raise DeviceVirtualMemoryError(
                "this device does not support virtual memory management"
            )
        unit = granularity(ordinal)
        if unit < 1:
            raise DeviceVirtualMemoryError("driver reported no allocation granularity")
        if byte_count < 1:
            raise ValueError("a reservation needs at least one byte")
        # Round up rather than refuse: a caller sizes in pages and a page is
        # never a granule. The excess is mapped and simply never addressed.
        size = -(-int(byte_count) // unit) * unit

        address = ctypes.c_ulonglong(0)
        _check(
            library,
            library.cuMemAddressReserve(ctypes.byref(address), size, unit, 0, 0),
            "cuMemAddressReserve",
        )
        self._ordinal = int(ordinal)
        self._pointer = int(address.value)
        self._size = size
        self._granularity = unit
        # One handle per granule, indexed by granule, `None` once unmapped.
        # Per granule rather than one large handle because the release unit is
        # a granule: a single handle can only be released whole.
        self._handles: list[ctypes.c_ulonglong | None] = [None] * (size // unit)
        try:
            self.map_range(0, size)
        except BaseException:
            self.close()
            raise

    def _granule_span(self, offset: int, length: int, call: str) -> range:
        """The granules `[offset, offset + length)` covers, both ends checked.

        Alignment is the caller's job and is refused rather than repaired --
        rounding either direction silently changes which memory is affected,
        and in one of those directions that memory is in use. `aligned_start`
        and `aligned_end` are how a caller turns its own free-list position
        into a legal boundary.
        """
        unit = self._granularity
        offset, length = int(offset), int(length)
        if offset % unit or length % unit:
            raise ValueError(
                f"{call} needs {unit}-byte alignment, got offset={offset} "
                f"length={length}"
            )
        if offset < 0 or length < 0 or offset + length > self._size:
            raise ValueError(
                f"{call} range [{offset}, {offset + length}) is outside the "
                f"{self._size}-byte reservation"
            )
        return range(offset // unit, (offset + length) // unit)

    def map_range(self, offset: int, length: int) -> int:
        """Put physical memory behind an aligned range. Returns bytes newly mapped.

        Idempotent per granule, so a caller may ask for a range that is partly
        backed already -- which is the normal case once a release has happened
        and the workload grows back into the space.
        """
        library = _driver()
        assert library is not None
        prop = _allocation_property(self._ordinal)
        unit = self._granularity
        access = _CUmemAccessDesc()
        access.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = self._ordinal
        access.flags = _CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        mapped = 0
        for index in self._granule_span(offset, length, "map_range"):
            if self._handles[index] is not None:
                continue
            handle = ctypes.c_ulonglong(0)
            _check(
                library,
                library.cuMemCreate(
                    ctypes.byref(handle), unit, ctypes.byref(prop), 0
                ),
                "cuMemCreate",
            )
            address = self._pointer + index * unit
            _check(library, library.cuMemMap(address, unit, 0, handle, 0), "cuMemMap")
            # Per granule, immediately after its own map: access is only legal
            # on mapped memory, so one call spanning the whole request would
            # fail wherever the request straddles a granule that was already
            # backed and one that was not.
            _check(
                library,
                library.cuMemSetAccess(address, unit, ctypes.byref(access), 1),
                "cuMemSetAccess",
            )
            self._handles[index] = handle
            mapped += unit
        return mapped

    @property
    def pointer(self) -> int:
        """The device address. Fixed for the life of this object."""
        return self._pointer

    @property
    def reserved_bytes(self) -> int:
        """Address space held. Never shrinks; address space is not memory."""
        return self._size

    @property
    def granularity_bytes(self) -> int:
        return self._granularity

    @property
    def mapped_bytes(self) -> int:
        """Physical memory currently behind the range -- what a release moves."""
        return sum(1 for handle in self._handles if handle is not None) * (
            self._granularity
        )

    def aligned_start(self, offset: int) -> int:
        """The first legal boundary at or **after** `offset`.

        For the low end of a release. Rounding down there would return memory
        somebody is still addressing.
        """
        unit = self._granularity
        return min(self._size, -(-max(0, int(offset)) // unit) * unit)

    def aligned_end(self, offset: int) -> int:
        """The last legal boundary at or **before** `offset`.

        For the high end of a release that does not reach the end of the
        reservation. Rounding up there would return memory beyond what the
        caller established is free -- and a KV supply has exactly one such
        boundary, between its K half and its V half.
        """
        unit = self._granularity
        return max(0, min(self._size, int(offset)) // unit * unit)

    # Retained under its old name because "release the tail" is the common
    # case and spelling it out at every call site hides which call is the
    # ordinary one.
    def release_from(self, offset: int) -> int:
        """Unmap from `offset` to the end of the reservation."""
        return self.release_range(offset, self._size - int(offset))

    def release_range(self, offset: int, length: int) -> int:
        """Unmap an aligned range. Returns bytes actually returned to the device.

        Idempotent per granule: a range already released contributes 0 rather
        than failing, so a caller need not remember what it has given back.
        """
        library = _driver()
        assert library is not None
        unit = self._granularity
        returned = 0
        for index in self._granule_span(offset, length, "release_range"):
            handle = self._handles[index]
            if handle is None:
                continue
            _check(
                library,
                library.cuMemUnmap(self._pointer + index * unit, unit),
                "cuMemUnmap",
            )
            _check(library, library.cuMemRelease(handle), "cuMemRelease")
            self._handles[index] = None
            returned += unit
        return returned

    def close(self) -> None:
        """Return every granule and the address range. Safe to call twice."""
        library = _driver()
        if library is None or not self._pointer:
            return
        unit = self._granularity
        for index, handle in enumerate(self._handles):
            if handle is None:
                continue
            library.cuMemUnmap(self._pointer + index * unit, unit)
            library.cuMemRelease(handle)
            self._handles[index] = None
        library.cuMemAddressFree(self._pointer, self._size)
        self._pointer = 0

    def __del__(self) -> None:  # pragma: no cover - interpreter teardown
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
