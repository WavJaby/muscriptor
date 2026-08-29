#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

namespace {
constexpr int kHeadDim = 64;
constexpr int kWarps = 8;
constexpr int kMaxSequence = 4096;

__device__ __forceinline__ float warp_sum(float value) {
  for (int offset = 16; offset; offset >>= 1)
    value += __shfl_down_sync(0xffffffff, value, offset);
  return value;
}

template <typename Io>
__device__ __forceinline__ float2 load_pair(const Io* pointer, int lane);
template <>
__device__ __forceinline__ float2 load_pair<half>(const half* pointer, int lane) {
  return __half22float2(reinterpret_cast<const half2*>(pointer)[lane]);
}
template <>
__device__ __forceinline__ float2 load_pair<float>(const float* pointer, int lane) {
  return reinterpret_cast<const float2*>(pointer)[lane];
}

template <typename Io>
__device__ __forceinline__ void store_pair(Io* pointer, int lane, float2 value);
template <>
__device__ __forceinline__ void store_pair<half>(half* pointer, int lane, float2 value) {
  reinterpret_cast<half2*>(pointer)[lane] = __floats2half2_rn(value.x, value.y);
}
template <>
__device__ __forceinline__ void store_pair<float>(float* pointer, int lane, float2 value) {
  reinterpret_cast<float2*>(pointer)[lane] = value;
}

// Logical position -> element offset, through the block table.
//
// Replaces `physical_row * capacity + position`. With a contiguous table the
// two are the same arithmetic and the same address: block `b` of row `r` is
// `r * blocks_per_row + b`, so the product below expands to exactly the slab
// offset. That equality is what lets this land before any allocator hands out
// a non-contiguous block, and it is why the numbers must not move here.
//
// A defective table entry -- UNMAPPED (-1) or a block past the cache -- must
// not become an out-of-range access: a device-side fault poisons the CUDA
// context and the traceback names whatever ran next. So the access is clamped
// to slot 0 and the fault recorded, and the verdict is read on the host after
// the tokens are -- the same clamp-then-judge shape as `physical_positions`.
// One unsigned compare covers both defects: -1 * block_tokens wraps far past
// any real slot count.
__device__ __forceinline__ int64_t kv_offset(
    const int64_t* __restrict__ block_table, int physical_row, int max_blocks,
    int block_tokens, int position, int heads, int head, int64_t total_slots,
    int* __restrict__ fault) {
  const int block = position / block_tokens;
  const int within = position - block * block_tokens;
  int64_t slot =
      block_table[static_cast<int64_t>(physical_row) * max_blocks + block] *
          block_tokens +
      within;
  if (static_cast<uint64_t>(slot) >= static_cast<uint64_t>(total_slots)) {
    atomicOr(fault, 1);
    slot = 0;
  }
  return (slot * heads + head) * static_cast<int64_t>(kHeadDim);
}

template <typename Io>
__global__ void kernel(const Io* __restrict__ query,
                       half* __restrict__ key_cache,
                       half* __restrict__ value_cache,
                       const int64_t* __restrict__ starts,
                       const int64_t* __restrict__ ends,
                       const Io* __restrict__ append_key,
                       const Io* __restrict__ append_value,
                       const int64_t* __restrict__ physical_rows,
                       const int64_t* __restrict__ block_table, int max_blocks,
                       int block_tokens, int64_t total_slots,
                       int* __restrict__ fault,
                       Io* __restrict__ output, int heads,
                       int64_t query_row_stride, int64_t query_head_stride,
                       int64_t key_row_stride, int64_t key_head_stride,
                       int64_t value_row_stride, int64_t value_head_stride) {
  const int row = blockIdx.x / heads, head = blockIdx.x % heads;
  const int physical_row = physical_rows[row];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int start = starts[row], end = ends[row], length = end - start;
  extern __shared__ float shared[];
  float* scores = shared;
  float* warp_data = scores + kMaxSequence;
  float* partial = warp_data + 2 * kWarps;
  const int64_t qbase = row * query_row_stride + head * query_head_stride;
  const int64_t key_base = row * key_row_stride + head * key_head_stride;
  const int64_t value_base = row * value_row_stride + head * value_head_stride;
  const int output_base = (row * heads + head) * kHeadDim;

  if (warp == 0) {
    const int64_t append_offset =
        kv_offset(block_table, physical_row, max_blocks, block_tokens, end - 1,
                  heads, head, total_slots, fault);
    reinterpret_cast<half2*>(key_cache + append_offset)[lane] =
        __floats2half2_rn(load_pair(append_key + key_base, lane).x,
                         load_pair(append_key + key_base, lane).y);
    reinterpret_cast<half2*>(value_cache + append_offset)[lane] =
        __floats2half2_rn(load_pair(append_value + value_base, lane).x,
                         load_pair(append_value + value_base, lane).y);
  }
  __syncthreads();
  const float2 q = load_pair(query + qbase, lane);
  float local_max = -3.402823466e+38F;
  for (int relative = warp; relative < length; relative += kWarps) {
    const float2 k = __half22float2(reinterpret_cast<const half2*>(
        key_cache + kv_offset(block_table, physical_row, max_blocks,
                              block_tokens, start + relative, heads, head,
                              total_slots, fault))[lane]);
    float dot = warp_sum(q.x * k.x + q.y * k.y);
    if (lane == 0) {
      dot *= 0.125f;
      scores[relative] = dot;
      local_max = fmaxf(local_max, dot);
    }
  }
  if (lane == 0) warp_data[warp] = local_max;
  __syncthreads();
  if (threadIdx.x == 0) {
    float maximum = warp_data[0];
    for (int i = 1; i < kWarps; ++i) maximum = fmaxf(maximum, warp_data[i]);
    warp_data[0] = maximum;
  }
  __syncthreads();
  float sum = 0.0f;
  for (int relative = threadIdx.x; relative < length; relative += blockDim.x) {
    const float probability = expf(scores[relative] - warp_data[0]);
    scores[relative] = probability;
    sum += probability;
  }
  sum = warp_sum(sum);
  if (lane == 0) warp_data[kWarps + warp] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int i = 0; i < kWarps; ++i) total += warp_data[kWarps + i];
    warp_data[kWarps] = 1.0f / total;
  }
  __syncthreads();
  float2 accumulator = make_float2(0.0f, 0.0f);
  for (int relative = warp; relative < length; relative += kWarps) {
    const float2 value = __half22float2(reinterpret_cast<const half2*>(
        value_cache + kv_offset(block_table, physical_row, max_blocks,
                                block_tokens, start + relative, heads, head,
                                total_slots, fault))[lane]);
    const float probability = scores[relative] * warp_data[kWarps];
    accumulator.x += probability * value.x;
    accumulator.y += probability * value.y;
  }
  const int dim = lane * 2;
  partial[warp * kHeadDim + dim] = accumulator.x;
  partial[warp * kHeadDim + dim + 1] = accumulator.y;
  __syncthreads();
  if (warp == 0) {
    float2 total = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int i = 0; i < kWarps; ++i) {
      total.x += partial[i * kHeadDim + dim];
      total.y += partial[i * kHeadDim + dim + 1];
    }
    store_pair(output + output_base, lane, total);
  }
}
}  // namespace

void attention(torch::Tensor q, torch::Tensor k, torch::Tensor v,
               torch::Tensor starts, torch::Tensor ends,
               torch::Tensor append_k, torch::Tensor append_v,
               torch::Tensor physical_rows, torch::Tensor block_table,
               int64_t block_tokens, torch::Tensor fault,
               torch::Tensor output) {
  TORCH_CHECK(q.is_cuda() &&
              (q.scalar_type() == torch::kFloat16 ||
               q.scalar_type() == torch::kFloat32),
              "native attention requires CUDA FP16 or FP32 I/O");
  TORCH_CHECK(k.scalar_type() == torch::kFloat16 &&
              v.scalar_type() == torch::kFloat16,
              "native attention requires FP16 KV cache");
  TORCH_CHECK(append_k.scalar_type() == q.scalar_type() &&
              append_v.scalar_type() == q.scalar_type() &&
              output.scalar_type() == q.scalar_type(),
              "query, append, and output dtypes must match");
  TORCH_CHECK(k.is_contiguous() && v.is_contiguous() && output.is_contiguous(),
              "cache and output tensors must be contiguous");
  TORCH_CHECK(physical_rows.is_cuda() &&
              physical_rows.scalar_type() == torch::kInt64 &&
              physical_rows.numel() == q.size(0),
              "physical rows must be one CUDA int64 index per query row");
  TORCH_CHECK(block_table.is_cuda() && block_table.is_contiguous() &&
              block_table.scalar_type() == torch::kInt64 &&
              block_table.dim() == 2,
              "block table must be a contiguous 2-D CUDA int64 tensor");
  TORCH_CHECK(block_tokens > 0 &&
              block_table.size(1) * block_tokens >= k.size(1),
              "block table must cover the cache it addresses");
  TORCH_CHECK(q.stride(3) == 1 && append_k.stride(3) == 1 &&
              append_v.stride(3) == 1,
              "head dimensions must be contiguous");
  TORCH_CHECK(q.dim() == 4 && q.size(1) == 1 && q.size(3) == kHeadDim,
              "query must have shape [B, 1, H, 64]");
  TORCH_CHECK(k.size(1) <= kMaxSequence, "sequence capacity exceeds 4096");
  TORCH_CHECK(fault.is_cuda() && fault.scalar_type() == torch::kInt32 &&
              fault.numel() == 1,
              "fault flag must be one CUDA int32");
  // Every slot the table may legally address. Blocks are numbered over the
  // cache's flattened leading dimensions -- [rows, capacity, ...] and
  // [blocks, block_tokens, ...] give the same product.
  const int64_t total_slots = k.size(0) * k.size(1);
  c10::cuda::CUDAGuard guard(q.device());
  constexpr int threads = kWarps * 32;
  constexpr int shared_bytes =
      (kMaxSequence + 2 * kWarps + kWarps * kHeadDim) * sizeof(float);
  if (q.scalar_type() == torch::kFloat16) {
    kernel<half><<<q.size(0) * q.size(2), threads, shared_bytes,
                   at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<half*>(k.data_ptr<at::Half>()),
        reinterpret_cast<half*>(v.data_ptr<at::Half>()), starts.data_ptr<int64_t>(),
        ends.data_ptr<int64_t>(),
        reinterpret_cast<const half*>(append_k.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(append_v.data_ptr<at::Half>()),
        physical_rows.data_ptr<int64_t>(), block_table.data_ptr<int64_t>(),
        static_cast<int>(block_table.size(1)), static_cast<int>(block_tokens),
        total_slots, fault.data_ptr<int32_t>(),
        reinterpret_cast<half*>(output.data_ptr<at::Half>()), q.size(2),
        q.stride(0), q.stride(2), append_k.stride(0), append_k.stride(2),
        append_v.stride(0), append_v.stride(2));
  } else {
    kernel<float><<<q.size(0) * q.size(2), threads, shared_bytes,
                    at::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr<float>(), reinterpret_cast<half*>(k.data_ptr<at::Half>()),
        reinterpret_cast<half*>(v.data_ptr<at::Half>()), starts.data_ptr<int64_t>(),
        ends.data_ptr<int64_t>(), append_k.data_ptr<float>(),
        append_v.data_ptr<float>(), physical_rows.data_ptr<int64_t>(),
        block_table.data_ptr<int64_t>(),
        static_cast<int>(block_table.size(1)), static_cast<int>(block_tokens),
        total_slots, fault.data_ptr<int32_t>(),
        output.data_ptr<float>(), q.size(2),
        q.stride(0), q.stride(2), append_k.stride(0), append_k.stride(2),
        append_v.stride(0), append_v.stride(2));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("attention", &attention);
}
