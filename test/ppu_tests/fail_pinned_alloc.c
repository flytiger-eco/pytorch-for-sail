/* LD_PRELOAD fault-injection shim for test_cat_strided_row.py.
 *
 * Forces small pinned-memory allocations to fail with
 * cudaErrorMemoryAllocation so the cat fast path's fallback can be tested
 * deterministically. RLIMIT_MEMLOCK does not constrain the PPU driver's
 * cudaHostAlloc, so rlimit-based exhaustion passes vacuously.
 *
 * Enabled only when PPU_FAIL_PINNED_ALLOC=1. Sizes above 64 KiB pass
 * through untouched so context/runtime bookkeeping is unaffected; the cat
 * metadata block is always far below this threshold.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>

#define CUDA_ERROR_MEMORY_ALLOCATION 2

typedef int cudaError_t;

static int fail_enabled(void) {
  const char* e = getenv("PPU_FAIL_PINNED_ALLOC");
  return e != NULL && e[0] == '1';
}

cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned int flags) {
  if (fail_enabled() && size <= 65536) {
    return CUDA_ERROR_MEMORY_ALLOCATION;
  }
  cudaError_t (*real)(void**, size_t, unsigned int) =
      dlsym(RTLD_NEXT, "cudaHostAlloc");
  return real(ptr, size, flags);
}

cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
  if (fail_enabled() && size <= 65536) {
    return CUDA_ERROR_MEMORY_ALLOCATION;
  }
  cudaError_t (*real)(void*, size_t, unsigned int) =
      dlsym(RTLD_NEXT, "cudaHostRegister");
  return real(ptr, size, flags);
}