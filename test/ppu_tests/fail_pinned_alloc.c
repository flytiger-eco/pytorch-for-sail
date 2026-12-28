/* LD_PRELOAD fault-injection shim for test_cat_strided_row.py.
 *
 * Forces small pinned-memory allocations to fail with
 * cudaErrorMemoryAllocation so the cat fast path's fallback can be tested
 * deterministically. RLIMIT_MEMLOCK does not constrain the PPU driver's
 * cudaHostAlloc, so rlimit-based exhaustion passes vacuously.
 *
 * Armed at load time when PPU_FAIL_PINNED_ALLOC=1, and re-armable from
 * Python via ctypes (ppu_arm_cuda_fail). Sizes above 64 KiB pass through
 * untouched so context/runtime bookkeeping is unaffected; the cat metadata
 * block is always far below this threshold. Failure counters let tests
 * assert that the code under test actually hit the injected failure.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>

#define CUDA_ERROR_MEMORY_ALLOCATION 2

typedef int cudaError_t;

static volatile int cuda_fail_armed = 0;
static volatile long cuda_alloc_fails = 0;
static volatile long cuda_register_fails = 0;

__attribute__((constructor)) static void init_from_env(void) {
  const char* e = getenv("PPU_FAIL_PINNED_ALLOC");
  cuda_fail_armed = (e != NULL && e[0] == '1') ? 1 : 0;
}

/* ctypes entry points for tests. */
void ppu_arm_cuda_fail(int on) { cuda_fail_armed = on ? 1 : 0; }
long ppu_cuda_alloc_fails(void) { return cuda_alloc_fails; }
long ppu_cuda_register_fails(void) { return cuda_register_fails; }

cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned int flags) {
  if (cuda_fail_armed && size <= 65536) {
    cuda_alloc_fails++;
    return CUDA_ERROR_MEMORY_ALLOCATION;
  }
  cudaError_t (*real)(void**, size_t, unsigned int) =
      dlsym(RTLD_NEXT, "cudaHostAlloc");
  return real(ptr, size, flags);
}

cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
  if (cuda_fail_armed && size <= 65536) {
    cuda_register_fails++;
    return CUDA_ERROR_MEMORY_ALLOCATION;
  }
  cudaError_t (*real)(void*, size_t, unsigned int) =
      dlsym(RTLD_NEXT, "cudaHostRegister");
  return real(ptr, size, flags);
}