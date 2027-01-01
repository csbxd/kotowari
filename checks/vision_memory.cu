// Offline reference only. Keep the original 16-head eager graphs and all
// tensor dtypes. The worker never links or loads this allocator.
#include <cuda_runtime_api.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <sys/types.h>

namespace {
constexpr uint64_t GiB = 1ull << 30;
std::atomic<uint64_t> current{0}, peak{0}, allocations{0};
bool large(ssize_t n) {
    return n >= ssize_t(12 * GiB);
}
bool success(cudaError_t result) {
    if (result == cudaSuccess)
        return true;
    std::fprintf(stderr, "offline allocation failed: %s\n", cudaGetErrorString(result));
    return false;
}
} // namespace

extern "C" void *vision_malloc(ssize_t size, int device, cudaStream_t) {
    void *p = nullptr;
    if (size <= 0)
        return nullptr;
    if (!large(size))
        return success(cudaMalloc(&p, size)) ? p : nullptr;
    int concurrent = 0;
    if (!success(cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, device)) ||
        !concurrent || size > ssize_t(17 * GiB))
        return nullptr;
    const uint64_t bytes = current.fetch_add(size) + size;
    if (bytes > 35 * GiB || !success(cudaMallocManaged(&p, size, cudaMemAttachGlobal)) ||
        !success(cudaMemAdvise(p, size, cudaMemAdviseSetPreferredLocation, {cudaMemLocationTypeHost, 0})) ||
        !success(cudaMemAdvise(p, size, cudaMemAdviseSetAccessedBy, {cudaMemLocationTypeDevice, device}))) {
        if (p)
            cudaFree(p);
        current.fetch_sub(size);
        return nullptr;
    }
    uint64_t old = peak.load();
    while (old < bytes && !peak.compare_exchange_weak(old, bytes)) {
    }
    allocations.fetch_add(1);
    return p;
}
extern "C" void vision_free(void *p, ssize_t size, int, cudaStream_t) {
    if (!success(cudaFree(p)))
        std::abort();
    if (large(size))
        current.fetch_sub(size);
}
extern "C" uint64_t vision_peak() {
    return peak.load();
}
extern "C" uint64_t vision_allocations() {
    return allocations.load();
}
