// The CUDA calls QEngine's Qwen4 engine makes beyond what the macuda shim (libtinycudart) and PolyStrata-mc's
// macuda_compat.c provide. One card, one hardware queue: settings the shim has no use for are accepted and ignored,
// stream-ordered allocation is the plain allocation, and the graph features the shim's recorded graphs do not have
// (conditional nodes, capture into an existing graph) say "not supported", and QEngine takes its other path; its decode
// graphs record and replay (multi-stream capture, resident replay with TINYNV_GRAPH_RESIDENT=1).
#include <stdio.h>
#include <string.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

CUresult CUDAAPI cuDeviceGetCount(int* count) { *count = 1; return CUDA_SUCCESS; }
CUresult CUDAAPI cuModuleGetLoadingMode(CUmoduleLoadingMode* mode) { *mode = CU_MODULE_EAGER_LOADING; return CUDA_SUCCESS; }

cudaError_t cudaDeviceGetCacheConfig(enum cudaFuncCache* c) { *c = cudaFuncCachePreferNone; return cudaSuccess; }
cudaError_t cudaDeviceSetCacheConfig(enum cudaFuncCache c) { (void)c; return cudaSuccess; }
cudaError_t cudaDeviceGetLimit(size_t* v, enum cudaLimit l) {
    switch (l) {
        case cudaLimitStackSize: *v = 1024; break;
        case cudaLimitPrintfFifoSize: *v = 1 << 20; break;
        case cudaLimitMallocHeapSize: *v = 8 << 20; break;
        default: *v = 0; break;
    }
    return cudaSuccess;
}
cudaError_t cudaDeviceSetLimit(enum cudaLimit l, size_t v) { (void)l; (void)v; return cudaSuccess; }

cudaError_t cudaMallocAsync(void** p, size_t n, cudaStream_t s) { (void)s; return cudaMalloc(p, n); }
cudaError_t cudaFreeAsync(void* p, cudaStream_t s) {
    cudaError_t e = cudaStreamSynchronize(s);   // the block may still be in use by work queued before
    return e != cudaSuccess ? e : cudaFree(p);
}
static int g_pool;
cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t* pool, int dev) { (void)dev; *pool = (cudaMemPool_t)&g_pool; return cudaSuccess; }
cudaError_t cudaMemPoolTrimTo(cudaMemPool_t pool, size_t keep) { (void)pool; (void)keep; return cudaSuccess; }

const char* cudaGetErrorName(cudaError_t e) {
    switch (e) {
        case cudaSuccess: return "cudaSuccess";
        case cudaErrorInvalidValue: return "cudaErrorInvalidValue";
        case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
        case cudaErrorNotSupported: return "cudaErrorNotSupported";
        case cudaErrorNotReady: return "cudaErrorNotReady";
        case cudaErrorStreamCaptureUnsupported: return "cudaErrorStreamCaptureUnsupported";
        case cudaErrorStreamCaptureInvalidated: return "cudaErrorStreamCaptureInvalidated";
        case cudaErrorLaunchFailure: return "cudaErrorLaunchFailure";
        case cudaErrorIllegalAddress: return "cudaErrorIllegalAddress";
        default: {
            static __thread char buf[32];
            snprintf(buf, sizeof buf, "cudaError_%d", (int)e);
            return buf;
        }
    }
}
cudaError_t cudaProfilerStart(void) { return cudaSuccess; }
cudaError_t cudaProfilerStop(void) { return cudaSuccess; }
cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode* mode) {
    static __thread enum cudaStreamCaptureMode cur = cudaStreamCaptureModeGlobal;
    enum cudaStreamCaptureMode old = cur;
    cur = *mode;
    *mode = old;
    return cudaSuccess;
}

// two cards only
cudaError_t cudaMemcpy3DPeerAsync(const struct cudaMemcpy3DPeerParms* p, cudaStream_t s) { (void)p; (void)s; return cudaErrorNotSupported; }

// graph features the shim's recorded graphs do not have
cudaError_t cudaGraphKernelNodeSetAttribute(cudaGraphNode_t n, cudaKernelNodeAttrID a, const cudaKernelNodeAttrValue* v) {
    (void)n; (void)a; (void)v;
    return cudaSuccess;   // priorities and access-policy hints: one queue, nothing to set
}
cudaError_t cudaGraphConditionalHandleCreate(cudaGraphConditionalHandle* h, cudaGraph_t g, unsigned int d, unsigned int f) {
    (void)h; (void)g; (void)d; (void)f;
    return cudaErrorNotSupported;
}
cudaError_t cudaGraphAddNode(cudaGraphNode_t* n, cudaGraph_t g, const cudaGraphNode_t* deps, const cudaGraphEdgeData* ed,
                             size_t nd, struct cudaGraphNodeParams* p) {
    (void)n; (void)g; (void)deps; (void)ed; (void)nd; (void)p;
    return cudaErrorNotSupported;
}
cudaError_t cudaGraphChildGraphNodeGetGraph(cudaGraphNode_t n, cudaGraph_t* g) { (void)n; (void)g; return cudaErrorNotSupported; }
cudaError_t cudaStreamBeginCaptureToGraph(cudaStream_t s, cudaGraph_t g, const cudaGraphNode_t* deps,
                                          const cudaGraphEdgeData* ed, size_t nd, enum cudaStreamCaptureMode m) {
    (void)s; (void)g; (void)deps; (void)ed; (void)nd; (void)m;
    return cudaErrorNotSupported;
}
cudaError_t cudaStreamUpdateCaptureDependencies(cudaStream_t s, cudaGraphNode_t* deps, const cudaGraphEdgeData* ed, size_t nd,
                                                unsigned int f) {
    (void)s; (void)deps; (void)ed; (void)nd; (void)f;
    return cudaSuccess;   // the shim's capture is one ordered list: dependencies are its order
}
