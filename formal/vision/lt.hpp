// Execute TiledPv's actual preparation, validation and launch calls on the CPU.
// Layouts are metadata only. Integer device pointers denote offsets in BF16 words.
enum {
    CUBLAS_STATUS_SUCCESS,
    CUDA_R_32F,
    CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
    CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
    CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE,
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
    CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
    CUBLASLT_ALGO_CONFIG_SPLITK_NUM
};
enum Failure { None, NoChoice, InvalidChoice, ShortRead, SplitK, Rejected, TooLarge, CallError };
struct Layout {
    int rows, cols, ld, batch;
    int64_t stride;
    bool live;
    bool is(int r, int c, int pitch, int64_t step) const {
        return live && batch == 16 && rows == r && cols == c && ld == pitch && stride == step;
    }
};
struct LtTrace {
    int n, created, calls;
    Failure failure;
    bool limit, reduction, selected, split_read, checked;
    Layout layouts[5];
    function<void(int, int, int)> submit;
} lt;
using cublasLtMatmulDesc_t = LtTrace *;
using cublasLtMatrixLayout_t = Layout *;
using cublasLtMatmulPreference_t = LtTrace *;
struct cublasLtMatmulAlgo_t {
    int tag;
};
struct cublasLtMatmulHeuristicResult_t {
    cublasLtMatmulAlgo_t algo;
    int state;
    size_t workspaceSize;
};

static void cublasLtMatrixLayoutCreate(Layout **ptr, int type, int r, int c, int ld) {
    require(type == CUDA_R_16BF && lt.created < 5, "Lt layout type/count");
    *ptr = &lt.layouts[lt.created++];
    **ptr = {r, c, ld, 0, 0, true};
}
template <class T>
static void cublasLtMatrixLayoutSetAttribute(Layout *x, int attr, const T *data, size_t bytes) {
    if (attr == CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT) {
        require(bytes == sizeof(int) && sizeof(T) == bytes, "Lt batch width");
        x->batch = *data;
    } else {
        require(attr == CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET && bytes == sizeof(int64_t) &&
                    sizeof(T) == bytes,
                "Lt stride width");
        x->stride = *data;
    }
}
static void cublasLtMatrixLayoutDestroy(Layout *x) {
    x->live = false;
}
static void cublasLtMatmulDescCreate(LtTrace **op, int compute, int scale) {
    require(compute == CUBLAS_COMPUTE_32F && scale == CUDA_R_32F, "Lt precision");
    *op = &lt;
}
static void cublasLtMatmulDescDestroy(LtTrace *) {}
static void cublasLtMatmulPreferenceCreate(LtTrace **pref) {
    *pref = &lt;
}
static void cublasLtMatmulPreferenceDestroy(LtTrace *) {}
template <class T>
static void cublasLtMatmulPreferenceSetAttribute(LtTrace *, int attr, const T *data, size_t bytes) {
    require(sizeof(T) == bytes, "Lt preference width");
    if (attr == CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES)
        lt.limit = bytes == sizeof(size_t) && *data == LT_BYTES;
    else
        lt.reduction = attr == CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK && bytes == sizeof(uint32_t) &&
                       *data == CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
}

// Each stage observes the actual descriptor arguments, including the two
// distinct C/D uses. Full C is contiguous [h,q,d], tile C is [q,h,d].
static void observe(LtTrace *op, Layout *a, Layout *b, Layout *c, Layout *d, bool full) {
    int n = lt.n, m = full ? n : 256;
    require(op == &lt && c == d && a->is(96, n, 1536, 96) && b->is(n, m, n, int64_t(n) * m) &&
                c->is(96, m, full ? 96 : 1536, full ? n * 96 : 96),
            full ? "Lt reference descriptors" : "Lt execution descriptors");
}
using Result = cublasLtMatmulHeuristicResult_t;
static void cublasLtMatmulAlgoGetHeuristic(LtTrace &, LtTrace *op, Layout *a, Layout *b, Layout *c, Layout *d,
                                           LtTrace *, int requested, Result *result, int *count) {
    observe(op, a, b, c, d, true);
    require(!lt.selected && lt.limit && lt.reduction && requested == 1, "Lt preferences");
    lt.selected = true;
    *count = lt.failure == NoChoice ? 0 : 1;
    result->algo.tag = lt.n;
    result->state = lt.failure == InvalidChoice;
}
static void cublasLtMatmulAlgoConfigGetAttribute(const cublasLtMatmulAlgo_t *algo, int attr, int *splits,
                                                 size_t size, size_t *written) {
    require(lt.selected && algo->tag == lt.n && attr == CUBLASLT_ALGO_CONFIG_SPLITK_NUM &&
                size == sizeof(int),
            "Lt split query");
    *written = lt.failure == ShortRead ? size - 1 : size;
    *splits = lt.failure == SplitK ? 2 : 1;
    lt.split_read = true;
}
static int cublasLtMatmulAlgoCheck(LtTrace &, LtTrace *op, Layout *a, Layout *b, Layout *c, Layout *d,
                                   const cublasLtMatmulAlgo_t *algo, Result *result) {
    observe(op, a, b, c, d, false);
    require(lt.split_read && algo->tag == lt.n && !lt.checked, "Lt exact algorithm");
    lt.checked = true;
    result->state = lt.failure == Rejected;
    result->workspaceSize = LT_BYTES + (lt.failure == TooLarge);
    return lt.failure == CallError;
}
static void cublasLtMatmul(LtTrace &, LtTrace *op, const float *alpha, int v, Layout *a, int p, Layout *b,
                           const float *beta, int src, Layout *c, int dst, Layout *d,
                           const cublasLtMatmulAlgo_t *algo, size_t workspace, size_t bytes, int stream) {
    observe(op, a, b, c, d, false);
    require(lt.checked && algo->tag == lt.n && *alpha == 1 && *beta == 0 && src == dst, "Lt call");
    require(workspace == Rank::wbuf + 2 * BANK && bytes == LT_BYTES && stream == Rank::s, "Lt workspace");
    ++lt.calls;
    lt.submit(v, p, dst);
}

#define REQ(expr) require(bool(expr), "rejected Lt plan")
#include "tiled.inc"
#undef REQ
