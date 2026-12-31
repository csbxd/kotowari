using B = __nv_bfloat16;
constexpr int H = 6656, F = 9984, A = 2048, G = 4352, V = 101024, RING = 2064;
__constant__ float freq[64];
__device__ float bsum(float x) {
    __shared__ float w[32];
    x = warpsum(x);
    if (!(threadIdx.x % 32))
        w[threadIdx.x / 32] = x;
    __syncthreads();
    float a = threadIdx.x % 32 < blockDim.x / 32 ? w[threadIdx.x % 32] : 0;
    a = warpsum(a);
    __syncthreads();
    return a;
}
template <bool EMB> __global__ void norm(float *x, B *out, const B *embedding, const B *gain, int *bad) {
    int r = blockIdx.x * H, i = threadIdx.x;
    float v[13], s = 0;
#pragma unroll
    for (int j = 0; j < 13; j++) {
        int a = r + i + j * 512;
        v[j] = EMB ? float(embedding[a]) : x[a];
        s += v[j] * v[j];
    }
    float inv = rsqrtf(bsum(s) / H + 1.e-5f);
    if (i == 0 && !(inv > 0))
        atomicAdd(bad, 1);
#pragma unroll
    for (int j = 0; j < 13; j++) {
        int b = i + j * 512;
        if (EMB) {
            x[r + b] = v[j] * inv;
            out[r + b] = B(v[j] * inv * (1.f + float(gain[b])));
        } else
            out[r + b] = B(v[j] * inv * float(gain[b]));
    }
}
__global__ void residual(float *x, const float *partial, const float *peer, const B *post, const B *pre,
                         B *out, int *bad) {
    int r = blockIdx.x * H, i = threadIdx.x;
    float y[13], s = 0;
#pragma unroll
    for (int j = 0; j < 13; j++) {
        int a = r + i + j * 512;
        y[j] = partial[a] + peer[a];
        s += y[j] * y[j];
    }
    float inv = rsqrtf(bsum(s) / H + 1.e-8f);
    s = 0;
#pragma unroll
    for (int j = 0; j < 13; j++) {
        int b = i + j * 512;
        y[j] = x[r + b] + y[j] * inv * (1.f + float(post[b]));
        x[r + b] = y[j];
        s += y[j] * y[j];
    }
    float sc = rsqrtf(bsum(s) / H + 1.e-5f);
    if (i == 0 && (!(inv > 0) || !(sc > 0)))
        atomicAdd(bad, 1);
    if (pre) {
#pragma unroll
        for (int j = 0; j < 13; j++) {
            int b = i + j * 512;
            out[r + b] = B(y[j] * sc * (1.f + float(pre[b])));
        }
    }
}
__global__ void preparekv(float *p, B *q, B *k, B *v, int pos, bool local) {
    int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    auto a = p + t * G + h * 128;
    float u = a[i], w = a[i + 64];
    float s = rsqrtf(bsum(u * u + w * w) / 128.f + 1.e-5f) * (h < 16 ? 3.87f : 1.f);
    u *= s;
    w *= s;
    float si = 0, co = 1;
    if (local)
        sincosf(float(pos + t) * freq[i], &si, &co);
    auto to = h < 16 ? q + t * A + h * 128 : k + t * 128;
    to[i] = B(u * co - w * si);
    to[i + 64] = B(w * co + u * si);
    if (h == 16) {
        v[t * 128 + i] = B(a[i + 128]);
        v[t * 128 + i + 64] = B(a[i + 192]);
    }
}
template <bool MLP> __global__ void activation(float *p, B *a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int j = MLP ? (i / F) * 2 * F + i % F : (i / A) * G + i % A + A + 256;
    float x = p[j];
    a[i] = B((MLP ? x * p[j + F] : float(a[i])) / (1.0f + expf(-x)));
}
__global__ void logits(float *out, int n, int *bad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float u = out[i];
        if (!isfinite(u))
            atomicAdd(bad, 1);
        out[i] = 20.f * tanhf(0.19611613513818404f * u / 20.f);
    }
}

// Project the FP32 post-FFN stream before both the DFlash tap and the next pre-norm.
__global__ void project(float *x, const float *v, float scale, const B *pre, B *out, int *bad) {
    int r = blockIdx.x * H, i = threadIdx.x;
    float dot = 0;
    for (int j = i; j < H; j += 512)
        dot += x[r + j] * v[j];
    float alpha = bsum(dot) * scale, sum = 0;
    for (int j = i; j < H; j += 512) {
        float z = x[r + j] - alpha * v[j];
        x[r + j] = z;
        sum += z * z;
    }
    float inv = rsqrtf(bsum(sum) / H + 1e-5f);
    if (!i && !(inv > 0))
        atomicAdd(bad, 1);
    if (pre)
        for (int j = i; j < H; j += 512)
            out[r + j] = B(x[r + j] * inv * (1.f + float(pre[j])));
}

__global__ void vision_input(float *x, B *out, const B *gain) {
    int r = blockIdx.x * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        out[r + i] = B(x[r + i] * (1 + float(gain[i])));
}
