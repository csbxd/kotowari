// DFlash-2 release. Its only interface to target token selection is a
// proposed sequence. The target always recomputes every accepted token.
constexpr int DH = H * 5 / 2, DK = 512, DC = 1664, DW = 16;
int width = 8;
bool draft_enabled = false, record_features = false;
B *predecessor, *successor;
struct DraftLayer {
    Matrix conv[2], query, kv, o, up, down;
    B *gain[2], *base[2], *qn, *kn, *k, *v;
};
struct Draft {
    Matrix fc, selector;
    B *ctxnorm, *norm, *feature, *key, *value;
    float *coeff;
    DraftLayer layer[5];
};
void flashdraft(void *, void *, void *, void *, float *, int, int, cudaStream_t);

__global__ void tap_feature(const float *x, B *dst, int rank, int tap) {
    int lane = threadIdx.x, offset = tap * H - rank * DH;
    for (int j = lane; j < H; j += blockDim.x) {
        if (unsigned(offset + j) < DH)
            dst[blockIdx.x * DH + offset + j] = B(x[blockIdx.x * H + j]);
    }
}
__global__ void convert_input(B *rows, float *x) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    x[j] = float(rows[j]);
}
__global__ void conv_side(B *in, B *out, const B *base, const float *coeff, const float *left,
                          const float *right, float *res) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int h = j % H, i = j / H, g = h / 16;
    int side = left ? 1 : 0;
    coeff += i * DC + side * DC / 2 + g;
    base += h + side * H * 2;
    float x0 = left ? left[j] + right[j] : float(in[j]);
    float y = x0 * (float(base[0]) + coeff[0]);
    if (i) {
        float x1 = left ? left[j - H] + right[j - H] : float(in[j - H]);
        y += x1 * (float(base[H]) + coeff[DC / 4]);
    }
    if (left)
        res[j] += y;
    else
        out[j] = B(y);
}
__global__ void draft_rope(const float *p, const B *gain, B *out, B *value, int pos, bool context) {
    int h = blockIdx.y, t = blockIdx.x, i = threadIdx.x;
    int width = value ? DK : A;
    int slot = context ? (pos + t) % 2048 : t;
    const float *src = p + t * (value ? DK * 2 : A) + h * 128;
    float a = src[i], b = src[i + 64];
    float inv = rsqrtf(bsum(a * a + b * b) / 128.f + 1.e-5f);
    a *= inv * float(gain[i]);
    b *= inv * float(gain[i + 64]);
    float si, co;
    sincosf(float(pos + t) * freq[i], &si, &co);
    int j = slot * width + h * 128 + i;
    out[j] = B(a * co - b * si);
    out[j + 64] = B(b * co + a * si);
    if (value) {
        value[j] = B(src[i + DK]);
        value[j + 64] = B(src[i + 64 + DK]);
    }
}
