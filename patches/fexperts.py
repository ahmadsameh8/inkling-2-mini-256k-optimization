"""NVFP4 routed-expert matvec with 16-byte weight loads (drop-in for verify_experts.gather).

Lanes: slot = lane / LPR takes output rows base + rr*SLOTS + slot (rr < RPS); lane c = lane % LPR takes
32-value chunks c, c+LPR, ... of K. Per chunk the x values are loaded once and reused for all RPS rows.
fp4 e2m1 is decoded arithmetically, 2 codes per half2 (value * 2^-14, exact incl. subnormals); the 2^14
and the fp8 group scales are applied per 16-value group in fp32. Each pair's arithmetic is fixed (its
own K order, its own lane reduction), so a pair's output does not depend on the other pairs of the
launch: verify rows keep the bits of the same row decoded alone.
"""
import mlx.core as mx

_HDR = r"""
inline float fp8_e4m3(uint bits) {
  uint v = bits & 127u;
  uint u = (v << 7) | (((v + 1) >> 7) << 14) | ((bits & 128u) << 8);
  return float(as_type<half>(ushort(u))) * 256.0f;
}
// 8 fp4 codes of a word (low nibble first) as 4 half2 of value * 2^-14: (n0,n4) (n1,n5) (n2,n6) (n3,n7)
inline void fp4x8(uint u, thread half2* h) {
  h[0] = as_type<half2>(((u << 9) & 0x0E000E00u) | ((u << 12) & 0x80008000u));
  h[1] = as_type<half2>(((u << 5) & 0x0E000E00u) | ((u << 8) & 0x80008000u));
  h[2] = as_type<half2>(((u << 1) & 0x0E000E00u) | ((u << 4) & 0x80008000u));
  h[3] = as_type<half2>(((u >> 3) & 0x0E000E00u) | (u & 0x80008000u));
}
// dot of 8 codes of word u with x[0..7] (x values in natural order)
inline float dot8(uint u, float4 xa, float4 xb) {
  half2 h[4];
  fp4x8(u, h);
  float a = float(h[0].x) * xa.x;
  a = fma(float(h[1].x), xa.y, a);
  a = fma(float(h[2].x), xa.z, a);
  a = fma(float(h[3].x), xa.w, a);
  a = fma(float(h[0].y), xb.x, a);
  a = fma(float(h[1].y), xb.y, a);
  a = fma(float(h[2].y), xb.z, a);
  a = fma(float(h[3].y), xb.w, a);
  return a;
}
"""

_SRC = r"""
    constexpr int SLOTS = 32 / LPR;
    constexpr int CH = K_SIZE / 32;           // 32-value chunks per row
    constexpr int KW = K_SIZE / 8;            // uint32 words per row
    constexpr int KG = K_SIZE / 16;           // scale bytes per row
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int pair = DIRECT ? int(threadgroup_position_in_grid.y) : int(order[threadgroup_position_in_grid.y]);
    const size_t e = size_t(rhs[pair]);
    const int slot = int(lane) / LPR, c = int(lane) % LPR;
    const int base = (int(threadgroup_position_in_grid.z) * NSG + int(sg)) * (SLOTS * RPS);
    const device uint4* wb = (const device uint4*)(w + e * size_t(N_SIZE) * KW);
    const device ushort* sb = (const device ushort*)(scales + e * size_t(N_SIZE) * KG);
    const device vec<T, 4>* xp = (const device vec<T, 4>*)(x + (pair / LHS_DIV) * K_SIZE);
    float res[RPS];
    #pragma clang loop unroll(full)
    for (int rr = 0; rr < RPS; ++rr) res[rr] = 0.0f;
    for (int ch = c; ch < CH; ch += LPR) {
        const float4 x0 = float4(xp[ch * 8 + 0]), x1 = float4(xp[ch * 8 + 1]), x2 = float4(xp[ch * 8 + 2]), x3 = float4(xp[ch * 8 + 3]);
        const float4 x4 = float4(xp[ch * 8 + 4]), x5 = float4(xp[ch * 8 + 5]), x6 = float4(xp[ch * 8 + 6]), x7 = float4(xp[ch * 8 + 7]);
        #pragma clang loop unroll(full)
        for (int rr = 0; rr < RPS; ++rr) {
            const int row = base + rr * SLOTS + slot;
            const uint4 wv = wb[size_t(row) * (KW / 4) + ch];
            const uint sv = sb[size_t(row) * (KG / 2) + ch];
            const float g0 = dot8(wv.x, x0, x1) + dot8(wv.y, x2, x3);
            const float g1 = dot8(wv.z, x4, x5) + dot8(wv.w, x6, x7);
            res[rr] = fma(fp8_e4m3(sv & 255u), g0, res[rr]);
            res[rr] = fma(fp8_e4m3(sv >> 8), g1, res[rr]);
        }
    }
    const float ts = (GLOBAL ? gscale[e] / (448.0f * 6.0f) : 1.0f) * 16384.0f;
    #pragma clang loop unroll(full)
    for (int rr = 0; rr < RPS; ++rr) {
        float v = res[rr];
        #pragma clang loop unroll(full)
        for (int m = 1; m < LPR; m <<= 1) v += simd_shuffle_xor(v, ushort(m));
        if (c == 0) y[size_t(pair) * N_SIZE + base + rr * SLOTS + slot] = T(v * ts);
    }
"""
_k = {}


def _kernel(glob, direct):
    key = (glob, direct)
    if key not in _k:
        _k[key] = mx.fast.metal_kernel(
            name=f"fexperts_{int(glob)}{int(direct)}", input_names=["x", "w", "scales", "gscale", "rhs", "order"],
            output_names=["y"], header=_HDR,
            source=_SRC.replace("GLOBAL", str(int(glob))).replace("DIRECT", str(int(direct))))
    return _k[key]


def gather(proj, x, rhs, pairs_per_row, order, *, lpr=None, rps=2, nsg=4):
    k = int(x.shape[-1]); n = int(proj.weight.shape[-2]); p = int(rhs.shape[0])
    if lpr is None:
        lpr = 8 if (k // 32) % 8 == 0 else 4
    assert k % 32 == 0 and (k // 32) % lpr == 0
    rows_tg = nsg * (32 // lpr) * rps
    assert n % rows_tg == 0, (n, rows_tg)
    glob = proj.scales_in_kernel(x.dtype)
    gscale = proj.global_scale if glob else proj.scales
    return _kernel(glob, order is None)(
        inputs=[x, proj.weight, proj.scales, gscale, rhs, rhs if order is None else order],
        template=[("T", x.dtype), ("K_SIZE", k), ("N_SIZE", n), ("LHS_DIV", int(pairs_per_row)),
                  ("LPR", lpr), ("RPS", rps), ("NSG", nsg)],
        grid=(32 * nsg, p, n // rows_tg), threadgroup=(32 * nsg, 1, 1),
        output_shapes=[(p, n)], output_dtypes=[x.dtype])[0]
