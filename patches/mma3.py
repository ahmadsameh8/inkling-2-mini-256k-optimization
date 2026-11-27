"""q8 KV decode/verify attention on simdgroup MMA with the dequant moved out of the inner products.

Q.K   = ks_g * (Q . K8_g) + kb_g * sum(Q_g)              (per key, per 64-dim group g)
P.V   = sum_key K8-free:  (vs_g[key] * p) . V8  +  sum_key vb_g[key] * p
So the MMAs run on raw byte values (0..255, exact in half) and scale/bias cost a few FMAs per score.

Layouts (one KV head shown; all [1, H, ...]):
  k8   [S, 32]  uint32 : MLX affine 8-bit, bytes in dim order (mx.quantize output, unchanged)
  v8i  [S/2, 64] uint32: key pairs interleaved, word dp of pair p = bytes
                         (v[2p][2dp], v[2p][2dp+1], v[2p+1][2dp], v[2p+1][2dp+1])
  meta [S, 8]   half   : (ks0, kb0, vs0, vb0, ks1, kb1, vs1, vb1)
QK permutation (block db in 0..15, group g = db/8, j = db%8, A column i):
  dim = 64g + 16(i/2) + 4(j/2) + (j&1) + 2(i&1)   -> lane's 2 values = bytes (0,2) or (1,3) of one word
PV permutation (A row i): dim = 64g + 8i + j      -> lane's 2 values (keys fn, fn+1) = bytes (0,2) or (1,3)
Simdgroup sg of a threadgroup takes q-tile t = sg % QT of split tg.x*SPT + sg/QT (all tiles of a split read
the same KV at about the same time). Partials are folded by mrdecode's fold kernel.
"""
import mlx.core as mx
from mrdecode import _kernels as _mr_kernels

_HDR = r"""
inline half2 lo_bytes(uint w) { return as_type<half2>((w & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h); }
inline half2 hi_bytes(uint w) { return as_type<half2>(((w >> 8) & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h); }
"""

_SRC = r"""
    constexpr float LOG2E = 1.4426950408889634f;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const int hk = threadgroup_position_in_grid.y;
    const int t = int(sg) % QT;
    const int split = int(threadgroup_position_in_grid.x) * SPT + int(sg) / QT;
    const int S = dims[0];
    const int NS = dims[1];
    if (split >= NS) return;
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    const int k_begin = split * SPLIT;
    const int k_end = min(k_begin + SPLIT, S);
    const float qscale = scale[0] * LOG2E;

    // Q^T as B operand: (dim row fm under the QK permutation, qrow fn+e); qs[g][e] = sum of q over group g.
    simdgroup_half8x8 Qb[16];
    float qs[2][2];
    #pragma clang loop unroll(full)
    for (int e = 0; e < 2; ++e) {
        const int qi = t * 8 + fn + e;
        const int r = qi / G, g = qi % G;
        const bool ok = qi < RR * G;
        const device T* qp = q + (hk * G + (ok ? g : 0)) * q_strides[1] + (ok ? r : 0) * q_strides[2];
        float a0 = 0.0f, a1 = 0.0f;
        #pragma clang loop unroll(full)
        for (int db = 0; db < 16; ++db) {
            const int gg = db / 8, j = db % 8;
            const int d = 64 * gg + 16 * (fm / 2) + 4 * (j / 2) + (j & 1) + 2 * (fm & 1);
            const half hv = ok ? half(qp[d * q_strides[3]]) : half(0);
            Qb[db].thread_elements()[e] = hv;
            if (gg == 0) a0 += float(hv); else a1 += float(hv);
        }
        a0 += simd_shuffle_xor(a0, 2); a0 += simd_shuffle_xor(a0, 4); a0 += simd_shuffle_xor(a0, 16);
        a1 += simd_shuffle_xor(a1, 2); a1 += simd_shuffle_xor(a1, 4); a1 += simd_shuffle_xor(a1, 16);
        qs[0][e] = a0; qs[1][e] = a1;
    }
    simdgroup_float8x8 Ob[16];
    #pragma clang loop unroll(full)
    for (int db = 0; db < 16; ++db) Ob[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m[2] = {-FLT_MAX, -FLT_MAX}, l[2] = {0.0f, 0.0f}, bs[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    const int near = S - RR - RB;
    const device uint4* kbase = (const device uint4*)(k8 + hk * k8_strides[1]);
    const device uint4* vbase = (const device uint4*)(v8i + hk * v8i_strides[1]);
    const device uint4* mbase = (const device uint4*)(meta + hk * meta_strides[1]);
    const size_t kst = k8_strides[2] / 4, vst = v8i_strides[2] / 4, mst = meta_strides[2] / 8;

    uint4 nka, nkb, nva, nvb, nmt;
    #define LOADT(K0) { const int keyA_ = min((K0) + fm, S - 1); const int pr_ = min((K0) + fn, S - 1) / 2; \
        nka = kbase[keyA_ * kst + (fn / 2)]; nkb = kbase[keyA_ * kst + 4 + (fn / 2)]; \
        nva = vbase[pr_ * vst + fm]; nvb = vbase[pr_ * vst + 8 + fm]; nmt = mbase[keyA_ * mst]; }
    if (PF) LOADT(k_begin);
    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        if (!PF) LOADT(k0);
        const uint4 ka = nka, kb4 = nkb, va = nva, vb4 = nvb, mt = nmt;
        if (PF) { if (k0 + 8 < k_end) LOADT(k0 + 8); }
        const half4 mlo = as_type<half4>(mt.xy);
        const half4 mhi = as_type<half4>(mt.zw);
        // ---- QK on raw bytes ----
        simdgroup_float8x8 St0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 St1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 St2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 St3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        {
            const uint kw[8] = {ka.x, ka.y, ka.z, ka.w, kb4.x, kb4.y, kb4.z, kb4.w};
            #pragma clang loop unroll(full)
            for (int jj = 0; jj < 8; ++jj) {
                #pragma clang loop unroll(full)
                for (int gg = 0; gg < 2; ++gg) {
                    const int db = gg * 8 + jj;
                    const uint w = kw[gg * 4 + jj / 2];
                    const half2 hv = (db & 1) ? hi_bytes(w) : lo_bytes(w);
                    simdgroup_half8x8 A;
                    A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                    if (ACC == 4 && (jj & 1)) {
                        if (gg == 0) simdgroup_multiply_accumulate(St2, A, Qb[db], St2);
                        else simdgroup_multiply_accumulate(St3, A, Qb[db], St3);
                    } else {
                        if (gg == 0) simdgroup_multiply_accumulate(St0, A, Qb[db], St0);
                        else simdgroup_multiply_accumulate(St1, A, Qb[db], St1);
                    }
                }
            }
        }
        if (ACC == 4) {
            St0.thread_elements()[0] += St2.thread_elements()[0]; St0.thread_elements()[1] += St2.thread_elements()[1];
            St1.thread_elements()[0] += St3.thread_elements()[0]; St1.thread_elements()[1] += St3.thread_elements()[1];
        }
        const float ks0 = mlo.x, kb0 = mlo.y, vs0 = mlo.z, vb0 = mlo.w;
        const float ks1 = mhi.x, kb1 = mhi.y, vs1 = mhi.z, vb1 = mhi.w;
        const bool edge = k0 + 8 > near || k0 + 8 > k_end;
        simdgroup_half8x8 P0, P1;
        #pragma clang loop unroll(full)
        for (int e = 0; e < 2; ++e) {
            float sv = qscale * (ks0 * St0.thread_elements()[e] + ks1 * St1.thread_elements()[e]
                                 + kb0 * qs[0][e] + kb1 * qs[1][e]);
            bool vd = true;
            if (edge) {
                const int qi = t * 8 + fn + e;
                const int r = min(qi / G, RR - 1);
                const int key = k0 + fm;
                const int dist = (S - RR + r) - key;
                vd = key < k_end && dist >= 0 && qi < RR * G;
                if (vd && dist < RB) {
                    const int h = hk * G + qi % G;
                    sv += float(rel[r * rel_strides[1] + h * rel_strides[2] + dist * rel_strides[3]]) * LOG2E;
                }
            }
            sv = vd ? sv : -FLT_MAX;
            float tm = max(sv, simd_shuffle_xor(sv, 2));
            tm = max(tm, simd_shuffle_xor(tm, 4));
            tm = max(tm, simd_shuffle_xor(tm, 16));
            if (tm > m[e] + 8.0f) {
                const float f = fast::exp2(m[e] - tm);
                l[e] *= f; bs[0][e] *= f; bs[1][e] *= f;
                #pragma clang loop unroll(full)
                for (int db = 0; db < 16; ++db) Ob[db].thread_elements()[e] *= f;
                m[e] = tm;
            }
            const float p = vd ? fast::exp2(sv - m[e]) : 0.0f;
            l[e] += p;
            bs[0][e] = fma(vb0, p, bs[0][e]);
            bs[1][e] = fma(vb1, p, bs[1][e]);
            P0.thread_elements()[e] = half(vs0 * p);
            P1.thread_elements()[e] = half(vs1 * p);
        }
        // ---- PV on raw bytes ----
        {
            const uint vw[8] = {va.x, va.y, va.z, va.w, vb4.x, vb4.y, vb4.z, vb4.w};
            #pragma clang loop unroll(full)
            for (int db = 0; db < 16; ++db) {
                const uint w = vw[(db / 8) * 4 + (db % 8) / 2];
                const half2 hv = (db & 1) ? hi_bytes(w) : lo_bytes(w);
                simdgroup_half8x8 A;
                A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                simdgroup_multiply_accumulate(Ob[db], A, db < 8 ? P0 : P1, Ob[db]);
            }
        }
    }
    // ---- partials: lane holds O^T(dim 64g + 8fm + j, qrow fn+e) = Ob[8g + j] ----
    #pragma clang loop unroll(full)
    for (int e = 0; e < 2; ++e) {
        float lt = l[e], b0 = bs[0][e], b1 = bs[1][e];
        lt += simd_shuffle_xor(lt, 2); lt += simd_shuffle_xor(lt, 4); lt += simd_shuffle_xor(lt, 16);
        b0 += simd_shuffle_xor(b0, 2); b0 += simd_shuffle_xor(b0, 4); b0 += simd_shuffle_xor(b0, 16);
        b1 += simd_shuffle_xor(b1, 2); b1 += simd_shuffle_xor(b1, 4); b1 += simd_shuffle_xor(b1, 16);
        const int qi = t * 8 + fn + e;
        if (qi >= RR * G) continue;
        const int r = qi / G, h = hk * G + qi % G;
        const size_t slot = ((size_t)h * RR + r) * NS + split;
        if (fm == 0) { part_m[slot] = m[e]; part_l[slot] = lt; }
        #pragma clang loop unroll(full)
        for (int g = 0; g < 2; ++g) {
            const float bb = g ? b1 : b0;
            device float4* op = (device float4*)(part_o + slot * 128 + 64 * g + 8 * fm);
            op[0] = float4(Ob[8 * g + 0].thread_elements()[e], Ob[8 * g + 1].thread_elements()[e],
                           Ob[8 * g + 2].thread_elements()[e], Ob[8 * g + 3].thread_elements()[e]) + bb;
            op[1] = float4(Ob[8 * g + 4].thread_elements()[e], Ob[8 * g + 5].thread_elements()[e],
                           Ob[8 * g + 6].thread_elements()[e], Ob[8 * g + 7].thread_elements()[e]) + bb;
        }
    }
"""
_k = {}


def pack_q8(k, v):
    """fp16 K, V [1, H, S, 128] -> (k8 [1,H,S,32] u32, v8i [1,H,S2/2,64] u32, meta [1,H,S,8] half).
    S2 = S rounded up to even (the pad key is never attended: it is past S)."""
    kq, ks, kb = mx.quantize(k, group_size=64, bits=8)
    vq, vs, vb = mx.quantize(v, group_size=64, bits=8)
    meta = mx.stack([ks, kb, vs, vb], axis=-1).reshape(*ks.shape[:-1], 8).astype(mx.float16)
    return kq, interleave_v(vq), meta


def interleave_v(vq):
    b, h, s, _ = vq.shape
    vb = vq.view(mx.uint8)
    if s % 2:
        vb = mx.concatenate([vb, mx.zeros((b, h, 1, 128), mx.uint8)], axis=2)
        s += 1
    vb = vb.reshape(b, h, s // 2, 2, 64, 2).transpose(0, 1, 2, 4, 3, 5)
    return mx.contiguous(vb).reshape(b, h, s // 2, 256).view(mx.uint32)


def mma3_attention(q, k8, v8i, meta, rel, sink, *, scale, s=None, split=1024, spt=1, acc=2, pf=0):
    _, hq, rr, d = q.shape
    assert d == 128
    hkv = k8.shape[1]
    s = k8.shape[2] if s is None else int(s)
    g = hq // hkv
    qt = -(-rr * g // 8)
    if "part" not in _k:
        _k["part"] = mx.fast.metal_kernel(
            name="mma3_decode_part", input_names=["q", "k8", "v8i", "meta", "rel", "dims", "scale"],
            output_names=["part_o", "part_m", "part_l"], source=_SRC, header=_HDR, ensure_row_contiguous=False)
    ns = -(-s // split)
    po, pm, pl = _k["part"](
        inputs=[q, k8, v8i, meta, rel, mx.array([s, ns], dtype=mx.int32), mx.array([scale], dtype=mx.float32)],
        template=[("T", q.dtype), ("G", g), ("RR", rr), ("QT", qt), ("SPLIT", split), ("RB", rel.shape[-1]),
                  ("SPT", spt), ("ACC", acc), ("PF", pf)],
        grid=(-(-ns // spt) * spt * qt * 32, hkv, 1), threadgroup=(spt * qt * 32, 1, 1),
        output_shapes=[(hq * rr * ns * d,), (hq * rr * ns,), (hq * rr * ns,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32])
    _, fold = _mr_kernels()
    return fold(inputs=[po, pm, pl, sink, mx.array([rr, ns], dtype=mx.int32)],
                template=[("T", q.dtype), ("D", d)], grid=(hq * rr * 32, 1, 1), threadgroup=(32, 1, 1),
                output_shapes=[(1, hq, rr, d)], output_dtypes=[q.dtype])[0]
