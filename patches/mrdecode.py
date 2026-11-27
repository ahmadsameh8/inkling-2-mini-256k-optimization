"""Multi-row split-K decode attention for Inkling 2 global layers (KV read once for all rows).

One simdgroup reduces one split of SPLIT keys of one KV head for ALL query vectors of
that KV head: R rows x G query heads, packed as 8-row tiles (QT = ceil(R*G/8) tiles).
K and V are read straight from device memory into simdgroup matrices (no threadgroup
staging, no barriers). Scores accumulate in fp32 in the log2 domain. Row r is the query
of key index S-R+r: it sees keys <= S-R+r, with the relative bias rel[r, h, d] added for
backward distance d < RB. Partials are folded with the zero-value sink by the same fold
kernel layout as oMLX's gqa_flash_decode_attention (part_o/part_m/part_l per split).
"""

import mlx.core as mx

_SRC = r"""
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int DB = D / 8;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const int hk = threadgroup_position_in_grid.y;
    const int split = int(threadgroup_position_in_grid.x) * NSG + int(sg);
    const int S = dims[0];
    const int NS = dims[1];
    if (split >= NS) {
        return;
    }
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    const int k_begin = split * SPLIT;
    const int k_end = min(k_begin + SPLIT, S);
    const float qscale = scale[0] * LOG2E;

    // Query tiles: tile t row fm is query vector qi = 8t + fm = r*G + g.
    simdgroup_half8x8 Qf[QT][DB];
    int a_row[QT];
    #pragma clang loop unroll(full)
    for (int t = 0; t < QT; ++t) {
        const int qi = t * 8 + fm;
        const int r = qi / G;
        const int g = qi % G;
        const bool ok = r < RR;
        a_row[t] = S - RR + (ok ? r : 0);
        #pragma clang loop unroll(full)
        for (int db = 0; db < DB; ++db) {
            float2 qv = float2(0.0f);
            if (ok) {
                const device T* qp = q + (hk * G + g) * q_strides[1] + r * q_strides[2]
                    + (db * 8 + fn) * q_strides[3];
                qv = float2(float(qp[0]), float(qp[q_strides[3]]));
            }
            Qf[t][db].thread_elements()[0] = half(qv.x);
            Qf[t][db].thread_elements()[1] = half(qv.y);
            if (KT == 0) {
                // Q^T fragment: element (dim fm, qrow fn+e) = q[qrow 8t+fn+e][dim db*8+fm]
                #pragma clang loop unroll(full)
                for (int e = 0; e < 2; ++e) {
                    const int qj = t * 8 + fn + e;
                    const int rj = qj / G, gj = qj % G;
                    float x = 0.0f;
                    if (rj < RR) x = float(q[(hk * G + gj) * q_strides[1] + rj * q_strides[2] + (db * 8 + fm) * q_strides[3]]);
                    Qf[t][db].thread_elements()[e] = half(x);
                }
            }
        }
    }
    simdgroup_float8x8 Of[QT][DB];
    float m[QT];
    float l[QT];
    #pragma clang loop unroll(full)
    for (int t = 0; t < QT; ++t) {
        m[t] = -FLT_MAX;
        l[t] = 0.0f;
        #pragma clang loop unroll(full)
        for (int db = 0; db < DB; ++db) {
            Of[t][db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    const device half* kb = (const device half*)k + hk * k_strides[1];
    const device half* vb = (const device half*)v + hk * v_strides[1];
    const int ks = k_strides[2];
    const int vs = v_strides[2];
    // Keys from here on are within RB + RR of the end: bias and causal mask apply.
    const int near = S - RR - RB;

    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const bool full = k0 + 8 <= k_end;
        simdgroup_float8x8 Sf[QT];
        #pragma clang loop unroll(full)
        for (int t = 0; t < QT; ++t) {
            Sf[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma clang loop unroll(full)
        for (int db = 0; db < DB; ++db) {
            simdgroup_half8x8 Kt;
            if (full && KT == 0) {
                simdgroup_load(Kt, kb + (size_t)k0 * ks + db * 8, ks);
            } else if (full) {
                simdgroup_load(Kt, kb + (size_t)k0 * ks + db * 8, ks, ulong2(0, 0), true);
            } else if (KT == 0) {
                #pragma clang loop unroll(full)
                for (int e = 0; e < 2; ++e) {
                    const int key = k0 + fm;
                    Kt.thread_elements()[e] = key < k_end ? kb[(size_t)key * ks + db * 8 + fn + e] : half(0);
                }
            } else {
                #pragma clang loop unroll(full)
                for (int e = 0; e < 2; ++e) {
                    const int key = k0 + fn + e;
                    Kt.thread_elements()[e] = key < k_end ? kb[(size_t)key * ks + db * 8 + fm] : half(0);
                }
            }
            #pragma clang loop unroll(full)
            for (int t = 0; t < QT; ++t) {
                if (KT == 0) simdgroup_multiply_accumulate(Sf[t], Kt, Qf[t][db], Sf[t]);
                else simdgroup_multiply_accumulate(Sf[t], Qf[t][db], Kt, Sf[t]);
            }
        }
        if (KT == 0) {
            // S(fm, fn+e) = S^T(fn+e, fm), which lives in lane src(e), element fm&1.
            #pragma clang loop unroll(full)
            for (int t = 0; t < QT; ++t) {
                const float a0 = Sf[t].thread_elements()[0];
                const float a1 = Sf[t].thread_elements()[1];
                float r2[2];
                #pragma clang loop unroll(full)
                for (int e = 0; e < 2; ++e) {
                    const int i = fn + e;
                    const ushort src = ((fm >> 1) & 1) + 2 * (i & 1) + 4 * ((i >> 1) & 1) + 8 * ((fm >> 2) & 1) + 16 * ((i >> 2) & 1);
                    const float x0 = simd_shuffle(a0, src);
                    const float x1 = simd_shuffle(a1, src);
                    r2[e] = (fm & 1) ? x1 : x0;
                }
                Sf[t].thread_elements()[0] = r2[0];
                Sf[t].thread_elements()[1] = r2[1];
            }
        }
        const bool edge = !full || k0 + 8 > near;
        simdgroup_half8x8 Pf[QT];
        #pragma clang loop unroll(full)
        for (int t = 0; t < QT; ++t) {
            float s0 = Sf[t].thread_elements()[0] * qscale;
            float s1 = Sf[t].thread_elements()[1] * qscale;
            bool v0 = true, v1 = true;
            if (edge) {
                const int qi = t * 8 + fm;
                const int r = min(qi / G, RR - 1);
                const int h = hk * G + qi % G;
                const device T* relp = rel + r * rel_strides[1] + h * rel_strides[2];
                const int d0 = a_row[t] - (k0 + fn);
                const int d1 = d0 - 1;
                v0 = d0 >= 0 && k0 + fn < k_end;
                v1 = d1 >= 0 && k0 + fn + 1 < k_end;
                if (v0 && d0 < RB) s0 += float(relp[d0 * rel_strides[3]]) * LOG2E;
                if (v1 && d1 < RB) s1 += float(relp[d1 * rel_strides[3]]) * LOG2E;
            }
            float rmax = max(v0 ? s0 : -FLT_MAX, v1 ? s1 : -FLT_MAX);
            rmax = max(rmax, simd_shuffle_xor(rmax, 1));
            rmax = max(rmax, simd_shuffle_xor(rmax, 8));
            const float m_new = (LAZY == 0 || rmax > m[t] + 8.0f) ? max(m[t], rmax) : m[t];
            const float factor = fast::exp2(m[t] - m_new);
            const bool resc = simd_any(m_new != m[t]);
            const float p0 = v0 ? fast::exp2(s0 - m_new) : 0.0f;
            const float p1 = v1 ? fast::exp2(s1 - m_new) : 0.0f;
            float rsum = p0 + p1;
            rsum += simd_shuffle_xor(rsum, 1);
            rsum += simd_shuffle_xor(rsum, 8);
            l[t] = l[t] * factor + rsum;
            m[t] = m_new;
            Pf[t].thread_elements()[0] = half(p0);
            Pf[t].thread_elements()[1] = half(p1);
            if (resc) {
                #pragma clang loop unroll(full)
                for (int db = 0; db < DB; ++db) {
                    Of[t][db].thread_elements()[0] *= factor;
                    Of[t][db].thread_elements()[1] *= factor;
                }
            }
        }
        #pragma clang loop unroll(full)
        for (int db = 0; db < DB; ++db) {
            simdgroup_half8x8 Vm;
            if (full) {
                simdgroup_load(Vm, vb + (size_t)k0 * vs + db * 8, vs);
            } else {
                #pragma clang loop unroll(full)
                for (int e = 0; e < 2; ++e) {
                    const int key = k0 + fm;
                    Vm.thread_elements()[e] = key < k_end ? vb[(size_t)key * vs + db * 8 + fn + e] : half(0);
                }
            }
            #pragma clang loop unroll(full)
            for (int t = 0; t < QT; ++t) {
                simdgroup_multiply_accumulate(Of[t][db], Pf[t], Vm, Of[t][db]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int t = 0; t < QT; ++t) {
        const int qi = t * 8 + fm;
        const int r = qi / G;
        if (r >= RR) {
            continue;
        }
        const int h = hk * G + qi % G;
        const size_t slot = ((size_t)h * RR + r) * NS + split;
        if (fn == 0) {
            part_m[slot] = m[t];
            part_l[slot] = l[t];
        }
        device float* op = part_o + slot * D;
        #pragma clang loop unroll(full)
        for (int db = 0; db < DB; ++db) {
            op[db * 8 + fn] = Of[t][db].thread_elements()[0];
            op[db * 8 + fn + 1] = Of[t][db].thread_elements()[1];
        }
    }
"""

_FOLD = r"""
    constexpr float LOG2E = 1.4426950408889634f;
    const int L = fdims[0];
    const int NS = fdims[1];
    const uint lane = thread_index_in_simdgroup;
    const int row = threadgroup_position_in_grid.x;
    const int pos = row % L;
    const int h = row / L;
    constexpr int PER = D / 32;
    float m = float(sink[pos * sink_strides[1] + h * sink_strides[2]]) * LOG2E;
    float l = 1.0f;
    float o[PER];
    for (int i = 0; i < PER; ++i) o[i] = 0.0f;
    const size_t base = (size_t)row * NS;
    for (int c = 0; c < NS; ++c) {
        const float lc = part_l[base + c];
        if (!(lc > 0.0f)) continue;
        const float mc = part_m[base + c];
        const float m_new = max(m, mc);
        const float f0 = fast::exp2(m - m_new);
        const float f1 = fast::exp2(mc - m_new);
        l = l * f0 + lc * f1;
        m = m_new;
        const device float* po = part_o + (base + c) * D;
        for (int i = 0; i < PER; ++i) o[i] = o[i] * f0 + po[int(lane) + 32 * i] * f1;
    }
    const float inv = 1.0f / l;
    for (int i = 0; i < PER; ++i) out[(size_t)row * D + int(lane) + 32 * i] = T(o[i] * inv);
"""

_kern = {}


def _kernels():
    if not _kern:
        _kern["part"] = mx.fast.metal_kernel(
            name="mr_decode_part", input_names=["q", "k", "v", "rel", "dims", "scale"],
            output_names=["part_o", "part_m", "part_l"], source=_SRC, ensure_row_contiguous=False)
        _kern["fold"] = mx.fast.metal_kernel(
            name="mr_decode_fold", input_names=["part_o", "part_m", "part_l", "sink", "fdims"],
            output_names=["out"], source=_FOLD, ensure_row_contiguous=False)
    return _kern["part"], _kern["fold"]


def split_for(s, hkv, target=2048):
    sp = -(-s * hkv // target)
    sp = max(256, min(4096, -(-sp // 64) * 64))
    return sp


def mr_decode_attention(q, k, v, rel, sink, *, scale, split=None, nsg=4, lazy=1, kt=0):
    """q [1, Hq, R, D] fp16 (row r = query of key S-R+r); k, v [1, Hkv, S, D] fp16 (views ok);
    rel [1, R, Hq, RB]; sink [1, R, Hq]. Returns [1, Hq, R, D]."""
    _, hq, rr, d = q.shape
    hkv, s = k.shape[1], k.shape[2]
    g = hq // hkv
    qt = -(-rr * g // 8)
    split = split or split_for(s, hkv)
    ns = -(-s // split)
    part, fold = _kernels()
    po, pm, pl = part(
        inputs=[q, k, v, rel, mx.array([s, ns], dtype=mx.int32), mx.array([scale], dtype=mx.float32)],
        template=[("T", q.dtype), ("D", d), ("G", g), ("RR", rr), ("QT", qt), ("SPLIT", split),
                  ("RB", rel.shape[-1]), ("NSG", nsg), ("LAZY", lazy), ("KT", kt)],
        grid=(-(-ns // nsg) * nsg * 32, hkv, 1), threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(hq * rr * ns * d,), (hq * rr * ns,), (hq * rr * ns,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32])
    return fold(
        inputs=[po, pm, pl, sink, mx.array([rr, ns], dtype=mx.int32)],
        template=[("T", q.dtype), ("D", d)],
        grid=(hq * rr * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1, hq, rr, d)], output_dtypes=[q.dtype])[0]


def reference(q, k, v, rel, sink, scale):
    """fp32 reference: row r sees keys <= S-R+r, bias for distance < RB, zero-value sink."""
    _, hq, rr, d = q.shape
    hkv, s = k.shape[1], k.shape[2]
    g = hq // hkv
    rb = rel.shape[-1]
    kk = mx.repeat(k[0].astype(mx.float32), g, axis=0)  # [hq, S, D]
    vv = mx.repeat(v[0].astype(mx.float32), g, axis=0)
    sc = (q[0].astype(mx.float32) @ kk.transpose(0, 2, 1)) * scale  # [hq, R, S]
    idx = mx.arange(s)[None, None, :]
    a = (s - rr + mx.arange(rr))[None, :, None]
    dist = a - idx
    relr = rel[0].astype(mx.float32).transpose(1, 0, 2)  # [hq, R, RB]
    bias = mx.take_along_axis(relr, mx.clip(dist, 0, rb - 1).astype(mx.int32) * mx.ones((hq, 1, 1), mx.int32), axis=-1)
    sc = sc + mx.where((dist >= 0) & (dist < rb), bias, 0.0)
    sc = mx.where(dist >= 0, sc, -mx.inf)
    sk = sink[0].astype(mx.float32).transpose(1, 0)[..., None]  # [hq, R, 1]
    mmax = mx.maximum(sc.max(-1, keepdims=True), sk)
    p = mx.exp(sc - mmax)
    z = p.sum(-1, keepdims=True) + mx.exp(sk - mmax)
    return ((p @ vv) / z)[None]
