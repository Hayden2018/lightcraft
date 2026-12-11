// FLUX.2-klein high-throughput GEMM kernel (`Y = X * W^T` with optional weight_scale, bias, residual, or gated residual).
//
//   X    [M, K] row-major f32 (K is a multiple of 4)
//   W    [N, K] row-major:
//        - `fp8` variant: array<u32> packing 4 OCP FP8 E4M3FN bytes per u32 (little-endian), scaled by `p.scale`
//        - `f32` variant: array<vec4<f32>>
//   aux  [N] f32: bias (when flags & 1 != 0) or gate (when flags & 4 != 0); unused otherwise
//   Y    [M, N] row-major f32
//
// 256 threads (16x16), BM=128, BN=64, BK=16 (8x4 = 32 outputs per thread) with register prefetch
// double-buffering across K-tiles, branchless 5-op OCP FP8 decode (zero shared-mem bank conflicts),
// and explicit component-wise `fma` outer products (total shared memory = 15 KB <= 16 KB).

struct P {
    m: u32,
    n: u32,
    k: u32,
    // bit 0: + aux[n] (bias); bit 1: Y += val (residual); bit 2: Y += aux[n] * val (gated residual)
    flags: u32,
    scale: f32,
    zero: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<{{WEIGHT}}>;
@group(0) @binding(3) var<storage, read> aux: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

const BM: u32 = 128u;
const BN: u32 = 64u;
const BK: u32 = 16u;
const KV: u32 = 4u;
const KS: u32 = 5u;

var<workgroup> As: array<vec4<f32>, BM * KS>;
var<workgroup> Bs: array<vec4<f32>, BN * KS>;

fn load_a(m0: u32, k0: u32, row: u32, col: u32) -> vec4<f32> {
    let m = m0 + row;
    let kq = k0 / 4u + col;
    let k4 = p.k / 4u;
    if (m < p.m && kq < k4) {
        return x[m * k4 + kq];
    }
    return vec4<f32>(0.0);
}

// #if fp8
fn fp8_to_f32(b: u32) -> f32 {
    let sign = (b & 0x80u) << 24u;
    let em = b & 0x7fu;
    let normal = bitcast<f32>(sign | ((em + 0x3c0u) << 20u));
    let sub = bitcast<f32>(sign | 0x3b000000u) * f32(em);
    return select(select(normal, sub, em < 8u), 0.0, em == 0x7fu);
}

fn load_b(n0: u32, k0: u32, row: u32, col: u32) -> vec4<f32> {
    let n = n0 + row;
    let kq = k0 / 4u + col;
    let k4 = p.k / 4u;
    if (n < p.n && kq < k4) {
        let packed = w[n * k4 + kq];
        return vec4<f32>(
            fp8_to_f32(packed & 0xffu),
            fp8_to_f32((packed >> 8u) & 0xffu),
            fp8_to_f32((packed >> 16u) & 0xffu),
            fp8_to_f32(packed >> 24u),
        );
    }
    return vec4<f32>(0.0);
}
// #endif

// #if f32
fn load_b(n0: u32, k0: u32, row: u32, col: u32) -> vec4<f32> {
    let n = n0 + row;
    let kq = k0 / 4u + col;
    let k4 = p.k / 4u;
    if (n < p.n && kq < k4) {
        return w[n * k4 + kq];
    }
    return vec4<f32>(0.0);
}
// #endif

fn put(m: u32, n: u32, acc: f32) {
    if (m >= p.m || n >= p.n) {
        return;
    }
    var v = acc * p.scale;
    if ((p.flags & 1u) != 0u) {
        v += aux[n];
    }
    let o = m * p.n + n + p.zero;
    if ((p.flags & 4u) != 0u) {
        y[o] = y[o] + aux[n] * v;
    } else if ((p.flags & 2u) != 0u) {
        y[o] = y[o] + v;
    } else {
        y[o] = v;
    }
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    // 2D L2-cache swizzle (GROUP_N = 8): 128 active workgroups share 1.5 MB of W and 24 MB of X
    // inside L2 cache simultaneously instead of thrashing X across all N-strips.
    let num_m = (p.m + BM - 1u) / BM;
    let num_n = (p.n + BN - 1u) / BN;
    let linear = wg.y * num_m + wg.x;
    let group_n = 8u;
    let group_size = group_n * num_m;
    let group_id = linear / group_size;
    let first_n = group_id * group_n;
    let rem = linear - group_id * group_size;
    let cur_gn = min(group_n, num_n - first_n);
    let m0 = (rem / cur_gn) * BM;
    let n0 = (first_n + (rem % cur_gn)) * BN;
    let tx = tid % 16u;
    let ty = tid / 16u;
    let lr = tid / KV;
    let lc = tid % KV;

    var c00 = 0.0; var c01 = 0.0; var c02 = 0.0; var c03 = 0.0;
    var c10 = 0.0; var c11 = 0.0; var c12 = 0.0; var c13 = 0.0;
    var c20 = 0.0; var c21 = 0.0; var c22 = 0.0; var c23 = 0.0;
    var c30 = 0.0; var c31 = 0.0; var c32 = 0.0; var c33 = 0.0;
    var c40 = 0.0; var c41 = 0.0; var c42 = 0.0; var c43 = 0.0;
    var c50 = 0.0; var c51 = 0.0; var c52 = 0.0; var c53 = 0.0;
    var c60 = 0.0; var c61 = 0.0; var c62 = 0.0; var c63 = 0.0;
    var c70 = 0.0; var c71 = 0.0; var c72 = 0.0; var c73 = 0.0;

    var pa0 = load_a(m0, 0u, lr, lc);
    var pa1 = load_a(m0, 0u, lr + 64u, lc);
    var pb = load_b(n0, 0u, lr, lc);

    for (var k0 = 0u; k0 < p.k; k0 += BK) {
        As[lr * KS + lc] = pa0;
        As[(lr + 64u) * KS + lc] = pa1;
        Bs[lr * KS + lc] = pb;
        workgroupBarrier();

        let knext = k0 + BK;
        if (knext < p.k) {
            pa0 = load_a(m0, knext, lr, lc);
            pa1 = load_a(m0, knext, lr + 64u, lc);
            pb = load_b(n0, knext, lr, lc);
        }

        for (var kv = 0u; kv < KV; kv++) {
            let b0 = Bs[(tx +  0u) * KS + kv];
            let b1 = Bs[(tx + 16u) * KS + kv];
            let b2 = Bs[(tx + 32u) * KS + kv];
            let b3 = Bs[(tx + 48u) * KS + kv];

            let a0 = As[(ty +   0u) * KS + kv];
            let a1 = As[(ty +  16u) * KS + kv];
            let a2 = As[(ty +  32u) * KS + kv];
            let a3 = As[(ty +  48u) * KS + kv];
            let a4 = As[(ty +  64u) * KS + kv];
            let a5 = As[(ty +  80u) * KS + kv];
            let a6 = As[(ty +  96u) * KS + kv];
            let a7 = As[(ty + 112u) * KS + kv];

            c00 = fma(a0.x, b0.x, c00); c01 = fma(a0.x, b1.x, c01); c02 = fma(a0.x, b2.x, c02); c03 = fma(a0.x, b3.x, c03);
            c10 = fma(a1.x, b0.x, c10); c11 = fma(a1.x, b1.x, c11); c12 = fma(a1.x, b2.x, c12); c13 = fma(a1.x, b3.x, c13);
            c20 = fma(a2.x, b0.x, c20); c21 = fma(a2.x, b1.x, c21); c22 = fma(a2.x, b2.x, c22); c23 = fma(a2.x, b3.x, c23);
            c30 = fma(a3.x, b0.x, c30); c31 = fma(a3.x, b1.x, c31); c32 = fma(a3.x, b2.x, c32); c33 = fma(a3.x, b3.x, c33);
            c40 = fma(a4.x, b0.x, c40); c41 = fma(a4.x, b1.x, c41); c42 = fma(a4.x, b2.x, c42); c43 = fma(a4.x, b3.x, c43);
            c50 = fma(a5.x, b0.x, c50); c51 = fma(a5.x, b1.x, c51); c52 = fma(a5.x, b2.x, c52); c53 = fma(a5.x, b3.x, c53);
            c60 = fma(a6.x, b0.x, c60); c61 = fma(a6.x, b1.x, c61); c62 = fma(a6.x, b2.x, c62); c63 = fma(a6.x, b3.x, c63);
            c70 = fma(a7.x, b0.x, c70); c71 = fma(a7.x, b1.x, c71); c72 = fma(a7.x, b2.x, c72); c73 = fma(a7.x, b3.x, c73);

            c00 = fma(a0.y, b0.y, c00); c01 = fma(a0.y, b1.y, c01); c02 = fma(a0.y, b2.y, c02); c03 = fma(a0.y, b3.y, c03);
            c10 = fma(a1.y, b0.y, c10); c11 = fma(a1.y, b1.y, c11); c12 = fma(a1.y, b2.y, c12); c13 = fma(a1.y, b3.y, c13);
            c20 = fma(a2.y, b0.y, c20); c21 = fma(a2.y, b1.y, c21); c22 = fma(a2.y, b2.y, c22); c23 = fma(a2.y, b3.y, c23);
            c30 = fma(a3.y, b0.y, c30); c31 = fma(a3.y, b1.y, c31); c32 = fma(a3.y, b2.y, c32); c33 = fma(a3.y, b3.y, c33);
            c40 = fma(a4.y, b0.y, c40); c41 = fma(a4.y, b1.y, c41); c42 = fma(a4.y, b2.y, c42); c43 = fma(a4.y, b3.y, c43);
            c50 = fma(a5.y, b0.y, c50); c51 = fma(a5.y, b1.y, c51); c52 = fma(a5.y, b2.y, c52); c53 = fma(a5.y, b3.y, c53);
            c60 = fma(a6.y, b0.y, c60); c61 = fma(a6.y, b1.y, c61); c62 = fma(a6.y, b2.y, c62); c63 = fma(a6.y, b3.y, c63);
            c70 = fma(a7.y, b0.y, c70); c71 = fma(a7.y, b1.y, c71); c72 = fma(a7.y, b2.y, c72); c73 = fma(a7.y, b3.y, c73);

            c00 = fma(a0.z, b0.z, c00); c01 = fma(a0.z, b1.z, c01); c02 = fma(a0.z, b2.z, c02); c03 = fma(a0.z, b3.z, c03);
            c10 = fma(a1.z, b0.z, c10); c11 = fma(a1.z, b1.z, c11); c12 = fma(a1.z, b2.z, c12); c13 = fma(a1.z, b3.z, c13);
            c20 = fma(a2.z, b0.z, c20); c21 = fma(a2.z, b1.z, c21); c22 = fma(a2.z, b2.z, c22); c23 = fma(a2.z, b3.z, c23);
            c30 = fma(a3.z, b0.z, c30); c31 = fma(a3.z, b1.z, c31); c32 = fma(a3.z, b2.z, c32); c33 = fma(a3.z, b3.z, c33);
            c40 = fma(a4.z, b0.z, c40); c41 = fma(a4.z, b1.z, c41); c42 = fma(a4.z, b2.z, c42); c43 = fma(a4.z, b3.z, c43);
            c50 = fma(a5.z, b0.z, c50); c51 = fma(a5.z, b1.z, c51); c52 = fma(a5.z, b2.z, c52); c53 = fma(a5.z, b3.z, c53);
            c60 = fma(a6.z, b0.z, c60); c61 = fma(a6.z, b1.z, c61); c62 = fma(a6.z, b2.z, c62); c63 = fma(a6.z, b3.z, c63);
            c70 = fma(a7.z, b0.z, c70); c71 = fma(a7.z, b1.z, c71); c72 = fma(a7.z, b2.z, c72); c73 = fma(a7.z, b3.z, c73);

            c00 = fma(a0.w, b0.w, c00); c01 = fma(a0.w, b1.w, c01); c02 = fma(a0.w, b2.w, c02); c03 = fma(a0.w, b3.w, c03);
            c10 = fma(a1.w, b0.w, c10); c11 = fma(a1.w, b1.w, c11); c12 = fma(a1.w, b2.w, c12); c13 = fma(a1.w, b3.w, c13);
            c20 = fma(a2.w, b0.w, c20); c21 = fma(a2.w, b1.w, c21); c22 = fma(a2.w, b2.w, c22); c23 = fma(a2.w, b3.w, c23);
            c30 = fma(a3.w, b0.w, c30); c31 = fma(a3.w, b1.w, c31); c32 = fma(a3.w, b2.w, c32); c33 = fma(a3.w, b3.w, c33);
            c40 = fma(a4.w, b0.w, c40); c41 = fma(a4.w, b1.w, c41); c42 = fma(a4.w, b2.w, c42); c43 = fma(a4.w, b3.w, c43);
            c50 = fma(a5.w, b0.w, c50); c51 = fma(a5.w, b1.w, c51); c52 = fma(a5.w, b2.w, c52); c53 = fma(a5.w, b3.w, c53);
            c60 = fma(a6.w, b0.w, c60); c61 = fma(a6.w, b1.w, c61); c62 = fma(a6.w, b2.w, c62); c63 = fma(a6.w, b3.w, c63);
            c70 = fma(a7.w, b0.w, c70); c71 = fma(a7.w, b1.w, c71); c72 = fma(a7.w, b2.w, c72); c73 = fma(a7.w, b3.w, c73);
        }
        workgroupBarrier();
    }

    put(m0 + ty +   0u, n0 + tx +  0u, c00); put(m0 + ty +   0u, n0 + tx + 16u, c01); put(m0 + ty +   0u, n0 + tx + 32u, c02); put(m0 + ty +   0u, n0 + tx + 48u, c03);
    put(m0 + ty +  16u, n0 + tx +  0u, c10); put(m0 + ty +  16u, n0 + tx + 16u, c11); put(m0 + ty +  16u, n0 + tx + 32u, c12); put(m0 + ty +  16u, n0 + tx + 48u, c13);
    put(m0 + ty +  32u, n0 + tx +  0u, c20); put(m0 + ty +  32u, n0 + tx + 16u, c21); put(m0 + ty +  32u, n0 + tx + 32u, c22); put(m0 + ty +  32u, n0 + tx + 48u, c23);
    put(m0 + ty +  48u, n0 + tx +  0u, c30); put(m0 + ty +  48u, n0 + tx + 16u, c31); put(m0 + ty +  48u, n0 + tx + 32u, c32); put(m0 + ty +  48u, n0 + tx + 48u, c33);
    put(m0 + ty +  64u, n0 + tx +  0u, c40); put(m0 + ty +  64u, n0 + tx + 16u, c41); put(m0 + ty +  64u, n0 + tx + 32u, c42); put(m0 + ty +  64u, n0 + tx + 48u, c43);
    put(m0 + ty +  80u, n0 + tx +  0u, c50); put(m0 + ty +  80u, n0 + tx + 16u, c51); put(m0 + ty +  80u, n0 + tx + 32u, c52); put(m0 + ty +  80u, n0 + tx + 48u, c53);
    put(m0 + ty +  96u, n0 + tx +  0u, c60); put(m0 + ty +  96u, n0 + tx + 16u, c61); put(m0 + ty +  96u, n0 + tx + 32u, c62); put(m0 + ty +  96u, n0 + tx + 48u, c63);
    put(m0 + ty + 112u, n0 + tx +  0u, c70); put(m0 + ty + 112u, n0 + tx + 16u, c71); put(m0 + ty + 112u, n0 + tx + 32u, c72); put(m0 + ty + 112u, n0 + tx + 48u, c73);
}
