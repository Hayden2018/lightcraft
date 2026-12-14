// FLUX.2-klein Transformer elementwise, normalization, RoPE, SwiGLU, and 2D copy kernels.

struct P {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
    f: u32,
    eps: f32,
    zero: u32,
}

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src0: array<f32>;
@group(0) @binding(2) var<storage, read> src1: array<f32>;
@group(0) @binding(3) var<storage, read> src2: array<f32>;
@group(0) @binding(4) var<storage, read> src3: array<f32>;
@group(0) @binding(5) var<storage, read_write> dst0: array<f32>;
@group(0) @binding(6) var<storage, read_write> dst1: array<f32>;
@group(0) @binding(7) var<storage, read_write> dst2: array<f32>;

var<workgroup> sh_a: array<f32, 256>;
var<workgroup> sh_b: array<f32, 256>;

// LayerNorm(src0[src_row_off + row, :]) * (1 + scale) + shift -> dst0[row, :]
// a = rows, b = cols, c = src_row_off, src1 = shift [cols], src2 = scale [cols]
@compute @workgroup_size(256)
fn layernorm_mod(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let row = wg.x;
    if (row >= p.a) {
        return;
    }
    let cols = p.b;
    let sbase = (p.c + row) * cols;
    let dbase = row * cols;

    var sum = 0.0;
    for (var col = lid; col < cols; col += 256u) {
        sum += src0[sbase + col];
    }
    sh_a[lid] = sum;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            sh_a[lid] += sh_a[lid + stride];
        }
        workgroupBarrier();
    }
    let mean = sh_a[0] / f32(cols);
    workgroupBarrier();

    var sq = 0.0;
    for (var col = lid; col < cols; col += 256u) {
        let diff = src0[sbase + col] - mean;
        sq += diff * diff;
    }
    sh_b[lid] = sq;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            sh_b[lid] += sh_b[lid + stride];
        }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(sh_b[0] / f32(cols) + p.eps);
    workgroupBarrier();

    for (var col = lid; col < cols; col += 256u) {
        let normed = (src0[sbase + col] - mean) * inv_std;
        dst0[dbase + col + p.zero] = normed * (1.0 + src2[col]) + src1[col];
    }
}

// Split QKV [rows, 3*H], apply per-head Q/K RMSNorm + 4-axis interleaved RoPE, and write directly into
// head-major dst0=Q, dst1=K, dst2=V of shape [num_heads, total_seq, head_dim] at token offset `d`.
// a = rows, b = num_heads, c = head_dim (<= 128), d = dst_row_off, e = total_seq
// src0 = qkv [rows, 3*H], src1 = q_norm [head_dim], src2 = k_norm [head_dim],
// src3 = packed rope [total_seq, 2, head_dim] (cos then sin per token).
@compute @workgroup_size(128)
fn qkv_norm_rope_pack(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let row = wg.x;
    let head = wg.y;
    let hd = p.c;
    let hidden = p.b * hd;
    let dst_row = p.d + row;
    let qkv_base = row * (3u * hidden);
    let h_off = head * hd;
    let hm_base = (head * p.e + dst_row) * hd;

    var qv = 0.0;
    var kv_val = 0.0;
    if (lid < hd) {
        qv = src0[qkv_base + h_off + lid];
        kv_val = src0[qkv_base + hidden + h_off + lid];
        let vv = src0[qkv_base + 2u * hidden + h_off + lid];
        dst2[hm_base + lid + p.zero] = vv;
    }
    sh_a[lid] = qv * qv;
    sh_b[lid] = kv_val * kv_val;
    workgroupBarrier();

    for (var stride = 64u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            sh_a[lid] += sh_a[lid + stride];
            sh_b[lid] += sh_b[lid + stride];
        }
        workgroupBarrier();
    }
    let inv_q = inverseSqrt(sh_a[0] / f32(hd) + p.eps);
    let inv_k = inverseSqrt(sh_b[0] / f32(hd) + p.eps);
    workgroupBarrier();

    var qn = 0.0;
    var kn = 0.0;
    if (lid < hd) {
        qn = qv * inv_q * src1[lid];
        kn = kv_val * inv_k * src2[lid];
    }
    sh_a[lid] = qn;
    sh_b[lid] = kn;
    workgroupBarrier();

    if (lid < hd) {
        let partner = lid ^ 1u;
        let is_even = (lid & 1u) == 0u;
        let q_rot = select(sh_a[partner], -sh_a[partner], is_even);
        let k_rot = select(sh_b[partner], -sh_b[partner], is_even);
        let rbase = dst_row * (2u * hd);
        let rc = src3[rbase + lid];
        let rs = src3[rbase + hd + lid];
        let oidx = hm_base + lid + p.zero;
        dst0[oidx] = qn * rc + q_rot * rs;
        dst1[oidx] = kn * rc + k_rot * rs;
    }
}

// SwiGLU: dst0[r, dst_col_off + c] = silu(src0[r, c]) * src0[r, half + c]
// Dispatch: (ceil(half / 256), rows, 1). a = rows, b = half, c = dst_stride, d = dst_col_off
@compute @workgroup_size(256)
fn swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let r = gid.y;
    if (r >= p.a || c >= p.b) {
        return;
    }
    let sbase = r * (2u * p.b);
    let g = src0[sbase + c];
    let u = src0[sbase + p.b + c];
    let silu_g = g / (1.0 + exp(-g));
    dst0[r * p.c + p.d + c + p.zero] = silu_g * u;
}

// 2D strided copy: dst0[r * dst_stride + dst_col_off + c] = src0[r * src_stride + src_col_off + c]
// Dispatch: (ceil(cols / 256), rows, 1). a = rows, b = cols, c = src_stride, d = src_col_off, e = dst_stride, f = dst_col_off
@compute @workgroup_size(256)
fn copy_2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let r = gid.y;
    if (r >= p.a || c >= p.b) {
        return;
    }
    dst0[r * p.e + p.f + c + p.zero] = src0[r * p.c + p.d + c];
}
