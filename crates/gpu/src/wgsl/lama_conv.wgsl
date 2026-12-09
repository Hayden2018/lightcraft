// Tiled NHWC implicit-GEMM Conv2d for Big-LaMa (`inpaint.rs`), adapted from `nn_conv.wgsl`.
//
// Features:
// - Arbitrary k (1, 3, 7), stride (1, 2), pad (0, 1, 3), reflection or zero padding.
// - Two concatenated input tensors `src0` (c0 channels) + `src1` (c1 channels), fusing `convl2l + convg2l`.
// - Optional `pre_add` (before activation, e.g. `convl2g + convg2g`), activation (0=none, 1=ReLU, 2=Sigmoid),
//   and optional `post_add` (after activation, e.g. FFCResnetBlock residual skip).
// - DX12 FXC safe: scalar `As`, no dynamic `vec4` LHS indexing, `1u + p.zero` output store stepping.

struct P {
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    c0: u32,
    c1: u32,
    n: u32,
    npad: u32,
    k: u32,
    stride: u32,
    pad: u32,
    reflect_pad: u32,
    act: u32,
    has_pre_add: u32,
    has_post_add: u32,
    // Always 0: defeats FXC 16-byte store merging on older NVIDIA DX12 drivers (see `nn_conv.wgsl`).
    zero: u32,
}

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src0: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> src1: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> wgt: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> pre_add: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> post_add: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> dst: array<f32>;

const BM: u32 = {{BM}}u;
const BN: u32 = {{BN}}u;
const BK: u32 = {{BK}}u;
const TX: u32 = BN / 4u;
const A_ITEMS: u32 = BM * (BK / 4u);
const B_ITEMS: u32 = BK * (BN / 4u);

var<workgroup> As: array<f32, BK * BM>;
var<workgroup> Bs: array<vec4<f32>, {{B_VECS}}>;

fn reflect_coord(i: i32, limit: i32) -> i32 {
    var idx = i;
    if (idx < 0) {
        idx = -idx;
    }
    if (idx >= limit) {
        idx = 2 * limit - 2 - idx;
    }
    return clamp(idx, 0, limit - 1);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let m0 = wg.x * BM;
    let n0 = wg.y * BN;
    let tx = tid % TX;
    let ty = tid / TX;
    let out_hw = p.out_h * p.out_w;
    let cin = p.c0 + p.c1;
    let taps = p.k * p.k;
    let chunks = cin / BK;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    for (var tap = 0u; tap < taps; tap++) {
        let ky = i32(tap / p.k);
        let kx = i32(tap % p.k);
        for (var chunk = 0u; chunk < chunks; chunk++) {
            let ci0 = chunk * BK;
            for (var item = tid; item < A_ITEMS; item += 256u) {
                let ml = item / (BK / 4u);
                let q = item % (BK / 4u);
                let m = m0 + ml;
                var v = vec4<f32>(0.0);
                if (m < out_hw) {
                    let oy = i32(m / p.out_w);
                    let ox = i32(m % p.out_w);
                    var iy = oy * i32(p.stride) + ky - i32(p.pad);
                    var ix = ox * i32(p.stride) + kx - i32(p.pad);
                    var inside = true;
                    if (p.reflect_pad != 0u) {
                        iy = reflect_coord(iy, i32(p.in_h));
                        ix = reflect_coord(ix, i32(p.in_w));
                    } else if (iy < 0 || iy >= i32(p.in_h) || ix < 0 || ix >= i32(p.in_w)) {
                        inside = false;
                    }
                    if (inside) {
                        let pix = u32(iy) * p.in_w + u32(ix);
                        let ci = ci0 + q * 4u;
                        if (ci < p.c0) {
                            v = src0[pix * (p.c0 / 4u) + ci / 4u];
                        } else {
                            v = src1[pix * (p.c1 / 4u) + (ci - p.c0) / 4u];
                        }
                    }
                }
                let base = q * 4u * BM + ml;
                As[base] = v.x;
                As[base + BM] = v.y;
                As[base + 2u * BM] = v.z;
                As[base + 3u * BM] = v.w;
            }
            for (var item = tid; item < B_ITEMS; item += 256u) {
                let r = item / (BN / 4u);
                let c4 = item % (BN / 4u);
                let krow = tap * cin + ci0 + r;
                Bs[item] = wgt[krow * (p.npad / 4u) + n0 / 4u + c4];
            }
            workgroupBarrier();
            for (var kk = 0u; kk < BK; kk++) {
                let ai = kk * BM + ty * 4u;
                let a = vec4<f32>(As[ai], As[ai + 1u], As[ai + 2u], As[ai + 3u]);
                let b = Bs[kk * TX + tx];
                acc0 += a.x * b;
                acc1 += a.y * b;
                acc2 += a.z * b;
                acc3 += a.w * b;
            }
            workgroupBarrier();
        }
    }

    let n = n0 + tx * 4u;
    if (n >= p.n) {
        return;
    }
    let bv = bias[n / 4u];
    let n4 = p.n / 4u;
    let one = 1u + p.zero;
    for (var i = 0u; i < 4u; i++) {
        let m = m0 + ty * 4u + i;
        if (m >= out_hw) {
            continue;
        }
        var v = bv;
        if (i == 0u) { v += acc0; } else if (i == 1u) { v += acc1; } else if (i == 2u) { v += acc2; } else { v += acc3; }
        if (p.has_pre_add != 0u) {
            v += pre_add[m * n4 + n / 4u];
        }
        if (p.act == 1u) {
            v = max(v, vec4<f32>(0.0));
        } else if (p.act == 2u) {
            v = vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-v));
        }
        if (p.has_post_add != 0u) {
            v += post_add[m * n4 + n / 4u];
        }
        let o = m * p.n + n;
        dst[o] = v.x;
        dst[o + one] = v.y;
        dst[o + 2u * one] = v.z;
        dst[o + 3u * one] = v.w;
    }
}
