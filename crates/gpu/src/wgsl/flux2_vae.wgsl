// FLUX.2-klein AutoencoderKLFlux2 kernels (NHWC layout):
//   - vae_conv2d: tiled 64x64x16 implicit-im2col GEMM (k=1 or k=3, stride=1 pad=1 or stride=2 asym pad (0,1,0,1))
//   - group_norm_silu: exact two-pass GroupNorm + affine + optional SiLU
//   - upsample_nearest2x: 2x nearest-neighbor upsampling
//   - chw3_to_nhwc4 / nhwc3_to_chw3_post: RGB layout conversion
//   - patchify_bn_norm / unpatchify_bn_denorm: 2x2 latent patchify + BN normalization

struct ConvP {
    in_h: u32,
    in_w: u32,
    in_c: u32,    // padded to multiple of 4
    out_h: u32,
    out_w: u32,
    out_c: u32,
    k: u32,
    stride: u32,
    pad: u32,
    residual: u32,
    zero: u32,
    pad0: u32,
}

@group(0) @binding(0) var<uniform> cp: ConvP;
@group(0) @binding(1) var<storage, read> c_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> c_w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> c_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> c_out: array<f32>;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;
const KV: u32 = 4u;
const KS: u32 = 5u;

var<workgroup> cAs: array<vec4<f32>, BM * KS>;
var<workgroup> cBs: array<vec4<f32>, BN * KS>;

fn conv_load_a(m0: u32, k0: u32, row: u32, col: u32) -> vec4<f32> {
    let m = m0 + row;
    let total_m = cp.out_h * cp.out_w;
    let k_total = cp.k * cp.k * cp.in_c;
    let k_idx = k0 + col * 4u;
    if (m >= total_m || k_idx >= k_total) {
        return vec4<f32>(0.0);
    }
    let oy = m / cp.out_w;
    let ox = m % cp.out_w;
    let tap = k_idx / cp.in_c;
    let ic4 = (k_idx % cp.in_c) / 4u;
    let ky = tap / cp.k;
    let kx = tap % cp.k;
    let iy = i32(oy * cp.stride + ky) - i32(cp.pad);
    let ix = i32(ox * cp.stride + kx) - i32(cp.pad);
    if (iy < 0 || iy >= i32(cp.in_h) || ix < 0 || ix >= i32(cp.in_w)) {
        return vec4<f32>(0.0);
    }
    let in_c4 = cp.in_c / 4u;
    return c_in[(u32(iy) * cp.in_w + u32(ix)) * in_c4 + ic4];
}

fn conv_load_b(n0: u32, k0: u32, row: u32, col: u32) -> vec4<f32> {
    let n = n0 + row;
    let k4 = (cp.k * cp.k * cp.in_c) / 4u;
    let kq = k0 / 4u + col;
    if (n < cp.out_c && kq < k4) {
        return c_w[n * k4 + kq];
    }
    return vec4<f32>(0.0);
}

fn conv_put(m: u32, n: u32, acc: f32) {
    let total_m = cp.out_h * cp.out_w;
    if (m >= total_m || n >= cp.out_c) {
        return;
    }
    var v = acc + c_b[n];
    let o = m * cp.out_c + n + cp.zero;
    if (cp.residual != 0u) {
        v += c_out[o];
    }
    c_out[o] = v;
}

@compute @workgroup_size(256)
fn vae_conv2d(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let n0 = wg.x * BN;
    let m0 = wg.y * BM;
    let tx = tid % 16u;
    let ty = tid / 16u;
    let lr = tid / KV;
    let lc = tid % KV;
    let k_total = cp.k * cp.k * cp.in_c;

    var c00 = 0.0; var c01 = 0.0; var c02 = 0.0; var c03 = 0.0;
    var c10 = 0.0; var c11 = 0.0; var c12 = 0.0; var c13 = 0.0;
    var c20 = 0.0; var c21 = 0.0; var c22 = 0.0; var c23 = 0.0;
    var c30 = 0.0; var c31 = 0.0; var c32 = 0.0; var c33 = 0.0;

    for (var k0 = 0u; k0 < k_total; k0 += BK) {
        cAs[lr * KS + lc] = conv_load_a(m0, k0, lr, lc);
        cBs[lr * KS + lc] = conv_load_b(n0, k0, lr, lc);
        workgroupBarrier();

        for (var kv = 0u; kv < KV; kv++) {
            let a0 = cAs[(ty +  0u) * KS + kv];
            let a1 = cAs[(ty + 16u) * KS + kv];
            let a2 = cAs[(ty + 32u) * KS + kv];
            let a3 = cAs[(ty + 48u) * KS + kv];

            let b0 = cBs[(tx +  0u) * KS + kv];
            let b1 = cBs[(tx + 16u) * KS + kv];
            let b2 = cBs[(tx + 32u) * KS + kv];
            let b3 = cBs[(tx + 48u) * KS + kv];

            c00 += dot(a0, b0); c01 += dot(a0, b1); c02 += dot(a0, b2); c03 += dot(a0, b3);
            c10 += dot(a1, b0); c11 += dot(a1, b1); c12 += dot(a1, b2); c13 += dot(a1, b3);
            c20 += dot(a2, b0); c21 += dot(a2, b1); c22 += dot(a2, b2); c23 += dot(a2, b3);
            c30 += dot(a3, b0); c31 += dot(a3, b1); c32 += dot(a3, b2); c33 += dot(a3, b3);
        }
        workgroupBarrier();
    }

    conv_put(m0 + ty +  0u, n0 + tx +  0u, c00);
    conv_put(m0 + ty +  0u, n0 + tx + 16u, c01);
    conv_put(m0 + ty +  0u, n0 + tx + 32u, c02);
    conv_put(m0 + ty +  0u, n0 + tx + 48u, c03);
    conv_put(m0 + ty + 16u, n0 + tx +  0u, c10);
    conv_put(m0 + ty + 16u, n0 + tx + 16u, c11);
    conv_put(m0 + ty + 16u, n0 + tx + 32u, c12);
    conv_put(m0 + ty + 16u, n0 + tx + 48u, c13);
    conv_put(m0 + ty + 32u, n0 + tx +  0u, c20);
    conv_put(m0 + ty + 32u, n0 + tx + 16u, c21);
    conv_put(m0 + ty + 32u, n0 + tx + 32u, c22);
    conv_put(m0 + ty + 32u, n0 + tx + 48u, c23);
    conv_put(m0 + ty + 48u, n0 + tx +  0u, c30);
    conv_put(m0 + ty + 48u, n0 + tx + 16u, c31);
    conv_put(m0 + ty + 48u, n0 + tx + 32u, c32);
    conv_put(m0 + ty + 48u, n0 + tx + 48u, c33);
}
