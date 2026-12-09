// Radix-2 Cooley-Tukey 2D RFFT / IRFFT (`norm="ortho"`) for Big-LaMa `FourierUnit`.
//
// Operates on power-of-two bottleneck spatial dimensions `h, w in {8, 16, 32, 64, 128}` in NHWC layout:
// - Spatial tensor:   [h, w, ch]
// - Frequency tensor: [h, w_half, 2 * ch] with interleaved channels (2*c = Re, 2*c+1 = Im),
//   ready for direct 1x1 NHWC convolution in `lama_conv.wgsl`.
// - Fixed 7-stage loop (log2(128)) with uniform top-level `workgroupBarrier()` so DX12 FXC
//   statically proves uniform synchronization (no X3663).

struct P {
    h: u32,
    w: u32,
    w_half: u32,
    ch: u32,
    log2_h: u32,
    log2_w: u32,
    scale: f32,
    zero: u32,
}

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> skip: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

const TAU: f32 = 6.283185307179586;

var<workgroup> sm_re: array<f32, 128>;
var<workgroup> sm_im: array<f32, 128>;

fn bitrev(x: u32, bits: u32) -> u32 {
    var v = x;
    var r = 0u;
    for (var i = 0u; i < 7u; i++) {
        if (i < bits) {
            r = (r << 1u) | (v & 1u);
            v = v >> 1u;
        }
    }
    return r;
}

fn butterfly_stage(tid: u32, stage: u32, pairs: u32, sign: f32) {
    if (tid < pairs) {
        let half = 1u << stage;
        let len = half << 1u;
        let block = tid / half;
        let j = tid % half;
        let i0 = block * len + j;
        let i1 = i0 + half;
        let angle = sign * TAU * f32(j) / f32(len);
        let wr = cos(angle);
        let wi = sin(angle);
        let ur = sm_re[i0];
        let ui = sm_im[i0];
        let vr = sm_re[i1];
        let vi = sm_im[i1];
        let tr = vr * wr - vi * wi;
        let ti = vr * wi + vi * wr;
        sm_re[i0] = ur + tr;
        sm_im[i0] = ui + ti;
        sm_re[i1] = ur - tr;
        sm_im[i1] = ui - ti;
    }
}

// Forward pass 1: real rows [h, w, ch] -> half-spectrum [h, w_half, 2*ch].
// Dispatch: (h, ch, 1).
@compute @workgroup_size(128)
fn rfft_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let y = wg.x;
    let c = wg.y;
    if (tid < p.w) {
        let b = bitrev(tid, p.log2_w);
        sm_re[b] = src[(y * p.w + tid) * p.ch + c];
        sm_im[b] = 0.0;
    }
    workgroupBarrier();
    let pairs = p.w >> 1u;
    for (var stage = 0u; stage < 7u; stage++) {
        if (stage < p.log2_w) {
            butterfly_stage(tid, stage, pairs, -1.0);
        }
        workgroupBarrier();
    }
    if (tid < p.w_half) {
        let one = 1u + p.zero;
        let o = (y * p.w_half + tid) * (2u * p.ch) + 2u * c;
        dst[o] = sm_re[tid];
        dst[o + one] = sm_im[tid];
    }
}

// Forward pass 2: complex columns [h, w_half, 2*ch] -> scaled ortho [h, w_half, 2*ch].
// Dispatch: (w_half, ch, 1).
@compute @workgroup_size(128)
fn rfft_cols(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let x = wg.x;
    let c = wg.y;
    let c2 = 2u * p.ch;
    if (tid < p.h) {
        let b = bitrev(tid, p.log2_h);
        let idx = (tid * p.w_half + x) * c2 + 2u * c;
        sm_re[b] = src[idx];
        sm_im[b] = src[idx + 1u];
    }
    workgroupBarrier();
    let pairs = p.h >> 1u;
    for (var stage = 0u; stage < 7u; stage++) {
        if (stage < p.log2_h) {
            butterfly_stage(tid, stage, pairs, -1.0);
        }
        workgroupBarrier();
    }
    if (tid < p.h) {
        let one = 1u + p.zero;
        let o = (tid * p.w_half + x) * c2 + 2u * c;
        dst[o] = sm_re[tid] * p.scale;
        dst[o + one] = sm_im[tid] * p.scale;
    }
}

// Inverse pass 1: complex columns [h, w_half, 2*ch] -> [h, w_half, 2*ch].
// Dispatch: (w_half, ch, 1).
@compute @workgroup_size(128)
fn irfft_cols(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let x = wg.x;
    let c = wg.y;
    let c2 = 2u * p.ch;
    if (tid < p.h) {
        let b = bitrev(tid, p.log2_h);
        let idx = (tid * p.w_half + x) * c2 + 2u * c;
        sm_re[b] = src[idx];
        sm_im[b] = src[idx + 1u];
    }
    workgroupBarrier();
    let pairs = p.h >> 1u;
    for (var stage = 0u; stage < 7u; stage++) {
        if (stage < p.log2_h) {
            butterfly_stage(tid, stage, pairs, 1.0);
        }
        workgroupBarrier();
    }
    if (tid < p.h) {
        let one = 1u + p.zero;
        let o = (tid * p.w_half + x) * c2 + 2u * c;
        dst[o] = sm_re[tid];
        dst[o + one] = sm_im[tid];
    }
}

// Inverse pass 2: Hermitian-symmetric rows [h, w_half, 2*ch] -> real [h, w, ch] * scale + skip.
// Dispatch: (h, ch, 1).
@compute @workgroup_size(128)
fn irfft_rows_add(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let y = wg.x;
    let c = wg.y;
    let c2 = 2u * p.ch;
    let half_w = p.w >> 1u;
    if (tid < p.w) {
        let b = bitrev(tid, p.log2_w);
        var re = 0.0;
        var im = 0.0;
        if (tid == 0u || tid == half_w) {
            let idx = (y * p.w_half + tid) * c2 + 2u * c;
            re = src[idx];
            im = 0.0;
        } else if (tid < half_w) {
            let idx = (y * p.w_half + tid) * c2 + 2u * c;
            re = src[idx];
            im = src[idx + 1u];
        } else {
            let k = p.w - tid;
            let idx = (y * p.w_half + k) * c2 + 2u * c;
            re = src[idx];
            im = -src[idx + 1u];
        }
        sm_re[b] = re;
        sm_im[b] = im;
    }
    workgroupBarrier();
    let pairs = p.w >> 1u;
    for (var stage = 0u; stage < 7u; stage++) {
        if (stage < p.log2_w) {
            butterfly_stage(tid, stage, pairs, 1.0);
        }
        workgroupBarrier();
    }
    if (tid < p.w) {
        let o = (y * p.w + tid) * p.ch + c;
        dst[o] = sm_re[tid] * p.scale + skip[o];
    }
}
