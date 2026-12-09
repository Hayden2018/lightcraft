// Layout conversion and channel concatenation helpers for Big-LaMa (`inpaint.rs`).

struct P {
    hw: u32,
    c0: u32,
    c1: u32,
    zero: u32,
}

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src0: array<f32>;
@group(0) @binding(2) var<storage, read> src1: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

// [4, H, W] CHW -> [H, W, 4] NHWC.
@compute @workgroup_size(256)
fn chw4_to_nhwc4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.hw) {
        return;
    }
    let one = 1u + p.zero;
    let o = i * 4u;
    dst[o] = src0[i];
    dst[o + one] = src0[p.hw + i];
    dst[o + 2u * one] = src0[2u * p.hw + i];
    dst[o + 3u * one] = src0[3u * p.hw + i];
}

// [H, W, 4] NHWC (channel 3 is padding) -> [3, H, W] CHW.
@compute @workgroup_size(256)
fn nhwc4_to_chw3(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.hw) {
        return;
    }
    let o = i * 4u;
    dst[i] = src0[o];
    dst[p.hw + i] = src0[o + 1u];
    dst[2u * p.hw + i] = src0[o + 2u];
}

// Concatenate [H, W, c0] + [H, W, c1] -> [H, W, c0 + c1] NHWC.
@compute @workgroup_size(256)
fn concat_nhwc(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = p.hw * (p.c0 + p.c1);
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let c_all = p.c0 + p.c1;
    let pix = idx / c_all;
    let c = idx % c_all;
    if (c < p.c0) {
        dst[idx] = src0[pix * p.c0 + c];
    } else {
        dst[idx] = src1[pix * p.c1 + (c - p.c0)];
    }
}
