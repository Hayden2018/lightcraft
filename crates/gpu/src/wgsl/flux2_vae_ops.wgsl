// FLUX.2-klein AutoencoderKLFlux2 scalar/NHWC elementwise kernels:
//   - group_norm_silu
//   - upsample_nearest2x
//   - chw3_to_nhwc4
//   - nhwc3_to_chw3_post
//   - patchify_bn_norm
//   - unpatchify_bn_denorm

struct P {
    h: u32,
    w: u32,
    c: u32,
    groups: u32,
    flag: u32,
    zero: u32,
    eps: f32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src0: array<f32>;
@group(0) @binding(2) var<storage, read> src1: array<f32>;
@group(0) @binding(3) var<storage, read> src2: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

var<workgroup> sh_gn: array<f32, 256>;

// Two-pass GroupNorm over NHWC [h, w, c] + affine (src1=weight, src2=bias) + optional SiLU (flag != 0).
// Dispatch: (groups, 1, 1) with @workgroup_size(256).
@compute @workgroup_size(256)
fn group_norm_silu(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let g = wg.x;
    if (g >= p.groups) {
        return;
    }
    let hw = p.h * p.w;
    let cpg = p.c / p.groups;
    let c0 = g * cpg;
    let total = hw * cpg;

    var sum = 0.0;
    for (var idx = lid; idx < total; idx += 256u) {
        let px = idx / cpg;
        let ch = c0 + idx % cpg;
        sum += src0[px * p.c + ch];
    }
    sh_gn[lid] = sum;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            sh_gn[lid] += sh_gn[lid + stride];
        }
        workgroupBarrier();
    }
    let mean = sh_gn[0] / f32(total);
    workgroupBarrier();

    var sq = 0.0;
    for (var idx = lid; idx < total; idx += 256u) {
        let px = idx / cpg;
        let ch = c0 + idx % cpg;
        let diff = src0[px * p.c + ch] - mean;
        sq += diff * diff;
    }
    sh_gn[lid] = sq;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            sh_gn[lid] += sh_gn[lid + stride];
        }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(sh_gn[0] / f32(total) + p.eps);
    workgroupBarrier();

    for (var idx = lid; idx < total; idx += 256u) {
        let px = idx / cpg;
        let ch = c0 + idx % cpg;
        let o = px * p.c + ch;
        var v = (src0[o] - mean) * inv_std * src1[ch] + src2[ch];
        if (p.flag != 0u) {
            v = v / (1.0 + exp(-v));
        }
        dst[o + p.zero] = v;
    }
}

// 2x nearest-neighbor upsample of NHWC [h, w, c] -> [2*h, 2*w, c].
// Dispatch: (ceil(2*w*c / 256), 2*h, 1).
@compute @workgroup_size(256)
fn upsample_nearest2x(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let oy = gid.y;
    let out_h = p.h * 2u;
    let out_w = p.w * 2u;
    let row_elems = out_w * p.c;
    if (oy >= out_h || col >= row_elems) {
        return;
    }
    let ox = col / p.c;
    let ch = col % p.c;
    let iy = oy / 2u;
    let ix = ox / 2u;
    dst[oy * row_elems + col + p.zero] = src0[(iy * p.w + ix) * p.c + ch];
}

// CHW [3, h, w] -> NHWC [h, w, 4] (channel 3 zero-padded).
@compute @workgroup_size(256)
fn chw3_to_nhwc4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let hw = p.h * p.w;
    if (px >= hw) {
        return;
    }
    let base = px * 4u + p.zero;
    let step = 1u + p.zero;
    dst[base] = src0[px];
    dst[base + step] = src0[hw + px];
    dst[base + 2u * step] = src0[2u * hw + px];
    dst[base + 3u * step] = 0.0;
}

// NHWC [h, w, 3] -> CHW [3, h, w] with clamp(v * 0.5 + 0.5, 0.0, 1.0).
@compute @workgroup_size(256)
fn nhwc3_to_chw3_post(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let hw = p.h * p.w;
    if (px >= hw) {
        return;
    }
    let s = px * 3u;
    dst[px + p.zero] = clamp(src0[s] * 0.5 + 0.5, 0.0, 1.0);
    dst[hw + px + p.zero] = clamp(src0[s + 1u] * 0.5 + 0.5, 0.0, 1.0);
    dst[2u * hw + px + p.zero] = clamp(src0[s + 2u] * 0.5 + 0.5, 0.0, 1.0);
}

// Patchify 2x2 + BN normalize:
// src0 = quant_conv output NHWC [2*lh, 2*lw, 2*lch] (read first lch channels = posterior mean),
// src1 = bn_mean [4*lch], src2 = bn_std [4*lch],
// dst  = [lh * lw, 4 * lch].
// p.h = lh, p.w = lw, p.c = lch.
@compute @workgroup_size(256)
fn patchify_bn_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let pch = p.c * 4u;
    let n_lat = p.h * p.w;
    let total = n_lat * pch;
    if (idx >= total) {
        return;
    }
    let tok = idx / pch;
    let pc = idx % pch;
    let ly = tok / p.w;
    let lx = tok % p.w;
    let ch = pc / 4u;
    let sub = pc % 4u;
    let dy = sub / 2u;
    let dx = sub % 2u;
    let mw = p.w * 2u;
    let src_c = p.c * 2u;
    let sy = ly * 2u + dy;
    let sx = lx * 2u + dx;
    let v = src0[(sy * mw + sx) * src_c + ch];
    dst[idx + p.zero] = (v - src1[pc]) / src2[pc];
}

// BN denormalize + unpatchify 2x2:
// src0 = latents [lh * lw, 4 * lch], src1 = bn_mean [4*lch], src2 = bn_std [4*lch],
// dst  = NHWC [2*lh, 2*lw, lch].
// p.h = lh, p.w = lw, p.c = lch.
@compute @workgroup_size(256)
fn unpatchify_bn_denorm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let mh = p.h * 2u;
    let mw = p.w * 2u;
    let total = mh * mw * p.c;
    if (idx >= total) {
        return;
    }
    let ch = idx % p.c;
    let px = idx / p.c;
    let sy = px / mw;
    let sx = px % mw;
    let ly = sy / 2u;
    let dy = sy % 2u;
    let lx = sx / 2u;
    let dx = sx % 2u;
    let pch = p.c * 4u;
    let pc = ch * 4u + dy * 2u + dx;
    let v = src0[(ly * p.w + lx) * pch + pc] * src2[pc] + src1[pc];
    dst[idx + p.zero] = v;
}
