// Tiled NHWC ConvTranspose2d(k=3, stride=2, pad=1, output_padding=1) + bias + ReLU for Big-LaMa.
//
// Dispatches 4 output parity phases in `wg.z` (`py = wg.z / 2`, `px = wg.z % 2`):
//   phase 0 (py=0, px=0): 1 tap  (ky=1, kx=1) at (iy, ix)
//   phase 1 (py=0, px=1): 2 taps (ky=1, kx=2) at (iy, ix) + (ky=1, kx=0) at (iy, ix+1)
//   phase 2 (py=1, px=0): 2 taps (ky=2, kx=1) at (iy, ix) + (ky=0, kx=1) at (iy+1, ix)
//   phase 3 (py=1, px=1): 4 taps (2,2)@(0,0), (2,0)@(0,1), (0,2)@(1,0), (0,0)@(1,1)
// Every thread in a workgroup shares the same phase (zero divergence, no scatter races).
// Weights are arranged as `wgt[(ky * 3 + kx) * cin + ci][co]` (padded to `npad`).

struct P {
    in_h: u32,
    in_w: u32,
    cin: u32,
    cout: u32,
    npad: u32,
    act: u32,
    zero: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wgt: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

const BM: u32 = {{BM}}u;
const BN: u32 = {{BN}}u;
const BK: u32 = {{BK}}u;
const TX: u32 = BN / 4u;
const A_ITEMS: u32 = BM * (BK / 4u);
const B_ITEMS: u32 = BK * (BN / 4u);

var<workgroup> As: array<f32, BK * BM>;
var<workgroup> Bs: array<vec4<f32>, {{B_VECS}}>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let m0 = wg.x * BM;
    let n0 = wg.y * BN;
    let phase = wg.z;
    let py = phase / 2u;
    let px = phase % 2u;
    let tx = tid % TX;
    let ty = tid / TX;
    let in_hw = p.in_h * p.in_w;
    let chunks = p.cin / BK;
    let y_steps = 1u + py;
    let x_steps = 1u + px;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    for (var dy = 0u; dy < y_steps; dy++) {
        let ky = select(1u, 2u - 2u * dy, py != 0u);
        for (var dx = 0u; dx < x_steps; dx++) {
            let kx = select(1u, 2u - 2u * dx, px != 0u);
            let tap = ky * 3u + kx;
            for (var chunk = 0u; chunk < chunks; chunk++) {
                let ci0 = chunk * BK;
                for (var item = tid; item < A_ITEMS; item += 256u) {
                    let ml = item / (BK / 4u);
                    let q = item % (BK / 4u);
                    let m = m0 + ml;
                    var v = vec4<f32>(0.0);
                    if (m < in_hw) {
                        let iy = m / p.in_w + dy;
                        let ix = m % p.in_w + dx;
                        if (iy < p.in_h && ix < p.in_w) {
                            let pix = iy * p.in_w + ix;
                            v = src[pix * (p.cin / 4u) + (ci0 / 4u + q)];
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
                    let krow = tap * p.cin + ci0 + r;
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
    }

    let n = n0 + tx * 4u;
    if (n >= p.cout) {
        return;
    }
    let bv = bias[n / 4u];
    let out_w = p.in_w * 2u;
    let one = 1u + p.zero;
    for (var i = 0u; i < 4u; i++) {
        let m = m0 + ty * 4u + i;
        if (m >= in_hw) {
            continue;
        }
        var v = bv;
        if (i == 0u) { v += acc0; } else if (i == 1u) { v += acc1; } else if (i == 2u) { v += acc2; } else { v += acc3; }
        if (p.act == 1u) {
            v = max(v, vec4<f32>(0.0));
        }
        let iy = m / p.in_w;
        let ix = m % p.in_w;
        let oy = 2u * iy + py;
        let ox = 2u * ix + px;
        let o = (oy * out_w + ox) * p.cout + n;
        dst[o] = v.x;
        dst[o + one] = v.y;
        dst[o + 2u * one] = v.z;
        dst[o + 3u * one] = v.w;
    }
}
