// FLUX.2-klein Flash-style online-softmax Multi-Head Attention.
//
// Inputs Q, K, V are head-major `[num_heads, tokens, head_dim]` (as array<vec4<f32>>), so every
// head's Q/K/V block is 100% contiguous in VRAM/L2 (and for VAE mid-block 1-head attention,
// `[1, HW, C]` is identical to `[HW, C]`). Output O is written directly in token-major `[tokens, hidden]`.
//
// - `split_kv` (`D = 32, 64, 128`): `@workgroup_size(128)`, `LANES = 2`, `BQ = 64`, `KB = 8`
//   (`12.3 KB` shared mem, Q kept in registers once before the loop, compact j-loop for instant FXC compile).
// - `shared_kv` (`D = 256, 512`): `@workgroup_size(128)`, `LANES = 16/32`, `KB = 4` (`<= 10 KB` shared mem).

struct P {
    tokens: u32,
    hidden: u32,
    num_heads: u32,
    scale: f32,
}

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k_buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v_buf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> o_buf: array<vec4<f32>>;

const WG_SIZE: u32 = {{WG_SIZE}}u;
const D4: u32 = {{D4}}u;
const LANES: u32 = {{LANES}}u;
const BQ: u32 = WG_SIZE / LANES;
const KB: u32 = {{KB}}u;
const E4: u32 = D4 / LANES;
const PSTRIDE: u32 = KB * LANES + 1u;

// #if split_kv
var<workgroup> Ks: array<vec4<f32>, KB * D4>;
var<workgroup> Vs: array<vec4<f32>, KB * D4>;
// #endif
// #if shared_kv
var<workgroup> kv: array<vec4<f32>, KB * D4>;
// #endif
var<workgroup> part: array<f32, BQ * PSTRIDE>;

@compute @workgroup_size({{WG_SIZE}})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let head = wg.y;
    let ty = lid / LANES;
    let lx = lid % LANES;
    let tq = wg.x * BQ + ty;
    let h4 = p.hidden / 4u;
    let head_base = head * p.tokens * D4;
    let lane_off = lx * E4;

{{DECL_QO}}
    if (tq < p.tokens) {
        let qa = head_base + tq * D4 + lane_off;
{{LOAD_Q}}
    }

    var m = -3.0e38;
    var l = 0.0;

    for (var k0 = 0u; k0 < p.tokens; k0 += KB) {
// #if split_kv
        for (var base = 0u; base < KB * D4; base += WG_SIZE) {
            let idx = base + lid;
            if (idx < KB * D4) {
                let tk = k0 + idx / D4;
                if (tk < p.tokens) {
                    let addr = head_base + tk * D4 + (idx % D4);
                    Ks[idx] = k_buf[addr];
                    Vs[idx] = v_buf[addr];
                } else {
                    Ks[idx] = vec4<f32>(0.0);
                    Vs[idx] = vec4<f32>(0.0);
                }
            }
        }
        workgroupBarrier();

        for (var j = 0u; j < KB; j++) {
            let kb = j * D4 + lane_off;
{{DOT_LOOP_SPLIT}}
            part[ty * PSTRIDE + j * LANES + lx] = d;
        }
        workgroupBarrier();

        var top = m;
        for (var j = 0u; j < KB; j++) {
            let pb = ty * PSTRIDE + j * LANES;
            let sum = part[pb] + part[pb + 1u];
            let sv = select(-3.0e38, sum * p.scale, (k0 + j) < p.tokens);
            top = max(top, sv);
        }
        let fix = exp(m - top);
        l *= fix;
{{RESCALE_O}}
        for (var j = 0u; j < KB; j++) {
            let pb = ty * PSTRIDE + j * LANES;
            let sum = part[pb] + part[pb + 1u];
            let wj = select(0.0, exp(sum * p.scale - top), (k0 + j) < p.tokens);
            l += wj;
            let vb = j * D4 + lane_off;
            let vw = vec4<f32>(wj);
{{ACC_LOOP_SPLIT}}
        }
        m = top;
        workgroupBarrier();
// #endif

// #if shared_kv
        for (var base = 0u; base < KB * D4; base += WG_SIZE) {
            let idx = base + lid;
            if (idx < KB * D4) {
                let tk = k0 + idx / D4;
                if (tk < p.tokens) {
                    kv[idx] = k_buf[head_base + tk * D4 + (idx % D4)];
                } else {
                    kv[idx] = vec4<f32>(0.0);
                }
            }
        }
        workgroupBarrier();
        for (var j = 0u; j < KB; j++) {
            let kb = j * D4 + lane_off;
{{DOT_LOOP_SHARED}}
            part[ty * PSTRIDE + j * LANES + lx] = d;
        }
        workgroupBarrier();
        for (var base = 0u; base < KB * D4; base += WG_SIZE) {
            let idx = base + lid;
            if (idx < KB * D4) {
                let tk = k0 + idx / D4;
                if (tk < p.tokens) {
                    kv[idx] = v_buf[head_base + tk * D4 + (idx % D4)];
                } else {
                    kv[idx] = vec4<f32>(0.0);
                }
            }
        }
        var top = m;
        for (var j = 0u; j < KB; j++) {
            let pb = ty * PSTRIDE + j * LANES;
            var sum = 0.0;
            for (var r = 0u; r < LANES; r++) {
                sum += part[pb + r];
            }
            let sv = select(-3.0e38, sum * p.scale, (k0 + j) < p.tokens);
            top = max(top, sv);
        }
        let fix = exp(m - top);
        l *= fix;
{{RESCALE_O}}
        workgroupBarrier();
        for (var j = 0u; j < KB; j++) {
            let pb = ty * PSTRIDE + j * LANES;
            var sum = 0.0;
            for (var r = 0u; r < LANES; r++) {
                sum += part[pb + r];
            }
            let wj = select(0.0, exp(sum * p.scale - top), (k0 + j) < p.tokens);
            l += wj;
            let vb = j * D4 + lane_off;
            let vw = vec4<f32>(wj);
{{ACC_LOOP_SHARED}}
        }
        m = top;
        workgroupBarrier();
// #endif
    }

    if (tq < p.tokens) {
        let inv_l = 1.0 / l;
        let oa = tq * h4 + head * D4 + lane_off;
{{STORE_O}}
    }
}
