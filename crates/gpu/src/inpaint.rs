//! FLUX.2-klein-4B FP8 (`Flux2Transformer2DModel` + `AutoencoderKLFlux2`) on the GPU via `wgpu`
//! WGSL compute kernels.
//!
//! Implements [`lightcraft_ai_inpaint::InpaintAccel`] on Windows DX12, Linux Vulkan, and macOS
//! Metal with its own `wgpu::Device`, crash sentinel (`backend::with_init_marker`), shutdown gate
//! (`exit::enter()`), per-pass timeout, and automatic CPU fallback on any device error.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use bytemuck::{Pod, Zeroable};
use lightcraft_ai_inpaint::transformer::{build_rope_tables, timestep_embedding};
use lightcraft_ai_inpaint::{
    Conv2dW, DoubleBlockW, F32Linear, Flux2Config, Flux2Weights, Fp8Linear, GroupNormW, InpaintAccel, LinearBiasW, SingleBlockW, VaeAttnW,
    VaeResnetW, VaeWeights,
};
use wgpu::util::DeviceExt;

/// Longest wait for one GPU readback before giving up on the device.
const TIMEOUT: Duration = Duration::from_secs(120);

/// Flush staging uploads every ~256 MiB so DX12 staging memory stays bounded during 4 GB model load.
const UPLOAD_FLUSH_BYTES: u64 = 256 << 20;

// ---------------------------------------------------------------------------------------------------------------------
// Device singleton & shader compilation

struct Dev {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    limits: wgpu::Limits,
    matmul_layout: wgpu::BindGroupLayout,
    matmul_fp8: wgpu::ComputePipeline,
    matmul_f32: wgpu::ComputePipeline,
    attn_layout: wgpu::BindGroupLayout,
    attn_pl: wgpu::PipelineLayout,
    attn_pipes: Mutex<HashMap<u32, wgpu::ComputePipeline>>,
    ops_layout: wgpu::BindGroupLayout,
    op_layernorm_mod: wgpu::ComputePipeline,
    op_qkv_norm_rope: wgpu::ComputePipeline,
    op_swiglu: wgpu::ComputePipeline,
    op_copy_2d: wgpu::ComputePipeline,
    vae_conv_layout: wgpu::BindGroupLayout,
    vae_conv: wgpu::ComputePipeline,
    vae_ops_layout: wgpu::BindGroupLayout,
    vae_gn_silu: wgpu::ComputePipeline,
    vae_upsample: wgpu::ComputePipeline,
    vae_chw3_to_nhwc4: wgpu::ComputePipeline,
    vae_nhwc3_to_chw3: wgpu::ComputePipeline,
    vae_patchify: wgpu::ComputePipeline,
    vae_unpatchify: wgpu::ComputePipeline,
    dummy_ro: wgpu::Buffer,
    dummy_rw: wgpu::Buffer,
}

static DEV: OnceLock<Result<Dev, String>> = OnceLock::new();
static BROKEN: AtomicBool = AtomicBool::new(false);
static BROKEN_WHY: Mutex<Option<String>> = Mutex::new(None);

fn mark_broken(why: &str) {
    let mut w = BROKEN_WHY.lock().unwrap_or_else(PoisonError::into_inner);
    if w.is_none() {
        *w = Some(why.to_string());
    }
    BROKEN.store(true, Ordering::Relaxed);
}

/// Why the GPU stopped being used for AI Remove (a device error), if it did.
pub fn broken_reason() -> Option<String> {
    BROKEN.load(Ordering::Relaxed).then(|| BROKEN_WHY.lock().unwrap_or_else(PoisonError::into_inner).clone().unwrap_or_else(|| "device error".into()))
}

fn dev() -> Result<&'static Dev, String> {
    if let Some(why) = broken_reason() {
        return Err(format!("stopped after a GPU failure: {why}"));
    }
    if let Some(why) = crate::switched_off() {
        return Err(why);
    }
    let _work = match DEV.get() {
        Some(_) => None,
        None => Some(crate::exit::enter().ok_or("LightCraft is closing")?),
    };
    DEV.get_or_init(create_device).as_ref().map_err(Clone::clone)
}

/// Adapter name and backend for Settings / logs.
pub fn adapter() -> Result<String, String> {
    let d = dev()?;
    Ok(format!("{} ({:?})", d.info.name, d.info.backend))
}

fn create_device() -> Result<Dev, String> {
    let Some(backends) = crate::backend::compute_backends() else {
        return Err("disabled by LIGHTCRAFT_GPU_BACKEND=off".into());
    };
    crate::backend::with_init_marker(backends, || {
        std::panic::catch_unwind(|| make_device(backends)).unwrap_or_else(|_| Err("device creation panicked".into()))
    })
}

fn bgl_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn make_pipeline_from(
    device: &wgpu::Device,
    pl: &wgpu::PipelineLayout,
    label: &str,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(pl),
        module,
        entry_point: Some(entry_point),
        // Every kernel writes all live workgroup memory elements before barriers; skipping
        // zero-init prevents DX12 FXC /O3 from unrolling zero loops (~55 s compile stall).
        compilation_options: wgpu::PipelineCompilationOptions { zero_initialize_workgroup_memory: false, ..Default::default() },
        cache: None,
    })
}

fn preprocess_ifdef(src: &str, active: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut keep = true;
    for line in src.lines() {
        let trimmed = line.trim();
        if let Some(tag) = trimmed.strip_prefix("// #if ") {
            keep = tag.trim() == active;
        } else if trimmed == "// #endif" {
            keep = true;
        } else if keep {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn matmul_source(fp8: bool) -> String {
    let raw = include_str!("wgsl/flux2_matmul.wgsl");
    let tag = if fp8 { "fp8" } else { "f32" };
    let weight_ty = if fp8 { "u32" } else { "vec4<f32>" };
    preprocess_ifdef(raw, tag).replace("{{WEIGHT}}", weight_ty)
}

struct AttnCfg {
    wg_size: u32,
    d4: u32,
    lanes: u32,
    kb: u32,
    split_kv: bool,
}

fn attn_cfg_for_head_dim(head_dim: u32) -> Result<AttnCfg, String> {
    if head_dim == 0 || !head_dim.is_multiple_of(4) {
        return Err(format!("unsupported attention head_dim {head_dim}"));
    }
    let d4 = head_dim / 4;
    let cfg = match head_dim {
        32 | 64 | 128 => AttnCfg { wg_size: 128, d4, lanes: 2, kb: 8, split_kv: true },
        256 => AttnCfg { wg_size: 128, d4, lanes: 16, kb: 4, split_kv: false },
        512 => AttnCfg { wg_size: 128, d4, lanes: 32, kb: 4, split_kv: false },
        _ => return Err(format!("unsupported attention head_dim {head_dim}")),
    };
    if !cfg.d4.is_multiple_of(cfg.lanes) {
        return Err(format!("invalid attention tiling for head_dim {head_dim}"));
    }
    Ok(cfg)
}

fn attn_source(head_dim: u32) -> Result<String, String> {
    use std::fmt::Write;
    let cfg = attn_cfg_for_head_dim(head_dim)?;
    let e4 = cfg.d4 / cfg.lanes;
    let raw = preprocess_ifdef(include_str!("wgsl/flux2_attn.wgsl"), if cfg.split_kv { "split_kv" } else { "shared_kv" });

    let mut decl_qo = String::new();
    let mut load_q = String::new();
    let mut rescale_o = String::new();
    let mut store_o = String::new();
    let mut dot_split = String::new();
    let mut dot_shared = String::new();
    let mut acc_split = String::new();
    let mut acc_shared = String::new();

    for e in 0..e4 {
        let _ = writeln!(decl_qo, "    var q{e} = vec4<f32>(0.0); var o{e} = vec4<f32>(0.0);");
        let _ = writeln!(load_q, "        q{e} = q_buf[qa + {e}u];");
        let _ = writeln!(rescale_o, "        o{e} *= fix;");
        let _ = writeln!(store_o, "        o_buf[oa + {e}u] = o{e} * inv_l;");
        if e == 0 {
            let _ = writeln!(dot_split, "            var d = dot(q0, Ks[kb]);");
            let _ = writeln!(dot_shared, "            var d = dot(q0, kv[kb]);");
        } else {
            let _ = writeln!(dot_split, "            d += dot(q{e}, Ks[kb + {e}u]);");
            let _ = writeln!(dot_shared, "            d += dot(q{e}, kv[kb + {e}u]);");
        }
        let _ = writeln!(acc_split, "            o{e} = fma(vw, Vs[vb + {e}u], o{e});");
        let _ = writeln!(acc_shared, "            o{e} = fma(vw, kv[vb + {e}u], o{e});");
    }

    Ok(raw
        .replace("{{WG_SIZE}}", &cfg.wg_size.to_string())
        .replace("{{D4}}", &cfg.d4.to_string())
        .replace("{{LANES}}", &cfg.lanes.to_string())
        .replace("{{KB}}", &cfg.kb.to_string())
        .replace("{{DECL_QO}}", &decl_qo)
        .replace("{{LOAD_Q}}", &load_q)
        .replace("{{RESCALE_O}}", &rescale_o)
        .replace("{{STORE_O}}", &store_o)
        .replace("{{DOT_LOOP_SPLIT}}", &dot_split)
        .replace("{{ACC_LOOP_SPLIT}}", &acc_split)
        .replace("{{DOT_LOOP_SHARED}}", &dot_shared)
        .replace("{{ACC_LOOP_SHARED}}", &acc_shared))
}

impl Dev {
    fn attn_pipeline(&self, head_dim: u32) -> Result<wgpu::ComputePipeline, String> {
        let mut cache = self.attn_pipes.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(p) = cache.get(&head_dim) {
            return Ok(p.clone());
        }
        let src = attn_source(head_dim)?;
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("flux2_attn"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let pipe = make_pipeline_from(&self.device, &self.attn_pl, &format!("flux2_attn_d{head_dim}"), &module, "main");
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("flux2_attn(d={head_dim}) shader failed: {err}"));
        }
        cache.insert(head_dim, pipe.clone());
        Ok(pipe)
    }
}

fn make_device(backends: wgpu::Backends) -> Result<Dev, String> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    desc.backend_options = crate::backend::backend_options();
    desc.flags = crate::backend::instance_flags_from_env(desc.flags);
    let instance = wgpu::Instance::new(desc);
    let adapter = crate::backend::pick_adapter(&instance, backends)?;
    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        return Err(format!("software adapter ({}) skipped: the CPU is faster", info.name));
    }
    let limits = adapter.limits();
    if limits.max_storage_buffers_per_shader_stage < 7
        || limits.max_compute_invocations_per_workgroup < 256
        || limits.max_compute_workgroup_size_x < 256
        || limits.max_compute_workgroup_storage_size < 16 * 1024
    {
        return Err(format!("{} is too limited for the FLUX.2-klein kernels", info.name));
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("lightcraft-flux2-inpaint"),
        required_limits: limits.clone(),
        ..Default::default()
    }))
    .map_err(|e| format!("{}: device creation failed ({e})", info.name))?;

    device.on_uncaptured_error(Arc::new(|e| {
        log::error!("gpu (inpaint): {e}");
        mark_broken(&format!("device error: {e}"));
    }));
    device.set_device_lost_callback(|reason, msg| {
        log::error!("gpu (inpaint): device lost ({reason:?}): {msg}");
        mark_broken(&format!("device lost ({reason:?}): {msg}"));
    });

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    use wgpu::BufferBindingType::{Storage, Uniform};

    let matmul_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("flux2_matmul"),
        entries: &[
            bgl_entry(0, Uniform),
            bgl_entry(1, Storage { read_only: true }),
            bgl_entry(2, Storage { read_only: true }),
            bgl_entry(3, Storage { read_only: true }),
            bgl_entry(4, Storage { read_only: false }),
        ],
    });
    let matmul_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("flux2_matmul_pl"),
        bind_group_layouts: &[Some(&matmul_layout)],
        immediate_size: 0,
    });

    let attn_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("flux2_attn"),
        entries: &[
            bgl_entry(0, Uniform),
            bgl_entry(1, Storage { read_only: true }),
            bgl_entry(2, Storage { read_only: true }),
            bgl_entry(3, Storage { read_only: true }),
            bgl_entry(4, Storage { read_only: false }),
        ],
    });
    let attn_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("flux2_attn_pl"),
        bind_group_layouts: &[Some(&attn_layout)],
        immediate_size: 0,
    });

    let ops_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("flux2_ops"),
        entries: &[
            bgl_entry(0, Uniform),
            bgl_entry(1, Storage { read_only: true }),
            bgl_entry(2, Storage { read_only: true }),
            bgl_entry(3, Storage { read_only: true }),
            bgl_entry(4, Storage { read_only: true }),
            bgl_entry(5, Storage { read_only: false }),
            bgl_entry(6, Storage { read_only: false }),
            bgl_entry(7, Storage { read_only: false }),
        ],
    });
    let ops_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("flux2_ops_pl"),
        bind_group_layouts: &[Some(&ops_layout)],
        immediate_size: 0,
    });

    let vae_conv_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("flux2_vae_conv"),
        entries: &[
            bgl_entry(0, Uniform),
            bgl_entry(1, Storage { read_only: true }),
            bgl_entry(2, Storage { read_only: true }),
            bgl_entry(3, Storage { read_only: true }),
            bgl_entry(4, Storage { read_only: false }),
        ],
    });
    let vae_conv_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("flux2_vae_conv_pl"),
        bind_group_layouts: &[Some(&vae_conv_layout)],
        immediate_size: 0,
    });

    let vae_ops_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("flux2_vae_ops"),
        entries: &[
            bgl_entry(0, Uniform),
            bgl_entry(1, Storage { read_only: true }),
            bgl_entry(2, Storage { read_only: true }),
            bgl_entry(3, Storage { read_only: true }),
            bgl_entry(4, Storage { read_only: false }),
        ],
    });
    let vae_ops_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("flux2_vae_ops_pl"),
        bind_group_layouts: &[Some(&vae_ops_layout)],
        immediate_size: 0,
    });

    let mm_fp8_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("flux2_matmul_fp8"),
        source: wgpu::ShaderSource::Wgsl(matmul_source(true).into()),
    });
    let mm_f32_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("flux2_matmul_f32"),
        source: wgpu::ShaderSource::Wgsl(matmul_source(false).into()),
    });
    let ops_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("flux2_ops"),
        source: wgpu::ShaderSource::Wgsl(include_str!("wgsl/flux2_ops.wgsl").into()),
    });
    let vae_conv_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("flux2_vae"),
        source: wgpu::ShaderSource::Wgsl(include_str!("wgsl/flux2_vae.wgsl").into()),
    });
    let vae_ops_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("flux2_vae_ops"),
        source: wgpu::ShaderSource::Wgsl(include_str!("wgsl/flux2_vae_ops.wgsl").into()),
    });

    let matmul_fp8 = make_pipeline_from(&device, &matmul_pl, "flux2_matmul_fp8", &mm_fp8_mod, "main");
    let matmul_f32 = make_pipeline_from(&device, &matmul_pl, "flux2_matmul_f32", &mm_f32_mod, "main");
    let op_layernorm_mod = make_pipeline_from(&device, &ops_pl, "flux2_layernorm_mod", &ops_mod, "layernorm_mod");
    let op_qkv_norm_rope = make_pipeline_from(&device, &ops_pl, "flux2_qkv_norm_rope", &ops_mod, "qkv_norm_rope_pack");
    let op_swiglu = make_pipeline_from(&device, &ops_pl, "flux2_swiglu", &ops_mod, "swiglu");
    let op_copy_2d = make_pipeline_from(&device, &ops_pl, "flux2_copy_2d", &ops_mod, "copy_2d");
    let vae_conv = make_pipeline_from(&device, &vae_conv_pl, "flux2_vae_conv2d", &vae_conv_mod, "vae_conv2d");
    let vae_gn_silu = make_pipeline_from(&device, &vae_ops_pl, "flux2_vae_gn_silu", &vae_ops_mod, "group_norm_silu");
    let vae_upsample = make_pipeline_from(&device, &vae_ops_pl, "flux2_vae_upsample", &vae_ops_mod, "upsample_nearest2x");
    let vae_chw3_to_nhwc4 = make_pipeline_from(&device, &vae_ops_pl, "flux2_vae_chw3_to_nhwc4", &vae_ops_mod, "chw3_to_nhwc4");
    let vae_nhwc3_to_chw3 = make_pipeline_from(&device, &vae_ops_pl, "flux2_vae_nhwc3_to_chw3", &vae_ops_mod, "nhwc3_to_chw3_post");
    let vae_patchify = make_pipeline_from(&device, &vae_ops_pl, "flux2_vae_patchify", &vae_ops_mod, "patchify_bn_norm");
    let vae_unpatchify = make_pipeline_from(&device, &vae_ops_pl, "flux2_vae_unpatchify", &vae_ops_mod, "unpatchify_bn_denorm");

    if let Some(err) = pollster::block_on(scope.pop()) {
        return Err(format!("{}: shader compilation failed ({err})", info.name));
    }

    let dummy_ro = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("flux2_dummy_ro"),
        contents: bytemuck::cast_slice(&[0.0f32; 4]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let dummy_rw = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("flux2_dummy_rw"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });

    log::info!("gpu (inpaint): {} ({:?})", info.name, info.backend);
    Ok(Dev {
        device,
        queue,
        info,
        limits,
        matmul_layout,
        matmul_fp8,
        matmul_f32,
        attn_layout,
        attn_pl,
        attn_pipes: Mutex::new(HashMap::new()),
        ops_layout,
        op_layernorm_mod,
        op_qkv_norm_rope,
        op_swiglu,
        op_copy_2d,
        vae_conv_layout,
        vae_conv,
        vae_ops_layout,
        vae_gn_silu,
        vae_upsample,
        vae_chw3_to_nhwc4,
        vae_nhwc3_to_chw3,
        vae_patchify,
        vae_unpatchify,
        dummy_ro,
        dummy_rw,
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// Uniform parameter blocks (16-byte aligned)

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatmulP {
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
    scale: f32,
    zero: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnP {
    tokens: u32,
    hidden: u32,
    num_heads: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OpsP {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
    f: u32,
    eps: f32,
    zero: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VaeConvP {
    in_h: u32,
    in_w: u32,
    in_c: u32,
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VaeOpsP {
    h: u32,
    w: u32,
    c: u32,
    groups: u32,
    flag: u32,
    zero: u32,
    eps: f32,
    pad: u32,
}

// ---------------------------------------------------------------------------------------------------------------------
// GPU weight containers

struct GpuFp8Linear {
    weight: wgpu::Buffer,
    scale: f32,
    out_dim: u32,
    in_dim: u32,
}

struct GpuF32Linear {
    weight: wgpu::Buffer,
}

struct GpuLinearBias {
    weight: wgpu::Buffer,
    bias: wgpu::Buffer,
}

struct GpuConv2d {
    weight: wgpu::Buffer,
    bias: wgpu::Buffer,
    out_c: u32,
    in_c_pad: u32,
    k: u32,
}

struct GpuGroupNorm {
    weight: wgpu::Buffer,
    bias: wgpu::Buffer,
    c: u32,
}

struct GpuDoubleBlock {
    img_q_norm: wgpu::Buffer,
    img_k_norm: wgpu::Buffer,
    img_qkv: GpuFp8Linear,
    img_proj: GpuFp8Linear,
    img_mlp_in: GpuFp8Linear,
    img_mlp_out: GpuFp8Linear,
    txt_q_norm: wgpu::Buffer,
    txt_k_norm: wgpu::Buffer,
    txt_qkv: GpuFp8Linear,
    txt_proj: GpuFp8Linear,
    txt_mlp_in: GpuFp8Linear,
    txt_mlp_out: GpuFp8Linear,
}

struct GpuSingleBlock {
    q_norm: wgpu::Buffer,
    k_norm: wgpu::Buffer,
    l1_qkv: GpuFp8Linear,
    l1_mlp: GpuFp8Linear,
    linear2: GpuFp8Linear,
}

struct GpuVaeResnet {
    norm1: GpuGroupNorm,
    conv1: GpuConv2d,
    norm2: GpuGroupNorm,
    conv2: GpuConv2d,
    shortcut: Option<GpuConv2d>,
}

struct GpuVaeAttn {
    group_norm: GpuGroupNorm,
    to_q: GpuLinearBias,
    to_k: GpuLinearBias,
    to_v: GpuLinearBias,
    to_out: GpuLinearBias,
}

struct GpuVaeDown {
    resnets: Vec<GpuVaeResnet>,
    downsample: Option<GpuConv2d>,
}

struct GpuVaeUp {
    resnets: Vec<GpuVaeResnet>,
    upsample: Option<GpuConv2d>,
}

struct GpuVae {
    bn_mean: wgpu::Buffer,
    bn_std: wgpu::Buffer,
    quant_conv: GpuConv2d,
    post_quant_conv: GpuConv2d,
    enc_conv_in: GpuConv2d,
    enc_down: Vec<GpuVaeDown>,
    enc_mid_res0: GpuVaeResnet,
    enc_mid_attn: GpuVaeAttn,
    enc_mid_res1: GpuVaeResnet,
    enc_norm_out: GpuGroupNorm,
    enc_conv_out: GpuConv2d,
    dec_conv_in: GpuConv2d,
    dec_mid_res0: GpuVaeResnet,
    dec_mid_attn: GpuVaeAttn,
    dec_mid_res1: GpuVaeResnet,
    dec_up: Vec<GpuVaeUp>,
    dec_norm_out: GpuGroupNorm,
    dec_conv_out: GpuConv2d,
}

/// Timestep / modulation weights kept on CPU (`M = 1` matvecs take ~3 ms with rayon and save 640 MiB VRAM).
struct CpuModWeights {
    time_in_1: F32Linear,
    time_in_2: F32Linear,
    double_mod_img: F32Linear,
    double_mod_txt: F32Linear,
    single_mod: F32Linear,
    final_mod_shift: F32Linear,
    final_mod_scale: F32Linear,
}

struct StepModulations {
    img_msa: [Vec<f32>; 3],
    img_mlp: [Vec<f32>; 3],
    txt_msa: [Vec<f32>; 3],
    txt_mlp: [Vec<f32>; 3],
    sng: [Vec<f32>; 3],
    final_shift: Vec<f32>,
    final_scale: Vec<f32>,
}

fn matvec(x: &[f32], l: &F32Linear) -> Vec<f32> {
    let k = l.in_dim;
    let mut out = vec![0.0f32; l.out_dim];
    for (o, slot) in out.iter_mut().enumerate() {
        let row = &l.weight[o * k..(o + 1) * k];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut i = 0;
        while i + 4 <= k {
            s0 += x[i] * row[i];
            s1 += x[i + 1] * row[i + 1];
            s2 += x[i + 2] * row[i + 2];
            s3 += x[i + 3] * row[i + 3];
            i += 4;
        }
        let mut acc = (s0 + s1) + (s2 + s3);
        while i < k {
            acc += x[i] * row[i];
            i += 1;
        }
        *slot = acc;
    }
    out
}

fn silu_vec(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| x / (1.0 + (-x).exp())).collect()
}

fn split3_vec(v: &[f32], off: usize, dim: usize) -> [Vec<f32>; 3] {
    [v[off..off + dim].to_vec(), v[off + dim..off + 2 * dim].to_vec(), v[off + 2 * dim..off + 3 * dim].to_vec()]
}

impl CpuModWeights {
    fn compute(&self, cfg: Flux2Config, sigma: f32) -> StepModulations {
        let h = cfg.hidden_dim;
        let t_proj = timestep_embedding(sigma * 1000.0, cfg.timestep_channels);
        let t1 = silu_vec(&matvec(&t_proj, &self.time_in_1));
        let temb = matvec(&t1, &self.time_in_2);
        let ts = silu_vec(&temb);
        let mod_img = matvec(&ts, &self.double_mod_img);
        let mod_txt = matvec(&ts, &self.double_mod_txt);
        let mod_sng = matvec(&ts, &self.single_mod);
        let final_shift = matvec(&ts, &self.final_mod_shift);
        let final_scale = matvec(&ts, &self.final_mod_scale);
        StepModulations {
            img_msa: split3_vec(&mod_img, 0, h),
            img_mlp: split3_vec(&mod_img, 3 * h, h),
            txt_msa: split3_vec(&mod_txt, 0, h),
            txt_mlp: split3_vec(&mod_txt, 3 * h, h),
            sng: split3_vec(&mod_sng, 0, h),
            final_shift,
            final_scale,
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Upload helpers (chunked with periodic flushes so DX12 staging stays bounded)

struct Uploader<'a> {
    dev: &'a Dev,
    pending_bytes: u64,
}

impl<'a> Uploader<'a> {
    fn new(dev: &'a Dev) -> Self {
        Self { dev, pending_bytes: 0 }
    }

    fn flush_if_needed(&mut self, added: u64) {
        self.pending_bytes += added;
        if self.pending_bytes >= UPLOAD_FLUSH_BYTES {
            self.dev.queue.submit([]);
            let _ = self.dev.device.poll(wgpu::PollType::wait_indefinitely());
            self.pending_bytes = 0;
        }
    }

    fn upload_bytes(&mut self, label: &str, bytes: &[u8]) -> Result<wgpu::Buffer, String> {
        let padded_len = bytes.len().next_multiple_of(16).max(16) as u64;
        if padded_len > self.dev.limits.max_storage_buffer_binding_size {
            return Err(format!(
                "buffer `{label}` ({} MiB) exceeds GPU storage binding limit ({} MiB)",
                padded_len >> 20,
                self.dev.limits.max_storage_buffer_binding_size >> 20
            ));
        }
        let buf = self.dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: padded_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        if bytes.len().is_multiple_of(4) {
            self.dev.queue.write_buffer(&buf, 0, bytes);
        } else {
            let mut pad = vec![0u8; bytes.len().next_multiple_of(4)];
            pad[..bytes.len()].copy_from_slice(bytes);
            self.dev.queue.write_buffer(&buf, 0, &pad);
        }
        self.flush_if_needed(padded_len);
        Ok(buf)
    }

    fn upload_f32(&mut self, label: &str, data: &[f32]) -> Result<wgpu::Buffer, String> {
        self.upload_bytes(label, bytemuck::cast_slice(data))
    }

    fn upload_fp8(&mut self, label: &str, l: &Fp8Linear) -> Result<GpuFp8Linear, String> {
        if !l.in_dim.is_multiple_of(4) {
            return Err(format!("FP8 linear `{label}` in_dim {} not divisible by 4", l.in_dim));
        }
        let weight = self.upload_bytes(label, &l.weight)?;
        Ok(GpuFp8Linear { weight, scale: l.weight_scale, out_dim: l.out_dim as u32, in_dim: l.in_dim as u32 })
    }

    fn upload_fp8_slice(&mut self, label: &str, bytes: &[u8], scale: f32, out_dim: usize, in_dim: usize) -> Result<GpuFp8Linear, String> {
        if !in_dim.is_multiple_of(4) {
            return Err(format!("FP8 linear `{label}` in_dim {in_dim} not divisible by 4"));
        }
        let weight = self.upload_bytes(label, bytes)?;
        Ok(GpuFp8Linear { weight, scale, out_dim: out_dim as u32, in_dim: in_dim as u32 })
    }

    fn upload_f32_lin(&mut self, label: &str, l: &F32Linear) -> Result<GpuF32Linear, String> {
        let weight = self.upload_f32(label, &l.weight)?;
        Ok(GpuF32Linear { weight })
    }

    fn upload_lin_bias(&mut self, label: &str, l: &LinearBiasW) -> Result<GpuLinearBias, String> {
        let weight = self.upload_f32(&format!("{label}.w"), &l.weight)?;
        let bias = self.upload_f32(&format!("{label}.b"), &l.bias)?;
        Ok(GpuLinearBias { weight, bias })
    }

    /// Repack Conv2d OIHW `[out_c, in_c, k, k]` into OHWI `[out_c, k, k, in_c_pad]` (`in_c_pad % 4 == 0`).
    fn upload_conv(&mut self, label: &str, c: &Conv2dW) -> Result<GpuConv2d, String> {
        let in_c_pad = c.in_c.next_multiple_of(4);
        let kk = c.k * c.k;
        let mut ohwi = vec![0.0f32; c.out_c * kk * in_c_pad];
        for oc in 0..c.out_c {
            for ic in 0..c.in_c {
                for ky in 0..c.k {
                    for kx in 0..c.k {
                        let src = ((oc * c.in_c + ic) * c.k + ky) * c.k + kx;
                        let dst = ((oc * c.k + ky) * c.k + kx) * in_c_pad + ic;
                        ohwi[dst] = c.weight[src];
                    }
                }
            }
        }
        let weight = self.upload_f32(&format!("{label}.w"), &ohwi)?;
        let bias = self.upload_f32(&format!("{label}.b"), &c.bias)?;
        Ok(GpuConv2d { weight, bias, out_c: c.out_c as u32, in_c_pad: in_c_pad as u32, k: c.k as u32 })
    }

    fn upload_gn(&mut self, label: &str, g: &GroupNormW) -> Result<GpuGroupNorm, String> {
        let weight = self.upload_f32(&format!("{label}.w"), &g.weight)?;
        let bias = self.upload_f32(&format!("{label}.b"), &g.bias)?;
        Ok(GpuGroupNorm { weight, bias, c: g.c as u32 })
    }

    fn upload_resnet(&mut self, label: &str, r: &VaeResnetW) -> Result<GpuVaeResnet, String> {
        Ok(GpuVaeResnet {
            norm1: self.upload_gn(&format!("{label}.n1"), &r.norm1)?,
            conv1: self.upload_conv(&format!("{label}.c1"), &r.conv1)?,
            norm2: self.upload_gn(&format!("{label}.n2"), &r.norm2)?,
            conv2: self.upload_conv(&format!("{label}.c2"), &r.conv2)?,
            shortcut: r.shortcut.as_ref().map(|sc| self.upload_conv(&format!("{label}.sc"), sc)).transpose()?,
        })
    }

    fn upload_vae_attn(&mut self, label: &str, a: &VaeAttnW) -> Result<GpuVaeAttn, String> {
        Ok(GpuVaeAttn {
            group_norm: self.upload_gn(&format!("{label}.gn"), &a.group_norm)?,
            to_q: self.upload_lin_bias(&format!("{label}.q"), &a.to_q)?,
            to_k: self.upload_lin_bias(&format!("{label}.k"), &a.to_k)?,
            to_v: self.upload_lin_bias(&format!("{label}.v"), &a.to_v)?,
            to_out: self.upload_lin_bias(&format!("{label}.o"), &a.to_out)?,
        })
    }

    fn upload_vae(&mut self, v: &VaeWeights) -> Result<GpuVae, String> {
        let mut enc_down = Vec::with_capacity(v.enc_down.len());
        for (i, d) in v.enc_down.iter().enumerate() {
            let mut resnets = Vec::with_capacity(d.resnets.len());
            for (j, r) in d.resnets.iter().enumerate() {
                resnets.push(self.upload_resnet(&format!("enc.d{i}.r{j}"), r)?);
            }
            let downsample = d.downsample.as_ref().map(|c| self.upload_conv(&format!("enc.d{i}.ds"), c)).transpose()?;
            enc_down.push(GpuVaeDown { resnets, downsample });
        }
        let mut dec_up = Vec::with_capacity(v.dec_up.len());
        for (i, u) in v.dec_up.iter().enumerate() {
            let mut resnets = Vec::with_capacity(u.resnets.len());
            for (j, r) in u.resnets.iter().enumerate() {
                resnets.push(self.upload_resnet(&format!("dec.u{i}.r{j}"), r)?);
            }
            let upsample = u.upsample.as_ref().map(|c| self.upload_conv(&format!("dec.u{i}.us"), c)).transpose()?;
            dec_up.push(GpuVaeUp { resnets, upsample });
        }
        Ok(GpuVae {
            bn_mean: self.upload_f32("vae.bn_m", &v.bn_mean)?,
            bn_std: self.upload_f32("vae.bn_s", &v.bn_std)?,
            quant_conv: self.upload_conv("vae.qc", &v.quant_conv)?,
            post_quant_conv: self.upload_conv("vae.pqc", &v.post_quant_conv)?,
            enc_conv_in: self.upload_conv("vae.eci", &v.enc_conv_in)?,
            enc_down,
            enc_mid_res0: self.upload_resnet("vae.em0", &v.enc_mid_res0)?,
            enc_mid_attn: self.upload_vae_attn("vae.ema", &v.enc_mid_attn)?,
            enc_mid_res1: self.upload_resnet("vae.em1", &v.enc_mid_res1)?,
            enc_norm_out: self.upload_gn("vae.eno", &v.enc_norm_out)?,
            enc_conv_out: self.upload_conv("vae.eco", &v.enc_conv_out)?,
            dec_conv_in: self.upload_conv("vae.dci", &v.dec_conv_in)?,
            dec_mid_res0: self.upload_resnet("vae.dm0", &v.dec_mid_res0)?,
            dec_mid_attn: self.upload_vae_attn("vae.dma", &v.dec_mid_attn)?,
            dec_mid_res1: self.upload_resnet("vae.dm1", &v.dec_mid_res1)?,
            dec_up,
            dec_norm_out: self.upload_gn("vae.dno", &v.dec_norm_out)?,
            dec_conv_out: self.upload_conv("vae.dco", &v.dec_conv_out)?,
        })
    }

    fn finish(self) {
        if self.pending_bytes > 0 {
            self.dev.queue.submit([]);
            let _ = self.dev.device.poll(wgpu::PollType::wait_indefinitely());
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Reusable per-shape GPU workspace

struct Workspace {
    latent_h: usize,
    latent_w: usize,
    // Shared large scratch buffers (aliased between VAE NHWC and Transformer activations)
    big_a: wgpu::Buffer,
    big_b: wgpu::Buffer,
    big_c: wgpu::Buffer,
    // Transformer buffers
    img_in_buf: wgpu::Buffer,
    x_buf: wgpu::Buffer,    // [S, H] (also holds double-block `hidden` during double stream)
    ctx_buf: wgpu::Buffer,  // [n_txt, H]
    norm_buf: wgpu::Buffer, // [S, H]
    q_buf: wgpu::Buffer,    // [S, H] (and VAE mid_attn Q)
    k_buf: wgpu::Buffer,    // [S, H] (and VAE mid_attn K)
    v_buf: wgpu::Buffer,    // [S, H] (and VAE mid_attn V)
    attn_buf: wgpu::Buffer, // [S, H] (and VAE mid_attn O)
    out_buf: wgpu::Buffer,  // [max(n_lat * in_ch, 3 * H * W)]
    rope_buf: wgpu::Buffer, // [S, 2, head_dim]
    // Small modulation buffers ([H] each, updated per step)
    mod_img_msa: [wgpu::Buffer; 3],
    mod_img_mlp: [wgpu::Buffer; 3],
    mod_txt_msa: [wgpu::Buffer; 3],
    mod_txt_mlp: [wgpu::Buffer; 3],
    mod_sng: [wgpu::Buffer; 3],
    mod_final_shift: wgpu::Buffer,
    mod_final_scale: wgpu::Buffer,
}

fn make_rw(dev: &Dev, label: &str, bytes: u64) -> Result<wgpu::Buffer, String> {
    let size = bytes.next_multiple_of(16).max(16);
    if size > dev.limits.max_storage_buffer_binding_size {
        return Err(format!(
            "workspace buffer `{label}` ({} MiB) exceeds GPU storage binding limit ({} MiB)",
            size >> 20,
            dev.limits.max_storage_buffer_binding_size >> 20
        ));
    }
    Ok(dev.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    }))
}

impl Workspace {
    fn new(dev: &Dev, cfg: Flux2Config, latent_h: usize, latent_w: usize) -> Result<Self, String> {
        let img_h = latent_h * 16;
        let img_w = latent_w * 16;
        let n_lat = latent_h * latent_w;
        let n_img = 2 * n_lat;
        let n_txt = cfg.text_seq_len;
        let seq = n_txt + n_img;
        let h = cfg.hidden_dim;
        let m = cfg.mlp_hidden_dim;
        let mid_hw = (img_h / 8) * (img_w / 8);

        // Peak NHWC size: in dec_up[3].resnets[0], input is [img_h, img_w, vae_channels[1]]!
        let vae_peak_floats = img_h * img_w * cfg.vae_channels[1];
        let vae_c0_floats = img_h * img_w * cfg.vae_channels[0];
        let tf_mlp_floats = seq * (2 * m).max(3 * h);
        let tf_fused_floats = seq * (h + m);
        let qkv_single_floats = (seq * h).max(mid_hw * cfg.vae_channels[3]);

        let big_a = make_rw(dev, "ws.big_a", (vae_peak_floats.max(tf_mlp_floats) * 4) as u64)?;
        let big_b = make_rw(dev, "ws.big_b", (vae_peak_floats.max(tf_fused_floats) * 4) as u64)?;
        let big_c = make_rw(dev, "ws.big_c", (vae_c0_floats.max(seq * h) * 4) as u64)?;

        let img_in_buf = make_rw(dev, "ws.img_in", (n_img * cfg.in_channels * 4) as u64)?;
        let x_buf = make_rw(dev, "ws.x", (seq * h * 4) as u64)?;
        let ctx_buf = make_rw(dev, "ws.ctx", (n_txt * h * 4) as u64)?;
        let norm_buf = make_rw(dev, "ws.norm", (seq * h * 4) as u64)?;
        let q_buf = make_rw(dev, "ws.q", (qkv_single_floats * 4) as u64)?;
        let k_buf = make_rw(dev, "ws.k", (qkv_single_floats * 4) as u64)?;
        let v_buf = make_rw(dev, "ws.v", (qkv_single_floats * 4) as u64)?;
        let attn_buf = make_rw(dev, "ws.attn", (qkv_single_floats * 4) as u64)?;
        let out_floats = (n_lat * cfg.in_channels).max(3 * img_h * img_w);
        let out_buf = make_rw(dev, "ws.out", (out_floats * 4) as u64)?;

        // Precompute and upload packed 4-axis RoPE `[seq, 2, head_dim]` (cos then sin per token).
        let (cos_v, sin_v) = build_rope_tables(cfg, latent_h, latent_w);
        let hd = cfg.head_dim;
        let mut packed_rope = vec![0.0f32; seq * 2 * hd];
        for t in 0..seq {
            packed_rope[t * 2 * hd..t * 2 * hd + hd].copy_from_slice(&cos_v[t * hd..(t + 1) * hd]);
            packed_rope[t * 2 * hd + hd..(t + 1) * 2 * hd].copy_from_slice(&sin_v[t * hd..(t + 1) * hd]);
        }
        let rope_buf = make_rw(dev, "ws.rope", (packed_rope.len() * 4) as u64)?;
        dev.queue.write_buffer(&rope_buf, 0, bytemuck::cast_slice(&packed_rope));

        let hb = (h * 4) as u64;
        let make3 = |pfx: &str| -> Result<[wgpu::Buffer; 3], String> {
            Ok([make_rw(dev, &format!("{pfx}.0"), hb)?, make_rw(dev, &format!("{pfx}.1"), hb)?, make_rw(dev, &format!("{pfx}.2"), hb)?])
        };

        Ok(Self {
            latent_h,
            latent_w,
            big_a,
            big_b,
            big_c,
            img_in_buf,
            x_buf,
            ctx_buf,
            norm_buf,
            q_buf,
            k_buf,
            v_buf,
            attn_buf,
            out_buf,
            rope_buf,
            mod_img_msa: make3("ws.m_imsa")?,
            mod_img_mlp: make3("ws.m_imlp")?,
            mod_txt_msa: make3("ws.m_tmsa")?,
            mod_txt_mlp: make3("ws.m_tmlp")?,
            mod_sng: make3("ws.m_sng")?,
            mod_final_shift: make_rw(dev, "ws.m_fs", hb)?,
            mod_final_scale: make_rw(dev, "ws.m_fc", hb)?,
        })
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Dispatch helpers

fn uniform_buf<T: Pod>(dev: &Dev, val: &T) -> wgpu::Buffer {
    dev.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(val),
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

fn dispatch_matmul_fp8(
    dev: &Dev,
    enc: &mut wgpu::CommandEncoder,
    x: &wgpu::Buffer,
    w: &GpuFp8Linear,
    aux: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
    m_flags: (u32, u32),
) {
    let (m, flags) = m_flags;
    let p = MatmulP { m, n: w.out_dim, k: w.in_dim, flags, scale: w.scale, zero: 0, pad0: 0, pad1: 0 };
    let ub = uniform_buf(dev, &p);
    let bg = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &dev.matmul_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: x.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: w.weight.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: aux.unwrap_or(&dev.dummy_ro).as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: y.as_entire_binding() },
        ],
    });
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
    pass.set_pipeline(&dev.matmul_fp8);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(m.div_ceil(128), w.out_dim.div_ceil(64), 1);
}

fn dispatch_matmul_f32(
    dev: &Dev,
    enc: &mut wgpu::CommandEncoder,
    x: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    aux: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
    shape: (u32, u32, u32, u32),
) {
    let (m, n, k, flags) = shape;
    let p = MatmulP { m, n, k, flags, scale: 1.0, zero: 0, pad0: 0, pad1: 0 };
    let ub = uniform_buf(dev, &p);
    let bg = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &dev.matmul_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: x.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: weight.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: aux.unwrap_or(&dev.dummy_ro).as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: y.as_entire_binding() },
        ],
    });
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
    pass.set_pipeline(&dev.matmul_f32);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(m.div_ceil(128), n.div_ceil(64), 1);
}

fn dispatch_attn(dev: &Dev, enc: &mut wgpu::CommandEncoder, qkv: [&wgpu::Buffer; 3], o: &wgpu::Buffer, shape: (u32, u32, u32)) -> Result<(), String> {
    let (tokens, num_heads, head_dim) = shape;
    let pipe = dev.attn_pipeline(head_dim)?;
    let acfg = attn_cfg_for_head_dim(head_dim)?;
    let bq = acfg.wg_size / acfg.lanes;
    let p = AttnP { tokens, hidden: num_heads * head_dim, num_heads, scale: 1.0 / (head_dim as f32).sqrt() };
    let ub = uniform_buf(dev, &p);
    let bg = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &dev.attn_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: qkv[0].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: qkv[1].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: qkv[2].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: o.as_entire_binding() },
        ],
    });
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
    pass.set_pipeline(&pipe);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(tokens.div_ceil(bq), num_heads, 1);
    Ok(())
}

fn dispatch_ops(
    dev: &Dev,
    enc: &mut wgpu::CommandEncoder,
    pipe: &wgpu::ComputePipeline,
    p: OpsP,
    srcs: [&wgpu::Buffer; 4],
    dsts: [&wgpu::Buffer; 3],
    wg: (u32, u32, u32),
) {
    let ub = uniform_buf(dev, &p);
    let bg = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &dev.ops_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: srcs[0].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: srcs[1].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: srcs[2].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: srcs[3].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: dsts[0].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: dsts[1].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: dsts[2].as_entire_binding() },
        ],
    });
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(wg.0, wg.1, wg.2);
}

fn dispatch_vae_conv(
    dev: &Dev,
    enc: &mut wgpu::CommandEncoder,
    src: &wgpu::Buffer,
    conv: &GpuConv2d,
    dst: &wgpu::Buffer,
    hw: (u32, u32),
    opts: (u32, u32, bool),
) -> (u32, u32) {
    let (in_h, in_w) = hw;
    let (stride, pad, residual) = opts;
    let (out_h, out_w) = if stride == 2 { (in_h / 2, in_w / 2) } else { (in_h, in_w) };
    let p = VaeConvP {
        in_h,
        in_w,
        in_c: conv.in_c_pad,
        out_h,
        out_w,
        out_c: conv.out_c,
        k: conv.k,
        stride,
        pad,
        residual: u32::from(residual),
        zero: 0,
        pad0: 0,
    };
    let ub = uniform_buf(dev, &p);
    let bg = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &dev.vae_conv_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: conv.weight.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: conv.bias.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: dst.as_entire_binding() },
        ],
    });
    let total_m = out_h * out_w;
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
    pass.set_pipeline(&dev.vae_conv);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(conv.out_c.div_ceil(64), total_m.div_ceil(64), 1);
    (out_h, out_w)
}

fn dispatch_vae_op(
    dev: &Dev,
    enc: &mut wgpu::CommandEncoder,
    pipe: &wgpu::ComputePipeline,
    p: VaeOpsP,
    srcs: [&wgpu::Buffer; 3],
    dst: &wgpu::Buffer,
    wg: (u32, u32),
) {
    let ub = uniform_buf(dev, &p);
    let bg = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &dev.vae_ops_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: srcs[0].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: srcs[1].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: srcs[2].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: dst.as_entire_binding() },
        ],
    });
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(wg.0, wg.1, 1);
}

fn flush_encoder(dev: &Dev, enc: wgpu::CommandEncoder) -> wgpu::CommandEncoder {
    // Submit as an independent command list (keeps each DX12 submission well under Windows' 2 s
    // TDR limit) without blocking CPU↔GPU synchronization so subsequent blocks stay pipelined.
    dev.queue.submit([enc.finish()]);
    dev.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
}

fn readback_f32(dev: &Dev, src: &wgpu::Buffer, count: usize) -> Result<Vec<f32>, String> {
    let bytes = (count * 4) as u64;
    let staging = dev.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("flux2_readback"),
        size: bytes.next_multiple_of(16).max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = dev.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, bytes);
    dev.queue.submit([enc.finish()]);

    let slice = staging.slice(..bytes);
    let done = Arc::new((Mutex::new(None::<Result<(), wgpu::BufferAsyncError>>), Condvar::new()));
    let done_cb = done.clone();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let (lock, cv) = &*done_cb;
        *lock.lock().unwrap_or_else(PoisonError::into_inner) = Some(res);
        cv.notify_one();
    });

    let deadline = std::time::Instant::now() + TIMEOUT;
    loop {
        let _ = dev.device.poll(wgpu::PollType::Poll);
        let (lock, cv) = &*done;
        let guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(res) = guard.as_ref() {
            res.clone().map_err(|e| format!("GPU readback map failed: {e}"))?;
            break;
        }
        let now = std::time::Instant::now();
        if now >= deadline {
            mark_broken("GPU pass timed out");
            return Err("GPU pass timed out".into());
        }
        let _ = cv.wait_timeout(guard, Duration::from_millis(4).min(deadline - now));
    }

    let view = slice.get_mapped_range().map_err(|e| format!("GPU readback range failed: {e}"))?;
    let floats: &[f32] = bytemuck::cast_slice(&view);
    let out = floats.to_vec();
    drop(view);
    staging.unmap();
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------------------------
// Flux2Accelerator (implements InpaintAccel)

/// Uploaded FLUX.2-klein-4B FP8 + VAE weights on the GPU, ready for repeated inpaint passes.
pub struct Flux2Accelerator {
    dev: &'static Dev,
    cfg: Flux2Config,
    prompt_ctx: wgpu::Buffer,
    img_in: GpuF32Linear,
    double_blocks: Vec<GpuDoubleBlock>,
    single_blocks: Vec<GpuSingleBlock>,
    final_linear: GpuF32Linear,
    vae: GpuVae,
    cpu_mod: CpuModWeights,
    ws: Mutex<Option<Workspace>>,
}

impl Flux2Accelerator {
    /// Upload `weights` to the GPU (FP8 weights stay 1 byte/weight in VRAM).
    pub fn new(weights: &Flux2Weights) -> Result<Self, String> {
        let dev = dev()?;
        let _work = crate::exit::enter().ok_or("LightCraft is closing")?;
        let scope = dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let cfg = weights.config;
        let h = cfg.hidden_dim;
        let m = cfg.mlp_hidden_dim;

        // Pre-compile the attention kernels for this config's head dims so compilation errors surface at load time.
        let _ = dev.attn_pipeline(cfg.head_dim as u32)?;
        let _ = dev.attn_pipeline(cfg.vae_channels[3] as u32)?;

        let mut up = Uploader::new(dev);
        let prompt_ctx = up.upload_f32("tf.prompt_ctx", &weights.prompt_ctx)?;
        let img_in = up.upload_f32_lin("tf.img_in", &weights.img_in)?;

        let mut double_blocks = Vec::with_capacity(weights.double_blocks.len());
        for (i, b) in weights.double_blocks.iter().enumerate() {
            double_blocks.push(upload_double_block(&mut up, i, b)?);
        }

        let mut single_blocks = Vec::with_capacity(weights.single_blocks.len());
        for (i, b) in weights.single_blocks.iter().enumerate() {
            single_blocks.push(upload_single_block(&mut up, i, b, h, m)?);
        }

        let final_linear = up.upload_f32_lin("tf.final", &weights.final_linear)?;
        let vae = up.upload_vae(&weights.vae)?;
        up.finish();

        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("GPU upload validation error: {err}"));
        }

        let cpu_mod = CpuModWeights {
            time_in_1: weights.time_in_1.clone(),
            time_in_2: weights.time_in_2.clone(),
            double_mod_img: weights.double_mod_img.clone(),
            double_mod_txt: weights.double_mod_txt.clone(),
            single_mod: weights.single_mod.clone(),
            final_mod_shift: weights.final_mod_shift.clone(),
            final_mod_scale: weights.final_mod_scale.clone(),
        };

        Ok(Self { dev, cfg, prompt_ctx, img_in, double_blocks, single_blocks, final_linear, vae, cpu_mod, ws: Mutex::new(None) })
    }

    fn ensure_ws<'a>(&self, guard: &'a mut Option<Workspace>, latent_h: usize, latent_w: usize) -> Result<&'a Workspace, String> {
        let rebuild = match guard.as_ref() {
            Some(ws) => ws.latent_h != latent_h || ws.latent_w != latent_w,
            None => true,
        };
        if rebuild {
            *guard = Some(Workspace::new(self.dev, self.cfg, latent_h, latent_w)?);
        }
        guard.as_ref().ok_or_else(|| "missing workspace".into())
    }

    fn run_vae_resnet(&self, enc: &mut wgpu::CommandEncoder, r: &GpuVaeResnet, cur_idx: &mut usize, bufs: [&wgpu::Buffer; 3], h: u32, w: u32) {
        let cur = *cur_idx;
        // Buffers 0 and 1 are sized for peak `H * W * ch[1]` (e.g. dec_up[3].resnets[0] norm1);
        // buffer 2 is sized for `H * W * ch[0]`. Keep full-res ch[1] intermediates in {0, 1}.
        let tmp1 = if cur == 0 { 1 } else { 0 };
        let tmp2 = if cur == 2 { 1 } else { 2 };
        let groups1 = (self.cfg.vae_groups as u32).min(r.norm1.c);
        dispatch_vae_op(
            self.dev,
            enc,
            &self.dev.vae_gn_silu,
            VaeOpsP { h, w, c: r.norm1.c, groups: groups1, flag: 1, zero: 0, eps: self.cfg.eps, pad: 0 },
            [bufs[cur], &r.norm1.weight, &r.norm1.bias],
            bufs[tmp1],
            (groups1, 1),
        );
        dispatch_vae_conv(self.dev, enc, bufs[tmp1], &r.conv1, bufs[tmp2], (h, w), (1, 1, false));
        let groups2 = (self.cfg.vae_groups as u32).min(r.norm2.c);
        dispatch_vae_op(
            self.dev,
            enc,
            &self.dev.vae_gn_silu,
            VaeOpsP { h, w, c: r.norm2.c, groups: groups2, flag: 1, zero: 0, eps: self.cfg.eps, pad: 0 },
            [bufs[tmp2], &r.norm2.weight, &r.norm2.bias],
            bufs[tmp1],
            (groups2, 1),
        );
        if let Some(sc) = &r.shortcut {
            dispatch_vae_conv(self.dev, enc, bufs[cur], sc, bufs[tmp2], (h, w), (1, 0, false));
            dispatch_vae_conv(self.dev, enc, bufs[tmp1], &r.conv2, bufs[tmp2], (h, w), (1, 1, true));
            *cur_idx = tmp2;
        } else {
            dispatch_vae_conv(self.dev, enc, bufs[tmp1], &r.conv2, bufs[cur], (h, w), (1, 1, true));
        }
    }

    fn run_vae_mid_attn(
        &self,
        enc: &mut wgpu::CommandEncoder,
        a: &GpuVaeAttn,
        x_buf: &wgpu::Buffer,
        tmp_buf: &wgpu::Buffer,
        ws: &Workspace,
        hw_dims: (u32, u32),
    ) -> Result<(), String> {
        let (h, w) = hw_dims;
        let c = a.group_norm.c;
        let hw = h * w;
        let groups = (self.cfg.vae_groups as u32).min(c);
        dispatch_vae_op(
            self.dev,
            enc,
            &self.dev.vae_gn_silu,
            VaeOpsP { h, w, c, groups, flag: 0, zero: 0, eps: self.cfg.eps, pad: 0 },
            [x_buf, &a.group_norm.weight, &a.group_norm.bias],
            tmp_buf,
            (groups, 1),
        );
        dispatch_matmul_f32(self.dev, enc, tmp_buf, &a.to_q.weight, Some(&a.to_q.bias), &ws.q_buf, (hw, c, c, 1));
        dispatch_matmul_f32(self.dev, enc, tmp_buf, &a.to_k.weight, Some(&a.to_k.bias), &ws.k_buf, (hw, c, c, 1));
        dispatch_matmul_f32(self.dev, enc, tmp_buf, &a.to_v.weight, Some(&a.to_v.bias), &ws.v_buf, (hw, c, c, 1));
        dispatch_attn(self.dev, enc, [&ws.q_buf, &ws.k_buf, &ws.v_buf], &ws.attn_buf, (hw, 1, c))?;
        // flags = 3 (bias + residual directly into x_buf)
        dispatch_matmul_f32(self.dev, enc, &ws.attn_buf, &a.to_out.weight, Some(&a.to_out.bias), x_buf, (hw, c, c, 3));
        Ok(())
    }
}

fn upload_double_block(up: &mut Uploader<'_>, i: usize, b: &DoubleBlockW) -> Result<GpuDoubleBlock, String> {
    let p = format!("db{i}");
    Ok(GpuDoubleBlock {
        img_q_norm: up.upload_f32(&format!("{p}.iqn"), &b.img_q_norm)?,
        img_k_norm: up.upload_f32(&format!("{p}.ikn"), &b.img_k_norm)?,
        img_qkv: up.upload_fp8(&format!("{p}.iqkv"), &b.img_qkv)?,
        img_proj: up.upload_fp8(&format!("{p}.iproj"), &b.img_proj)?,
        img_mlp_in: up.upload_fp8(&format!("{p}.imi"), &b.img_mlp_in)?,
        img_mlp_out: up.upload_fp8(&format!("{p}.imo"), &b.img_mlp_out)?,
        txt_q_norm: up.upload_f32(&format!("{p}.tqn"), &b.txt_q_norm)?,
        txt_k_norm: up.upload_f32(&format!("{p}.tkn"), &b.txt_k_norm)?,
        txt_qkv: up.upload_fp8(&format!("{p}.tqkv"), &b.txt_qkv)?,
        txt_proj: up.upload_fp8(&format!("{p}.tproj"), &b.txt_proj)?,
        txt_mlp_in: up.upload_fp8(&format!("{p}.tmi"), &b.txt_mlp_in)?,
        txt_mlp_out: up.upload_fp8(&format!("{p}.tmo"), &b.txt_mlp_out)?,
    })
}

fn upload_single_block(up: &mut Uploader<'_>, i: usize, b: &SingleBlockW, h: usize, m: usize) -> Result<GpuSingleBlock, String> {
    let p = format!("sb{i}");
    let qkv_bytes = 3 * h * h;
    let l1_qkv = up.upload_fp8_slice(&format!("{p}.l1q"), &b.linear1.weight[..qkv_bytes], b.linear1.weight_scale, 3 * h, h)?;
    let l1_mlp = up.upload_fp8_slice(&format!("{p}.l1m"), &b.linear1.weight[qkv_bytes..], b.linear1.weight_scale, 2 * m, h)?;
    Ok(GpuSingleBlock {
        q_norm: up.upload_f32(&format!("{p}.qn"), &b.q_norm)?,
        k_norm: up.upload_f32(&format!("{p}.kn"), &b.k_norm)?,
        l1_qkv,
        l1_mlp,
        linear2: up.upload_fp8(&format!("{p}.l2"), &b.linear2)?,
    })
}

impl InpaintAccel for Flux2Accelerator {
    fn vae_encode(&self, rgb_chw: &[f32], width: usize, height: usize) -> Result<Vec<f32>, String> {
        if let Some(why) = broken_reason() {
            return Err(why);
        }
        let _work = crate::exit::enter().ok_or("LightCraft is closing")?;
        let (lh, lw) = (height / 16, width / 16);
        let mut ws_guard = self.ws.lock().unwrap_or_else(PoisonError::into_inner);
        let ws = self.ensure_ws(&mut ws_guard, lh, lw)?;

        let scope = self.dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
        self.dev.queue.write_buffer(&ws.out_buf, 0, bytemuck::cast_slice(rgb_chw));

        let mut enc = self.dev.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let (mut cur_h, mut cur_w) = (height as u32, width as u32);
        // CHW [3, H, W] -> NHWC [H, W, 4] in big_b, then enc_conv_in -> big_a
        dispatch_vae_op(
            self.dev,
            &mut enc,
            &self.dev.vae_chw3_to_nhwc4,
            VaeOpsP { h: cur_h, w: cur_w, c: 4, groups: 1, flag: 0, zero: 0, eps: 0.0, pad: 0 },
            [&ws.out_buf, &self.dev.dummy_ro, &self.dev.dummy_ro],
            &ws.big_b,
            ((cur_h * cur_w).div_ceil(256), 1),
        );
        dispatch_vae_conv(self.dev, &mut enc, &ws.big_b, &self.vae.enc_conv_in, &ws.big_a, (cur_h, cur_w), (1, 1, false));

        let bufs = [&ws.big_a, &ws.big_b, &ws.big_c];
        let mut cur = 0usize;
        for blk in &self.vae.enc_down {
            for r in &blk.resnets {
                self.run_vae_resnet(&mut enc, r, &mut cur, bufs, cur_h, cur_w);
            }
            if let Some(ds) = &blk.downsample {
                let next = (cur + 1) % 3;
                (cur_h, cur_w) = dispatch_vae_conv(self.dev, &mut enc, bufs[cur], ds, bufs[next], (cur_h, cur_w), (2, 0, false));
                cur = next;
            }
            enc = flush_encoder(self.dev, enc);
        }

        self.run_vae_resnet(&mut enc, &self.vae.enc_mid_res0, &mut cur, bufs, cur_h, cur_w);
        self.run_vae_mid_attn(&mut enc, &self.vae.enc_mid_attn, bufs[cur], bufs[(cur + 1) % 3], ws, (cur_h, cur_w))?;
        self.run_vae_resnet(&mut enc, &self.vae.enc_mid_res1, &mut cur, bufs, cur_h, cur_w);

        let next = (cur + 1) % 3;
        let next2 = (cur + 2) % 3;
        let g_out = (self.cfg.vae_groups as u32).min(self.vae.enc_norm_out.c);
        dispatch_vae_op(
            self.dev,
            &mut enc,
            &self.dev.vae_gn_silu,
            VaeOpsP { h: cur_h, w: cur_w, c: self.vae.enc_norm_out.c, groups: g_out, flag: 1, zero: 0, eps: self.cfg.eps, pad: 0 },
            [bufs[cur], &self.vae.enc_norm_out.weight, &self.vae.enc_norm_out.bias],
            bufs[next],
            (g_out, 1),
        );
        dispatch_vae_conv(self.dev, &mut enc, bufs[next], &self.vae.enc_conv_out, bufs[next2], (cur_h, cur_w), (1, 1, false));
        dispatch_vae_conv(self.dev, &mut enc, bufs[next2], &self.vae.quant_conv, bufs[next], (cur_h, cur_w), (1, 0, false));

        let total_lat = (lh * lw * self.cfg.in_channels) as u32;
        dispatch_vae_op(
            self.dev,
            &mut enc,
            &self.dev.vae_patchify,
            VaeOpsP { h: lh as u32, w: lw as u32, c: self.cfg.vae_latent_ch as u32, groups: 1, flag: 0, zero: 0, eps: 0.0, pad: 0 },
            [bufs[next], &self.vae.bn_mean, &self.vae.bn_std],
            &ws.out_buf,
            (total_lat.div_ceil(256), 1),
        );
        self.dev.queue.submit([enc.finish()]);

        if let Some(err) = pollster::block_on(scope.pop()) {
            mark_broken(&format!("vae_encode validation error: {err}"));
            return Err(format!("vae_encode validation error: {err}"));
        }
        readback_f32(self.dev, &ws.out_buf, total_lat as usize)
    }

    fn transformer_step(&self, img_tokens: &[f32], latent_h: usize, latent_w: usize, sigma: f32) -> Result<Vec<f32>, String> {
        if let Some(why) = broken_reason() {
            return Err(why);
        }
        let _work = crate::exit::enter().ok_or("LightCraft is closing")?;
        let cfg = self.cfg;
        let h = cfg.hidden_dim as u32;
        let m = cfg.mlp_hidden_dim as u32;
        let nh = cfg.num_heads as u32;
        let hd = cfg.head_dim as u32;
        let n_txt = cfg.text_seq_len as u32;
        let n_lat = (latent_h * latent_w) as u32;
        let n_img = 2 * n_lat;
        let seq = n_txt + n_img;

        // Compute tiny M=1 timestep & shared modulations on CPU (~3 ms).
        let mods = self.cpu_mod.compute(cfg, sigma);

        let mut ws_guard = self.ws.lock().unwrap_or_else(PoisonError::into_inner);
        let ws = self.ensure_ws(&mut ws_guard, latent_h, latent_w)?;

        let scope = self.dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
        // Upload step inputs & modulations.
        self.dev.queue.write_buffer(&ws.img_in_buf, 0, bytemuck::cast_slice(img_tokens));
        for i in 0..3 {
            self.dev.queue.write_buffer(&ws.mod_img_msa[i], 0, bytemuck::cast_slice(&mods.img_msa[i]));
            self.dev.queue.write_buffer(&ws.mod_img_mlp[i], 0, bytemuck::cast_slice(&mods.img_mlp[i]));
            self.dev.queue.write_buffer(&ws.mod_txt_msa[i], 0, bytemuck::cast_slice(&mods.txt_msa[i]));
            self.dev.queue.write_buffer(&ws.mod_txt_mlp[i], 0, bytemuck::cast_slice(&mods.txt_mlp[i]));
            self.dev.queue.write_buffer(&ws.mod_sng[i], 0, bytemuck::cast_slice(&mods.sng[i]));
        }
        self.dev.queue.write_buffer(&ws.mod_final_shift, 0, bytemuck::cast_slice(&mods.final_shift));
        self.dev.queue.write_buffer(&ws.mod_final_scale, 0, bytemuck::cast_slice(&mods.final_scale));

        let mut enc = self.dev.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let dr = &self.dev.dummy_ro;
        let dw = &self.dev.dummy_rw;

        // Copy pre-projected prompt context into `ws.ctx_buf`, embed image tokens into `ws.x_buf` (rows 0..n_img).
        enc.copy_buffer_to_buffer(&self.prompt_ctx, 0, &ws.ctx_buf, 0, u64::from(n_txt * h) * 4);
        dispatch_matmul_f32(self.dev, &mut enc, &ws.img_in_buf, &self.img_in.weight, None, &ws.x_buf, (n_img, h, cfg.in_channels as u32, 0));

        // 5 double-stream blocks (hidden lives in `ws.x_buf[0..n_img]`, ctx in `ws.ctx_buf[0..n_txt]`).
        for (bi, blk) in self.double_blocks.iter().enumerate() {
            // Image QKV -> Q/K/V at token offset n_txt
            dispatch_ops(
                self.dev,
                &mut enc,
                &self.dev.op_layernorm_mod,
                OpsP { a: n_img, b: h, c: 0, d: 0, e: 0, f: 0, eps: cfg.eps, zero: 0 },
                [&ws.x_buf, &ws.mod_img_msa[0], &ws.mod_img_msa[1], dr],
                [&ws.norm_buf, dw, dw],
                (n_img, 1, 1),
            );
            dispatch_matmul_fp8(self.dev, &mut enc, &ws.norm_buf, &blk.img_qkv, None, &ws.big_a, (n_img, 0));
            dispatch_ops(
                self.dev,
                &mut enc,
                &self.dev.op_qkv_norm_rope,
                OpsP { a: n_img, b: nh, c: hd, d: n_txt, e: seq, f: 0, eps: cfg.eps, zero: 0 },
                [&ws.big_a, &blk.img_q_norm, &blk.img_k_norm, &ws.rope_buf],
                [&ws.q_buf, &ws.k_buf, &ws.v_buf],
                (n_img, nh, 1),
            );

            // Text QKV -> Q/K/V at token offset 0
            dispatch_ops(
                self.dev,
                &mut enc,
                &self.dev.op_layernorm_mod,
                OpsP { a: n_txt, b: h, c: 0, d: 0, e: 0, f: 0, eps: cfg.eps, zero: 0 },
                [&ws.ctx_buf, &ws.mod_txt_msa[0], &ws.mod_txt_msa[1], dr],
                [&ws.norm_buf, dw, dw],
                (n_txt, 1, 1),
            );
            dispatch_matmul_fp8(self.dev, &mut enc, &ws.norm_buf, &blk.txt_qkv, None, &ws.big_a, (n_txt, 0));
            dispatch_ops(
                self.dev,
                &mut enc,
                &self.dev.op_qkv_norm_rope,
                OpsP { a: n_txt, b: nh, c: hd, d: 0, e: seq, f: 0, eps: cfg.eps, zero: 0 },
                [&ws.big_a, &blk.txt_q_norm, &blk.txt_k_norm, &ws.rope_buf],
                [&ws.q_buf, &ws.k_buf, &ws.v_buf],
                (n_txt, nh, 1),
            );

            // Joint attention over all `seq = n_txt + n_img` tokens -> `ws.attn_buf`
            dispatch_attn(self.dev, &mut enc, [&ws.q_buf, &ws.k_buf, &ws.v_buf], &ws.attn_buf, (seq, nh, hd))?;

            // Image attention projection + gated residual into `ws.x_buf` (copy img slice to `ws.norm_buf`)
            enc.copy_buffer_to_buffer(&ws.attn_buf, u64::from(n_txt * h) * 4, &ws.norm_buf, 0, u64::from(n_img * h) * 4);
            dispatch_matmul_fp8(self.dev, &mut enc, &ws.norm_buf, &blk.img_proj, Some(&ws.mod_img_msa[2]), &ws.x_buf, (n_img, 4));

            // Image MLP + gated residual into `ws.x_buf`
            dispatch_ops(
                self.dev,
                &mut enc,
                &self.dev.op_layernorm_mod,
                OpsP { a: n_img, b: h, c: 0, d: 0, e: 0, f: 0, eps: cfg.eps, zero: 0 },
                [&ws.x_buf, &ws.mod_img_mlp[0], &ws.mod_img_mlp[1], dr],
                [&ws.norm_buf, dw, dw],
                (n_img, 1, 1),
            );
            dispatch_matmul_fp8(self.dev, &mut enc, &ws.norm_buf, &blk.img_mlp_in, None, &ws.big_a, (n_img, 0));
            dispatch_ops(
                self.dev,
                &mut enc,
                &self.dev.op_swiglu,
                OpsP { a: n_img, b: m, c: m, d: 0, e: 0, f: 0, eps: 0.0, zero: 0 },
                [&ws.big_a, dr, dr, dr],
                [&ws.big_b, dw, dw],
                ((m.div_ceil(256)), n_img, 1),
            );
            dispatch_matmul_fp8(self.dev, &mut enc, &ws.big_b, &blk.img_mlp_out, Some(&ws.mod_img_mlp[2]), &ws.x_buf, (n_img, 4));

            // Text attention projection + gated residual into `ws.ctx_buf` (`ws.attn_buf` starts at txt row 0!)
            dispatch_matmul_fp8(self.dev, &mut enc, &ws.attn_buf, &blk.txt_proj, Some(&ws.mod_txt_msa[2]), &ws.ctx_buf, (n_txt, 4));

            // Text MLP + gated residual into `ws.ctx_buf`
            dispatch_ops(
                self.dev,
                &mut enc,
                &self.dev.op_layernorm_mod,
                OpsP { a: n_txt, b: h, c: 0, d: 0, e: 0, f: 0, eps: cfg.eps, zero: 0 },
                [&ws.ctx_buf, &ws.mod_txt_mlp[0], &ws.mod_txt_mlp[1], dr],
                [&ws.norm_buf, dw, dw],
                (n_txt, 1, 1),
            );
            dispatch_matmul_fp8(self.dev, &mut enc, &ws.norm_buf, &blk.txt_mlp_in, None, &ws.big_a, (n_txt, 0));
            dispatch_ops(
                self.dev,
                &mut enc,
                &self.dev.op_swiglu,
                OpsP { a: n_txt, b: m, c: m, d: 0, e: 0, f: 0, eps: 0.0, zero: 0 },
                [&ws.big_a, dr, dr, dr],
                [&ws.big_b, dw, dw],
                (m.div_ceil(256), n_txt, 1),
            );
            dispatch_matmul_fp8(self.dev, &mut enc, &ws.big_b, &blk.txt_mlp_out, Some(&ws.mod_txt_mlp[2]), &ws.ctx_buf, (n_txt, 4));

            if bi % 4 == 3 {
                enc = flush_encoder(self.dev, enc);
            }
        }

        // Concatenate `[ctx, hidden]` into `ws.x_buf[0..seq]` (copy hidden to `ws.norm_buf` first so no overlap).
        enc.copy_buffer_to_buffer(&ws.x_buf, 0, &ws.norm_buf, 0, u64::from(n_img * h) * 4);
        enc.copy_buffer_to_buffer(&ws.ctx_buf, 0, &ws.x_buf, 0, u64::from(n_txt * h) * 4);
        enc.copy_buffer_to_buffer(&ws.norm_buf, 0, &ws.x_buf, u64::from(n_txt * h) * 4, u64::from(n_img * h) * 4);

        // 20 single-stream blocks
        for (bi, blk) in self.single_blocks.iter().enumerate() {
            dispatch_ops(
                self.dev,
                &mut enc,
                &self.dev.op_layernorm_mod,
                OpsP { a: seq, b: h, c: 0, d: 0, e: 0, f: 0, eps: cfg.eps, zero: 0 },
                [&ws.x_buf, &ws.mod_sng[0], &ws.mod_sng[1], dr],
                [&ws.norm_buf, dw, dw],
                (seq, 1, 1),
            );
            // QKV half of linear1 -> Q/K/V -> MHA -> copy into fused[:, 0..H] (`ws.big_b`)
            dispatch_matmul_fp8(self.dev, &mut enc, &ws.norm_buf, &blk.l1_qkv, None, &ws.big_a, (seq, 0));
            dispatch_ops(
                self.dev,
                &mut enc,
                &self.dev.op_qkv_norm_rope,
                OpsP { a: seq, b: nh, c: hd, d: 0, e: seq, f: 0, eps: cfg.eps, zero: 0 },
                [&ws.big_a, &blk.q_norm, &blk.k_norm, &ws.rope_buf],
                [&ws.q_buf, &ws.k_buf, &ws.v_buf],
                (seq, nh, 1),
            );
            dispatch_attn(self.dev, &mut enc, [&ws.q_buf, &ws.k_buf, &ws.v_buf], &ws.attn_buf, (seq, nh, hd))?;
            dispatch_ops(
                self.dev,
                &mut enc,
                &self.dev.op_copy_2d,
                OpsP { a: seq, b: h, c: h, d: 0, e: h + m, f: 0, eps: 0.0, zero: 0 },
                [&ws.attn_buf, dr, dr, dr],
                [&ws.big_b, dw, dw],
                (h.div_ceil(256), seq, 1),
            );

            // MLP half of linear1 -> SwiGLU directly into fused[:, H..H+M] (`ws.big_b`)
            dispatch_matmul_fp8(self.dev, &mut enc, &ws.norm_buf, &blk.l1_mlp, None, &ws.big_a, (seq, 0));
            dispatch_ops(
                self.dev,
                &mut enc,
                &self.dev.op_swiglu,
                OpsP { a: seq, b: m, c: h + m, d: h, e: 0, f: 0, eps: 0.0, zero: 0 },
                [&ws.big_a, dr, dr, dr],
                [&ws.big_b, dw, dw],
                (m.div_ceil(256), seq, 1),
            );

            // linear2 + gated residual into `ws.x_buf`
            dispatch_matmul_fp8(self.dev, &mut enc, &ws.big_b, &blk.linear2, Some(&ws.mod_sng[2]), &ws.x_buf, (seq, 4));

            if bi % 4 == 3 {
                enc = flush_encoder(self.dev, enc);
            }
        }

        // Final AdaLayerNormContinuous + linear on the first `n_lat` image tokens (`x[n_txt .. n_txt + n_lat]`)
        dispatch_ops(
            self.dev,
            &mut enc,
            &self.dev.op_layernorm_mod,
            OpsP { a: n_lat, b: h, c: n_txt, d: 0, e: 0, f: 0, eps: cfg.eps, zero: 0 },
            [&ws.x_buf, &ws.mod_final_shift, &ws.mod_final_scale, dr],
            [&ws.norm_buf, dw, dw],
            (n_lat, 1, 1),
        );
        dispatch_matmul_f32(self.dev, &mut enc, &ws.norm_buf, &self.final_linear.weight, None, &ws.out_buf, (n_lat, cfg.in_channels as u32, h, 0));
        self.dev.queue.submit([enc.finish()]);

        if let Some(err) = pollster::block_on(scope.pop()) {
            mark_broken(&format!("transformer_step validation error: {err}"));
            return Err(format!("transformer_step validation error: {err}"));
        }
        readback_f32(self.dev, &ws.out_buf, (n_lat as usize) * cfg.in_channels)
    }

    fn vae_decode(&self, latents: &[f32], latent_h: usize, latent_w: usize) -> Result<Vec<f32>, String> {
        if let Some(why) = broken_reason() {
            return Err(why);
        }
        let _work = crate::exit::enter().ok_or("LightCraft is closing")?;
        let mut ws_guard = self.ws.lock().unwrap_or_else(PoisonError::into_inner);
        let ws = self.ensure_ws(&mut ws_guard, latent_h, latent_w)?;

        let scope = self.dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
        self.dev.queue.write_buffer(&ws.out_buf, 0, bytemuck::cast_slice(latents));

        let mut enc = self.dev.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let (mut cur_h, mut cur_w) = ((latent_h * 2) as u32, (latent_w * 2) as u32);
        let lch = self.cfg.vae_latent_ch as u32;

        // BN denorm + unpatchify 2x2 -> NHWC [2*lh, 2*lw, lch] in big_b
        dispatch_vae_op(
            self.dev,
            &mut enc,
            &self.dev.vae_unpatchify,
            VaeOpsP { h: latent_h as u32, w: latent_w as u32, c: lch, groups: 1, flag: 0, zero: 0, eps: 0.0, pad: 0 },
            [&ws.out_buf, &self.vae.bn_mean, &self.vae.bn_std],
            &ws.big_b,
            ((cur_h * cur_w * lch).div_ceil(256), 1),
        );
        dispatch_vae_conv(self.dev, &mut enc, &ws.big_b, &self.vae.post_quant_conv, &ws.big_c, (cur_h, cur_w), (1, 0, false));
        dispatch_vae_conv(self.dev, &mut enc, &ws.big_c, &self.vae.dec_conv_in, &ws.big_a, (cur_h, cur_w), (1, 1, false));

        let bufs = [&ws.big_a, &ws.big_b, &ws.big_c];
        let mut cur = 0usize;
        self.run_vae_resnet(&mut enc, &self.vae.dec_mid_res0, &mut cur, bufs, cur_h, cur_w);
        self.run_vae_mid_attn(&mut enc, &self.vae.dec_mid_attn, bufs[cur], bufs[(cur + 1) % 3], ws, (cur_h, cur_w))?;
        self.run_vae_resnet(&mut enc, &self.vae.dec_mid_res1, &mut cur, bufs, cur_h, cur_w);
        enc = flush_encoder(self.dev, enc);

        for blk in &self.vae.dec_up {
            for r in &blk.resnets {
                self.run_vae_resnet(&mut enc, r, &mut cur, bufs, cur_h, cur_w);
            }
            if let Some(us) = &blk.upsample {
                let next = if cur == 0 { 1 } else { 0 };
                let next2 = 1 - next;
                let out_h = cur_h * 2;
                let out_w = cur_w * 2;
                let c = us.out_c;
                dispatch_vae_op(
                    self.dev,
                    &mut enc,
                    &self.dev.vae_upsample,
                    VaeOpsP { h: cur_h, w: cur_w, c, groups: 1, flag: 0, zero: 0, eps: 0.0, pad: 0 },
                    [bufs[cur], &self.dev.dummy_ro, &self.dev.dummy_ro],
                    bufs[next],
                    ((out_w * c).div_ceil(256), out_h),
                );
                (cur_h, cur_w) = dispatch_vae_conv(self.dev, &mut enc, bufs[next], us, bufs[next2], (out_h, out_w), (1, 1, false));
                cur = next2;
            }
            enc = flush_encoder(self.dev, enc);
        }

        let next = (cur + 1) % 3;
        let next2 = (cur + 2) % 3;
        let g_out = (self.cfg.vae_groups as u32).min(self.vae.dec_norm_out.c);
        dispatch_vae_op(
            self.dev,
            &mut enc,
            &self.dev.vae_gn_silu,
            VaeOpsP { h: cur_h, w: cur_w, c: self.vae.dec_norm_out.c, groups: g_out, flag: 1, zero: 0, eps: self.cfg.eps, pad: 0 },
            [bufs[cur], &self.vae.dec_norm_out.weight, &self.vae.dec_norm_out.bias],
            bufs[next],
            (g_out, 1),
        );
        dispatch_vae_conv(self.dev, &mut enc, bufs[next], &self.vae.dec_conv_out, bufs[next2], (cur_h, cur_w), (1, 1, false));
        dispatch_vae_op(
            self.dev,
            &mut enc,
            &self.dev.vae_nhwc3_to_chw3,
            VaeOpsP { h: cur_h, w: cur_w, c: 3, groups: 1, flag: 0, zero: 0, eps: 0.0, pad: 0 },
            [bufs[next2], &self.dev.dummy_ro, &self.dev.dummy_ro],
            &ws.out_buf,
            ((cur_h * cur_w).div_ceil(256), 1),
        );
        self.dev.queue.submit([enc.finish()]);

        if let Some(err) = pollster::block_on(scope.pop()) {
            mark_broken(&format!("vae_decode validation error: {err}"));
            return Err(format!("vae_decode validation error: {err}"));
        }
        readback_f32(self.dev, &ws.out_buf, 3 * (cur_h as usize) * (cur_w as usize))
    }

    fn device(&self) -> String {
        format!("{} ({:?})", self.dev.info.name, self.dev.info.backend)
    }

    fn closing(&self) -> bool {
        crate::shutting_down()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use lightcraft_ai_inpaint::transformer::Flux2Transformer;
    use lightcraft_ai_inpaint::vae::Flux2Vae;
    use lightcraft_ai_inpaint::weights::synthetic_weights;
    use lightcraft_ai_inpaint::{Device, Flux2Config, Flux2Klein, InpaintAccel, InpaintProvider, InpaintRequest};

    use super::Flux2Accelerator;

    #[test]
    fn gpu_matches_candle_cpu_on_tiny_flux2() {
        let _guard = crate::DEVICE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let weights = Arc::new(synthetic_weights(Flux2Config::TINY_TEST, 17));
        let accel = match Flux2Accelerator::new(&weights) {
            Ok(a) => a,
            Err(why) => {
                eprintln!("skipping GPU test: {why}");
                return;
            }
        };

        let (width, height) = (32, 32);
        let (lh, lw) = (height / 16, width / 16);
        let hw = width * height;
        let rgb_neg1_1: Vec<f32> = (0..3 * hw).map(|i| ((i % 73) as f32 / 73.0) * 2.0 - 1.0).collect();

        // 1. VAE encode equivalence
        let cpu_vae = Flux2Vae::new(weights.config, weights.vae.clone(), Device::Cpu);
        let cpu_lat = cpu_vae.encode(&rgb_neg1_1, width, height).unwrap();
        let gpu_lat = accel.vae_encode(&rgb_neg1_1, width, height).unwrap();
        let max_enc = cpu_lat.iter().zip(&gpu_lat).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_enc < 1e-3, "VAE encode GPU vs CPU max diff {max_enc} >= 1e-3");

        // 2. Transformer step equivalence
        let mut combined = vec![0.0f32; 2 * cpu_lat.len()];
        for (i, v) in combined[..cpu_lat.len()].iter_mut().enumerate() {
            *v = ((i % 41) as f32 / 41.0) - 0.5;
        }
        combined[cpu_lat.len()..].copy_from_slice(&cpu_lat);
        let cpu_tf = Flux2Transformer::new(weights.clone(), Device::Cpu);
        let cpu_v = cpu_tf.step(&combined, lh, lw, 0.75).unwrap();
        let gpu_v = accel.transformer_step(&combined, lh, lw, 0.75).unwrap();
        let max_tf = cpu_v.iter().zip(&gpu_v).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_tf < 1e-3, "Transformer step GPU vs CPU max diff {max_tf} >= 1e-3");

        // 3. VAE decode equivalence
        let cpu_dec = cpu_vae.decode(&cpu_lat, lh, lw).unwrap();
        let gpu_dec = accel.vae_decode(&cpu_lat, lh, lw).unwrap();
        let max_dec = cpu_dec.iter().zip(&gpu_dec).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_dec < 1e-3, "VAE decode GPU vs CPU max diff {max_dec} >= 1e-3");

        // 4. Full end-to-end Flux2Klein GPU vs CPU pass
        let rgb_0_1: Vec<f32> = rgb_neg1_1.iter().map(|v| v * 0.5 + 0.5).collect();
        let mut mask = vec![0.0f32; hw];
        for y in 8..24 {
            for x in 8..24 {
                mask[y * width + x] = 1.0;
            }
        }
        let req = InpaintRequest { rgb_chw: &rgb_0_1, mask: &mask, width, height, seed: Some(99), on_progress: None };
        let cpu_model = Flux2Klein::from_weights(weights.clone(), Device::Cpu).with_steps(2);
        let gpu_model = Flux2Klein::load_accelerated(weights.config, Box::new(accel), None, None).with_steps(2);
        let out_cpu = cpu_model.inpaint(&req).unwrap();
        let out_gpu = gpu_model.inpaint(&req).unwrap();
        assert!(gpu_model.fallback_reason().is_none(), "unexpected GPU fallback: {:?}", gpu_model.fallback_reason());
        let max_e2e = out_cpu.rgb_chw.iter().zip(&out_gpu.rgb_chw).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_e2e < 2e-3, "E2E GPU vs CPU max diff {max_e2e} >= 2e-3");
    }
}
