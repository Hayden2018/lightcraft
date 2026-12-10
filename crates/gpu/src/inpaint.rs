//! Big-LaMa (`FFCResNetGenerator`) on the GPU via `wgpu` WGSL compute kernels.
//!
//! Implements [`lightcraft_ai_inpaint::InpaintAccel`] on Windows DX12, Linux Vulkan, and macOS
//! Metal with its own `wgpu::Device`, crash sentinel (`backend::with_init_marker`), shutdown gate
//! (`exit::enter()`), per-pass timeout, and automatic CPU fallback on any device error.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use bytemuck::{Pod, Zeroable};
use lightcraft_ai_inpaint::{FoldedConv, FoldedConvTranspose, FoldedFfc, FoldedLama, InpaintAccel, LamaConfig};
use wgpu::util::DeviceExt;

/// Longest wait for one GPU inpaint pass before giving up on the device.
const TIMEOUT: Duration = Duration::from_secs(60);

// ---------------------------------------------------------------------------------------------------------------------
// Device singleton

struct Dev {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    limits: wgpu::Limits,
    conv_layout: wgpu::BindGroupLayout,
    conv_pl: wgpu::PipelineLayout,
    conv_t_layout: wgpu::BindGroupLayout,
    conv_t_pl: wgpu::PipelineLayout,
    fft_layout: wgpu::BindGroupLayout,
    ops_layout: wgpu::BindGroupLayout,
    conv_pipes: Mutex<HashMap<(u32, u32, u32), wgpu::ComputePipeline>>,
    conv_t_pipes: Mutex<HashMap<(u32, u32, u32), wgpu::ComputePipeline>>,
    fft_rfft_rows: wgpu::ComputePipeline,
    fft_rfft_cols: wgpu::ComputePipeline,
    fft_irfft_cols: wgpu::ComputePipeline,
    fft_irfft_rows_add: wgpu::ComputePipeline,
    op_chw4_to_nhwc4: wgpu::ComputePipeline,
    op_nhwc4_to_chw3: wgpu::ComputePipeline,
    op_concat_nhwc: wgpu::ComputePipeline,
    dummy: wgpu::Buffer,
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
        // Every kernel writes all live workgroup memory elements before reading them; skipping
        // zero-init prevents DX12 FXC /O3 from unrolling 2048-element zero loops (~55 s stall).
        compilation_options: wgpu::PipelineCompilationOptions { zero_initialize_workgroup_memory: false, ..Default::default() },
        cache: None,
    })
}

fn make_pipeline(device: &wgpu::Device, pl: &wgpu::PipelineLayout, label: &str, source: &str, entry_point: &str) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(source.into()) });
    make_pipeline_from(device, pl, label, &module, entry_point)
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
        return Err(format!("{} is too limited for the AI Remove kernels", info.name));
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("lightcraft-inpaint"),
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

    let conv_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("lama_conv"),
        entries: &[
            bgl_entry(0, Uniform),
            bgl_entry(1, Storage { read_only: true }),
            bgl_entry(2, Storage { read_only: true }),
            bgl_entry(3, Storage { read_only: true }),
            bgl_entry(4, Storage { read_only: true }),
            bgl_entry(5, Storage { read_only: true }),
            bgl_entry(6, Storage { read_only: true }),
            bgl_entry(7, Storage { read_only: false }),
        ],
    });
    let conv_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("lama_conv_pl"),
        bind_group_layouts: &[Some(&conv_layout)],
        immediate_size: 0,
    });

    let conv_t_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("lama_conv_t"),
        entries: &[
            bgl_entry(0, Uniform),
            bgl_entry(1, Storage { read_only: true }),
            bgl_entry(2, Storage { read_only: true }),
            bgl_entry(3, Storage { read_only: true }),
            bgl_entry(4, Storage { read_only: false }),
        ],
    });
    let conv_t_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("lama_conv_t_pl"),
        bind_group_layouts: &[Some(&conv_t_layout)],
        immediate_size: 0,
    });

    let fft_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("lama_fft"),
        entries: &[
            bgl_entry(0, Uniform),
            bgl_entry(1, Storage { read_only: true }),
            bgl_entry(2, Storage { read_only: true }),
            bgl_entry(3, Storage { read_only: false }),
        ],
    });
    let fft_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("lama_fft_pl"),
        bind_group_layouts: &[Some(&fft_layout)],
        immediate_size: 0,
    });

    let ops_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("lama_ops"),
        entries: &[
            bgl_entry(0, Uniform),
            bgl_entry(1, Storage { read_only: true }),
            bgl_entry(2, Storage { read_only: true }),
            bgl_entry(3, Storage { read_only: false }),
        ],
    });
    let ops_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("lama_ops_pl"),
        bind_group_layouts: &[Some(&ops_layout)],
        immediate_size: 0,
    });

    let fft_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lama_fft"),
        source: wgpu::ShaderSource::Wgsl(include_str!("wgsl/lama_fft.wgsl").into()),
    });
    let ops_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lama_ops"),
        source: wgpu::ShaderSource::Wgsl(include_str!("wgsl/lama_ops.wgsl").into()),
    });
    let fft_rfft_rows = make_pipeline_from(&device, &fft_pl, "lama_rfft_rows", &fft_mod, "rfft_rows");
    let fft_rfft_cols = make_pipeline_from(&device, &fft_pl, "lama_rfft_cols", &fft_mod, "rfft_cols");
    let fft_irfft_cols = make_pipeline_from(&device, &fft_pl, "lama_irfft_cols", &fft_mod, "irfft_cols");
    let fft_irfft_rows_add = make_pipeline_from(&device, &fft_pl, "lama_irfft_rows_add", &fft_mod, "irfft_rows_add");
    let op_chw4_to_nhwc4 = make_pipeline_from(&device, &ops_pl, "lama_chw4_to_nhwc4", &ops_mod, "chw4_to_nhwc4");
    let op_nhwc4_to_chw3 = make_pipeline_from(&device, &ops_pl, "lama_nhwc4_to_chw3", &ops_mod, "nhwc4_to_chw3");
    let op_concat_nhwc = make_pipeline_from(&device, &ops_pl, "lama_concat_nhwc", &ops_mod, "concat_nhwc");

    if let Some(err) = pollster::block_on(scope.pop()) {
        return Err(format!("{}: shader compilation failed ({err})", info.name));
    }

    let dummy = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lama_dummy"),
        contents: bytemuck::cast_slice(&[0.0f32; 4]),
        usage: wgpu::BufferUsages::STORAGE,
    });

    log::info!("gpu (inpaint): {} ({:?})", info.name, info.backend);
    Ok(Dev {
        device,
        queue,
        info,
        limits,
        conv_layout,
        conv_pl,
        conv_t_layout,
        conv_t_pl,
        fft_layout,
        ops_layout,
        conv_pipes: Mutex::new(HashMap::new()),
        conv_t_pipes: Mutex::new(HashMap::new()),
        fft_rfft_rows,
        fft_rfft_cols,
        fft_irfft_cols,
        fft_irfft_rows_add,
        op_chw4_to_nhwc4,
        op_nhwc4_to_chw3,
        op_concat_nhwc,
        dummy,
    })
}

impl Dev {
    fn conv_pipeline(&self, bm: u32, bn: u32, bk: u32) -> Result<wgpu::ComputePipeline, String> {
        let mut map = self.conv_pipes.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(p) = map.get(&(bm, bn, bk)) {
            return Ok(p.clone());
        }
        let b_vecs = bk * (bn / 4);
        let src = include_str!("wgsl/lama_conv.wgsl")
            .replace("{{BM}}", &bm.to_string())
            .replace("{{BN}}", &bn.to_string())
            .replace("{{BK}}", &bk.to_string())
            .replace("{{B_VECS}}", &b_vecs.to_string());
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let p = make_pipeline(&self.device, &self.conv_pl, &format!("lama_conv_{bm}x{bn}x{bk}"), &src, "main");
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("conv shader ({bm}x{bn}x{bk}) failed: {err}"));
        }
        map.insert((bm, bn, bk), p.clone());
        Ok(p)
    }

    fn conv_t_pipeline(&self, bm: u32, bn: u32, bk: u32) -> Result<wgpu::ComputePipeline, String> {
        let mut map = self.conv_t_pipes.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(p) = map.get(&(bm, bn, bk)) {
            return Ok(p.clone());
        }
        let b_vecs = bk * (bn / 4);
        let src = include_str!("wgsl/lama_conv_transpose.wgsl")
            .replace("{{BM}}", &bm.to_string())
            .replace("{{BN}}", &bn.to_string())
            .replace("{{BK}}", &bk.to_string())
            .replace("{{B_VECS}}", &b_vecs.to_string());
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let p = make_pipeline(&self.device, &self.conv_t_pl, &format!("lama_conv_t_{bm}x{bn}x{bk}"), &src, "main");
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("conv_transpose shader ({bm}x{bn}x{bk}) failed: {err}"));
        }
        map.insert((bm, bn, bk), p.clone());
        Ok(p)
    }
}

/// The adapter AI Remove would use, or why it cannot use one.
pub fn adapter() -> Result<String, String> {
    dev().map(|d| format!("{} ({:?})", d.info.name, d.info.backend))
}

// ---------------------------------------------------------------------------------------------------------------------
// Uniform structs

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConvParams {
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
    zero: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConvTParams {
    in_h: u32,
    in_w: u32,
    cin: u32,
    cout: u32,
    npad: u32,
    act: u32,
    zero: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FftParams {
    h: u32,
    w: u32,
    w_half: u32,
    ch: u32,
    log2_h: u32,
    log2_w: u32,
    scale: f32,
    zero: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OpsParams {
    hw: u32,
    c0: u32,
    c1: u32,
    zero: u32,
}

// ---------------------------------------------------------------------------------------------------------------------
// Uploaded weights

struct GpuConv {
    weight: wgpu::Buffer,
    bias: wgpu::Buffer,
    c0: usize,
    c1: usize,
    n: usize,
    npad: usize,
    k: usize,
    bm: u32,
    bn: u32,
    bk: u32,
}

struct GpuConvT {
    weight: wgpu::Buffer,
    bias: wgpu::Buffer,
    cin: usize,
    cout: usize,
    npad: usize,
    bm: u32,
    bn: u32,
    bk: u32,
}

struct GpuFfc {
    /// Fused `convl2l` (c0 = local) + `convg2l` (c1 = global) -> local.
    l2l_g2l: GpuConv,
    /// `convl2g`: local -> global (with `bn_g` bias folded).
    l2g: GpuConv,
    /// `convg2g.conv1`: global -> global/2 + ReLU.
    spec_conv1: GpuConv,
    /// `convg2g.fu.conv_layer`: global -> global + ReLU (in frequency domain).
    spec_fu: GpuConv,
    /// `convg2g.conv2`: global/2 -> global (zero bias; added to `l2g` before ReLU).
    spec_conv2: GpuConv,
}

struct GpuBlock {
    conv1: GpuFfc,
    conv2: GpuFfc,
}

fn blocks(n_aligned: usize, cin: usize) -> (u32, u32, u32) {
    let bn = if n_aligned.is_multiple_of(64) || n_aligned <= 32 { 64 } else { 32 };
    let bk = if cin.is_multiple_of(16) {
        16
    } else if cin.is_multiple_of(8) {
        8
    } else {
        4
    };
    (4096 / bn, bn, bk)
}

fn round_up(v: usize, to: usize) -> usize {
    v.div_ceil(to) * to
}

fn upload_f32(d: &Dev, label: &str, data: &[f32]) -> wgpu::Buffer {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    let b = d.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (bytes.len() as u64).next_multiple_of(4).max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        d.queue.write_buffer(&b, 0, bytes);
    }
    b
}

fn upload_conv(d: &Dev, f: &FoldedConv) -> Result<GpuConv, String> {
    let n = round_up(f.out_c, 4);
    let (bm, bn, bk) = blocks(n, f.in_c);
    d.conv_pipeline(bm, bn, bk)?;
    let npad = round_up(n, bn as usize);
    let taps = f.k * f.k;
    let mut w = vec![0.0f32; taps * f.in_c * npad];
    for co in 0..f.out_c {
        for ci in 0..f.in_c {
            for tap in 0..taps {
                w[(tap * f.in_c + ci) * npad + co] = f.weight[(co * f.in_c + ci) * taps + tap];
            }
        }
    }
    let mut b = vec![0.0f32; npad];
    b[..f.out_c].copy_from_slice(&f.bias);
    Ok(GpuConv { weight: upload_f32(d, "lama_w", &w), bias: upload_f32(d, "lama_b", &b), c0: f.in_c, c1: 0, n, npad, k: f.k, bm, bn, bk })
}

fn upload_conv_pair(d: &Dev, a: &FoldedConv, b_conv: &FoldedConv) -> Result<GpuConv, String> {
    let n = round_up(a.out_c, 4);
    let cin = a.in_c + b_conv.in_c;
    let (bm, bn, bk) = blocks(n, cin);
    d.conv_pipeline(bm, bn, bk)?;
    let npad = round_up(n, bn as usize);
    let taps = a.k * a.k;
    let mut w = vec![0.0f32; taps * cin * npad];
    for co in 0..a.out_c {
        for ci in 0..a.in_c {
            for tap in 0..taps {
                w[(tap * cin + ci) * npad + co] = a.weight[(co * a.in_c + ci) * taps + tap];
            }
        }
        for ci in 0..b_conv.in_c {
            for tap in 0..taps {
                w[(tap * cin + a.in_c + ci) * npad + co] = b_conv.weight[(co * b_conv.in_c + ci) * taps + tap];
            }
        }
    }
    let mut bias = vec![0.0f32; npad];
    for co in 0..a.out_c {
        bias[co] = a.bias[co] + b_conv.bias[co];
    }
    Ok(GpuConv {
        weight: upload_f32(d, "lama_w_pair", &w),
        bias: upload_f32(d, "lama_b_pair", &bias),
        c0: a.in_c,
        c1: b_conv.in_c,
        n,
        npad,
        k: a.k,
        bm,
        bn,
        bk,
    })
}

fn upload_conv_t(d: &Dev, f: &FoldedConvTranspose) -> Result<GpuConvT, String> {
    let (bm, bn, bk) = blocks(f.out_c, f.in_c);
    d.conv_t_pipeline(bm, bn, bk)?;
    let npad = round_up(f.out_c, bn as usize);
    let taps = f.k * f.k;
    let mut w = vec![0.0f32; taps * f.in_c * npad];
    for ci in 0..f.in_c {
        for co in 0..f.out_c {
            for tap in 0..taps {
                w[(tap * f.in_c + ci) * npad + co] = f.weight[(ci * f.out_c + co) * taps + tap];
            }
        }
    }
    let mut b = vec![0.0f32; npad];
    b[..f.out_c].copy_from_slice(&f.bias);
    Ok(GpuConvT { weight: upload_f32(d, "lama_wt", &w), bias: upload_f32(d, "lama_bt", &b), cin: f.in_c, cout: f.out_c, npad, bm, bn, bk })
}

fn upload_ffc(d: &Dev, f: &FoldedFfc) -> Result<GpuFfc, String> {
    Ok(GpuFfc {
        l2l_g2l: upload_conv_pair(d, &f.convl2l, &f.convg2l)?,
        l2g: upload_conv(d, &f.convl2g)?,
        spec_conv1: upload_conv(d, &f.convg2g.conv1)?,
        spec_fu: upload_conv(d, &f.convg2g.fu_conv)?,
        spec_conv2: upload_conv(d, &f.convg2g.conv2)?,
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// Reusable activation workspace per (width, height)

struct Workspace {
    width: usize,
    height: usize,
    in_chw: wgpu::Buffer,
    out_chw: wgpu::Buffer,
    staging: wgpu::Buffer,
    buf_a: wgpu::Buffer,
    buf_b: wgpu::Buffer,
    xl0: wgpu::Buffer,
    xl1: wgpu::Buffer,
    xl2: wgpu::Buffer,
    xg0: wgpu::Buffer,
    xg1: wgpu::Buffer,
    xg2: wgpu::Buffer,
    g_tmp: wgpu::Buffer,
    s_buf: wgpu::Buffer,
    fu_out: wgpu::Buffer,
    freq_a: wgpu::Buffer,
    freq_b: wgpu::Buffer,
}

impl Workspace {
    fn new(d: &Dev, cfg: LamaConfig, width: usize, height: usize) -> Result<Self, String> {
        let hw = width * height;
        let bh = height / 8;
        let bw = width / 8;
        let bhw = bh * bw;
        let bw_half = bw / 2 + 1;
        let c1 = cfg.ngf;
        let c2 = cfg.ngf * 2;
        let c4 = cfg.ngf * 4;
        let c8 = cfg.bottleneck_ch();

        let size_a = (hw * c1).max((hw / 4) * c2).max((hw / 16) * c4).max(bhw * c8);
        let size_b = (hw * 4).max((hw / 4) * c2).max((hw / 16) * c4).max(bhw * c8);
        let max_bytes = (size_a * 4) as u64;
        let limit = d.limits.max_storage_buffer_binding_size.min(d.limits.max_buffer_size);
        if max_bytes > limit {
            return Err(format!("inpaint crop {width}x{height} needs {max_bytes} B > GPU limit {limit} B"));
        }

        let mk = |label: &str, floats: usize, usage: wgpu::BufferUsages| -> wgpu::Buffer {
            d.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: (floats.max(4) * 4) as u64, usage, mapped_at_creation: false })
        };
        let rw = wgpu::BufferUsages::STORAGE;
        Ok(Self {
            width,
            height,
            in_chw: mk("lama_in_chw", hw * 4, rw | wgpu::BufferUsages::COPY_DST),
            out_chw: mk("lama_out_chw", hw * 3, rw | wgpu::BufferUsages::COPY_SRC),
            staging: mk("lama_staging", hw * 3, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            buf_a: mk("lama_a", size_a, rw),
            buf_b: mk("lama_b", size_b, rw),
            xl0: mk("lama_xl0", bhw * cfg.local_ch, rw),
            xl1: mk("lama_xl1", bhw * cfg.local_ch, rw),
            xl2: mk("lama_xl2", bhw * cfg.local_ch, rw),
            xg0: mk("lama_xg0", bhw * cfg.global_ch, rw),
            xg1: mk("lama_xg1", bhw * cfg.global_ch, rw),
            xg2: mk("lama_xg2", bhw * cfg.global_ch, rw),
            g_tmp: mk("lama_g_tmp", bhw * cfg.global_ch, rw),
            s_buf: mk("lama_s", bhw * (cfg.global_ch / 2), rw),
            fu_out: mk("lama_fu_out", bhw * (cfg.global_ch / 2), rw),
            freq_a: mk("lama_freq_a", bh * bw_half * cfg.global_ch, rw),
            freq_b: mk("lama_freq_b", bh * bw_half * cfg.global_ch, rw),
        })
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Accelerator implementation

/// Big-LaMa GPU accelerator backed by `wgpu` WGSL compute shaders.
pub struct LamaAccelerator {
    dev: &'static Dev,
    cfg: LamaConfig,
    head: GpuConv,
    down1: GpuConv,
    down2: GpuConv,
    down3_l: GpuConv,
    down3_g: GpuConv,
    blocks: Vec<GpuBlock>,
    up1: GpuConvT,
    up2: GpuConvT,
    up3: GpuConvT,
    tail: GpuConv,
    workspace: Mutex<Option<Workspace>>,
}

struct ConvCall<'a> {
    layer: &'a GpuConv,
    in_h: usize,
    in_w: usize,
    stride: usize,
    pad: usize,
    reflect_pad: bool,
    act: u32,
    src0: &'a wgpu::Buffer,
    src1: Option<&'a wgpu::Buffer>,
    pre_add: Option<&'a wgpu::Buffer>,
    post_add: Option<&'a wgpu::Buffer>,
    dst: &'a wgpu::Buffer,
}

struct FfcIo<'a> {
    bh: usize,
    bw: usize,
    in_l: &'a wgpu::Buffer,
    in_g: &'a wgpu::Buffer,
    out_l: &'a wgpu::Buffer,
    out_g: &'a wgpu::Buffer,
    res_l: Option<&'a wgpu::Buffer>,
    res_g: Option<&'a wgpu::Buffer>,
}

struct BufTriplet<'a> {
    src0: &'a wgpu::Buffer,
    src1: Option<&'a wgpu::Buffer>,
    dst: &'a wgpu::Buffer,
}

impl LamaAccelerator {
    /// Upload BN-folded Big-LaMa weights to the GPU and compile all needed pipelines.
    pub fn new(folded: &FoldedLama) -> Result<Self, String> {
        let d = dev()?;
        let _work = crate::exit::enter().ok_or("LightCraft is closing")?;
        let mut blocks = Vec::with_capacity(folded.blocks.len());
        for blk in &folded.blocks {
            blocks.push(GpuBlock { conv1: upload_ffc(d, &blk.conv1)?, conv2: upload_ffc(d, &blk.conv2)? });
        }
        Ok(Self {
            dev: d,
            cfg: folded.config,
            head: upload_conv(d, &folded.head)?,
            down1: upload_conv(d, &folded.down1)?,
            down2: upload_conv(d, &folded.down2)?,
            down3_l: upload_conv(d, &folded.down3_l)?,
            down3_g: upload_conv(d, &folded.down3_g)?,
            blocks,
            up1: upload_conv_t(d, &folded.up1)?,
            up2: upload_conv_t(d, &folded.up2)?,
            up3: upload_conv_t(d, &folded.up3)?,
            tail: upload_conv(d, &folded.tail)?,
            workspace: Mutex::new(None),
        })
    }

    fn uniform<T: Pod>(&self, val: &T) -> wgpu::Buffer {
        self.dev.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(val),
            usage: wgpu::BufferUsages::UNIFORM,
        })
    }

    fn dispatch_conv(&self, enc: &mut wgpu::CommandEncoder, c: ConvCall<'_>) -> Result<(), String> {
        let out_h = c.in_h / c.stride;
        let out_w = c.in_w / c.stride;
        let p = ConvParams {
            in_h: c.in_h as u32,
            in_w: c.in_w as u32,
            out_h: out_h as u32,
            out_w: out_w as u32,
            c0: c.layer.c0 as u32,
            c1: c.layer.c1 as u32,
            n: c.layer.n as u32,
            npad: c.layer.npad as u32,
            k: c.layer.k as u32,
            stride: c.stride as u32,
            pad: c.pad as u32,
            reflect_pad: u32::from(c.reflect_pad),
            act: c.act,
            has_pre_add: u32::from(c.pre_add.is_some()),
            has_post_add: u32::from(c.post_add.is_some()),
            zero: 0,
        };
        let ub = self.uniform(&p);
        let pipe = self.dev.conv_pipeline(c.layer.bm, c.layer.bn, c.layer.bk)?;
        let bg = self.dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.dev.conv_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: c.src0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: c.src1.unwrap_or(&self.dev.dummy).as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: c.layer.weight.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: c.layer.bias.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: c.pre_add.unwrap_or(&self.dev.dummy).as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: c.post_add.unwrap_or(&self.dev.dummy).as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: c.dst.as_entire_binding() },
            ],
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(((out_h * out_w) as u32).div_ceil(c.layer.bm), (c.layer.npad as u32).div_ceil(c.layer.bn), 1);
        Ok(())
    }

    fn dispatch_conv_t(
        &self,
        enc: &mut wgpu::CommandEncoder,
        layer: &GpuConvT,
        in_h: usize,
        in_w: usize,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
    ) -> Result<(), String> {
        let p = ConvTParams {
            in_h: in_h as u32,
            in_w: in_w as u32,
            cin: layer.cin as u32,
            cout: layer.cout as u32,
            npad: layer.npad as u32,
            act: 1,
            zero: 0,
            _pad: 0,
        };
        let ub = self.uniform(&p);
        let pipe = self.dev.conv_t_pipeline(layer.bm, layer.bn, layer.bk)?;
        let bg = self.dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.dev.conv_t_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: layer.weight.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: layer.bias.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dst.as_entire_binding() },
            ],
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(((in_h * in_w) as u32).div_ceil(layer.bm), (layer.npad as u32).div_ceil(layer.bn), 4);
        Ok(())
    }

    fn dispatch_fft(&self, enc: &mut wgpu::CommandEncoder, pipe: &wgpu::ComputePipeline, p: &FftParams, bufs: BufTriplet<'_>, groups: (u32, u32)) {
        let ub = self.uniform(p);
        let bg = self.dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.dev.fft_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bufs.src0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: bufs.src1.unwrap_or(&self.dev.dummy).as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: bufs.dst.as_entire_binding() },
            ],
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
    }

    fn dispatch_op(&self, enc: &mut wgpu::CommandEncoder, pipe: &wgpu::ComputePipeline, p: &OpsParams, bufs: BufTriplet<'_>, threads: u32) {
        let ub = self.uniform(p);
        let bg = self.dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.dev.ops_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bufs.src0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: bufs.src1.unwrap_or(&self.dev.dummy).as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: bufs.dst.as_entire_binding() },
            ],
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(threads.div_ceil(256), 1, 1);
    }

    fn dispatch_ffc(&self, enc: &mut wgpu::CommandEncoder, ffc: &GpuFfc, ws: &Workspace, io: FfcIo<'_>) -> Result<(), String> {
        let bw_half = io.bw / 2 + 1;
        let mid_ch = self.cfg.global_ch / 2;
        let fft_p = FftParams {
            h: io.bh as u32,
            w: io.bw as u32,
            w_half: bw_half as u32,
            ch: mid_ch as u32,
            log2_h: io.bh.trailing_zeros(),
            log2_w: io.bw.trailing_zeros(),
            scale: 1.0 / ((io.bh * io.bw) as f32).sqrt(),
            zero: 0,
        };
        // Local branch: ReLU(convl2l(in_l) + convg2l(in_g)) [+ res_l]
        self.dispatch_conv(
            enc,
            ConvCall {
                layer: &ffc.l2l_g2l,
                in_h: io.bh,
                in_w: io.bw,
                stride: 1,
                pad: 1,
                reflect_pad: true,
                act: 1,
                src0: io.in_l,
                src1: Some(io.in_g),
                pre_add: None,
                post_add: io.res_l,
                dst: io.out_l,
            },
        )?;
        // Global branch:
        // 1. convl2g(in_l) -> ws.g_tmp (carries bn_g bias, no act)
        self.dispatch_conv(
            enc,
            ConvCall {
                layer: &ffc.l2g,
                in_h: io.bh,
                in_w: io.bw,
                stride: 1,
                pad: 1,
                reflect_pad: true,
                act: 0,
                src0: io.in_l,
                src1: None,
                pre_add: None,
                post_add: None,
                dst: &ws.g_tmp,
            },
        )?;
        // 2. SpectralTransform: conv1(in_g) + ReLU -> ws.s_buf
        self.dispatch_conv(
            enc,
            ConvCall {
                layer: &ffc.spec_conv1,
                in_h: io.bh,
                in_w: io.bw,
                stride: 1,
                pad: 0,
                reflect_pad: false,
                act: 1,
                src0: io.in_g,
                src1: None,
                pre_add: None,
                post_add: None,
                dst: &ws.s_buf,
            },
        )?;
        // 3. rfft2(ws.s_buf) -> ws.freq_a -> ws.freq_b
        self.dispatch_fft(
            enc,
            &self.dev.fft_rfft_rows,
            &fft_p,
            BufTriplet { src0: &ws.s_buf, src1: None, dst: &ws.freq_a },
            (io.bh as u32, mid_ch as u32),
        );
        self.dispatch_fft(
            enc,
            &self.dev.fft_rfft_cols,
            &fft_p,
            BufTriplet { src0: &ws.freq_a, src1: None, dst: &ws.freq_b },
            (bw_half as u32, mid_ch as u32),
        );
        // 4. fu.conv_layer(ws.freq_b) + ReLU -> ws.freq_a
        self.dispatch_conv(
            enc,
            ConvCall {
                layer: &ffc.spec_fu,
                in_h: io.bh,
                in_w: bw_half,
                stride: 1,
                pad: 0,
                reflect_pad: false,
                act: 1,
                src0: &ws.freq_b,
                src1: None,
                pre_add: None,
                post_add: None,
                dst: &ws.freq_a,
            },
        )?;
        // 5. irfft2(ws.freq_a) + ws.s_buf -> ws.fu_out
        self.dispatch_fft(
            enc,
            &self.dev.fft_irfft_cols,
            &fft_p,
            BufTriplet { src0: &ws.freq_a, src1: None, dst: &ws.freq_b },
            (bw_half as u32, mid_ch as u32),
        );
        self.dispatch_fft(
            enc,
            &self.dev.fft_irfft_rows_add,
            &fft_p,
            BufTriplet { src0: &ws.freq_b, src1: Some(&ws.s_buf), dst: &ws.fu_out },
            (io.bh as u32, mid_ch as u32),
        );
        // 6. conv2(ws.fu_out) + pre_add(ws.g_tmp) -> ReLU [+ res_g] -> out_g
        self.dispatch_conv(
            enc,
            ConvCall {
                layer: &ffc.spec_conv2,
                in_h: io.bh,
                in_w: io.bw,
                stride: 1,
                pad: 0,
                reflect_pad: false,
                act: 1,
                src0: &ws.fu_out,
                src1: None,
                pre_add: Some(&ws.g_tmp),
                post_add: io.res_g,
                dst: io.out_g,
            },
        )?;
        Ok(())
    }

    fn run_pass(&self, input: &[f32], width: usize, height: usize) -> Result<Vec<f32>, String> {
        if let Some(why) = broken_reason() {
            return Err(format!("stopped after a GPU failure: {why}"));
        }
        let bh = height / 8;
        let bw = width / 8;
        if bh > 128 || bw > 128 || !bh.is_power_of_two() || !bw.is_power_of_two() {
            return Err(format!("unsupported bottleneck {bw}x{bh} for GPU FFT"));
        }
        let mut ws_guard = self.workspace.lock().unwrap_or_else(PoisonError::into_inner);
        let recreate = ws_guard.as_ref().is_none_or(|w| w.width != width || w.height != height);
        if recreate {
            *ws_guard = Some(Workspace::new(self.dev, self.cfg, width, height)?);
        }
        let ws = ws_guard.as_ref().ok_or("workspace missing")?;

        let scope = self.dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
        self.dev.queue.write_buffer(&ws.in_chw, 0, bytemuck::cast_slice(input));

        // Encoder 1: CHW->NHWC + head + 3 downsamples
        let mut enc = self.dev.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("lama_enc") });
        let hw = (width * height) as u32;
        self.dispatch_op(
            &mut enc,
            &self.dev.op_chw4_to_nhwc4,
            &OpsParams { hw, c0: 4, c1: 0, zero: 0 },
            BufTriplet { src0: &ws.in_chw, src1: None, dst: &ws.buf_b },
            hw,
        );
        self.dispatch_conv(
            &mut enc,
            ConvCall {
                layer: &self.head,
                in_h: height,
                in_w: width,
                stride: 1,
                pad: 3,
                reflect_pad: true,
                act: 1,
                src0: &ws.buf_b,
                src1: None,
                pre_add: None,
                post_add: None,
                dst: &ws.buf_a,
            },
        )?;
        self.dispatch_conv(
            &mut enc,
            ConvCall {
                layer: &self.down1,
                in_h: height,
                in_w: width,
                stride: 2,
                pad: 1,
                reflect_pad: true,
                act: 1,
                src0: &ws.buf_a,
                src1: None,
                pre_add: None,
                post_add: None,
                dst: &ws.buf_b,
            },
        )?;
        self.dispatch_conv(
            &mut enc,
            ConvCall {
                layer: &self.down2,
                in_h: height / 2,
                in_w: width / 2,
                stride: 2,
                pad: 1,
                reflect_pad: true,
                act: 1,
                src0: &ws.buf_b,
                src1: None,
                pre_add: None,
                post_add: None,
                dst: &ws.buf_a,
            },
        )?;
        self.dispatch_conv(
            &mut enc,
            ConvCall {
                layer: &self.down3_l,
                in_h: height / 4,
                in_w: width / 4,
                stride: 2,
                pad: 1,
                reflect_pad: true,
                act: 1,
                src0: &ws.buf_a,
                src1: None,
                pre_add: None,
                post_add: None,
                dst: &ws.xl0,
            },
        )?;
        self.dispatch_conv(
            &mut enc,
            ConvCall {
                layer: &self.down3_g,
                in_h: height / 4,
                in_w: width / 4,
                stride: 2,
                pad: 1,
                reflect_pad: true,
                act: 1,
                src0: &ws.buf_a,
                src1: None,
                pre_add: None,
                post_add: None,
                dst: &ws.xg0,
            },
        )?;
        self.dev.queue.submit(Some(enc.finish()));

        // Submit FFC blocks in batches of 3 to avoid Windows DX12 TDR timeouts on slower GPUs.
        // Ping-pong between (xl0, xg0) and (xl2, xg2) using (xl1, xg1) as mid-block scratch so no
        // buffer is ever bound as both read-only and read-write in the same dispatch.
        let mut cur_is_0 = true;
        for chunk in self.blocks.chunks(3) {
            let mut enc = self.dev.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("lama_ffc") });
            for blk in chunk {
                let (cur_l, cur_g, nxt_l, nxt_g) = if cur_is_0 { (&ws.xl0, &ws.xg0, &ws.xl2, &ws.xg2) } else { (&ws.xl2, &ws.xg2, &ws.xl0, &ws.xg0) };
                self.dispatch_ffc(
                    &mut enc,
                    &blk.conv1,
                    ws,
                    FfcIo { bh, bw, in_l: cur_l, in_g: cur_g, out_l: &ws.xl1, out_g: &ws.xg1, res_l: None, res_g: None },
                )?;
                self.dispatch_ffc(
                    &mut enc,
                    &blk.conv2,
                    ws,
                    FfcIo { bh, bw, in_l: &ws.xl1, in_g: &ws.xg1, out_l: nxt_l, out_g: nxt_g, res_l: Some(cur_l), res_g: Some(cur_g) },
                )?;
                cur_is_0 = !cur_is_0;
            }
            self.dev.queue.submit(Some(enc.finish()));
        }

        // Final encoder: concat + 3 ConvTranspose upsamples + tail + NHWC->CHW + copy to staging
        let (final_l, final_g) = if cur_is_0 { (&ws.xl0, &ws.xg0) } else { (&ws.xl2, &ws.xg2) };
        let mut enc = self.dev.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("lama_dec") });
        let bhw = (bh * bw) as u32;
        self.dispatch_op(
            &mut enc,
            &self.dev.op_concat_nhwc,
            &OpsParams { hw: bhw, c0: self.cfg.local_ch as u32, c1: self.cfg.global_ch as u32, zero: 0 },
            BufTriplet { src0: final_l, src1: Some(final_g), dst: &ws.buf_b },
            bhw * self.cfg.bottleneck_ch() as u32,
        );
        self.dispatch_conv_t(&mut enc, &self.up1, bh, bw, &ws.buf_b, &ws.buf_a)?;
        self.dispatch_conv_t(&mut enc, &self.up2, bh * 2, bw * 2, &ws.buf_a, &ws.buf_b)?;
        self.dispatch_conv_t(&mut enc, &self.up3, bh * 4, bw * 4, &ws.buf_b, &ws.buf_a)?;
        self.dispatch_conv(
            &mut enc,
            ConvCall {
                layer: &self.tail,
                in_h: height,
                in_w: width,
                stride: 1,
                pad: 3,
                reflect_pad: true,
                act: 2,
                src0: &ws.buf_a,
                src1: None,
                pre_add: None,
                post_add: None,
                dst: &ws.buf_b,
            },
        )?;
        self.dispatch_op(
            &mut enc,
            &self.dev.op_nhwc4_to_chw3,
            &OpsParams { hw, c0: 3, c1: 0, zero: 0 },
            BufTriplet { src0: &ws.buf_b, src1: None, dst: &ws.out_chw },
            hw,
        );
        enc.copy_buffer_to_buffer(&ws.out_chw, 0, &ws.staging, 0, (width * height * 3 * 4) as u64);
        self.dev.queue.submit(Some(enc.finish()));

        if let Some(err) = pollster::block_on(scope.pop()) {
            mark_broken(&err.to_string());
            return Err(format!("GPU validation error: {err}"));
        }

        let out = read_buffer(&self.dev.device, &ws.staging, width * height * 3)?;
        if out.iter().any(|v| !v.is_finite()) {
            return Err("GPU inpaint produced non-finite values".into());
        }
        Ok(out)
    }
}

fn read_buffer(device: &wgpu::Device, buf: &wgpu::Buffer, len: usize) -> Result<Vec<f32>, String> {
    let slice = buf.slice(..(len * 4) as u64);
    let state = Arc::new((Mutex::new(None::<Result<(), wgpu::BufferAsyncError>>), Condvar::new()));
    let s2 = state.clone();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let mut guard = s2.0.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = Some(r);
        s2.1.notify_one();
    });
    let deadline = std::time::Instant::now() + TIMEOUT;
    loop {
        let _ = device.poll(wgpu::PollType::Poll);
        let guard = state.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(res) = guard.as_ref() {
            res.as_ref().map_err(|e| format!("buffer map failed: {e}"))?;
            break;
        }
        let now = std::time::Instant::now();
        if now >= deadline {
            mark_broken("GPU inpaint timed out");
            return Err("GPU inpaint timed out".into());
        }
        let _ = state.1.wait_timeout(guard, Duration::from_millis(5).min(deadline - now));
    }
    let view = slice.get_mapped_range().map_err(|e| {
        buf.unmap();
        format!("mapped range failed: {e}")
    })?;
    let out: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
    drop(view);
    buf.unmap();
    Ok(out)
}

impl InpaintAccel for LamaAccelerator {
    fn forward(&self, input: &[f32], width: usize, height: usize) -> Result<Vec<f32>, String> {
        let _work = crate::exit::enter().ok_or("LightCraft is closing")?;
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run_pass(input, width, height)))
            .unwrap_or_else(|_| Err("GPU inpaint panicked".into()))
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
    use super::LamaAccelerator;
    use lightcraft_ai_inpaint::{BigLama, Device, FoldedLama, InpaintAccel, LamaConfig, weights};
    use std::sync::Arc;

    #[test]
    fn gpu_matches_candle_cpu_on_square_and_rect_crops() {
        let w = weights::synthetic_weights(LamaConfig::TINY_TEST, 42);
        let folded = Arc::new(FoldedLama::from_weights_with_config(&w, LamaConfig::TINY_TEST).unwrap());
        let accel = match LamaAccelerator::new(&folded) {
            Ok(a) => a,
            Err(why) => {
                lightcraft_testkit::skip!(Gpu, "{why}");
                return;
            }
        };
        let cpu = BigLama::from_folded(folded, Device::Cpu).unwrap();

        for (width, height) in [(64usize, 64usize), (128, 64)] {
            let input: Vec<f32> = (0..4 * width * height)
                .map(|i| {
                    let ch = i / (width * height);
                    if ch == 3 {
                        let px = i % (width * height);
                        let (x, y) = (px % width, px / width);
                        if x > width / 3 && x < width * 2 / 3 && y > height / 3 && y < height * 2 / 3 { 1.0 } else { 0.0 }
                    } else {
                        ((i * 17) % 251) as f32 / 251.0
                    }
                })
                .collect();
            let y_cpu = cpu.forward_packed(&input, width, height).unwrap();
            let y_gpu = accel.forward(&input, width, height).unwrap();
            assert_eq!(y_cpu.len(), y_gpu.len());
            let max_diff = y_cpu.iter().zip(&y_gpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-3, "CPU vs GPU ({width}x{height}) max_diff={max_diff}");
        }
    }
}
