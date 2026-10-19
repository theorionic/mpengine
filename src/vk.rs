//! GPU compute through Vulkan (feature "vulkan").
//!
//! Phones and laptops with integrated GPUs share one memory with the CPU, so
//! every buffer here is host-visible and stays mapped: the CPU writes inputs
//! and reads outputs in place, with no copies. Work is recorded once into a
//! command buffer (a `Program`) and replayed per token, so a call costs one
//! submit and one fence wait.

use anyhow::{bail, Context, Result};
use ash::vk;
use std::ffi::CStr;

const MATVEC_Q8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_q8.spv"));

pub struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    pub device: ash::Device,
    queue: vk::Queue,
    mem_type: u32,
    cmd_pool: vk::CommandPool,
    desc_pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    matvec: vk::Pipeline,
    fence: vk::Fence,
    pub name: String,
    pub coherent_cached: bool,
}

/// A host-visible buffer, mapped for its whole life.
pub struct Buffer {
    pub buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    pub size: usize,
}
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size) }
    }
    pub fn f32(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const f32, self.size / 4) }
    }
    pub fn f32_mut(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut f32, self.size / 4) }
    }
}

/// One step of a recorded program.
pub enum Op {
    /// y[row0..row0 + n] (+)= W[row0..row0 + n] x, Q8 weights
    MatVecQ8 { set: vk::DescriptorSet, rows: u32, cols: u32, row0: u32, n: u32, accumulate: bool },
    /// later ops see the writes of earlier ones
    Barrier,
}

pub struct Program {
    cmd: vk::CommandBuffer,
}

#[repr(C)]
struct Push {
    rows: u32,
    cols: u32,
    row0: u32,
    accumulate: u32,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        unsafe {
            let entry = ash::Entry::load().context("load the Vulkan loader")?;
            let app = vk::ApplicationInfo::default().application_name(c"mpengine").api_version(vk::API_VERSION_1_1);
            let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?;
            let pdevs = instance.enumerate_physical_devices()?;
            let pdev = *pdevs.first().context("no Vulkan device")?;
            let props = instance.get_physical_device_properties(pdev);
            let name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
            let qfam = instance
                .get_physical_device_queue_family_properties(pdev)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .context("no compute queue")? as u32;
            let prio = [1.0f32];
            let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfam).queue_priorities(&prio)];
            let device = instance.create_device(pdev, &vk::DeviceCreateInfo::default().queue_create_infos(&qinfo), None)?;
            let queue = device.get_device_queue(qfam, 0);

            // host-visible + coherent; prefer device-local (shared memory) and cached (fast CPU reads)
            let mp = instance.get_physical_device_memory_properties(pdev);
            let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let score = |f: vk::MemoryPropertyFlags| {
                f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) as u32 * 2 + f.contains(vk::MemoryPropertyFlags::HOST_CACHED) as u32
            };
            let mem_type = (0..mp.memory_type_count)
                .filter(|&i| mp.memory_types[i as usize].property_flags.contains(want))
                .max_by_key(|&i| score(mp.memory_types[i as usize].property_flags))
                .context("no host-visible coherent memory")?;
            let coherent_cached = mp.memory_types[mem_type as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_CACHED);

            let cmd_pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(qfam).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 4 * 1024 }];
            let desc_pool = device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1024).pool_sizes(&sizes), None)?;
            let bindings: Vec<_> = (0..4)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout = device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)?;
            let push = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: std::mem::size_of::<Push>() as u32 }];
            let sl = [set_layout];
            let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sl).push_constant_ranges(&push), None)?;
            let code: Vec<u32> = MATVEC_Q8.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let module = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
            let matvec = device
                .create_compute_pipelines(vk::PipelineCache::null(), &info, None)
                .map_err(|(_, e)| anyhow::anyhow!("create pipeline: {e}"))?[0];
            device.destroy_shader_module(module, None);
            let fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            Ok(Gpu { _entry: entry, instance, device, queue, mem_type, cmd_pool, desc_pool, set_layout, layout, matvec, fence, name, coherent_cached })
        }
    }

    pub fn buffer(&self, size: usize) -> Result<Buffer> {
        unsafe {
            let size = size.max(16);
            let buf = self.device.create_buffer(
                &vk::BufferCreateInfo::default().size(size as u64).usage(vk::BufferUsageFlags::STORAGE_BUFFER),
                None,
            )?;
            let req = self.device.get_buffer_memory_requirements(buf);
            if req.memory_type_bits & (1 << self.mem_type) == 0 {
                bail!("buffer cannot use the chosen memory type");
            }
            let mem = self.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(self.mem_type), None)?;
            self.device.bind_buffer_memory(buf, mem, 0)?;
            let ptr = self.device.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8;
            Ok(Buffer { buf, mem, ptr, size })
        }
    }

    /// Bindings for a Q8 matvec: weights, scales, x, y.
    pub fn matvec_set(&self, w: &Buffer, s: &Buffer, x: &Buffer, y: &Buffer) -> Result<vk::DescriptorSet> {
        unsafe {
            let sl = [self.set_layout];
            let set = self.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.desc_pool).set_layouts(&sl))?[0];
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> =
                [w, s, x, y].iter().map(|b| [vk::DescriptorBufferInfo { buffer: b.buf, offset: 0, range: vk::WHOLE_SIZE }]).collect();
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(i, inf)| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(inf))
                .collect();
            self.device.update_descriptor_sets(&writes, &[]);
            Ok(set)
        }
    }

    pub fn record(&self, ops: &[Op]) -> Result<Program> {
        unsafe {
            let cmd = self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(self.cmd_pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )?[0];
            let d = &self.device;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.matvec);
            for op in ops {
                match op {
                    Op::MatVecQ8 { set, rows, cols, row0, n, accumulate } => {
                        d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[*set], &[]);
                        let p = Push { rows: row0 + n, cols: *cols, row0: *row0, accumulate: *accumulate as u32 };
                        let _ = rows;
                        let bytes = std::slice::from_raw_parts(&p as *const Push as *const u8, std::mem::size_of::<Push>());
                        d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
                        d.cmd_dispatch(cmd, n.div_ceil(4), 1, 1);
                    }
                    Op::Barrier => {
                        let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ)];
                        d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &mb, &[], &[]);
                    }
                }
            }
            // make the results visible to the host
            let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &mb, &[], &[]);
            d.end_command_buffer(cmd)?;
            Ok(Program { cmd })
        }
    }

    /// Start a program (inputs must be written before); finish with wait().
    pub fn submit(&self, p: &Program) -> Result<()> {
        unsafe {
            let cmds = [p.cmd];
            let si = [vk::SubmitInfo::default().command_buffers(&cmds)];
            self.device.queue_submit(self.queue, &si, self.fence)?;
        }
        Ok(())
    }

    pub fn wait(&self) -> Result<()> {
        unsafe {
            self.device.wait_for_fences(&[self.fence], true, u64::MAX)?;
            self.device.reset_fences(&[self.fence])?;
        }
        Ok(())
    }

    pub fn run(&self, p: &Program) -> Result<()> {
        self.submit(p)?;
        self.wait()
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_pipeline(self.matvec, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_set_layout(self.set_layout, None);
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

impl Gpu {
    pub fn free(&self, b: Buffer) {
        unsafe {
            self.device.unmap_memory(b.mem);
            self.device.destroy_buffer(b.buf, None);
            self.device.free_memory(b.mem, None);
        }
    }
}
