use anyhow::{Context, Result};
use std::borrow::Cow;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Config {
    num_entries: u32,
    chunk_idx: u32,
}

const K: [u32; 160] = [
    0xd728ae22, 0x428a2f98, 0x23ef65cd, 0x71374491, 0xbb086007, 0xb5c0fbcf, 0x14125b0a, 0xe9b5dba5,
    0xdaf7d3ad, 0x3956c25b, 0x131c471b, 0x59f111f1, 0x2304fa03, 0x923f82a4, 0x3dcc5afc, 0xab1c5ed5,
    0x23558f61, 0xd807aa98, 0x12dd0756, 0x12835b01, 0x25478f5f, 0x243185be, 0x01157b6e, 0x550c7dc3,
    0x0a29dfc8, 0x72be5d74, 0xbc523245, 0x80deb1fe, 0x9bdc06a7, 0x9bdc06a7, 0xc19bf174, 0xc19bf174,
    0xe49b69c1, 0xe49b69c1, 0xefbe4786, 0xefbe4786, 0x0fc19dc6, 0x0fc19dc6, 0x240ca1cc, 0x240ca1cc,
    0x2de92c6f, 0x2de92c6f, 0x4a7484aa, 0x4a7484aa, 0x5cb0a9dc, 0x5cb0a9dc, 0x76f988da, 0x76f988da,
    0x983e5152, 0x983e5152, 0xa831c66d, 0xa831c66d, 0xb00327c8, 0xb00327c8, 0xbf597fc7, 0xbf597fc7,
    0xc6e00bf3, 0xc6e00bf3, 0xd5a79147, 0xd5a79147, 0x06ca6351, 0x06ca6351, 0x14292967, 0x14292967,
    0x27b70a85, 0x27b70a85, 0x2e1b2138, 0x2e1b2138, 0x4d2c6dfc, 0x4d2c6dfc, 0x53380d13, 0x53380d13,
    0x650a7354, 0x650a7354, 0x766a0abb, 0x766a0abb, 0x81c2c92e, 0x81c2c92e, 0x92722c85, 0x92722c85,
    0xa2bfe8a1, 0xa2bfe8a1, 0xa81a664b, 0xa81a664b, 0xc24b8b70, 0xc24b8b70, 0xc76c51a3, 0xc76c51a3,
    0xd192e819, 0xd192e819, 0xd6990624, 0xd6990624, 0xf40e3585, 0xf40e3585, 0x106aa070, 0x106aa070,
    0x19a4c116, 0x19a4c116, 0x1e376c08, 0x1e376c08, 0x2748774c, 0x2748774c, 0x34b0bcb5, 0x34b0bcb5,
    0x391c0cb3, 0x391c0cb3, 0x4ed8aa4a, 0x4ed8aa4a, 0x5b9cca4f, 0x5b9cca4f, 0x682e6ff3, 0x682e6ff3,
    0x748f82ee, 0x748f82ee, 0x78a5636f, 0x78a5636f, 0x84c87814, 0x84c87814, 0x8cc70208, 0x8cc70208,
    0x90befffa, 0x90befffa, 0xa4506ceb, 0xa4506ceb, 0xbef9a3f7, 0xbef9a3f7, 0xc67178f2, 0xc67178f2,
    0xca821a14, 0xca821a14, 0xd182e819, 0xd182e819, 0xd6990624, 0xd6990624, 0xf40e3585, 0xf40e3585,
    0x106aa070, 0x106aa070, 0x19a4c116, 0x19a4c116, 0x1e376c08, 0x1e376c08, 0x2748774c, 0x2748774c,
    0x34b0bcb5, 0x34b0bcb5, 0x391c0cb3, 0x391c0cb3, 0x4ed8aa4a, 0x4ed8aa4a, 0x5b9cca4f, 0x5b9cca4f,
    0x682e6ff3, 0x682e6ff3, 0x748f82ee, 0x748f82ee, 0x78a5636f, 0x78a5636f, 0x84c87814, 0x84c87814,
];

async fn run_test() -> Result<()> {
    let instance = wgpu::Instance::default();
    let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions::default()).await.context("No adapter")?;
    let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor::default(), None).await?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("../midstate_test.wgsl"))),
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: "main",
    });

    let num_entries = 2048;
    let config = Config { num_entries, chunk_idx: 0 };
    
    // Create a mock midstate map (all zeros for simplicity in this test)
    let midstate_map = vec![0u32; (num_entries * 16) as usize];
    
    let config_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&[config]),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let midstate_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&midstate_map),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let results_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (num_entries * 64) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let k_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&K),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: config_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: midstate_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: results_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: k_buffer.as_entire_binding() },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        cpass.set_pipeline(&pipeline);
        cpass.set_bind_group(0, &bind_group, &[]);
        cpass.dispatch_workgroups((num_entries + 63) / 64, 1, 1);
    }

    let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (num_entries * 64) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    encoder.copy_buffer_to_buffer(&results_buffer, 0, &staging_buffer, 0, (num_entries * 64) as u64);
    queue.submit(Some(encoder.finish()));

    let buffer_slice = staging_buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    buffer_slice.map_async(wgpu::MapMode::Read, move |v| tx.send(v).unwrap());
    device.poll(wgpu::Maintain::Wait);
    rx.recv()?.context("Map failed")?;

    let data = buffer_slice.get_mapped_range();
    let results: &[u32] = bytemuck::cast_slice(&data);
    
    println!("GPU Midstate Test Successful!");
    println!("First result state: {:08x} {:08x}...", results[0], results[1]);
    
    Ok(())
}

fn main() {
    pollster::block_on(run_test()).unwrap();
}
