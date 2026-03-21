use anyhow::{Context, Result};
use std::borrow::Cow;
use crate::template_entropy::TemplateEntropy;
use wgpu::util::DeviceExt;
use crossbeam_channel::unbounded;

/// GPU configuration for the shader
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuConfig {
    pub num_missing: u32,
    pub pos1: u32,
    pub pos2: u32,
    pub pos3: u32,
    pub pos4: u32,
    pub base_idx: u32,
}

/// Pure Rust GPU engine using wgpu
pub struct WgpuEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    compute_pipeline: wgpu::ComputePipeline,
}

impl WgpuEngine {
    pub async fn new() -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .context("Failed to find a GPU adapter")?;

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("XRPL Recovery Device"),
                    features: wgpu::Features::empty(),
                    limits: wgpu::Limits::default(),
                },
                None,
            )
            .await
            .context("Failed to create wgpu device")?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Checksum Shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("checksum.wgsl"))),
        });

        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Compute Pipeline"),
            layout: None,
            module: &shader,
            entry_point: "main",
        });

        Ok(Self {
            device,
            queue,
            compute_pipeline,
        })
    }

    pub fn run(
        &self,
        template: &TemplateEntropy,
        base_idx: u32,
        num_groups_z: u32,
    ) -> Result<Vec<Vec<u32>>> {
        let missing_positions = template.missing_positions();
        let num_missing = missing_positions.len();
        
        if num_missing == 0 || num_missing > 4 {
            return Err(anyhow::anyhow!("WGPU engine supports 1-4 missing words"));
        }

        let gpu_config = GpuConfig {
            num_missing: num_missing as u32,
            pos1: missing_positions[0] as u32,
            pos2: if num_missing > 1 { missing_positions[1] as u32 } else { 0 },
            pos3: if num_missing > 2 { missing_positions[2] as u32 } else { 0 },
            pos4: if num_missing > 3 { missing_positions[3] as u32 } else { 0 },
            base_idx,
        };

        // ... (rest of buffer creation same) ...

        // Prepare base entropy (33 bytes) padded to 36 bytes (9 u32s)
        let mut entropy_data = [0u8; 36];
        entropy_data[0..33].copy_from_slice(template.data());
        let entropy_u32s = bytemuck::cast_slice::<u8, u32>(&entropy_data);

        // Create buffers
        let config_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Config Buffer"),
            contents: bytemuck::cast_slice(&[gpu_config]),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let entropy_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Entropy Buffer"),
            contents: bytemuck::cast_slice(entropy_u32s),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let hit_count_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Hit Count Buffer"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let hits_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Hits Buffer"),
            size: 4096 * 16, // Max 4096 hits, each vec4<u32> is 16 bytes
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // SHA-256 K constants
        let k_constants: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        ];

        let k_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("K Buffer"),
            contents: bytemuck::cast_slice(&k_constants),
            usage: wgpu::BufferUsages::STORAGE,
        });

        // SHA-512 K constants (80 u64s as 160 u32s)
        let k512_constants: [u32; 160] = [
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

        let k512_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("K512 Buffer"),
            contents: bytemuck::cast_slice(&k512_constants),
            usage: wgpu::BufferUsages::STORAGE,
        });

        // Create bind group
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Bind Group"),
            layout: &self.compute_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: config_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: entropy_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: hit_count_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: hits_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: k_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: k512_buffer.as_entire_binding(),
                },
            ],
        });

        // Dispatch using massive 2D grid to avoid 65535 limit per dimension
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None });
            cpass.set_pipeline(&self.compute_pipeline);
            cpass.set_bind_group(0, &bind_group, &[]);
            
            if num_missing == 1 {
                cpass.dispatch_workgroups(32, 1, 1); 
            } else if num_missing == 2 {
                cpass.dispatch_workgroups(32, 32, 1);
            } else {
                cpass.dispatch_workgroups(32, 32, num_groups_z); 
            }
        }

        // Copy results back
        let staging_hit_count = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Staging Hit Count"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_hits = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Staging Hits"),
            size: 4096 * 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        encoder.copy_buffer_to_buffer(&hit_count_buffer, 0, &staging_hit_count, 0, 4);
        encoder.copy_buffer_to_buffer(&hits_buffer, 0, &staging_hits, 0, 4096 * 16);

        self.queue.submit(Some(encoder.finish()));

        // Map and read hit count
        let (tx, rx) = unbounded();
        staging_hit_count.slice(..).map_async(wgpu::MapMode::Read, move |v| tx.send(v).unwrap());
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()?.context("Failed to map hit count buffer")?;

        let hit_count = {
            let data = staging_hit_count.slice(..).get_mapped_range();
            let count = bytemuck::cast_slice::<u8, u32>(&data)[0];
            count
        };
        staging_hit_count.unmap();

        if hit_count == 0 {
            return Ok(Vec::new());
        }

        // Map and read hits
        let (tx, rx) = unbounded();
        staging_hits.slice(..).map_async(wgpu::MapMode::Read, move |v| tx.send(v).unwrap());
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()?.context("Failed to map hits buffer")?;
let mut results = Vec::with_capacity(hit_count as usize);
{
    let data = staging_hits.slice(..).get_mapped_range();
    let hits_u32s = bytemuck::cast_slice::<u8, u32>(&data);
    for i in 0..(hit_count as usize).min(4096) {
        let mut res = Vec::with_capacity(num_missing);
        // Each hit is 4 u32s (x, y, z, w) from vec4<u32>
        for j in 0..num_missing {
            res.push(hits_u32s[i * 4 + j]);
        }
        results.push(res);
    }
}

        staging_hits.unmap();

        Ok(results)
    }

    pub fn run_multi_word(
        &self,
        template: &TemplateEntropy,
        missing_positions: &[usize],
    ) -> Result<Vec<Vec<u32>>> {
        let num_missing = missing_positions.len();
        if num_missing == 0 || num_missing > 4 {
            return Err(anyhow::anyhow!("WGPU engine supports 1-4 missing words"));
        }

        let mut all_results = Vec::new();

        if num_missing <= 2 {
            all_results = self.run(template, 0, 1)?;
        } else if num_missing == 3 {
            println!("[VERBOSE] Starting chunked GPU search for 3 missing words (32 calls x 268M)...");
            for i in 0..32 {
                let base_idx = i * 64;
                if i % 4 == 0 { println!("[VERBOSE] Processing chunk {}/32...", i); }
                let hits = self.run(template, base_idx as u32, 64)?;
                all_results.extend(hits);
                if all_results.len() > 10000 { break; } 
            }
        } else if num_missing == 4 {
            println!("[VERBOSE] Starting chunked GPU search for 4 missing words...");
            // 2048*2048 / 64 = 65536 calls
            for i in 0..65536 {
                let base_idx = i * 64;
                if i % 1000 == 0 { println!("[VERBOSE] Processing chunk {}/65536...", i); }
                let hits = self.run(template, base_idx as u32, 64)?;
                all_results.extend(hits);
                if all_results.len() > 10000 { break; }
            }
        }
        
        Ok(all_results)
    }
}

/// Facade for GPU operations, supporting both wgpu and C++ fallback
pub struct GpuEngine {
    wgpu_engine: Option<WgpuEngine>,
    cpp_tool_path: Option<String>,
}

impl GpuEngine {
    pub fn new(gpu_type: &str) -> Result<Self> {
        let wgpu_engine = if gpu_type == "wgpu" || gpu_type == "rust" {
            Some(pollster::block_on(WgpuEngine::new())?)
        } else {
            None
        };

        let cpp_tool_paths = ["../recovery", "./recovery", "/home/jim/recovery/recovery"];
        let mut cpp_tool_path = None;
        if gpu_type == "amd" || gpu_type == "cuda" {
            for path in &cpp_tool_paths {
                if std::path::Path::new(path).exists() {
                    cpp_tool_path = Some(path.to_string());
                    break;
                }
            }
        }

        Ok(Self {
            wgpu_engine,
            cpp_tool_path,
        })
    }

    pub fn is_available(&self) -> bool {
        self.wgpu_engine.is_some() || self.cpp_tool_path.is_some()
    }

    pub fn run_multi_word(
        &self,
        template: &TemplateEntropy,
        missing_positions: &[usize],
    ) -> Result<Vec<Vec<u32>>> {
        if let Some(ref wgpu) = self.wgpu_engine {
            return wgpu.run_multi_word(template, missing_positions);
        }
        Ok(Vec::new())
    }

    pub fn call_cpp_tool(
        &self,
        address: &str,
        words: &[Option<String>],
    ) -> Result<Option<Vec<String>>> {
        let tool_path = match self.cpp_tool_path {
            Some(ref path) => path,
            None => return Ok(None),
        };

        let mut cmd = std::process::Command::new(tool_path);
        cmd.arg("--gpu");
        cmd.arg("--address");
        cmd.arg(address);

        for word in words {
            match word {
                Some(w) => cmd.arg(w),
                None => cmd.arg("x"),
            };
        }

        let output = cmd.output().context("Failed to run C++ GPU tool")?;
        if !output.status.success() {
            return Err(anyhow::anyhow!("C++ GPU tool failed"));
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        for line in stdout.lines() {
            if line.starts_with("Mnemonic: ") {
                let mnemonic_str = line.trim_start_matches("Mnemonic: ");
                let words: Vec<String> = mnemonic_str
                    .split_whitespace()
                    .map(|s| s.to_string())
                    .collect();
                if words.len() == 24 {
                    return Ok(Some(words));
                }
            }
        }

        Ok(None)
    }
}
