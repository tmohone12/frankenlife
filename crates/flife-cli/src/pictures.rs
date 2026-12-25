//! Observer-only Windows export. Upload the compact cell list and grid bins
//! once per picture. No genomes or mutable engine state cross this boundary.
use flife_backend_metal::{
    Graphics,
    v7::{V7ColorMode, V7RenderStyle},
    v8::V8View,
};
use flife_core::CoreError;
use flife_engine::{v7_world::V7World, v8_world::V8World};
use wgpu::BufferUsages as Uses;

fn failed(detail: impl std::fmt::Display) -> CoreError {
    CoreError::StateConflict {
        operation: "render Windows GPU picture",
        detail: detail.to_string(),
    }
}

pub(crate) struct Pictures {
    gpu: Graphics,
    kernel: wgpu::ComputePipeline,
    table: Vec<[[u8; 4]; 4]>,
    buffers: Option<[wgpu::Buffer; 3]>,
}

pub(crate) struct V7Frames {
    world: V7World,
    device: flife_backend_metal::CellularDevice,
    pictures: Pictures,
}

impl V7Frames {
    pub(crate) fn new(world: V7World) -> Result<Self, CoreError> {
        Ok(Self {
            world,
            device: None,
            pictures: Pictures::open("gpu")?,
        })
    }

    pub(crate) fn step_n(&mut self, ticks: u64) -> Result<(), CoreError> {
        if self.device.is_none() {
            self.device = flife_backend_metal::cellular_device("gpu")?;
        }
        for _ in 0..ticks {
            let _ = self.world.step_with(&mut self.device)?;
        }
        Ok(())
    }
    pub(crate) fn tick(&self) -> u64 {
        self.world.tick().get()
    }
    pub(crate) fn population(&self) -> usize {
        self.world.organisms().len()
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "mirror the native V7 camera interface"
    )]
    pub(crate) fn render_frame_rgba8(
        &mut self,
        w: u32,
        h: u32,
        x: f32,
        y: f32,
        z: f32,
        style: V7RenderStyle,
        color: V7ColorMode,
        walls: bool,
        exposure: f32,
    ) -> Result<Vec<u8>, CoreError> {
        self.pictures.v7(
            &self.world,
            [w, h],
            [x, y],
            z,
            style,
            color,
            walls,
            exposure,
        )
    }
}

impl Pictures {
    pub(crate) fn open(api: &str) -> Result<Self, CoreError> {
        let gpu = Graphics::for_backend(api)?;
        let d = gpu.device();
        let module = d.create_shader_module(wgpu::include_wgsl!("pictures.wgsl"));
        gpu.check()?;
        let kernel = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cellular picture"),
            layout: None,
            module: &module,
            entry_point: Some("picture"),
            compilation_options: Default::default(),
            cache: None,
        });
        gpu.check()?;
        Ok(Self {
            gpu,
            kernel,
            table: Vec::new(),
            buffers: None,
        })
    }

    fn start(
        &mut self,
        view: &V8View,
        extent: [f32; 2],
        grid: [usize; 2],
        radius: f32,
        mode: [f32; 4],
        rows: usize,
    ) -> Result<(), CoreError> {
        let pixels = u64::from(view.width) * u64::from(view.height);
        let limit = self.gpu.device().limits();
        let max = u64::from(limit.max_storage_buffer_binding_size).min(limit.max_buffer_size);
        let count = grid[0]
            .checked_mul(grid[1])
            .ok_or_else(|| failed("grid size"))?;
        if pixels == 0
            || pixels > max / 4
            || view.width.max(view.height).div_ceil(16) > limit.max_compute_workgroups_per_dimension
            || !(1..=max / 16).contains(&(rows as u64))
            || view.scale <= 0.0
            || radius <= 0.0
            || ![
                view.scale,
                view.centre[0],
                view.centre[1],
                view.exposure,
                radius,
                view.scale * radius,
            ]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(failed("invalid view or buffer limit"));
        }
        let t = &mut self.table;
        t.clear();
        t.reserve(rows);
        t.push([view.width as f32, view.height as f32, extent[0], extent[1]].map(f32::to_le_bytes));
        t.push([view.centre[0], view.centre[1], view.scale, radius].map(f32::to_le_bytes));
        t.push(mode.map(f32::to_le_bytes));
        t.push([grid[0] as f32, grid[1] as f32, view.exposure, 0.0].map(f32::to_le_bytes));
        t.resize(4 + count, [[0; 4]; 4]);
        Ok(())
    }

    fn insert(&mut self, bin: usize, pos: [f32; 2], energy: f32) {
        let index = (self.table.len() as u32).to_le_bytes();
        let next = std::mem::replace(&mut self.table[4 + bin][3], index);
        self.table.push([
            pos[0].to_le_bytes(),
            pos[1].to_le_bytes(),
            energy.to_le_bytes(),
            next,
        ]);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "same camera controls as the V7 command"
    )]
    pub(crate) fn v7(
        &mut self,
        world: &V7World,
        size: [u32; 2],
        centre: [f32; 2],
        zoom: f32,
        style: V7RenderStyle,
        color: V7ColorMode,
        walls: bool,
        exposure: f32,
    ) -> Result<Vec<u8>, CoreError> {
        let f = &world.field;
        let [w, h] = [f.ww as f32, f.wh as f32];
        let scale = (size[0] as f32 / w).min(size[1] as f32 / h) * zoom.max(0.25);
        let r = world.v7_config().physics.cell_radius as f32;
        let mode = match style {
            V7RenderStyle::Auto if r * scale >= 3.2 => 2.,
            V7RenderStyle::Auto | V7RenderStyle::Darkfield => 1.,
            V7RenderStyle::OrganicVoronoi => 2.,
            V7RenderStyle::RawEnergy => 3.,
            V7RenderStyle::RawScent => 4.,
        };
        let view = V8View {
            width: size[0],
            height: size[1],
            centre,
            scale,
            exposure,
        };
        let n = f.gw * f.gh;
        let extra = if mode == 4. {
            n
        } else if mode == 3. {
            0
        } else {
            4 * world.organisms().len()
        };
        self.start(
            &view,
            [w, h],
            [f.gw, f.gh],
            r,
            [mode, color as u32 as f32, u8::from(f.clamp_y) as f32, 0.],
            4 + n + extra,
        )?;
        for i in 0..n {
            let wall = walls && f.barrier[i] != 0;
            self.table[4 + i] =
                [f.planes[i], f.planes[n + i], u8::from(wall) as f32, 0.].map(f32::to_le_bytes);
        }
        if mode == 4. {
            for i in 0..n {
                self.table
                    .push([2, 3, 4, 5].map(|p| f.planes[p * n + i].to_le_bytes()));
            }
        } else if mode < 3. {
            for o in world.organisms().iter().rev() {
                let x = ((o.pos[0] / f.ww * f.gw as f64) as usize).min(f.gw - 1);
                let y = ((o.pos[1] / f.wh * f.gh as f64) as usize).min(f.gh - 1);
                self.insert(y * f.gw + x, o.pos.map(|x| x as f32), o.energy as f32);
                self.table.push(
                    [o.vel[0] as f32, o.vel[1] as f32, o.last_share, o.last_bite]
                        .map(f32::to_le_bytes),
                );
                self.table.push(o.state.map(f32::to_le_bytes));
                self.table.push(o.genome.gene_id.map(f32::to_le_bytes));
            }
        }
        self.render(&view)
    }

    pub(crate) fn v8(&mut self, world: &V8World, view: &V8View) -> Result<Vec<u8>, CoreError> {
        let cfg = world.config().config();
        let [w, h] = [
            cfg.world.grid_width as usize,
            cfg.world.grid_height as usize,
        ];
        let r = flife_field::v8::v8_table(world.config())?
            .visual
            .cell_radius as f32;
        let cells = &world.state().cells;
        let live = cells.iter().filter(|c| c.alive()).count();
        self.start(
            view,
            [w as f32, h as f32],
            [w, h],
            r,
            [8., 0., 0., cfg.population.initial_energy as f32],
            4 + w * h + 2 * live,
        )?;
        for c in cells.iter().rev().filter(|c| c.alive()) {
            let bin = (c.pos[1] as usize).min(h - 1) * w + (c.pos[0] as usize).min(w - 1);
            self.insert(bin, c.pos, c.energy);
            let hue = ((c.lineage % 65535) as f64 * 0.6180339887498949).fract() as f32;
            self.table.push([hue, 0., 0., 0.].map(f32::to_le_bytes));
        }
        self.render(view)
    }

    fn render(&mut self, view: &V8View) -> Result<Vec<u8>, CoreError> {
        let d = self.gpu.device();
        let queue = self.gpu.queue();
        let input = self.table.as_flattened().as_flattened();
        let bytes = input.len() as u64;
        let size = u64::from(view.width) * u64::from(view.height) * 4;
        if self
            .buffers
            .as_ref()
            .is_none_or(|b| b[0].size() < bytes || b[1].size() != size)
        {
            let buffer = |size, usage| {
                d.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let cap = bytes
                .next_power_of_two()
                .min(u64::from(d.limits().max_storage_buffer_binding_size))
                .min(d.limits().max_buffer_size);
            self.buffers = Some([
                buffer(cap, Uses::STORAGE | Uses::COPY_DST),
                buffer(size, Uses::STORAGE | Uses::COPY_SRC),
                buffer(size, Uses::MAP_READ | Uses::COPY_DST),
            ]);
            self.gpu.check()?;
        }
        let b = self
            .buffers
            .as_ref()
            .ok_or_else(|| failed("missing buffers"))?;
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.kernel.get_bind_group_layout(0),
            entries: &[0, 1].map(|binding| wgpu::BindGroupEntry {
                binding,
                resource: b[binding as usize].as_entire_binding(),
            }),
        });
        queue.write_buffer(&b[0], 0, input);
        let mut encoder = d.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.kernel);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(view.width.div_ceil(16), view.height.div_ceil(16), 1);
        }
        encoder.copy_buffer_to_buffer(&b[1], 0, &b[2], 0, size);
        queue.submit([encoder.finish()]);
        let slice = b[2].slice(..);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |status| {
            let _ = tx.send(status);
        });
        d.poll(wgpu::PollType::wait_indefinitely())
            .map_err(failed)?;
        rx.recv().map_err(failed)?.map_err(failed)?;
        let rgba = slice.get_mapped_range().to_vec();
        b[2].unmap();
        self.gpu.check()?;
        Ok(rgba)
    }
}
