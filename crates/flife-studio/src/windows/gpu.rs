//! Windows Studio rasterization. The simulation and the main thread own
//! separate queues. The CPU window receives only the final sRGB pixels.
use super::{CoreError, FrameBuffer, FrameLayout, PixelFormat, failed};
use flife_backend_metal::Graphics;
use fmn_core::color::LinearRgba;
use fmn_render::{Bloom, SurfaceMaterial, TextureWrap, ThreeDCamera, ThreeDDraw, TrueDotDraw};
use std::sync::mpsc;
use wgpu::BufferUsages as Uses;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const HEADER: usize = 53 * 16;

#[derive(Debug)]
pub(crate) struct Renderer {
    gpu: Graphics,
    paint: wgpu::RenderPipeline,
    post: [wgpu::ComputePipeline; 2],
    frame: Option<Frame>,
    scene: Vec<u8>,
    offsets: Vec<[u8; 4]>,
}

#[derive(Debug)]
struct Frame {
    size: [u32; 2],
    surface: wgpu::TextureView,
    input: wgpu::Buffer,
    pixels: wgpu::Buffer,
    download: wgpu::Buffer,
    groups: [wgpu::BindGroup; 3],
}

fn rgba(c: LinearRgba) -> [f32; 4] {
    [c.r, c.g, c.b, c.a].map(|v| v as f32)
}
fn push(bytes: &mut Vec<u8>, data: [f32; 4]) {
    bytes.extend_from_slice(data.map(f32::to_le_bytes).as_flattened());
}
fn dot(bytes: &mut Vec<u8>, offsets: &mut Vec<[u8; 4]>, d: TrueDotDraw) {
    if d.radius <= 0.0 {
        return;
    }
    offsets.push(((bytes.len() / 16) as u32).to_le_bytes());
    push(bytes, [1.0, d.anti_alias_width as f32, 0.0, 0.0]);
    push(
        bytes,
        [d.center[0], d.center[1], d.center[2], d.radius].map(|x| x as f32),
    );
    push(bytes, rgba(d.color));
    push(
        bytes,
        [d.shading[0], d.shading[1], d.shading[2], d.glow_factor].map(|x| x as f32),
    );
}

impl Renderer {
    pub(crate) fn open() -> Result<Option<Self>, CoreError> {
        Self::for_backend("auto")
    }
    pub(crate) fn api(&self) -> &'static str {
        self.gpu.api()
    }
    pub(crate) fn for_backend(api: &str) -> Result<Option<Self>, CoreError> {
        let gpu = match Graphics::for_backend(api) {
            Err(CoreError::MissingCapability { .. }) => return Ok(None),
            other => other?,
        };
        let d = gpu.device();
        let module = d.create_shader_module(wgpu::include_wgsl!("scene.wgsl"));
        gpu.check()?;
        let paint = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("FrankenManim Studio draw list"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vertex"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: FORMAT,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let post = ["horizontal", "finish"].map(|name| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        gpu.check()?;
        Ok(Some(Self {
            gpu,
            paint,
            post,
            frame: None,
            scene: Vec::new(),
            offsets: Vec::new(),
        }))
    }

    fn allocate(&self, size: [u32; 2], bytes: u64) -> Result<Frame, CoreError> {
        let [width, height] = size;
        let d = self.gpu.device();
        let limits = d.limits();
        let max = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        let pixels = u64::from(width) * u64::from(height);
        if pixels == 0
            || width.max(height) > limits.max_texture_dimension_2d
            || pixels > max / 8
            || bytes > max
        {
            return Err(failed("frame exceeds GPU texture or buffer limits"));
        }
        let buffer = |size, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let input = buffer(
            bytes.next_power_of_two().min(max),
            Uses::COPY_DST | Uses::STORAGE,
        );
        let blur = buffer(pixels * 8, Uses::STORAGE);
        let download = buffer(pixels * 4, Uses::COPY_DST | Uses::MAP_READ);
        let pixels = buffer(pixels * 4, Uses::STORAGE | Uses::COPY_SRC);
        let surface = d
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        self.gpu.check()?;
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&surface),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: blur.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: pixels.as_entire_binding(),
            },
        ];
        let bind = |layout: &wgpu::BindGroupLayout, n| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout,
                entries: &entries[..n],
            })
        };
        let groups = [
            bind(&self.paint.get_bind_group_layout(0), 1),
            bind(&self.post[0].get_bind_group_layout(0), 3),
            bind(&self.post[1].get_bind_group_layout(0), 4),
        ];
        self.gpu.check()?;
        Ok(Frame {
            size,
            surface,
            input,
            pixels,
            download,
            groups,
        })
    }

    fn pack(
        &mut self,
        camera: &ThreeDCamera,
        draws: &[ThreeDDraw<'_>],
        bloom: Option<&Bloom>,
    ) -> Result<u32, CoreError> {
        let c = camera.camera();
        let (w, h) = c.pixel_shape();
        let light = c.light_source_position();
        let eye = c.location();
        let scene = &mut self.scene;
        let offsets = &mut self.offsets;
        scene.clear();
        offsets.clear();
        let taps = bloom.map_or(&[][..], Bloom::taps);
        if taps.len() > 196 {
            return Err(failed("unsupported bloom radius"));
        }
        push(
            scene,
            [
                w as f32,
                h as f32,
                taps.len() as f32,
                bloom.map_or(0.0, Bloom::strength),
            ],
        );
        push(scene, [eye[0], eye[1], eye[2], 0.0].map(|v| v as f32));
        push(
            scene,
            [light[0], light[1], light[2], c.pixel_size()].map(|v| v as f32),
        );
        push(
            scene,
            [
                (2.0 / (c.pixel_size() * f64::from(w))) as f32,
                (2.0 / (c.pixel_size() * f64::from(h))) as f32,
                c.frame().focal_distance().recip() as f32,
                0.0,
            ],
        );
        for x in taps {
            scene.extend_from_slice(&x.to_le_bytes());
        }
        scene.resize(HEADER, 0);
        for draw in draws {
            match *draw {
                ThreeDDraw::DotCloud(cloud) => {
                    scene.reserve(cloud.dots.len().saturating_mul(64));
                    offsets.reserve(cloud.dots.len());
                    for &d in cloud.dots {
                        dot(scene, offsets, cloud.true_dot(d));
                    }
                }
                ThreeDDraw::TrueDot(d) => dot(scene, offsets, d),
                ThreeDDraw::Vector(_) => {
                    return Err(failed("vector draws require CPU rasterization"));
                }
                ThreeDDraw::Surface(surface) => {
                    let tag = match surface.material {
                        SurfaceMaterial::VertexColor => [0.0; 4],
                        SurfaceMaterial::Texture(material) => {
                            let tex = material.light;
                            let first = scene.len() / 16;
                            let wrap = match (material.sampler.wrap_u, material.sampler.wrap_v) {
                                (TextureWrap::Repeat, TextureWrap::Repeat) => 2.0,
                                (TextureWrap::ClampToEdge, TextureWrap::ClampToEdge) => 3.0,
                                _ => return Err(failed("unsupported Studio texture wrap")),
                            };
                            for y in 0..tex.height() {
                                for x in 0..tex.width() {
                                    let p = tex
                                        .texel(x, y)
                                        .ok_or_else(|| failed("texture dimensions"))?;
                                    push(
                                        scene,
                                        [p.r * p.a, p.g * p.a, p.b * p.a, p.a].map(|v| v as f32),
                                    );
                                }
                            }
                            [
                                wrap,
                                f32::from_bits(u32::try_from(first).map_err(failed)?),
                                tex.width() as f32,
                                tex.height() as f32,
                            ]
                        }
                    };
                    for &tri in surface.mesh.indices().as_chunks::<3>().0 {
                        offsets.push(((scene.len() / 16) as u32).to_le_bytes());
                        push(scene, tag);
                        let vertices = tri.map(|i| surface.mesh.vertices()[i as usize]);
                        for v in vertices {
                            let p = c
                                .project(v.point, surface.is_fixed_in_frame)
                                .ndc()
                                .ok_or_else(|| failed("camera projection"))?;
                            push(scene, [p[0], p[1], v.uv[0], v.uv[1]].map(|v| v as f32));
                        }
                        for v in vertices {
                            let mut color = rgba(v.color);
                            color[3] = if tag[0] > 0.0 {
                                v.opacity as f32
                            } else {
                                color[3] * v.opacity as f32
                            };
                            push(scene, color);
                        }
                    }
                }
            }
        }
        // A four-byte index keeps mixed triangles and dots in paint order
        // without padding each dot to a triangle or copying the whole list.
        let base = u32::try_from(scene.len() / 16).map_err(failed)?;
        scene[60..64].copy_from_slice(&base.to_le_bytes());
        scene.extend_from_slice(offsets.as_flattened());
        scene.resize(scene.len().next_multiple_of(16), 0);
        u32::try_from(offsets.len()).map_err(failed)
    }

    pub(crate) fn draw(
        &mut self,
        camera: &ThreeDCamera,
        draws: &[ThreeDDraw<'_>],
        bloom: Option<&Bloom>,
    ) -> Result<FrameBuffer, CoreError> {
        self.gpu.check()?;
        let count = self.pack(camera, draws, bloom)?;
        let c = camera.camera();
        let (w, h) = c.pixel_shape();
        let bytes = self.scene.len() as u64;
        if self
            .frame
            .as_ref()
            .is_none_or(|f| f.size != [w, h] || f.input.size() < bytes)
        {
            self.frame = Some(self.allocate([w, h], bytes)?);
        }
        let f = self
            .frame
            .as_ref()
            .ok_or_else(|| failed("frame allocation"))?;
        let dev = self.gpu.device();
        let queue = self.gpu.queue();
        queue.write_buffer(&f.input, 0, &self.scene);
        let mut encoder = dev.create_command_encoder(&Default::default());
        let bg = c.background();
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &f.surface,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: bg.r * bg.a,
                            g: bg.g * bg.a,
                            b: bg.b * bg.a,
                            a: bg.a,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.paint);
            pass.set_bind_group(0, &f.groups[0], &[]);
            pass.draw(0..6, 0..count);
        }
        for p in usize::from(bloom.is_none())..2 {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.post[p]);
            pass.set_bind_group(0, &f.groups[p + 1], &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        encoder.copy_buffer_to_buffer(&f.pixels, 0, &f.download, 0, f.pixels.size());
        queue.submit([encoder.finish()]);
        let mut frame =
            FrameBuffer::new(FrameLayout::tight(PixelFormat::Rgba8, w, h).map_err(failed)?);
        let slice = f.download.slice(..);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        dev.poll(wgpu::PollType::wait_indefinitely())
            .map_err(failed)?;
        rx.recv().map_err(failed)?.map_err(failed)?;
        frame
            .as_bytes_mut()
            .copy_from_slice(&slice.get_mapped_range());
        f.download.unmap();
        self.gpu.check()?;
        Ok(frame)
    }
}

#[test]
fn vulkan_frames_follow_the_live_reference_view() {
    use flife_core::ValidatedConfig;
    use flife_engine::{Arrangement, NumericalProfile, World};
    use flife_manim::{Look, WorldView};
    use flife_render::Epoch;
    for api in ["vulkan", "dx12"] {
        let Some(mut gpu) = Renderer::for_backend(api).expect("graphics device") else {
            continue;
        };
        let cfg = ValidatedConfig::from_toml(include_str!(
            "../../../../presets/reference-small-world.toml"
        ))
        .expect("config");
        let mut world = World::found(
            &cfg,
            Arrangement::FreeList,
            NumericalProfile::reference_f32().expect("profile"),
        )
        .expect("world");
        for (look, size) in [
            (Look::Raw, [320, 200]),
            (Look::Sphere, [481, 319]),
            (Look::Glow, [481, 319]),
        ] {
            let _ = world.step().expect("tick");
            let digest = world.digest();
            let epoch = Epoch::standalone(&world).expect("epoch");
            let mut view = WorldView::for_epoch(&epoch, size, [2, 5, 9]).expect("view");
            let mut style = view.style();
            style.look = look;
            view.set_style(style);
            view.set_bloom(Some(0.28)).expect("bloom");
            view.show(&epoch).expect("show");
            let job = view.job().expect("job");
            let cpu = super::render(&job, size, 2).expect("CPU frame");
            let result = gpu
                .draw(view.camera(), &view.draws().expect("draws"), job.bloom())
                .expect("GPU frame");
            let pixels = result.as_bytes();
            assert_eq!(pixels.len(), cpu.as_bytes().len());
            assert!(
                pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|p| p[0] > 32 || p[1] > 32 || p[2] > 32)
                    .count()
                    > 500
            );
            // Different hardware blend/coverage rules can change edge pixels.
            // Bound mean byte error on actual RGB channels, excluding opaque alpha.
            let error: u64 = pixels
                .iter()
                .zip(cpu.as_bytes())
                .enumerate()
                .filter(|(i, _)| i % 4 != 3)
                .map(|(_, (&a, &b))| u64::from(a.abs_diff(b)))
                .sum();
            let samples = (pixels.len() / 4 * 3) as u64;
            assert!(
                error < samples * 2,
                "{look:?} mean RGB error {error}/{samples}"
            );
            assert_eq!(world.digest(), digest);
        }
    }
}
