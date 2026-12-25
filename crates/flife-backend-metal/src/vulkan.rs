//! Windows controller dispatch. A slot is a cache address only. Its generation
//! and genome must match before the resident weights can be used.

use super::{
    ArenaSlot, BackendBudget, ControllerBackend, ControllerJob, CoreError, DenseTopology,
    FlatControllerJob, FlatOutputs, GenomeId, RawOutputs, Weights,
};
use flife_neural::ControllerScratch;
use std::sync::{Arc, OnceLock, mpsc};
use wgpu::BufferUsages as Uses;

pub(super) mod cellular;

/// The same adapter selection and fault reporting for a separate Studio
/// graphics queue. The simulation never waits on a frame submission.
#[derive(Debug)]
pub struct Graphics(Vulkan);

impl Graphics {
    /// Open the Windows graphics device.
    pub fn open() -> Result<Self, CoreError> {
        Self::for_backend("gpu")
    }
    /// Use the controller's requested API for presentation and exports.
    pub fn for_backend(api: &str) -> Result<Self, CoreError> {
        Vulkan::open_on(
            BackendBudget {
                bytes: 0,
                organisms: 0,
            },
            api,
        )
        .map(Self)
    }
    /// Actual graphics API in use.
    pub fn api(&self) -> &'static str {
        self.0.api
    }
    /// Validated GPU object factory.
    pub fn device(&self) -> &wgpu::Device {
        &self.0.device
    }
    /// Submission queue for this renderer.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.0.queue
    }
    /// Reject frames after a validation failure or device loss.
    pub fn check(&self) -> Result<(), CoreError> {
        self.0.check()
    }
    /// Selected graphics adapter.
    pub fn name(&self) -> &str {
        &self.0.name
    }
}

fn fault(msg: impl std::fmt::Display) -> CoreError {
    CoreError::StateConflict {
        operation: "Windows GPU execution",
        detail: msg.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flife_neural::ReferenceController;

    #[test]
    fn resident_controllers_follow_identity_and_match_the_cpu() {
        let top = DenseTopology::new(&[64, 32]).expect("topology");
        let params = |seed: u32| {
            let mut x = seed;
            (0..top.parameter_count())
                .map(|_| {
                    x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                    (x as i32 as f32) * (0.25 / 2147483648.0)
                })
                .collect::<Vec<_>>()
        };
        let a = params(17);
        let b = params(42);
        let ca = ReferenceController::new(&top, a.as_slice(), 4.0).expect("a");
        let cb = ReferenceController::new(&top, b.as_slice(), 4.0).expect("b");
        let first = FlatControllerJob {
            genome: GenomeId::new(1),
            slot: ArenaSlot::new(0, 0, 1),
            controller: ca,
        };
        let other = FlatControllerJob {
            genome: GenomeId::new(2),
            slot: ArenaSlot::new(0, 1, 1),
            controller: cb,
        };
        let child = FlatControllerJob {
            genome: GenomeId::new(3),
            slot: ArenaSlot::new(0, 0, 2),
            controller: cb,
        };
        let budget = BackendBudget {
            bytes: 8 << 20,
            organisms: 2,
        };
        for api in ["vulkan", "dx12"] {
            let mut gpu = match Vulkan::open_on(budget, api) {
                Err(CoreError::MissingCapability { .. }) => continue,
                other => other.expect("Windows GPU"),
            };
            let mut out = FlatOutputs::default();
            let mut scratch = ControllerScratch::new(&top).expect("scratch");
            for (jobs, values) in [
                ([first, other], &a),
                ([other, first], &b),
                ([child, other], &a),
            ] {
                gpu.evaluate_flat_f32(&jobs, 104, &values[..208], &[1, 1], &mut out)
                    .expect("dispatch");
                assert!(gpu.resident_bytes() <= budget.bytes);
                for (i, job) in jobs.iter().enumerate() {
                    let expected = job
                        .controller
                        .evaluate_raw_f32_inputs(&values[i * 104..(i + 1) * 104], &mut scratch)
                        .expect("reference");
                    let actual = out.row(i).expect("executed on device");
                    assert_eq!(actual.len(), expected.as_slice().len());
                    assert!(
                        actual
                            .iter()
                            .zip(expected.as_slice())
                            .all(|(x, y)| x.to_bits() == y.to_bits())
                    );
                }
            }
            gpu.evaluate_flat_f32(&[child, other], 104, &a[..208], &[0, 1], &mut out)
                .expect("defer invalid");
            assert_eq!(out.valid, [0, 1]);
            gpu.evaluate_flat_f32(&[first, child], 104, &a[..208], &[1, 1], &mut out)
                .expect("duplicate slot");
            assert_eq!(out.valid, [1, 0]);
            if gpu
                .device
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY)
            {
                assert!(gpu.last_device_nanoseconds() > 0);
            }
            gpu.release_slots(&[first.slot, other.slot]);
            assert_eq!(gpu.resident_bytes(), 0);
            gpu.evaluate_flat_f32(&[child], 104, &a[..104], &[1], &mut out)
                .expect("fresh bank");
            assert_eq!(out.valid, [1]);
            gpu.forget();
            assert_eq!(gpu.resident_bytes(), 0);

            // Compact genomes are widened on the GPU, including binary16
            // subnormals. Compare against the canonical host widening.
            use flife_core::binary16::F16;
            let mut half: Vec<_> = a.iter().map(|&x| F16::from_f64(f64::from(x))).collect();
            half[0] = F16::from_bits(1);
            half[1] = F16::from_bits(0x83ff);
            let compact = FlatControllerJob {
                controller: ReferenceController::new(&top, half.as_slice(), 4.0).expect("compact"),
                ..first
            };
            gpu.evaluate_flat_f32(&[compact], 104, &a[..104], &[1], &mut out)
                .expect("compact dispatch");
            let reference = compact
                .controller
                .evaluate_raw_f32_inputs(&a[..104], &mut scratch)
                .expect("compact reference");
            assert_eq!(out.row(0).expect("compact result"), reference.as_slice());
            gpu.evaluate_flat_f32(&[compact], 104, &a[..103], &[1], &mut out)
                .expect_err("short input");
            assert!(out.valid.is_empty());
            assert_eq!(gpu.resident_bytes(), 0);
        }
    }
}

#[derive(Debug)]
pub(super) struct Vulkan {
    name: String,
    api: &'static str,
    cache_limit: u64,
    device: wgpu::Device,
    queue: wgpu::Queue,
    failure: Arc<OnceLock<String>>,
    budget: BackendBudget,
    bank: Option<Bank>,
    elapsed_ns: u64,
}

#[derive(Debug)]
struct Bank {
    topology: u32,
    widths: [usize; 4],
    compact: bool,
    portable: bool,
    pitch: usize,
    bytes: u64,
    owners: Vec<Option<(ArenaSlot, GenomeId)>>,
    selected: Vec<bool>,
    timing: Option<(wgpu::QuerySet, wgpu::Buffer)>,
    weights: wgpu::Buffer,
    inputs: wgpu::Buffer,
    results: wgpu::Buffer,
    readback: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    packet: Vec<u8>,
    packed: Vec<u8>,
    rows: Vec<usize>,
    verified: bool,
}

fn shape(t: &DenseTopology) -> Option<[usize; 4]> {
    let &[a, b] = t.hidden_widths() else {
        return None;
    };
    let widths = [
        t.input_width(),
        a as usize,
        b as usize,
        t.raw_output_width(),
    ];
    widths
        .iter()
        .all(|n| (1..=128).contains(n))
        .then_some(widths)
}

impl Vulkan {
    pub(super) fn open_on(budget: BackendBudget, api: &str) -> Result<Self, CoreError> {
        let backends = match api {
            "vulkan" => wgpu::Backends::VULKAN,
            "dx12" => wgpu::Backends::DX12,
            "auto" | "gpu" => wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            _ => return Err(fault("unknown Windows graphics backend")),
        };
        let wanted = std::env::var("FLIFE_GPU_ADAPTER")
            .unwrap_or_default()
            .to_lowercase();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let mut adapters = instance.enumerate_adapters(backends);
        adapters.sort_by_key(|a| {
            let info = a.get_info();
            std::cmp::Reverse((
                info.device_type == wgpu::DeviceType::DiscreteGpu,
                info.device_type == wgpu::DeviceType::IntegratedGpu,
                info.backend == wgpu::Backend::Vulkan,
                a.features().contains(wgpu::Features::SHADER_F64),
                a.limits().max_buffer_size,
            ))
        });
        let mut failures = Vec::new();
        for adapter in adapters {
            let info = adapter.get_info();
            if info.device_type == wgpu::DeviceType::Cpu
                || !info.name.to_lowercase().contains(&wanted)
            {
                continue;
            }
            match Self::request(&adapter, budget) {
                Ok(device) => return Ok(device),
                Err(e) => failures.push(format!("{}: {e}", info.name)),
            }
        }
        Err(CoreError::MissingCapability {
            capability: format!(
                "Windows {api} hardware matching '{wanted}' with compute and storage buffers. {}",
                failures.join(", ")
            ),
        })
    }

    fn request(adapter: &wgpu::Adapter, budget: BackendBudget) -> Result<Self, CoreError> {
        let info = adapter.get_info();
        let limits = adapter.limits();
        let api = if info.backend == wgpu::Backend::Dx12 {
            "dx12"
        } else {
            "vulkan"
        };
        // FXC and integrated adapters need only ordered F32 instructions.
        let mut features = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
        if api == "vulkan" {
            features |= adapter.features() & wgpu::Features::SHADER_F64;
        }
        let max = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size))
            .min(1 << 30);
        let cache_limit = if info.device_type == wgpu::DeviceType::DiscreteGpu {
            8 * max
        } else {
            max.min(512 << 20)
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            required_limits: wgpu::Limits {
                max_buffer_size: limits.max_buffer_size.min(1 << 30),
                max_storage_buffer_binding_size:
                    limits.max_storage_buffer_binding_size.min(1 << 30),
                ..wgpu::Limits::downlevel_defaults().using_resolution(limits.clone())
            },
            ..Default::default()
        }))
        .map_err(fault)?;
        let failure = Arc::new(OnceLock::new());
        let errors = Arc::clone(&failure);
        device.on_uncaptured_error(Arc::new(move |err: wgpu::Error| {
            let _ = errors.set(err.to_string());
        }));
        let lost = Arc::clone(&failure);
        device.set_device_lost_callback(move |reason, msg| {
            let _ = lost.set(format!("{reason:?}: {msg}"));
        });
        Ok(Self {
            name: info.name,
            api,
            cache_limit,
            device,
            queue,
            failure,
            budget,
            bank: None,
            elapsed_ns: 0,
        })
    }

    fn check(&self) -> Result<(), CoreError> {
        self.failure.get().map_or(Ok(()), |err| Err(fault(err)))
    }

    fn allocate(
        &self,
        job: &FlatControllerJob<'_>,
        widths: [usize; 4],
    ) -> Result<Option<Bank>, CoreError> {
        let [input, first, second, out] = widths;
        let compact = matches!(job.controller.parameters(), Weights::F16(_));
        let params = job.controller.topology().parameter_count() as u64;
        // Keep the canonical dtype. Each genome begins at a word boundary,
        // including odd parameter counts in the compact profile.
        let stride = if compact { params.div_ceil(2) } else { params } * 4;
        let device = &self.device;
        let limits = device.limits();
        let max_buffer = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        let portable = !device.features().contains(wgpu::Features::SHADER_F64);
        let pitch = if portable {
            input.max(first).max(second)
        } else {
            input
        };
        let input_bytes = (pitch as u64 + 1) * 4;
        let output_bytes = (if portable {
            out.max(first).max(second)
        } else {
            out
        } as u64
            + 1)
            * 4;
        // Input packet on host, staging and device. Results on device and
        // readback. Bound pending parameter writes by fencing upload batches.
        let per_row = stride + 3 * input_bytes + 2 * output_bytes + 64;
        let fixed = stride * 129 + 64;
        let count = (self
            .budget
            .bytes
            .min(self.cache_limit)
            .saturating_sub(fixed)
            / per_row)
            .min(self.budget.organisms)
            .min(max_buffer / stride)
            .min(max_buffer.saturating_sub(8) / input_bytes)
            .min(max_buffer.saturating_sub(16) / output_bytes)
            .min(u64::from(limits.max_compute_workgroups_per_dimension));
        if count == 0 {
            return Ok(None);
        }
        let shader = device.create_shader_module(if portable {
            wgpu::include_wgsl!("vulkan/portable.wgsl")
        } else {
            wgpu::include_wgsl!("vulkan.wgsl")
        });
        self.check()?;
        let constants = [
            ("compact", f64::from(compact)),
            ("inputs", input as f64),
            ("first", first as f64),
            ("second", second as f64),
            ("outputs", out as f64),
        ];
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("FrankenLife independent controllers"),
            layout: None,
            module: &shader,
            entry_point: Some("forward"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            cache: None,
        });
        self.check()?;
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let weights = buffer(
            "resident genomes",
            count * stride,
            Uses::STORAGE | Uses::COPY_DST,
        );
        let inputs = buffer(
            "sensors",
            count * input_bytes + 8,
            Uses::STORAGE | Uses::COPY_DST,
        );
        let results = buffer(
            "linear actions",
            count * output_bytes,
            Uses::STORAGE | Uses::COPY_SRC,
        );
        let timing = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| {
                let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("controller dispatch"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                });
                (
                    queries,
                    buffer("timestamps", 16, Uses::QUERY_RESOLVE | Uses::COPY_SRC),
                )
            });
        let readback = buffer(
            "readback",
            count * output_bytes + 16,
            Uses::MAP_READ | Uses::COPY_DST,
        );
        self.check()?;
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: weights.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: inputs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: results.as_entire_binding(),
                },
            ],
        });
        self.check()?;
        Ok(Some(Bank {
            topology: job.slot.topology(),
            widths,
            compact,
            portable,
            pitch,
            bytes: fixed + count * per_row,
            owners: vec![None; count as usize],
            selected: vec![false; count as usize],
            timing,
            weights,
            inputs,
            results,
            readback,
            pipeline,
            group,
            packet: vec![0; (count * input_bytes + 8) as usize],
            packed: vec![0; stride as usize],
            rows: Vec::with_capacity(count as usize),
            verified: false,
        }))
    }

    fn run(
        &mut self,
        jobs: &[FlatControllerJob<'_>],
        input: usize,
        x: &[f32],
        finite: &[u8],
        out: &mut FlatOutputs,
    ) -> Result<(), CoreError> {
        self.check()?;
        if jobs.len().checked_mul(input) != Some(x.len())
            || jobs.len() != finite.len()
            || input == 0
        {
            return Err(fault("inconsistent sensor buffer lengths"));
        }
        let Some(head) = jobs.first() else {
            return Ok(());
        };
        let width = head.controller.topology().raw_output_width();
        out.prepare(jobs.len(), width)?;
        if self.bank.is_none()
            && let Some((job, widths)) = jobs
                .iter()
                .find_map(|job| Some((job, shape(job.controller.topology())?)))
        {
            self.bank = self.allocate(job, widths)?;
        }
        let Some(bank) = &mut self.bank else {
            return Ok(());
        };
        if input != bank.widths[0] || width != bank.widths[3] {
            return Ok(());
        }
        bank.packet[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        let row_bytes = (bank.pitch + 1) * 4;
        bank.rows.clear();
        bank.selected.fill(false);
        let mut uploads = 0;
        for (i, job) in jobs.iter().enumerate() {
            let slot = job.slot.slot() as usize;
            if finite[i] == 0
                || job.slot.topology() != bank.topology
                || slot >= bank.owners.len()
                || bank.selected[slot]
                || matches!(job.controller.parameters(), Weights::F16(_)) != bank.compact
                || shape(job.controller.topology()) != Some(bank.widths)
                || bank.rows.len() >= bank.owners.len()
            {
                continue;
            }
            let values = &x[i * input..(i + 1) * input];
            // Validate and serialize in one vectorizable pass over each
            // contiguous sensor row. Reuse the row when a job is deferred.
            let start = 8 + bank.rows.len() * row_bytes;
            let packet = &mut bank.packet[start + 4..start + row_bytes];
            let mut invalid = false;
            for (&v, word) in values.iter().zip(packet.as_chunks_mut::<4>().0) {
                *word = v.to_le_bytes();
                invalid |= !v.is_finite() | ((v != 0.0) & (v.abs() < 1e-22));
            }
            if invalid {
                continue;
            }
            let owner = Some((job.slot, job.genome));
            let offset = slot * bank.packed.len();
            if bank.owners[slot] != owner {
                if !bank.pack(job) {
                    continue;
                }
                self.queue
                    .write_buffer(&bank.weights, offset as u64, &bank.packed);
                bank.owners[slot] = owner;
                uploads += 1;
                if uploads == 128 {
                    self.queue.submit([]);
                    self.device
                        .poll(wgpu::PollType::wait_indefinitely())
                        .map_err(fault)?;
                    uploads = 0;
                }
            }
            // A second generation at this address must never overwrite
            // the weights of an earlier job in this same dispatch.
            bank.selected[slot] = true;
            bank.rows.push(i);
            let base = offset / if bank.compact { 2 } else { 4 };
            bank.packet[start..start + 4].copy_from_slice(&(base as u32).to_le_bytes());
        }
        if bank.rows.is_empty() {
            return Ok(());
        }
        let used = 8 + bank.rows.len() * row_bytes;
        if bank.portable {
            for layer in 0..2 {
                bank.hidden_layer(&self.device, &self.queue, used, layer)?;
            }
            bank.packet[4..8].copy_from_slice(&2u32.to_le_bytes());
        }
        self.queue
            .write_buffer(&bank.inputs, 0, &bank.packet[..used]);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("independent controllers"),
                timestamp_writes: bank.timing.as_ref().map(|(queries, _)| {
                    wgpu::ComputePassTimestampWrites {
                        query_set: queries,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }
                }),
            });
            pass.set_pipeline(&bank.pipeline);
            pass.set_bind_group(0, &bank.group, &[]);
            pass.dispatch_workgroups(bank.rows.len() as u32, 1, 1);
        }
        let bytes = (bank.rows.len() * (width + 1) * 4) as u64;
        encoder.copy_buffer_to_buffer(&bank.results, 0, &bank.readback, 0, bytes);
        let mut end = bytes;
        if let Some((queries, timestamps)) = &bank.timing {
            encoder.resolve_query_set(queries, 0..2, timestamps, 0);
            encoder.copy_buffer_to_buffer(timestamps, 0, &bank.readback, bytes, 16);
            end += 16;
        }
        self.queue.submit([encoder.finish()]);
        let slice = bank.readback.slice(..end);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(fault)?;
        rx.recv().map_err(fault)?.map_err(fault)?;
        {
            let data = slice.get_mapped_range();
            if let [start, stop] = data[bytes as usize..].as_chunks::<8>().0 {
                let ticks = u64::from_le_bytes(*stop).saturating_sub(u64::from_le_bytes(*start));
                self.elapsed_ns =
                    (ticks as f64 * f64::from(self.queue.get_timestamp_period())) as u64;
            }
            for (&row, raw) in bank.rows.iter().zip(data.chunks_exact((width + 1) * 4)) {
                if raw[..4] != [0; 4] {
                    continue;
                }
                let dest = &mut out.values[row * width..(row + 1) * width];
                let mut valid = true;
                for (v, bits) in dest.iter_mut().zip(raw[4..].as_chunks::<4>().0) {
                    *v = f32::from_le_bytes(*bits);
                    valid &= v.is_finite();
                }
                out.valid[row] = u8::from(valid);
            }
        }
        bank.readback.unmap();
        if !bank.verified {
            // Qualify the installed driver on the first real batch. Never
            // publish mismatched data; the engine retries on its reference.
            let mut scratch = ControllerScratch::new(jobs[bank.rows[0]].controller.topology())?;
            for &i in &bank.rows {
                if out.valid[i] == 0 {
                    continue;
                }
                let expected = jobs[i]
                    .controller
                    .evaluate_raw_f32_inputs(&x[i * input..(i + 1) * input], &mut scratch)?;
                if expected
                    .as_slice()
                    .iter()
                    .zip(&out.values[i * width..])
                    .any(|(a, b)| a.to_bits() != b.to_bits())
                {
                    return Err(fault(format!(
                        "GPU controller differs from reference at row {i}"
                    )));
                }
                bank.verified = true;
            }
        }
        self.check()
    }
}

impl Bank {
    // On devices without native F64, evaluate all three linear layers on the
    // GPU and use the reference activation between them. Keep row offsets
    // unchanged even when the hidden layers are wider than the sensors.
    fn hidden_layer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        used: usize,
        layer: usize,
    ) -> Result<(), CoreError> {
        self.packet[4..8].copy_from_slice(&(layer as u32).to_le_bytes());
        queue.write_buffer(&self.inputs, 0, &self.packet[..used]);
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups(self.rows.len() as u32, 1, 1);
        }
        let width = self.widths[layer + 1];
        let bytes = (self.rows.len() * width * 4) as u64;
        encoder.copy_buffer_to_buffer(&self.results, 0, &self.readback, 0, bytes);
        queue.submit([encoder.finish()]);
        let slice = self.readback.slice(..bytes);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(fault)?;
        rx.recv().map_err(fault)?.map_err(fault)?;
        for (src, dst) in slice
            .get_mapped_range()
            .chunks_exact(width * 4)
            .zip(self.packet[8..used].chunks_exact_mut((self.pitch + 1) * 4))
        {
            for (word, target) in src
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dst[4..].as_chunks_mut::<4>().0)
            {
                let z = f32::from_le_bytes(*word);
                let y = flife_core::numerics::tanh_f32(z).unwrap_or(f32::NAN);
                if !y.is_finite() || (y != 0.0 && y.abs() < 1e-22) {
                    // Mark this row deferred even if a later layer saturates.
                    dst[..4].copy_from_slice(&u32::MAX.to_le_bytes());
                    break;
                }
                *target = y.to_le_bytes();
            }
        }
        self.readback.unmap();
        Ok(())
    }

    fn pack(&mut self, job: &FlatControllerJob<'_>) -> bool {
        let params = job.controller.parameters();
        let mut put = |index: usize, src: usize| match params {
            Weights::F32(p) => {
                let x = p[src];
                self.packed[index * 4..index * 4 + 4].copy_from_slice(&x.to_le_bytes());
                x.is_finite() && (x == 0.0 || x.abs() >= 1e-12)
            }
            Weights::F16(p) => {
                let bits = p[src].to_bits();
                self.packed[index * 2..index * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                bits & 0x7c00 != 0x7c00
            }
        };
        for layer in job.controller.topology().layers() {
            for n in 0..layer.outputs {
                let start = layer.weights + n * layer.inputs;
                for j in 0..layer.inputs {
                    if !put(layer.weights + j * layer.outputs + n, start + j) {
                        return false;
                    }
                }
                let i = layer.biases + n;
                if !put(i, i) {
                    return false;
                }
            }
        }
        true
    }
}

impl ControllerBackend for Vulkan {
    fn describe(&self) -> String {
        format!(
            "{} ({})",
            if self.api == "dx12" {
                "DirectX 12"
            } else {
                "Vulkan"
            },
            self.name
        )
    }
    fn resident_bytes(&self) -> u64 {
        self.bank.as_ref().map_or(0, |b| b.bytes)
    }
    fn forget(&mut self) {
        self.bank = None;
        self.elapsed_ns = 0;
    }
    fn last_device_nanoseconds(&self) -> u64 {
        self.elapsed_ns
    }
    fn release_slots(&mut self, slots: &[ArenaSlot]) {
        if let Some(bank) = &mut self.bank {
            for &slot in slots {
                if let Some(owner) = bank.owners.get_mut(slot.slot() as usize)
                    && owner.is_some_and(|(old, _)| old == slot)
                {
                    *owner = None;
                }
            }
            if bank.owners.iter().all(Option::is_none) {
                self.forget();
            }
        }
    }
    fn supports_flat_f32(&self) -> bool {
        true
    }
    fn prefers_cpu_overlap(&self) -> bool {
        true
    }
    fn evaluate(
        &mut self,
        jobs: &[ControllerJob<'_>],
        outputs: &mut Vec<Option<RawOutputs>>,
    ) -> Result<(), CoreError> {
        // The engine selects flat batches. Older callers without the flat
        // sensor ABI are explicitly deferred to the original evaluator.
        self.elapsed_ns = 0;
        outputs.clear();
        outputs.resize(jobs.len(), None);
        Ok(())
    }
    fn evaluate_flat_f32(
        &mut self,
        jobs: &[FlatControllerJob<'_>],
        input: usize,
        x: &[f32],
        finite: &[u8],
        outputs: &mut FlatOutputs,
    ) -> Result<(), CoreError> {
        outputs.clear();
        self.elapsed_ns = 0;
        if let Err(error) = self.run(jobs, input, x, finite, outputs) {
            outputs.clear();
            self.forget();
            return Err(error);
        }
        Ok(())
    }
}
