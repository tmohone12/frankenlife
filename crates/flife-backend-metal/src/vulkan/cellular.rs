//! Two ordered population matrix passes around the original host activation.
//! One cache per world. No phase can observe another organism's outputs.
use super::{BackendBudget, CoreError, Uses, Vulkan, fault, mpsc};
use flife_core::binary16::F16;
use flife_neural::cellular::{Evaluator, Genes, Row, Shape};
use std::collections::HashMap;

pub(crate) struct Controllers {
    gpu: Vulkan,
    banks: Vec<Bank>,
    cursor: usize,
    resident: u64,
    scratch: Vec<f32>,
    evaluations: u64,
}

struct Bank {
    shape: Shape,
    stride: usize,
    slots: HashMap<u64, usize>,
    owners: Vec<Option<u64>>,
    active: Vec<bool>,
    indices: Vec<usize>,
    genes: wgpu::Buffer,
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    download: wgpu::Buffer,
    group: wgpu::BindGroup,
    passes: [wgpu::ComputePipeline; 2],
    packet: Vec<u8>,
    upload: Vec<u8>,
    verified: bool,
}

impl Controllers {
    pub(crate) fn open(api: &str) -> Result<Self, CoreError> {
        Ok(Self {
            gpu: Vulkan::open_on(
                BackendBudget {
                    bytes: 0,
                    organisms: 0,
                },
                api,
            )?,
            banks: Vec::new(),
            cursor: 0,
            resident: 0,
            scratch: Vec::new(),
            evaluations: 0,
        })
    }
}

fn bits(genes: Genes<'_>, index: usize) -> u16 {
    match genes {
        Genes::Half(g) => g[index].to_bits(),
        Genes::Bits(g) => g[index],
    }
}

#[test]
fn rejected_batch_cannot_reuse_partial_uploads() {
    use flife_neural::cellular::Activation;
    let mut gpu = match Controllers::open("gpu") {
        Err(CoreError::MissingCapability { .. }) => return,
        result => result.expect("GPU"),
    };
    let shape = Shape {
        inputs: 1,
        hidden: 1,
        outputs: 1,
        recurrent: 0,
        skip: 0,
        activation: Activation::Tanh,
    };
    let row = Row {
        id: 17,
        inputs: &[1.0],
        weights: Genes::Bits(&[0; 4]),
    };
    let duplicate = Row {
        id: 17,
        inputs: &[1.0],
        weights: Genes::Bits(&[0; 4]),
    };
    assert!(
        gpu.evaluate(shape, &[row, duplicate], &mut [0.0; 2], &mut [])
            .is_err()
    );
    assert!(gpu.banks.is_empty());
    assert_eq!(gpu.resident, 0);
    let retry = Row {
        id: 17,
        inputs: &[1.0],
        weights: Genes::Bits(&[0, 0, 0, 0x3c00]),
    };
    let mut output = [0.0];
    assert!(
        gpu.evaluate(shape, &[retry], &mut output, &mut [])
            .expect("retry")
    );
    assert_eq!(output, [1.0]);
}

impl Bank {
    fn new(gpu: &Vulkan, s: Shape, len: usize, budget: u64) -> Result<Option<Self>, CoreError> {
        let dev = &gpu.device;
        let ni = s.inputs + s.recurrent;
        let (nh, no) = (s.hidden, s.outputs);
        let stride = ((ni + 1) * nh + (nh + 1) * no + s.skip * ni).next_multiple_of(2);
        let limits = dev.limits();
        let max =
            (limits.max_storage_buffer_binding_size as usize).min(limits.max_buffer_size as usize);
        let input_row = 4 * (1 + ni.max(nh + if s.skip > 0 { ni } else { 0 }));
        let output_row = 4 * nh.max(no);
        let per_row = 2 * stride + input_row + 2 * output_row;
        let affordable = (budget.saturating_sub(4) / per_row as u64) as usize;
        if affordable < 256 {
            return Ok(None);
        }
        let cap = len
            .saturating_add(len / 4)
            .max(256)
            .min(affordable)
            .min(max.saturating_sub(4) / input_row)
            .min(max / output_row)
            .min(if s.recurrent > 0 { 32768 } else { 65535 })
            .min(limits.max_compute_workgroups_per_dimension as usize)
            .min(max / (2 * stride));
        let input_len = 4 + cap * input_row;
        let output_len = cap * output_row;
        if cap == 0 || input_len > max || output_len > max {
            return Err(fault("cellular batch exceeds device limits"));
        }
        if (cap * 2 * stride + input_len + 2 * output_len) as u64 > budget {
            return Ok(None);
        }
        let module = dev.create_shader_module(wgpu::include_wgsl!("cellular.wgsl"));
        gpu.check()?;
        let constants = [
            ("ni", ni as f64),
            ("nh", nh as f64),
            ("no", no as f64),
            ("stride", stride as f64),
            ("skip", s.skip as f64),
        ];
        let pipeline = |name, layout| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout,
                module: &module,
                entry_point: Some(name),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                cache: None,
            })
        };
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[0, 1, 2].map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: binding != 2,
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }),
        });
        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let passes = [pipeline("first", Some(&pl)), pipeline("last", Some(&pl))];
        gpu.check()?;
        let buffer = |size: usize, usage| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: size as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let genes = buffer(cap * 2 * stride, Uses::STORAGE | Uses::COPY_DST);
        let input = buffer(input_len, Uses::STORAGE | Uses::COPY_DST);
        let output = buffer(output_len, Uses::STORAGE | Uses::COPY_SRC);
        let download = buffer(output_len, Uses::MAP_READ | Uses::COPY_DST);
        let group = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[(0, &genes), (1, &input), (2, &output)].map(|(binding, b)| {
                wgpu::BindGroupEntry {
                    binding,
                    resource: b.as_entire_binding(),
                }
            }),
        });
        gpu.check()?;
        Ok(Some(Self {
            shape: s,
            stride,
            slots: HashMap::with_capacity(cap),
            owners: vec![None; cap],
            active: vec![false; cap],
            indices: Vec::with_capacity(cap),
            genes,
            input,
            output,
            download,
            group,
            passes,
            packet: vec![0; input_len],
            upload: Vec::new(),
            verified: false,
        }))
    }

    // Transpose only on upload. V8 stores the recurrent matrix separately,
    // immediately following the input matrix. The accumulator sees both in order.
    fn pack(&mut self, weights: Genes<'_>) {
        let s = self.shape;
        let start = self.upload.len();
        self.upload.resize(start + 2 * self.stride, 0);
        let words = self.upload[start..].as_chunks_mut::<2>().0;
        let mut put = |dst: usize, src: usize| words[dst] = bits(weights, src).to_le_bytes();
        let b = (s.inputs + s.recurrent) * s.hidden;
        for h in 0..s.hidden {
            for j in 0..s.inputs {
                put(j * s.hidden + h, h * s.inputs + j);
            }
            for j in 0..s.recurrent {
                put(
                    (s.inputs + j) * s.hidden + h,
                    s.inputs * s.hidden + h * s.recurrent + j,
                );
            }
            put(b + h, b + h);
        }
        let w = b + s.hidden;
        let bias = w + s.hidden * s.outputs;
        for o in 0..s.outputs {
            for h in 0..s.hidden {
                put(w + h * s.outputs + o, w + o * s.hidden + h);
            }
            put(bias + o, bias + o);
        }
        let skip = bias + s.outputs;
        for k in 0..s.skip {
            for j in 0..s.inputs {
                put(skip + j * s.skip + k, skip + k * s.inputs + j);
            }
        }
    }

    fn stage(&mut self, gpu: &Vulkan, rows: &[Row<'_>]) -> Result<(), CoreError> {
        self.active.fill(false);
        self.indices.clear();
        for (i, row) in rows.iter().enumerate() {
            let slot = if self.owners[i] == Some(row.id) {
                i
            } else {
                self.slots.get(&row.id).copied().unwrap_or(usize::MAX)
            };
            if slot != usize::MAX {
                if self.active[slot] {
                    return Err(fault("duplicate controller identity"));
                }
                self.active[slot] = true;
            }
            self.indices.push(slot);
        }
        let mut next = 0;
        let mut first = 0;
        let mut writes = 0;
        for (i, row) in rows.iter().enumerate() {
            if self.indices[i] != usize::MAX {
                continue;
            }
            while self.active[next] {
                next += 1;
            }
            if let Some(old) = self.owners[next].replace(row.id) {
                self.slots.remove(&old);
            }
            if self.slots.insert(row.id, next).is_some() {
                return Err(fault("duplicate controller identity"));
            }
            self.indices[i] = next;
            self.active[next] = true;
            if !self.upload.is_empty()
                && (next != first + self.upload.len() / (2 * self.stride)
                    || self.upload.len() >= 4 << 20)
            {
                gpu.queue
                    .write_buffer(&self.genes, (first * 2 * self.stride) as u64, &self.upload);
                writes += self.upload.len();
                self.upload.clear();
                if writes >= 32 << 20 {
                    gpu.queue.submit([]);
                    gpu.device
                        .poll(wgpu::PollType::wait_indefinitely())
                        .map_err(fault)?;
                    gpu.check()?;
                    writes = 0;
                }
            }
            if self.upload.is_empty() {
                first = next;
            }
            self.pack(row.weights);
        }
        if !self.upload.is_empty() {
            gpu.queue
                .write_buffer(&self.genes, (first * 2 * self.stride) as u64, &self.upload);
            self.upload.clear();
        }
        Ok(())
    }

    fn pass(
        &mut self,
        gpu: &Vulkan,
        rows: &[Row<'_>],
        previous: Option<&[f32]>,
        dest: &mut [f32],
    ) -> Result<(), CoreError> {
        let s = self.shape;
        let n = if previous.is_some() {
            s.hidden + if s.skip > 0 { s.inputs } else { 0 }
        } else {
            s.inputs + s.recurrent
        };
        let bytes = 4 + rows.len() * (1 + n) * 4;
        self.packet[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        for (i, packet) in self.packet[4..bytes]
            .chunks_exact_mut((1 + n) * 4)
            .enumerate()
        {
            packet[..4].copy_from_slice(&(self.indices[i] as u32).to_le_bytes());
            let (words, _) = packet[4..].as_chunks_mut::<4>();
            let mut write = |offset: usize, src: &[f32]| {
                for (word, x) in words[offset..].iter_mut().zip(src) {
                    *word = x.to_le_bytes();
                }
            };
            if let Some(hidden) = previous {
                write(0, &hidden[i * s.hidden..(i + 1) * s.hidden]);
                if s.skip > 0 {
                    write(s.hidden, rows[i].inputs);
                }
            } else {
                write(0, rows[i].inputs);
            }
        }
        gpu.queue
            .write_buffer(&self.input, 0, &self.packet[..bytes]);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.passes[usize::from(previous.is_some())]);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups(rows.len() as u32, 1, 1);
        }
        let size = std::mem::size_of_val(dest) as u64;
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.download, 0, size);
        gpu.queue.submit([encoder.finish()]);
        let slice = self.download.slice(..size);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(fault)?;
        rx.recv().map_err(fault)?.map_err(fault)?;
        for (d, b) in dest
            .iter_mut()
            .zip(slice.get_mapped_range().as_chunks::<4>().0)
        {
            *d = f32::from_le_bytes(*b);
        }
        self.download.unmap();
        gpu.check()
    }
}

impl Evaluator for Controllers {
    fn api(&self) -> &'static str {
        self.gpu.api
    }
    fn device(&self) -> &str {
        &self.gpu.name
    }
    fn evaluations(&self) -> u64 {
        self.evaluations
    }
    fn begin_tick(&mut self) {
        self.cursor = 0;
    }
    fn evaluate(
        &mut self,
        s: Shape,
        rows: &[Row<'_>],
        out: &mut [f32],
        hidden: &mut [f32],
    ) -> Result<bool, CoreError> {
        let result = self.try_evaluate(s, rows, out, hidden);
        if result.is_err() {
            // Owners may already have changed before a transfer failed.
            // Never reuse a partially staged or unqualified bank on retry.
            self.banks.clear();
            self.resident = 0;
            self.cursor = 0;
        }
        result
    }
}

impl Controllers {
    fn try_evaluate(
        &mut self,
        s: Shape,
        rows: &[Row<'_>],
        out: &mut [f32],
        hidden: &mut [f32],
    ) -> Result<bool, CoreError> {
        if rows.is_empty() {
            return Ok(false);
        }
        self.gpu.check()?;
        if ![s.inputs, s.hidden, s.outputs]
            .iter()
            .all(|v| (1..=128).contains(v))
            || s.skip > s.outputs
            || s.recurrent > 128
            || (s.skip > 0 && s.recurrent != 0)
            || rows.len().checked_mul(s.outputs) != Some(out.len())
            || (!hidden.is_empty() && rows.len().checked_mul(s.hidden) != Some(hidden.len()))
        {
            return Err(fault("invalid cellular batch dimensions"));
        }
        let ni = s.inputs + s.recurrent;
        let count = (ni + 1) * s.hidden + (s.hidden + 1) * s.outputs + s.skip * s.inputs;
        for row in rows {
            let len = match row.weights {
                Genes::Bits(x) => x.len(),
                Genes::Half(x) => x.len(),
            };
            if row.inputs.len() != ni || len < count {
                return Err(fault("invalid controller row"));
            }
        }
        if self.banks.first().is_some_and(|b| b.shape != s) {
            self.banks.clear();
            self.cursor = 0;
            self.resident = 0;
        }
        // Reuse each batch's resident genomes on the next tick. Above the
        // buffer budget stream additional rows through the last bank.
        let mut start = 0;
        while start < rows.len() {
            if self.cursor == self.banks.len()
                && let Some(bank) = Bank::new(
                    &self.gpu,
                    s,
                    rows.len() - start,
                    self.gpu.cache_limit - self.resident,
                )?
            {
                self.resident += bank.genes.size()
                    + bank.input.size()
                    + bank.output.size()
                    + bank.download.size();
                self.banks.push(bank);
            }
            self.cursor = (self.cursor + 1).min(self.banks.len());
            let bank = self.banks[..self.cursor]
                .last_mut()
                .ok_or_else(|| fault("missing controller bank"))?;
            let end = (start + bank.owners.len()).min(rows.len());
            let batch = &rows[start..end];
            self.scratch.resize(batch.len() * s.hidden, 0.0);
            let h = &mut self.scratch[..];
            let y = &mut out[start * s.outputs..end * s.outputs];
            bank.stage(&self.gpu, batch)?;
            bank.pass(&self.gpu, batch, None, h)?;
            for z in h.iter_mut() {
                *z = s.activation.apply(*z);
            }
            bank.pass(&self.gpu, batch, Some(h), y)?;
            // Verify the first real rows on the installed driver, and replay
            // rows at risk of subnormal flushing with ordered host arithmetic.
            for (i, row) in batch.iter().enumerate() {
                let a = &mut h[i * s.hidden..(i + 1) * s.hidden];
                let b = &mut y[i * s.outputs..(i + 1) * s.outputs];
                let risk = |v: &f32| !v.is_finite() || (*v != 0.0 && v.abs() < 1e-22);
                let replay =
                    row.inputs.iter().any(risk) || a.iter().any(risk) || b.iter().any(risk);
                if !replay && (bank.verified || i >= 32) {
                    continue;
                }
                let w = |j| F16::from_bits(bits(row.weights, j)).to_f32();
                let bias = ni * s.hidden;
                for (k, v) in a.iter_mut().enumerate() {
                    let mut z = w(bias + k);
                    for (j, &x) in row.inputs.iter().enumerate() {
                        let p = if j < s.inputs {
                            k * s.inputs + j
                        } else {
                            s.hidden * s.inputs + k * s.recurrent + j - s.inputs
                        };
                        z += w(p) * x;
                    }
                    let exact = s.activation.apply(z);
                    if !replay && v.to_bits() != exact.to_bits() {
                        return Err(fault("hidden layer disagrees with CPU"));
                    }
                    *v = exact;
                }
                let base = bias + s.hidden;
                let last = base + s.hidden * s.outputs;
                for (k, v) in b.iter_mut().enumerate() {
                    let mut z = w(last + k);
                    for (j, &x) in a.iter().enumerate() {
                        z += w(base + k * s.hidden + j) * x;
                    }
                    if k < s.skip {
                        for (j, &x) in row.inputs.iter().enumerate() {
                            z += w(last + s.outputs + k * ni + j) * x;
                        }
                    }
                    if !replay && v.to_bits() != z.to_bits() {
                        return Err(fault("output layer disagrees with CPU"));
                    }
                    *v = z;
                }
                if a.iter().chain(b.iter()).any(|v| !v.is_finite()) {
                    return Ok(false);
                }
            }
            if !hidden.is_empty() {
                hidden[start * s.hidden..end * s.hidden].copy_from_slice(h);
            }
            bank.verified = true;
            start = end;
        }
        self.evaluations = self.evaluations.saturating_add(rows.len() as u64);
        Ok(true)
    }
}
