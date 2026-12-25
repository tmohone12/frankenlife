//! Batch port for independent, single-hidden-layer V3–V8 controllers.
//! The session owns one evaluator per world. Only immutable weights can be
//! cached by organism identity. Recurrent state always travels with inputs.

use flife_core::{CoreError, binary16::F16};

/// Exact nonlinear operation between the two matrix passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    /// Host-independent reference tanh.
    V3,
    /// V4 and V5 platform tanh.
    Tanh,
    /// V6 and V7 bounded pre-activation.
    Clamped,
    /// Quantized V8 memory update.
    V8,
}

impl Activation {
    /// The same host functions and rounding as each reference evaluator.
    #[must_use]
    pub fn apply(self, z: f32) -> f32 {
        match self {
            Self::V3 => flife_core::numerics::tanh_f32(z).unwrap_or(f32::NAN),
            Self::Tanh => z.tanh(),
            Self::Clamped => z.clamp(-16.0, 16.0).tanh(),
            Self::V8 => (flife_core::v8::math::tanh(z) * 1024.0).round_ties_even() / 1024.0,
        }
    }
}

/// Canonical widths, without padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// Sensor input columns.
    pub inputs: usize,
    /// Additional recurrent columns in a separate matrix.
    pub recurrent: usize,
    /// Activated units.
    pub hidden: usize,
    /// Linear outputs.
    pub outputs: usize,
    /// Leading outputs with direct input connections.
    pub skip: usize,
    /// Hidden-layer numerical rule.
    pub activation: Activation,
}

/// Network only, starting at the first input weight.
#[derive(Clone, Copy)]
pub enum Genes<'a> {
    /// Typed V3 weights.
    Half(&'a [F16]),
    /// Binary16 words.
    Bits(&'a [u16]),
}

/// One due controller and its current inputs.
pub struct Row<'a> {
    /// Stable within a world for this immutable genome.
    pub id: u64,
    /// Canonical matrices and biases.
    pub weights: Genes<'a>,
    /// Sensor columns followed by any recurrent columns.
    pub inputs: &'a [f32],
}

/// A world owns this evaluator exclusively, including its identity cache.
pub trait Evaluator: Send {
    /// Selected graphics API, after adapter negotiation.
    fn api(&self) -> &'static str;
    /// Hardware name.
    fn device(&self) -> &str;
    /// Number of controller rows dispatched in completed batches.
    fn evaluations(&self) -> u64;
    /// Restart the sequence of batches for a new scientific tick.
    fn begin_tick(&mut self);
    /// Return false to defer the batch to the scalar controller. Never
    /// consume partial GPU results. The optional hidden output is for V8.
    fn evaluate(
        &mut self,
        shape: Shape,
        rows: &[Row<'_>],
        outputs: &mut [f32],
        hidden: &mut [f32],
    ) -> Result<bool, CoreError>;
}

/// A per-world port. A missing port preserves the original CPU path.
pub type Device = Option<Box<dyn Evaluator>>;

/// Gather the immutable inputs of one controller phase, in organism order.
pub fn dense<'a, const I: usize, const O: usize>(
    device: &mut Device,
    inputs: &[[f32; I]],
    hidden: usize,
    activation: Activation,
    genes: impl Fn(usize) -> (u64, &'a [u16]),
) -> Result<Option<Vec<[f32; O]>>, CoreError> {
    let Some(backend) = device.as_mut() else {
        return Ok(None);
    };
    backend.begin_tick();
    let rows: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(i, input)| {
            let (id, bits) = genes(i);
            Row {
                id,
                weights: Genes::Bits(bits),
                inputs: input,
            }
        })
        .collect();
    let shape = Shape {
        inputs: I,
        recurrent: 0,
        hidden,
        outputs: O,
        skip: 0,
        activation,
    };
    let mut outputs = vec![[0.0; O]; rows.len()];
    Ok(backend
        .evaluate(shape, &rows, outputs.as_flattened_mut(), &mut [])?
        .then_some(outputs))
}
