use rustc_hash::FxHashMap;
use std::collections::hash_map::Entry;

use yscv_tensor::Tensor;

use super::error::OptimError;
use super::{Adagrad, Adam, AdamW, Lamb, Lars, RAdam, RmsProp, Sgd};

mod sealed {
    pub trait Sealed {}
}

/// Trait for optimizers that support a per-parameter `step` update.
///
/// This trait is sealed and cannot be implemented outside this crate.
pub trait StepOptimizer: sealed::Sealed {
    fn step(
        &mut self,
        parameter_id: u64,
        weights: &mut Tensor,
        grad: &Tensor,
    ) -> Result<(), OptimError>;
}

macro_rules! impl_step_optimizer {
    ($($ty:ty),*) => {
        $(
            impl sealed::Sealed for $ty {}
            impl StepOptimizer for $ty {
                fn step(
                    &mut self,
                    parameter_id: u64,
                    weights: &mut Tensor,
                    grad: &Tensor,
                ) -> Result<(), OptimError> {
                    <$ty>::step(self, parameter_id, weights, grad)
                }
            }
        )*
    };
}

impl_step_optimizer!(Sgd, Adam, AdamW, RmsProp, Adagrad, RAdam, Lamb, Lars);

/// Lookahead optimizer wrapper.
///
/// Maintains "slow weights" that are periodically interpolated toward the fast
/// weights produced by the inner optimizer. Every `k` steps for a parameter,
/// its slow weights are updated via:
///
/// ```text
/// slow_w = slow_w + alpha * (fast_w - slow_w)
/// fast_w = slow_w
/// ```
#[derive(Debug, Clone)]
pub struct Lookahead<O> {
    inner: O,
    alpha: f32,
    k: usize,
    state: FxHashMap<u64, LookaheadState>,
}

#[derive(Debug, Clone)]
struct LookaheadState {
    slow_weights: Tensor,
    steps: usize,
}

impl<O: StepOptimizer> Lookahead<O> {
    /// Creates a new `Lookahead` wrapper around the given optimizer.
    ///
    /// * `alpha` — interpolation coefficient (typically 0.5).
    /// * `k` — synchronisation period (typically 5).
    pub fn new(inner: O, alpha: f32, k: usize) -> Self {
        Self {
            inner,
            alpha,
            k,
            state: FxHashMap::default(),
        }
    }

    /// Performs one optimisation step.
    ///
    /// 1. Delegates to the inner optimizer to update the fast weights.
    /// 2. Increments this parameter's step counter.
    /// 3. Every `k` steps for the parameter, synchronises slow and fast weights.
    pub fn step(
        &mut self,
        parameter_id: u64,
        weights: &mut Tensor,
        grad: &Tensor,
    ) -> Result<(), OptimError> {
        if self.k == 0 {
            return self.inner.step(parameter_id, weights, grad);
        }
        weights.try_data()?;
        grad.try_data()?;
        let state = match self.state.entry(parameter_id) {
            Entry::Occupied(entry) => {
                let state = entry.into_mut();
                if weights.shape() != state.slow_weights.shape() {
                    return Err(OptimError::ShapeMismatch {
                        weights: state.slow_weights.shape().to_vec(),
                        grad: weights.shape().to_vec(),
                    });
                }
                self.inner.step(parameter_id, weights, grad)?;
                state
            }
            Entry::Vacant(entry) => {
                let slow_weights = weights.clone();
                self.inner.step(parameter_id, weights, grad)?;
                entry.insert(LookaheadState {
                    slow_weights,
                    steps: 0,
                })
            }
        };
        state.steps += 1;
        if state.steps == self.k {
            let slow = state.slow_weights.try_data_mut()?;
            let fast = weights.try_data_mut()?;
            for (s, f) in slow.iter_mut().zip(fast.iter_mut()) {
                *s += self.alpha * (*f - *s);
                *f = *s;
            }
            state.steps = 0;
        }

        Ok(())
    }
}
