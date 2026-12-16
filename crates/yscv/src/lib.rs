#![doc = include_str!("../README.md")]

pub use yscv_cpu as cpu;
pub use yscv_kernels as kernels;
pub use yscv_onnx as onnx;
pub use yscv_tensor as tensor;

/// CPU, tensor and ONNX types for inference.
pub mod prelude {
    // cpu dispatch identity
    pub use yscv_cpu::{Cpu, CpuFeatures, Microarch, host_cpu};

    // tensor
    pub use yscv_tensor::{DType, Device, Tensor, TensorError};

    // onnx — loader, executable, and error type
    pub use yscv_onnx::{
        OnnxError, OnnxExecutable, OnnxLoader, OnnxModel, OnnxRunner, OptimizationLevel,
        run_onnx_model,
    };
}

#[cfg(test)]
mod tests {
    use super::prelude::*;

    #[test]
    fn loader_rejects_malformed_model() {
        assert!(OnnxLoader::from_bytes(&[0xff]).build().is_err());
    }

    #[test]
    fn smoke_display() {
        let t = Tensor::from_slice(&[1.0, 2.0, 3.0]);
        let s = format!("{t}");
        assert!(s.contains("Tensor("));
        assert!(s.contains("[3]"));
    }
}
