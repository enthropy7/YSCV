# yscv-recognize

Face and object recognition with embedding matching and VP-Tree approximate nearest neighbor search.

```rust
use yscv_recognize::Recognizer;
use yscv_tensor::Tensor;

let mut recognizer = Recognizer::new(0.7)?;
recognizer.enroll("alice", Tensor::from_slice(&[1.0, 0.0]))?;

let result = recognizer.recognize_slice(&[1.0, 0.0])?;
assert_eq!(result.identity.as_deref(), Some("alice"));
# Ok::<(), yscv_recognize::RecognizeError>(())
```

## Features

- **Cosine similarity** matching between embeddings with inclusive thresholds in `[-1, 1]`
- **VP-Tree** (Vantage Point Tree) for fast approximate nearest neighbor
- **Gallery management**: enroll, remove, snapshot, restore. Editing the gallery invalidates the search index, and searches use the current gallery until the index is rebuilt.
- **Serializable**: save/load gallery as JSON

## Tests

19 tests covering enrollment, matching, gallery persistence, and index invalidation.
