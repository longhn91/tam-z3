# `tam-z3`

Pure-Rust, zero-dependency, `#![forbid(unsafe_code)]` decoder for **[Tam (*Kén Tằm*)](https://github.com/ngocchau-ai/tam)** `.z3` compressed embedding lookup tables (`per_layer_token_embd`).

Supports all three documented formats:
- **`ZTAB3`**: 4-state trellis, 16-bit FP16 block scale, 64-point Walsh-Hadamard transform (e.g., Qwen4-35B-A3B `5.3x` and `6.1x`).
- **`ZTAB4`**: 256-state trellis, 4-bit indexed FP32 block scale, 1–2 block groups (e.g., Qwen4-35B-A3B `6.4x`).
- **`ZTAB5`**: 256-state trellis, row-normalized integer rows without transform/scale (e.g., Hy4.1-flash `8x`).

> **Experimental.** This crate decodes `.z3` files bit-identically to the Apache-2.0 C++ reference decoder in `ngocchau-ai/tam`. The compressor that produces `.z3` files is not published.

## Usage

```rust
use tam_z3::ZTable;

let bytes = std::fs::read("tests/fixtures/small.z3")?;
let table = ZTable::open(&bytes)?;
let mut row = [0.0f32; 128];
table.decode_row(0, &mut row)?;
println!("virtual size: {} bytes, fingerprint: {:016x}", table.virtual_size(), table.fingerprint());
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Verification

```sh
cargo test
cargo clippy --all-targets -- -D warnings
```

The integration tests verify bit-exact fingerprints against all three official `tam` fixtures:
- `small.z3` (`ZTAB3`): `ad5dabcafd358c2c`
- `small4.z3` (`ZTAB4`): `64d43f9dbc90df84`
- `small5.z3` (`ZTAB5`): `87b30b892a50dd79`

## License

Apache-2.0. See [`LICENSE`](LICENSE).
