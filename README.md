# tensformats

Model files read into one description, whichever format they are in: GGUF files (split models included),
safetensors files, Hugging Face model directories (their config files and possibly sharded weights) and SentencePiece
`tokenizer.model` files.

One of the [tenslib](https://github.com/tenslib) libraries for running language models in Rust.

- **One model of a file:** every reader gives a `CanonicalFile`: the tensors with their names, number formats and
  shapes (outermost dimension first, whatever the file's order), and the metadata with its types.
- **Nothing is copied:** a file is mapped, and each tensor is its bytes in the mapping, so opening a model of many
  gigabytes costs the time to parse its header.
- **Checked as it is read:** GGUF's and safetensors' rules are named and stated (`tensformats::rules`): the magic
  bytes, every length against the file's size, where the tensors lie. A file that breaks one is refused with an
  error that states the rule. A header from the internet cannot make a reader read outside the file; what it
  allocates is bounded by the file's size (a safetensors header's JSON, at most 100 MB, can take some ten times its
  size in memory while it is parsed), and nesting and other files' sizes have limits of their own.
- **Strict or lenient:** by default a file is refused where its format says so. A lenient read takes what it still
  can from files other tools wrote loosely, and returns warnings.
- **No `unsafe` code** in this crate; the mapping is [tensmem](https://github.com/tenslib/tensmem)'s.

```toml
[dependencies]
tensformats = "0.3"
```

```rust,no_run
use tensformats::policy::ReadOptions;

let file = tensformats::read_file("model.gguf".as_ref(), &ReadOptions::default())?;
println!("architecture: {:?}", file.metadata.get("general.architecture"));
for tensor in &file.tensors {
    println!("{} {:?} {}", tensor.name, tensor.shape, tensor.dtype.name());
}
for warning in &file.provenance.warnings {
    eprintln!("warning: {warning}");
}
# Ok::<(), tensformats::Error>(())
```

`read_file` finds the format from the file's first bytes, never from its name. `gguf::join_parts` puts a split
model's parts together; `hf_dir::HfDirectory` opens a model directory and reads its shards; `sentencepiece::read`
reads a vocabulary.

The tensors are not decoded here: each is its stored bytes with its format (`tensmath::DTypeId`) and shape.
[tensmath](https://github.com/tensmath/tensmath) decodes and computes with them.

## Errors

A file that breaks a rule is `Error::RuleViolation`, with the rule (its name, such as `gguf-offset-aligned`, and its
text) and what was found. `tensformats::Error` also has the variants the libraries built on this one need (a
tokenizer's, a grammar's), so that one error type passes from a file's reader up to a program unchanged.

## Compatibility

Under the strict policy a GGUF file that ggml's own reader refuses is refused here, and a safetensors file its
reference implementation refuses. The strict policy is also firmer than that reader in a few places where the format's
description is (a BOOL byte must be 0 or 1, a tensor must have a dimension, text must be UTF-8), and it reads the
metadata of a big-endian file with no tensors. NOTICE.md credits what this follows.

## Checks

`make check`: formatting, clippy, docs and tests. CI runs the same for each push and pull request. The tests build
the files they read; no model file is needed. It needs Rust 1.99 or later. The comment standard is in
[COMMENTING.md](COMMENTING.md).

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
