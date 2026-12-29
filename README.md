# tensformats

Reads language model files: GGUF (including ones split into parts), safetensors, Hugging Face model folders, and SentencePiece
`tokenizer.model` files.

It's one of the [tenslib](https://github.com/tenslib) libraries, a spare time project I started to learn how language models work.
It works on its own too.

- **The same answer whatever the format:** you always get a `CanonicalFile`, with the tensors (name, number format and shape) and the
  metadata. Shapes always have the outermost dimension first, whichever way round the file has them.
- **Quick to open:** nothing is copied, so even a file of many gigabytes only takes as long as reading its header.
- **Careful:** files from the internet can be broken, or made to cause trouble. Every length is checked, and nothing is ever read
  from outside the file. If a file breaks a rule you're told which one.
- **Strict or relaxed:** normally a file that breaks its format's rules is refused. A lenient read takes what it can, and gives you
  warnings.
- **No `unsafe` code.** Mapping the file is [tensmem](https://github.com/tenslib/tensmem)'s job.

```toml
[dependencies]
tensformats = "0.4"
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

`read_file` looks inside the file to see what it is, and takes no notice of the name. For the rest:

- `gguf::join_parts` puts a split model back together
- `header::read_start` tells you what a file holds from just its first bytes, so you can look before you download
- `hf_dir::HfDirectory` opens a Hugging Face model folder
- `sentencepiece::read` reads a vocabulary

You get each tensor's bytes as they are in the file. To turn them into numbers, use
[tensmath](https://github.com/tensmath/tensmath).

## When something's wrong

A file that breaks a rule gives you `Error::RuleViolation`, with the rule's name (such as `gguf-offset-aligned`), what it says, and
what was found. The rules are in `tensformats::rules`.

`tensformats::Error` also has kinds for tokenizers and grammars, so that the other tenslib libraries can share it.

How much memory a bad file can make it use is limited by the file's size. The worst case is a safetensors header, which can be up to
100 MB and take about ten times that while it's being read.

## Compared with other readers

In strict mode, it refuses any GGUF file that ggml's own reader refuses, and any safetensors file that the original safetensors
library refuses. It's a bit stricter than ggml in a few places: a BOOL must be 0 or 1, a tensor must have a dimension, and text must
be UTF-8. It can read the metadata of a big-endian file that has no tensors. [NOTICE.md](NOTICE.md) credits what it follows.

## Working on it

`make check` runs everything: formatting, clippy, docs and tests. You need Rust 1.99 or later. How comments are written is in
[COMMENTING.md](COMMENTING.md). The tests make their own files, so you don't need a model.

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
