# Changelog

## 0.4.1

- `header`: a GGUF or safetensors file's header alone, from its first bytes: the metadata, and each tensor's name, format, shape, place and
  size, before the data is there. `header::read_start` takes the bytes there are and says how many more it needs where they end inside
  the header (`HeaderStart::NeedsMore`); `header::read_file` reads a file on disk, cut off or not. `FileHeader::file_len` is how long the
  whole file has to be. In a lenient read a tensor in a format this library does not know is kept, as `TensorFormat::Unknown` with its
  name and type code and one warning a format, where the whole file's reader refuses the file.
- `gguf::join_parts_counted`: `join_parts`, and how many tensors each part of a split model holds.

## 0.4.0

- Built on tensmem 0.12.0, tensmath 0.2.0, tensmath-cuda 0.3.0 and tensmath-metal 0.2.0 (was 0.11.3, 0.1.4, 0.2.9 and
  0.1.0): breaking, since tensformats' API carries tensmem's and tensmath's types. tensmath 0.2.0 adds the Q8_1 packing
  (Q4_1 and Q5_1 in the fast mode). Nothing else in tensformats changed.

## 0.3.5

- `gguf_write`: a GGUF writer (version 3, little-endian). `Layout` plans the whole file before any tensor's bytes
  exist (the header, each tensor's offset, the size), so a converter can hand tensors over in any order and from any
  thread (`GgufWriter::write_tensor`); the file is made under `<path>.partial` and renamed by `finish` once every tensor
  is written, removed if dropped unfinished. Laid out as the common GGUF writers lay files out, so that reading a file
  and writing it again gives the same bytes. Refused before anything is written: names over 63 bytes, more than four
  dimensions, rows that are not whole blocks, formats GGUF does not store, duplicate names, an alignment that is not a
  power of two of at least 8, and metadata values GGUF cannot hold. `write_file` writes a whole `CanonicalFile`.
- The feature `metal`, for a program that computes on an Apple GPU: tensmath-metal's error converts into this
  library's (the GPU named `metal:0`), as tensmath-cuda's does with `cuda`.
- Built on tensmem 0.11.3, tensmath-cuda 0.2.9 and tensmath 0.1.4.

## 0.3.4

- Built on tensmem 0.11.2 and tensmath-cuda 0.2.8 (was 0.11.1 and 0.2.7), which can say whether the driver is
  compiling kernels, for a program to explain a slow first run on a new GPU or driver. No change to this crate's API.

## 0.3.3

- Built on tensmem 0.11.1, tensmath 0.1.2 and tensmath-cuda 0.2.7 (was 0.11.0, 0.1.1 and 0.2.1): GPU kernels for 4-bit NVFP4 and MXFP4
  weights, faster prompts and long replies. No change to this crate's API.

## 0.3.2

- A GGUF file whose metadata key or tensor name contains a NUL byte is refused (`gguf-no-nul-in-names`); a lenient
  read keeps it with a warning. String values may still hold one.
- The documentation describes the library in its own terms: what it reads and refuses, with no other reader as the
  measure.

## 0.3.0

The first public release.

- `gguf`: GGUF files (versions 2 and 3) and split models, read as ggml's reader reads them.
- `safetensors`: safetensors files, read as the reference implementation does.
- `hf_dir`: Hugging Face model directories: the config files, and weights in one file or in shards.
- `sentencepiece`: SentencePiece `tokenizer.model` vocabularies.
- `canonical`: the one description every reader gives: tensors (name, number format, shape, bytes in the mapped file)
  and typed metadata.
- `rules`: each rule a reader checks, with a name and a sentence; `policy`: strict or lenient reading.
- `Error`, with the rule a file broke.
