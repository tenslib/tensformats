# Changelog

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
