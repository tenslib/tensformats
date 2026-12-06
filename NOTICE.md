# Notices

tensformats is under the MIT licence or the Apache License 2.0, at your option (LICENSE-MIT, LICENSE-APACHE). It
reads file formats that other projects define, and follows the code of one of them.

## llama.cpp and ggml

GGUF is the model format of ggml and llama.cpp (https://github.com/ggml-org/llama.cpp). This library reads a GGUF
file as ggml's reader does (`ggml/src/gguf.cpp`: the same checks, so that the same files are refused), with ggml's
type codes and limits (`ggml/include/ggml.h`, `ggml/include/gguf.h`), and puts a split model's parts together as
llama.cpp's loader does (`src/llama-model-loader.cpp`): `src/gguf.rs`. Each place cites the llama.cpp commit and file
it follows. llama.cpp's licence:

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## safetensors, transformers and SentencePiece

The safetensors format is Hugging Face's (https://github.com/huggingface/safetensors, Apache License 2.0), the
layout of a model directory and its shard index is that of transformers and huggingface_hub
(https://github.com/huggingface/transformers, Apache License 2.0), and a `tokenizer.model` is a message of
SentencePiece's `sentencepiece_model.proto` (https://github.com/google/sentencepiece, Apache License 2.0). This
library reads those formats (`src/safetensors.rs`, `src/hf_dir.rs`, `src/sentencepiece.rs`); it holds none of those
projects' code or text beyond the formats' own names and numbers.
