//! # tensformats: model files read into one canonical form
//!
//! Readers that turn model files into one description, the [canonical model](crate::canonical): the tensors with
//! their names, number formats and shapes, and the file's metadata, whichever format the file is in. The tensors'
//! bytes stay in the mapped file, so reading a model of many gigabytes costs the time to parse its header.
//!
//! ```text
//!   model.gguf --------- gguf::read_file ---------+
//!   model.safetensors -- safetensors::read_file --+--> CanonicalFile { tensors, metadata, provenance }
//!   a model directory -- hf_dir::HfDirectory -----+        each tensor: name, dtype, shape, bytes in the mapping
//! ```
//!
//! Each format's rules are checked as the file is read ([`rules`]): a file that breaks one is refused with an error
//! that states the rule ([`Error::RuleViolation`]), or read with a warning, as the rule and the caller's
//! [`policy`] say.
//!
//! ```no_run
//! use tensformats::policy::ReadOptions;
//!
//! let file = tensformats::read_file("model.gguf".as_ref(), &ReadOptions::default())?;
//! for tensor in &file.tensors {
//!     println!("{} {:?} {}", tensor.name, tensor.shape, tensor.dtype.name());
//! }
//! # Ok::<(), tensformats::Error>(())
//! ```
//!
//! | module | what |
//! |---|---|
//! | [`canonical`] | the canonical model: tensors, their dtypes and shapes, metadata, provenance |
//! | [`error`] | the error type, shared by the libraries built on this one |
//! | [`policy`] | strict or lenient reading |
//! | [`rules`] | the formats' rules, as they are checked |
//! | [`gguf`] | `.gguf` files (GGUF) |
//! | [`gguf_write`] | writing a `.gguf` file, its tensors handed over in any order |
//! | [`header`] | a file's header alone, from its first bytes: what it holds, before the data is there |
//! | [`safetensors`] | `.safetensors` files (Hugging Face) |
//! | [`hf_dir`] | a Hugging Face model directory: config files and (possibly sharded) safetensors |
//! | [`sentencepiece`] | a SentencePiece `tokenizer.model` (a vocabulary, not tensors) |
//!
//! [`detect`] works out which reader a file needs from its first bytes, and [`read_file`] runs it.

pub mod canonical;
pub mod error;
pub mod gguf;
pub mod gguf_write;
pub mod header;
pub mod hf_dir;
pub mod policy;
pub mod rules;
pub mod safetensors;
pub mod sentencepiece;

pub use error::{Error, Result};

use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::canonical::CanonicalFile;
use policy::ReadOptions;

/// What [`detect`] found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Detected {
    /// A GGUF file.
    Gguf,
    /// A safetensors file.
    Safetensors,
    /// A directory, which may be a Hugging Face model directory.
    Directory,
    /// A tensor format that is recognised but not read (yet). The text names it.
    Unsupported(&'static str),
}

/// The whole of the file at `path`, or `None` when it holds more than `max_bytes`. The limit is on what is read, not
/// on the size the file system reports (a special file can report none and never end).
pub(crate) fn read_at_most(path: &Path, max_bytes: u64) -> Result<Option<Vec<u8>>> {
    let io_error = |source| Error::Io { path: path.to_path_buf(), source };
    let mut bytes = Vec::new();
    File::open(path).map_err(io_error)?.take(max_bytes.saturating_add(1)).read_to_end(&mut bytes).map_err(io_error)?;
    Ok((bytes.len() as u64 <= max_bytes).then_some(bytes))
}

/// Works out the format of the file or directory at `path` from its contents.
///
/// DECISION: the order of the tests is this library's own; each signature is its format's, but no format ranks
/// itself against the others. Formats with a real signature are tested first, strongest first. File extensions are
/// never used: a `.bin` that matches safetensors is safetensors.
///
/// Only GGUF and safetensors lead to a reader. The other signatures are still recognised, so that a user gets "this
/// is a PyTorch checkpoint, which is not supported" rather than "unrecognised format".
///
/// # Errors
///
/// [`Error::Io`] if the file cannot be read, and [`Error::UnknownFormat`] if nothing matches.
pub fn detect(path: &Path) -> Result<Detected> {
    let io_error = |source| Error::Io { path: path.to_path_buf(), source };
    if path.is_dir() {
        return Ok(Detected::Directory);
    }
    let mut file = File::open(path).map_err(io_error)?;
    let size = file.metadata().map_err(io_error)?.len();
    let mut head = Vec::with_capacity(16);
    file.by_ref().take(16).read_to_end(&mut head).map_err(io_error)?;
    detect_bytes(&head, size).ok_or_else(|| Error::UnknownFormat {
        path: path.to_path_buf(),
        detail: format!("the first bytes {:02x?} match no known model format", &head[..head.len().min(8)]),
    })
}

/// [`detect`] on the first (up to) 16 bytes of a file of `size` bytes.
pub fn detect_bytes(head: &[u8], size: u64) -> Option<Detected> {
    // 1. GGUF: "GGUF" at offset 0. Versions, including big-endian and v1, are the reader's business
    //    so that it can say exactly why it refuses one.
    if head.starts_with(gguf::MAGIC) {
        return Some(Detected::Gguf);
    }
    // 2. npy: "\x93NUMPY".
    if head.starts_with(b"\x93NUMPY") {
        return Some(Detected::Unsupported("a NumPy .npy array"));
    }
    // 3. ZIP: PyTorch checkpoints and .npz archives are ZIP files.
    if head.starts_with(b"PK\x03\x04") || head.starts_with(b"PK\x05\x06") {
        return Some(Detected::Unsupported("a ZIP archive (a PyTorch .pt/.bin checkpoint or a NumPy .npz)"));
    }
    // 4. HDF5 at offset 0. (A user block would put it at 512 or later; such files are not model weights.)
    if head.starts_with(b"\x89HDF\r\n\x1a\n") {
        return Some(Detected::Unsupported("an HDF5 file"));
    }
    // 5. safetensors, which has no magic bytes: a u64 N with 2 <= N <= 100,000,000,
    //    8 + N <= the file size, and byte 8 is '{'. This must come before any pickle test, because some
    //    header lengths (640, 896, ...) make the first two bytes look like a pickle prefix.
    if let (Some(&length), Some(&b'{')) = (head.first_chunk::<8>(), head.get(8)) {
        let n = u64::from_le_bytes(length);
        if (2..=100_000_000).contains(&n) && n.checked_add(8).is_some_and(|end| end <= size) {
            return Some(Detected::Safetensors);
        }
    }
    // 6. Legacy PyTorch pickle: its 14-byte prefix (a protocol-2 pickle of the magic number 0x1950a86a20f9469cfc6c).
    if head.starts_with(&[0x80, 0x02, 0x8a, 0x0a, 0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19]) {
        return Some(Detected::Unsupported("a legacy PyTorch pickle checkpoint"));
    }
    None
}

/// Detects the format of the file at `path` and reads it.
///
/// One file is read. The first part of a split GGUF model is read as it is, alone: [`gguf::join_parts`] adds the
/// others. A safetensors file with a header over the format's limit is not detected as safetensors, whatever
/// [`ReadOptions::max_safetensors_header`] says: read it with [`safetensors::read_file`].
///
/// # Errors
///
/// Whatever [`detect`] or the format's reader returns. A directory, or a recognised format that is
/// not read, is [`Error::Unsupported`]; use [`hf_dir::HfDirectory`] for directories.
pub fn read_file(path: &Path, options: &ReadOptions) -> Result<CanonicalFile> {
    match detect(path)? {
        Detected::Gguf => gguf::read_file(path, options),
        Detected::Safetensors => safetensors::read_file(path, options),
        Detected::Directory => Err(Error::Unsupported {
            path: path.to_path_buf(),
            detail: "this is a directory; open it as a Hugging Face model directory".into(),
        }),
        Detected::Unsupported(what) => Err(Error::Unsupported {
            path: path.to_path_buf(),
            detail: format!("this is {what}; GGUF and safetensors files are read"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_order() {
        assert_eq!(detect_bytes(b"GGUF\x03\0\0\0", 100), Some(Detected::Gguf));
        let mut st = 2u64.to_le_bytes().to_vec();
        st.extend(b"{}");
        assert_eq!(detect_bytes(&st, 10), Some(Detected::Safetensors));
        assert_eq!(detect_bytes(&st, 9), None, "8 + N must fit in the file");
        // N = 640 starts with 80 02, like a pickle, and must still be safetensors.
        let mut n640 = 640u64.to_le_bytes().to_vec();
        n640.push(b'{');
        assert_eq!(&n640[..2], &[0x80, 0x02]);
        assert_eq!(detect_bytes(&n640, 652), Some(Detected::Safetensors));
        assert!(matches!(detect_bytes(b"PK\x03\x04rest", 100), Some(Detected::Unsupported(_))));
        assert_eq!(detect_bytes(b"hello world", 100), None);
    }
}
