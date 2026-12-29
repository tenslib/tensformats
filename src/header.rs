//! # A model file's header alone
//!
//! What a GGUF or safetensors file holds, from its first bytes: the metadata, and each tensor's name, number format,
//! shape, size and place. The tensors' data need not be there, so a model can be looked at before it is downloaded, and a
//! file that was cut off can still say what it should hold.
//!
//! ```text
//!   the file     | header                    | the tensors' data ...                              |
//!   the bytes    |-------------|                               NeedsMore { at_least }
//!                |---------------------------|--------|       Whole(FileHeader)
//! ```
//!
//! [`read_start`] takes whatever is there of the start of the file. Where that ends inside the header, it says how many
//! bytes are needed to go on, so that a caller can fetch more and ask again:
//!
//! ```no_run
//! use tensformats::header::{HeaderStart, read_start};
//! # fn fetch(first: u64) -> Vec<u8> { unimplemented!() }
//!
//! let mut bytes = fetch(1 << 20);
//! let header = loop {
//!     match read_start(&bytes, None, "model.gguf".as_ref(), &Default::default())? {
//!         HeaderStart::Whole(header) => break header,
//!         // At least twice as much, so that a long header does not take many rounds.
//!         HeaderStart::NeedsMore { at_least } => bytes = fetch(at_least.max(2 * bytes.len() as u64)),
//!     }
//! };
//! println!("{} tensors, {} bytes in all", header.tensors.len(), header.file_len());
//! # Ok::<(), tensformats::Error>(())
//! ```
//!
//! ## Which rules hold
//!
//! Every rule about the header itself, strict or lenient as [`crate::policy`] says, so a header that reads here can still
//! belong to a file that [`crate::read_file`] refuses. Not checked are those that need the data: that it lies in the file,
//! that the padding is zero, that nothing follows the last tensor. [`FileHeader::file_len`] is what a whole file has.
//!
//! One thing is taken here that a whole file's reader refuses: in a lenient read, a tensor in a format this library does
//! not know is kept, with a warning, as [`TensorFormat::Unknown`].

use std::path::Path;

use tensmath::DTypeId;

use crate::canonical::{Metadata, Warning};
use crate::error::{Error, Result};
use crate::policy::ReadOptions;
use crate::{Detected, detect_bytes, gguf, safetensors};

/// What [`read_start`] made of the first bytes of a file.
#[derive(Debug, Clone)]
pub enum HeaderStart {
    /// The whole header was there.
    Whole(FileHeader),
    /// The bytes end inside the header.
    NeedsMore {
        /// How many bytes from the start of the file are needed to go on: always more than were given. The whole header
        /// where the format says how long it is (safetensors, once its first 8 bytes are there), else up to the end of
        /// what was being read, and more may be asked for then.
        ///
        /// It is what the file says, so a damaged one can ask for more than it has: compare it with the file's length, or
        /// give [`read_start`] that, which then refuses the file.
        at_least: u64,
    },
}

/// A file's header: what the file holds, without its data.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FileHeader {
    /// The format, `"gguf"` or `"safetensors"`.
    pub format_id: &'static str,
    /// The format's version, where it has one.
    pub version: Option<u32>,
    /// The file's metadata.
    pub metadata: Metadata,
    /// The tensors, in the header's order.
    pub tensors: Vec<TensorHeader>,
    /// Where the tensors' data begins, in bytes from the start of the file.
    pub data_start: u64,
    /// Rules the header breaks that did not stop the read, and other things worth knowing.
    pub warnings: Vec<Warning>,
}

impl FileHeader {
    /// The least length of a file that holds all of the tensors, as far as their sizes are known: a shorter one was cut off.
    /// ([`TensorHeader::end`] says which of them it still holds.)
    pub fn file_len(&self) -> u64 {
        let ends = self.tensors.iter().map(|t| t.end().unwrap_or(t.offset));
        ends.max().map_or(self.data_start, |end| end.max(self.data_start))
    }

    /// The first tensor named `name`.
    pub fn tensor(&self, name: &str) -> Option<&TensorHeader> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

/// A tensor as the header describes it. There is no data with it: [`crate::canonical::CanonicalTensor`] has that.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TensorHeader {
    /// Its name.
    pub name: String,
    /// Its number format.
    pub format: TensorFormat,
    /// Its shape, outermost dimension first.
    pub shape: Vec<u64>,
    /// Where its data begins, in bytes from the start of the file.
    pub offset: u64,
    /// The size of its data in bytes; `None` where the format is not known and the file does not say.
    pub len: Option<u64>,
}

impl TensorHeader {
    /// Where its data ends, in bytes from the start of the file, if its size is known. A file shorter than this has lost some
    /// of the tensor.
    pub fn end(&self) -> Option<u64> {
        // The readers checked that the sum fits.
        self.len.map(|len| self.offset + len)
    }
}

/// A tensor's number format, known to this library or not.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TensorFormat {
    /// One this library reads.
    Known(DTypeId),
    /// One it does not: only a lenient read gives it.
    Unknown {
        /// What it is called: a safetensors file's own name for it, a GGUF type's where that is known (a type that was
        /// removed, or a fork's), else `type <code>`.
        name: String,
        /// A GGUF file's code for it.
        code: Option<u32>,
    },
}

/// Reads the header of the GGUF or safetensors file that `bytes` are the start of. `file_len` is the whole file's length,
/// where the caller knows it: a header that claims more than that is refused, where without it more bytes are asked for.
/// `path` is only used in messages.
///
/// # Errors
///
/// - [`Error::UnknownFormat`] if the bytes begin neither kind of file.
/// - [`Error::RuleViolation`] if the header breaks a rule the policy rejects, or a safetensors file ends inside it.
/// - [`Error::Malformed`] if it is damaged in a way no rule names (for example, a GGUF file ends inside it).
/// - [`Error::Unsupported`] for a big-endian GGUF file with tensors and, in a strict read, a safetensors dtype this library
///   does not know.
pub fn read_start(bytes: &[u8], file_len: Option<u64>, path: &Path, options: &ReadOptions) -> Result<HeaderStart> {
    // A file is at least as long as its start.
    let file_len = file_len.map(|len| len.max(bytes.len() as u64));
    // The 9 bytes that tell the two formats apart ([`detect_bytes`]).
    let telling = 9;
    if bytes.len() < telling && !bytes.starts_with(gguf::MAGIC) && file_len.is_none_or(|len| len >= telling as u64) {
        return Ok(HeaderStart::NeedsMore { at_least: telling as u64 });
    }
    let head = &bytes[..bytes.len().min(16)];
    // A safetensors file that ends inside its header, as a download that stopped early does, is not taken for one by its
    // length; it is read as one here all the same, for an error that says so.
    let detected = detect_bytes(head, file_len.unwrap_or(u64::MAX)).or_else(|| detect_bytes(head, u64::MAX));
    match detected {
        Some(Detected::Gguf) => gguf::read_start(bytes, file_len, path, options),
        Some(Detected::Safetensors) => safetensors::read_start(bytes, file_len, path, options),
        other => Err(Error::UnknownFormat {
            path: path.to_path_buf(),
            detail: match other {
                Some(Detected::Unsupported(what)) => format!("{what}, whose header is not read"),
                _ => "the first bytes begin neither a GGUF nor a safetensors file".into(),
            },
        }),
    }
}

/// Reads the header of the file at `path`, whole or cut off: its data is not looked at.
///
/// # Errors
///
/// As for [`read_start`], a file that ends inside its header being refused; and [`Error::Io`] or [`Error::Mem`] if it cannot
/// be opened or mapped.
pub fn read_file(path: &Path, options: &ReadOptions) -> Result<FileHeader> {
    let buffer = tensmem::mmap::map_file(path)?;
    let bytes = buffer
        .as_host_slice()
        .ok_or_else(|| Error::Unsupported { path: path.into(), detail: "the buffer is not in CPU memory".into() })?;
    match read_start(bytes, Some(bytes.len() as u64), path, options)? {
        HeaderStart::Whole(header) => Ok(header),
        // Not reached: no more is asked for than the file's length, and all of it is there.
        HeaderStart::NeedsMore { at_least } => Err(Error::Malformed {
            path: path.into(),
            format: "model",
            detail: format!("the file ends inside its header ({at_least} bytes are needed)"),
        }),
    }
}
