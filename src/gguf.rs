//! # GGUF reader
//!
//! Reads a GGUF file into a [`CanonicalFile`]. The tensors stay in the
//! mapped file; only the header is parsed.
//!
//! ## File layout
//!
//! ```text
//!   offset 0   "GGUF"            magic
//!              u32 version       2 or 3
//!              u64 tensor_count
//!              u64 kv_count
//!              kv_count * { string key, u32 value_type, value }           the metadata
//!              tensor_count * { string name, u32 n_dims, u64 ne[n_dims],
//!                               u32 type, u64 offset }                     the tensor infos
//!              zero padding up to a multiple of ALIGNMENT (default 32)
//!   data_start tensor data; each tensor at data_start + offset
//! ```
//!
//! A `string` is a u64 byte length followed by that many UTF-8 bytes, with no terminator. Everything
//! is little-endian, except in the rare big-endian files that version 3 allows (see below).
//!
//! ## Dimension order
//!
//! GGUF stores dimensions as its `ne` array, **innermost first**: a PyTorch weight of shape
//! `[4096, 11008]` is stored as `ne = [11008, 4096]`. The canonical model is outermost first, so this
//! reader reverses `ne`. Quantisation blocks run along `ne[0]`, the innermost axis.
//!
//! ## How the rules are applied
//!
//! The format's rules are [`crate::rules`]' `GGUF_*`: what its reference reader enforces, and what the format's
//! description asks beyond that. Each is checked where the reader meets it, through the crate's checker, so the read
//! policy (strict or lenient) applies to all of them alike ([`crate::policy`]).
//!
//! ## Not done here
//!
//! - **Big-endian files** are detected, and their metadata is read, but files that also contain tensors are
//!   refused. How quantised blocks are byte-swapped in them is not settled.
//! - **Split files** (`-00001-of-00003.gguf`) are each read as a file; [`join_parts`] puts a split model's parts
//!   together.
//! - **Dequantisation** is not here: the tensors are read as their stored bytes (tensmath decodes them).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tensmem::Buffer;

use crate::canonical::{ArrayValue, CanonicalFile, CanonicalTensor, Metadata, Provenance, TensorData, TypedValue};
use crate::error::Result;
use crate::header::{FileHeader, HeaderStart, TensorFormat, TensorHeader};
use tensmath::dtype::GgmlType;
use tensmath::{DTypeId, DTypeKind};

use crate::policy::{Checker, ReadOptions, ReadPolicy};
use crate::rules;

/// The format id used in provenance and error messages.
const FORMAT: &str = "gguf";

/// The magic bytes at offset 0.
pub const MAGIC: &[u8; 4] = b"GGUF";

/// The data alignment when `general.alignment` is absent (the format's default).
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// The format's limits, which strict reads enforce: names shorter than 64 bytes and at most four dimensions.
const GGML_MAX_NAME: usize = 64;
const GGML_MAX_DIMS: u32 = 4;

/// The larger limits a lenient read accepts instead, with a warning: enough for the names and shapes other tools'
/// files have, and still a bound on what a damaged header can make the reader allocate.
const LENIENT_MAX_NAME: usize = 1024;
const LENIENT_MAX_DIMS: u32 = 8;
/// How deep a lenient read takes arrays inside arrays (a strict read takes none).
const LENIENT_MAX_NESTING: u32 = 8;

/// One more than the largest type code GGUF defines.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/include/ggml.h enum ggml_type.
const GGML_TYPE_COUNT: u32 = 44;

/// The type codes GGUF had and has removed, with the names they had. Their numbers are not given to other types.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/include/ggml.h enum ggml_type (the commented-out entries).
const REMOVED_TYPES: &[(u32, &str)] = &[
    (4, "Q4_2"),
    (5, "Q4_3"),
    (31, "Q4_0_4_4"),
    (32, "Q4_0_4_8"),
    (33, "Q4_0_8_8"),
    (36, "IQ4_NL_4_4"),
    (37, "IQ4_NL_4_8"),
    (38, "IQ4_NL_8_8"),
];

/// The type codes meant for intermediate values in a computation, not for storing (Q8_1 and Q8_K). A file that
/// stores a tensor as one is read, with a warning.
const INTERMEDIATE_TYPES: &[u32] = &[9, 15];

/// The type codes whose layout in a file is worked out, not stated by the format or confirmed against a reference
/// (Q8_1, which no tool writes). A file that uses one is read, with a warning.
pub const UNSETTLED_TYPES: &[u32] = &[9];

/// What a tensor's type code means to a reader ([`tensor_type`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TensorType {
    /// A format that files store.
    Stored(&'static GgmlType),
    /// A format meant for intermediate values in a computation; a file that stores it is read, with a warning.
    IntermediateOnly(&'static GgmlType),
    /// A code GGUF had and has removed, with the name it had. A tensor of it is refused: its layout is gone.
    Removed(&'static str),
    /// A code outside the format that only one fork writes (PrismML's). A tensor of it is refused.
    Fork(&'static GgmlType),
    /// A code that names nothing.
    Unknown,
}

/// What the type code `code` of a tensor-info entry means.
pub fn tensor_type(code: u32) -> TensorType {
    if let Some(&(_, name)) = REMOVED_TYPES.iter().find(|(removed, _)| *removed == code) {
        return TensorType::Removed(name);
    }
    match DTypeId::from_ggml_type(code) {
        // DECISION: a fork's codes are refused even from a file known to come from the fork, so that no fork's
        // numbering is taken from a file that may mean something else by it. They lie above ggml's own codes.
        Some(ggml) if !ggml.upstream || code >= GGML_TYPE_COUNT => TensorType::Fork(ggml),
        Some(ggml) if INTERMEDIATE_TYPES.contains(&code) => TensorType::IntermediateOnly(ggml),
        Some(ggml) => TensorType::Stored(ggml),
        None => TensorType::Unknown,
    }
}

/// The type code in front of each metadata value, and of an array's elements.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/include/gguf.h enum gguf_type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GgufValueType {
    Uint8,
    Int8,
    Uint16,
    Int16,
    Uint32,
    Int32,
    Float32,
    Bool,
    String,
    Array,
    Uint64,
    Int64,
    Float64,
}

impl GgufValueType {
    /// The value type with this code; `None` for a code above 12.
    fn from_code(code: u32) -> Option<Self> {
        use GgufValueType::*;
        const BY_CODE: [GgufValueType; 13] =
            [Uint8, Int8, Uint16, Int16, Uint32, Int32, Float32, Bool, String, Array, Uint64, Int64, Float64];
        BY_CODE.get(code as usize).copied()
    }
}

/// Reads the GGUF file at `path`, mapping it into memory.
///
/// # Errors
///
/// - [`Error::Io`](crate::Error::Io) / [`Error::Mem`](crate::Error::Mem) if the file cannot be opened
///   or mapped.
/// - [`Error::RuleViolation`](crate::Error::RuleViolation) if the file breaks a GGUF rule the policy
///   rejects.
/// - [`Error::Malformed`](crate::Error::Malformed) if it is damaged in a way no rule names (for example,
///   it ends inside a value).
/// - [`Error::Unsupported`](crate::Error::Unsupported) for big-endian files that contain tensors.
pub fn read_file(path: &Path, options: &ReadOptions) -> Result<CanonicalFile> {
    let buffer = Arc::new(tensmem::mmap::map_file(path)?);
    read_buffer(buffer, path, options)
}

/// A GGUF model whose first file, `first`, read from `path`, says it is one of several (`split.count` over 1),
/// with the tensors of its other parts added; a model of one file as it is.
///
/// The parts are `parts` when given (a store that names them otherwise, such as Ollama's blobs: in order, the
/// first being `path`), else the files named by GGUF's split convention beside `path`, which must then be
/// `<prefix>-00001-of-<NNNNN>.gguf`. The metadata is the first file's alone; each other part must carry its
/// `split.no`; each tensor keeps its data in its own file.
///
/// What makes the parts one model, each checked:
///
/// 1. the first file's `split.count` (UINT16; absent means 1), when over 1, comes with its `split.no`, which is 0;
/// 2. the parts are `<prefix>-00001-of-<n>.gguf` to `<prefix>-<n>-of-<n>.gguf` beside it, its own name having that
///    form, unless they are given as a list of exactly n files in part order;
/// 3. part i's `split.no` is a UINT16 and is i;
/// 4. the metadata is the first part's;
/// 5. each tensor comes from its own file, and no name appears in two parts;
/// 6. there are as many tensors in all as the first part's `split.tensors.count` says (INT32, required then).
///
/// Files beyond the n parts are refused. The general keys ([`rules::GGUF_GENERAL_KEYS`]) are asked of the joined
/// model, on the first part's metadata.
///
/// # Errors
///
/// [`crate::Error::Malformed`] when the parts do not make one model (a part missing, out of order or of another set, a
/// tensor twice, the wrong number of tensors), and any error reading a part.
// UPSTREAM llama.cpp 7bcbc04fbf47 src/llama-model-loader.cpp, the `llama_model_loader` constructor: how it finds and
// checks a split model's parts. Its other way of splitting (`--shard` files) is not read.
pub fn join_parts(
    first: CanonicalFile,
    path: &Path,
    parts: &[PathBuf],
    options: &ReadOptions,
) -> Result<CanonicalFile> {
    join_parts_counted(first, path, parts, options).map(|(file, _)| file)
}

/// [`join_parts`], and how many of the model's tensors each part holds, in the parts' order: the first so many of
/// [`CanonicalFile::tensors`] are the first part's, the next the second's, and so on. One count for a model of one file.
///
/// # Errors
///
/// As for [`join_parts`].
pub fn join_parts_counted(
    mut first: CanonicalFile,
    path: &Path,
    parts: &[PathBuf],
    options: &ReadOptions,
) -> Result<(CanonicalFile, Vec<usize>)> {
    let mut counts = vec![first.tensors.len()];
    let malformed =
        |at: &Path, detail: String| crate::Error::Malformed { path: at.to_path_buf(), format: "gguf", detail };
    let u16_key = |file: &CanonicalFile, key: &str, at: &Path| -> Result<Option<u16>> {
        match file.metadata.get(key) {
            None => Ok(None),
            Some(TypedValue::U16(n)) => Ok(Some(*n)),
            Some(other) => Err(malformed(at, format!("{key} is {}, not uint16", other.type_name()))),
        }
    };
    let count = u16_key(&first, "split.count", path)?.unwrap_or(1);
    if count <= 1 {
        if parts.len() > 1 {
            return Err(malformed(
                path,
                format!("{} files were given, but the model is not split (no split.count over 1)", parts.len()),
            ));
        }
        return Ok((first, counts));
    }
    match u16_key(&first, "split.no", path)? {
        Some(0) => {}
        Some(n) => {
            return Err(malformed(
                path,
                format!("this is part {} of {count}; a split model is opened by its first part", u32::from(n) + 1),
            ));
        }
        None => return Err(malformed(path, format!("split.count is {count} but split.no is missing"))),
    }
    let paths: Vec<PathBuf> = if parts.is_empty() {
        let name = path.to_string_lossy();
        let suffix = format!("-{:05}-of-{count:05}.gguf", 1);
        let Some(prefix) = name.strip_suffix(&suffix) else {
            return Err(malformed(
                path,
                format!(
                    "part 1 of {count}, but its name does not end in {suffix}, so its other parts cannot be found by name"
                ),
            ));
        };
        (1..=count).map(|i| PathBuf::from(format!("{prefix}-{i:05}-of-{count:05}.gguf"))).collect()
    } else if parts.len() != usize::from(count) {
        return Err(malformed(path, format!("{} files were given for a model in {count} parts", parts.len())));
    } else {
        parts.to_vec()
    };
    let mut names: HashSet<String> = first.tensors.iter().map(|t| t.name.clone()).collect();
    for (i, part_path) in paths.iter().enumerate().skip(1) {
        if !part_path.is_file() {
            return Err(malformed(part_path, format!("part {} of {count} of {} is missing", i + 1, path.display())));
        }
        let part = read_file(part_path, options)?;
        match u16_key(&part, "split.no", part_path)? {
            Some(n) if usize::from(n) == i => {}
            Some(n) => {
                return Err(malformed(
                    part_path,
                    format!("this is part {} of its set, not part {} of {}", u32::from(n) + 1, i + 1, path.display()),
                ));
            }
            None => {
                return Err(malformed(
                    part_path,
                    format!("split.no is missing (part {} of {})", i + 1, path.display()),
                ));
            }
        }
        counts.push(part.tensors.len());
        for tensor in part.tensors {
            if !names.insert(tensor.name.clone()) {
                return Err(malformed(part_path, format!("tensor {} is in more than one part", tensor.name)));
            }
            first.tensors.push(tensor);
        }
        // The general keys are asked of the model's metadata, which is the first part's; the later parts hold only
        // split.* keys, so their own warnings about them are dropped (the joined model is checked below). Anything
        // else a part's reading found is kept.
        let kept = part.provenance.warnings.into_iter().filter(|w| w.rule != Some(rules::GGUF_GENERAL_KEYS.id));
        first.provenance.warnings.extend(kept);
    }
    let declared = match first.metadata.get("split.tensors.count") {
        Some(TypedValue::I32(n)) => *n,
        Some(other) => return Err(malformed(path, format!("split.tensors.count is {}, not int32", other.type_name()))),
        None => return Err(malformed(path, "split.tensors.count is missing".into())),
    };
    if usize::try_from(declared).ok() != Some(first.tensors.len()) {
        return Err(malformed(
            path,
            format!("the parts hold {} tensors, but split.tensors.count is {declared}", first.tensors.len()),
        ));
    }
    // "When a tensor is quantised" means any tensor of the joined model; the first part's own check saw only its
    // tensors.
    let quantised = first.tensors.iter().any(|t| t.dtype.info().kind == DTypeKind::Block);
    let said = first
        .provenance
        .warnings
        .iter()
        .any(|w| w.rule == Some(rules::GGUF_GENERAL_KEYS.id) && w.message.contains("quantization_version"));
    if quantised && !said && !first.metadata.contains_key("general.quantization_version") {
        first.provenance.warnings.push(crate::canonical::Warning {
            rule: Some(rules::GGUF_GENERAL_KEYS.id),
            message: "the model has quantised tensors but no general.quantization_version".into(),
        });
    }
    Ok((first, counts))
}

/// Reads a GGUF file that is already in a CPU buffer. `path` is only used in messages.
///
/// # Errors
///
/// As for [`read_file`], apart from opening the file.
pub fn read_buffer(buffer: Arc<Buffer>, path: &Path, options: &ReadOptions) -> Result<CanonicalFile> {
    let mut checker = Checker::new(path, options.policy);
    let bytes = buffer.as_host_slice().ok_or_else(|| checker.unsupported("the buffer is not in CPU memory".into()))?;
    let header = parse_header(bytes, &mut checker)?;

    let mut tensors = Vec::with_capacity(header.infos.len());
    for info in &header.infos {
        let data = TensorData::new(Arc::clone(&buffer), to_usize(info.absolute_offset), to_usize(info.nbytes))?;
        tensors.push(CanonicalTensor {
            name: info.name.clone(),
            dtype: info.dtype,
            shape: info.ne.iter().rev().copied().collect(),
            data,
            attrs: Metadata::new(),
        });
    }

    let mut metadata = header.metadata;
    apply_orig_shapes(tensors.iter_mut().map(|t| (t.name.as_str(), &mut t.shape)), &mut metadata, &mut checker);

    Ok(CanonicalFile {
        tensors,
        metadata,
        provenance: Provenance {
            format_id: FORMAT,
            version: Some(header.version),
            source_path: path.to_path_buf(),
            warnings: checker.into_warnings(),
        },
    })
}

/// Converts a file offset or size, already checked against the file length, to `usize`.
fn to_usize(value: u64) -> usize {
    // Every value passed here was checked to lie inside the mapped file, and a mapping's length is a `usize`, so the
    // conversion cannot fail.
    usize::try_from(value).expect("checked against the file length, which fits usize")
}

/// One tensor-info entry, after validation.
#[derive(Debug)]
struct TensorInfo {
    name: String,
    /// GGUF order: innermost first.
    ne: Vec<u64>,
    dtype: DTypeId,
    /// Offset of the first byte from the start of the file.
    absolute_offset: u64,
    nbytes: u64,
}

/// Everything before the tensor data.
#[derive(Debug)]
struct Header {
    version: u32,
    metadata: Metadata,
    infos: Vec<TensorInfo>,
}

/// A bounds-checked reader over the file's bytes. Every read either succeeds or returns an error
/// naming what was being read; nothing past the end of the bytes is ever touched.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    big_endian: bool,
    /// The whole file's length: the bytes', or more where they are only its start (`u64::MAX` where it is not known).
    file_len: u64,
    /// Set by a read that failed because the bytes end and not the file: how many bytes of the file it needs.
    short: Option<u64>,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8], file_len: u64) -> Self {
        Cursor { bytes, pos: 0, big_endian: false, file_len, short: None }
    }

    /// What is left of the file.
    fn remaining(&self) -> u64 {
        self.file_len - self.pos as u64
    }

    /// Whether `n` more bytes are there; an error where they are in the file and not among the bytes (`short` says how
    /// many are needed), and `false` where the file does not have them.
    // Asked of every value and string of a header, of which a vocabulary has hundreds of thousands: only the common answer is
    // inlined. (With all of it here, headers read 11 to 20% slower.)
    #[inline]
    fn has(&mut self, n: u64, what: &str, checker: &Checker) -> Result<bool> {
        if n <= (self.bytes.len() - self.pos) as u64 { Ok(true) } else { self.lacks(n, what, checker) }
    }

    /// [`Cursor::has`] where the bytes do not have `n` more.
    #[cold]
    fn lacks(&mut self, n: u64, what: &str, checker: &Checker) -> Result<bool> {
        if n > self.remaining() {
            return Ok(false);
        }
        self.short = Some(self.pos as u64 + n);
        Err(checker.malformed(FORMAT, format!("the bytes given end inside {what}")))
    }

    /// The next `n` bytes, or a "file ends inside ..." error.
    fn take(&mut self, n: usize, what: &str, checker: &Checker) -> Result<&'a [u8]> {
        if !self.has(n as u64, what, checker)? {
            return Err(checker.malformed(
                FORMAT,
                format!(
                    "the file ends inside {what} (needs {n} bytes at offset {}, {} left)",
                    self.pos,
                    self.remaining()
                ),
            ));
        }
        let slice = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn array<const N: usize>(&mut self, what: &str, checker: &Checker) -> Result<[u8; N]> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N, what, checker)?);
        Ok(out)
    }

    fn u8(&mut self, what: &str, checker: &Checker) -> Result<u8> {
        Ok(self.array::<1>(what, checker)?[0])
    }
}

/// Integer and float reads, in the file's byte order. One macro rather than ten near-identical
/// methods.
macro_rules! cursor_scalar {
    ($($name:ident: $t:ty),* $(,)?) => {
        impl Cursor<'_> {
            $(
                fn $name(&mut self, what: &str, checker: &Checker) -> Result<$t> {
                    let raw = self.array::<{ std::mem::size_of::<$t>() }>(what, checker)?;
                    Ok(if self.big_endian { <$t>::from_be_bytes(raw) } else { <$t>::from_le_bytes(raw) })
                }
            )*
        }
    };
}
cursor_scalar!(u16: u16, u32: u32, u64: u64, i8: i8, i16: i16, i32: i32, i64: i64, f32: f32, f64: f64);

impl Cursor<'_> {
    /// Reads a `gguf_string`: u64 length, then UTF-8 bytes.
    fn string(&mut self, what: &str, checker: &Checker) -> Result<String> {
        let len = self.u64(what, checker)?;
        // Every length is bounded by what is left of the file before anything is allocated.
        let fits = self.has(len, what, checker)?;
        checker.require(&rules::GGUF_LENGTH_FITS, fits, || {
            format!("{what} claims {len} bytes, but only {} remain in the file", self.remaining())
        })?;
        let raw = self.take(len as usize, what, checker)?;
        String::from_utf8(raw.to_vec())
            .map_err(|e| checker.malformed(FORMAT, format!("{what} is not valid UTF-8 ({e})")))
    }

    /// Checks a count of items before allocating room for them. `min_item_bytes` is the smallest
    /// size one item can have in the file, so `count * min_item_bytes` must fit in what is left.
    fn check_count(&mut self, count: u64, min_item_bytes: u64, what: &str, checker: &Checker) -> Result<()> {
        // Every count is bounded by what is left of the file before anything is allocated (a corrupt count could
        // otherwise ask for terabytes).
        let fits = match count.checked_mul(min_item_bytes) {
            Some(needed) => self.has(needed, what, checker)?,
            None => false,
        };
        checker.require(&rules::GGUF_LENGTH_FITS, fits, || {
            format!("{what} is {count}, which cannot fit in the {} bytes left in the file", self.remaining())
        })
    }
}

/// The header as it is written, before the tensors' places are worked out.
struct RawHeader {
    version: u32,
    metadata: Metadata,
    alignment: u64,
    infos: Vec<RawTensorInfo>,
    /// Where it ends.
    end: u64,
}

/// Parses everything up to the tensor data, applying the GGUF rules.
fn parse_header(bytes: &[u8], checker: &mut Checker) -> Result<Header> {
    let raw = parse_raw_header(&mut Cursor::new(bytes, bytes.len() as u64), false, checker)?;
    let infos = place_tensors(bytes, raw.end, raw.alignment, raw.infos, checker)?;
    check_metadata_recommendations(&raw.metadata, infos.iter().map(|t| t.dtype), checker);
    surface_dtype_certainty(infos.iter().map(|t| (t.dtype, t.name.as_str())), checker);
    Ok(Header { version: raw.version, metadata: raw.metadata, infos })
}

/// Reads the header of the GGUF file that `bytes` are the start of ([`crate::header::read_start`]), `file_len` long where
/// that is known.
pub(crate) fn read_start(
    bytes: &[u8],
    file_len: Option<u64>,
    path: &Path,
    options: &ReadOptions,
) -> Result<HeaderStart> {
    let mut checker = Checker::new(path, options.policy);
    let mut cursor = Cursor::new(bytes, file_len.unwrap_or(u64::MAX));
    let raw = match parse_raw_header(&mut cursor, true, &mut checker) {
        Ok(raw) => raw,
        Err(error) => return cursor.short.map_or(Err(error), |at_least| Ok(HeaderStart::NeedsMore { at_least })),
    };
    // As `place_tensors`, for what the header itself says.
    let data_start = raw.end.div_ceil(raw.alignment).checked_mul(raw.alignment);
    let mut tensors = Vec::with_capacity(raw.infos.len());
    // Where the next tensor should be; not known after one whose size is not.
    let mut expected_offset = Some(0u64);
    for info in raw.infos {
        checker.check(&rules::GGUF_OFFSET_ALIGNED, info.offset % raw.alignment == 0, || {
            format!("{:?} is at offset {}, not a multiple of the alignment {}", info.name, info.offset, raw.alignment)
        })?;
        let len = info.stored.map(|(_, nbytes)| nbytes);
        let offset = data_start.and_then(|start| start.checked_add(info.offset));
        // A place past what 64 bits count is in no file, however long.
        let end = offset.and_then(|start| start.checked_add(len.unwrap_or(0)));
        checker.require(&rules::GGUF_DATA_IN_FILE, end.is_some(), || {
            format!("{:?} is at offset {}, past the end of any file", info.name, info.offset)
        })?;
        if let Some(expected) = expected_offset {
            checker.check(&rules::GGUF_OFFSETS_IN_ORDER, info.offset == expected, || {
                format!("{:?} is at offset {}; ggml expects {expected}", info.name, info.offset)
            })?;
        }
        expected_offset = len.and_then(|len| (info.offset + len).div_ceil(raw.alignment).checked_mul(raw.alignment));
        tensors.push(TensorHeader {
            format: match info.stored {
                Some((dtype, _)) => TensorFormat::Known(dtype),
                None => TensorFormat::Unknown { name: type_name(info.code), code: Some(info.code) },
            },
            name: info.name,
            shape: info.ne.iter().rev().copied().collect(),
            offset: offset.expect("checked just above"),
            len,
        });
    }
    let known = |t: &TensorHeader| match t.format {
        TensorFormat::Known(dtype) => Some(dtype),
        TensorFormat::Unknown { .. } => None,
    };
    let mut metadata = raw.metadata;
    check_metadata_recommendations(&metadata, tensors.iter().filter_map(known), &mut checker);
    surface_dtype_certainty(tensors.iter().filter_map(|t| Some((known(t)?, t.name.as_str()))), &mut checker);
    apply_orig_shapes(tensors.iter_mut().map(|t| (t.name.as_str(), &mut t.shape)), &mut metadata, &mut checker);
    Ok(HeaderStart::Whole(FileHeader {
        format_id: FORMAT,
        version: Some(raw.version),
        metadata,
        // A file without tensors may end without the padding.
        data_start: if tensors.is_empty() {
            raw.end
        } else {
            data_start.expect("a tensor's place was worked out from it")
        },
        tensors,
        warnings: checker.into_warnings(),
    }))
}

/// The name of a type code that is not read: a removed one's, a fork's, or its number.
fn type_name(code: u32) -> String {
    match tensor_type(code) {
        TensorType::Removed(name) => name.into(),
        TensorType::Fork(ggml) => ggml.name.into(),
        _ => format!("type {code}"),
    }
}

/// Parses the header as it is written. With `keep_unknown`, a lenient read keeps a tensor of a type that is not read, without
/// its size.
fn parse_raw_header(cursor: &mut Cursor<'_>, keep_unknown: bool, checker: &mut Checker) -> Result<RawHeader> {
    // The file starts with the magic "GGUF".
    let start = &cursor.bytes[..cursor.bytes.len().min(4)];
    if MAGIC.starts_with(start) {
        cursor.has(4, "the magic bytes", checker)?;
    }
    checker
        .require(&rules::GGUF_MAGIC, start == MAGIC, || format!("the file starts with {start:02x?}, not \"GGUF\""))?;
    cursor.pos = MAGIC.len();

    // The version is read little-endian first. If its low 16 bits are zero, the file is (very probably)
    // big-endian, and the version is read again that way: the test ggml's reader and gguf-py both use.
    let mut version = cursor.u32("the version", checker)?;
    if version & 0xFFFF == 0 {
        cursor.big_endian = true;
        version = version.swap_bytes();
        checker.warn(
            Some(&rules::GGUF_VERSION),
            "the file is big-endian; llama.cpp refuses such files, and only their metadata is read here".into(),
        );
    }
    checker.require(&rules::GGUF_VERSION, version != 1, || {
        "this is a GGUF version 1 file (32-bit counts), which no current reader loads; convert it again".into()
    })?;
    checker.require(&rules::GGUF_VERSION, version == 2 || version == 3, || {
        format!("version {version} is not one of the supported versions 2 and 3")
    })?;

    let tensor_count = cursor.u64("the tensor count", checker)?;
    let kv_count = cursor.u64("the metadata count", checker)?;

    // The smallest possible metadata entry is an empty key (8-byte length), a type (4) and a 1-byte
    // value: 13 bytes. The smallest tensor info is an empty name (8), n_dims (4), type (4) and offset
    // (8): 24 bytes.
    cursor.check_count(kv_count, 13, "the metadata count", checker)?;
    let metadata = parse_metadata(cursor, kv_count, checker)?;
    let alignment = alignment_from(&metadata, checker)?;

    cursor.check_count(tensor_count, 24, "the tensor count", checker)?;
    let infos = parse_tensor_infos(cursor, tensor_count, keep_unknown, checker)?;

    if cursor.big_endian && !infos.is_empty() {
        return Err(checker.unsupported(
            "big-endian GGUF tensor data: how quantised blocks are byte-swapped is not settled, and llama.cpp \
             refuses these files too"
                .into(),
        ));
    }

    Ok(RawHeader { version, metadata, alignment, infos, end: cursor.pos as u64 })
}

/// Reads `count` metadata entries.
fn parse_metadata(cursor: &mut Cursor<'_>, count: u64, checker: &mut Checker) -> Result<Metadata> {
    let mut metadata = Metadata::new();
    for index in 0..count {
        let key = cursor.string(&format!("metadata key #{index}"), checker)?;
        if key.contains('\0') {
            checker.check(&rules::GGUF_NO_NUL_IN_NAMES, false, || {
                format!("the metadata key {key:?} contains a NUL byte")
            })?;
        }
        let type_code = cursor.u32(&format!("the type of {key:?}"), checker)?;
        let value_type = value_type(type_code, &key, checker)?;
        let value = parse_value(cursor, value_type, &key, checker)?;

        // No duplicate metadata keys. A lenient read keeps
        // the first value, which is the one a reader that stops at the first match would see.
        if metadata.contains_key(&key) {
            checker.check(&rules::GGUF_UNIQUE_NAMES, false, || {
                format!("the metadata key {key:?} appears more than once")
            })?;
            continue;
        }
        metadata.insert(key, value);
    }
    Ok(metadata)
}

/// Decodes a metadata value type code.
fn value_type(code: u32, key: &str, checker: &Checker) -> Result<GgufValueType> {
    // Value types are 0 to 12. Anything else cannot be
    // skipped, because its size is unknown, so this cannot be relaxed.
    let value_type = GgufValueType::from_code(code);
    checker
        .require(&rules::GGUF_VALUE_TYPE, value_type.is_some(), || format!("{key:?} has unknown value type {code}"))?;
    Ok(value_type.expect("checked just above"))
}

/// Reads one metadata value of type `value_type`.
fn parse_value(
    cursor: &mut Cursor<'_>,
    value_type: GgufValueType,
    key: &str,
    checker: &mut Checker,
) -> Result<TypedValue> {
    let what = format!("the value of {key:?}");
    Ok(match value_type {
        GgufValueType::Uint8 => TypedValue::U8(cursor.u8(&what, checker)?),
        GgufValueType::Int8 => TypedValue::I8(cursor.i8(&what, checker)?),
        GgufValueType::Uint16 => TypedValue::U16(cursor.u16(&what, checker)?),
        GgufValueType::Int16 => TypedValue::I16(cursor.i16(&what, checker)?),
        GgufValueType::Uint32 => TypedValue::U32(cursor.u32(&what, checker)?),
        GgufValueType::Int32 => TypedValue::I32(cursor.i32(&what, checker)?),
        GgufValueType::Uint64 => TypedValue::U64(cursor.u64(&what, checker)?),
        GgufValueType::Int64 => TypedValue::I64(cursor.i64(&what, checker)?),
        GgufValueType::Float32 => TypedValue::F32(cursor.f32(&what, checker)?),
        GgufValueType::Float64 => TypedValue::F64(cursor.f64(&what, checker)?),
        GgufValueType::Bool => TypedValue::Bool(parse_bool(cursor, key, checker)?),
        GgufValueType::String => TypedValue::String(cursor.string(&what, checker)?),
        GgufValueType::Array => TypedValue::Array(parse_array(cursor, key, 0, checker)?),
    })
}

/// Reads one BOOL byte.
fn parse_bool(cursor: &mut Cursor<'_>, key: &str, checker: &mut Checker) -> Result<bool> {
    let byte = cursor.u8(&format!("the value of {key:?}"), checker)?;
    // A BOOL byte is 0 or 1. A lenient read treats any other
    // value as true, as C would.
    checker.check(&rules::GGUF_BOOL, byte <= 1, || format!("{key:?} has BOOL byte {byte}, not 0 or 1"))?;
    Ok(byte != 0)
}

/// Reads an ARRAY value: u32 element type, u64 count, then the elements. `depth` is how many arrays this one is
/// inside (a lenient read takes arrays of arrays, to `LENIENT_MAX_NESTING` deep).
fn parse_array(cursor: &mut Cursor<'_>, key: &str, depth: u32, checker: &mut Checker) -> Result<ArrayValue> {
    let element_code = cursor.u32(&format!("the element type of {key:?}"), checker)?;
    let element_type = value_type(element_code, key, checker)?;
    let count = cursor.u64(&format!("the length of {key:?}"), checker)?;

    // The smallest encoding of one element: a string is at least its 8-byte length, an array at
    // least its 4-byte type and 8-byte count, a scalar its own size.
    let min_bytes = match element_type {
        GgufValueType::Uint8 | GgufValueType::Int8 | GgufValueType::Bool => 1,
        GgufValueType::Uint16 | GgufValueType::Int16 => 2,
        GgufValueType::Uint32 | GgufValueType::Int32 | GgufValueType::Float32 => 4,
        GgufValueType::Uint64 | GgufValueType::Int64 | GgufValueType::Float64 | GgufValueType::String => 8,
        GgufValueType::Array => 12,
    };
    cursor.check_count(count, min_bytes, &format!("the length of {key:?}"), checker)?;
    let n = count as usize; // fits: count * min_bytes <= remaining bytes, a usize

    macro_rules! scalars {
        ($variant:ident, $read:ident) => {{
            let mut values = Vec::with_capacity(n);
            for _ in 0..n {
                values.push(cursor.$read(key, checker)?);
            }
            ArrayValue::$variant(values)
        }};
    }
    Ok(match element_type {
        GgufValueType::Uint8 => scalars!(U8, u8),
        GgufValueType::Int8 => scalars!(I8, i8),
        GgufValueType::Uint16 => scalars!(U16, u16),
        GgufValueType::Int16 => scalars!(I16, i16),
        GgufValueType::Uint32 => scalars!(U32, u32),
        GgufValueType::Int32 => scalars!(I32, i32),
        GgufValueType::Uint64 => scalars!(U64, u64),
        GgufValueType::Int64 => scalars!(I64, i64),
        GgufValueType::Float32 => scalars!(F32, f32),
        GgufValueType::Float64 => scalars!(F64, f64),
        GgufValueType::String => scalars!(String, string),
        GgufValueType::Bool => {
            let mut values = Vec::with_capacity(n);
            for _ in 0..n {
                values.push(parse_bool(cursor, key, checker)?);
            }
            ArrayValue::Bool(values)
        }
        GgufValueType::Array => {
            // ggml rejects arrays of arrays. gguf-py reads them, so a lenient read does too, a few levels deep:
            // each level is a call of this function, and a file must not be able to exhaust the stack.
            checker.check(&rules::GGUF_NO_NESTED_ARRAYS, false, || format!("{key:?} is an array of arrays"))?;
            checker.require(&rules::GGUF_LENIENT_LIMITS, depth < LENIENT_MAX_NESTING, || {
                format!("{key:?} nests arrays more than {LENIENT_MAX_NESTING} deep")
            })?;
            let mut values = Vec::with_capacity(n);
            for _ in 0..n {
                values.push(parse_array(cursor, key, depth + 1, checker)?);
            }
            ArrayValue::Array(values)
        }
    })
}

/// Works out ALIGNMENT from `general.alignment`.
fn alignment_from(metadata: &Metadata, checker: &mut Checker) -> Result<u64> {
    let Some(value) = metadata.get("general.alignment") else {
        return Ok(DEFAULT_ALIGNMENT);
    };
    // general.alignment is UINT32 and a non-zero power of two.
    // Another integer type is rejected, not widened; a lenient read widens it with a warning. A value
    // that is not a power of two is always refused: there is no fallback to 32, and data positions
    // cannot be worked out without a valid alignment.
    let is_u32 = matches!(value, TypedValue::U32(_));
    checker.check(&rules::GGUF_ALIGNMENT, is_u32, || {
        format!("general.alignment has type {}, not UINT32", value.type_name())
    })?;
    let alignment = value.as_u64().filter(|a| a.is_power_of_two());
    checker.require(&rules::GGUF_ALIGNMENT, alignment.is_some(), || {
        format!("general.alignment is {value}, not a power of two")
    })?;
    let alignment = alignment.expect("checked just above");

    // Writers use a multiple of 8; readers accept
    // 1, 2 and 4 as well.
    checker.check(&rules::GGUF_ALIGNMENT_OF_8, alignment % 8 == 0, || {
        format!("general.alignment is {alignment}; writers are asked for a multiple of 8")
    })?;
    Ok(alignment)
}

/// A tensor-info entry as read, before its position is checked.
struct RawTensorInfo {
    name: String,
    ne: Vec<u64>,
    code: u32,
    /// Its format and size in bytes; `None` for a type that is not read.
    stored: Option<(DTypeId, u64)>,
    offset: u64,
}

/// Reads `count` tensor-info entries and checks each one on its own.
fn parse_tensor_infos(
    cursor: &mut Cursor<'_>,
    count: u64,
    keep_unknown: bool,
    checker: &mut Checker,
) -> Result<Vec<RawTensorInfo>> {
    let lenient = checker.policy() == ReadPolicy::Lenient;
    let mut seen = HashSet::new();
    let mut infos = Vec::with_capacity(count as usize);
    // The types met that are not read, what is wrong with the first tensor of each, and how many more there are.
    let mut unknown: Vec<(u32, String, usize)> = Vec::new();

    for index in 0..count {
        let name = cursor.string(&format!("the name of tensor #{index}"), checker)?;
        if name.contains('\0') {
            checker
                .check(&rules::GGUF_NO_NUL_IN_NAMES, false, || format!("tensor name {name:?} contains a NUL byte"))?;
        }

        // Names are shorter than 64 bytes (GGML_MAX_NAME).
        // A non-ggml reader may accept longer names, up to
        // 1024 bytes, and warns that ggml will not load the file.
        if name.len() >= GGML_MAX_NAME {
            checker
                .check(&rules::GGUF_NAME_LENGTH, false, || format!("tensor name {name:?} is {} bytes", name.len()))?;
            checker.require(&rules::GGUF_LENIENT_LIMITS, lenient && name.len() <= LENIENT_MAX_NAME, || {
                format!("tensor name {name:?} is {} bytes, over even the lenient limit of 1024", name.len())
            })?;
        }

        // No duplicate tensor names. A lenient read keeps
        // both; looking a tensor up by name then finds the first.
        if !seen.insert(name.clone()) {
            checker
                .check(&rules::GGUF_UNIQUE_NAMES, false, || format!("tensor name {name:?} appears more than once"))?;
        }

        let n_dims = cursor.u32(&format!("the dimension count of {name:?}"), checker)?;
        // At most 4 dimensions (GGML_MAX_DIMS); a lenient read accepts up to 8.
        if n_dims > GGML_MAX_DIMS {
            checker.check(&rules::GGUF_DIMENSIONS, false, || format!("{name:?} has {n_dims} dimensions"))?;
            checker.require(&rules::GGUF_LENIENT_LIMITS, lenient && n_dims <= LENIENT_MAX_DIMS, || {
                format!("{name:?} has {n_dims} dimensions, over even the lenient limit of 8")
            })?;
        }
        // There is no rank-0 tensor in GGUF; a
        // scalar is stored as one dimension of size 1. A file that stores 0 dimensions anyway is read
        // as a scalar by a lenient read.
        if n_dims == 0 {
            checker.check(&rules::GGUF_NO_ZERO_DIMENSIONS, false, || format!("{name:?} has 0 dimensions"))?;
        }

        let mut ne = Vec::with_capacity(n_dims as usize);
        for axis in 0..n_dims {
            ne.push(cursor.u64(&format!("dimension {axis} of {name:?}"), checker)?);
        }
        // Each dimension is non-negative when read as int64,
        // and their product is below INT64_MAX. Both are needed to compute sizes, so they hold under
        // either policy.
        let element_count = ne.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)).filter(|&n| n < i64::MAX as u64);
        checker.require(
            &rules::GGUF_DIMENSIONS,
            ne.iter().all(|&d| d <= i64::MAX as u64) && element_count.is_some(),
            || format!("the dimensions {ne:?} of {name:?} overflow a 64-bit element count"),
        )?;
        let element_count = element_count.expect("checked just above");

        let type_code = cursor.u32(&format!("the type of {name:?}"), checker)?;
        // The type is one ggml has and has not removed. A removed type has no known block size, so this cannot be
        // relaxed. The codes only PrismML's fork of llama.cpp writes (PQ2_0, 142, and the others) are refused too,
        // as llama.cpp refuses them (`tensor_type` has the reason).
        let ggml = match tensor_type(type_code) {
            TensorType::Stored(ggml) | TensorType::IntermediateOnly(ggml) => Some(ggml),
            _ => None,
        };
        let refused = || match tensor_type(type_code) {
            TensorType::Fork(t) => format!(
                "{name:?} uses ggml type {} ({type_code}), which only PrismML's fork of llama.cpp writes; llama.cpp \
                 itself does not read it either",
                t.name
            ),
            TensorType::Removed(removed) => {
                format!("{name:?} uses ggml type {removed} ({type_code}), which ggml has removed")
            }
            _ => format!("{name:?} uses unknown ggml type code {type_code}"),
        };
        let Some(ggml) = ggml else {
            // Nothing can be read of its data, but a header alone can still say that the tensor is there.
            if !(keep_unknown && lenient) {
                return Err(checker.violation(&rules::GGUF_TENSOR_TYPE, refused()));
            }
            match unknown.iter_mut().find(|(code, ..)| *code == type_code) {
                Some((_, _, more)) => *more += 1,
                None => unknown.push((type_code, refused(), 0)),
            }
            let offset = cursor.u64(&format!("the offset of {name:?}"), checker)?;
            infos.push(RawTensorInfo { name, ne, code: type_code, stored: None, offset });
            continue;
        };
        let dtype = ggml.dtype;
        // A block format's geometry; any other format is one element of whole bytes at a time.
        let (block_elements, block_bytes) = match dtype.info().block {
            Some(block) => (u64::from(block.elements), u64::from(block.bytes)),
            None => (1, dtype.bytes_for(1).expect("one element of a format that is not in blocks") as u64),
        };

        // ne[0] is a multiple of the block size, so every row is a whole number of blocks.
        let innermost = ne.first().copied().unwrap_or(1);
        checker.require(&rules::GGUF_WHOLE_BLOCKS, innermost % block_elements == 0, || {
            format!("{name:?} has ne[0] = {innermost}, not a multiple of the {} block size {block_elements}", ggml.name)
        })?;
        let nbytes = (element_count / block_elements).checked_mul(block_bytes);
        checker
            .require(&rules::GGUF_DIMENSIONS, nbytes.is_some(), || format!("the byte size of {name:?} overflows"))?;

        let offset = cursor.u64(&format!("the offset of {name:?}"), checker)?;
        let stored = Some((dtype, nbytes.expect("checked just above")));
        infos.push(RawTensorInfo { name, ne, code: type_code, stored, offset });
    }
    // Said once a type.
    for (_, first, more) in unknown {
        checker.check(&rules::GGUF_TENSOR_TYPE, false, || match more {
            0 => first,
            _ => format!("{first}; so do {more} more"),
        })?;
    }
    Ok(infos)
}

/// Works out where the data section starts and checks where each tensor lies in it.
fn place_tensors(
    bytes: &[u8],
    header_end: u64,
    alignment: u64,
    raw: Vec<RawTensorInfo>,
    checker: &mut Checker,
) -> Result<Vec<TensorInfo>> {
    // A file with no tensors is valid and may end right after
    // the metadata, without padding. Only a file with tensors has a data section to find.
    if raw.is_empty() {
        return Ok(Vec::new());
    }
    let file_len = bytes.len() as u64;
    let data_start = header_end.div_ceil(alignment) * alignment;
    // All tensor data lies inside the file.
    checker.require(&rules::GGUF_DATA_IN_FILE, data_start <= file_len, || {
        format!("the data section would start at byte {data_start}, past the end of the {file_len}-byte file")
    })?;
    // Padding bytes are 0x00.
    let padding = &bytes[header_end as usize..data_start as usize];
    checker.check(&rules::GGUF_ZERO_PADDING, padding.iter().all(|&b| b == 0), || {
        format!("the padding before the data section (bytes {header_end}..{data_start}) is not all zero")
    })?;

    let mut placed = Vec::with_capacity(raw.len());
    let mut expected_offset = 0u64;
    for info in raw {
        let (dtype, nbytes) = info.stored.expect("a tensor of a type that is not read was refused");
        // Each offset is a multiple of ALIGNMENT. The data is
        // still where the offset says, so a lenient read can use it.
        checker.check(&rules::GGUF_OFFSET_ALIGNED, info.offset % alignment == 0, || {
            format!("{:?} is at offset {}, not a multiple of the alignment {alignment}", info.name, info.offset)
        })?;

        // data_start + offset + nbytes <= file size, checked before the bytes are used.
        let end = data_start.checked_add(info.offset).and_then(|start| start.checked_add(nbytes));
        checker.require(&rules::GGUF_DATA_IN_FILE, end.is_some_and(|e| e <= file_len), || {
            format!(
                "{:?} ({nbytes} bytes at offset {}) runs past the end of the {file_len}-byte file",
                info.name, info.offset
            )
        })?;

        // ggml requires tensors back to back in tensor-info order, each padded to ALIGNMENT. Other layouts are readable, so lenient reads accept them.
        let in_order = checker.check(&rules::GGUF_OFFSETS_IN_ORDER, info.offset == expected_offset, || {
            format!("{:?} is at offset {}; ggml expects {expected_offset}", info.name, info.offset)
        })?;
        let padded_end = (info.offset + nbytes).div_ceil(alignment) * alignment;
        if in_order {
            // The padding after each tensor is zero.
            // The last tensor's padding may be missing at the end of the file.
            let pad_start = data_start + info.offset + nbytes;
            let pad_end = (data_start + padded_end).min(file_len);
            let pad = &bytes[pad_start as usize..pad_end as usize];
            checker.check(&rules::GGUF_ZERO_PADDING, pad.iter().all(|&b| b == 0), || {
                format!("the padding after {:?} is not all zero", info.name)
            })?;
        }
        expected_offset = padded_end;

        placed.push(TensorInfo {
            name: info.name,
            ne: info.ne,
            dtype,
            absolute_offset: data_start + info.offset,
            nbytes,
        });
    }
    Ok(placed)
}

/// Warnings for recommended keys that are missing.
fn check_metadata_recommendations(
    metadata: &Metadata,
    mut dtypes: impl Iterator<Item = DTypeId>,
    checker: &mut Checker,
) {
    // general.architecture is present, and general.quantization_version when any tensor is quantised.
    let _ = checker.check(&rules::GGUF_GENERAL_KEYS, metadata.contains_key("general.architecture"), || {
        "general.architecture is missing, so the model type is unknown".into()
    });
    let quantised = dtypes.any(|dtype| dtype.info().kind == DTypeKind::Block);
    let _ = checker.check(
        &rules::GGUF_GENERAL_KEYS,
        !quantised || metadata.contains_key("general.quantization_version"),
        || "the file has quantised tensors but no general.quantization_version".into(),
    );
}

/// Tells the user, once for each format, about a tensor format whose layout is not settled, and about one
/// meant for intermediate values only.
fn surface_dtype_certainty<'a>(infos: impl Iterator<Item = (DTypeId, &'a str)>, checker: &mut Checker) {
    let mut reported = HashSet::new();
    for (dtype, name) in infos {
        if !reported.insert(dtype) {
            continue;
        }
        let Some(ggml) = dtype.ggml_type() else { continue };
        if UNSETTLED_TYPES.contains(&ggml.code) {
            checker.warn(
                None,
                format!(
                    "the layout of ggml type {} is worked out, not stated by ggml or confirmed against it (used by {name:?})",
                    ggml.name
                ),
            );
        }
        if INTERMEDIATE_TYPES.contains(&ggml.code) {
            checker.warn(
                None,
                format!("ggml type {} is meant for intermediate values only, but {name:?} is stored as it", ggml.name),
            );
        }
    }
}

/// Applies the `<name>.orig_shape` convention.
///
/// A converter that had to change a tensor's shape to store it in GGUF (most often a scalar `[]` stored as `[1]`)
/// records the original shape in the key `<name>.orig_shape`, an array of UINT64, outermost first. When the key is
/// present and its element count matches, the reader returns that shape and removes the key from the model
/// metadata. When the counts differ, it keeps the stored shape and warns. This is a convention of this library's
/// ([`rules::GGUF_ORIG_SHAPE`]), not part of the GGUF format.
fn apply_orig_shapes<'a>(
    tensors: impl Iterator<Item = (&'a str, &'a mut Vec<u64>)>,
    metadata: &mut Metadata,
    checker: &mut Checker,
) {
    let mut applied = HashSet::new();
    for (name, stored) in tensors {
        let key = format!("{name}.orig_shape");
        let Some(value) = metadata.get(&key) else { continue };
        let shape = value.as_array().and_then(ArrayValue::to_u64_vec);
        // The product is the file's to choose: one that overflows matches no tensor.
        let count = |shape: &[u64]| shape.iter().try_fold(1u64, |product, &d| product.checked_mul(d));
        match shape {
            Some(shape) if count(&shape) == count(stored) => {
                *stored = shape;
                applied.insert(key);
            }
            _ => {
                let _ = checker.check(&rules::GGUF_ORIG_SHAPE, false, || {
                    format!("{key} is {value}, which does not match the stored shape {stored:?}; keeping that")
                });
            }
        }
    }
    // The keys that were applied leave the metadata, in one pass.
    if !applied.is_empty() {
        metadata.retain(|key, _| !applied.contains(key));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a GGUF file in memory, little-endian, for tests.
    struct Builder {
        kv: Vec<u8>,
        kv_count: u64,
        infos: Vec<u8>,
        tensor_count: u64,
        data: Vec<u8>,
        version: u32,
    }

    impl Builder {
        fn new() -> Self {
            Builder { kv: Vec::new(), kv_count: 0, infos: Vec::new(), tensor_count: 0, data: Vec::new(), version: 3 }
        }
        fn string(out: &mut Vec<u8>, s: &str) {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        }
        fn kv_u32(mut self, key: &str, value: u32) -> Self {
            Self::string(&mut self.kv, key);
            self.kv.extend(4u32.to_le_bytes());
            self.kv.extend(value.to_le_bytes());
            self.kv_count += 1;
            self
        }
        fn kv_raw(mut self, key: &str, type_code: u32, value: &[u8]) -> Self {
            Self::string(&mut self.kv, key);
            self.kv.extend(type_code.to_le_bytes());
            self.kv.extend(value);
            self.kv_count += 1;
            self
        }
        /// Adds an F32 tensor with `ne` (innermost first), placed back to back with 32-byte padding.
        fn f32_tensor(mut self, name: &str, ne: &[u64]) -> Self {
            let offset = self.data.len() as u64;
            Self::string(&mut self.infos, name);
            self.infos.extend((ne.len() as u32).to_le_bytes());
            for d in ne {
                self.infos.extend(d.to_le_bytes());
            }
            self.infos.extend(0u32.to_le_bytes());
            self.infos.extend(offset.to_le_bytes());
            let n: u64 = ne.iter().product();
            for i in 0..n {
                self.data.extend((i as f32).to_le_bytes());
            }
            while !self.data.len().is_multiple_of(32) {
                self.data.push(0);
            }
            self.tensor_count += 1;
            self
        }
        fn build(self) -> Vec<u8> {
            let mut out = b"GGUF".to_vec();
            out.extend(self.version.to_le_bytes());
            out.extend(self.tensor_count.to_le_bytes());
            out.extend(self.kv_count.to_le_bytes());
            out.extend(self.kv);
            out.extend(self.infos);
            if self.tensor_count > 0 {
                while !out.len().is_multiple_of(32) {
                    out.push(0);
                }
                out.extend(self.data);
            }
            out
        }
    }

    fn read(bytes: Vec<u8>, policy: ReadPolicy) -> Result<CanonicalFile> {
        let backend = tensmem::backend::cpu::CpuBackend::new();
        let mut buffer = tensmem::MemoryBackend::allocate(&backend, bytes.len()).unwrap();
        buffer.host_range_mut(0, bytes.len()).unwrap().copy_from_slice(&bytes);
        read_buffer(Arc::new(buffer), Path::new("test.gguf"), &ReadOptions { policy, ..ReadOptions::default() })
    }

    /// A part of a split set: `split.no`, `split.count`, `split.tensors.count`, and the named F32 tensors.
    fn part(no: u16, count: u16, total: i32, tensors: &[&str]) -> Vec<u8> {
        let mut b = Builder::new()
            .kv_raw("split.no", 2, &no.to_le_bytes())
            .kv_raw("split.count", 2, &count.to_le_bytes())
            .kv_raw("split.tensors.count", 5, &total.to_le_bytes());
        if no == 0 {
            b = b.kv_u32("x.n", 7);
        }
        for name in tensors {
            b = b.f32_tensor(name, &[2]);
        }
        b.build()
    }

    fn split_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tensformats-split-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn join(path: &Path, parts: &[PathBuf]) -> Result<CanonicalFile> {
        let options = ReadOptions::default();
        join_parts(read_file(path, &options)?, path, parts, &options)
    }

    fn detail(error: crate::Error) -> String {
        match error {
            crate::Error::Malformed { detail, .. } => detail,
            other => panic!("expected a malformed set, got {other}"),
        }
    }

    #[test]
    fn a_split_model_is_joined_from_its_named_parts_or_a_given_list() {
        let dir = split_dir("named");
        let names: Vec<PathBuf> = (1..=3).map(|i| dir.join(format!("m-Q8_0-{i:05}-of-00003.gguf"))).collect();
        std::fs::write(&names[0], part(0, 3, 4, &["a", "b"])).unwrap();
        std::fs::write(&names[1], part(1, 3, 4, &["c"])).unwrap();
        std::fs::write(&names[2], part(2, 3, 4, &["d"])).unwrap();
        let file = join(&names[0], &[]).unwrap();
        let tensors: Vec<&str> = file.tensors.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(tensors, ["a", "b", "c", "d"]);
        assert_eq!(file.metadata.get("x.n"), Some(&TypedValue::U32(7)), "the first part's metadata");
        let d: Vec<u8> = file.tensor("d").unwrap().data.bytes().unwrap().to_vec();
        assert_eq!(d, [0f32.to_le_bytes(), 1f32.to_le_bytes()].concat(), "each tensor's data from its own file");

        let first = read_file(&names[0], &ReadOptions::default()).unwrap();
        let (_, counts) = join_parts_counted(first, &names[0], &[], &ReadOptions::default()).unwrap();
        assert_eq!(counts, [2, 1, 1], "the tensors of each part");

        // Ollama's blobs: no part names, the list given in order.
        let blobs: Vec<PathBuf> = (0..3).map(|i| dir.join(format!("sha256-{i:064}"))).collect();
        for (name, blob) in names.iter().zip(&blobs) {
            std::fs::copy(name, blob).unwrap();
        }
        assert_eq!(join(&blobs[0], &blobs).unwrap().tensors.len(), 4);
        // A model of one file is as it was.
        let single = dir.join("one.gguf");
        std::fs::write(&single, Builder::new().f32_tensor("w", &[2]).build()).unwrap();
        assert_eq!(join(&single, &[]).unwrap().tensors.len(), 1);
    }

    #[test]
    fn parts_that_do_not_make_one_model_are_refused() {
        let dir = split_dir("bad");
        let at = |i: usize| dir.join(format!("m-{i:05}-of-00002.gguf"));
        std::fs::write(at(1), part(0, 2, 2, &["a"])).unwrap();
        assert!(detail(join(&at(1), &[]).unwrap_err()).contains("part 2 of 2"), "a part missing");
        std::fs::write(at(2), part(0, 2, 2, &["b"])).unwrap();
        assert!(detail(join(&at(1), &[]).unwrap_err()).contains("not part 2"), "a part out of order");
        std::fs::write(at(2), part(1, 2, 2, &["a"])).unwrap();
        assert!(detail(join(&at(1), &[]).unwrap_err()).contains("in more than one part"));
        std::fs::write(at(2), part(1, 2, 2, &["b", "c"])).unwrap();
        assert!(detail(join(&at(1), &[]).unwrap_err()).contains("hold 3 tensors"));
        std::fs::write(at(2), part(1, 2, 2, &["b"])).unwrap();
        assert!(detail(join(&at(2), &[]).unwrap_err()).contains("opened by its first part"));
        assert!(detail(join(&at(1), &[at(1)]).unwrap_err()).contains("1 files were given for a model in 2 parts"));
        let blob = dir.join("sha256-blob");
        std::fs::copy(at(1), &blob).unwrap();
        assert!(detail(join(&blob, &[]).unwrap_err()).contains("cannot be found by name"));
        let single = dir.join("one.gguf");
        std::fs::write(&single, Builder::new().f32_tensor("w", &[2]).build()).unwrap();
        assert!(detail(join(&single, &[single.clone(), at(2)]).unwrap_err()).contains("not split"));
        assert_eq!(join(&at(1), &[]).unwrap().tensors.len(), 2);
    }

    fn rule_of(error: crate::Error) -> &'static str {
        match error {
            crate::Error::RuleViolation { rule, .. } => rule.id,
            other => panic!("expected a rule violation, got {other}"),
        }
    }

    #[test]
    fn reads_shapes_reversed_and_data_in_place() {
        let file = read(Builder::new().kv_u32("x.n", 7).f32_tensor("w", &[3, 2]).build(), ReadPolicy::Strict).unwrap();
        let w = file.tensor("w").unwrap();
        assert_eq!(w.shape, vec![2, 3], "ne [3, 2] is canonical shape [2, 3]");
        assert_eq!(w.dtype, DTypeId::Float32);
        let values: Vec<f32> =
            w.data.bytes().unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(values, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(file.metadata.get("x.n"), Some(&TypedValue::U32(7)));
        // No general.architecture: a warning.
        assert!(file.provenance.warnings.iter().any(|w| w.rule == Some(rules::GGUF_GENERAL_KEYS.id)));
    }

    #[test]
    fn bad_magic_and_versions_are_refused() {
        let mut bytes = Builder::new().build();
        bytes[0] = b'X';
        assert_eq!(rule_of(read(bytes, ReadPolicy::Lenient).unwrap_err()), rules::GGUF_MAGIC.id);
        let mut v1 = Builder::new();
        v1.version = 1;
        assert_eq!(rule_of(read(v1.build(), ReadPolicy::Lenient).unwrap_err()), rules::GGUF_VERSION.id);
        let mut v4 = Builder::new();
        v4.version = 4;
        assert_eq!(rule_of(read(v4.build(), ReadPolicy::Lenient).unwrap_err()), rules::GGUF_VERSION.id);
    }

    #[test]
    fn huge_counts_are_refused_before_allocating() {
        let mut bytes = Builder::new().build();
        bytes[16..24].copy_from_slice(&u64::MAX.to_le_bytes()); // kv_count
        assert_eq!(rule_of(read(bytes, ReadPolicy::Lenient).unwrap_err()), rules::GGUF_LENGTH_FITS.id);
    }

    #[test]
    fn bool_and_duplicate_rules_depend_on_policy() {
        let bytes = Builder::new().kv_raw("b", 7, &[2]).kv_u32("k", 1).kv_u32("k", 2).build();
        assert_eq!(rule_of(read(bytes.clone(), ReadPolicy::Strict).unwrap_err()), rules::GGUF_BOOL.id);
        let file = read(bytes, ReadPolicy::Lenient).unwrap();
        assert_eq!(file.metadata.get("b"), Some(&TypedValue::Bool(true)));
        assert_eq!(file.metadata.get("k"), Some(&TypedValue::U32(1)), "the first value is kept");
    }

    /// A NUL byte in a key or a tensor name is refused (llama.cpp's reader refuses the file); a lenient read keeps it.
    #[test]
    fn a_nul_byte_in_a_key_or_a_tensor_name_is_refused() {
        for bytes in
            [Builder::new().kv_u32("a\0b", 1).build(), Builder::new().kv_u32("k", 1).f32_tensor("w\0x", &[8]).build()]
        {
            assert_eq!(rule_of(read(bytes.clone(), ReadPolicy::Strict).unwrap_err()), rules::GGUF_NO_NUL_IN_NAMES.id);
            assert!(read(bytes, ReadPolicy::Lenient).is_ok());
        }
        // A string value may hold one.
        let mut value = 3u64.to_le_bytes().to_vec();
        value.extend(b"a\0b");
        assert!(read(Builder::new().kv_raw("s", 8, &value).build(), ReadPolicy::Strict).is_ok());
    }

    #[test]
    fn alignment_must_be_a_u32_power_of_two() {
        let not_power = Builder::new().kv_u32("general.alignment", 24).f32_tensor("w", &[8]).build();
        assert_eq!(rule_of(read(not_power, ReadPolicy::Lenient).unwrap_err()), rules::GGUF_ALIGNMENT.id);
        let wrong_type = Builder::new().kv_raw("general.alignment", 10, &32u64.to_le_bytes()).build();
        assert_eq!(rule_of(read(wrong_type.clone(), ReadPolicy::Strict).unwrap_err()), rules::GGUF_ALIGNMENT.id);
        assert!(read(wrong_type, ReadPolicy::Lenient).is_ok());
    }

    #[test]
    fn tensors_past_the_end_are_refused_under_any_policy() {
        let mut bytes = Builder::new().f32_tensor("w", &[8]).build();
        bytes.truncate(bytes.len() - 4);
        assert_eq!(rule_of(read(bytes, ReadPolicy::Lenient).unwrap_err()), rules::GGUF_DATA_IN_FILE.id);
    }

    #[test]
    fn removed_and_unknown_types_are_refused() {
        let mut bytes = Builder::new().f32_tensor("w", &[32]).build();
        // The type field sits after the magic(4) version(4) counts(16) name(8+1) n_dims(4) ne(8).
        let type_at = 4 + 4 + 16 + 9 + 4 + 8;
        bytes[type_at..type_at + 4].copy_from_slice(&4u32.to_le_bytes()); // Q4_2, removed
        assert_eq!(rule_of(read(bytes.clone(), ReadPolicy::Lenient).unwrap_err()), rules::GGUF_TENSOR_TYPE.id);
        bytes[type_at..type_at + 4].copy_from_slice(&99u32.to_le_bytes());
        assert_eq!(rule_of(read(bytes.clone(), ReadPolicy::Lenient).unwrap_err()), rules::GGUF_TENSOR_TYPE.id);
        // PQ2_0, the PrismML fork's own code: refused, with the reason.
        bytes[type_at..type_at + 4].copy_from_slice(&142u32.to_le_bytes());
        let error = read(bytes, ReadPolicy::Lenient).unwrap_err();
        assert!(error.to_string().contains("PrismML"), "{error}");
        assert_eq!(rule_of(error), rules::GGUF_TENSOR_TYPE.id);
    }

    #[test]
    fn zero_tensor_files_need_no_padding() {
        let file = read(Builder::new().kv_u32("a", 1).build(), ReadPolicy::Strict).unwrap();
        assert!(file.tensors.is_empty());
    }
}
