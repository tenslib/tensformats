//! # The canonical model (the hub)
//!
//! Every file reader here turns its format into the same in-memory description: a
//! [`CanonicalFile`] holding [`CanonicalTensor`]s and typed metadata. Everything after reading (name
//! mapping, dequantisation, building a model) works on this one description, so it never needs to
//! know which file format the weights came from.
//!
//! ```text
//!   model.gguf --------- gguf --------+
//!                                     +--> CanonicalFile --> weights, model, ...
//!   model.safetensors -- safetensors -+
//! ```
//!
//! What it promises, which every reader must keep:
//!
//! - **Names** are kept exactly as the file stores them. Renaming (HF names to GGUF names) is a
//!   separate step, never done while reading.
//! - **Shapes** are row-major, outermost dimension first, as in numpy and PyTorch. GGUF stores dimensions
//!   innermost first (its `ne` array), so its reader reverses them. `[]` is a scalar, and 0 is a valid size.
//! - **Data** is little-endian and C-contiguous, with no padding. For sub-byte types it is one bit
//!   stream; for block types (GGUF's block formats) it is whole blocks running along the innermost axis.
//! - **dtype** is one of tensmath's number formats ([`DTypeId`]), whatever the file calls it.
//!
//! ## Where the bytes are
//!
//! A [`CanonicalTensor`] does not copy its data. It points into a [`tensmem::Buffer`], usually the
//! whole model file mapped into memory, by offset and length. Reading a multi-gigabyte model therefore
//! costs only the time to parse its header.

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use tensmem::Buffer;

use crate::error::{Error, Result};
use tensmath::DTypeId;

/// A typed metadata value.
///
/// Formats differ in what they can store: GGUF has typed integers, floats, strings and arrays;
/// safetensors only strings. Each reader produces the variant matching what the file actually says,
/// without converting, so nothing is lost before the model code decides how to interpret it.
#[derive(Debug, Clone, PartialEq)]
pub enum TypedValue {
    /// `bool`.
    Bool(bool),
    /// `uint8`.
    U8(u8),
    /// `int8`.
    I8(i8),
    /// `uint16`.
    U16(u16),
    /// `int16`.
    I16(i16),
    /// `uint32`.
    U32(u32),
    /// `int32`.
    I32(i32),
    /// `uint64`.
    U64(u64),
    /// `int64`.
    I64(i64),
    /// `float32`.
    F32(f32),
    /// `float64`.
    F64(f64),
    /// `string`, UTF-8.
    String(String),
    /// `bytes`.
    Bytes(Vec<u8>),
    /// `array<T>`: a list whose elements share one type.
    Array(ArrayValue),
    /// `map`: a JSON-like object, in file order.
    Map(Vec<(String, TypedValue)>),
    /// `null`.
    Null,
}

/// The elements of an array value, stored by element type.
///
/// Arrays in model files can be long (a vocabulary is often 150,000 strings, with a score for each),
/// so each element type gets its own `Vec` rather than a `Vec<TypedValue>`, which would be several
/// times larger.
#[derive(Debug, Clone, PartialEq)]
pub enum ArrayValue {
    /// Array of `bool`.
    Bool(Vec<bool>),
    /// Array of `uint8`.
    U8(Vec<u8>),
    /// Array of `int8`.
    I8(Vec<i8>),
    /// Array of `uint16`.
    U16(Vec<u16>),
    /// Array of `int16`.
    I16(Vec<i16>),
    /// Array of `uint32`.
    U32(Vec<u32>),
    /// Array of `int32`.
    I32(Vec<i32>),
    /// Array of `uint64`.
    U64(Vec<u64>),
    /// Array of `int64`.
    I64(Vec<i64>),
    /// Array of `float32`.
    F32(Vec<f32>),
    /// Array of `float64`.
    F64(Vec<f64>),
    /// Array of strings.
    String(Vec<String>),
    /// Array of arrays. GGUF forbids this; it appears only when a lenient read accepts it.
    Array(Vec<ArrayValue>),
}

impl ArrayValue {
    /// The number of elements.
    pub fn len(&self) -> usize {
        match self {
            ArrayValue::Bool(v) => v.len(),
            ArrayValue::U8(v) => v.len(),
            ArrayValue::I8(v) => v.len(),
            ArrayValue::U16(v) => v.len(),
            ArrayValue::I16(v) => v.len(),
            ArrayValue::U32(v) => v.len(),
            ArrayValue::I32(v) => v.len(),
            ArrayValue::U64(v) => v.len(),
            ArrayValue::I64(v) => v.len(),
            ArrayValue::F32(v) => v.len(),
            ArrayValue::F64(v) => v.len(),
            ArrayValue::String(v) => v.len(),
            ArrayValue::Array(v) => v.len(),
        }
    }

    /// True if there are no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The name of the element type, for messages: `"uint32"`, `"string"`, ...
    pub fn element_type_name(&self) -> &'static str {
        match self {
            ArrayValue::Bool(_) => "bool",
            ArrayValue::U8(_) => "uint8",
            ArrayValue::I8(_) => "int8",
            ArrayValue::U16(_) => "uint16",
            ArrayValue::I16(_) => "int16",
            ArrayValue::U32(_) => "uint32",
            ArrayValue::I32(_) => "int32",
            ArrayValue::U64(_) => "uint64",
            ArrayValue::I64(_) => "int64",
            ArrayValue::F32(_) => "float32",
            ArrayValue::F64(_) => "float64",
            ArrayValue::String(_) => "string",
            ArrayValue::Array(_) => "array",
        }
    }

    /// The elements as unsigned integers, if they are integers of any width and none is negative.
    ///
    /// Any integer type is accepted and widened, because writers are not consistent about the widths of the keys
    /// they write.
    pub fn to_u64_vec(&self) -> Option<Vec<u64>> {
        fn widen<T: Copy + TryInto<u64>>(values: &[T]) -> Option<Vec<u64>> {
            values.iter().map(|&v| v.try_into().ok()).collect()
        }
        match self {
            ArrayValue::U8(v) => widen(v),
            ArrayValue::I8(v) => widen(v),
            ArrayValue::U16(v) => widen(v),
            ArrayValue::I16(v) => widen(v),
            ArrayValue::U32(v) => widen(v),
            ArrayValue::I32(v) => widen(v),
            ArrayValue::U64(v) => Some(v.clone()),
            ArrayValue::I64(v) => widen(v),
            _ => None,
        }
    }
}

impl TypedValue {
    /// The name of the value's type, for messages.
    pub fn type_name(&self) -> String {
        match self {
            TypedValue::Bool(_) => "bool".into(),
            TypedValue::U8(_) => "uint8".into(),
            TypedValue::I8(_) => "int8".into(),
            TypedValue::U16(_) => "uint16".into(),
            TypedValue::I16(_) => "int16".into(),
            TypedValue::U32(_) => "uint32".into(),
            TypedValue::I32(_) => "int32".into(),
            TypedValue::U64(_) => "uint64".into(),
            TypedValue::I64(_) => "int64".into(),
            TypedValue::F32(_) => "float32".into(),
            TypedValue::F64(_) => "float64".into(),
            TypedValue::String(_) => "string".into(),
            TypedValue::Bytes(_) => "bytes".into(),
            TypedValue::Array(a) => format!("array<{}>", a.element_type_name()),
            TypedValue::Map(_) => "map".into(),
            TypedValue::Null => "null".into(),
        }
    }

    /// The value as an unsigned integer, if it is an integer of any width and not negative.
    ///
    /// Any integer type is accepted and widened, because writers are not consistent about widths.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            TypedValue::U8(v) => Some(v.into()),
            TypedValue::U16(v) => Some(v.into()),
            TypedValue::U32(v) => Some(v.into()),
            TypedValue::U64(v) => Some(v),
            TypedValue::I8(v) => v.try_into().ok(),
            TypedValue::I16(v) => v.try_into().ok(),
            TypedValue::I32(v) => v.try_into().ok(),
            TypedValue::I64(v) => v.try_into().ok(),
            _ => None,
        }
    }

    /// The value as a signed integer, if it is an integer of any width that fits `i64`.
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            TypedValue::U8(v) => Some(v.into()),
            TypedValue::U16(v) => Some(v.into()),
            TypedValue::U32(v) => Some(v.into()),
            TypedValue::U64(v) => v.try_into().ok(),
            TypedValue::I8(v) => Some(v.into()),
            TypedValue::I16(v) => Some(v.into()),
            TypedValue::I32(v) => Some(v.into()),
            TypedValue::I64(v) => Some(v),
            _ => None,
        }
    }

    /// The value as a float, if it is a float of either width. Integers are not converted: a
    /// hyperparameter stored as an integer where a float is expected is worth noticing.
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            TypedValue::F32(v) => Some(v.into()),
            TypedValue::F64(v) => Some(v),
            _ => None,
        }
    }

    /// The value as a string slice, if it is a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            TypedValue::String(s) => Some(s),
            _ => None,
        }
    }

    /// The value as a bool, if it is one.
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            TypedValue::Bool(b) => Some(b),
            _ => None,
        }
    }

    /// The value as an array, if it is one.
    pub fn as_array(&self) -> Option<&ArrayValue> {
        match self {
            TypedValue::Array(a) => Some(a),
            _ => None,
        }
    }
}

impl fmt::Display for TypedValue {
    /// A short, one-line rendering for listings of a file's metadata. Long arrays and strings are
    /// abbreviated, because a vocabulary printed in full would fill the terminal.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TypedValue::Bool(v) => write!(f, "{v}"),
            TypedValue::U8(v) => write!(f, "{v}"),
            TypedValue::I8(v) => write!(f, "{v}"),
            TypedValue::U16(v) => write!(f, "{v}"),
            TypedValue::I16(v) => write!(f, "{v}"),
            TypedValue::U32(v) => write!(f, "{v}"),
            TypedValue::I32(v) => write!(f, "{v}"),
            TypedValue::U64(v) => write!(f, "{v}"),
            TypedValue::I64(v) => write!(f, "{v}"),
            TypedValue::F32(v) => write!(f, "{v}"),
            TypedValue::F64(v) => write!(f, "{v}"),
            TypedValue::String(s) => {
                const MAX: usize = 80;
                if s.chars().count() > MAX {
                    let head: String = s.chars().take(MAX).collect();
                    write!(f, "{head:?}… ({} bytes)", s.len())
                } else {
                    write!(f, "{s:?}")
                }
            }
            TypedValue::Bytes(b) => write!(f, "<{} bytes>", b.len()),
            TypedValue::Array(a) => write!(f, "[{} × {}]", a.len(), a.element_type_name()),
            TypedValue::Map(m) => write!(f, "{{{} entries}}", m.len()),
            TypedValue::Null => f.write_str("null"),
        }
    }
}

/// An ordered map of metadata keys to values.
///
/// The order is the file's order, kept so that listings match what tools for that format show.
/// Keys are unique; readers enforce that before inserting.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Metadata {
    entries: Vec<(String, TypedValue)>,
    /// Where each key is in `entries`, so that a file with very many keys is read in time linear in their number.
    index: HashMap<String, usize>,
}

impl Metadata {
    /// An empty map.
    pub fn new() -> Self {
        Metadata::default()
    }

    /// Adds a key at the end, or replaces its value where it already is. Returns the old value.
    pub fn insert(&mut self, key: String, value: TypedValue) -> Option<TypedValue> {
        match self.index.get(&key) {
            Some(&at) => Some(std::mem::replace(&mut self.entries[at].1, value)),
            None => {
                self.index.insert(key.clone(), self.entries.len());
                self.entries.push((key, value));
                None
            }
        }
    }

    /// The value for `key`.
    pub fn get(&self, key: &str) -> Option<&TypedValue> {
        self.index.get(key).map(|&at| &self.entries[at].1)
    }

    /// True if `key` is present.
    pub fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    /// Removes `key` and returns its value.
    pub fn remove(&mut self, key: &str) -> Option<TypedValue> {
        let at = self.index.remove(key)?;
        let (_, value) = self.entries.remove(at);
        for (later, _) in &self.entries[at..] {
            if let Some(place) = self.index.get_mut(later) {
                *place -= 1;
            }
        }
        Some(value)
    }

    /// Keeps the entries for which `keep` says so, in their order: one pass, however many are removed.
    pub fn retain(&mut self, mut keep: impl FnMut(&str, &TypedValue) -> bool) {
        self.entries.retain(|(key, value)| keep(key, value));
        self.index = self.entries.iter().enumerate().map(|(at, (key, _))| (key.clone(), at)).collect();
    }

    /// The entries, in order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &TypedValue)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// The number of entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if there are no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Where a tensor's bytes are: a byte range of a buffer, usually a mapped model file.
#[derive(Debug, Clone)]
pub struct TensorData {
    buffer: Arc<Buffer>,
    offset: usize,
    len: usize,
}

impl TensorData {
    /// Describes `len` bytes of `buffer` starting at `offset`.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] with `OutOfBounds` if the range does not lie inside the buffer. Readers check
    /// this themselves first, so this is a second line of defence.
    pub fn new(buffer: Arc<Buffer>, offset: usize, len: usize) -> Result<Self> {
        buffer.check_range(offset, len)?;
        Ok(TensorData { buffer, offset, len })
    }

    /// A copy of `bytes` in a new CPU buffer, for a tensor a reader makes (a rearranged one, a part of another).
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the buffer cannot be allocated.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let backend = tensmem::backend::cpu::CpuBackend::new();
        let mut buffer = tensmem::MemoryBackend::allocate(&backend, bytes.len())?;
        buffer.host_range_mut(0, bytes.len())?.copy_from_slice(bytes);
        Self::new(Arc::new(buffer), 0, bytes.len())
    }

    /// The bytes, if the buffer is in CPU memory (always true straight after reading a file).
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the buffer is not in CPU memory.
    pub fn bytes(&self) -> Result<&[u8]> {
        Ok(self.buffer.host_range(self.offset, self.len)?)
    }

    /// Whether `other` is the same bytes: the same range of the same buffer.
    pub fn same_bytes(&self, other: &TensorData) -> bool {
        Arc::ptr_eq(&self.buffer, &other.buffer) && self.offset == other.offset && self.len == other.len
    }

    /// Tells the operating system how these bytes will be read when they lie in a mapped file
    /// (`tensmem::mmap`); nothing happens otherwise. Only speed and memory use change.
    pub fn advise(&self, hint: tensmem::mmap::AccessHint) {
        self.buffer.advise(self.offset, self.len, hint);
    }

    /// The buffer the bytes are in.
    pub fn buffer(&self) -> &Arc<Buffer> {
        &self.buffer
    }

    /// The offset of the first byte within the buffer.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// The number of bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True if there are no bytes (a tensor with a 0 in its shape).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// One tensor as read from a file.
#[derive(Debug, Clone)]
pub struct CanonicalTensor {
    /// The name exactly as stored in the file.
    pub name: String,
    /// The canonical dtype.
    pub dtype: DTypeId,
    /// The shape, outermost dimension first. `[]` is a scalar.
    pub shape: Vec<u64>,
    /// Where the bytes are.
    pub data: TensorData,
    /// Extras some formats carry per tensor. None of the readers in this crate fill it yet.
    pub attrs: Metadata,
}

impl CanonicalTensor {
    /// The number of elements: the product of the shape, 1 for a scalar.
    ///
    /// Readers have already checked that this fits, so it cannot overflow here.
    pub fn element_count(&self) -> u64 {
        self.shape.iter().product()
    }
}

/// A warning collected while reading: something a reader should tell the user about, but which does not stop the
/// file from being used.
#[derive(Debug, Clone, PartialEq)]
pub struct Warning {
    /// The name of the rule it concerns, if there is one ([`Rule::id`](crate::rules::Rule::id)), for example
    /// `"safetensors-header-aligned"`.
    pub rule: Option<&'static str>,
    /// What was found, in words a user can act on.
    pub message: String,
}

impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.rule {
            Some(rule) => write!(f, "{rule}: {}", self.message),
            None => f.write_str(&self.message),
        }
    }
}

/// Where a [`CanonicalFile`] came from.
#[derive(Debug, Clone)]
pub struct Provenance {
    /// The format's name, for example `"gguf"` or `"safetensors"`.
    pub format_id: &'static str,
    /// The format version found in the file, when the format has one (GGUF does; safetensors does
    /// not).
    pub version: Option<u32>,
    /// The file that was read.
    pub source_path: PathBuf,
    /// Everything the reader thought the user should know.
    pub warnings: Vec<Warning>,
}

/// The contents of one model file.
#[derive(Debug, Clone)]
pub struct CanonicalFile {
    /// The tensors, in file order.
    pub tensors: Vec<CanonicalTensor>,
    /// The file's metadata, in file order.
    pub metadata: Metadata,
    /// Where it came from, and the warnings found while reading it.
    pub provenance: Provenance,
}

impl CanonicalFile {
    /// The tensor called `name`.
    pub fn tensor(&self, name: &str) -> Option<&CanonicalTensor> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// The tensor called `name`, or an error naming the file.
    ///
    /// # Errors
    ///
    /// [`Error::MissingTensor`] if there is no such tensor.
    pub fn require_tensor(&self, name: &str) -> Result<&CanonicalTensor> {
        self.tensor(name)
            .ok_or_else(|| Error::MissingTensor { path: self.provenance.source_path.clone(), name: name.to_string() })
    }
}
