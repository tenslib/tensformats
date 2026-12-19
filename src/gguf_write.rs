//! # GGUF writer
//!
//! Writes a GGUF file (version 3, little-endian) from metadata and a list of tensors. The layout is planned in
//! full before any tensor's bytes exist ([`Layout`]), so that a program that makes the tensors (a converter that
//! quantises them) can hand each one over as soon as it is ready, in any order and from any thread
//! ([`GgufWriter::write_tensor`]), without holding the others in memory.
//!
//! ```text
//!   Layout::new(metadata, tensors)      header bytes, each tensor's offset, the file's size
//!        |
//!        v
//!   GgufWriter::create(path, layout)    <path>.partial made at its full size (zeros), the header written
//!        |
//!        v
//!   write_tensor(i, bytes) ...          each tensor at its offset, any order, any thread
//!        |
//!        v
//!   finish()                            every tensor written? then synced and renamed to <path>
//! ```
//!
//! The file is laid out as GGUF's own writers lay it out:
//!
//! ```text
//!   "GGUF"  u32 version 3  u64 tensor count  u64 key count
//!   the keys and values, in the metadata's order
//!   the tensor-info entries, in the tensors' order: name, u32 dimension count, u64 dimensions (innermost
//!     first), u32 type code, u64 offset in the data section
//!   zeros up to the alignment (counted from the start of the file)
//!   the data section: each tensor's bytes, then zeros up to the alignment, the last tensor included
//! ```
//!
//! What a GGUF reader would refuse is refused here too, before anything is written: a tensor name of 64 bytes or
//! more, more than four dimensions, a row that is not a whole number of its format's blocks, a format GGUF does not
//! store, two tensors of one name, `general.alignment` that is not a `u32` power of two of at least 8, and metadata
//! values GGUF cannot hold (bytes, maps, nulls, arrays of arrays).
//!
//! ## Not done here
//!
//! - Choosing names, metadata keys or number formats: the caller's (a converter's) work.
//! - Splitting a model over several files (`split.*` keys): one file at a time.
//! - Big-endian files.

use std::collections::HashSet;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use tensmath::DTypeId;

use crate::canonical::{ArrayValue, CanonicalFile, Metadata, TypedValue};
use crate::error::{Error, Result};
use crate::gguf::{DEFAULT_ALIGNMENT, MAGIC};

/// The GGUF version written.
const VERSION: u32 = 3;

/// The longest tensor name GGUF takes, in bytes (its readers keep a name with a terminating zero in 64 bytes).
const MAX_NAME: usize = 63;

/// The most dimensions a GGUF tensor has.
const MAX_DIMS: usize = 4;

/// One tensor to be written: its name, number format and shape.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorEntry {
    /// The name as the file will hold it (`blk.0.attn_q.weight`).
    pub name: String,
    /// The number format the bytes are in.
    pub dtype: DTypeId,
    /// The shape, outermost dimension first, as in [`CanonicalTensor`](crate::canonical::CanonicalTensor). `[]` is
    /// a scalar, written as one dimension of 1.
    pub shape: Vec<u64>,
}

/// A GGUF file planned in full: its header bytes, each tensor's place and size, and the file's size.
#[derive(Debug, Clone)]
pub struct Layout {
    header: Vec<u8>,
    alignment: u64,
    data_start: u64,
    /// Each tensor's offset from the start of the data section, and its size in bytes (without padding).
    places: Vec<(u64, u64)>,
    file_size: u64,
}

impl Layout {
    /// Plans a file holding `metadata` (in its order) and `tensors` (in theirs).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for anything GGUF cannot hold, listed in the module's documentation, naming the key or
    /// tensor.
    pub fn new(metadata: &Metadata, tensors: &[TensorEntry]) -> Result<Layout> {
        let refuse = |detail: String| Error::Unsupported { path: PathBuf::new(), detail };
        let alignment = match metadata.get("general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some(TypedValue::U32(a)) if a.is_power_of_two() && *a >= 8 => u64::from(*a),
            Some(other) => {
                return Err(refuse(format!(
                    "general.alignment {other} (a GGUF writer gives a u32 power of two of at least 8)"
                )));
            }
        };
        let mut header = Vec::new();
        header.extend_from_slice(MAGIC);
        header.extend(VERSION.to_le_bytes());
        header.extend((tensors.len() as u64).to_le_bytes());
        header.extend((metadata.len() as u64).to_le_bytes());
        for (key, value) in metadata.iter() {
            put_string(&mut header, key);
            put_value(&mut header, key, value)?;
        }
        let mut names = HashSet::with_capacity(tensors.len());
        let mut places = Vec::with_capacity(tensors.len());
        let mut offset = 0u64;
        for t in tensors {
            if !names.insert(t.name.as_str()) {
                return Err(refuse(format!("two tensors named {:?}", t.name)));
            }
            if t.name.len() > MAX_NAME {
                return Err(refuse(format!("the tensor name {:?} is over {MAX_NAME} bytes", t.name)));
            }
            if t.shape.len() > MAX_DIMS {
                return Err(refuse(format!("{}: {} dimensions (GGUF holds up to {MAX_DIMS})", t.name, t.shape.len())));
            }
            let ggml = t
                .dtype
                .ggml_type()
                .filter(|g| g.upstream)
                .ok_or_else(|| refuse(format!("{}: GGUF does not store {}", t.name, t.dtype.name())))?;
            // GGUF's dimensions run innermost first; a scalar is one dimension of 1.
            let ne: Vec<u64> = if t.shape.is_empty() { vec![1] } else { t.shape.iter().rev().copied().collect() };
            let row = usize::try_from(ne[0]).ok().and_then(|n| t.dtype.bytes_for(n)).ok_or_else(|| {
                refuse(format!("{}: a row of {} values is not a whole number of {}'s blocks", t.name, ne[0], ggml.name))
            })?;
            let size = ne[1..]
                .iter()
                .try_fold(row as u64, |s, &d| s.checked_mul(d))
                .ok_or_else(|| refuse(format!("{}: its size overflows", t.name)))?;
            put_string(&mut header, &t.name);
            header.extend((ne.len() as u32).to_le_bytes());
            for d in &ne {
                header.extend(d.to_le_bytes());
            }
            header.extend(ggml.code.to_le_bytes());
            header.extend(offset.to_le_bytes());
            places.push((offset, size));
            offset = size
                .checked_next_multiple_of(alignment)
                .and_then(|padded| offset.checked_add(padded))
                .ok_or_else(|| refuse(format!("{}: the file's size overflows", t.name)))?;
        }
        // UPSTREAM llama.cpp a9d9b7e28652 ggml/src/gguf.cpp gguf_write_to_buf, gguf-py/gguf/gguf_writer.py
        // write_tensors_to_file: the data section starts at the next multiple of the alignment from the start of the
        // file, and each tensor, the last one too, is followed by zeros up to the next multiple. A file without
        // tensors ends after its header in both.
        let data_start =
            if tensors.is_empty() { header.len() as u64 } else { (header.len() as u64).next_multiple_of(alignment) };
        Ok(Layout { header, alignment, data_start, places, file_size: data_start + offset })
    }

    /// The file's size in bytes.
    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    /// The alignment of the data section and of each tensor in it, in bytes.
    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Where the data section starts, in bytes from the start of the file.
    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    /// The number of tensors.
    pub fn tensor_count(&self) -> usize {
        self.places.len()
    }

    /// Tensor `index`'s size in bytes, without padding: what [`GgufWriter::write_tensor`] takes for it.
    ///
    /// # Panics
    ///
    /// If `index` is not below [`Layout::tensor_count`].
    pub fn tensor_bytes(&self, index: usize) -> u64 {
        self.places[index].1
    }

    /// Tensor `index`'s offset in bytes from the start of the file.
    ///
    /// # Panics
    ///
    /// If `index` is not below [`Layout::tensor_count`].
    pub fn tensor_offset(&self, index: usize) -> u64 {
        self.data_start + self.places[index].0
    }
}

/// A GGUF file being written: made at its full size under a temporary name, filled tensor by tensor, and given its
/// name by [`GgufWriter::finish`]. Dropped unfinished, it removes the temporary file.
#[derive(Debug)]
pub struct GgufWriter {
    path: PathBuf,
    partial: PathBuf,
    layout: Layout,
    /// The open file, and which tensors are written. Each tensor is written by one call, at its own offset, so the
    /// lock is held only for the copy into the file.
    file: Mutex<(File, Vec<bool>)>,
    finished: bool,
}

impl GgufWriter {
    /// Starts the file `path`: `<path>.partial` is made at the layout's size (zeros, which are the padding) with the
    /// header written.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] if the file cannot be made or written.
    pub fn create(path: &Path, layout: Layout) -> Result<GgufWriter> {
        let mut name = path.as_os_str().to_owned();
        name.push(".partial");
        let partial = PathBuf::from(name);
        let io = |source| Error::Io { path: partial.clone(), source };
        let mut file = File::create(&partial).map_err(io)?;
        file.set_len(layout.file_size).map_err(io)?;
        file.write_all(&layout.header).map_err(io)?;
        let written = vec![false; layout.places.len()];
        Ok(GgufWriter { path: path.to_path_buf(), partial, layout, file: Mutex::new((file, written)), finished: false })
    }

    /// The layout being written.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Writes tensor `index`'s bytes (exactly [`Layout::tensor_bytes`] of them) at its place. Tensors may come in any
    /// order, from any thread; each once.
    ///
    /// # Errors
    ///
    /// - [`Error::Unsupported`] for an index past the last tensor, a tensor already written, or the wrong number of
    ///   bytes.
    /// - [`Error::Io`] if the write fails.
    pub fn write_tensor(&self, index: usize, bytes: &[u8]) -> Result<()> {
        let refuse = |detail: String| Error::Unsupported { path: self.path.clone(), detail };
        let &(_, size) = self
            .layout
            .places
            .get(index)
            .ok_or_else(|| refuse(format!("tensor {index} of {}", self.layout.places.len())))?;
        if bytes.len() as u64 != size {
            return Err(refuse(format!("tensor {index}: {} bytes given, {size} planned", bytes.len())));
        }
        let mut guard = self.file.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let (file, written) = &mut *guard;
        if written[index] {
            return Err(refuse(format!("tensor {index} written twice")));
        }
        let io = |source| Error::Io { path: self.partial.clone(), source };
        file.seek(SeekFrom::Start(self.layout.tensor_offset(index))).map_err(io)?;
        file.write_all(bytes).map_err(io)?;
        written[index] = true;
        Ok(())
    }

    /// Finishes the file: checks that every tensor was written, makes the file durable, and renames it to its path
    /// (replacing a file there).
    ///
    /// # Errors
    ///
    /// - [`Error::Unsupported`] if a tensor was not written (the temporary file is removed).
    /// - [`Error::Io`] if syncing or renaming fails.
    pub fn finish(mut self) -> Result<()> {
        let guard = self.file.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(missing) = guard.1.iter().position(|&w| !w) {
            return Err(Error::Unsupported {
                path: self.path.clone(),
                detail: format!("tensor {missing} not written"),
            });
        }
        guard.0.sync_all().map_err(|source| Error::Io { path: self.partial.clone(), source })?;
        drop(guard);
        std::fs::rename(&self.partial, &self.path).map_err(|source| Error::Io { path: self.path.clone(), source })?;
        self.finished = true;
        Ok(())
    }
}

impl Drop for GgufWriter {
    fn drop(&mut self) {
        if !self.finished {
            // The file is incomplete: it goes, so that nothing mistakes it for a model. Failing to remove it changes
            // nothing for the caller, who has the error that stopped the writing.
            let _ = std::fs::remove_file(&self.partial);
        }
    }
}

/// Writes `file` (its metadata and tensors, in their order) as the GGUF file `path`.
///
/// Reading a GGUF file and writing it with this gives the same bytes wherever the original was laid out as GGUF's
/// own writers lay files out.
///
/// # Errors
///
/// As for [`Layout::new`] and [`GgufWriter`]; and as for [`TensorData::bytes`](crate::canonical::TensorData::bytes)
/// for a tensor whose bytes cannot be had.
pub fn write_file(path: &Path, file: &CanonicalFile) -> Result<()> {
    let entries: Vec<TensorEntry> = file
        .tensors
        .iter()
        .map(|t| TensorEntry { name: t.name.clone(), dtype: t.dtype, shape: t.shape.clone() })
        .collect();
    let writer = GgufWriter::create(path, Layout::new(&file.metadata, &entries)?)?;
    for (i, t) in file.tensors.iter().enumerate() {
        writer.write_tensor(i, t.data.bytes()?)?;
    }
    writer.finish()
}

/// A GGUF string: its length in bytes (u64), then its UTF-8 bytes, with no terminating zero.
fn put_string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// GGUF's code for each value type (`enum gguf_type`).
// UPSTREAM llama.cpp a9d9b7e28652 ggml/include/gguf.h enum gguf_type.
mod code {
    pub const U8: u32 = 0;
    pub const I8: u32 = 1;
    pub const U16: u32 = 2;
    pub const I16: u32 = 3;
    pub const U32: u32 = 4;
    pub const I32: u32 = 5;
    pub const F32: u32 = 6;
    pub const BOOL: u32 = 7;
    pub const STRING: u32 = 8;
    pub const ARRAY: u32 = 9;
    pub const U64: u32 = 10;
    pub const I64: u32 = 11;
    pub const F64: u32 = 12;
}

/// A metadata value: its type code, then the value (an array: its elements' type code, their count as u64, then
/// the elements packed).
fn put_value(out: &mut Vec<u8>, key: &str, value: &TypedValue) -> Result<()> {
    let scalar = |out: &mut Vec<u8>, c: u32, bytes: &[u8]| {
        out.extend(c.to_le_bytes());
        out.extend_from_slice(bytes);
    };
    match value {
        TypedValue::Bool(v) => scalar(out, code::BOOL, &[u8::from(*v)]),
        TypedValue::U8(v) => scalar(out, code::U8, &v.to_le_bytes()),
        TypedValue::I8(v) => scalar(out, code::I8, &v.to_le_bytes()),
        TypedValue::U16(v) => scalar(out, code::U16, &v.to_le_bytes()),
        TypedValue::I16(v) => scalar(out, code::I16, &v.to_le_bytes()),
        TypedValue::U32(v) => scalar(out, code::U32, &v.to_le_bytes()),
        TypedValue::I32(v) => scalar(out, code::I32, &v.to_le_bytes()),
        TypedValue::U64(v) => scalar(out, code::U64, &v.to_le_bytes()),
        TypedValue::I64(v) => scalar(out, code::I64, &v.to_le_bytes()),
        TypedValue::F32(v) => scalar(out, code::F32, &v.to_le_bytes()),
        TypedValue::F64(v) => scalar(out, code::F64, &v.to_le_bytes()),
        TypedValue::String(s) => {
            out.extend(code::STRING.to_le_bytes());
            put_string(out, s);
        }
        TypedValue::Array(array) => {
            out.extend(code::ARRAY.to_le_bytes());
            put_array(out, key, array)?;
        }
        TypedValue::Bytes(_) | TypedValue::Map(_) | TypedValue::Null => {
            return Err(Error::Unsupported {
                path: PathBuf::new(),
                detail: format!("the key {key:?} holds a {}, which GGUF cannot store", value.type_name()),
            });
        }
    }
    Ok(())
}

/// An array's element type code, count and elements.
fn put_array(out: &mut Vec<u8>, key: &str, array: &ArrayValue) -> Result<()> {
    macro_rules! numbers {
        ($c:expr, $v:expr) => {{
            out.extend(($c as u32).to_le_bytes());
            out.extend(($v.len() as u64).to_le_bytes());
            for x in $v {
                out.extend(x.to_le_bytes());
            }
        }};
    }
    match array {
        ArrayValue::Bool(v) => {
            out.extend(code::BOOL.to_le_bytes());
            out.extend((v.len() as u64).to_le_bytes());
            out.extend(v.iter().map(|&b| u8::from(b)));
        }
        ArrayValue::U8(v) => numbers!(code::U8, v),
        ArrayValue::I8(v) => numbers!(code::I8, v),
        ArrayValue::U16(v) => numbers!(code::U16, v),
        ArrayValue::I16(v) => numbers!(code::I16, v),
        ArrayValue::U32(v) => numbers!(code::U32, v),
        ArrayValue::I32(v) => numbers!(code::I32, v),
        ArrayValue::U64(v) => numbers!(code::U64, v),
        ArrayValue::I64(v) => numbers!(code::I64, v),
        ArrayValue::F32(v) => numbers!(code::F32, v),
        ArrayValue::F64(v) => numbers!(code::F64, v),
        ArrayValue::String(v) => {
            out.extend(code::STRING.to_le_bytes());
            out.extend((v.len() as u64).to_le_bytes());
            for s in v {
                put_string(out, s);
            }
        }
        // DECISION: arrays of arrays are refused although GGUF's Python writer makes them: llama.cpp's reader
        // refuses such a file, and a file only some readers open is not worth writing.
        ArrayValue::Array(_) => {
            return Err(Error::Unsupported {
                path: PathBuf::new(),
                detail: format!("the key {key:?} holds an array of arrays, which llama.cpp's reader refuses"),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::ReadOptions;

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tensformats-write-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("model.gguf")
    }

    fn metadata() -> Metadata {
        let mut m = Metadata::new();
        m.insert("general.architecture".into(), TypedValue::String("llama".into()));
        m.insert("llama.block_count".into(), TypedValue::U32(2));
        m.insert("llama.rope.freq_base".into(), TypedValue::F32(10_000.0));
        m.insert("general.flag".into(), TypedValue::Bool(true));
        // A file with quantised tensors says which version of the block formats they are in.
        m.insert("general.quantization_version".into(), TypedValue::U32(2));
        m.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(vec!["a".into(), "bc".into()])));
        m.insert("tokenizer.ggml.scores".into(), TypedValue::Array(ArrayValue::F32(vec![0.5, -1.0])));
        m.insert("tokenizer.ggml.flags".into(), TypedValue::Array(ArrayValue::Bool(vec![true, false, true])));
        m
    }

    /// Tensors of three formats and their bytes: an F32 matrix of 3 x 5, a scalar F16, and a Q8_0 matrix of 2 rows of
    /// 64 values (two blocks of 34 bytes a row).
    fn tensors() -> (Vec<TensorEntry>, Vec<Vec<u8>>) {
        let entries = vec![
            TensorEntry { name: "a.weight".into(), dtype: DTypeId::Float32, shape: vec![3, 5] },
            TensorEntry { name: "s".into(), dtype: DTypeId::Float16, shape: vec![] },
            TensorEntry { name: "q.weight".into(), dtype: DTypeId::GgmlQ8_0, shape: vec![2, 64] },
        ];
        let bytes =
            vec![(0..15u8).flat_map(|i| f32::from(i).to_le_bytes()).collect(), vec![0x00, 0x3c], (0..136u8).collect()];
        (entries, bytes)
    }

    #[test]
    fn a_written_file_reads_back_the_same() {
        let path = temp("roundtrip");
        let (entries, bytes) = tensors();
        let layout = Layout::new(&metadata(), &entries).unwrap();
        assert_eq!(layout.data_start() % 32, 0);
        let writer = GgufWriter::create(&path, layout).unwrap();
        // Out of order, as a converter's threads would finish.
        for i in [2, 0, 1] {
            writer.write_tensor(i, &bytes[i]).unwrap();
        }
        writer.finish().unwrap();
        let file = crate::gguf::read_file(&path, &ReadOptions::default()).unwrap();
        assert!(file.provenance.warnings.is_empty(), "{:?}", file.provenance.warnings);
        assert_eq!(file.metadata, metadata());
        for ((t, e), b) in file.tensors.iter().zip(&entries).zip(&bytes) {
            // A scalar comes back as one dimension of 1: GGUF has no shape [].
            let shape = if e.shape.is_empty() { vec![1] } else { e.shape.clone() };
            assert_eq!((&t.name, t.dtype, &t.shape), (&e.name, e.dtype, &shape), "{}", e.name);
            assert_eq!(t.data.bytes().unwrap(), &b[..], "{}", e.name);
        }
        // Each tensor padded to 32, the last one too: 60 -> 64, 2 -> 32, 136 -> 160.
        let size = std::fs::metadata(&path).unwrap().len();
        let start = Layout::new(&metadata(), &entries).unwrap().data_start();
        assert_eq!(size, start + 64 + 32 + 160);
        // And writing what was read gives the same bytes.
        let again = temp("again");
        write_file(&again, &file).unwrap();
        assert_eq!(std::fs::read(&again).unwrap(), std::fs::read(&path).unwrap());
    }

    #[test]
    fn a_file_without_tensors_ends_after_its_keys() {
        let path = temp("empty");
        let layout = Layout::new(&metadata(), &[]).unwrap();
        let size = layout.file_size();
        GgufWriter::create(&path, layout).unwrap().finish().unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), size);
        assert_eq!(size, Layout::new(&metadata(), &[]).unwrap().data_start());
        let file = crate::gguf::read_file(&path, &ReadOptions::default()).unwrap();
        assert!(file.tensors.is_empty());
    }

    #[test]
    fn a_larger_alignment_is_kept() {
        let path = temp("aligned");
        let mut m = metadata();
        m.insert("general.alignment".into(), TypedValue::U32(64));
        let (entries, bytes) = tensors();
        let writer = GgufWriter::create(&path, Layout::new(&m, &entries).unwrap()).unwrap();
        for (i, b) in bytes.iter().enumerate() {
            writer.write_tensor(i, b).unwrap();
        }
        assert_eq!(writer.layout().tensor_offset(1) % 64, 0);
        writer.finish().unwrap();
        let file = crate::gguf::read_file(&path, &ReadOptions::default()).unwrap();
        assert_eq!(file.tensors[2].data.bytes().unwrap(), &bytes[2][..]);
    }

    #[test]
    fn what_gguf_cannot_hold_is_refused() {
        let (entries, _) = tensors();
        let refused = |m: &Metadata, t: &[TensorEntry]| matches!(Layout::new(m, t), Err(Error::Unsupported { .. }));
        let with = |key: &str, value: TypedValue| {
            let mut m = metadata();
            m.insert(key.into(), value);
            m
        };
        assert!(refused(&with("general.alignment", TypedValue::U64(32)), &entries));
        assert!(refused(&with("general.alignment", TypedValue::U32(48)), &entries));
        assert!(refused(&with("general.alignment", TypedValue::U32(4)), &entries));
        assert!(refused(&with("x", TypedValue::Null), &entries));
        assert!(refused(&with("x", TypedValue::Bytes(vec![1])), &entries));
        assert!(refused(&with("x", TypedValue::Array(ArrayValue::Array(vec![ArrayValue::U8(vec![1])]))), &entries));
        let tensor =
            |name: &str, dtype: DTypeId, shape: Vec<u64>| vec![TensorEntry { name: name.into(), dtype, shape }];
        assert!(refused(&metadata(), &tensor(&"n".repeat(64), DTypeId::Float32, vec![2])));
        assert!(!refused(&metadata(), &tensor(&"n".repeat(63), DTypeId::Float32, vec![2])));
        assert!(refused(&metadata(), &tensor("t", DTypeId::Float32, vec![1, 1, 1, 1, 2])));
        // A row of 48 values is one and a half Q8_0 blocks.
        assert!(refused(&metadata(), &tensor("t", DTypeId::GgmlQ8_0, vec![2, 48])));
        let mut two = tensor("t", DTypeId::Float32, vec![2]);
        two.extend(tensor("t", DTypeId::Float32, vec![3]));
        assert!(refused(&metadata(), &two));
    }

    #[test]
    fn a_wrong_or_missing_tensor_leaves_no_file() {
        let path = temp("missing");
        let (entries, bytes) = tensors();
        let writer = GgufWriter::create(&path, Layout::new(&metadata(), &entries).unwrap()).unwrap();
        assert!(writer.write_tensor(0, &bytes[1]).is_err());
        writer.write_tensor(0, &bytes[0]).unwrap();
        assert!(writer.write_tensor(0, &bytes[0]).is_err());
        assert!(writer.write_tensor(3, &bytes[0]).is_err());
        assert!(writer.finish().is_err());
        assert!(!path.exists());
        let mut partial = path.into_os_string();
        partial.push(".partial");
        assert!(!PathBuf::from(partial).exists());
    }
}
