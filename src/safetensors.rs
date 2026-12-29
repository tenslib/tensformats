//! # safetensors reader
//!
//! Reads a `.safetensors` file (the Hugging Face weights format) into a [`CanonicalFile`]. The tensors
//! stay in the mapped file; only the JSON header is parsed.
//!
//! The format's rules are [`crate::rules`]' `ST_*`: what the format's description says and what its reference
//! implementation (the `safetensors` library) enforces.
//!
//! ## File layout
//!
//! ```text
//!   offset 0      u64 N (little-endian)     length of the JSON header
//!   offset 8      N bytes of UTF-8 JSON     padded with spaces (0x20)
//!   offset 8 + N  the byte buffer           every tensor's bytes, back to back
//! ```
//!
//! The header is one JSON object. Each key is a tensor name, mapped to
//! `{"dtype": "BF16", "shape": [4096, 4096], "data_offsets": [begin, end]}`, with offsets relative to
//! the start of the byte buffer. The optional key `__metadata__` maps to a flat string-to-string
//! object.
//!
//! Shapes are already outermost first and data is little-endian and C-contiguous, so the canonical
//! form needs no conversion.
//!
//! ## Why this file has its own JSON layer
//!
//! The format forbids duplicate keys in every object of the header ([`crate::rules::ST_UNIQUE_KEYS`]). Ordinary
//! JSON-to-map parsing keeps the last value and hides the duplicate. The `Json` type below keeps every key/value
//! pair in order, so the reader can see duplicates and apply the rule.
//!
//! ## Not done here
//!
//! - Sharded checkpoints (`model.safetensors.index.json`) are combined by [`crate::hf_dir`].
//! - Quantised checkpoints stored in safetensors (GPTQ, AWQ, ...) look like ordinary integer tensors;
//!   interpreting them needs `config.json` and is not done yet.

use std::collections::HashSet;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use tensmath::DTypeId;
use tensmem::Buffer;

use crate::canonical::{CanonicalFile, CanonicalTensor, Metadata, Provenance, TensorData, TypedValue};
use crate::error::Result;
use crate::header::{FileHeader, HeaderStart, TensorFormat, TensorHeader};
use crate::policy::{Checker, ReadOptions, ReadPolicy, SAFETENSORS_HEADER_LIMIT};
use crate::rules;

/// The format id used in provenance and error messages.
const FORMAT: &str = "safetensors";

/// Reads the safetensors file at `path`, mapping it into memory.
///
/// # Errors
///
/// - [`Error::Io`](crate::Error::Io) / [`Error::Mem`](crate::Error::Mem) if the file cannot be opened
///   or mapped.
/// - [`Error::RuleViolation`](crate::Error::RuleViolation) if the file breaks a rule the policy
///   rejects.
/// - [`Error::Unsupported`](crate::Error::Unsupported) for a dtype name this reader does not know.
pub fn read_file(path: &Path, options: &ReadOptions) -> Result<CanonicalFile> {
    let buffer = Arc::new(tensmem::mmap::map_file(path)?);
    read_buffer(buffer, path, options)
}

/// Reads a safetensors file that is already in a CPU buffer. `path` is only used in messages.
///
/// # Errors
///
/// As for [`read_file`], apart from opening the file.
pub fn read_buffer(buffer: Arc<Buffer>, path: &Path, options: &ReadOptions) -> Result<CanonicalFile> {
    let mut checker = Checker::new(path, options.policy);
    let bytes = buffer.as_host_slice().ok_or_else(|| checker.unsupported("the buffer is not in CPU memory".into()))?;
    let file_len = bytes.len() as u64;
    let Some(header) = parse_header(bytes, file_len, false, options, &mut checker)? else {
        unreachable!("a header that the file does not hold was refused");
    };
    let RawHeader { entries, metadata, buffer_start } = header;
    let placed = place_tensors(entries, Some(file_len - buffer_start), &mut checker)?;
    let mut tensors = Vec::with_capacity(placed.len());
    for entry in placed {
        let Dtype::Known { id, .. } = entry.dtype else {
            unreachable!("a tensor of a dtype that is not known was refused");
        };
        // Inside the buffer, as `place_tensors` checked.
        let (offset, len) = ((buffer_start + entry.begin) as usize, (entry.end - entry.begin) as usize);
        tensors.push(CanonicalTensor {
            name: entry.name,
            dtype: id,
            shape: entry.shape,
            data: TensorData::new(Arc::clone(&buffer), offset, len)?,
            attrs: Metadata::new(),
        });
    }

    Ok(CanonicalFile {
        tensors,
        metadata,
        provenance: Provenance {
            format_id: FORMAT,
            version: None,
            source_path: path.to_path_buf(),
            warnings: checker.into_warnings(),
        },
    })
}

/// Reads the header of the safetensors file that `bytes` are the start of ([`crate::header::read_start`]), `file_len` long
/// where that is known.
pub(crate) fn read_start(
    bytes: &[u8],
    file_len: Option<u64>,
    path: &Path,
    options: &ReadOptions,
) -> Result<HeaderStart> {
    let mut checker = Checker::new(path, options.policy);
    let Some(header) = parse_header(bytes, file_len.unwrap_or(u64::MAX), true, options, &mut checker)? else {
        // The length is there: it tells the format.
        let length = bytes.first_chunk::<8>().map_or(0, |raw| u64::from_le_bytes(*raw));
        return Ok(HeaderStart::NeedsMore { at_least: 8 + length });
    };
    let RawHeader { entries, metadata, buffer_start } = header;
    // The dtypes met that are not known, the first tensor of each, and how many more there are.
    let mut unknown: Vec<(&str, &str, usize)> = Vec::new();
    for entry in &entries {
        let Dtype::Unknown(dtype) = &entry.dtype else { continue };
        match unknown.iter_mut().find(|(name, ..)| name == dtype) {
            Some((_, _, more)) => *more += 1,
            None => unknown.push((dtype, &entry.name, 0)),
        }
    }
    for (dtype, tensor, more) in unknown {
        let others = if more > 0 { format!("; so do {more} more") } else { String::new() };
        let problem =
            format!("tensor {tensor:?} has dtype {dtype:?}, which is not a dtype name this reader knows{others}");
        checker.warn(Some(&rules::ST_DTYPE), problem);
    }
    let mut tensors = Vec::with_capacity(entries.len());
    for entry in place_tensors(entries, None, &mut checker)? {
        // A place past what 64 bits count is in no file, however long.
        let end = buffer_start.checked_add(entry.end);
        checker.require(&rules::ST_DATA_TILES, end.is_some(), || {
            format!("tensor {:?} ends at byte {} of the buffer, past the end of any file", entry.name, entry.end)
        })?;
        tensors.push(TensorHeader {
            name: entry.name,
            format: match entry.dtype {
                Dtype::Known { id, .. } => TensorFormat::Known(id),
                Dtype::Unknown(name) => TensorFormat::Unknown { name, code: None },
            },
            shape: entry.shape,
            offset: buffer_start + entry.begin,
            len: Some(entry.end - entry.begin),
        });
    }
    Ok(HeaderStart::Whole(FileHeader {
        format_id: FORMAT,
        version: None,
        metadata,
        tensors,
        data_start: buffer_start,
        warnings: checker.into_warnings(),
    }))
}

/// The header as it is written, before the tensors' ranges are checked.
struct RawHeader {
    entries: Vec<Entry>,
    metadata: Metadata,
    /// Where the byte buffer begins.
    buffer_start: u64,
}

/// Parses the header of a file of `file_len` bytes, of which `bytes` are the start; `None` where they end inside it and the
/// file does not. With `keep_unknown`, a lenient read keeps a tensor of a dtype that is not known.
fn parse_header(
    bytes: &[u8],
    file_len: u64,
    keep_unknown: bool,
    options: &ReadOptions,
    checker: &mut Checker,
) -> Result<Option<RawHeader>> {
    // The file is at least 8 bytes long.
    let Some(&length_bytes) = bytes.first_chunk::<8>() else {
        return Err(checker.violation(&rules::ST_LENGTH_PREFIX, format!("the file is only {file_len} bytes long")));
    };
    let header_len = u64::from_le_bytes(length_bytes);

    // The header is at most 100,000,000 bytes. A caller may raise the limit; that only takes effect in a lenient
    // read, because a strict read follows the reference reader, which has no such option.
    if header_len > SAFETENSORS_HEADER_LIMIT {
        let raised = options.policy == ReadPolicy::Lenient && header_len <= options.max_safetensors_header;
        checker.require(&rules::ST_HEADER_LIMIT, raised, || {
            format!("the header is {header_len} bytes, over the limit of {SAFETENSORS_HEADER_LIMIT}")
        })?;
        checker.check(&rules::ST_RAISED_LIMIT, false, || {
            format!(
                "the header is {header_len} bytes; accepted under a raised limit, but the reference reader refuses it"
            )
        })?;
    }
    // The header fits in the file.
    checker.require(&rules::ST_HEADER_IN_FILE, header_len <= file_len - 8, || {
        format!("the header claims {header_len} bytes, but the file has only {} after the length", file_len - 8)
    })?;
    // The header's length is a multiple of 8, so the byte buffer is 8-aligned. Readers must accept other values: writers before v0.3.1 did not pad.
    checker.check(&rules::ST_HEADER_ALIGNED, header_len % 8 == 0, || {
        format!("the header length {header_len} is not a multiple of 8 (a file from an old writer)")
    })?;

    let buffer_start = 8 + header_len;
    if buffer_start > bytes.len() as u64 {
        return Ok(None);
    }
    let header = parse_header_json(&bytes[8..buffer_start as usize], checker)?;
    let (entries, metadata) = split_header(header, keep_unknown, checker)?;
    Ok(Some(RawHeader { entries, metadata, buffer_start }))
}

/// Parses the header bytes as JSON, applying the rules about what surrounds the JSON value.
fn parse_header_json(header: &[u8], checker: &mut Checker) -> Result<Json> {
    // The header is valid UTF-8.
    let text = std::str::from_utf8(header);
    checker.require(&rules::ST_HEADER_JSON, text.is_ok(), || {
        format!("the header is not valid UTF-8 ({})", text.unwrap_err())
    })?;

    // The header begins with '{'. The reference reader accepts white space before it, so a lenient read does too.
    // Only a direct call of this reader reaches that case: `crate::detect` needs '{' at byte 8 to call a file
    // safetensors at all, so `crate::read_file` calls such a file an unknown format. The file is not safetensors
    // by the format's own description; the leniency is for a reader given a file already taken to be safetensors
    // by other means.
    checker.check(&rules::ST_HEADER_BRACE, header.first() == Some(&b'{'), || {
        format!("the header starts with {:?}, not '{{'", header.first().map(|&b| b as char))
    })?;

    let mut stream = serde_json::Deserializer::from_slice(header).into_iter::<Json>();
    let value = match stream.next() {
        Some(Ok(value)) => value,
        Some(Err(e)) => {
            return Err(checker.violation(&rules::ST_HEADER_JSON, format!("the header is not valid JSON: {e}")));
        }
        None => return Err(checker.violation(&rules::ST_HEADER_JSON, "the header is empty".into())),
    };
    // Only spaces (0x20) may follow the JSON value. The reference reader accepts any JSON white space there; so do
    // we, with this warning. Anything other than white space is not valid JSON at all.
    let rest = &header[stream.byte_offset()..];
    checker.require(&rules::ST_HEADER_JSON, rest.iter().all(u8::is_ascii_whitespace), || {
        "the header has text after its JSON object".into()
    })?;
    checker.check(&rules::ST_HEADER_PADDING, rest.iter().all(|&b| b == b' '), || {
        "the header is padded with whitespace other than spaces".into()
    })?;
    Ok(value)
}

/// A dtype name of a header, as the reader needs it.
#[derive(Debug, Clone)]
enum Dtype {
    /// The number format it names, and its bits an element.
    Known { id: DTypeId, bits: u32 },
    /// A name that is not known (a lenient read of a header alone).
    Unknown(String),
}

/// The dtype names whose layout in a file is not settled: `F4` (4-bit floats, two to a byte: worked out from the
/// format's rules, as no reference implementation packs them yet) and the two 6-bit floats (a best guess). A file
/// that uses one is read, with a warning that says which.
pub const UNSETTLED_DTYPES: &[(&str, &str)] = &[
    ("F4", "worked out, not confirmed against a reference implementation"),
    ("F6_E2M3", "a best guess"),
    ("F6_E3M2", "a best guess"),
];

/// One tensor's entry in the header, before it is checked against the byte buffer.
struct Entry {
    name: String,
    dtype: Dtype,
    shape: Vec<u64>,
    begin: u64,
    end: u64,
}

/// Splits the header object into tensor entries and `__metadata__`.
fn split_header(header: Json, keep_unknown: bool, checker: &mut Checker) -> Result<(Vec<Entry>, Metadata)> {
    let Json::Object(pairs) = header else {
        return Err(checker.violation(&rules::ST_HEADER_JSON, "the header is not a JSON object".into()));
    };
    check_duplicates(&pairs, "the header", checker)?;

    let mut entries: Vec<Entry> = Vec::new();
    let mut names: HashSet<String> = HashSet::new();
    let mut metadata = Metadata::new();
    for (key, value) in pairs {
        if key == "__metadata__" {
            metadata = parse_metadata(value, checker)?;
            continue;
        }
        let entry = parse_entry(key, value, keep_unknown, checker)?;
        // The reference reader keeps the last value of a repeated tensor key. A lenient read (which got past the
        // check for duplicates above) does the same. Only a repeated name costs a pass over the entries.
        if !names.insert(entry.name.clone()) {
            entries.retain(|e| e.name != entry.name);
        }
        entries.push(entry);
    }
    Ok((entries, metadata))
}

/// Checks one JSON object's keys for duplicates.
fn check_duplicates(pairs: &[(String, Json)], what: &str, checker: &mut Checker) -> Result<()> {
    let mut seen = HashSet::new();
    for (key, _) in pairs {
        // No duplicate keys in any object of the header.
        if !seen.insert(key.as_str()) {
            checker
                .check(&rules::ST_UNIQUE_KEYS, false, || format!("the key {key:?} appears more than once in {what}"))?;
        }
    }
    Ok(())
}

/// Reads `__metadata__`.
fn parse_metadata(value: Json, checker: &mut Checker) -> Result<Metadata> {
    let mut metadata = Metadata::new();
    match value {
        // `"__metadata__": null` means no metadata, as in the reference reader. MLX's `mx.save_safetensors` writes
        // it, so it is accepted without a warning.
        Json::Null => {}
        Json::Object(pairs) => {
            check_duplicates(&pairs, "__metadata__", checker)?;
            for (key, value) in pairs {
                // Metadata values are strings.
                let Json::String(text) = value else {
                    return Err(checker.violation(
                        &rules::ST_METADATA_STRINGS,
                        format!("__metadata__ value for {key:?} is not a string"),
                    ));
                };
                metadata.insert(key, TypedValue::String(text));
            }
        }
        _ => return Err(checker.violation(&rules::ST_METADATA_STRINGS, "__metadata__ is not an object".into())),
    }
    Ok(metadata)
}

/// Reads one tensor's `{dtype, shape, data_offsets}` object.
fn parse_entry(name: String, value: Json, keep_unknown: bool, checker: &mut Checker) -> Result<Entry> {
    // The header is valid JSON *for the Header type*, so a
    // TensorInfo with missing or mistyped fields is invalid. Extra fields are ignored, as the reference
    // reader ignores them.
    let bad = |checker: &Checker, problem: &str| {
        checker.violation(&rules::ST_HEADER_JSON, format!("tensor {name:?}: {problem}"))
    };
    let Json::Object(fields) = value else {
        return Err(bad(checker, "its entry is not an object"));
    };
    check_duplicates(&fields, &format!("the entry of {name:?}"), checker)?;
    let field = |key: &str| fields.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v);

    let Some(Json::String(dtype_name)) = field("dtype") else {
        return Err(bad(checker, "no string \"dtype\""));
    };
    // The dtype is one of the format's names. An unknown one is reported as unsupported rather than as corruption:
    // newer writers add types.
    let dtype = match DTypeId::from_safetensors(dtype_name) {
        // Every dtype of the format is a whole number of bits an element.
        Some(id) => Dtype::Known { id, bits: id.info().bits as u32 },
        None => {
            let problem =
                format!("tensor {name:?} has dtype {dtype_name:?}, which is not a dtype name this reader knows");
            // Its data cannot be read, but a header alone can still say that the tensor is there.
            if !(keep_unknown && checker.policy() == ReadPolicy::Lenient) {
                return Err(checker.unsupported(format!("{problem} ({})", rules::ST_DTYPE.id)));
            }
            // `read_start` tells the caller, once a dtype.
            Dtype::Unknown(dtype_name.clone())
        }
    };
    // A dtype whose layout in a file is not settled is read, and the caller told.
    if let Some((_, how)) = UNSETTLED_DTYPES.iter().find(|(unsettled, _)| unsettled == dtype_name) {
        checker.warn(Some(&rules::ST_DTYPE), format!("tensor {name:?}: the bit layout of {dtype_name} is {how}"));
    }

    let shape = match field("shape") {
        Some(Json::Array(dims)) => dims.iter().map(Json::as_u64).collect::<Option<Vec<u64>>>(),
        _ => None,
    };
    let Some(shape) = shape else {
        return Err(bad(checker, "\"shape\" is not a list of non-negative integers"));
    };
    let offsets = match field("data_offsets") {
        Some(Json::Array(pair)) if pair.len() == 2 => pair[0].as_u64().zip(pair[1].as_u64()),
        _ => None,
    };
    let Some((begin, end)) = offsets else {
        return Err(bad(checker, "\"data_offsets\" is not a pair of non-negative integers"));
    };
    Ok(Entry { name, dtype, shape, begin, end })
}

/// Checks every tensor's byte range, against a buffer of `buffer_len` bytes where that is known, and gives them back.
fn place_tensors(entries: Vec<Entry>, buffer_len: Option<u64>, checker: &mut Checker) -> Result<Vec<Entry>> {
    for entry in &entries {
        let name = &entry.name;
        // 0 <= begin <= end.
        checker.require(&rules::ST_RANGE_ORDERED, entry.begin <= entry.end, || {
            format!("tensor {name:?} has data_offsets [{}, {}]", entry.begin, entry.end)
        })?;
        if let Dtype::Known { bits: each, .. } = entry.dtype {
            // Sizes are computed without overflow.
            let elements = entry.shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d));
            let bits = elements.and_then(|n| n.checked_mul(each.into()));
            checker
                .require(&rules::ST_SIZE_FITS, bits.is_some(), || format!("the size of tensor {name:?} overflows"))?;
            let bits = bits.expect("checked just above");
            // The tensor is a whole number of bytes.
            checker.require(&rules::ST_WHOLE_BYTES, bits % 8 == 0, || {
                format!(
                    "tensor {name:?} is {bits} bits ({} {each}-bit elements), not whole bytes",
                    bits / u64::from(each)
                )
            })?;
            // The byte range is exactly the tensor's size.
            checker.require(&rules::ST_SIZE_MATCHES, entry.end - entry.begin == bits / 8, || {
                format!("tensor {name:?} needs {} bytes but data_offsets cover {}", bits / 8, entry.end - entry.begin)
            })?;
            if each < 8 {
                checker.warn(None, format!("tensor {name:?} uses packed {each}-bit elements"));
            }
        }
        // The ranges lie in the byte buffer. (The rest of the rule, covering it without holes or overlaps, is
        // checked below.) Nothing outside the buffer can be read, so this holds under either policy.
        if let Some(buffer_len) = buffer_len {
            checker.require(&rules::ST_DATA_TILES, entry.end <= buffer_len, || {
                format!("tensor {name:?} ends at byte {} of a {buffer_len}-byte buffer", entry.end)
            })?;
        }
    }

    // Sorted by begin, the ranges cover [0, buffer_len) exactly: no holes and no overlaps. (That also rules out
    // two tensors sharing bytes.) A lenient read accepts holes and overlaps, since each range was checked on its
    // own above.
    let mut ranges: Vec<(u64, u64, &str)> = entries.iter().map(|e| (e.begin, e.end, e.name.as_str())).collect();
    ranges.sort();
    let mut position = 0u64;
    for (begin, end, name) in ranges {
        checker.check(&rules::ST_DATA_TILES, begin == position, || {
            if begin > position {
                format!("bytes {position}..{begin} of the buffer belong to no tensor (before {name:?})")
            } else {
                format!("tensor {name:?} starts at byte {begin}, inside the previous tensor (which ends at {position})")
            }
        })?;
        position = position.max(end);
    }
    // No bytes after the last tensor.
    if let Some(buffer_len) = buffer_len {
        checker.check(&rules::ST_NO_TRAILING_BYTES, position == buffer_len, || {
            format!("the file has {} bytes after the last tensor", buffer_len.saturating_sub(position))
        })?;
    }
    Ok(entries)
}

/// A JSON value that keeps object keys in order, duplicates included.
///
/// `serde_json::Value` stores objects as maps, which silently drop all but one of a repeated key.
/// This type stores them as a list of pairs instead, so that duplicates can be seen.
#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    /// The value as a u64, if it is a non-negative integer.
    fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Number(n) => n.as_u64(),
            _ => None,
        }
    }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(JsonVisitor)
    }
}

/// Builds a [`Json`] from serde's events. Each `visit_*` method handles one kind of JSON value.
struct JsonVisitor;

impl<'de> Visitor<'de> for JsonVisitor {
    type Value = Json;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }
    fn visit_unit<E: de::Error>(self) -> std::result::Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_bool<E: de::Error>(self, v: bool) -> std::result::Result<Json, E> {
        Ok(Json::Bool(v))
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Json, E> {
        Ok(Json::Number(v.into()))
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Json, E> {
        Ok(Json::Number(v.into()))
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<Json, E> {
        serde_json::Number::from_f64(v).map(Json::Number).ok_or_else(|| E::custom("a number that is not finite"))
    }
    fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Json, E> {
        Ok(Json::String(v.to_string()))
    }
    fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Json, E> {
        Ok(Json::String(v))
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<Json, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element()? {
            items.push(item);
        }
        Ok(Json::Array(items))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Json, A::Error> {
        let mut pairs = Vec::new();
        while let Some((key, value)) = map.next_entry::<String, Json>()? {
            pairs.push((key, value));
        }
        Ok(Json::Object(pairs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: &str, payload: &[u8]) -> Vec<u8> {
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header.as_bytes());
        out.extend(payload);
        out
    }

    fn read(bytes: Vec<u8>, policy: ReadPolicy) -> Result<CanonicalFile> {
        let backend = tensmem::backend::cpu::CpuBackend::new();
        let mut buffer = tensmem::MemoryBackend::allocate(&backend, bytes.len()).unwrap();
        buffer.host_range_mut(0, bytes.len()).unwrap().copy_from_slice(&bytes);
        read_buffer(Arc::new(buffer), Path::new("t.safetensors"), &ReadOptions { policy, ..ReadOptions::default() })
    }

    fn rule_of(error: crate::Error) -> &'static str {
        match error {
            crate::Error::RuleViolation { rule, .. } => rule.id,
            other => panic!("expected a rule violation, got {other}"),
        }
    }

    const ONE_F32: &str = r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;

    #[test]
    fn reads_a_simple_file() {
        let f = read(file(ONE_F32, &1.5f32.to_le_bytes()), ReadPolicy::Strict).unwrap();
        let w = f.tensor("w").unwrap();
        assert_eq!(w.shape, vec![1]);
        assert_eq!(w.data.bytes().unwrap(), 1.5f32.to_le_bytes());
    }

    #[test]
    fn duplicate_keys_follow_policy() {
        let header = r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        assert_eq!(rule_of(read(file(header, &[0; 4]), ReadPolicy::Strict).unwrap_err()), rules::ST_UNIQUE_KEYS.id);
        let f = read(file(header, &[0; 4]), ReadPolicy::Lenient).unwrap();
        assert_eq!(f.tensors.len(), 1, "last value wins, as in the reference reader");
    }

    #[test]
    fn holes_and_trailing_bytes() {
        let hole = r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#;
        assert_eq!(rule_of(read(file(hole, &[0; 8]), ReadPolicy::Strict).unwrap_err()), rules::ST_DATA_TILES.id);
        assert!(read(file(hole, &[0; 8]), ReadPolicy::Lenient).is_ok());
        assert_eq!(
            rule_of(read(file(ONE_F32, &[0; 5]), ReadPolicy::Strict).unwrap_err()),
            rules::ST_NO_TRAILING_BYTES.id
        );
        let past_end = r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        assert_eq!(rule_of(read(file(past_end, &[0; 4]), ReadPolicy::Lenient).unwrap_err()), rules::ST_DATA_TILES.id);
    }

    #[test]
    fn sizes_must_match() {
        let wrong = r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#;
        assert_eq!(rule_of(read(file(wrong, &[0; 4]), ReadPolicy::Lenient).unwrap_err()), rules::ST_SIZE_MATCHES.id);
        let overflow = r#"{"w":{"dtype":"F32","shape":[18446744073709551615, 2],"data_offsets":[0,4]}}"#;
        assert_eq!(rule_of(read(file(overflow, &[0; 4]), ReadPolicy::Lenient).unwrap_err()), rules::ST_SIZE_FITS.id);
    }

    #[test]
    fn metadata_rules() {
        let null_meta = r#"{"__metadata__":null}"#;
        assert!(read(file(null_meta, &[]), ReadPolicy::Strict).unwrap().metadata.is_empty());
        let non_string = r#"{"__metadata__":{"a":1}}"#;
        assert_eq!(
            rule_of(read(file(non_string, &[]), ReadPolicy::Lenient).unwrap_err()),
            rules::ST_METADATA_STRINGS.id
        );
        let ok = r#"{"__metadata__":{"format":"pt"}}"#;
        let f = read(file(ok, &[]), ReadPolicy::Strict).unwrap();
        assert_eq!(f.metadata.get("format"), Some(&TypedValue::String("pt".into())));
    }

    #[test]
    fn header_framing() {
        let leading_space = format!(" {ONE_F32}");
        assert_eq!(
            rule_of(read(file(&leading_space, &[0; 4]), ReadPolicy::Strict).unwrap_err()),
            rules::ST_HEADER_BRACE.id
        );
        assert!(read(file(&leading_space, &[0; 4]), ReadPolicy::Lenient).is_ok());
        let newline_pad = format!("{ONE_F32}\n");
        let f = read(file(&newline_pad, &[0; 4]), ReadPolicy::Strict).unwrap();
        assert!(f.provenance.warnings.iter().any(|w| w.rule == Some(rules::ST_HEADER_PADDING.id)));
        assert_eq!(rule_of(read(vec![1, 2, 3], ReadPolicy::Lenient).unwrap_err()), rules::ST_LENGTH_PREFIX.id);
    }

    #[test]
    fn unknown_dtypes_are_unsupported_not_corrupt() {
        let header = r#"{"w":{"dtype":"F12","shape":[1],"data_offsets":[0,4]}}"#;
        let err = read(file(header, &[0; 4]), ReadPolicy::Strict).unwrap_err();
        assert!(matches!(err, crate::Error::Unsupported { .. }), "{err}");
    }
}
