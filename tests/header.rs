//! A file's header alone: the same as the whole file's reader gives, asking for more where the bytes end, and never a crash.

use std::path::Path;
use std::sync::Arc;

use tensformats::canonical::CanonicalFile;
use tensformats::header::{FileHeader, HeaderStart, TensorFormat, read_start};
use tensformats::policy::{ReadOptions, ReadPolicy};
use tensformats::{Error, gguf, rules, safetensors};

const STRICT: ReadOptions = ReadOptions { policy: ReadPolicy::Strict, max_safetensors_header: 100_000_000 };
const LENIENT: ReadOptions = ReadOptions { policy: ReadPolicy::Lenient, max_safetensors_header: u64::MAX };

fn string(text: &str, out: &mut Vec<u8>) {
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

/// A GGUF file: an architecture, an alignment of 64, a list of strings, a shape kept beside a tensor, and tensors of the type
/// codes given with ne = [32, 2], each followed by padding.
fn gguf_file(types: &[u32]) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(types.len() as u64).to_le_bytes());
    out.extend_from_slice(&5u64.to_le_bytes());
    string("general.architecture", &mut out);
    out.extend_from_slice(&8u32.to_le_bytes());
    string("llama", &mut out);
    string("general.alignment", &mut out);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&64u32.to_le_bytes());
    string("general.quantization_version", &mut out);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    string("tokenizer.ggml.tokens", &mut out);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&3u64.to_le_bytes());
    for token in ["a", "", "ccc"] {
        string(token, &mut out);
    }
    string("t0.orig_shape", &mut out);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&10u32.to_le_bytes());
    out.extend_from_slice(&3u64.to_le_bytes());
    for d in [2u64, 4, 8] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    let size = |code: u32| if code == 0 { 256 } else { 68 };
    let mut offset = 0u64;
    for (i, &code) in types.iter().enumerate() {
        string(&format!("t{i}"), &mut out);
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&32u64.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        out.extend_from_slice(&code.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += u64::next_multiple_of(size(code), 64);
    }
    out.resize(out.len().next_multiple_of(64) + offset as usize, 0);
    out
}

fn safetensors_file(header: &str, data: usize) -> Vec<u8> {
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.resize(out.len() + data, 0);
    out
}

/// F32 `a` of [2, 3], BF16 `b` of [4], and metadata: 32 bytes of data, a header of a multiple of 8 bytes.
fn plain_safetensors() -> Vec<u8> {
    let header = r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"b":{"dtype":"BF16","shape":[4],"data_offsets":[24,32]}}"#;
    safetensors_file(&format!("{header:<width$}", width = header.len().next_multiple_of(8)), 32)
}

fn whole(bytes: &[u8], options: &ReadOptions) -> CanonicalFile {
    let cpu = tensmem::backend::backend_for(tensmem::DeviceId::CPU).unwrap();
    let mut buffer = cpu.allocate_zeroed(bytes.len()).unwrap();
    buffer.as_host_slice_mut().unwrap().copy_from_slice(bytes);
    let (buffer, path) = (Arc::new(buffer), Path::new("test"));
    if bytes.starts_with(b"GGUF") {
        gguf::read_buffer(buffer, path, options).unwrap()
    } else {
        safetensors::read_buffer(buffer, path, options).unwrap()
    }
}

fn start(bytes: &[u8], file_len: Option<u64>, options: &ReadOptions) -> Result<HeaderStart, Error> {
    read_start(bytes, file_len, Path::new("test"), options)
}

fn header(bytes: &[u8], options: &ReadOptions) -> FileHeader {
    match start(bytes, None, options).unwrap() {
        HeaderStart::Whole(header) => header,
        HeaderStart::NeedsMore { at_least } => panic!("{at_least} bytes asked for, of {}", bytes.len()),
    }
}

/// The header says of a file what the whole file's reader says.
#[test]
fn the_header_is_the_whole_files() {
    for bytes in [gguf_file(&[0, 8, 0]), plain_safetensors()] {
        let (file, header) = (whole(&bytes, &STRICT), header(&bytes, &STRICT));
        assert_eq!(header.format_id, file.provenance.format_id);
        assert_eq!(header.version, file.provenance.version);
        assert_eq!(header.warnings.len(), file.provenance.warnings.len());
        let entries =
            |m: &tensformats::canonical::Metadata| m.iter().map(|(k, v)| format!("{k} {v:?}")).collect::<Vec<_>>();
        assert_eq!(entries(&header.metadata), entries(&file.metadata));
        assert_eq!(header.tensors.len(), file.tensors.len());
        for (h, t) in header.tensors.iter().zip(&file.tensors) {
            assert_eq!((&h.name, &h.shape), (&t.name, &t.shape));
            assert_eq!(h.format, TensorFormat::Known(t.dtype));
            assert_eq!((h.offset, h.len), (t.data.offset() as u64, Some(t.data.len() as u64)));
        }
        let last = header.tensors.last().unwrap();
        assert_eq!(header.file_len(), last.end().unwrap());
        assert!(header.data_start <= header.tensors[0].offset && header.file_len() <= bytes.len() as u64);
        assert!(header.tensor("no such tensor").is_none());
    }
    // The shape a converter kept beside its tensor is applied here too.
    assert_eq!(header(&gguf_file(&[0]), &STRICT).tensors[0].shape, [2, 4, 8]);
}

/// Cut anywhere, the bytes either hold the header or say how many more are needed: more than there are, and no more than the
/// header has. Asking for just that much each time reaches the end.
#[test]
fn bytes_that_end_inside_the_header_ask_for_more() {
    for bytes in [gguf_file(&[0, 8, 0]), plain_safetensors()] {
        let header_end = header(&bytes, &STRICT).data_start;
        for cut in 0..bytes.len() {
            match start(&bytes[..cut], None, &STRICT).unwrap() {
                HeaderStart::Whole(header) => assert_eq!(header.tensors.len(), whole(&bytes, &STRICT).tensors.len()),
                HeaderStart::NeedsMore { at_least } => {
                    assert!(cut as u64 <= header_end, "the header was there at {cut}");
                    assert!((cut as u64 + 1..=header_end).contains(&at_least), "{at_least} asked for at {cut}");
                }
            }
            // The file's length known: the same answer, and a file that ends there is refused inside its header.
            let known = start(&bytes[..cut], Some(bytes.len() as u64), &STRICT).unwrap();
            let alone = start(&bytes[..cut], Some(cut as u64), &STRICT);
            assert_eq!(matches!(known, HeaderStart::Whole(_)), matches!(alone, Ok(HeaderStart::Whole(_))), "at {cut}");
            assert!(!matches!(alone, Ok(HeaderStart::NeedsMore { .. })), "nothing more to ask for at {cut}");
        }
        let (mut have, mut rounds) = (0, 0);
        while let HeaderStart::NeedsMore { at_least } = start(&bytes[..have], None, &STRICT).unwrap() {
            (have, rounds) = (at_least as usize, rounds + 1);
        }
        assert!(rounds > 1 && have as u64 <= header_end);
    }
}

/// A tensor of a type that is not read: refused in a strict read, kept in a lenient one, without a size in GGUF.
#[test]
fn a_tensor_of_an_unknown_format_is_kept_in_a_lenient_read() {
    // PrismML's PQ2_0, a removed type, and a code that names nothing, before a tensor that is read.
    for (code, name) in [(142, "PQ2_0"), (4, "Q4_2"), (4000, "type 4000")] {
        let bytes = gguf_file(&[code, 0]);
        let refused = start(&bytes, None, &STRICT);
        assert!(matches!(refused, Err(Error::RuleViolation { rule, .. }) if rule.id == rules::GGUF_TENSOR_TYPE.id));
        let header = header(&bytes, &LENIENT);
        assert_eq!(header.tensors[0].format, TensorFormat::Unknown { name: name.into(), code: Some(code) });
        assert_eq!((header.tensors[0].len, header.tensors[0].end()), (None, None));
        assert_eq!(header.tensors[1].len, Some(256));
        assert_eq!(header.file_len(), header.tensors[1].end().unwrap());
        assert_eq!(header.warnings.iter().filter(|w| w.rule == Some(rules::GGUF_TENSOR_TYPE.id)).count(), 1);
    }
    let bytes = safetensors_file(r#"{"a":{"dtype":"F9_NEW","shape":[3],"data_offsets":[0,5]}}   "#, 5);
    assert!(matches!(start(&bytes, None, &STRICT), Err(Error::Unsupported { .. })));
    let header = header(&bytes, &LENIENT);
    assert_eq!(header.tensors[0].format, TensorFormat::Unknown { name: "F9_NEW".into(), code: None });
    assert_eq!(header.tensors[0].len, Some(5));
}

/// A count or a length no file could have asks for that much, and is refused where the file's length is known; nothing is
/// allocated for it.
#[test]
fn damaged_lengths_are_refused_where_the_files_length_is_known() {
    let good = gguf_file(&[0]);
    for at in [8, 16, 24] {
        for value in [1u64 << 40, u64::MAX / 2, u64::MAX] {
            let mut bytes = good.clone();
            bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
            assert!(start(&bytes, Some(bytes.len() as u64), &LENIENT).is_err());
            match start(&bytes, None, &LENIENT) {
                Ok(HeaderStart::NeedsMore { at_least }) => assert!(at_least > bytes.len() as u64),
                Ok(HeaderStart::Whole(_)) => panic!("a file with {value} at {at} was read"),
                Err(_) => {}
            }
        }
    }
}

/// Every byte of a header changed, one at a time, in several ways: an answer or an error, never a panic, and the places it
/// gives can be added up.
#[test]
fn a_damaged_header_never_panics() {
    for good in [gguf_file(&[0, 8, 142]), plain_safetensors()] {
        for at in 0..good.len() {
            for change in [0x01u8, 0x80, 0xFF] {
                let mut bytes = good.clone();
                bytes[at] ^= change;
                for options in [&STRICT, &LENIENT] {
                    for file_len in [None, Some(bytes.len() as u64)] {
                        if let Ok(HeaderStart::Whole(header)) = start(&bytes, file_len, options) {
                            assert!(header.file_len() >= header.data_start);
                        }
                    }
                }
            }
        }
    }
}

/// Many tensors of one unknown format give one warning, which counts them.
#[test]
fn unknown_formats_are_said_once_each() {
    let files = [
        gguf_file(&[142, 0, 142, 4000, 142]),
        safetensors_file(
            r#"{"a":{"dtype":"N1","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"N1","shape":[1],"data_offsets":[1,2]},"c":{"dtype":"N2","shape":[1],"data_offsets":[2,3]},"d":{"dtype":"N1","shape":[1],"data_offsets":[3,4]}}"#,
            4,
        ),
    ];
    for bytes in files {
        let header = header(&bytes, &LENIENT);
        let ids = [rules::GGUF_TENSOR_TYPE.id, rules::ST_DTYPE.id];
        let said: Vec<&str> = header
            .warnings
            .iter()
            .filter(|w| w.rule.is_some_and(|rule| ids.contains(&rule)))
            .map(|w| w.message.as_str())
            .collect();
        assert_eq!(said.len(), 2, "{said:?}");
        assert!(said[0].contains("so do 2 more") && !said[1].contains("more"), "{said:?}");
    }
}

/// A safetensors file that ends inside its header is said to, where its length is known.
#[test]
fn a_safetensors_file_cut_inside_its_header_says_so() {
    let bytes = plain_safetensors();
    let error = start(&bytes[..40], Some(40), &STRICT).unwrap_err();
    assert!(matches!(error, Error::RuleViolation { rule, .. } if rule.id == rules::ST_HEADER_IN_FILE.id), "{error}");
}

/// Files of other kinds are not read.
#[test]
fn other_files_are_named() {
    let error = start(b"PK\x03\x04 a PyTorch checkpoint", None, &STRICT).unwrap_err();
    assert!(matches!(&error, Error::UnknownFormat { detail, .. } if detail.contains("ZIP")), "{error}");
    assert!(matches!(start(b"nothing we know of", None, &STRICT), Err(Error::UnknownFormat { .. })));
    assert!(matches!(start(b"", Some(0), &STRICT), Err(Error::UnknownFormat { .. })));
}
