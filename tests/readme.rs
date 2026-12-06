//! The README's use, on files these tests write: a safetensors file read strictly, one that breaks a rule refused
//! with the rule and read leniently with a warning, and a format found from a file's bytes, not its name.

use std::path::PathBuf;

use tensformats::policy::{ReadOptions, ReadPolicy};
use tensformats::{Detected, Error, rules};
use tensmath::DTypeId;

/// A safetensors file's bytes: the header's length, the header, the data.
fn safetensors(header: &str, data: &[u8]) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(data);
    bytes
}

/// `bytes` as a file of its own directory under the system's temporary one.
fn file(name: &str, bytes: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tensformats-readme-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn a_file_is_read_into_tensors_and_metadata() -> Result<(), Error> {
    // Two rows of three 32-bit floats, and a metadata entry; the header is padded with spaces to a multiple of 8,
    // as writers pad it so that the data is aligned.
    let mut header =
        r#"{"__metadata__":{"format":"pt"},"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#.to_string();
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let data: Vec<u8> = (0..6).flat_map(|i| (i as f32).to_le_bytes()).collect();
    // The name says nothing: the format is found from the bytes.
    let path = file("weights.bin", &safetensors(&header, &data));
    assert_eq!(tensformats::detect(&path)?, Detected::Safetensors);

    let read = tensformats::read_file(&path, &ReadOptions::default())?;
    assert_eq!(read.provenance.format_id, "safetensors");
    assert!(read.provenance.warnings.is_empty(), "{:?}", read.provenance.warnings);
    assert_eq!(read.metadata.get("format").map(ToString::to_string).as_deref(), Some("\"pt\""));
    let w = &read.tensors[0];
    assert_eq!((w.name.as_str(), w.shape.as_slice(), w.dtype), ("w", &[2u64, 3][..], DTypeId::Float32));
    assert_eq!(w.data.bytes().unwrap(), data.as_slice());
    Ok(())
}

#[test]
fn a_broken_rule_is_named_and_a_lenient_read_warns() {
    // The data ends 4 bytes after the tensor does: the file does not end where its last tensor ends.
    let header = r#"{"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}   "#;
    let path = file("trailing.safetensors", &safetensors(header, &[1, 2, 3, 4, 0, 0, 0, 0]));

    let error = tensformats::read_file(&path, &ReadOptions::default()).unwrap_err();
    let Error::RuleViolation { rule, .. } = &error else { panic!("{error}") };
    assert_eq!(rule.id, "safetensors-no-trailing-bytes");
    assert!(std::ptr::eq(*rule, &rules::ST_NO_TRAILING_BYTES));
    assert!(error.to_string().contains(rule.text), "{error}");

    let lenient = ReadOptions { policy: ReadPolicy::Lenient, ..ReadOptions::default() };
    let read = tensformats::read_file(&path, &lenient).unwrap();
    assert_eq!(read.tensors[0].data.bytes().unwrap(), [1, 2, 3, 4]);
    assert!(read.provenance.warnings.iter().any(|w| w.rule == Some("safetensors-no-trailing-bytes")));
}

#[test]
fn what_is_not_a_model_file_says_so() {
    let path = file("notes.gguf", b"just some text, whatever the name says");
    assert!(matches!(tensformats::read_file(&path, &ReadOptions::default()), Err(Error::UnknownFormat { .. })));
    let zip = file("checkpoint.safetensors", b"PK\x03\x04 the rest of a zip archive");
    let error = tensformats::read_file(&zip, &ReadOptions::default()).unwrap_err();
    assert!(matches!(&error, Error::Unsupported { .. }) && error.to_string().contains("ZIP"), "{error}");
}
