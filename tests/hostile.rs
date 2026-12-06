//! Files written to hurt a reader: each is refused or read with a warning, in good time, and never crashes it.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use tensformats::canonical::TypedValue;
use tensformats::policy::{ReadOptions, ReadPolicy};
use tensformats::{Error, gguf, hf_dir, rules, safetensors};

const LENIENT: ReadOptions = ReadOptions { policy: ReadPolicy::Lenient, max_safetensors_header: u64::MAX };

fn string(text: &str, out: &mut Vec<u8>) {
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

/// A GGUF version 3 file: `metadata` (each entry's bytes: key, value type, value), then `tensors` (each
/// tensor-info entry's bytes), padding to 32 bytes, then `data`.
fn gguf_file(metadata: &[Vec<u8>], tensors: &[Vec<u8>], data: &[u8]) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    out.extend(metadata.iter().flatten());
    out.extend(tensors.iter().flatten());
    if !tensors.is_empty() {
        out.resize(out.len().next_multiple_of(32), 0);
        out.extend_from_slice(data);
    }
    out
}

fn entry(key: &str, value_type: u32, value: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    string(key, &mut out);
    out.extend_from_slice(&value_type.to_le_bytes());
    out.extend_from_slice(value);
    out
}

/// A tensor of 32-bit floats with these dimensions (innermost first), its data at the start of the data section.
fn tensor(name: &str, dims: &[u64]) -> Vec<u8> {
    let mut out = Vec::new();
    string(name, &mut out);
    out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for d in dims {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out
}

fn read_gguf(bytes: Vec<u8>, options: &ReadOptions) -> Result<tensformats::canonical::CanonicalFile, Error> {
    let buffer =
        Arc::new(tensmem::backend::backend_for(tensmem::DeviceId::CPU).unwrap().allocate_zeroed(bytes.len()).unwrap());
    let mut buffer = Arc::try_unwrap(buffer).unwrap();
    buffer.as_host_slice_mut().unwrap().copy_from_slice(&bytes);
    gguf::read_buffer(Arc::new(buffer), Path::new("hostile.gguf"), options)
}

fn file(name: &str, bytes: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tensformats-hostile-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn arrays_nested_without_end_are_refused_not_followed() {
    // 200,000 arrays, each holding the next: 12 bytes a level. A reader that followed them would run out of stack.
    let mut value = Vec::new();
    for _ in 0..200_000 {
        value.extend_from_slice(&9u32.to_le_bytes()); // the element type: ARRAY
        value.extend_from_slice(&1u64.to_le_bytes());
    }
    value.extend_from_slice(&4u32.to_le_bytes()); // innermost: UINT32, none of them
    value.extend_from_slice(&0u64.to_le_bytes());
    let bytes = gguf_file(&[entry("deep", 9, &value)], &[], &[]);
    // Strict: arrays of arrays are refused at the first.
    let strict = read_gguf(bytes.clone(), &ReadOptions::default()).unwrap_err();
    assert!(matches!(&strict, Error::RuleViolation { rule, .. } if rule.id == "gguf-no-nested-arrays"), "{strict}");
    // Lenient: a few levels are read, not 200,000.
    let lenient = read_gguf(bytes, &LENIENT).unwrap_err();
    assert!(matches!(&lenient, Error::RuleViolation { rule, .. } if rule.id == "gguf-lenient-limits"), "{lenient}");
    // Three levels are read by a lenient read.
    let mut shallow = Vec::new();
    for _ in 0..3 {
        shallow.extend_from_slice(&9u32.to_le_bytes());
        shallow.extend_from_slice(&1u64.to_le_bytes());
    }
    shallow.extend_from_slice(&4u32.to_le_bytes());
    shallow.extend_from_slice(&0u64.to_le_bytes());
    let read = read_gguf(gguf_file(&[entry("shallow", 9, &shallow)], &[], &[]), &LENIENT).unwrap();
    assert!(matches!(read.metadata.get("shallow"), Some(TypedValue::Array(_))));
}

#[test]
fn very_many_keys_and_tensors_are_read_in_time_linear_in_their_number() {
    let started = std::time::Instant::now();
    let metadata: Vec<Vec<u8>> = (0..100_000).map(|i| entry(&format!("key.{i}"), 4, &7u32.to_le_bytes())).collect();
    let read = read_gguf(gguf_file(&metadata, &[], &[]), &ReadOptions::default()).unwrap();
    assert_eq!(read.metadata.len(), 100_000);
    assert_eq!(read.metadata.get("key.99999"), Some(&TypedValue::U32(7)));

    // The same of a safetensors header: 100,000 tensors of no elements.
    let entries: Vec<String> =
        (0..100_000).map(|i| format!(r#""t{i}":{{"dtype":"U8","shape":[0],"data_offsets":[0,0]}}"#)).collect();
    let mut header = format!("{{{}}}", entries.join(","));
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    let read = safetensors::read_file(&file("many.safetensors", &bytes), &ReadOptions::default()).unwrap();
    assert_eq!(read.tensors.len(), 100_000);
    // Seconds at most, even unoptimised; it was minutes when each key was searched for among those before it.
    assert!(started.elapsed().as_secs() < 60, "{:?}", started.elapsed());
}

#[test]
fn an_original_shape_whose_product_overflows_matches_nothing() {
    // One element stored; an orig_shape of [3, 0xAAAAAAAAAAAAAAAB], whose product wraps round to 1.
    let mut shape = 10u32.to_le_bytes().to_vec(); // the element type: UINT64
    shape.extend_from_slice(&2u64.to_le_bytes());
    shape.extend_from_slice(&3u64.to_le_bytes());
    shape.extend_from_slice(&0xAAAA_AAAA_AAAA_AAABu64.to_le_bytes());
    let metadata = [
        entry("general.architecture", 8, &{
            let mut v = Vec::new();
            string("test", &mut v);
            v
        }),
        entry("w.orig_shape", 9, &shape),
    ];
    let read = read_gguf(gguf_file(&metadata, &[tensor("w", &[1])], &[0; 4]), &ReadOptions::default()).unwrap();
    assert_eq!(read.tensors[0].shape, [1], "the stored shape is kept");
    assert!(read.provenance.warnings.iter().any(|w| w.rule == Some(rules::GGUF_ORIG_SHAPE.id)));
    assert!(read.metadata.contains_key("w.orig_shape"), "a key that was not applied stays");
}

#[test]
fn a_part_number_at_the_edge_of_its_type_is_an_error_like_any_other() {
    let u16_value = |n: u16| n.to_le_bytes().to_vec();
    let metadata = [entry("split.count", 2, &u16_value(2)), entry("split.no", 2, &u16_value(65535))];
    let first = read_gguf(gguf_file(&metadata, &[], &[]), &ReadOptions::default()).unwrap();
    let error = gguf::join_parts(first, Path::new("m-00001-of-00002.gguf"), &[], &ReadOptions::default()).unwrap_err();
    assert!(matches!(&error, Error::Malformed { .. }) && error.to_string().contains("part 65536"), "{error}");
}

#[test]
fn a_header_length_near_the_end_of_its_type_is_refused() {
    // Under a lenient read with the limit raised as far as it goes: the length cannot fit in the file.
    let mut bytes = (u64::MAX - 3).to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}      ");
    let error = safetensors::read_file(&file("long.safetensors", &bytes), &LENIENT).unwrap_err();
    assert!(matches!(&error, Error::RuleViolation { rule, .. } if rule.id == "safetensors-header-in-file"), "{error}");
}

#[test]
fn a_config_file_over_its_limit_is_not_read_into_memory() {
    let path = file("config.json", format!("{{\"padding\": \"{}\"}}", "x".repeat(4096)).as_bytes());
    assert!(hf_dir::read_json(&path, 1 << 20).is_ok());
    assert!(matches!(hf_dir::read_json(&path, 1024), Err(Error::Unsupported { .. })));
    // A file that reports no size and never ends (where the system has one): the limit is on what is read.
    #[cfg(unix)]
    if Path::new("/dev/zero").exists() {
        assert!(matches!(hf_dir::read_json(Path::new("/dev/zero"), 4096), Err(Error::Unsupported { .. })));
    }
}
