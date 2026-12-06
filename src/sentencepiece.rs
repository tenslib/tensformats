//! # SentencePiece model files (`tokenizer.model`)
//!
//! A SentencePiece model is the vocabulary of a tokenizer: every piece of text the tokenizer knows,
//! with a score and a type, and the settings it was trained with. Older Hugging Face model
//! directories carry one as `tokenizer.model`, sometimes with no `tokenizer.json` beside it.
//!
//! ```text
//!   tokenizer.model --> read (this file) --> SentencePieceModel --> a tokenizer's vocabulary
//! ```
//!
//! The file is one protobuf message, `sentencepiece.ModelProto`. There is no magic number and no
//! header: the file is whatever decodes as that message.
//!
//! The fields and their numbers are those of SentencePiece's `sentencepiece_model.proto`.
//!
//! ## The protobuf wire format, as far as this file needs it
//!
//! A message is a sequence of fields. Each starts with a *tag*, a varint holding
//! `(field number << 3) | wire type`:
//!
//! | wire type | what follows |
//! |---|---|
//! | 0 | a varint: 7 bits per byte, least significant group first, the top bit set on all but the last byte |
//! | 1 | 8 bytes |
//! | 2 | a varint length, then that many bytes (a string, bytes, or a nested message) |
//! | 5 | 4 bytes (a `float` is stored this way, little-endian) |
//!
//! A field may appear in any order, and one that appears again replaces the earlier value, except a
//! `repeated` field, where every occurrence adds an element. Fields this reader has no use for are
//! skipped by their wire type.
//!
//! ## Not covered
//!
//! - Most of `TrainerSpec`: only the fields a tokenizer needs are kept.
//! - `self_test_data` and extensions.
//! - Running the model as the SentencePiece library does (its normalizer, encoders and decoder). This reader
//!   gives the vocabulary and the settings; tokenising with them is a tokenizer's work.

use std::path::Path;

use crate::error::{Error, Result};

/// The largest `tokenizer.model` accepted, in bytes.
///
/// DECISION: 256 MiB. The largest models in use are a few megabytes (a 256,000-piece vocabulary is about 4 MB); the
/// limit only refuses a file that would exhaust memory.
const MAX_BYTES: u64 = 256 * 1024 * 1024;

/// The type of a piece (`SentencePiece.Type`). The numbers are the proto's.
///
/// BYTE is 6 and UNUSED is 5 in the proto, so the numeric order is not the order of declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceType {
    /// 1: ordinary text.
    Normal,
    /// 2: the piece that stands for anything unknown.
    Unknown,
    /// 3: a control symbol such as `<s>`; never produced from text.
    Control,
    /// 4: a piece the user asked to be kept whole.
    UserDefined,
    /// 5: present in the vocabulary and never used.
    Unused,
    /// 6: one byte, written `<0xHH>`, for text the vocabulary cannot spell otherwise.
    Byte,
}

impl PieceType {
    fn from_proto(value: u64) -> Option<Self> {
        Some(match value {
            1 => PieceType::Normal,
            2 => PieceType::Unknown,
            3 => PieceType::Control,
            4 => PieceType::UserDefined,
            5 => PieceType::Unused,
            6 => PieceType::Byte,
            _ => return None,
        })
    }
}

/// One entry of the vocabulary. Its id is its position in [`SentencePieceModel::pieces`].
#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    /// The text, in which U+2581 stands for a space.
    pub text: String,
    /// The score: a log probability for a unigram model, a merge priority for a BPE model.
    pub score: f32,
    /// The type.
    pub kind: PieceType,
}

/// How the model cuts text (`TrainerSpec.model_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelType {
    /// 1, the default.
    Unigram,
    /// 2.
    Bpe,
    /// 3.
    Word,
    /// 4.
    Char,
}

/// The three whitespace settings of `NormalizerSpec`.
///
/// Each is on when the model does not say (the proto's defaults).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Whitespace {
    /// A space is put before the text.
    pub add_dummy_prefix: bool,
    /// Leading and trailing spaces are dropped and runs of spaces become one.
    pub remove_extra_whitespaces: bool,
    /// A space is written U+2581.
    pub escape_whitespaces: bool,
}

/// A SentencePiece model, as far as a tokenizer needs it.
#[derive(Debug, Clone, PartialEq)]
pub struct SentencePieceModel {
    /// The vocabulary, in id order.
    pub pieces: Vec<Piece>,
    /// How the model cuts text.
    pub model_type: ModelType,
    /// `TrainerSpec.byte_fallback`: unknown text is spelled with BYTE pieces.
    pub byte_fallback: bool,
    /// The whitespace settings.
    pub whitespace: Whitespace,
    /// `NormalizerSpec.precompiled_charsmap`, the normalizer's compiled table; empty when the model has none.
    pub precompiled_charsmap: Vec<u8>,
}

/// Reads a `tokenizer.model` file.
///
/// # Errors
///
/// [`Error::Io`] if the file cannot be read, and [`Error::Malformed`] if it is larger than the cap,
/// does not decode as a `ModelProto`, has no pieces, or has a piece with empty or non-UTF-8 text.
pub fn read(path: &Path) -> Result<SentencePieceModel> {
    let bytes = crate::read_at_most(path, MAX_BYTES)?
        .ok_or_else(|| malformed(path, format!("the file is over {MAX_BYTES} bytes, the largest accepted")))?;
    parse(&bytes, path)
}

/// Decodes the bytes of a `ModelProto`. `path` is for messages.
///
/// # Errors
///
/// As for [`read`], without the file errors.
pub fn parse(bytes: &[u8], path: &Path) -> Result<SentencePieceModel> {
    // The file is decoded as one `sentencepiece.ModelProto` message: there is no magic number to look for.
    let bad = |what: &str| malformed(path, format!("not a SentencePiece model: {what}"));
    let mut model = SentencePieceModel {
        pieces: Vec::new(),
        model_type: ModelType::Unigram,
        byte_fallback: false,
        whitespace: Whitespace { add_dummy_prefix: true, remove_extra_whitespaces: true, escape_whitespaces: true },
        precompiled_charsmap: Vec::new(),
    };
    for field in Fields::new(bytes) {
        let (number, value) = field.map_err(bad)?;
        match (number, value) {
            // ModelProto.pieces, field 1.
            (1, Wire::Bytes(piece)) => model.pieces.push(parse_piece(piece, model.pieces.len(), path)?),
            // ModelProto.trainer_spec, field 2.
            (2, Wire::Bytes(spec)) => {
                for field in Fields::new(spec) {
                    match field.map_err(bad)? {
                        // model_type, field 3. A value the proto does not define is an unknown field
                        // to a proto2 reader, which leaves the default.
                        (3, Wire::Varint(v)) => {
                            model.model_type = match v {
                                2 => ModelType::Bpe,
                                3 => ModelType::Word,
                                4 => ModelType::Char,
                                _ => ModelType::Unigram,
                            }
                        }
                        // byte_fallback, field 35.
                        (35, Wire::Varint(v)) => model.byte_fallback = v != 0,
                        _ => {}
                    }
                }
            }
            // ModelProto.normalizer_spec, field 3.
            (3, Wire::Bytes(spec)) => {
                for field in Fields::new(spec) {
                    match field.map_err(bad)? {
                        (2, Wire::Bytes(map)) => model.precompiled_charsmap = map.to_vec(),
                        (3, Wire::Varint(v)) => model.whitespace.add_dummy_prefix = v != 0,
                        (4, Wire::Varint(v)) => model.whitespace.remove_extra_whitespaces = v != 0,
                        (5, Wire::Varint(v)) => model.whitespace.escape_whitespaces = v != 0,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    // A model has pieces: a message that decodes with none is something else.
    if model.pieces.is_empty() {
        return Err(bad("it has no pieces"));
    }
    Ok(model)
}

/// Decodes one `SentencePiece` message, the piece with id `id`.
fn parse_piece(bytes: &[u8], id: usize, path: &Path) -> Result<Piece> {
    let mut piece = Piece { text: String::new(), score: 0.0, kind: PieceType::Normal };
    for field in Fields::new(bytes) {
        match field.map_err(|what| malformed(path, format!("piece {id}: {what}")))? {
            (1, Wire::Bytes(text)) => {
                piece.text = std::str::from_utf8(text)
                    .map_err(|_| malformed(path, format!("the text of piece {id} is not UTF-8")))?
                    .to_owned();
            }
            (2, Wire::Fixed32(bits)) => piece.score = f32::from_le_bytes(bits),
            // A type the proto does not define is an unknown field to a proto2 reader: the default,
            // NORMAL, stays.
            (3, Wire::Varint(v)) => piece.kind = PieceType::from_proto(v).unwrap_or(PieceType::Normal),
            _ => {}
        }
    }
    // A piece with no text is invalid.
    if piece.text.is_empty() {
        return Err(malformed(path, format!("piece {id} has no text")));
    }
    Ok(piece)
}

fn malformed(path: &Path, detail: String) -> Error {
    Error::Malformed { path: path.to_path_buf(), format: "sentencepiece", detail }
}

/// The value of one field, by wire type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wire<'a> {
    Varint(u64),
    /// Wire type 1. Nothing this reader keeps is stored this way; it is decoded to be skipped.
    Fixed64,
    Bytes(&'a [u8]),
    Fixed32([u8; 4]),
}

/// The fields of one message, in file order: `(field number, value)`, or what is wrong with the bytes.
struct Fields<'a> {
    rest: &'a [u8],
}

impl<'a> Fields<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Fields { rest: bytes }
    }

    /// Reads a varint from the front. At most ten bytes hold a 64-bit value.
    fn varint(&mut self) -> std::result::Result<u64, &'static str> {
        let mut value = 0u64;
        for (i, &byte) in self.rest.iter().enumerate().take(10) {
            value |= u64::from(byte & 0x7F) << (7 * i);
            if byte & 0x80 == 0 {
                self.rest = &self.rest[i + 1..];
                return Ok(value);
            }
        }
        Err("a number runs past the end of its message or is longer than ten bytes")
    }

    /// Takes `n` bytes from the front.
    fn take(&mut self, n: usize) -> std::result::Result<&'a [u8], &'static str> {
        if n > self.rest.len() {
            return Err("a field is longer than what is left of its message");
        }
        let (head, tail) = self.rest.split_at(n);
        self.rest = tail;
        Ok(head)
    }
}

impl<'a> Iterator for Fields<'a> {
    type Item = std::result::Result<(u64, Wire<'a>), &'static str>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let mut field = || {
            let tag = self.varint()?;
            let value = match tag & 7 {
                0 => Wire::Varint(self.varint()?),
                1 => {
                    self.take(8)?;
                    Wire::Fixed64
                }
                2 => {
                    let length =
                        usize::try_from(self.varint()?).map_err(|_| "a field length does not fit in memory")?;
                    Wire::Bytes(self.take(length)?)
                }
                5 => {
                    let bytes = self.take(4)?;
                    Wire::Fixed32([bytes[0], bytes[1], bytes[2], bytes[3]])
                }
                // 3 and 4 are the long-deprecated groups; 6 and 7 do not exist.
                _ => return Err("a field has a wire type this reader does not know"),
            };
            Ok((tag >> 3, value))
        };
        let result = field();
        if result.is_err() {
            // Nothing after an error can be trusted: stop.
            self.rest = &[];
        }
        Some(result)
    }
}

/// Small `tokenizer.model` files written for tests: of this module's reader, and of tokenizers that read such
/// files.
pub mod fixture {
    pub(crate) fn varint(mut value: u64, out: &mut Vec<u8>) {
        while value >= 0x80 {
            out.push(value as u8 | 0x80);
            value >>= 7;
        }
        out.push(value as u8);
    }

    /// One field with a length-delimited value.
    pub(crate) fn bytes_field(number: u64, value: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        varint(number << 3 | 2, &mut out);
        varint(value.len() as u64, &mut out);
        out.extend_from_slice(value);
        out
    }

    pub(crate) fn varint_field(number: u64, value: u64) -> Vec<u8> {
        let mut out = Vec::new();
        varint(number << 3, &mut out);
        varint(value, &mut out);
        out
    }

    /// A `SentencePiece` message. `kind` None leaves the type field out.
    fn piece(text: &str, score: f32, kind: Option<u64>) -> Vec<u8> {
        let mut out = bytes_field(1, text.as_bytes());
        varint(2 << 3 | 5, &mut out);
        out.extend_from_slice(&score.to_le_bytes());
        if let Some(kind) = kind {
            out.extend(varint_field(3, kind));
        }
        out
    }

    /// The bytes of a `ModelProto` with these pieces `(text, score, type)` (the type field left out for `None`)
    /// and, if given, a `TrainerSpec.model_type`.
    pub fn model_bytes(pieces: &[(&str, f32, Option<u64>)], model_type: Option<u64>) -> Vec<u8> {
        let mut out = Vec::new();
        for &(text, score, kind) in pieces {
            out.extend(bytes_field(1, &piece(text, score, kind)));
        }
        if let Some(model_type) = model_type {
            out.extend(bytes_field(2, &varint_field(3, model_type)));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::{bytes_field, model_bytes, varint, varint_field};
    use super::*;

    fn parse_ok(bytes: &[u8]) -> SentencePieceModel {
        parse(bytes, Path::new("tokenizer.model")).unwrap()
    }

    #[test]
    fn pieces_and_defaults() {
        let bytes = model_bytes(&[("<unk>", 0.0, Some(2)), ("<s>", 0.0, Some(3)), ("\u{2581}a", -1.5, None)], None);
        let model = parse_ok(&bytes);
        assert_eq!(model.pieces.len(), 3);
        assert_eq!(model.pieces[0], Piece { text: "<unk>".into(), score: 0.0, kind: PieceType::Unknown });
        // No type field: NORMAL.
        assert_eq!(model.pieces[2], Piece { text: "\u{2581}a".into(), score: -1.5, kind: PieceType::Normal });
        // No trainer or normalizer spec: unigram, and the three whitespace settings on .
        assert_eq!(model.model_type, ModelType::Unigram);
        assert!(!model.byte_fallback);
        assert_eq!(
            model.whitespace,
            Whitespace { add_dummy_prefix: true, remove_extra_whitespaces: true, escape_whitespaces: true }
        );
    }

    #[test]
    fn byte_is_6_and_unused_is_5() {
        let model = parse_ok(&model_bytes(&[("<0x41>", 0.0, Some(6)), ("x", 0.0, Some(5)), ("y", 0.0, Some(4))], None));
        let kinds: Vec<PieceType> = model.pieces.iter().map(|p| p.kind).collect();
        assert_eq!(kinds, [PieceType::Byte, PieceType::Unused, PieceType::UserDefined]);
        // A type the proto does not define leaves the default.
        assert_eq!(parse_ok(&model_bytes(&[("x", 0.0, Some(9))], None)).pieces[0].kind, PieceType::Normal);
    }

    #[test]
    fn the_specs_and_unknown_fields() {
        let mut bytes = model_bytes(&[("a", 0.0, None)], Some(2));
        // A TrainerSpec with byte_fallback, after an unrelated field (vocab_size, field 4).
        let mut trainer = varint_field(4, 32000);
        trainer.extend(varint_field(35, 1));
        bytes.extend(bytes_field(2, &trainer));
        // A NormalizerSpec that turns two settings off, with a name (field 1) to skip.
        let mut normalizer = bytes_field(1, b"identity");
        normalizer.extend(varint_field(3, 0));
        normalizer.extend(varint_field(4, 0));
        bytes.extend(bytes_field(3, &normalizer));
        // Fields of the outer message that this reader skips: a fixed64 and an unknown message.
        varint(9 << 3 | 1, &mut bytes);
        bytes.extend_from_slice(&[0; 8]);
        bytes.extend(bytes_field(5, b""));
        let model = parse_ok(&bytes);
        // A message that appears twice is merged field by field: the second TrainerSpec names no
        // model_type, so the first one's stays.
        assert_eq!(model.model_type, ModelType::Bpe);
        assert!(model.byte_fallback);
        assert_eq!(
            model.whitespace,
            Whitespace { add_dummy_prefix: false, remove_extra_whitespaces: false, escape_whitespaces: true }
        );
    }

    #[test]
    fn what_is_not_a_model_is_refused() {
        let refused = |bytes: &[u8]| matches!(parse(bytes, Path::new("m")), Err(Error::Malformed { .. }));
        // No pieces, an empty piece text, text that is not UTF-8.
        assert!(refused(b""));
        assert!(refused(&model_bytes(&[("", 0.0, None)], None)));
        assert!(refused(&bytes_field(1, &bytes_field(1, &[0xFF, 0xFE]))));
        // A length that runs past the end, a number that never ends, a wire type that does not exist.
        assert!(refused(&[0x0A, 0x7F, 0x01]));
        assert!(refused(&[0x80; 12]));
        assert!(refused(&[0x0B]));
        // A GGUF file is not one.
        assert!(refused(b"GGUF\x03\x00\x00\x00"));
    }
}
