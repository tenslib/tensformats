//! # The formats' rules, as this library checks them
//!
//! A model file is only safe to read, and only means what its writer meant, when it keeps its format's rules: the
//! magic bytes are there, every length fits in the file, the tensors lie where the header says. Each rule a reader
//! checks is a [`Rule`] here, with a name, a sentence that states it, and what a strict read does when a file
//! breaks it. An error for a broken rule carries the rule ([`Error::RuleViolation`](crate::Error::RuleViolation)),
//! and so does a warning ([`Warning::rule`](crate::canonical::Warning::rule) is its `id`).
//!
//! ```text
//!   reader --(rule, does it hold?)--> Checker --+-- holds: read on
//!                                              +-- broken, and the rule or the policy says reject: Err(RuleViolation)
//!                                              +-- broken otherwise: a Warning, and the reader's fallback
//! ```
//!
//! The rules are the formats' own (GGUF's as its reference reader enforces them, safetensors' as its reference
//! implementation does) and a few of this library's, which their text marks. [`ALL`] lists them.

/// What a strict read does with a file that breaks a rule. A lenient read ([`ReadPolicy::Lenient`]) warns for
/// both, where the reader can go on at all: where it cannot (a length that does not fit in the file, a size that
/// overflows), it refuses the file as a strict read does.
///
/// [`ReadPolicy::Lenient`]: crate::policy::ReadPolicy::Lenient
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OnFail {
    /// The file is refused.
    Reject,
    /// The file is read, and the caller is told.
    Warn,
}

/// One rule of a file format.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Rule {
    /// The rule's name: the format, then what it is about (`gguf-offset-aligned`). A name keeps its meaning from
    /// one version of this library to the next, so a program may match on it.
    pub id: &'static str,
    /// The rule, in a sentence.
    pub text: &'static str,
    /// What a strict read does when a file breaks it.
    pub on_fail: OnFail,
}

macro_rules! rules {
    ($($(#[$doc:meta])* $name:ident = $id:literal, $on_fail:ident, $text:literal;)*) => {
        $(
            $(#[$doc])*
            pub static $name: Rule = Rule { id: $id, text: $text, on_fail: OnFail::$on_fail };
        )*

        /// Every rule this library checks, GGUF's first.
        pub static ALL: &[&Rule] = &[$(&$name),*];
    };
}

rules! {
    /// GGUF: the magic bytes.
    GGUF_MAGIC = "gguf-magic", Reject,
        "the file begins with the four bytes \"GGUF\"";
    /// GGUF: the version. (The warning for a big-endian file, whose version is read the other way round, carries
    /// this rule's name too.)
    GGUF_VERSION = "gguf-version", Reject,
        "the version is 2 or 3 (version 1 has 32-bit counts and no reader today)";
    /// GGUF: counts and lengths.
    GGUF_LENGTH_FITS = "gguf-length-fits", Reject,
        "every count and length fits in what is left of the file";
    /// GGUF: metadata value types.
    GGUF_VALUE_TYPE = "gguf-value-type", Reject,
        "a metadata value's type, and an array's element type, is one of GGUF's 13 value types";
    /// GGUF: arrays of arrays.
    GGUF_NO_NESTED_ARRAYS = "gguf-no-nested-arrays", Reject,
        "an array's elements are not arrays themselves (ggml refuses them)";
    /// GGUF: names appear once.
    GGUF_UNIQUE_NAMES = "gguf-unique-names", Reject,
        "no metadata key and no tensor name appears twice";
    /// GGUF: no NUL byte in names (llama.cpp's reader refuses one).
    GGUF_NO_NUL_IN_NAMES = "gguf-no-nul-in-names", Reject,
        "no metadata key and no tensor name contains the byte 0 (a string value may)";
    /// GGUF: BOOL values.
    GGUF_BOOL = "gguf-bool", Reject,
        "a BOOL value is the byte 0 or 1";
    /// GGUF: `general.alignment`.
    GGUF_ALIGNMENT = "gguf-alignment", Reject,
        "general.alignment, when present, is a UINT32 and a power of two";
    /// GGUF: `general.alignment` as writers should choose it.
    GGUF_ALIGNMENT_OF_8 = "gguf-alignment-of-8", Warn,
        "general.alignment is a multiple of 8";
    /// GGUF: the length of a tensor's name.
    GGUF_NAME_LENGTH = "gguf-name-length", Reject,
        "a tensor's name is shorter than 64 bytes (ggml's limit)";
    /// GGUF: a tensor's dimensions.
    GGUF_DIMENSIONS = "gguf-dimensions", Reject,
        "a tensor has at most 4 dimensions (ggml's limit), and its element count and byte size fit in a signed \
         64-bit number";
    /// GGUF: what a lenient read still refuses. This library's own limits, beyond the format's.
    GGUF_LENIENT_LIMITS = "gguf-lenient-limits", Reject,
        "even a lenient read takes tensor names of at most 1024 bytes, at most 8 dimensions, and arrays inside \
         arrays at most 8 deep (this library's own limits)";
    /// GGUF: scalars.
    GGUF_NO_ZERO_DIMENSIONS = "gguf-no-zero-dimensions", Reject,
        "a tensor has at least one dimension (a scalar is stored as one dimension of size 1)";
    /// GGUF: a tensor's type code.
    GGUF_TENSOR_TYPE = "gguf-tensor-type", Reject,
        "a tensor's type code is one that ggml has, and not one it has removed";
    /// GGUF: block formats.
    GGUF_WHOLE_BLOCKS = "gguf-whole-blocks", Reject,
        "the innermost dimension of a tensor in a block format is a whole number of blocks";
    /// GGUF: a tensor's offset.
    GGUF_OFFSET_ALIGNED = "gguf-offset-aligned", Reject,
        "every tensor's offset is a multiple of the file's alignment";
    /// GGUF: the order of the tensors' data.
    GGUF_OFFSETS_IN_ORDER = "gguf-offsets-in-order", Reject,
        "the tensors' data lies in the order of their entries, each straight after the one before, padded to the \
         alignment (ggml requires it)";
    /// GGUF: the data lies in the file.
    GGUF_DATA_IN_FILE = "gguf-data-in-file", Reject,
        "the data section begins inside the file, and every tensor's bytes lie inside it";
    /// GGUF: padding.
    GGUF_ZERO_PADDING = "gguf-zero-padding", Warn,
        "padding bytes are zero";
    /// GGUF: the general keys.
    GGUF_GENERAL_KEYS = "gguf-general-keys", Warn,
        "general.architecture is present, and general.quantization_version when a tensor is quantised";
    /// GGUF: a tensor's original shape, a convention of this library's.
    GGUF_ORIG_SHAPE = "gguf-orig-shape", Warn,
        "the key \"<tensor name>.orig_shape\", when present, is an array of integers whose product is the tensor's \
         element count (this library's own convention, for shapes GGUF cannot store)";

    /// safetensors: the length before the header.
    ST_LENGTH_PREFIX = "safetensors-length-prefix", Reject,
        "the file is at least 8 bytes long: the header's length comes first";
    /// safetensors: the header's size.
    ST_HEADER_LIMIT = "safetensors-header-limit", Reject,
        "the header is at most 100,000,000 bytes long";
    /// safetensors: a limit the caller raised.
    ST_RAISED_LIMIT = "safetensors-raised-limit", Warn,
        "a header above 100,000,000 bytes is read only when the caller raises the limit; other readers refuse it";
    /// safetensors: the header lies in the file.
    ST_HEADER_IN_FILE = "safetensors-header-in-file", Reject,
        "the header lies inside the file";
    /// safetensors: the header's length as writers should choose it.
    ST_HEADER_ALIGNED = "safetensors-header-aligned", Warn,
        "the header's length is a multiple of 8, so that the data after it is aligned";
    /// safetensors: the header is JSON.
    ST_HEADER_JSON = "safetensors-header-json", Reject,
        "the header is UTF-8 text and a JSON object of the format's shape";
    /// safetensors: the header's first byte.
    ST_HEADER_BRACE = "safetensors-header-brace", Reject,
        "the header begins with \"{\"";
    /// safetensors: what follows the header's JSON.
    ST_HEADER_PADDING = "safetensors-header-padding", Warn,
        "only spaces follow the header's JSON value";
    /// safetensors: keys appear once.
    ST_UNIQUE_KEYS = "safetensors-unique-keys", Reject,
        "no key appears twice in an object of the header";
    /// safetensors: dtype names. A name this library does not know is reported as not supported
    /// ([`Error::Unsupported`](crate::Error::Unsupported)), not as this rule broken: newer writers add names. The
    /// rule's name goes with the warning for a dtype whose layout is not settled.
    ST_DTYPE = "safetensors-dtype", Reject,
        "a tensor's dtype is one of the format's names";
    /// safetensors: `__metadata__`.
    ST_METADATA_STRINGS = "safetensors-metadata-strings", Reject,
        "__metadata__ is an object whose values are strings (or null, for none)";
    /// safetensors: a tensor's byte range.
    ST_RANGE_ORDERED = "safetensors-range-ordered", Reject,
        "a tensor's data does not end before it begins";
    /// safetensors: sizes fit.
    ST_SIZE_FITS = "safetensors-size-fits", Reject,
        "shape products and byte sizes do not overflow";
    /// safetensors: whole bytes.
    ST_WHOLE_BYTES = "safetensors-whole-bytes", Reject,
        "a tensor's elements make a whole number of bytes";
    /// safetensors: a tensor's size.
    ST_SIZE_MATCHES = "safetensors-size-matches", Reject,
        "a tensor's byte range is exactly as long as its shape and dtype say";
    /// safetensors: the data is covered exactly.
    ST_DATA_TILES = "safetensors-data-tiles", Reject,
        "the tensors' byte ranges, taken in order, cover the data exactly: inside it, no holes, no overlaps";
    /// safetensors: the end of the file.
    ST_NO_TRAILING_BYTES = "safetensors-no-trailing-bytes", Reject,
        "the file ends where the last tensor's data ends";
}

/// The rule named `id`, if this library has one.
pub fn by_id(id: &str) -> Option<&'static Rule> {
    ALL.iter().copied().find(|rule| rule.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_and_say_their_format() {
        let mut seen = std::collections::HashSet::new();
        for rule in ALL {
            assert!(seen.insert(rule.id), "{} is there twice", rule.id);
            assert!(rule.id.starts_with("gguf-") || rule.id.starts_with("safetensors-"), "{}", rule.id);
            assert!(!rule.text.is_empty() && !rule.text.ends_with('.'), "{}: {:?}", rule.id, rule.text);
            assert!(std::ptr::eq(by_id(rule.id).unwrap(), *rule));
        }
        assert!(by_id("gguf-no-such-rule").is_none());
    }
}
