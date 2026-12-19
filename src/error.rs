//! # Errors
//!
//! One error type for reading model files, and for the libraries built on this one: tokenizers and model code use
//! it too (so it has variants for them), so that an error passes from a file's reader up to a program unchanged.
//! Each variant carries the file it concerns, so a message can always say where the problem is. An error that
//! concerns no file has an empty path, and its message starts without one.
//!
//! When a file breaks a rule of its format, the error is [`Error::RuleViolation`], and its message states the rule
//! ([`crate::rules`]). A user can then see what the format asks for, and a maintainer can tell a broken file apart
//! from a reader bug.

use std::fmt;
use std::path::{Path, PathBuf};

use crate::rules::Rule;

/// Everything that can go wrong reading a model file, and in the libraries built on this one.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A file breaks a rule of its format (or of a model's architecture, in the libraries built on this one).
    #[error("{}breaks the rule {}: {detail}\n  the rule: {}", Prefix(path), rule.id, rule.text)]
    RuleViolation {
        /// The file.
        path: PathBuf,
        /// The rule.
        rule: &'static Rule,
        /// What exactly was wrong, with the values found.
        detail: String,
    },

    /// A file is damaged in a way no single rule names, for example it ends in the middle of a value.
    #[error("{}malformed {format} file: {detail}", Prefix(path))]
    Malformed {
        /// The file.
        path: PathBuf,
        /// The format's id, for example `"gguf"`.
        format: &'static str,
        /// What was wrong.
        detail: String,
    },

    /// The file is valid, but uses something that is not supported (yet). This is different from
    /// [`Error::Malformed`]: the file is not at fault.
    #[error("{}not supported: {detail}", Prefix(path))]
    Unsupported {
        /// The file.
        path: PathBuf,
        /// What is not supported, and why where that helps.
        detail: String,
    },

    /// A text cannot be turned into tokens with this model's vocabulary. Neither the file nor the tokenizer
    /// is at fault: the reference tokenizer has no result for this input either.
    #[error("{}cannot tokenise this text: {detail}", Prefix(path))]
    CannotTokenize {
        /// The file the vocabulary came from.
        path: PathBuf,
        /// Why, with the rule that says so.
        detail: String,
    },

    /// A grammar (GBNF) or a JSON schema for constrained output cannot be used: it is not well formed, it is one
    /// the grammar engine refuses, or a token was given that the grammar does not allow.
    #[error("grammar: {detail}")]
    Grammar {
        /// What is wrong, with what was expected where that helps.
        detail: String,
    },

    /// The file is not in any format this library recognises.
    #[error("{}unrecognised format: {detail}", Prefix(path))]
    UnknownFormat {
        /// The file.
        path: PathBuf,
        /// What was found instead.
        detail: String,
    },

    /// A tensor the caller needs is not in the file.
    #[error("{}no tensor named {name:?}", Prefix(path))]
    MissingTensor {
        /// The file.
        path: PathBuf,
        /// The tensor name that was looked for.
        name: String,
    },

    /// A JSON file (a safetensors header, `config.json`, ...) is not valid JSON, or not the shape
    /// expected.
    #[error("{}invalid JSON: {detail}", Prefix(path))]
    Json {
        /// The file.
        path: PathBuf,
        /// The parser's message.
        detail: String,
    },

    /// Reading a file failed.
    #[error("{}{source}", Prefix(path))]
    Io {
        /// The file.
        path: PathBuf,
        /// The operating-system error.
        #[source]
        source: std::io::Error,
    },

    /// A memory operation failed (from tensmem).
    #[error(transparent)]
    Mem(#[from] tensmem::MemError),
}

/// tensmath's one error, for arithmetic it does not have, is [`Error::Unsupported`] here: the same message, with
/// no path (the arithmetic does not know which file its bytes came from; a caller that does should say).
impl From<tensmath::Error> for Error {
    fn from(error: tensmath::Error) -> Self {
        match error {
            tensmath::Error::Unsupported { detail } => Error::Unsupported { path: PathBuf::new(), detail },
            // tensmath's error is non-exhaustive: one it gains later is reported in its own words.
            other => Error::Unsupported { path: PathBuf::new(), detail: other.to_string() },
        }
    }
}

/// tensmath-cuda's error is this library's: a call its kernels do not take as [`Error::Unsupported`] with no path
/// (the kernels do not know which file their bytes came from), and the GPU's own failures (out of memory, the
/// driver) as tensmem words them ([`Error::Mem`]), the GPU named as a device.
#[cfg(feature = "cuda")]
impl From<tensmath_cuda::Error> for Error {
    fn from(error: tensmath_cuda::Error) -> Self {
        match error {
            tensmath_cuda::Error::Unsupported { detail } => Error::Unsupported { path: PathBuf::new(), detail },
            other => Error::Mem(other.into()),
        }
    }
}

/// tensmath-metal's error is this library's, as tensmath-cuda's is: a call its kernels do not take (or sizes that do
/// not fit) as [`Error::Unsupported`] with no path, and the GPU's own failures as tensmem words them
/// ([`Error::Mem`]), the GPU named `metal:0`.
#[cfg(feature = "metal")]
impl From<tensmath_metal::Error> for Error {
    fn from(error: tensmath_metal::Error) -> Self {
        use tensmath_metal::Error as E;
        use tensmem::{DeviceId, DeviceKind, MemError};
        let device = DeviceId::new(DeviceKind::Metal, 0);
        match error {
            E::Unsupported { detail } | E::Shape(detail) => Error::Unsupported { path: PathBuf::new(), detail },
            E::OutOfBounds { offset, len, size } => Error::Mem(MemError::OutOfBounds { offset, len, size }),
            E::NoDevice(reason) => Error::Mem(MemError::DeviceUnavailable { device, reason }),
            E::Compile(message) => Error::Mem(MemError::Driver { device, call: "compiling the kernels", message }),
            E::Metal(message) => Error::Mem(MemError::Driver { device, call: "running the kernels", message }),
            other => Error::Unsupported { path: PathBuf::new(), detail: other.to_string() },
        }
    }
}

/// Shorthand for `Result<T, Error>`.
pub type Result<T> = std::result::Result<T, Error>;

/// The start of a message: `<path>: `, or nothing for an error that concerns no file.
struct Prefix<'a>(&'a Path);

impl fmt::Display for Prefix<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.as_os_str().is_empty() { Ok(()) } else { write!(f, "{}: ", self.0.display()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_message_names_the_file_only_when_there_is_one() {
        let with = Error::Unsupported { path: "model.gguf".into(), detail: "x".into() };
        assert_eq!(with.to_string(), "model.gguf: not supported: x");
        let without = Error::Unsupported { path: PathBuf::new(), detail: "x".into() };
        assert_eq!(without.to_string(), "not supported: x");
        // tensmath's error keeps its words.
        let math = tensmath::Error::Unsupported { detail: "x".into() };
        assert_eq!(Error::from(math.clone()).to_string(), math.to_string());
    }
}
