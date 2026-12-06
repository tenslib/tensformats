//! # Read policy: strict or lenient
//!
//! Files in the wild break their formats' rules in small ways: a tool pads a header with the wrong byte, leaves out
//! a recommended key, writes a name longer than the reference reader takes. A caller chooses how to treat them with
//! a [`ReadPolicy`]: strict (the default) refuses what the format says to refuse; lenient reads what it still can
//! and warns.
//!
//! Every reader reports each rule it checks to a `Checker` (private to the crate), which decides from the policy
//! and the rule ([`Rule::on_fail`](crate::rules::Rule::on_fail)) whether a broken rule stops the read or becomes a
//! warning:
//!
//! | how the rule is checked | strict (default) | lenient |
//! |---|---|---|
//! | `require` | error | error |
//! | `check`, a rule that rejects | error | warning |
//! | `check`, a rule that warns | warning | warning |
//!
//! `require` is for what the reader cannot work without: where the bytes are, how big they are, and anything else
//! where carrying on would read the wrong memory or overflow. `check` is for everything else. So a lenient read
//! still refuses some files, with the same error as a strict one: which, depends on what was found, not on the rule
//! alone (a tensor with five dimensions is read leniently with a warning; one whose size overflows is refused, under
//! the same rule).

use std::path::{Path, PathBuf};

use crate::canonical::Warning;
use crate::error::{Error, Result};
use crate::rules::{OnFail, Rule};

/// How strictly to apply the formats' rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ReadPolicy {
    /// Refuse a file that breaks a rule that says to. The default.
    #[default]
    Strict,
    /// Accept files that break such rules, where the reader can still make sense of them, and warn instead. For
    /// files written by tools that do not follow a format exactly.
    Lenient,
}

/// Options that every reader accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadOptions {
    /// Strict or lenient.
    pub policy: ReadPolicy,
    /// The largest safetensors header to accept, in bytes: [`SAFETENSORS_HEADER_LIMIT`] by default, the format's
    /// own limit. Raising it only has an effect under the lenient policy.
    pub max_safetensors_header: u64,
}

/// The largest header the safetensors format allows, in bytes.
pub const SAFETENSORS_HEADER_LIMIT: u64 = 100_000_000;

impl Default for ReadOptions {
    fn default() -> Self {
        ReadOptions { policy: ReadPolicy::Strict, max_safetensors_header: SAFETENSORS_HEADER_LIMIT }
    }
}

/// Applies the read policy to rule checks, and collects the warnings.
#[derive(Debug)]
pub(crate) struct Checker {
    policy: ReadPolicy,
    path: PathBuf,
    warnings: Vec<Warning>,
}

impl Checker {
    /// A checker for reading `path` under `policy`.
    pub fn new(path: &Path, policy: ReadPolicy) -> Self {
        Checker { policy, path: path.to_path_buf(), warnings: Vec::new() }
    }

    /// The policy in force.
    pub fn policy(&self) -> ReadPolicy {
        self.policy
    }

    /// Fails with a [`Error::RuleViolation`] for `rule` unless `ok`, whatever the policy. `detail` is only called
    /// when the rule is broken, so it may format values freely.
    pub fn require(&self, rule: &'static Rule, ok: bool, detail: impl FnOnce() -> String) -> Result<()> {
        if ok { Ok(()) } else { Err(self.violation(rule, detail())) }
    }

    /// Checks `rule`. If it is broken, either fails or records a warning, following the table in the module header.
    /// Returns `Ok(true)` if the rule held and `Ok(false)` if it was broken but the read goes on, so the caller can
    /// apply its fallback.
    pub fn check(&mut self, rule: &'static Rule, ok: bool, detail: impl FnOnce() -> String) -> Result<bool> {
        if ok {
            return Ok(true);
        }
        let rejects = rule.on_fail == OnFail::Reject;
        if rejects && self.policy == ReadPolicy::Strict {
            return Err(self.violation(rule, detail()));
        }
        let mut message = detail();
        if rejects {
            message.push_str(" (accepted because the read is lenient)");
        }
        self.warnings.push(Warning { rule: Some(rule.id), message });
        Ok(false)
    }

    /// Records a warning that is not a broken rule (a format whose layout is not settled, a big-endian file); `rule`
    /// names the rule it belongs with, if any.
    pub fn warn(&mut self, rule: Option<&'static Rule>, message: String) {
        self.warnings.push(Warning { rule: rule.map(|rule| rule.id), message });
    }

    /// The error for a broken rule.
    pub fn violation(&self, rule: &'static Rule, detail: String) -> Error {
        Error::RuleViolation { path: self.path.clone(), rule, detail }
    }

    /// A [`Error::Malformed`] for this file.
    pub fn malformed(&self, format: &'static str, detail: String) -> Error {
        Error::Malformed { path: self.path.clone(), format, detail }
    }

    /// A [`Error::Unsupported`] for this file.
    pub fn unsupported(&self, detail: String) -> Error {
        Error::Unsupported { path: self.path.clone(), detail }
    }

    /// Ends the read and returns the warnings collected.
    pub fn into_warnings(self) -> Vec<Warning> {
        self.warnings
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rules;

    #[test]
    fn strict_rejects_and_lenient_warns() {
        let path = Path::new("x.gguf");
        let mut strict = Checker::new(path, ReadPolicy::Strict);
        assert!(strict.check(&rules::GGUF_OFFSET_ALIGNED, false, || "offset 3".into()).is_err());
        assert!(!strict.check(&rules::GGUF_ZERO_PADDING, false, || "padding".into()).unwrap());

        let mut lenient = Checker::new(path, ReadPolicy::Lenient);
        assert!(!lenient.check(&rules::GGUF_OFFSET_ALIGNED, false, || "offset 3".into()).unwrap());
        assert!(lenient.require(&rules::GGUF_DATA_IN_FILE, false, || "past the end".into()).is_err());
        let warnings = lenient.into_warnings();
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].rule, Some("gguf-offset-aligned"));
        assert!(warnings[0].message.contains("lenient"));
    }

    #[test]
    fn violation_messages_state_the_rule() {
        let checker = Checker::new(Path::new("m.safetensors"), ReadPolicy::Strict);
        let text = checker.violation(&rules::ST_DATA_TILES, "hole at byte 8".into()).to_string();
        assert!(text.starts_with("m.safetensors: breaks the rule safetensors-data-tiles: hole at byte 8"), "{text}");
        assert!(text.contains("no holes, no overlaps"), "the rule is stated: {text}");
    }
}
