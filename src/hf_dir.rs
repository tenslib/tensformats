//! # Hugging Face model directories
//!
//! A model on the Hugging Face Hub is a directory, not one file:
//!
//! ```text
//!   my-model/
//!     config.json                          architecture and hyperparameters
//!     generation_config.json               sampling defaults (optional)
//!     tokenizer.json                       the tokenizer (or tokenizer.model, a SentencePiece file)
//!     tokenizer_config.json                special tokens, chat template (optional)
//!     model.safetensors                    the weights, in one file ...
//!     model.safetensors.index.json         ... or split into shards listed by this index
//!     model-00001-of-00002.safetensors
//!     model-00002-of-00002.safetensors
//! ```
//!
//! [`HfDirectory::open`] finds these files. [`HfDirectory::read_weights`] reads every safetensors shard
//! with the safetensors reader and checks the result against the index.
//!
//! The index is a convention of transformers and huggingface_hub, not part of the safetensors format: it is read
//! here as their documentation describes it.
//!
//! The config files are only located and parsed as JSON here. What their fields mean belongs to the code that uses
//! them: a model's architecture for config.json, a tokenizer for the tokenizer files, a sampler for
//! generation_config.json.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use crate::canonical::{CanonicalFile, CanonicalTensor, Warning};
use crate::error::{Error, Result};
use crate::policy::ReadOptions;
use crate::safetensors;

/// The largest index file accepted, in bytes.
///
/// DECISION: 512 MiB. Real indexes are a few megabytes; the limit only refuses a file that would exhaust memory.
pub const MAX_INDEX_BYTES: u64 = 512 * 1024 * 1024;

/// The largest JSON config file accepted, in bytes.
///
/// DECISION: config.json and generation_config.json are a few kilobytes. 64 MiB leaves plenty of room
/// while refusing a file that would only exhaust memory. tokenizer.json can be far larger (tens of
/// megabytes), so it is not read here at all.
pub const MAX_CONFIG_BYTES: u64 = 64 * 1024 * 1024;

/// The files of a Hugging Face model directory.
#[derive(Debug, Clone)]
pub struct HfDirectory {
    /// The directory.
    pub root: PathBuf,
    /// `config.json`, parsed. Required: without it the model's architecture is unknown.
    pub config: serde_json::Value,
    /// `generation_config.json`, parsed, if present.
    pub generation_config: Option<serde_json::Value>,
    /// The safetensors files holding the weights, in the order they will be read.
    pub weight_files: Vec<PathBuf>,
    /// The shard index, if the weights are sharded.
    pub index: Option<ShardIndex>,
    /// `tokenizer.json`, if present.
    pub tokenizer_json: Option<PathBuf>,
    /// `tokenizer.model` (SentencePiece), if present.
    pub tokenizer_model: Option<PathBuf>,
    /// `tokenizer_config.json`, if present.
    pub tokenizer_config: Option<PathBuf>,
}

/// A `<prefix>.safetensors.index.json` file: which shard holds each tensor.
#[derive(Debug, Clone)]
pub struct ShardIndex {
    /// The index file.
    pub path: PathBuf,
    /// Its `metadata` object, for example `{"total_size": 16060522496}`.
    pub metadata: serde_json::Map<String, serde_json::Value>,
    /// Tensor name to shard file name.
    pub weight_map: HashMap<String, String>,
}

/// All the tensors of a sharded checkpoint, read.
#[derive(Debug, Clone)]
pub struct ShardedWeights {
    /// One canonical file per shard, in [`HfDirectory::weight_files`] order.
    pub files: Vec<CanonicalFile>,
    /// Warnings about the set as a whole (each file also has its own, in its provenance).
    pub warnings: Vec<Warning>,
    by_name: HashMap<String, (usize, usize)>,
}

impl ShardedWeights {
    /// The tensor called `name`, from whichever shard holds it.
    pub fn tensor(&self, name: &str) -> Option<&CanonicalTensor> {
        let &(file, index) = self.by_name.get(name)?;
        // `files` is public: a caller that changed it gets `None`, not a panic or another tensor.
        self.files.get(file)?.tensors.get(index).filter(|tensor| tensor.name == name)
    }

    /// Every tensor, shard by shard.
    pub fn tensors(&self) -> impl Iterator<Item = &CanonicalTensor> {
        self.files.iter().flat_map(|f| &f.tensors)
    }

    /// The number of tensors across all shards.
    pub fn len(&self) -> usize {
        self.by_name.len()
    }

    /// True if there are no tensors.
    pub fn is_empty(&self) -> bool {
        self.by_name.is_empty()
    }
}

impl HfDirectory {
    /// Finds the files of the model directory `root`.
    ///
    /// # Errors
    ///
    /// - [`Error::Io`] if `config.json` cannot be read, or the directory cannot be listed.
    /// - [`Error::Json`] if `config.json`, `generation_config.json` or the index is not valid JSON.
    /// - [`Error::Unsupported`] if there are no safetensors weights (for example, only PyTorch `.bin`
    ///   files), or a JSON file is over its size cap.
    /// - [`Error::Malformed`] if the index names a shard outside the directory.
    pub fn open(root: &Path) -> Result<Self> {
        let config = read_json(&root.join("config.json"), MAX_CONFIG_BYTES)?;
        let generation_path = root.join("generation_config.json");
        let generation_config =
            if generation_path.is_file() { Some(read_json(&generation_path, MAX_CONFIG_BYTES)?) } else { None };

        let mut names: Vec<String> = std::fs::read_dir(root)
            .map_err(|source| Error::Io { path: root.to_path_buf(), source })?
            .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
            .collect();
        names.sort();

        let index_name = names.iter().find(|n| n.ends_with(".safetensors.index.json")).cloned();
        let (index, weight_files) = match index_name {
            Some(index_name) => {
                let index = ShardIndex::read(&root.join(index_name))?;
                // A shard is listed once for each of its tensors, so the unique names, sorted, are the files to read.
                let shards: BTreeSet<&String> = index.weight_map.values().collect();
                let files = shards.into_iter().map(|s| root.join(s)).collect();
                (Some(index), files)
            }
            None => {
                let files: Vec<PathBuf> =
                    names.iter().filter(|n| n.ends_with(".safetensors")).map(|n| root.join(n)).collect();
                (None, files)
            }
        };
        if weight_files.is_empty() {
            let pytorch = names.iter().any(|n| n.ends_with(".bin") || n.ends_with(".pt") || n.ends_with(".pth"));
            return Err(Error::Unsupported {
                path: root.to_path_buf(),
                detail: if pytorch {
                    "the directory has PyTorch weights but no safetensors weights; pickle files are not read, as \
                     loading one can execute code"
                        .into()
                } else {
                    "the directory has no .safetensors weights".into()
                },
            });
        }

        let optional = |name: &str| Some(root.join(name)).filter(|p| p.is_file());
        Ok(HfDirectory {
            root: root.to_path_buf(),
            config,
            generation_config,
            weight_files,
            index,
            tokenizer_json: optional("tokenizer.json"),
            tokenizer_model: optional("tokenizer.model"),
            tokenizer_config: optional("tokenizer_config.json"),
        })
    }

    /// Reads every weight file and indexes the tensors by name.
    ///
    /// # Errors
    ///
    /// - Any error of [`safetensors::read_file`].
    /// - [`Error::Malformed`] if two shards hold a tensor with the same name.
    pub fn read_weights(&self, options: &ReadOptions) -> Result<ShardedWeights> {
        let mut files = Vec::with_capacity(self.weight_files.len());
        let mut by_name = HashMap::new();
        let mut warnings = Vec::new();
        for (file_index, path) in self.weight_files.iter().enumerate() {
            let file = safetensors::read_file(path, options)?;
            let shard_name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            for (tensor_index, tensor) in file.tensors.iter().enumerate() {
                if by_name.insert(tensor.name.clone(), (file_index, tensor_index)).is_some() {
                    return Err(Error::Malformed {
                        path: path.clone(),
                        format: "safetensors",
                        detail: format!("tensor {:?} is in more than one shard", tensor.name),
                    });
                }
                // The index should name the shard the tensor was found in.
                if let Some(index) = &self.index {
                    match index.weight_map.get(&tensor.name) {
                        Some(listed) if listed == shard_name => {}
                        Some(listed) => warnings.push(Warning {
                            rule: None,
                            message: format!("{:?} is in {shard_name}, but the index lists {listed}", tensor.name),
                        }),
                        None => warnings.push(Warning {
                            rule: None,
                            message: format!("{:?} is in {shard_name}, but the index does not list it", tensor.name),
                        }),
                    }
                }
            }
            files.push(file);
        }
        if let Some(index) = &self.index {
            for name in index.weight_map.keys().filter(|n| !by_name.contains_key(*n)) {
                warnings
                    .push(Warning { rule: None, message: format!("the index lists {name:?}, but no shard has it") });
            }
        }
        Ok(ShardedWeights { files, warnings, by_name })
    }
}

impl ShardIndex {
    /// Reads and checks an index file.
    ///
    /// # Errors
    ///
    /// [`Error::Io`], [`Error::Json`] or [`Error::Unsupported`] (over the size cap) as for
    /// [`HfDirectory::open`], and [`Error::Malformed`] if a shard name is not a plain file name.
    pub fn read(path: &Path) -> Result<Self> {
        let value = read_json(path, MAX_INDEX_BYTES)?;
        let bad = |detail: String| Error::Malformed { path: path.to_path_buf(), format: "safetensors index", detail };
        let object = value.as_object().ok_or_else(|| bad("the index is not a JSON object".into()))?;
        let metadata = match object.get("metadata") {
            Some(serde_json::Value::Object(m)) => m.clone(),
            None => serde_json::Map::new(),
            Some(_) => return Err(bad("\"metadata\" is not an object".into())),
        };
        let map = object
            .get("weight_map")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| bad("there is no \"weight_map\" object".into()))?;

        let mut weight_map = HashMap::with_capacity(map.len());
        for (tensor, shard) in map {
            let shard = shard.as_str().ok_or_else(|| bad(format!("the shard of {tensor:?} is not a string")))?;
            // DECISION: a shard must be a plain file name in the same directory. The index comes from
            // the internet, and a name such as "../../x" would make us open files outside the model
            // directory.
            let plain = !shard.is_empty() && Path::new(shard).file_name().is_some_and(|n| n == shard);
            if !plain || shard == ".." {
                return Err(bad(format!("the shard name {shard:?} of {tensor:?} is not a plain file name")));
            }
            weight_map.insert(tensor.clone(), shard.to_string());
        }
        Ok(ShardIndex { path: path.to_path_buf(), metadata, weight_map })
    }
}

/// Reads a JSON file of at most `max_bytes` bytes (a directory's config files: [`MAX_CONFIG_BYTES`] for most).
///
/// # Errors
///
/// [`Error::Io`] when the file cannot be read, [`Error::Unsupported`] when it is larger than `max_bytes`, and
/// [`Error::Json`] when it is not JSON.
pub fn read_json(path: &Path, max_bytes: u64) -> Result<serde_json::Value> {
    let text = crate::read_at_most(path, max_bytes)?.ok_or_else(|| Error::Unsupported {
        path: path.to_path_buf(),
        detail: format!("the file is over the {max_bytes}-byte limit for this kind of file"),
    })?;
    serde_json::from_slice(&text).map_err(|e| Error::Json { path: path.to_path_buf(), detail: e.to_string() })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tensformats-hf-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn safetensors(name: &str, value: f32) -> Vec<u8> {
        let header = format!(r#"{{"{name}":{{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}}}"#);
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header.as_bytes());
        out.extend(value.to_le_bytes());
        out
    }

    #[test]
    fn reads_a_sharded_directory() {
        let dir = temp_dir("sharded");
        std::fs::write(dir.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
        std::fs::write(dir.join("a.safetensors"), safetensors("x", 1.0)).unwrap();
        std::fs::write(dir.join("b.safetensors"), safetensors("y", 2.0)).unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"metadata":{"total_size":8},"weight_map":{"x":"a.safetensors","y":"a.safetensors"}}"#,
        )
        .unwrap();

        let hf = HfDirectory::open(&dir).unwrap();
        assert_eq!(hf.config["model_type"], "llama");
        // The index names only a.safetensors, so b.safetensors is not read, and "y" is reported missing.
        assert_eq!(hf.weight_files, vec![dir.join("a.safetensors")]);
        let weights = hf.read_weights(&ReadOptions::default()).unwrap();
        assert!(weights.tensor("x").is_some());
        assert!(weights.warnings.iter().any(|w| w.message.contains("\"y\"")));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn shard_names_are_confined_to_the_directory() {
        let dir = temp_dir("confine");
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{"x":"../evil.safetensors"}}"#)
            .unwrap();
        assert!(matches!(HfDirectory::open(&dir), Err(Error::Malformed { .. })));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
