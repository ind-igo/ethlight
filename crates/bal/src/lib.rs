//! `ethlight-bal`: execution-free EIP-7928 BAL origin and storage engine
//! (`docs/origin-spec.md`).

pub mod codec;
pub mod config;
pub mod trie_upd;

pub use codec::{ContractMeta, PackDepth, PackPtr, SubtreeBlob, SubtreeKey};
pub use config::{NvmeConfig, OriginConfig, PacksConfig, S3Config, StateConfig};
pub use trie_upd::{
    apply_bal, apply_parsed_bal, coalesce_bal, get_leaf, parse_bal, update_trie, BlockTransition,
    CoalescedAccount, StateReader, TrieDelta, TrieError, TrieNodeReader,
};
