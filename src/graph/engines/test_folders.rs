// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Every file and folder below a folder, for the tests of the engines.

use std::path::{Path, PathBuf};

/// Every entry below `folder`, at any depth, folders included.
pub(crate) fn under(folder: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut folders = vec![folder.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).expect("a folder") {
            let path = entry.expect("an entry").path();
            let is_folder = path.is_dir();
            if is_folder {
                folders.push(path.clone());
            }
            found.push(path);
        }
    }
    found
}
