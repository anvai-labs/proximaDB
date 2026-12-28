// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! The error of a start that finds WAL files it cannot read (TD-WAL-7).

/// What an operator can do about a file of the WAL that cannot be read.
pub(super) const UNREADABLE_WAL_PAGE: &str = proximadb_storage_ports::UNREADABLE_WAL_PAGE;

/// One batch file of a collection's WAL that recovery could not read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnreadableWalFile {
    /// The file's whole path or object key, with its scheme.
    pub file: String,
    pub collection_id: String,
    /// `None` when the catalog has no such collection.
    pub collection_name: Option<String>,
    /// `None` when the catalog names no owner, or several.
    pub tenant: Option<String>,
    pub cause: String,
}

/// Every such file that was found. Recovery reads all files of a collection before it
/// changes anything of it, so these collections are as they were.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub struct UnreadableWalFiles(pub Vec<UnreadableWalFile>);

impl std::fmt::Display for UnreadableWalFiles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "{} WAL file(s) cannot be read. These files and the data of their collections were \
             not changed.",
            self.0.len()
        )?;
        for unreadable in &self.0 {
            writeln!(
                f,
                "  {}: collection '{}' (id {}), tenant '{}': {}",
                unreadable.file,
                unreadable.collection_name.as_deref().unwrap_or("unknown"),
                unreadable.collection_id,
                unreadable.tenant.as_deref().unwrap_or("unknown"),
                unreadable.cause
            )?;
        }
        write!(
            f,
            "They hold acknowledged writes: do not delete them. What to do: {UNREADABLE_WAL_PAGE}"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_text_names_every_file_with_its_collection_and_tenant() {
        let file = |file: &str, name: Option<&str>, tenant: Option<&str>| UnreadableWalFile {
            file: file.to_string(),
            collection_id: "42".to_string(),
            collection_name: name.map(str::to_string),
            tenant: tenant.map(str::to_string),
            cause: "truncated".to_string(),
        };
        let text = UnreadableWalFiles(vec![
            file("s3://b/42/wal/a.bcwal", Some("docs"), Some("acme")),
            file("file:///d/42/wal/b.bcwal", None, None),
        ])
        .to_string();
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 4, "{text}");
        assert!(lines[0].starts_with("2 WAL file(s) cannot be read."));
        assert_eq!(
            lines[1..3],
            [
                "  s3://b/42/wal/a.bcwal: collection 'docs' (id 42), tenant 'acme': truncated",
                "  file:///d/42/wal/b.bcwal: collection 'unknown' (id 42), tenant 'unknown': \
                 truncated",
            ]
        );
        assert!(lines[3].ends_with("docs/04-operations/unreadable-wal.md"));
    }
}
