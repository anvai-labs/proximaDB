//! The filter text of a vector search.

/// The conditions of a vector search: each field equals its value.
#[derive(Default)]
pub(crate) struct EqualityFilter {
    pub(crate) equal: std::collections::HashMap<String, proximadb::proto::proximadb_v1::SqlValue>,
    /// One field was to equal two values, so no row matches.
    pub(crate) contradicts_itself: bool,
}

/// Read the filter text of a vector search. The syntax is that of a document
/// filter; of the operators only equality is supported (TD-EMBFILTER-1).
pub(crate) fn equality_filter(
    text: &str,
) -> Result<EqualityFilter, Box<dyn std::error::Error + Send + Sync>> {
    use proximadb::core::search::sql_value_filter::{compare_json_op, sql_value_to_filter_literal};
    use proximadb::proto::proximadb_v1::DocFilterOperator;
    use std::collections::hash_map::Entry;

    let mut filter = EqualityFilter::default();
    let conditions = proximadb::query::federated::parse_document_filter(text)
        .map_err(|error| format!("{error}. A vector search takes only ="))?
        .map(|filter| filter.conditions)
        .unwrap_or_default();
    for condition in conditions {
        let path = condition.path;
        if condition.operator != DocFilterOperator::Eq as i32 || path.contains(['[', '$', '(']) {
            return Err(format!(
                "filter part on `{path}` not supported in a vector search: `{text}` \
                 (supported: field = value, joined with AND)"
            )
            .into());
        }
        let Some(value) = condition.value else {
            continue;
        };
        match filter.equal.entry(path) {
            Entry::Vacant(entry) => {
                entry.insert(value);
            }
            Entry::Occupied(entry) => {
                filter.contradicts_itself |= !compare_json_op(
                    &proximadb::core::search::ComparisonOperator::Equals,
                    &sql_value_to_filter_literal(entry.get()),
                    &sql_value_to_filter_literal(&value),
                );
            }
        }
    }
    Ok(filter)
}
