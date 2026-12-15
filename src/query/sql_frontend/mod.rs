//! SQL frontend module - converts external SQL to internal AST

pub(crate) mod admission;
pub mod lowering;
pub mod parser;

#[cfg(test)]
mod tests;

pub use parser::SqlFrontendParser;
pub use parser::parse_explain_kind;
pub use parser::parse_select_aliases;
pub use parser::validate_single_statement;
