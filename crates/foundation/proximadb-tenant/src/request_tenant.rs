// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! Who a path that creates a collection or a catalog row acts for
//! (TD-METERDIR-1 step 14).
//!
//! A collection created with no tenant is owned by the default tenant: only the
//! default tenant can read it, and its storage and requests are billed to
//! nobody. So every creation path has to say which tenant asked for the row.
//! That answer has three states, and the difference between the last two is
//! the point of this module:
//!
//! * the request **named** a tenant: it is recorded as the owner;
//! * the request is the **default tenant's**: some paths leave the default
//!   tenant unnamed by convention (a bare document-collection or graph key), so
//!   the row is created exactly as before, with no owner recorded;
//! * the path **could not learn a tenant**: on a multi-tenant server that is
//!   refused, with one error that names the fix
//!   ([`OwnerlessCreateRefused`]). On a single-tenant server every request is
//!   the default tenant's, so nothing changes there.
//!
//! The state is defined here, once, because the collection service, the
//! document service, the DDL service and the catalog's own writers all have to
//! agree on it.

use crate::TenantDeploymentMode;

/// The tenant a creation path learned for its request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestTenant<'a> {
    /// The request named its tenant.
    Named(&'a str),
    /// The request is the default tenant's: the path's convention leaves that
    /// tenant unnamed, and the row is created with no owner recorded.
    Default,
    /// The path had no way to learn a tenant.
    Unresolved,
}

impl<'a> RequestTenant<'a> {
    /// From a request's tenant signal: `Some(tenant)` names a tenant and `None`
    /// means the path learned none.
    pub fn resolved(tenant: Option<&'a str>) -> Self {
        match tenant {
            Some(tenant) => Self::Named(tenant),
            None => Self::Unresolved,
        }
    }

    /// From the tenant half of a tenant-scoped storage key. A scoped key carries
    /// its tenant; a bare key is the default tenant's.
    pub fn scoped_key(tenant: Option<&'a str>) -> Self {
        match tenant {
            Some(tenant) => Self::Named(tenant),
            None => Self::Default,
        }
    }

    /// The tenant the request named, if it named one.
    pub fn named(&self) -> Option<&'a str> {
        match self {
            Self::Named(tenant) => Some(tenant),
            Self::Default | Self::Unresolved => None,
        }
    }

    /// Whether the path learned no tenant at all.
    pub fn is_unresolved(&self) -> bool {
        matches!(self, Self::Unresolved)
    }

    /// Refuse an unresolved tenant on a multi-tenant server. `what` names the
    /// thing being created, for the error: `"table 'orders'"`.
    ///
    /// A single-tenant server never refuses: every request is the default
    /// tenant's there.
    pub fn require_resolved(
        &self,
        mode: &TenantDeploymentMode,
        what: &str,
    ) -> Result<(), OwnerlessCreateRefused> {
        if self.is_unresolved() && mode.is_multi_tenant() {
            return Err(OwnerlessCreateRefused {
                what: what.to_string(),
            });
        }
        Ok(())
    }
}

/// The error every creation path returns for [`RequestTenant::Unresolved`] on a
/// multi-tenant server. One message, so a client sees the same fix on every
/// surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnerlessCreateRefused {
    /// What was being created: `"collection 'docs'"`.
    pub what: String,
}

impl OwnerlessCreateRefused {
    /// The code the message starts with, for callers that match on it.
    pub const CODE: &'static str = "TENANT_REQUIRED";
}

impl std::fmt::Display for OwnerlessCreateRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{code}: cannot create {what}: no tenant resolved on a multi-tenant server. \
             Send the tenant with the request: the X-Tenant-ID header (REST), the \
             x-tenant-id metadata (gRPC, Arrow Flight) or the database name (pgwire).",
            code = Self::CODE,
            what = self.what
        )
    }
}

impl std::error::Error for OwnerlessCreateRefused {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TenantDeploymentMode;

    fn multi_tenant() -> TenantDeploymentMode {
        TenantDeploymentMode::MultiTenant
    }

    #[test]
    fn a_request_tenant_signal_is_named_or_unresolved() {
        assert_eq!(
            RequestTenant::resolved(Some("acme")),
            RequestTenant::Named("acme")
        );
        assert_eq!(RequestTenant::resolved(None), RequestTenant::Unresolved);
        assert_eq!(RequestTenant::Named("acme").named(), Some("acme"));
        assert!(RequestTenant::Unresolved.is_unresolved());
    }

    #[test]
    fn a_bare_scoped_key_is_the_default_tenants_not_an_unresolved_tenant() {
        assert_eq!(
            RequestTenant::scoped_key(Some("acme")),
            RequestTenant::Named("acme")
        );
        assert_eq!(RequestTenant::scoped_key(None), RequestTenant::Default);
        assert!(!RequestTenant::Default.is_unresolved());
        assert_eq!(RequestTenant::Default.named(), None);
    }

    #[test]
    fn an_unresolved_tenant_is_refused_on_a_multi_tenant_server_and_names_the_fix() {
        let error = RequestTenant::Unresolved
            .require_resolved(&multi_tenant(), "table 'orders'")
            .expect_err("unresolved must be refused");
        let message = error.to_string();
        assert!(
            message.starts_with("TENANT_REQUIRED: cannot create table 'orders'"),
            "{message}"
        );
        assert!(
            message.contains("no tenant resolved on a multi-tenant server"),
            "{message}"
        );
        assert!(message.contains("X-Tenant-ID"), "{message}");
        assert!(message.contains("x-tenant-id"), "{message}");
        assert!(message.contains("database name"), "{message}");
    }

    #[test]
    fn a_resolved_or_default_tenant_is_never_refused() {
        for request in [RequestTenant::Named("acme"), RequestTenant::Default] {
            assert!(
                request
                    .require_resolved(&multi_tenant(), "collection 'docs'")
                    .is_ok(),
                "{request:?}"
            );
        }
    }

    #[test]
    fn a_single_tenant_server_refuses_nothing() {
        for mode in [
            TenantDeploymentMode::single_tenant_default(),
            TenantDeploymentMode::single_tenant("acme"),
        ] {
            RequestTenant::Unresolved
                .require_resolved(&mode, "table 'orders'")
                .expect("a single-tenant server has no tenant to resolve");
        }
    }
}
