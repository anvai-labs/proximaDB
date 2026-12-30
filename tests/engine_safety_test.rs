//! Engine Safety Tests
//!
//! Verifies that removed/retired engine wire values (VIPER, SWIFT, RAPTOR, CEDAR) fail closed,
//! and that production-ready engines (SST, HELIX, NOVA) remain available.

#[cfg(test)]
mod engine_safety_tests {
    use proximadb::proto::proximadb_v1::StorageEngine as ProtoStorageEngine;
    use proximadb::storage::engines::factory::StorageEngineFactory;

    #[test]
    fn test_swift_retired_fails_closed() {
        // ADR-096 §3: SWIFT was retired; the retained wire value must be
        // rejected with an error naming the retirement, not fall back to SST.
        let result = StorageEngineFactory::create_from_proto(ProtoStorageEngine::Swift);
        let err_msg = match result {
            Ok(_) => panic!("SWIFT must be rejected after retirement (ADR-096 §3)"),
            Err(e) => e.to_string(),
        };
        assert!(
            err_msg.contains("retired") && err_msg.contains("ADR-096"),
            "Error should mention retirement and ADR-096, got: {err_msg}"
        );
        assert!(
            err_msg.contains("SST"),
            "Error should suggest alternatives, got: {err_msg}"
        );
    }

    #[test]
    fn test_cedar_retired_fails_closed() {
        // CEDAR was retired in favor of CanonicalDocumentStore; the retained
        // wire value must be rejected, not fall back to SST.
        let result = StorageEngineFactory::create_from_proto(ProtoStorageEngine::Cedar);
        let err_msg = match result {
            Ok(_) => panic!("CEDAR must be rejected after retirement"),
            Err(e) => e.to_string(),
        };
        assert!(
            err_msg.contains("retired") && err_msg.contains("CanonicalDocumentStore"),
            "Error should mention retirement and CanonicalDocumentStore, got: {err_msg}"
        );
    }

    #[test]
    fn test_raptor_removed_fails_closed() {
        // ADR-105 D3 / TD-152: RAPTOR was removed; the retained wire value must
        // be rejected with an error naming the removal, not fall back to SST.
        let result = StorageEngineFactory::create_from_proto(ProtoStorageEngine::Raptor);
        let err_msg = match result {
            Ok(_) => panic!("RAPTOR must be rejected after removal (ADR-105 D3 / TD-152)"),
            Err(e) => e.to_string(),
        };
        assert!(
            err_msg.contains("removed") && err_msg.contains("ADR-105"),
            "Error should mention removal and ADR-105, got: {err_msg}"
        );
        assert!(
            err_msg.contains("SST"),
            "Error should suggest alternatives, got: {err_msg}"
        );
    }

    #[test]
    fn test_sst_available() {
        let result = StorageEngineFactory::create_from_proto(ProtoStorageEngine::Sst);
        if let Err(e) = &result {
            panic!("SST should always be available: {e}");
        }
    }

    #[test]
    fn test_viper_removed_fails_closed() {
        // ADR-093 S3: the engine is deleted; the retained wire value must be
        // rejected with an error naming the removal, not fall back to SST.
        let result = StorageEngineFactory::create_from_proto(ProtoStorageEngine::Viper);
        let err_msg = match result {
            Ok(_) => panic!("VIPER must be rejected after removal (ADR-093)"),
            Err(e) => e.to_string(),
        };
        assert!(
            err_msg.contains("removed"),
            "Error should name the removal, got: {err_msg}"
        );
    }

    #[test]
    fn test_helix_available() {
        let result = StorageEngineFactory::create_from_proto(ProtoStorageEngine::Helix);
        if let Err(e) = &result {
            panic!("HELIX should always be available: {e}");
        }
    }

    #[test]
    fn test_nova_available() {
        let result = StorageEngineFactory::create_from_proto(ProtoStorageEngine::Nova);
        if let Err(e) = &result {
            panic!("NOVA should always be available: {e}");
        }
    }
}
