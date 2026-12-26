//! Result fusion strategies for the extracted cross-model query runtime.
//!
//! Combines results from multiple data model queries into a unified result set.
//! Supports various fusion strategies: intersection, union, ranked fusion, etc.

use std::collections::{HashMap, HashSet};

use anyhow::{Result, anyhow};
use proximadb_cross_modal_fusion::cross_modal_fusion::{RankedSource, fuse_ranked_rrf};
use proximadb_data_model::DataModel;
pub use proximadb_query_fusion::FusionStrategy;
use tracing::debug;

use crate::results::{QueryMetrics, QueryResult, UnifiedRecord};

/// Result fuser that combines sub-query results.
pub struct ResultFuser {
    /// Default fusion strategy.
    #[allow(dead_code)]
    default_strategy: FusionStrategy,
}

impl ResultFuser {
    /// Create a new result fuser with a default strategy.
    pub fn new(default_strategy: FusionStrategy) -> Self {
        Self { default_strategy }
    }

    /// Fuse results from multiple sub-queries.
    pub fn fuse(
        &self,
        sub_results: Vec<SubQueryResult>,
        strategy: &FusionStrategy,
    ) -> Result<QueryResult> {
        strategy
            .validate()
            .map_err(|message| anyhow!("Invalid fusion strategy: {}", message))?;

        if sub_results.is_empty() {
            return Ok(QueryResult {
                records: Vec::new(),
                total_count: Some(0),
                metrics: QueryMetrics::default(),
            });
        }

        if sub_results.len() == 1 {
            let result = sub_results
                .into_iter()
                .next()
                .ok_or_else(|| anyhow!("Expected single result but found none"))?;
            return Ok(self.convert_single_result(result));
        }

        let fused_records = match strategy {
            FusionStrategy::Intersection => self.fuse_intersection(&sub_results)?,
            FusionStrategy::Union => self.fuse_union(&sub_results)?,
            FusionStrategy::FirstWithFilter => self.fuse_first_with_filter(&sub_results)?,
            FusionStrategy::RankedFusion { weights, normalize } => {
                self.fuse_ranked(&sub_results, weights, *normalize)?
            }
            FusionStrategy::ReciprocalRankFusion { k } => self.fuse_rrf(&sub_results, *k)?,
            FusionStrategy::ProjectionFusion { .. } => {
                return Err(anyhow!(
                    "Projection fusion is a planner contract; runtime implementation and benchmarks are not complete"
                ));
            }
            FusionStrategy::Custom(name) => {
                return Err(anyhow!("Custom fusion '{}' not implemented", name));
            }
        };

        let metrics = self.aggregate_metrics(&sub_results);

        Ok(QueryResult {
            records: fused_records,
            total_count: None,
            metrics,
        })
    }

    fn fuse_intersection(&self, sub_results: &[SubQueryResult]) -> Result<Vec<UnifiedRecord>> {
        if sub_results.is_empty() {
            return Ok(Vec::new());
        }

        let mut common_ids: HashSet<String> = sub_results[0]
            .records
            .iter()
            .map(|r| r.id.clone())
            .collect();

        for result in sub_results.iter().skip(1) {
            let result_ids: HashSet<String> = result.records.iter().map(|r| r.id.clone()).collect();
            common_ids = common_ids.intersection(&result_ids).cloned().collect();
        }

        debug!("Intersection found {} common records", common_ids.len());

        let mut merged_records: HashMap<String, UnifiedRecord> = HashMap::new();

        for result in sub_results {
            for record in &result.records {
                if common_ids.contains(&record.id) {
                    merged_records
                        .entry(record.id.clone())
                        .and_modify(|existing| {
                            self.merge_record_data(existing, record);
                        })
                        .or_insert_with(|| record.clone());
                }
            }
        }

        let mut records: Vec<UnifiedRecord> = merged_records.into_values().collect();
        records.sort_by(|a, b| {
            b.score
                .unwrap_or(0.0)
                .partial_cmp(&a.score.unwrap_or(0.0))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        Ok(records)
    }

    fn fuse_union(&self, sub_results: &[SubQueryResult]) -> Result<Vec<UnifiedRecord>> {
        let mut all_records: HashMap<String, UnifiedRecord> = HashMap::new();

        for result in sub_results {
            for record in &result.records {
                all_records
                    .entry(record.id.clone())
                    .and_modify(|existing| {
                        self.merge_record_data(existing, record);
                        if let (Some(new_score), Some(old_score)) = (record.score, existing.score) {
                            if new_score > old_score {
                                existing.score = Some(new_score);
                            }
                        } else if record.score.is_some() {
                            existing.score = record.score;
                        }
                    })
                    .or_insert_with(|| record.clone());
            }
        }

        debug!("Union produced {} unique records", all_records.len());

        let mut records: Vec<UnifiedRecord> = all_records.into_values().collect();
        records.sort_by(|a, b| {
            b.score
                .unwrap_or(0.0)
                .partial_cmp(&a.score.unwrap_or(0.0))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        Ok(records)
    }

    fn fuse_first_with_filter(&self, sub_results: &[SubQueryResult]) -> Result<Vec<UnifiedRecord>> {
        if sub_results.is_empty() {
            return Ok(Vec::new());
        }

        let first_result = &sub_results[0];

        if sub_results.len() == 1 {
            return Ok(first_result.records.clone());
        }

        let filter_ids: HashSet<String> = sub_results
            .iter()
            .skip(1)
            .flat_map(|r| r.records.iter().map(|rec| rec.id.clone()))
            .collect();

        let filtered: Vec<UnifiedRecord> = first_result
            .records
            .iter()
            .filter(|r| filter_ids.contains(&r.id))
            .cloned()
            .collect();

        debug!("First-with-filter produced {} records", filtered.len());

        Ok(filtered)
    }

    fn fuse_ranked(
        &self,
        sub_results: &[SubQueryResult],
        weights: &HashMap<DataModel, f64>,
        normalize: bool,
    ) -> Result<Vec<UnifiedRecord>> {
        let mut score_map: HashMap<String, (UnifiedRecord, f64)> = HashMap::new();

        for result in sub_results {
            let weight = weights.get(&result.source_model).copied().unwrap_or(1.0);

            let (min_score, max_score) = if normalize {
                let scores: Vec<f64> = result.records.iter().filter_map(|r| r.score).collect();
                if scores.is_empty() {
                    (0.0, 1.0)
                } else {
                    let min = scores.iter().cloned().fold(f64::INFINITY, f64::min);
                    let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    if (max - min).abs() < 1e-10 {
                        (0.0, 1.0)
                    } else {
                        (min, max)
                    }
                }
            } else {
                (0.0, 1.0)
            };

            for record in &result.records {
                let raw_score = record.score.unwrap_or(0.0);
                let normalized_score = if normalize && (max_score - min_score).abs() > 1e-10 {
                    (raw_score - min_score) / (max_score - min_score)
                } else {
                    raw_score
                };
                let weighted_score = normalized_score * weight;

                score_map
                    .entry(record.id.clone())
                    .and_modify(|(existing, total_score)| {
                        *total_score += weighted_score;
                        self.merge_record_data(existing, record);
                    })
                    .or_insert_with(|| (record.clone(), weighted_score));
            }
        }

        let mut records: Vec<UnifiedRecord> = score_map
            .into_iter()
            .map(|(_, (mut record, score))| {
                record.score = Some(score);
                record
            })
            .collect();

        records.sort_by(|a, b| {
            b.score
                .unwrap_or(0.0)
                .partial_cmp(&a.score.unwrap_or(0.0))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        debug!("Ranked fusion produced {} records", records.len());

        Ok(records)
    }

    fn fuse_rrf(&self, sub_results: &[SubQueryResult], k: u32) -> Result<Vec<UnifiedRecord>> {
        let ranked_per_source = rank_sub_results(sub_results);
        let mut merged_records: HashMap<&str, UnifiedRecord> = HashMap::new();

        for ranked in &ranked_per_source {
            for record in ranked {
                merged_records
                    .entry(record.id.as_str())
                    .and_modify(|existing| {
                        self.merge_record_data(existing, record);
                    })
                    .or_insert_with(|| (*record).clone());
            }
        }

        let ranked_sources = build_ranked_sources(&ranked_per_source);
        let fused_entries = fuse_ranked_rrf(&ranked_sources, k as f64);

        let records: Vec<UnifiedRecord> = fused_entries
            .into_iter()
            .filter_map(|entry| {
                let mut record = merged_records.remove(entry.id.as_str())?;
                record.score = Some(entry.score);
                Some(record)
            })
            .collect();

        debug!("RRF fusion (k={}) produced {} records", k, records.len());

        Ok(records)
    }

    fn merge_record_data(&self, target: &mut UnifiedRecord, source: &UnifiedRecord) {
        merge_record_data(target, source);
    }

    fn convert_single_result(&self, result: SubQueryResult) -> QueryResult {
        QueryResult {
            records: result.records,
            total_count: result.total_count,
            metrics: QueryMetrics {
                total_time_us: result.execution_time_us,
                sub_query_times: vec![(result.source_model, result.execution_time_us)],
                records_scanned: result.records_scanned,
                records_returned: result.records_returned,
                cache_hit_rate: 0.0,
            },
        }
    }

    fn aggregate_metrics(&self, sub_results: &[SubQueryResult]) -> QueryMetrics {
        aggregate_metrics(sub_results)
    }
}

/// Result from a single sub-query.
#[derive(Debug, Clone)]
pub struct SubQueryResult {
    /// Source data model.
    pub source_model: DataModel,
    /// Result records.
    pub records: Vec<UnifiedRecord>,
    /// Total count (if available).
    pub total_count: Option<u64>,
    /// Execution time in microseconds.
    pub execution_time_us: u64,
    /// Records scanned.
    pub records_scanned: u64,
    /// Records returned.
    pub records_returned: u64,
}

impl SubQueryResult {
    /// Create a new empty sub-query result.
    pub fn empty(model: DataModel) -> Self {
        Self {
            source_model: model,
            records: Vec::new(),
            total_count: Some(0),
            execution_time_us: 0,
            records_scanned: 0,
            records_returned: 0,
        }
    }
}

/// Merge data from one record into another.
pub fn merge_record_data(target: &mut UnifiedRecord, source: &UnifiedRecord) {
    if let (Some(target_obj), Some(source_obj)) =
        (target.data.as_object_mut(), source.data.as_object())
    {
        for (key, value) in source_obj {
            target_obj.insert(key.clone(), value.clone());
        }
    }

    for (key, value) in &source.metadata {
        target
            .metadata
            .entry(key.clone())
            .or_insert_with(|| value.clone());
    }
}

/// Aggregate metrics from all sub-query results.
pub fn aggregate_metrics(sub_results: &[SubQueryResult]) -> QueryMetrics {
    let mut metrics = QueryMetrics::default();

    for result in sub_results {
        metrics
            .sub_query_times
            .push((result.source_model, result.execution_time_us));
        metrics.records_scanned += result.records_scanned;
    }

    metrics.total_time_us = sub_results
        .iter()
        .map(|r| r.execution_time_us)
        .max()
        .unwrap_or(0);

    metrics
}

/// Descending score comparator that always sinks `NaN` values to the end
/// (never ranking `+NaN` above finite scores).
pub(crate) fn cmp_score_desc(a: f64, b: f64) -> std::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => b.total_cmp(&a),
    }
}

fn rank_sub_results(sub_results: &[SubQueryResult]) -> Vec<Vec<&UnifiedRecord>> {
    sub_results
        .iter()
        .map(|result| {
            let mut ranked: Vec<&UnifiedRecord> = result.records.iter().collect();
            ranked.sort_by(|a, b| {
                cmp_score_desc(a.score.unwrap_or(0.0), b.score.unwrap_or(0.0))
                    .then_with(|| a.id.cmp(&b.id))
            });
            ranked
        })
        .collect()
}

fn build_ranked_sources<'a>(ranked_per_source: &[Vec<&'a UnifiedRecord>]) -> Vec<RankedSource<'a>> {
    ranked_per_source
        .iter()
        .map(|ranked| RankedSource {
            weight: 1.0,
            ranked_ids: ranked.iter().map(|record| record.id.as_str()).collect(),
        })
        .collect()
}

/// Compute RRF scores for records across multiple result sets.
pub fn compute_rrf_scores(
    sub_results: &[SubQueryResult],
    record_ids: &[String],
    k: u32,
) -> Vec<f64> {
    let ranked_per_source = rank_sub_results(sub_results);
    let ranked_sources = build_ranked_sources(&ranked_per_source);
    let rrf_scores: HashMap<String, f64> = fuse_ranked_rrf(&ranked_sources, k as f64)
        .into_iter()
        .map(|entry| (entry.id, entry.score))
        .collect();

    record_ids
        .iter()
        .map(|id| rrf_scores.get(id).copied().unwrap_or(0.0))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_record(id: &str, score: f64, model: DataModel) -> UnifiedRecord {
        UnifiedRecord {
            id: id.to_string(),
            source_model: model,
            data: serde_json::json!({"id": id}),
            score: Some(score),
            metadata: HashMap::new(),
        }
    }

    fn make_sub_result(model: DataModel, records: Vec<UnifiedRecord>) -> SubQueryResult {
        SubQueryResult {
            source_model: model,
            records_returned: records.len() as u64,
            records,
            total_count: None,
            execution_time_us: 100,
            records_scanned: 100,
        }
    }

    #[test]
    fn test_intersection_fusion() {
        let fuser = ResultFuser::new(FusionStrategy::Intersection);

        let result1 = make_sub_result(
            DataModel::Vector,
            vec![
                make_record("a", 0.9, DataModel::Vector),
                make_record("b", 0.8, DataModel::Vector),
                make_record("c", 0.7, DataModel::Vector),
            ],
        );

        let result2 = make_sub_result(
            DataModel::Document,
            vec![
                make_record("b", 0.85, DataModel::Document),
                make_record("c", 0.75, DataModel::Document),
                make_record("d", 0.65, DataModel::Document),
            ],
        );

        let fused = fuser
            .fuse(vec![result1, result2], &FusionStrategy::Intersection)
            .unwrap();

        assert_eq!(fused.records.len(), 2);
        assert_eq!(fused.records[0].id, "b");
        assert_eq!(fused.records[1].id, "c");
    }

    #[test]
    fn test_union_fusion() {
        let fuser = ResultFuser::new(FusionStrategy::Union);

        let result1 = make_sub_result(
            DataModel::Vector,
            vec![
                make_record("a", 0.9, DataModel::Vector),
                make_record("b", 0.8, DataModel::Vector),
            ],
        );

        let result2 = make_sub_result(
            DataModel::Document,
            vec![
                make_record("b", 0.85, DataModel::Document),
                make_record("c", 0.75, DataModel::Document),
            ],
        );

        let fused = fuser
            .fuse(vec![result1, result2], &FusionStrategy::Union)
            .unwrap();

        assert_eq!(fused.records.len(), 3);
        assert_eq!(fused.records[0].id, "a");
        assert_eq!(fused.records[1].id, "b");
        assert_eq!(fused.records[2].id, "c");
    }

    #[test]
    fn test_rrf_fusion() {
        let fuser = ResultFuser::new(FusionStrategy::ReciprocalRankFusion { k: 60 });

        let result1 = make_sub_result(
            DataModel::Vector,
            vec![
                make_record("a", 0.9, DataModel::Vector),
                make_record("b", 0.8, DataModel::Vector),
            ],
        );

        let result2 = make_sub_result(
            DataModel::Document,
            vec![
                make_record("b", 0.95, DataModel::Document),
                make_record("a", 0.85, DataModel::Document),
            ],
        );

        let fused = fuser
            .fuse(
                vec![result1, result2],
                &FusionStrategy::ReciprocalRankFusion { k: 60 },
            )
            .unwrap();

        assert_eq!(fused.records.len(), 2);
        assert!(fused.records[0].score.unwrap() > 0.0);
        assert!(fused.records[1].score.unwrap() > 0.0);
        // Exact tie (1/61 + 1/62 for both) must break deterministically by id ascending.
        assert_eq!(fused.records[0].id, "a");
        assert_eq!(fused.records[1].id, "b");
        let expected = 1.0 / 61.0 + 1.0 / 62.0;
        assert!((fused.records[0].score.unwrap() - expected).abs() < 1e-12);
        assert!((fused.records[1].score.unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn test_rrf_fusion_merges_record_data_and_matches_compute_rrf_scores() {
        let fuser = ResultFuser::new(FusionStrategy::ReciprocalRankFusion { k: 60 });

        let mut vec_shared = make_record("shared", 0.5, DataModel::Vector);
        vec_shared.data = serde_json::json!({"id": "shared", "from_vec": true});
        vec_shared
            .metadata
            .insert("vec_meta".to_string(), "v".to_string());

        let mut doc_shared = make_record("shared", 0.4, DataModel::Document);
        doc_shared.data = serde_json::json!({"id": "shared", "from_doc": true});
        doc_shared
            .metadata
            .insert("doc_meta".to_string(), "d".to_string());

        // Deliberately unsorted input records so ranking must sort by score desc, id asc.
        let result1 = make_sub_result(
            DataModel::Vector,
            vec![vec_shared, make_record("z_top", 0.9, DataModel::Vector)],
        );
        let result2 = make_sub_result(
            DataModel::Document,
            vec![doc_shared, make_record("a_top", 0.9, DataModel::Document)],
        );

        let sub_results = vec![result1, result2];
        let fused = fuser
            .fuse(
                sub_results.clone(),
                &FusionStrategy::ReciprocalRankFusion { k: 60 },
            )
            .unwrap();

        assert_eq!(fused.records.len(), 3);
        // "shared" is rank 2 in both sources -> 2 / 62.
        // "a_top" and "z_top" tie at rank 1 in one source each -> 1 / 61, deterministic tie: "a_top" < "z_top".
        assert_eq!(fused.records[0].id, "shared");
        assert_eq!(fused.records[1].id, "a_top");
        assert_eq!(fused.records[2].id, "z_top");

        let shared = &fused.records[0];
        assert_eq!(shared.data["from_vec"], serde_json::json!(true));
        assert_eq!(shared.data["from_doc"], serde_json::json!(true));
        assert_eq!(
            shared.metadata.get("vec_meta").map(String::as_str),
            Some("v")
        );
        assert_eq!(
            shared.metadata.get("doc_meta").map(String::as_str),
            Some("d")
        );

        let ids: Vec<String> = vec![
            "shared".to_string(),
            "a_top".to_string(),
            "z_top".to_string(),
            "missing".to_string(),
        ];
        let scores = compute_rrf_scores(&sub_results, &ids, 60);
        assert!((scores[0] - fused.records[0].score.unwrap()).abs() < 1e-12);
        assert!((scores[1] - fused.records[1].score.unwrap()).abs() < 1e-12);
        assert!((scores[2] - fused.records[2].score.unwrap()).abs() < 1e-12);
        assert_eq!(scores[3], 0.0);
    }

    #[test]
    fn test_rrf_sinks_nan_scores_to_bottom() {
        let fuser = ResultFuser::new(FusionStrategy::ReciprocalRankFusion { k: 60 });
        let result1 = make_sub_result(
            DataModel::Vector,
            vec![
                make_record("nan_doc", f64::NAN, DataModel::Vector),
                make_record("good_doc", 0.8, DataModel::Vector),
            ],
        );
        let result2 = make_sub_result(
            DataModel::Document,
            vec![
                make_record("good_doc", 0.7, DataModel::Document),
                make_record("nan_doc", f64::NAN, DataModel::Document),
            ],
        );

        let fused = fuser
            .fuse(
                vec![result1, result2],
                &FusionStrategy::ReciprocalRankFusion { k: 60 },
            )
            .unwrap();
        assert_eq!(fused.records.len(), 2);
        assert_eq!(
            fused.records[0].id, "good_doc",
            "finite score must outrank NaN"
        );
        assert_eq!(
            fused.records[1].id, "nan_doc",
            "NaN score must sink to the bottom"
        );
        assert!((fused.records[0].score.unwrap() - 2.0 / 61.0).abs() < 1e-12);
        assert!((fused.records[1].score.unwrap() - 2.0 / 62.0).abs() < 1e-12);
    }

    #[test]
    fn test_empty_results() {
        let fuser = ResultFuser::new(FusionStrategy::Intersection);
        let fused = fuser.fuse(vec![], &FusionStrategy::Intersection).unwrap();

        assert_eq!(fused.records.len(), 0);
        assert_eq!(fused.total_count, Some(0));
    }

    #[test]
    fn test_single_result() {
        let fuser = ResultFuser::new(FusionStrategy::Union);
        let result = make_sub_result(
            DataModel::Vector,
            vec![make_record("a", 0.9, DataModel::Vector)],
        );

        let fused = fuser.fuse(vec![result], &FusionStrategy::Union).unwrap();

        assert_eq!(fused.records.len(), 1);
        assert_eq!(fused.records[0].id, "a");
        assert_eq!(fused.metrics.total_time_us, 100);
    }
}
