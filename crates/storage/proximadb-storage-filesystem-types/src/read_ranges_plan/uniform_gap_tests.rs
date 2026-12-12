//! Bounds for the fixed-width holes in the PAX filtered exact replay.
use super::*;

fn plan(ranges: &[Range<u64>], gap: u64, span: u64, budget: u64) -> RangePlan {
    let policy = RangeCoalescePolicy {
        max_gap_bytes: gap,
        max_merged_bytes: span,
    };
    coalesce_ranges_budgeted(ranges, Some(policy), budget).expect("valid ranges")
}

#[test]
fn rejected_gap_can_fund_a_later_read_in_input_order() {
    // The first pair fills a window. The second gap cannot extend it.
    let ranges = [9..11, 0..2, 4..4, 6..8, 3..5];
    let p = plan(&ranges, 1, 5, 2);
    assert_eq!(p.physical, [0..5, 6..11]);
    assert_eq!(p.overread_bytes(), 2);
    let object: Vec<_> = (0..11u8).collect();
    for (r, slice) in ranges.iter().zip(p.mapping) {
        let actual = slice
            .physical
            .map(|index| {
                let span = &p.physical[index];
                slice_from_physical(&object[span.start as usize..span.end as usize], slice)
            })
            .unwrap_or_default();
        assert_eq!(actual, object[r.start as usize..r.end as usize]);
    }
}

#[test]
fn dense_sift_reaches_the_span_floor_at_the_actual_byte_cost() {
    let ranges: Vec<_> = (0..100_000u64)
        .step_by(256)
        .map(|i| i * 512..(i + 248).min(100_000) * 512)
        .collect();
    let unlimited = plan(&ranges, 65536, 1 << 20, u64::MAX);
    assert_eq!(unlimited.physical.len(), 49);
    for (budget, gets) in [
        (0, 391),
        (4095, 391),
        (4096, 390),
        (1 << 20, 135),
        (1_400_831, 50),
        (1_400_832, 49),
    ] {
        let p = plan(&ranges, 65536, 1 << 20, budget);
        assert_eq!(p.physical.len(), gets, "budget {budget}");
        assert_eq!(p.overread_bytes(), (391 - gets as u64) * 4096);
        assert!(p.overread_bytes() <= budget);
    }
    assert_eq!(plan(&ranges, 65536, 1 << 20, 1_400_832), unlimited);
}

#[test]
fn a_later_cheaper_gap_still_wins_on_irregular_inputs() {
    let ranges = [0..1, 3..4, 6..7, 9..10, 11..12];
    let p = plan(&ranges, 2, 4, 5);
    assert_eq!(p.physical, [0..4, 6..7, 9..12]);
    assert_eq!(p.overread_bytes(), 3);
}

// Independent oracle: enumerate every contiguous partition and price only
// holes inside its windows. A single oversized logical read stays intact.
fn min_gets(ranges: &[Range<u64>], span: u64, budget: u64) -> usize {
    let Some(first) = ranges.first() else {
        return 0;
    };
    let mut best = 1 + min_gets(&ranges[1..], span, budget);
    let mut cost = 0;
    for i in 1..ranges.len() {
        cost += ranges[i].start - ranges[i - 1].end;
        if cost > budget || ranges[i].end - first.start > span {
            break;
        }
        best = best.min(1 + min_gets(&ranges[i + 1..], span, budget - cost));
    }
    best
}

#[test]
fn uniform_holes_match_all_partitions_for_small_unequal_extents() {
    for gap in [1, 3] {
        for mut code in 0..3usize.pow(5) {
            let mut ranges = Vec::new();
            let mut start = 0;
            for _ in 0..5 {
                let end = start + [1, 3, 6][code % 3];
                ranges.push(start..end);
                start = end + gap;
                code /= 3;
            }
            for span in 2..=16 {
                for budget in [0, gap, 2 * gap, 3 * gap, 4 * gap, u64::MAX] {
                    let p = plan(&ranges, gap, span, budget);
                    assert_eq!(
                        p.physical.len(),
                        min_gets(&ranges, span, budget),
                        "{ranges:?}, span={span}, budget={budget}"
                    );
                    assert!(p.overread_bytes() <= budget);
                    assert_eq!(p.overread_bytes(), (5 - p.physical.len() as u64) * gap);
                }
            }
            assert_eq!(plan(&ranges, gap - 1, 64, 64).physical, ranges);
        }
    }
}
