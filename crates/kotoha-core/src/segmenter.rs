//! Bunsetsu boundaries and ranked candidates for independently edited segments.

use crate::lattice::{Context, ConvertOptions, Lattice, LatticeNode, LatticePath};
use crate::lexicon::Lexicon;
use crate::romaji::{hira_to_kata, kata_to_hira};
use serde::Serialize;
use std::ops::Range;

pub(crate) const DEFAULT_ALTERNATIVES: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Segment {
    pub start: usize,
    pub end: usize,
    pub reading: String,
    pub surface: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SegmentCandidates {
    pub segment: Segment,
    pub candidates: Vec<String>,
}

/// Groups a conversion path into segments. Forced offsets are reading bytes.
pub fn segment_path(
    lexicon: &dyn Lexicon,
    reading: &str,
    path: &LatticePath,
    forced_boundaries: &[usize],
) -> Vec<Segment> {
    groups(lexicon, &path.nodes, forced_boundaries, true)
        .map(|range| make_segment(reading, &path.nodes[range]))
        .collect()
}

/// Ranks each segment's alternatives in the context of its neighbors in
/// `path`. The chosen path, script variants, and aligned ASCII are retained.
/// Unless `max_nbest` is set, each segment queries up to eight lattice paths.
pub fn segment_candidates(
    lexicon: &dyn Lexicon,
    reading: &str,
    path: &LatticePath,
    options: ConvertOptions<'_>,
    raw_for: impl Fn(Range<usize>) -> Option<String>,
) -> Vec<SegmentCandidates> {
    collect_candidates(
        lexicon,
        reading,
        path,
        options.clone(),
        options.forced_boundaries,
        true,
        raw_for,
    )
}

pub(crate) fn collect_candidates(
    lexicon: &dyn Lexicon,
    reading: &str,
    path: &LatticePath,
    options: ConvertOptions<'_>,
    cuts: &[usize],
    infer_boundaries: bool,
    raw_for: impl Fn(Range<usize>) -> Option<String>,
) -> Vec<SegmentCandidates> {
    let limit = if options.max_nbest == usize::MAX {
        DEFAULT_ALTERNATIVES
    } else {
        options.max_nbest
    };
    groups(lexicon, &path.nodes, cuts, infer_boundaries)
        .map(|range| {
            let segment = make_segment(reading, &path.nodes[range.clone()]);
            let context = Context {
                left_rid: range
                    .start
                    .checked_sub(1)
                    .map(|index| path.nodes[index].rid),
                right_lid: path.nodes.get(range.end).map(|node| node.lid),
            };
            let inner_cuts: Vec<_> = options
                .forced_boundaries
                .iter()
                .copied()
                .filter(|&cut| segment.start < cut && cut < segment.end)
                .map(|cut| cut - segment.start)
                .collect();
            let alternatives = Lattice.convert_with_context(
                lexicon,
                &segment.reading,
                limit,
                ConvertOptions {
                    prefix_constraint: if segment.start == 0 {
                        options.prefix_constraint
                    } else {
                        None
                    },
                    forced_boundaries: &inner_cuts,
                    ..options.clone()
                },
                context,
            );
            let mut candidates = vec![segment.surface.clone()];
            let hira = kata_to_hira(&segment.reading);
            let kata = hira_to_kata(&hira);
            for surface in alternatives
                .into_iter()
                .map(|path| path.surface)
                .chain([hira, kata])
                .chain(raw_for(segment.start..segment.end))
            {
                if !candidates.contains(&surface) {
                    candidates.push(surface);
                }
            }
            SegmentCandidates {
                segment,
                candidates,
            }
        })
        .collect()
}

fn make_segment(reading: &str, nodes: &[LatticeNode]) -> Segment {
    let start = nodes[0].start;
    let end = nodes[nodes.len() - 1].end;
    Segment {
        start,
        end,
        reading: reading[start..end].to_owned(),
        surface: nodes.iter().map(|node| node.surface.as_str()).collect(),
    }
}

fn groups<'a>(
    lexicon: &'a dyn Lexicon,
    nodes: &'a [LatticeNode],
    cuts: &'a [usize],
    infer_boundaries: bool,
) -> impl Iterator<Item = Range<usize>> + 'a {
    let mut start = 0;
    nodes
        .windows(2)
        .enumerate()
        .filter_map(move |(index, pair)| {
            (cuts.contains(&pair[1].start)
                || infer_boundaries && lexicon.is_segment_boundary(pair[0].rid, pair[1].lid))
            .then_some(index + 1)
        })
        .chain((!nodes.is_empty()).then_some(nodes.len()))
        .map(move |end| {
            let range = start..end;
            start = end;
            range
        })
}
