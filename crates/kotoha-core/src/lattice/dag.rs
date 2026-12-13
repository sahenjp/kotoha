use super::{Context, ConvertOptions, Lattice, Lexicon, Search};
use serde::Serialize;
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize)]
pub struct LatticeDagNode {
    pub id: usize,
    pub start_char: usize,
    pub end_char: usize,
    pub start_byte: usize,
    pub end_byte: usize,
    pub surface: String,
    pub lid: u16,
    pub rid: u16,
    pub word_cost: i64,
    /// Boundary charges, applied only at the corresponding sentence edge.
    pub prefix_cost: i64,
    pub suffix_cost: i64,
    pub is_unknown: bool,
}
#[derive(Debug, Clone, Serialize)]
pub struct LatticeDagEdge {
    pub src: usize,
    pub dst: usize,
    pub conn_cost: i16,
}
#[derive(Debug, Clone, Serialize)]
pub struct LatticeDag {
    pub reading: String,
    pub char_count: usize,
    pub bos_id: usize,
    pub eos_id: usize,
    pub nodes: Vec<LatticeDagNode>,
    pub edges: Vec<LatticeDagEdge>,
}

impl Lattice {
    pub fn extract_dag(
        lexicon: &dyn Lexicon,
        reading: &str,
        options: ConvertOptions<'_>,
    ) -> LatticeDag {
        let invalid = options
            .forced_boundaries
            .iter()
            .any(|&b| !reading.is_char_boundary(b));
        let offsets: Vec<_> = reading
            .char_indices()
            .map(|(i, _)| i)
            .chain([reading.len()])
            .collect();
        let char_count = offsets.len() - 1;
        let search = Search::build(
            lexicon,
            if invalid { "" } else { reading },
            options,
            Context::default(),
            true,
        );
        let mut order: Vec<_> = (0..search.eos.unwrap_or(search.states.len())).collect();
        order.sort_by_key(|&i| {
            let n = &search.states[i].node;
            (n.end_char, n.start)
        });
        let eos_id = order.len();
        let mut ids = vec![0; search.states.len()];
        let mut nodes = Vec::with_capacity(eos_id + 1);
        let mut edges = Vec::new();
        for (id, index) in order.into_iter().chain([search.states.len()]).enumerate() {
            let sentinel = super::Node::sentinel(reading.len(), char_count, 0, 0);
            let n = if id == eos_id {
                &sentinel
            } else {
                ids[index] = id;
                &search.states[index].node
            };
            let token = id != 0 && id != eos_id;
            nodes.push(LatticeDagNode {
                id,
                start_char: offsets.binary_search(&n.start).unwrap(),
                end_char: n.end_char,
                start_byte: n.start,
                end_byte: n.end,
                surface: n.surface.to_string(),
                lid: n.lid,
                rid: n.rid,
                word_cost: n.word_cost,
                prefix_cost: if token && n.start == 0 {
                    lexicon.boundary_prefix_cost(n.lid).into()
                } else {
                    0
                },
                suffix_cost: if token && n.end == reading.len() {
                    lexicon.boundary_suffix_cost(n.rid).into()
                } else {
                    0
                },
                is_unknown: n.is_unknown,
            });
            if id == 0 || invalid {
                continue;
            }
            let mut connect = |prev: usize| {
                let src = ids[prev];
                let cost = lexicon.connection_cost(nodes[src].rid, n.lid);
                edges.push(LatticeDagEdge {
                    src,
                    dst: id,
                    conn_cost: cost.clamp(i16::MIN.into(), i16::MAX.into()) as i16,
                });
            };
            if let Some(bucket) = search.all_at.get(n.start).filter(|_| token) {
                for &prev in bucket {
                    connect(prev)
                }
            } else if let Some(i) = if token { Some(index) } else { search.eos } {
                for edge in &search.states[i].incoming {
                    connect(edge.prev)
                }
            }
        }
        LatticeDag {
            reading: reading.to_owned(),
            char_count,
            bos_id: 0,
            eos_id,
            nodes,
            edges,
        }
    }
}

impl LatticeDag {
    /// Keep tokens on low-cost paths, breaking slack ties by original ID.
    /// Protected tokens count towards the budget, but are never dropped.
    pub fn prune(&self, max_nodes: usize, max_slack: i64, protected: &[usize]) -> Self {
        // Charge each token on entry. Use wide sums so extreme dictionary
        // costs cannot overflow or collide with the unreachable sentinel.
        let cost = |edge: &LatticeDagEdge| {
            let n = &self.nodes[edge.dst];
            i128::from(edge.conn_cost)
                + i128::from(n.word_cost)
                + i128::from(n.prefix_cost)
                + i128::from(n.suffix_cost)
        };
        let len = self.nodes.len();
        let mut fwd = vec![i128::MAX; len];
        let mut bwd = vec![i128::MAX; len];
        fwd[self.bos_id] = 0;
        bwd[self.eos_id] = 0;
        for e in &self.edges {
            if fwd[e.src] != i128::MAX {
                fwd[e.dst] = fwd[e.dst].min(fwd[e.src] + cost(e));
            }
        }
        for e in self.edges.iter().rev() {
            if bwd[e.dst] != i128::MAX {
                bwd[e.src] = bwd[e.src].min(bwd[e.dst] + cost(e));
            }
        }
        let mut keep = vec![false; len];
        keep[self.bos_id] = true;
        keep[self.eos_id] = true;
        let mut budget = max_nodes;
        for &i in protected {
            if i < len && !keep[i] {
                keep[i] = true;
                budget = budget.saturating_sub(1);
            }
        }
        let best = fwd[self.eos_id];
        let mut ranked = Vec::new();
        for i in 0..len {
            if !keep[i] && fwd[i] != i128::MAX && bwd[i] != i128::MAX {
                let slack = fwd[i] + bwd[i] - best;
                if slack <= i128::from(max_slack) {
                    ranked.push((slack, i));
                }
            }
        }
        if ranked.len() > budget {
            ranked.select_nth_unstable(budget);
            ranked.truncate(budget);
        }
        for (_, i) in ranked {
            keep[i] = true;
        }
        let mut ids = vec![0; len];
        let mut nodes = Vec::new();
        for n in &self.nodes {
            if keep[n.id] {
                ids[n.id] = nodes.len();
                nodes.push(LatticeDagNode {
                    id: nodes.len(),
                    ..n.clone()
                });
            }
        }
        let edges = self
            .edges
            .iter()
            .filter(|e| keep[e.src] && keep[e.dst])
            .map(|e| LatticeDagEdge {
                src: ids[e.src],
                dst: ids[e.dst],
                conn_cost: e.conn_cost,
            })
            .collect();
        Self {
            reading: self.reading.clone(),
            char_count: self.char_count,
            bos_id: ids[self.bos_id],
            eos_id: ids[self.eos_id],
            nodes,
            edges,
        }
    }

    pub fn is_surface_reachable(&self, target: &str) -> bool {
        self.shortest_surface_path(target).is_some()
    }

    /// Minimum total cost and token IDs (excluding BOS/EOS). Each state
    /// records the unmatched target byte length immediately after its node.
    pub fn shortest_surface_path(&self, target: &str) -> Option<(i64, Vec<usize>)> {
        let mut best = vec![HashMap::new(); self.nodes.len()];
        best[self.eos_id].insert(target.len(), (0i64, self.eos_id));
        // extract_dag emits edges grouped by increasing destination.
        for edge in self.edges.iter().rev() {
            let (left, right) = best.split_at_mut(edge.dst);
            let node = &self.nodes[edge.dst];
            for (&end, &(tail, _)) in &right[0] {
                let Some(prefix) = target[..end].strip_suffix(&node.surface) else {
                    continue;
                };
                let cost = tail
                    + node.word_cost
                    + node.prefix_cost
                    + node.suffix_cost
                    + i64::from(edge.conn_cost);
                let slot = left[edge.src]
                    .entry(prefix.len())
                    .or_insert((cost, edge.dst));
                *slot = (*slot).min((cost, edge.dst));
            }
        }
        let &(cost, mut next) = best[self.bos_id].get(&0)?;
        let mut path = Vec::new();
        let mut end = 0;
        while next != self.eos_id {
            path.push(next);
            end += self.nodes[next].surface.len();
            next = best[next][&end].1;
        }
        Some((cost, path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryLexicon;
    #[test]
    fn prune_dense_dag_preserves_expensive_gold_path() {
        let mut lex = MemoryLexicon::new();
        for i in 0..50 {
            lex.insert("あ", format!("候補{i}"), 1, 1, i * 100);
        }
        let dag = Lattice::extract_dag(&lex, "ああああ", Default::default());
        let target = "候補49".repeat(4);
        let (cost, ids) = dag.shortest_surface_path(&target).unwrap();
        let small = dag.prune(8, 0, &ids);
        assert_eq!(small.nodes.len(), 10);
        assert!(small.edges.len() * 100 < dag.edges.len());
        assert!(small.nodes.iter().enumerate().all(|(i, n)| i == n.id));
        assert_eq!(small.shortest_surface_path(&target).unwrap().0, cost);
        assert!(small.is_surface_reachable(&"候補0".repeat(4)));
        assert_eq!(dag.prune(2, 0, &ids).nodes.len(), 6);
        assert_eq!(dag.prune(usize::MAX, 99, &[]).nodes.len(), 6);
        assert_eq!(dag.prune(7, i64::MAX, &[]).nodes.len(), 9);
    }
    #[test]
    fn rendaku_and_costs() {
        let mut lex = MemoryLexicon::new();
        lex.insert("にち", "日", 2011, 2011, 10);
        lex.insert("よ", "世", 1851, 1851, 2);
        lex.insert("よ", "夜", 1851, 1851, 3);
        lex.insert("かけ", "駆け", 1851, 1851, 4);
        lex.insert("かけ", "禁止", 100, 100, 0);
        lex.insert("か", "蚊", 1851, 1851, 0);
        lex.set_connection_cost(1851, 1851, 7);
        lex.set_boundary_prefix_cost(1851, 11);
        lex.set_boundary_suffix_cost(1851, 13);
        let dag = Lattice::extract_dag(&lex, "よがけ", Default::default());
        let (cost, path) = dag.shortest_surface_path("夜駆け").unwrap();
        assert_eq!(cost, 2038);
        assert_eq!(dag.nodes[path[1]].start_byte, 3);
        assert_eq!(dag.nodes[path[1]].end_char, 3);
        assert!(dag.edges.iter().all(|e| e.src < e.dst));
        assert!(dag.is_surface_reachable("世駆け"));
        for bad in ["夜禁止", "夜蚊け", "夜駆", "夜駆ける"] {
            assert!(!dag.is_surface_reachable(bad))
        }
        assert!(
            !Lattice::extract_dag(&lex, "がけ", Default::default()).is_surface_reachable("駆け")
        );
        assert!(Lattice::extract_dag(&lex, "", Default::default()).is_surface_reachable(""));
    }
    #[test]
    fn constrained() {
        let mut lex = MemoryLexicon::new();
        lex.insert("a", "甲", 1, 1, 1);
        lex.insert("a", "乙", 1, 1, 2);
        lex.insert("b", "丙", 1, 1, 3);
        lex.insert("ab", "甲丙", 1, 1, 0);
        let dag = Lattice::extract_dag(
            &lex,
            "ab",
            ConvertOptions {
                prefix_constraint: Some("甲"),
                forced_boundaries: &[1],
                ..Default::default()
            },
        );
        assert_eq!(dag.shortest_surface_path("甲丙").unwrap().0, 4);
        assert!(!dag.is_surface_reachable("乙丙"));
        assert!(
            !Lattice::extract_dag(
                &lex,
                "あ",
                ConvertOptions {
                    forced_boundaries: &[1],
                    ..Default::default()
                }
            )
            .is_surface_reachable("")
        );
    }
}
