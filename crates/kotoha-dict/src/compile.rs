use std::fs;
use std::path::{Path, PathBuf};

use crate::DictError;
use crate::format::{
    HEADER_SIZE, Header, PACKED_ENTRY_SIZE, TRIE_EDGE_SIZE, TRIE_NODE_SIZE, align8_len, set_bit,
    validate_header,
};
use crate::pattern::PosPattern;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputEntry {
    pub reading: String,
    pub surface: String,
    pub lid: u16,
    pub rid: u16,
    pub cost: i16,
}

impl InputEntry {
    pub fn new(
        reading: impl Into<String>,
        surface: impl Into<String>,
        lid: u16,
        rid: u16,
        cost: i16,
    ) -> Self {
        Self {
            reading: reading.into(),
            surface: surface.into(),
            lid,
            rid,
            cost,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileStats {
    pub entry_count: usize,
    pub unique_readings: usize,
    pub pos_size: usize,
    pub trie_nodes: usize,
    pub file_bytes: usize,
}

#[derive(Debug, Clone, Copy, Default)]
struct FlatNode {
    child_start: u32,
    child_len: u32,
    entry_start: u32,
    entry_len: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct FlatEdge {
    key: u32,
    child: u32,
}

struct ReadingGroup {
    key: Vec<u32>,
    entry_start: u32,
    entry_len: u32,
}

fn invalid_data(message: impl Into<String>) -> DictError {
    DictError::InvalidData(message.into())
}

fn ensure_u32_len(len: usize, what: &str) -> Result<u32, DictError> {
    u32::try_from(len).map_err(|_| invalid_data(format!("{what} does not fit in u32")))
}

pub fn compile_from_entries(
    entries: &[InputEntry],
    pos_size: usize,
    connection_matrix: &[i16],
    boundary_prefix_costs: &[i16],
    boundary_suffix_costs: &[i16],
    segmenter_matrix: &[bool],
) -> Result<Vec<u8>, DictError> {
    validate_compile_inputs(
        entries,
        pos_size,
        connection_matrix,
        boundary_prefix_costs,
        boundary_suffix_costs,
        segmenter_matrix,
    )?;

    let mut order: Vec<usize> = (0..entries.len()).collect();
    order.sort_by(|&a, &b| {
        entries[a]
            .reading
            .chars()
            .cmp(entries[b].reading.chars())
            .then_with(|| entries[a].cost.cmp(&entries[b].cost))
    });

    let mut packed_entries = Vec::with_capacity(entries.len() * PACKED_ENTRY_SIZE);
    let mut surface_blob = Vec::new();
    let mut reading_groups = Vec::new();
    let mut order_pos = 0;
    while order_pos < order.len() {
        let first = order[order_pos];
        let reading = entries[first].reading.clone();
        let entry_start = ensure_u32_len(
            packed_entries.len() / PACKED_ENTRY_SIZE,
            "entry start offset",
        )?;
        let mut entry_len = 0_u32;

        while order_pos < order.len()
            && entries[order[order_pos]].reading.as_bytes() == reading.as_bytes()
        {
            let entry = &entries[order[order_pos]];
            let surface_offset = ensure_u32_len(surface_blob.len(), "surface blob offset")?;
            surface_blob.extend_from_slice(entry.surface.as_bytes());
            packed_entries.extend_from_slice(&surface_offset.to_le_bytes());
            packed_entries.extend_from_slice(&(entry.surface.len() as u16).to_le_bytes());
            packed_entries.extend_from_slice(&entry.lid.to_le_bytes());
            packed_entries.extend_from_slice(&entry.rid.to_le_bytes());
            packed_entries.extend_from_slice(&entry.cost.to_le_bytes());
            entry_len += 1;
            order_pos += 1;
        }
        reading_groups.push(ReadingGroup {
            key: reading.chars().map(u32::from).collect(),
            entry_start,
            entry_len,
        });
    }

    let (nodes, edges) = build_flat_trie(&reading_groups)?;
    let unique_reading_count = ensure_u32_len(reading_groups.len(), "unique reading count")?;
    let trie_node_count = ensure_u32_len(nodes.len(), "trie node count")?;
    let trie_edge_count = ensure_u32_len(edges.len(), "trie edge count")?;
    let entry_count = ensure_u32_len(entries.len(), "entry count")?;
    let pos_size_u32 = ensure_u32_len(pos_size, "POS size")?;

    let mut out = vec![0_u8; HEADER_SIZE];

    let trie_nodes_offset = begin_section(&mut out);
    for node in &nodes {
        out.extend_from_slice(&node.child_start.to_le_bytes());
        out.extend_from_slice(&node.child_len.to_le_bytes());
        out.extend_from_slice(&node.entry_start.to_le_bytes());
        out.extend_from_slice(&node.entry_len.to_le_bytes());
    }
    let trie_nodes_len = (nodes.len() * TRIE_NODE_SIZE) as u64;

    let trie_edges_offset = begin_section(&mut out);
    for edge in &edges {
        out.extend_from_slice(&edge.key.to_le_bytes());
        out.extend_from_slice(&edge.child.to_le_bytes());
    }
    let trie_edges_len = (edges.len() * TRIE_EDGE_SIZE) as u64;

    let entries_offset = begin_section(&mut out);
    out.extend_from_slice(&packed_entries);
    let entries_len = packed_entries.len() as u64;

    let surfaces_offset = begin_section(&mut out);
    out.extend_from_slice(&surface_blob);
    let surfaces_len = surface_blob.len() as u64;

    let connection_offset = begin_section(&mut out);
    for cost in connection_matrix {
        out.extend_from_slice(&cost.to_le_bytes());
    }
    let connection_len = (connection_matrix.len() * 2) as u64;

    let boundary_prefix_offset = begin_section(&mut out);
    for cost in boundary_prefix_costs {
        out.extend_from_slice(&cost.to_le_bytes());
    }
    let boundary_prefix_len = (boundary_prefix_costs.len() * 2) as u64;

    let boundary_suffix_offset = begin_section(&mut out);
    for cost in boundary_suffix_costs {
        out.extend_from_slice(&cost.to_le_bytes());
    }
    let boundary_suffix_len = (boundary_suffix_costs.len() * 2) as u64;

    let segmenter_offset = begin_section(&mut out);
    let segmenter_len = segmenter_matrix.len().div_ceil(8);
    let segmenter_start = out.len();
    out.resize(segmenter_start + segmenter_len, 0);
    for (index, value) in segmenter_matrix.iter().copied().enumerate() {
        set_bit(
            &mut out[segmenter_start..segmenter_start + segmenter_len],
            index,
            value,
        );
    }

    let total_len = out.len() as u64;
    let header = Header {
        pos_size: pos_size_u32,
        entry_count,
        trie_node_count,
        trie_edge_count,
        unique_reading_count,
        trie_nodes_offset,
        trie_nodes_len,
        trie_edges_offset,
        trie_edges_len,
        entries_offset,
        entries_len,
        surfaces_offset,
        surfaces_len,
        connection_offset,
        connection_len,
        boundary_prefix_offset,
        boundary_prefix_len,
        boundary_suffix_offset,
        boundary_suffix_len,
        segmenter_offset,
        segmenter_len: segmenter_len as u64,
        total_len,
    };
    header.encode(&mut out[..HEADER_SIZE]);
    validate_header(&out)?;
    Ok(out)
}

fn validate_compile_inputs(
    entries: &[InputEntry],
    pos_size: usize,
    connection_matrix: &[i16],
    boundary_prefix_costs: &[i16],
    boundary_suffix_costs: &[i16],
    segmenter_matrix: &[bool],
) -> Result<(), DictError> {
    if pos_size == 0 || pos_size > 65_536 {
        return Err(invalid_data("pos_size must be in 1..=65536"));
    }
    let pos_square = pos_size
        .checked_mul(pos_size)
        .ok_or(DictError::InvalidFormatArithmetic)?;
    if connection_matrix.len() != pos_square {
        return Err(invalid_data(format!(
            "connection matrix length {} does not equal pos_size^2 {pos_square}",
            connection_matrix.len()
        )));
    }
    if boundary_prefix_costs.len() != pos_size || boundary_suffix_costs.len() != pos_size {
        return Err(invalid_data(
            "boundary cost arrays must both have pos_size elements",
        ));
    }
    if segmenter_matrix.len() != pos_square {
        return Err(invalid_data(format!(
            "segmenter matrix length {} does not equal pos_size^2 {pos_square}",
            segmenter_matrix.len()
        )));
    }
    ensure_u32_len(entries.len(), "entry count")?;
    for (index, entry) in entries.iter().enumerate() {
        if entry.reading.is_empty() {
            return Err(invalid_data(format!("entry {index} has an empty reading")));
        }
        if entry.surface.len() > usize::from(u16::MAX) {
            return Err(invalid_data(format!(
                "entry {index} surface exceeds u16 length"
            )));
        }
        if usize::from(entry.lid) >= pos_size || usize::from(entry.rid) >= pos_size {
            return Err(invalid_data(format!(
                "entry {index} POS id is outside pos_size"
            )));
        }
    }
    Ok(())
}

fn begin_section(out: &mut Vec<u8>) -> u64 {
    let aligned = align8_len(out.len());
    out.resize(aligned, 0);
    aligned as u64
}

fn build_flat_trie(groups: &[ReadingGroup]) -> Result<(Vec<FlatNode>, Vec<FlatEdge>), DictError> {
    let mut nodes = vec![FlatNode::default()];
    let mut edges = Vec::new();
    fill_trie_node(0, groups, 0, groups.len(), 0, &mut nodes, &mut edges)?;
    Ok((nodes, edges))
}

fn group_end_for_key(
    groups: &[ReadingGroup],
    start: usize,
    end: usize,
    depth: usize,
    key: u32,
) -> usize {
    let mut cursor = start + 1;
    while cursor < end && groups[cursor].key[depth] == key {
        cursor += 1;
    }
    cursor
}

fn fill_trie_node(
    node_index: usize,
    groups: &[ReadingGroup],
    start: usize,
    end: usize,
    depth: usize,
    nodes: &mut Vec<FlatNode>,
    edges: &mut Vec<FlatEdge>,
) -> Result<(), DictError> {
    let mut cursor = start;
    let (entry_start, entry_len) = if cursor < end && groups[cursor].key.len() == depth {
        let group = &groups[cursor];
        cursor += 1;
        (group.entry_start, group.entry_len)
    } else {
        (0, 0)
    };

    let mut child_count = 0_usize;
    let mut scan = cursor;
    while scan < end {
        let key = groups[scan].key[depth];
        child_count += 1;
        scan = group_end_for_key(groups, scan, end, depth, key);
    }

    let child_start = edges.len();
    ensure_u32_len(child_start + child_count, "trie edge count")?;
    edges.resize(child_start + child_count, FlatEdge::default());

    scan = cursor;
    let mut edge_pos = child_start;
    while scan < end {
        let key = groups[scan].key[depth];
        let child_index = nodes.len();
        ensure_u32_len(child_index, "trie node count")?;
        nodes.push(FlatNode::default());
        edges[edge_pos] = FlatEdge {
            key,
            child: child_index as u32,
        };
        edge_pos += 1;
        scan = group_end_for_key(groups, scan, end, depth, key);
    }

    scan = cursor;
    edge_pos = child_start;
    while scan < end {
        let key = groups[scan].key[depth];
        let group_end = group_end_for_key(groups, scan, end, depth, key);
        let child_index = usize::try_from(edges[edge_pos].child)
            .map_err(|_| invalid_data("trie child index overflow"))?;
        fill_trie_node(
            child_index,
            groups,
            scan,
            group_end,
            depth + 1,
            nodes,
            edges,
        )?;
        edge_pos += 1;
        scan = group_end;
    }

    nodes[node_index] = FlatNode {
        child_start: u32::try_from(child_start)
            .map_err(|_| invalid_data("trie edge start overflow"))?,
        child_len: u32::try_from(child_count)
            .map_err(|_| invalid_data("trie child count overflow"))?,
        entry_start,
        entry_len,
    };
    Ok(())
}

pub fn compile_mozc_dir(
    mozc_dir: &Path,
    out_path: &Path,
    overlays: &[&Path],
) -> Result<CompileStats, DictError> {
    compile_dir(mozc_dir, None, out_path, overlays)
}
pub fn compile_mozc_and_sudachi_dir(
    mozc_dir: &Path,
    sudachi_dir: &Path,
    out_path: &Path,
    overlays: &[&Path],
) -> Result<CompileStats, DictError> {
    compile_dir(mozc_dir, Some(sudachi_dir), out_path, overlays)
}
fn compile_dir(
    mozc_dir: &Path,
    sudachi: Option<&Path>,
    out_path: &Path,
    overlays: &[&Path],
) -> Result<CompileStats, DictError> {
    let id_path = mozc_dir.join("id.def");
    let connection_path = mozc_dir.join("connection_single_column.txt");
    let boundary_path = mozc_dir.join("boundary.def");
    let segmenter_path = mozc_dir.join("segmenter.def");

    let pos_features = load_pos_features(&id_path)?;
    let (pos_size, connection_matrix) = load_connection_matrix(&connection_path)?;
    if pos_features.len() != pos_size {
        return Err(invalid_data(format!(
            "id.def contains {} POS entries but connection matrix declares {pos_size}",
            pos_features.len()
        )));
    }

    let (boundary_prefix_costs, boundary_suffix_costs) =
        compile_boundary_costs(&boundary_path, &pos_features, pos_size)?;
    let segmenter_matrix = compile_segmenter_matrix(&segmenter_path, &pos_features, pos_size)?;

    let mut entries = load_dictionary_entries(mozc_dir)?;
    let common_noun_id = resolve_common_noun_id(&pos_features, pos_size)?;
    if let Some(dir) = sudachi {
        crate::sudachi::merge(dir, &mut entries, &pos_features, common_noun_id)?;
    }
    const DEFAULT_OVERLAYS: &[&str] = &["symbols_emoji.tsv", "mozc_default.tsv"];
    let automatic_overlays = if overlays.is_empty() {
        discover_default_overlays(mozc_dir, DEFAULT_OVERLAYS)
    } else {
        Vec::new()
    };
    let overlay_paths: Vec<&Path> = overlays
        .iter()
        .copied()
        .chain(automatic_overlays.iter().map(PathBuf::as_path))
        .collect();
    if !overlay_paths.is_empty() {
        let mut seen: std::collections::HashSet<(String, String)> = entries
            .iter()
            .map(|entry| (entry.reading.clone(), entry.surface.clone()))
            .collect();
        for overlay in overlay_paths {
            for entry in load_overlay_entries(overlay, common_noun_id)? {
                if seen.insert((entry.reading.clone(), entry.surface.clone())) {
                    entries.push(entry);
                }
            }
        }
    }

    let bytes = compile_from_entries(
        &entries,
        pos_size,
        &connection_matrix,
        &boundary_prefix_costs,
        &boundary_suffix_costs,
        &segmenter_matrix,
    )?;
    let header = validate_header(&bytes)?;
    fs::write(out_path, &bytes)?;

    Ok(CompileStats {
        entry_count: entries.len(),
        unique_readings: header.unique_reading_count as usize,
        pos_size,
        trie_nodes: header.trie_node_count as usize,
        file_bytes: bytes.len(),
    })
}

fn discover_default_overlays(mozc_dir: &Path, names: &[&str]) -> Vec<PathBuf> {
    let Some(overlay_dir) = mozc_dir.parent().map(|parent| parent.join("overlays")) else {
        return Vec::new();
    };
    if !overlay_dir.is_dir() {
        return Vec::new();
    }
    names
        .iter()
        .map(|name| overlay_dir.join(name))
        .filter(|path| path.is_file())
        .collect()
}

fn resolve_common_noun_id(pos_features: &[String], pos_size: usize) -> Result<u16, DictError> {
    if let Some((index, _)) = pos_features
        .iter()
        .enumerate()
        .find(|(_, feature)| feature.as_str() == "名詞,一般,*,*,*,*,*")
    {
        return u16::try_from(index)
            .map_err(|_| invalid_data("common noun POS id does not fit in u16"));
    }
    if pos_size > 1851 {
        Ok(1851)
    } else {
        Err(invalid_data(
            "cannot resolve common noun POS id and fallback 1851 is out of range",
        ))
    }
}

fn load_pos_features(path: &Path) -> Result<Vec<String>, DictError> {
    let text = fs::read_to_string(path)?;
    let mut indexed = Vec::new();
    let mut max_id = 0_usize;
    for (line_number, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut fields = trimmed.split_whitespace();
        let id_text = fields.next().ok_or_else(|| {
            invalid_data(format!(
                "{}:{} missing POS id",
                path.display(),
                line_number + 1
            ))
        })?;
        let feature = fields.next().ok_or_else(|| {
            invalid_data(format!(
                "{}:{} missing POS feature",
                path.display(),
                line_number + 1
            ))
        })?;
        let id: usize = id_text.parse().map_err(|_| {
            invalid_data(format!(
                "{}:{} invalid POS id {id_text:?}",
                path.display(),
                line_number + 1
            ))
        })?;
        max_id = max_id.max(id);
        indexed.push((id, feature.to_string()));
    }
    if indexed.is_empty() {
        return Err(invalid_data(format!(
            "{} contains no POS entries",
            path.display()
        )));
    }

    let mut slots = vec![None; max_id + 1];
    for (id, feature) in indexed {
        if slots[id].is_some() {
            return Err(invalid_data(format!(
                "{} duplicate POS id {id}",
                path.display()
            )));
        }
        slots[id] = Some(feature);
    }
    let mut features = Vec::with_capacity(slots.len());
    for (id, slot) in slots.into_iter().enumerate() {
        features.push(
            slot.ok_or_else(|| {
                invalid_data(format!("{} has a gap at POS id {id}", path.display()))
            })?,
        );
    }
    Ok(features)
}

fn parse_integer_token(token: &[u8]) -> Option<i64> {
    if token.is_empty() {
        return None;
    }
    let (negative, digits) = if token[0] == b'-' {
        (true, &token[1..])
    } else {
        (false, token)
    };
    if digits.is_empty() {
        return None;
    }
    let mut value = 0_i64;
    for digit in digits {
        if !digit.is_ascii_digit() {
            return None;
        }
        value = value
            .checked_mul(10)?
            .checked_add(i64::from(digit - b'0'))?;
    }
    Some(if negative { -value } else { value })
}

fn load_connection_matrix(path: &Path) -> Result<(usize, Vec<i16>), DictError> {
    let bytes = fs::read(path)?;
    let mut tokens = bytes
        .split(|byte| byte.is_ascii_whitespace())
        .filter(|token| !token.is_empty());
    let first = tokens
        .next()
        .ok_or_else(|| invalid_data(format!("{} is empty", path.display())))?;
    let pos_size = usize::try_from(
        parse_integer_token(first)
            .ok_or_else(|| invalid_data(format!("{} has invalid POS size", path.display())))?,
    )
    .map_err(|_| invalid_data(format!("{} has negative POS size", path.display())))?;
    if pos_size == 0 || pos_size > 65_536 {
        return Err(invalid_data(format!(
            "{} POS size {pos_size} is outside supported range",
            path.display()
        )));
    }
    let expected = pos_size
        .checked_mul(pos_size)
        .ok_or(DictError::InvalidFormatArithmetic)?;
    let mut matrix = Vec::with_capacity(expected);
    for token in tokens {
        let value = parse_integer_token(token).ok_or_else(|| {
            invalid_data(format!(
                "{} contains a non-integer connection cost",
                path.display()
            ))
        })?;
        let cost = i16::try_from(value).map_err(|_| {
            invalid_data(format!(
                "{} connection cost {value} does not fit in i16",
                path.display()
            ))
        })?;
        matrix.push(cost);
    }
    if matrix.len() != expected {
        return Err(invalid_data(format!(
            "{} contains {} connection values, expected {expected}",
            path.display(),
            matrix.len()
        )));
    }
    Ok((pos_size, matrix))
}

struct BoundaryRule {
    is_prefix: bool,
    pattern: PosPattern,
    cost: i16,
}

fn compile_boundary_costs(
    path: &Path,
    pos_features: &[String],
    pos_size: usize,
) -> Result<(Vec<i16>, Vec<i16>), DictError> {
    let text = fs::read_to_string(path)?;
    let mut rules = Vec::new();
    for (line_number, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = trimmed.split_whitespace().collect();
        if fields.len() < 3 {
            return Err(invalid_data(format!(
                "{}:{} malformed boundary rule",
                path.display(),
                line_number + 1
            )));
        }
        let is_prefix = match fields[0] {
            "PREFIX" => true,
            "SUFFIX" => false,
            other => {
                return Err(invalid_data(format!(
                    "{}:{} unknown boundary label {other:?}",
                    path.display(),
                    line_number + 1
                )));
            }
        };
        let cost_value: i32 = fields[2].parse().map_err(|_| {
            invalid_data(format!(
                "{}:{} invalid boundary cost {:?}",
                path.display(),
                line_number + 1,
                fields[2]
            ))
        })?;
        let cost = i16::try_from(cost_value).map_err(|_| {
            invalid_data(format!(
                "{}:{} boundary cost {cost_value} does not fit in i16",
                path.display(),
                line_number + 1
            ))
        })?;
        rules.push(BoundaryRule {
            is_prefix,
            pattern: PosPattern::parse(fields[1])?,
            cost,
        });
    }

    let mut prefix = vec![0_i16; pos_size];
    let mut suffix = vec![0_i16; pos_size];
    for (index, feature) in pos_features.iter().enumerate() {
        for rule in rules.iter().filter(|rule| rule.is_prefix) {
            if rule.pattern.matches(feature) {
                prefix[index] = rule.cost;
                break;
            }
        }
        for rule in rules.iter().filter(|rule| !rule.is_prefix) {
            if rule.pattern.matches(feature) {
                suffix[index] = rule.cost;
                break;
            }
        }
    }
    Ok((prefix, suffix))
}

struct SegmenterRule {
    left: PosPattern,
    right: PosPattern,
    is_boundary: bool,
}

fn compile_segmenter_matrix(
    path: &Path,
    pos_features: &[String],
    pos_size: usize,
) -> Result<Vec<bool>, DictError> {
    let text = fs::read_to_string(path)?;
    let mut rules = Vec::new();
    for (line_number, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = trimmed.split_whitespace().collect();
        if fields.len() != 3 {
            return Err(invalid_data(format!(
                "{}:{} malformed segmenter rule",
                path.display(),
                line_number + 1
            )));
        }
        let is_boundary = match fields[2].to_ascii_lowercase().as_str() {
            "true" => true,
            "false" => false,
            other => {
                return Err(invalid_data(format!(
                    "{}:{} invalid segmenter boolean {other:?}",
                    path.display(),
                    line_number + 1
                )));
            }
        };
        rules.push(SegmenterRule {
            left: PosPattern::parse(fields[0])?,
            right: PosPattern::parse(fields[1])?,
            is_boundary,
        });
    }

    let matrix_len = pos_size
        .checked_mul(pos_size)
        .ok_or(DictError::InvalidFormatArithmetic)?;
    let mut matrix = vec![true; matrix_len];
    let mut already_set = vec![false; matrix_len];
    for rule in &rules {
        let left_mask: Vec<bool> = pos_features
            .iter()
            .map(|feature| rule.left.matches(feature))
            .collect();
        let right_mask: Vec<bool> = pos_features
            .iter()
            .map(|feature| rule.right.matches(feature))
            .collect();
        for (left_rid, left_matches) in left_mask.iter().copied().enumerate() {
            if !left_matches {
                continue;
            }
            let row = left_rid * pos_size;
            for (right_lid, right_matches) in right_mask.iter().copied().enumerate() {
                let index = row + right_lid;
                if right_matches && !already_set[index] {
                    matrix[index] = rule.is_boundary;
                    already_set[index] = true;
                }
            }
        }
    }
    for id in 0..pos_size {
        matrix[id] = true;
        matrix[id * pos_size] = true;
    }
    Ok(matrix)
}

fn dictionary_files(mozc_dir: &Path) -> Result<Vec<PathBuf>, DictError> {
    let mut files = Vec::new();
    for entry in fs::read_dir(mozc_dir)? {
        let path = entry?.path();
        let is_dictionary = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("dictionary") && name.ends_with(".txt"));
        if is_dictionary {
            files.push(path);
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(invalid_data(format!(
            "{} contains no dictionaryNN.txt files",
            mozc_dir.display()
        )));
    }
    Ok(files)
}

fn parse_i16_field(
    value: &str,
    what: &str,
    path: &Path,
    line_number: usize,
) -> Result<i16, DictError> {
    let parsed: i32 = value.parse().map_err(|_| {
        invalid_data(format!(
            "{}:{} invalid {what} {value:?}",
            path.display(),
            line_number
        ))
    })?;
    i16::try_from(parsed).map_err(|_| {
        invalid_data(format!(
            "{}:{} {what} {parsed} does not fit in i16",
            path.display(),
            line_number
        ))
    })
}

fn parse_u16_field(
    value: &str,
    what: &str,
    path: &Path,
    line_number: usize,
) -> Result<u16, DictError> {
    value.parse().map_err(|_| {
        invalid_data(format!(
            "{}:{} invalid {what} {value:?}",
            path.display(),
            line_number
        ))
    })
}

fn load_dictionary_entries(mozc_dir: &Path) -> Result<Vec<InputEntry>, DictError> {
    let files = dictionary_files(mozc_dir)?;
    let total_bytes: usize = files
        .iter()
        .filter_map(|path| path.metadata().ok())
        .map(|metadata| metadata.len() as usize)
        .sum();
    let estimated_entries = (total_bytes / 40).max(16);
    let mut entries = Vec::with_capacity(estimated_entries);

    for path in files {
        let text = fs::read_to_string(&path)?;
        for (line_index, line) in text.lines().enumerate() {
            if line.is_empty() {
                continue;
            }
            let line_number = line_index + 1;
            let mut fields = line.split('\t');
            let reading = fields.next().unwrap_or_default();
            let lid_text = fields.next();
            let rid_text = fields.next();
            let cost_text = fields.next();
            let surface = fields.next();
            let (Some(lid_text), Some(rid_text), Some(cost_text), Some(surface)) =
                (lid_text, rid_text, cost_text, surface)
            else {
                return Err(invalid_data(format!(
                    "{}:{} malformed dictionary row",
                    path.display(),
                    line_number
                )));
            };
            if let Some(label) = fields.next()
                && (label != "SPELLING_CORRECTION" || fields.next().is_some())
            {
                return Err(invalid_data(format!(
                    "{}:{} dictionary row has unsupported extra fields",
                    path.display(),
                    line_number
                )));
            }
            let lid = parse_u16_field(lid_text, "lid", &path, line_number)?;
            let rid = parse_u16_field(rid_text, "rid", &path, line_number)?;
            let cost = parse_i16_field(cost_text, "cost", &path, line_number)?;
            entries.push(InputEntry::new(reading, surface, lid, rid, cost));
        }
    }
    Ok(entries)
}

fn load_overlay_entries(path: &Path, default_pos_id: u16) -> Result<Vec<InputEntry>, DictError> {
    let text = fs::read_to_string(path)?;
    let mut entries = Vec::new();
    for (line_index, line) in text.lines().enumerate() {
        let line_number = line_index + 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() != 3 && fields.len() != 5 {
            return Err(invalid_data(format!(
                "{}:{} overlay row must have 3 or 5 tab-separated fields",
                path.display(),
                line_number
            )));
        }
        let cost = parse_i16_field(fields[2], "overlay cost", path, line_number)?;
        let (lid, rid) = if fields.len() == 5 {
            (
                parse_u16_field(fields[3], "overlay lid", path, line_number)?,
                parse_u16_field(fields[4], "overlay rid", path, line_number)?,
            )
        } else {
            (default_pos_id, default_pos_id)
        };
        entries.push(InputEntry::new(fields[0], fields[1], lid, rid, cost));
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_discovery_loads_only_explicit_default_manifest() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "kotoha_overlay_discovery_{}_{unique}",
            std::process::id()
        ));
        let mozc = root.join("mozc_oss");
        let overlays = root.join("overlays");
        fs::create_dir_all(&mozc).unwrap();
        fs::create_dir_all(&overlays).unwrap();
        let second = overlays.join("mozc_default.tsv");
        let first = overlays.join("symbols_emoji.tsv");
        fs::write(&second, "").unwrap();
        fs::write(&first, "").unwrap();
        fs::write(overlays.join("extra_untracked.tsv"), "bad").unwrap();
        fs::create_dir(overlays.join("directory.tsv")).unwrap();

        assert_eq!(
            discover_default_overlays(&mozc, &["symbols_emoji.tsv", "mozc_default.tsv"]),
            vec![first, second]
        );
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn integer_parser_accepts_signed_decimal() {
        assert_eq!(parse_integer_token(b"123"), Some(123));
        assert_eq!(parse_integer_token(b"-42"), Some(-42));
        assert_eq!(parse_integer_token(b"x"), None);
        assert_eq!(parse_integer_token(b""), None);
    }
}
