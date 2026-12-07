use crate::DictError;

pub(crate) const MAGIC: [u8; 8] = *b"KOTOHAD1";
pub(crate) const VERSION: u16 = 1;
pub(crate) const HEADER_SIZE: usize = 176;
pub(crate) const TRIE_NODE_SIZE: usize = 16;
pub(crate) const TRIE_EDGE_SIZE: usize = 8;
pub(crate) const PACKED_ENTRY_SIZE: usize = 12;
pub(crate) const SECTION_ALIGNMENT: u64 = 8;

const OFF_MAGIC: usize = 0;
const OFF_VERSION: usize = 8;
const OFF_HEADER_SIZE: usize = 10;
const OFF_POS_SIZE: usize = 12;
const OFF_ENTRY_COUNT: usize = 16;
const OFF_TRIE_NODE_COUNT: usize = 20;
const OFF_TRIE_EDGE_COUNT: usize = 24;
const OFF_UNIQUE_READING_COUNT: usize = 28;
const OFF_TRIE_NODES_OFFSET: usize = 32;
const OFF_TRIE_NODES_LEN: usize = 40;
const OFF_TRIE_EDGES_OFFSET: usize = 48;
const OFF_TRIE_EDGES_LEN: usize = 56;
const OFF_ENTRIES_OFFSET: usize = 64;
const OFF_ENTRIES_LEN: usize = 72;
const OFF_SURFACES_OFFSET: usize = 80;
const OFF_SURFACES_LEN: usize = 88;
const OFF_CONNECTION_OFFSET: usize = 96;
const OFF_CONNECTION_LEN: usize = 104;
const OFF_BOUNDARY_PREFIX_OFFSET: usize = 112;
const OFF_BOUNDARY_PREFIX_LEN: usize = 120;
const OFF_BOUNDARY_SUFFIX_OFFSET: usize = 128;
const OFF_BOUNDARY_SUFFIX_LEN: usize = 136;
const OFF_SEGMENTER_OFFSET: usize = 144;
const OFF_SEGMENTER_LEN: usize = 152;
const OFF_TOTAL_LEN: usize = 160;
const OFF_RESERVED: usize = 168;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Header {
    pub(crate) pos_size: u32,
    pub(crate) entry_count: u32,
    pub(crate) trie_node_count: u32,
    pub(crate) trie_edge_count: u32,
    pub(crate) unique_reading_count: u32,
    pub(crate) trie_nodes_offset: u64,
    pub(crate) trie_nodes_len: u64,
    pub(crate) trie_edges_offset: u64,
    pub(crate) trie_edges_len: u64,
    pub(crate) entries_offset: u64,
    pub(crate) entries_len: u64,
    pub(crate) surfaces_offset: u64,
    pub(crate) surfaces_len: u64,
    pub(crate) connection_offset: u64,
    pub(crate) connection_len: u64,
    pub(crate) boundary_prefix_offset: u64,
    pub(crate) boundary_prefix_len: u64,
    pub(crate) boundary_suffix_offset: u64,
    pub(crate) boundary_suffix_len: u64,
    pub(crate) segmenter_offset: u64,
    pub(crate) segmenter_len: u64,
    pub(crate) total_len: u64,
}

impl Header {
    pub(crate) fn encode(self, out: &mut [u8]) {
        debug_assert!(out.len() >= HEADER_SIZE);
        out[OFF_MAGIC..OFF_MAGIC + 8].copy_from_slice(&MAGIC);
        write_u16_raw(out, OFF_VERSION, VERSION);
        write_u16_raw(out, OFF_HEADER_SIZE, HEADER_SIZE as u16);
        write_u32_raw(out, OFF_POS_SIZE, self.pos_size);
        write_u32_raw(out, OFF_ENTRY_COUNT, self.entry_count);
        write_u32_raw(out, OFF_TRIE_NODE_COUNT, self.trie_node_count);
        write_u32_raw(out, OFF_TRIE_EDGE_COUNT, self.trie_edge_count);
        write_u32_raw(out, OFF_UNIQUE_READING_COUNT, self.unique_reading_count);
        write_u64_raw(out, OFF_TRIE_NODES_OFFSET, self.trie_nodes_offset);
        write_u64_raw(out, OFF_TRIE_NODES_LEN, self.trie_nodes_len);
        write_u64_raw(out, OFF_TRIE_EDGES_OFFSET, self.trie_edges_offset);
        write_u64_raw(out, OFF_TRIE_EDGES_LEN, self.trie_edges_len);
        write_u64_raw(out, OFF_ENTRIES_OFFSET, self.entries_offset);
        write_u64_raw(out, OFF_ENTRIES_LEN, self.entries_len);
        write_u64_raw(out, OFF_SURFACES_OFFSET, self.surfaces_offset);
        write_u64_raw(out, OFF_SURFACES_LEN, self.surfaces_len);
        write_u64_raw(out, OFF_CONNECTION_OFFSET, self.connection_offset);
        write_u64_raw(out, OFF_CONNECTION_LEN, self.connection_len);
        write_u64_raw(out, OFF_BOUNDARY_PREFIX_OFFSET, self.boundary_prefix_offset);
        write_u64_raw(out, OFF_BOUNDARY_PREFIX_LEN, self.boundary_prefix_len);
        write_u64_raw(out, OFF_BOUNDARY_SUFFIX_OFFSET, self.boundary_suffix_offset);
        write_u64_raw(out, OFF_BOUNDARY_SUFFIX_LEN, self.boundary_suffix_len);
        write_u64_raw(out, OFF_SEGMENTER_OFFSET, self.segmenter_offset);
        write_u64_raw(out, OFF_SEGMENTER_LEN, self.segmenter_len);
        write_u64_raw(out, OFF_TOTAL_LEN, self.total_len);
        write_u64_raw(out, OFF_RESERVED, 0);
    }

    fn decode(bytes: &[u8]) -> Result<Self, DictError> {
        if bytes.len() < HEADER_SIZE {
            return Err(DictError::Truncated {
                actual: bytes.len() as u64,
                expected: HEADER_SIZE as u64,
            });
        }
        if bytes[OFF_MAGIC..OFF_MAGIC + 8] != MAGIC {
            return Err(DictError::InvalidMagic);
        }
        let version = read_u16(bytes, OFF_VERSION).ok_or(DictError::InvalidHeader)?;
        if version != VERSION {
            return Err(DictError::UnsupportedVersion(version));
        }
        let header_size = read_u16(bytes, OFF_HEADER_SIZE).ok_or(DictError::InvalidHeader)?;
        if usize::from(header_size) != HEADER_SIZE {
            return Err(DictError::InvalidHeaderSize(header_size));
        }
        Ok(Self {
            pos_size: read_u32(bytes, OFF_POS_SIZE).ok_or(DictError::InvalidHeader)?,
            entry_count: read_u32(bytes, OFF_ENTRY_COUNT).ok_or(DictError::InvalidHeader)?,
            trie_node_count: read_u32(bytes, OFF_TRIE_NODE_COUNT)
                .ok_or(DictError::InvalidHeader)?,
            trie_edge_count: read_u32(bytes, OFF_TRIE_EDGE_COUNT)
                .ok_or(DictError::InvalidHeader)?,
            unique_reading_count: read_u32(bytes, OFF_UNIQUE_READING_COUNT)
                .ok_or(DictError::InvalidHeader)?,
            trie_nodes_offset: read_u64(bytes, OFF_TRIE_NODES_OFFSET)
                .ok_or(DictError::InvalidHeader)?,
            trie_nodes_len: read_u64(bytes, OFF_TRIE_NODES_LEN).ok_or(DictError::InvalidHeader)?,
            trie_edges_offset: read_u64(bytes, OFF_TRIE_EDGES_OFFSET)
                .ok_or(DictError::InvalidHeader)?,
            trie_edges_len: read_u64(bytes, OFF_TRIE_EDGES_LEN).ok_or(DictError::InvalidHeader)?,
            entries_offset: read_u64(bytes, OFF_ENTRIES_OFFSET).ok_or(DictError::InvalidHeader)?,
            entries_len: read_u64(bytes, OFF_ENTRIES_LEN).ok_or(DictError::InvalidHeader)?,
            surfaces_offset: read_u64(bytes, OFF_SURFACES_OFFSET)
                .ok_or(DictError::InvalidHeader)?,
            surfaces_len: read_u64(bytes, OFF_SURFACES_LEN).ok_or(DictError::InvalidHeader)?,
            connection_offset: read_u64(bytes, OFF_CONNECTION_OFFSET)
                .ok_or(DictError::InvalidHeader)?,
            connection_len: read_u64(bytes, OFF_CONNECTION_LEN).ok_or(DictError::InvalidHeader)?,
            boundary_prefix_offset: read_u64(bytes, OFF_BOUNDARY_PREFIX_OFFSET)
                .ok_or(DictError::InvalidHeader)?,
            boundary_prefix_len: read_u64(bytes, OFF_BOUNDARY_PREFIX_LEN)
                .ok_or(DictError::InvalidHeader)?,
            boundary_suffix_offset: read_u64(bytes, OFF_BOUNDARY_SUFFIX_OFFSET)
                .ok_or(DictError::InvalidHeader)?,
            boundary_suffix_len: read_u64(bytes, OFF_BOUNDARY_SUFFIX_LEN)
                .ok_or(DictError::InvalidHeader)?,
            segmenter_offset: read_u64(bytes, OFF_SEGMENTER_OFFSET)
                .ok_or(DictError::InvalidHeader)?,
            segmenter_len: read_u64(bytes, OFF_SEGMENTER_LEN).ok_or(DictError::InvalidHeader)?,
            total_len: read_u64(bytes, OFF_TOTAL_LEN).ok_or(DictError::InvalidHeader)?,
        })
    }
}

fn write_u16_raw(out: &mut [u8], offset: usize, value: u16) {
    out[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn write_u32_raw(out: &mut [u8], offset: usize, value: u32) {
    out[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn write_u64_raw(out: &mut [u8], offset: usize, value: u64) {
    out[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

pub(crate) fn slice_at(bytes: &[u8], offset: usize, len: usize) -> Option<&[u8]> {
    let end = offset.checked_add(len)?;
    bytes.get(offset..end)
}

pub(crate) fn read_u16(bytes: &[u8], offset: usize) -> Option<u16> {
    let raw = slice_at(bytes, offset, 2)?;
    Some(u16::from_le_bytes([raw[0], raw[1]]))
}

pub(crate) fn read_i16(bytes: &[u8], offset: usize) -> Option<i16> {
    read_u16(bytes, offset).map(|value| value as i16)
}

pub(crate) fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let raw = slice_at(bytes, offset, 4)?;
    Some(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
}

pub(crate) fn read_u64(bytes: &[u8], offset: usize) -> Option<u64> {
    let raw = slice_at(bytes, offset, 8)?;
    Some(u64::from_le_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]))
}

fn checked_u64_len(count: u64, item_size: u64) -> Result<u64, DictError> {
    count
        .checked_mul(item_size)
        .ok_or(DictError::InvalidFormatArithmetic)
}

fn expect_len(section: &'static str, actual: u64, expected: u64) -> Result<(), DictError> {
    if actual == expected {
        Ok(())
    } else {
        Err(DictError::SectionLengthMismatch {
            section,
            actual,
            expected,
        })
    }
}

pub(crate) fn validate_header(bytes: &[u8]) -> Result<Header, DictError> {
    let header = Header::decode(bytes)?;
    if header.total_len != bytes.len() as u64 {
        return Err(DictError::Truncated {
            actual: bytes.len() as u64,
            expected: header.total_len,
        });
    }
    if header.pos_size == 0 || header.pos_size > 65_536 {
        return Err(DictError::InvalidData(
            "pos_size must be in 1..=65536".to_string(),
        ));
    }
    if header.trie_node_count == 0 {
        return Err(DictError::InvalidData(
            "dictionary must contain a root trie node".to_string(),
        ));
    }

    let pos_size = u64::from(header.pos_size);
    let pos_square = pos_size
        .checked_mul(pos_size)
        .ok_or(DictError::InvalidFormatArithmetic)?;

    expect_len(
        "trie_nodes",
        header.trie_nodes_len,
        checked_u64_len(u64::from(header.trie_node_count), TRIE_NODE_SIZE as u64)?,
    )?;
    expect_len(
        "trie_edges",
        header.trie_edges_len,
        checked_u64_len(u64::from(header.trie_edge_count), TRIE_EDGE_SIZE as u64)?,
    )?;
    expect_len(
        "entries",
        header.entries_len,
        checked_u64_len(u64::from(header.entry_count), PACKED_ENTRY_SIZE as u64)?,
    )?;
    expect_len(
        "connection",
        header.connection_len,
        checked_u64_len(pos_square, 2)?,
    )?;
    expect_len(
        "boundary_prefix",
        header.boundary_prefix_len,
        checked_u64_len(pos_size, 2)?,
    )?;
    expect_len(
        "boundary_suffix",
        header.boundary_suffix_len,
        checked_u64_len(pos_size, 2)?,
    )?;
    expect_len("segmenter", header.segmenter_len, pos_square.div_ceil(8))?;

    let sections = [
        (
            "trie_nodes",
            header.trie_nodes_offset,
            header.trie_nodes_len,
        ),
        (
            "trie_edges",
            header.trie_edges_offset,
            header.trie_edges_len,
        ),
        ("entries", header.entries_offset, header.entries_len),
        ("surfaces", header.surfaces_offset, header.surfaces_len),
        (
            "connection",
            header.connection_offset,
            header.connection_len,
        ),
        (
            "boundary_prefix",
            header.boundary_prefix_offset,
            header.boundary_prefix_len,
        ),
        (
            "boundary_suffix",
            header.boundary_suffix_offset,
            header.boundary_suffix_len,
        ),
        ("segmenter", header.segmenter_offset, header.segmenter_len),
    ];

    let mut cursor = HEADER_SIZE as u64;
    for (name, offset, len) in sections {
        if offset % SECTION_ALIGNMENT != 0 {
            return Err(DictError::SectionAlignment(name));
        }
        if offset < cursor {
            return Err(DictError::SectionOrdering);
        }
        let end = offset
            .checked_add(len)
            .ok_or(DictError::InvalidFormatArithmetic)?;
        if end > header.total_len {
            return Err(DictError::SectionOutOfBounds(name));
        }
        cursor = end;
    }

    let surfaces_offset =
        usize::try_from(header.surfaces_offset).map_err(|_| DictError::InvalidFormatArithmetic)?;
    let surfaces_len =
        usize::try_from(header.surfaces_len).map_err(|_| DictError::InvalidFormatArithmetic)?;
    let surfaces = slice_at(bytes, surfaces_offset, surfaces_len)
        .ok_or(DictError::SectionOutOfBounds("surfaces"))?;
    if std::str::from_utf8(surfaces).is_err() {
        return Err(DictError::InvalidData(
            "surfaces section is not valid UTF-8".to_string(),
        ));
    }

    Ok(header)
}

pub(crate) fn align8_len(len: usize) -> usize {
    (len + 7) & !7
}

pub(crate) fn set_bit(bytes: &mut [u8], index: usize, value: bool) {
    if value {
        bytes[index / 8] |= 1 << (index % 8);
    }
}

pub(crate) fn get_bit(bytes: &[u8], index: usize) -> Option<bool> {
    let byte = bytes.get(index / 8)?;
    Some((byte & (1 << (index % 8))) != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_size_matches_layout() {
        assert_eq!(HEADER_SIZE % 8, 0);
        assert_eq!(OFF_TOTAL_LEN + 8 + 8, HEADER_SIZE);
    }
}
