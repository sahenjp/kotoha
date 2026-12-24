//! Memory-mapped dictionary: sorted readings, entries, and the bigram matrix.

use crate::kana;
use std::{fs::File, io, path::Path};

pub const MAGIC: &[u8; 8] = b"KOTOHA10";
pub const HEADER: usize = 128;
/// Number of proper-noun ids in Mozc's id.def, starting at the general one.
const NAMES: u16 = 10;

/// Section order in the file; each header slot holds an offset in 16-byte units.
#[derive(Clone, Copy)]
#[repr(usize)]
enum Sec {
    Bucket,
    KeyOff,
    Keys,
    EntOff,
    Entries,
    Surfaces,
    Conn,
    Prefix,
    Suffix,
    Bound,
    LatinOff,
    Latin,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Entry {
    surf: u32,
    pub lid: u16,
    pub rid: u16,
    pub cost: i16,
    len: u8,
    flags: u8,
}

/// POS ids the engine assigns to words outside the dictionary.
#[derive(Clone, Copy)]
pub struct Ids {
    pub general: u16,
    pub proper: u16,
    pub digit: u16,
}

pub struct Dict {
    map: memmap2::Mmap,
    pub ids: Ids,
    pub keys: usize,
    pub entries: usize,
    pub pos: usize,
    latin: usize,
    off: [usize; 13],
}

fn bad(m: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.to_owned())
}

impl Dict {
    pub fn open(path: &Path) -> io::Result<Self> {
        // SAFETY: installs replace the file by rename, so the mapping is stable.
        let map = unsafe { memmap2::Mmap::map(&File::open(path)?)? };
        if map.len() < HEADER || &map[..8] != MAGIC {
            return Err(bad("not a Kotoha 1.0 dictionary"));
        }
        let word = |i: usize| u32::from_le_bytes(map[8 + i * 4..12 + i * 4].try_into().unwrap()) as usize;
        let (keys, entries, pos, latin) = (word(0), word(1), word(2), word(3));
        let ids = Ids { general: word(17) as u16, proper: word(18) as u16, digit: word(19) as u16 };
        let mut off = [0; 13];
        for (i, o) in off.iter_mut().enumerate() {
            *o = word(4 + i) * 16;
        }
        let need = [
            65537 * 4,
            (keys + 1) * 4,
            0,
            (keys + 1) * 4,
            entries * 12,
            0,
            pos * pos * 2 + 2,
            pos * 2,
            pos * 2,
            (pos * pos).div_ceil(8),
            (latin + 1) * 4,
            0,
        ];
        let sized = need.iter().enumerate().all(|(i, n)| off[i] + n <= off[i + 1]);
        if !sized || off[12] > map.len() || off[0] < HEADER {
            return Err(bad("truncated dictionary"));
        }
        Ok(Self { map, ids, keys, entries, pos, latin, off })
    }

    fn section<T>(&self, s: Sec, n: usize) -> &[T] {
        let at = self.off[s as usize];
        assert!(at + n * size_of::<T>() <= self.map.len());
        // SAFETY: bounds checked above; sections are 16-byte aligned integer data.
        unsafe { std::slice::from_raw_parts(self.map.as_ptr().add(at).cast(), n) }
    }

    fn key(&self, i: usize) -> &[u8] {
        let off: &[u32] = self.section(Sec::KeyOff, self.keys + 1);
        let base = self.off[Sec::Keys as usize];
        &self.map[base + off[i] as usize..base + off[i + 1] as usize]
    }

    pub fn entries_of(&self, key: usize) -> &[Entry] {
        let off: &[u32] = self.section(Sec::EntOff, self.keys + 1);
        &self.section::<Entry>(Sec::Entries, self.entries)[off[key] as usize..off[key + 1] as usize]
    }

    pub fn surface(&self, e: &Entry) -> &str {
        let at = self.off[Sec::Surfaces as usize] + e.surf as usize;
        std::str::from_utf8(&self.map[at..at + e.len as usize]).unwrap_or("")
    }

    /// Costs into `lid`, indexed by the predecessor's right id.
    pub fn row(&self, lid: u16) -> &[u16] {
        let m: &[u16] = self.section(Sec::Conn, self.pos * self.pos + 1);
        &m[lid as usize * self.pos..(lid as usize + 1) * self.pos]
    }

    pub fn conn(&self, rid: u16, lid: u16) -> i32 {
        self.row(lid)[rid as usize] as i32
    }

    pub fn prefix_cost(&self, lid: u16) -> i32 {
        self.section::<u16>(Sec::Prefix, self.pos)[lid as usize] as i32
    }

    pub fn suffix_cost(&self, rid: u16) -> i32 {
        self.section::<u16>(Sec::Suffix, self.pos)[rid as usize] as i32
    }

    /// Whether a phrase boundary falls between two adjacent words.
    pub fn boundary(&self, rid: u16, lid: u16) -> bool {
        let i = rid as usize * self.pos + lid as usize;
        self.map[self.off[Sec::Bound as usize] + i / 8] >> (i % 8) & 1 == 1
    }

    /// Whether an entry is a proper noun; their POS ids are contiguous.
    pub fn is_name(&self, e: &Entry) -> bool {
        (self.ids.proper..self.ids.proper + NAMES).contains(&e.lid)
    }

    /// Guesses the right id of the word that ends `context`.
    pub fn left_id(&self, context: &str) -> u16 {
        match context.chars().last() {
            Some(c) if kana::is_kanji(c) || c.is_alphanumeric() && kana::code(c) == 0 => self.ids.general,
            _ => 0,
        }
    }

    fn bucket(&self, k: &[u8]) -> (usize, usize) {
        let b: &[u32] = self.section(Sec::Bucket, 65537);
        let lo = (k[0] as usize) << 8;
        match k.get(1) {
            Some(&c) => (b[lo + c as usize] as usize, b[lo + c as usize + 1] as usize),
            None => (b[lo] as usize, b[lo + 256] as usize),
        }
    }

    /// Calls `f(length, key)` for every reading that is a prefix of `k`.
    pub fn prefixes(&self, k: &[u8], mut f: impl FnMut(usize, usize)) {
        if k.is_empty() || k[0] == 0 {
            return;
        }
        let (first, end) = self.bucket(&k[..1]);
        if first < end && self.key(first).len() == 1 {
            f(1, first);
        }
        if k.len() < 2 || k[1] == 0 {
            return;
        }
        let (mut lo, mut hi) = self.bucket(&k[..2]);
        let mut n = 2;
        while lo < hi {
            if self.key(lo).len() == n {
                f(n, lo);
                lo += 1;
            }
            if n == k.len() || k[n] == 0 {
                break;
            }
            let c = k[n];
            lo += partition(hi - lo, |i| self.key(lo + i)[n] < c);
            hi = lo + partition(hi - lo, |i| self.key(lo + i)[n] <= c);
            n += 1;
        }
    }

    pub fn find(&self, k: &[u8]) -> Option<usize> {
        let mut hit = None;
        self.prefixes(k, |n, i| {
            if n == k.len() {
                hit = Some(i)
            }
        });
        hit
    }

    /// Readings that strictly extend `k`, at most `limit` of them.
    pub fn extensions<'a>(&'a self, k: &'a [u8], limit: usize) -> impl Iterator<Item = usize> + 'a {
        let (lo, hi) = if k.is_empty() || k[0] == 0 { (0, 0) } else { self.bucket(&k[..k.len().min(2)]) };
        let start = lo + partition(hi - lo, |i| self.key(lo + i) <= k);
        (start..hi).take_while(move |&i| self.key(i).starts_with(k)).take(limit)
    }

    pub fn key_text(&self, i: usize) -> String {
        kana::decode(self.key(i))
    }

    /// Display form of an English word known to the dictionary.
    pub fn latin(&self, word: &str) -> Option<&str> {
        let w = word.to_ascii_lowercase();
        let i = partition(self.latin, |i| self.latin_at(i).to_ascii_lowercase() < w);
        (i < self.latin && self.latin_at(i).eq_ignore_ascii_case(&w)).then(|| self.latin_at(i))
    }

    fn latin_at(&self, i: usize) -> &str {
        let off: &[u32] = self.section(Sec::LatinOff, self.latin + 1);
        let b = self.off[Sec::Latin as usize];
        std::str::from_utf8(&self.map[b + off[i] as usize..b + off[i + 1] as usize]).unwrap_or("")
    }
}

fn partition(n: usize, pred: impl Fn(usize) -> bool) -> usize {
    let (mut lo, mut hi) = (0, n);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if pred(mid) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}
