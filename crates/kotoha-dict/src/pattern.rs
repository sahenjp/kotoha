use crate::DictError;

#[derive(Debug, Clone)]
pub(crate) enum PosPattern {
    RequireFieldBoundary(Box<PosPattern>),
    Seq(Vec<PosPattern>),
    Alt(Vec<PosPattern>),
    Literal(char),
    NonCommaRun,
    Start,
    End,
}

impl PosPattern {
    pub(crate) fn parse(pattern: &str) -> Result<Self, DictError> {
        let mut parser = PatternParser {
            chars: pattern.chars().collect(),
            pos: 0,
        };
        let parsed = parser.parse_alt()?;
        if parser.pos != parser.chars.len() {
            return Err(DictError::InvalidData(format!(
                "unmatched ')' in POS pattern {pattern:?}"
            )));
        }
        if pattern == "*" || pattern.ends_with(',') {
            Ok(parsed)
        } else {
            Ok(PosPattern::RequireFieldBoundary(Box::new(parsed)))
        }
    }

    pub(crate) fn matches(&self, feature: &str) -> bool {
        let chars: Vec<char> = feature.chars().collect();
        !self.endpoints(&chars, 0).is_empty()
    }

    fn endpoints(&self, chars: &[char], pos: usize) -> Vec<usize> {
        match self {
            Self::RequireFieldBoundary(pattern) => pattern
                .endpoints(chars, pos)
                .into_iter()
                .filter(|end| *end == chars.len() || chars[*end] == ',')
                .collect(),
            Self::Seq(items) => {
                let mut positions = vec![pos];
                for item in items {
                    let mut next = Vec::new();
                    for current in positions {
                        next.extend(item.endpoints(chars, current));
                    }
                    next.sort_unstable();
                    next.dedup();
                    if next.is_empty() {
                        return next;
                    }
                    positions = next;
                }
                positions
            }
            Self::Alt(branches) => {
                let mut out = Vec::new();
                for branch in branches {
                    out.extend(branch.endpoints(chars, pos));
                }
                out.sort_unstable();
                out.dedup();
                out
            }
            Self::Literal(expected) => {
                if chars.get(pos) == Some(expected) {
                    vec![pos + 1]
                } else {
                    Vec::new()
                }
            }
            Self::NonCommaRun => {
                let mut end = pos;
                while end < chars.len() && chars[end] != ',' {
                    end += 1;
                }
                if end == pos {
                    Vec::new()
                } else {
                    (pos + 1..=end).collect()
                }
            }
            Self::Start => {
                if pos == 0 {
                    vec![pos]
                } else {
                    Vec::new()
                }
            }
            Self::End => {
                if pos == chars.len() {
                    vec![pos]
                } else {
                    Vec::new()
                }
            }
        }
    }
}

struct PatternParser {
    chars: Vec<char>,
    pos: usize,
}

impl PatternParser {
    fn parse_alt(&mut self) -> Result<PosPattern, DictError> {
        let mut branches = vec![self.parse_concat()?];
        while self.peek() == Some('|') {
            self.pos += 1;
            branches.push(self.parse_concat()?);
        }
        if branches.len() == 1 {
            Ok(branches.remove(0))
        } else {
            Ok(PosPattern::Alt(branches))
        }
    }

    fn parse_concat(&mut self) -> Result<PosPattern, DictError> {
        let mut items = Vec::new();
        while let Some(ch) = self.peek() {
            if ch == '|' || ch == ')' {
                break;
            }
            self.pos += 1;
            let item = match ch {
                '*' => PosPattern::NonCommaRun,
                '^' => PosPattern::Start,
                '$' => PosPattern::End,
                '(' => {
                    let group = self.parse_alt()?;
                    if self.peek() != Some(')') {
                        return Err(DictError::InvalidData(
                            "missing ')' in POS pattern".to_string(),
                        ));
                    }
                    self.pos += 1;
                    group
                }
                literal => PosPattern::Literal(literal),
            };
            items.push(item);
        }
        Ok(PosPattern::Seq(items))
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_match(pattern: &str, feature: &str) -> bool {
        PosPattern::parse(pattern).unwrap().matches(feature)
    }

    #[test]
    fn wildcard_does_not_cross_commas() {
        assert!(is_match("名詞,*,*", "名詞,一般,*,*,*,*,*"));
        assert!(!is_match("名詞,*", "その他,間投,*,*,*,*,*"));
    }

    #[test]
    fn alternation_and_prefix_semantics_match_mozc() {
        assert!(is_match(
            "助詞,(格助詞|連体化)",
            "助詞,格助詞,引用,*,*,*,と"
        ));
        assert!(is_match("(形容詞,自立|連体詞),", "連体詞,*,*,*,*,*,*"));
        assert!(!is_match("名詞,接尾", "名詞,接尾可能,人名,*,*,*,*"));
    }

    #[test]
    fn matches_end_at_field_boundaries_unless_pattern_ends_with_comma() {
        assert!(!is_match(
            "副詞,一般,*,*,*,*,さら",
            "副詞,一般,*,*,*,*,さらに"
        ));
        assert!(is_match("副詞,一般,*,*,*,*,さら", "副詞,一般,*,*,*,*,さら"));
        assert!(is_match("名詞,接尾,", "名詞,接尾,一般,*,*,*,*"));
        assert!(is_match("名詞,接尾", "名詞,接尾,一般,*,*,*,*"));
    }

    #[test]
    fn anchors_are_supported() {
        assert!(is_match(
            "^動詞,非自立,*,*,*,*,(あげる|上げる)",
            "動詞,非自立,*,*,*,*,あげる"
        ));
        assert!(is_match("名詞,一般$", "名詞,一般"));
        assert!(!is_match("名詞,一般$", "名詞,一般,*,*"));
    }

    #[test]
    fn malformed_group_is_rejected() {
        assert!(PosPattern::parse("(名詞|助詞").is_err());
        assert!(PosPattern::parse("名詞)").is_err());
    }
}
