//! Pure-Rust semantic version parsing and dependency constraint matching.

use core::fmt;

/// Parsed `MAJOR.MINOR.PATCH` semantic version.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SemVer {
    /// Major version component.
    pub major: u64,
    /// Minor version component.
    pub minor: u64,
    /// Patch version component.
    pub patch: u64,
}

/// A parsed version with optional pre-release identifiers. Build metadata does
/// not participate in precedence. The numeric core remains a plain [`SemVer`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct ParsedVersion<S> {
    /// Numeric version components.
    pub core: SemVer,
    /// Dot-separated pre-release identifiers, if present.
    pub pre: Option<S>,
}

impl<S> core::ops::Deref for ParsedVersion<S> {
    type Target = SemVer;

    fn deref(&self) -> &Self::Target {
        &self.core
    }
}

impl From<SemVer> for ParsedVersion<&str> {
    fn from(core: SemVer) -> Self {
        Self { core, pre: None }
    }
}

impl<S> PartialEq<SemVer> for ParsedVersion<S> {
    fn eq(&self, other: &SemVer) -> bool {
        self.pre.is_none() && self.core == *other
    }
}

fn numeric(s: &str) -> bool {
    s.bytes().all(|b| b.is_ascii_digit())
}

fn valid_ids(s: &str, pre: bool) -> bool {
    s.split('.').all(|id| {
        !id.is_empty()
            && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            && !(pre && id.len() > 1 && id.starts_with('0') && numeric(id))
    })
}

impl SemVer {
    /// Parses a version, accepting an optional leading `v` and surrounding whitespace.
    #[must_use]
    pub fn parse(raw: &str) -> Option<ParsedVersion<&str>> {
        let raw = raw.trim();
        let raw = raw.strip_prefix('v').unwrap_or(raw);
        let raw = match raw.split_once('+') {
            Some((base, build)) => valid_ids(build, false).then_some(base)?,
            None => raw,
        };
        let (base, pre) = match raw.split_once('-') {
            Some((base, pre)) => (base, Some(valid_ids(pre, true).then_some(pre)?)),
            None => (raw, None),
        };
        let mut parts = base.split('.');
        let mut next = || {
            let part = parts.next()?;
            if !numeric(part) || (part.len() > 1 && part.starts_with('0')) {
                return None;
            }
            part.parse::<u64>().ok()
        };
        let core = Self {
            major: next()?,
            minor: next()?,
            patch: next()?,
        };
        parts
            .next()
            .is_none()
            .then_some(ParsedVersion { core, pre })
    }
}

impl<S: AsRef<str>> ParsedVersion<S> {
    fn borrowed(&self) -> ParsedVersion<&str> {
        ParsedVersion {
            core: self.core,
            pre: self.pre.as_ref().map(AsRef::as_ref),
        }
    }
}

impl<S: AsRef<str> + Eq> Ord for ParsedVersion<S> {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        use core::cmp::Ordering::{Equal, Greater, Less};
        self.core
            .cmp(&other.core)
            .then_with(|| match (&self.pre, &other.pre) {
                (None, None) => Equal,
                (None, Some(_)) => Greater,
                (Some(_), None) => Less,
                (Some(a), Some(b)) => {
                    let mut left = a.as_ref().split('.');
                    let mut right = b.as_ref().split('.');
                    loop {
                        match (left.next(), right.next()) {
                            (None, None) => return Equal,
                            (None, Some(_)) => return Less,
                            (Some(_), None) => return Greater,
                            (Some(x), Some(y)) if x == y => {}
                            (Some(x), Some(y)) => {
                                return match (numeric(x), numeric(y)) {
                                    (true, true) => x.len().cmp(&y.len()).then_with(|| x.cmp(y)),
                                    (true, false) => Less,
                                    (false, true) => Greater,
                                    (false, false) => x.cmp(y),
                                };
                            }
                        }
                    }
                }
            })
    }
}

impl<S: AsRef<str> + Eq> PartialOrd for ParsedVersion<S> {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<S: AsRef<str>> fmt::Display for ParsedVersion<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.core.fmt(f)?;
        if let Some(pre) = &self.pre {
            write!(f, "-{}", pre.as_ref())?;
        }
        Ok(())
    }
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Single comparator clause inside a [`VersionReq`].
#[derive(Clone, Debug, Eq, PartialEq)]
enum Comparator {
    Any,
    Exact(ParsedVersion<String>),
    Caret(ParsedVersion<String>),
    Tilde(ParsedVersion<String>),
    GreaterEq(ParsedVersion<String>),
    Greater(ParsedVersion<String>),
    LessEq(ParsedVersion<String>),
    Less(ParsedVersion<String>),
}

impl Comparator {
    fn parse(raw: &str) -> Option<Self> {
        let parse = |text: &str| {
            let parsed = SemVer::parse(text)?;
            Some(ParsedVersion {
                core: parsed.core,
                pre: parsed.pre.map(str::to_owned),
            })
        };
        let s = raw.trim();
        if s == "*" {
            return Some(Self::Any);
        }
        if let Some(rest) = s.strip_prefix(">=") {
            return Some(Self::GreaterEq(parse(rest)?));
        }
        if let Some(rest) = s.strip_prefix("<=") {
            return Some(Self::LessEq(parse(rest)?));
        }
        if let Some(rest) = s.strip_prefix('>') {
            return Some(Self::Greater(parse(rest)?));
        }
        if let Some(rest) = s.strip_prefix('<') {
            return Some(Self::Less(parse(rest)?));
        }
        if let Some(rest) = s.strip_prefix('^') {
            return Some(Self::Caret(parse(rest)?));
        }
        if let Some(rest) = s.strip_prefix('~') {
            return Some(Self::Tilde(parse(rest)?));
        }
        if let Some(rest) = s.strip_prefix('=') {
            return Some(Self::Exact(parse(rest)?));
        }
        Some(Self::Exact(parse(s)?))
    }

    fn pre_is_compatible(&self, version: ParsedVersion<&str>) -> bool {
        let req = match self {
            Self::Any => return false,
            Self::Exact(req)
            | Self::Caret(req)
            | Self::Tilde(req)
            | Self::GreaterEq(req)
            | Self::Greater(req)
            | Self::LessEq(req)
            | Self::Less(req) => req,
        };
        req.pre.is_some() && req.core == version.core
    }

    fn matches(&self, version: ParsedVersion<&str>) -> bool {
        match self {
            Self::Any => true,
            Self::Exact(req) => version == req.borrowed(),
            Self::GreaterEq(req) => version >= req.borrowed(),
            Self::Greater(req) => version > req.borrowed(),
            Self::LessEq(req) => version <= req.borrowed(),
            Self::Less(req) => version < req.borrowed(),
            Self::Caret(req) => {
                if version < req.borrowed() {
                    return false;
                }
                if req.major > 0 {
                    version.major == req.major
                } else if req.minor > 0 {
                    version.major == 0 && version.minor == req.minor
                } else {
                    version.major == 0 && version.minor == 0 && version.patch == req.patch
                }
            }
            Self::Tilde(req) => {
                version >= req.borrowed()
                    && version.major == req.major
                    && version.minor == req.minor
            }
        }
    }
}

/// Comma-separated conjunction of semver comparators (e.g. `"^0.1.0"`, `">=1.0.0, <2.0.0"`, `"*"`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VersionReq {
    comparators: Vec<Comparator>,
}

impl VersionReq {
    /// Parses a version requirement string.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let mut comparators = Vec::new();
        for clause in trimmed.split(',') {
            comparators.push(Comparator::parse(clause)?);
        }
        Some(Self { comparators })
    }

    /// Returns `true` if `version` satisfies every comparator in this requirement.
    ///
    /// Follows standard `SemVer` 2.0 / Cargo pre-release isolation: a pre-release
    /// version only matches if at least one comparator specifies a pre-release
    /// tag on the same `(major, minor, patch)` tuple.
    #[must_use]
    pub fn matches<'a>(&self, version: impl Into<ParsedVersion<&'a str>>) -> bool {
        let version = version.into();
        if !self.comparators.iter().all(|c| c.matches(version)) {
            return false;
        }
        if version.pre.is_none() {
            return true;
        }
        self.comparators
            .iter()
            .any(|c| c.pre_is_compatible(version))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_parsing_and_matching() {
        let v123 = SemVer::parse("1.2.3").unwrap();
        assert_eq!(
            v123,
            SemVer {
                major: 1,
                minor: 2,
                patch: 3
            }
        );
        assert!(VersionReq::parse("^1.2.0").unwrap().matches(v123));
        assert!(
            !VersionReq::parse("^1.2.0")
                .unwrap()
                .matches(SemVer::parse("2.0.0").unwrap())
        );
        assert!(VersionReq::parse(">=1.0.0, <1.3.0").unwrap().matches(v123));
        assert!(!VersionReq::parse("~1.1.0").unwrap().matches(v123));
        assert!(VersionReq::parse("*").unwrap().matches(v123));
        assert!(SemVer::parse("not-a-version").is_none());
    }

    #[test]
    fn p3dm006_prerelease_isolation_across_caret_tilde_and_range_comparators() {
        // Caret without pre-release rejects all pre-releases on matching and newer tuples.
        let caret = VersionReq::parse("^1.0.0").unwrap();
        assert!(!caret.matches(SemVer::parse("1.0.0-alpha.1").unwrap()));
        assert!(!caret.matches(SemVer::parse("1.2.0-alpha.1").unwrap()));
        assert!(!caret.matches(SemVer::parse("2.0.0-alpha.1").unwrap()));
        assert!(caret.matches(SemVer::parse("1.0.0").unwrap()));
        assert!(caret.matches(SemVer::parse("1.2.0").unwrap()));

        // Tilde without pre-release rejects pre-releases on newer patch tuples.
        let tilde = VersionReq::parse("~1.0.0").unwrap();
        assert!(!tilde.matches(SemVer::parse("1.0.0-rc.1").unwrap()));
        assert!(!tilde.matches(SemVer::parse("1.0.1-rc.1").unwrap()));
        assert!(tilde.matches(SemVer::parse("1.0.0").unwrap()));
        assert!(tilde.matches(SemVer::parse("1.0.1").unwrap()));

        // Explicit pre-release on caret permits pre-releases ONLY on the same (major, minor, patch).
        let caret_pre = VersionReq::parse("^1.0.0-alpha.1").unwrap();
        assert!(!caret_pre.matches(SemVer::parse("1.0.0-alpha.0").unwrap()));
        assert!(caret_pre.matches(SemVer::parse("1.0.0-alpha.1").unwrap()));
        assert!(caret_pre.matches(SemVer::parse("1.0.0-alpha.2").unwrap()));
        assert!(caret_pre.matches(SemVer::parse("1.0.0-beta.1").unwrap()));
        assert!(caret_pre.matches(SemVer::parse("1.0.0").unwrap()));
        assert!(caret_pre.matches(SemVer::parse("1.1.0").unwrap()));
        assert!(!caret_pre.matches(SemVer::parse("1.1.0-alpha.1").unwrap()));
        assert!(!caret_pre.matches(SemVer::parse("2.0.0-alpha.1").unwrap()));

        // Explicit pre-release on tilde permits pre-releases ONLY on the same tuple.
        let tilde_pre = VersionReq::parse("~1.0.0-alpha.1").unwrap();
        assert!(tilde_pre.matches(SemVer::parse("1.0.0-alpha.2").unwrap()));
        assert!(tilde_pre.matches(SemVer::parse("1.0.0").unwrap()));
        assert!(tilde_pre.matches(SemVer::parse("1.0.1").unwrap()));
        assert!(!tilde_pre.matches(SemVer::parse("1.0.1-rc.1").unwrap()));

        // Range bounds and wildcard exclude unrequested pre-releases.
        let range = VersionReq::parse(">=1.0.0, <2.0.0").unwrap();
        assert!(!range.matches(SemVer::parse("1.5.0-beta.1").unwrap()));
        assert!(!range.matches(SemVer::parse("2.0.0-alpha.1").unwrap()));
        assert!(range.matches(SemVer::parse("1.5.0").unwrap()));

        let range_pre = VersionReq::parse(">=1.0.0-alpha.1, <2.0.0").unwrap();
        assert!(range_pre.matches(SemVer::parse("1.0.0-alpha.2").unwrap()));
        assert!(!range_pre.matches(SemVer::parse("1.5.0-beta.1").unwrap()));
        assert!(!range_pre.matches(SemVer::parse("2.0.0-alpha.1").unwrap()));

        let exact_pre = VersionReq::parse("=1.2.3-rc.1").unwrap();
        assert!(exact_pre.matches(SemVer::parse("1.2.3-rc.1").unwrap()));
        assert!(!exact_pre.matches(SemVer::parse("1.2.3-rc.2").unwrap()));
        assert!(!exact_pre.matches(SemVer::parse("1.2.3").unwrap()));

        let any = VersionReq::parse("*").unwrap();
        assert!(!any.matches(SemVer::parse("1.0.0-alpha.1").unwrap()));
        assert!(any.matches(SemVer::parse("1.0.0").unwrap()));
    }
}
