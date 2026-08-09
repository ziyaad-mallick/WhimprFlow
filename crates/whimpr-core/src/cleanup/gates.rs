//! Deterministic cleanup gates — the cheap, always-on guard against the LLM
//! over-editing or hallucinating. They run on every cleanup output before it is
//! committed; on any failure the caller falls back to the raw transcript (or,
//! optionally, an LLM verifier pass). This is the anti-over-editing safety net.

use super::levels::CleanupLevel;

/// Why a cleanup output was rejected.
#[derive(Debug, Clone, PartialEq)]
pub enum GateReason {
    /// Token-level edit distance exceeded the level's ceiling.
    EditRatioTooHigh { ratio: f32, ceiling: f32 },
    /// A must-preserve token (number, URL, email, code-ish token) vanished.
    LostEntity(String),
    /// Output shrank more than 40% — likely dropped content.
    OverDeletion { shrink: f32 },
    /// Output grew beyond punctuation — likely added content.
    Hallucination,
    /// A banned pattern (added greeting/sign-off or an assistant-style reply) appeared.
    BannedPattern(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum GateVerdict {
    Pass,
    Fail(GateReason),
}

impl GateVerdict {
    pub fn passed(&self) -> bool {
        matches!(self, GateVerdict::Pass)
    }
}

/// Phrases that should never be *introduced* by cleanup (the model answering or
/// chatting instead of transcribing). Matched case-insensitively at output start.
const BANNED_PREFIXES: &[&str] = &[
    "sure,",
    "sure!",
    "here is",
    "here's",
    "i'm sorry",
    "i am sorry",
    "as an ai",
    "certainly",
    "of course",
    "i cannot",
    "i can't help",
];

/// Evaluate a cleanup output against the raw transcript for the given level.
pub fn evaluate(raw: &str, cleaned: &str, level: CleanupLevel) -> GateVerdict {
    // None never invokes the model, so there is nothing to gate.
    if level.bypasses_llm() {
        return GateVerdict::Pass;
    }

    // 1) Introduced assistant-style / greeting prefixes.
    let cleaned_lc = cleaned.trim_start().to_lowercase();
    let raw_lc = raw.to_lowercase();
    for p in BANNED_PREFIXES {
        if cleaned_lc.starts_with(p) && !raw_lc.contains(p) {
            return GateVerdict::Fail(GateReason::BannedPattern((*p).to_string()));
        }
    }

    // 2) Must-preserve entities present in raw must survive in cleaned.
    for ent in must_preserve_entities(raw) {
        if !ent.survives_in(cleaned) {
            return GateVerdict::Fail(GateReason::LostEntity(ent.text));
        }
    }

    // 3) Gross length changes. Thresholds are generous: self-corrections shorten
    // text and structural formatting (numbered lists, paragraph breaks, list
    // markers) lengthens it — both are legitimate, so only flag extreme changes.
    let raw_len = raw.chars().count().max(1) as f32;
    let clean_len = cleaned.chars().count() as f32;
    let shrink = (raw_len - clean_len) / raw_len;
    if shrink > 0.55 {
        return GateVerdict::Fail(GateReason::OverDeletion { shrink });
    }
    if clean_len > raw_len * 1.6 {
        return GateVerdict::Fail(GateReason::Hallucination);
    }

    // 4) Novelty: how many output words were never spoken. Deletions (fillers) and
    // casing/punctuation don't count; a full rewrite does.
    let ratio = novelty_ratio(raw, cleaned);
    let ceiling = level.max_novelty_ratio();
    if ratio > ceiling {
        return GateVerdict::Fail(GateReason::EditRatioTooHigh { ratio, ceiling });
    }

    GateVerdict::Pass
}

/// A token from the raw transcript that cleanup is not allowed to lose, and how
/// strictly its survival is judged.
#[derive(Debug, Clone, PartialEq)]
struct Entity {
    text: String,
    kind: EntityKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntityKind {
    /// A digit-bearing token (phone number, account/order id, version). Compared by
    /// its digits, per number — see [`number_survives`].
    Numeric,
    /// A URL or email. Matched as a substring, because cleanup legitimately
    /// reshapes what surrounds one — adding a scheme, wrapping it in
    /// punctuation — without the address itself changing.
    Address,
}

impl Entity {
    /// Whether this entity is still present in `cleaned`.
    fn survives_in(&self, cleaned: &str) -> bool {
        match self.kind {
            EntityKind::Address => cleaned.contains(&self.text),
            EntityKind::Numeric => number_survives(&digits_of(&self.text), cleaned),
        }
    }
}

/// The digits of `s` in order, everything else dropped.
fn digits_of(s: &str) -> String {
    s.chars().filter(|c| c.is_ascii_digit()).collect()
}

/// Whether the number made of `digits` reappears in `cleaned`.
///
/// Compared as digit sequences rather than as text, because the system prompt tells
/// the model to "normalize numbers, dates, times, and currency": `5551234567` comes
/// back as `555-123-4567` and `50000` as `$50,000`, both correctly. A plain
/// `cleaned.contains(..)` rejected those and threw away the whole cleanup, pasting
/// the raw transcript instead — the gate firing on the edit it was asked for.
///
/// A mangled digit still fails, which is the corruption this gate exists to catch:
/// `contains` accepted `12345` inside `123456`.
///
/// Matched against ONE token at a time, deliberately. Joining digits across adjacent
/// tokens would accept "items 1 23 45 shipped" as preserving `12345`, and "call 555,
/// room 1234, ext 567" as preserving `5551234567` — three unrelated numbers
/// reassembled into the one being checked for. The cost is that a number the model
/// split on whitespace (`555 123 4567`) reads as lost, and the raw transcript gets
/// pasted. That is the safe direction: the user keeps their words, unpolished.
///
/// Digits must match exactly, so a number that gains decimal places (`50000` →
/// `$50,000.00`) also reads as changed. Rare in dictation, and it fails towards raw
/// rather than towards a wrong number.
fn number_survives(digits: &str, cleaned: &str) -> bool {
    if digits.is_empty() {
        return true;
    }
    cleaned
        .split_whitespace()
        .any(|tok| digits_of(tok).as_str() == digits)
}

/// Strip the punctuation cleanup may add around a token, keeping the characters
/// that are part of an address (`@`, `#`).
fn trim_edges(tok: &str) -> &str {
    tok.trim_matches(|c: char| c.is_ascii_punctuation() && c != '@' && c != '#')
}

/// Tokens that must survive cleanup verbatim: URLs, emails, and *substantial*
/// digit strings (phone numbers, account/order ids, years, versions — 4+ digits).
/// Short numbers (1–3 digits) are deliberately NOT protected: they are routinely
/// and correctly dropped by self-corrections ("meet at 2, actually 3") and by
/// number normalization, and protecting them made the gate reject legitimate
/// cleanups and fall back to raw.
fn must_preserve_entities(text: &str) -> Vec<Entity> {
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        let trimmed = trim_edges(tok);
        if trimmed.is_empty() {
            continue;
        }
        let is_address =
            trimmed.contains("://") || trimmed.contains(".com") || trimmed.contains('@');
        let digit_count = trimmed.chars().filter(|c| c.is_ascii_digit()).count();
        if is_address {
            out.push(Entity { text: trimmed.to_string(), kind: EntityKind::Address });
        } else if digit_count >= 4 {
            out.push(Entity { text: trimmed.to_string(), kind: EntityKind::Numeric });
        }
    }
    out
}

/// Lowercase a token and strip surrounding punctuation, so "3." == "3" and
/// "So" == "so" don't read as changes.
fn normalize_tok(t: &str) -> String {
    t.trim_matches(|c: char| c.is_ascii_punctuation())
        .to_lowercase()
}

/// Fraction of output words that were never spoken. Filler deletion and
/// casing/punctuation contribute nothing; a genuine rewrite or hallucination
/// (new content words) drives this up. A couple of legitimate normalizations
/// ("seven" -> "7") add a little, which the per-level ceiling leaves room for.
fn novelty_ratio(raw: &str, cleaned: &str) -> f32 {
    use std::collections::HashSet;
    let raw_set: HashSet<String> = raw
        .split_whitespace()
        .map(normalize_tok)
        .filter(|s| !s.is_empty())
        .collect();
    let clean_toks: Vec<String> = cleaned
        .split_whitespace()
        .map(normalize_tok)
        .filter(|s| !s.is_empty())
        .collect();
    if clean_toks.is_empty() {
        return 0.0;
    }
    let novel = clean_toks.iter().filter(|t| !raw_set.contains(*t)).count();
    novel as f32 / clean_toks.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_cleanup_passes() {
        // Filler removal + punctuation — a legitimate Light edit.
        let raw = "um so i think we should uh meet at 3";
        let clean = "So I think we should meet at 3.";
        assert!(evaluate(raw, clean, CleanupLevel::Light).passed());
    }

    #[test]
    fn dropping_a_number_fails() {
        let raw = "transfer 500 dollars to account 12345";
        let clean = "Transfer money to the account."; // lost 500 and 12345
        let v = evaluate(raw, clean, CleanupLevel::Light);
        assert!(matches!(v, GateVerdict::Fail(GateReason::LostEntity(_))));
    }

    #[test]
    fn a_mangled_digit_does_not_satisfy_the_number_it_replaced() {
        // The model dropped a digit off the order id. Substring matching accepted
        // this, because "12345" is inside "123456" — so the one gate whose whole
        // job is protecting identifiers waved through a corrupted one.
        let raw = "the order id is 12345";
        let clean = "The order id is 123456.";
        assert_eq!(
            evaluate(raw, clean, CleanupLevel::Light),
            GateVerdict::Fail(GateReason::LostEntity("12345".to_string()))
        );
    }

    #[test]
    fn a_number_survives_the_punctuation_cleanup_adds_around_it() {
        // Sentence-final punctuation and capitalization are exactly what cleanup is
        // for; tightening the match must not start rejecting them.
        let raw = "call me on 5551234567 tomorrow";
        let clean = "Call me on 5551234567 tomorrow.";
        assert!(evaluate(raw, clean, CleanupLevel::Light).passed());
    }

    #[test]
    fn a_normalized_number_is_not_treated_as_lost() {
        // The system prompt asks for exactly these edits (rule 8, "normalize
        // numbers, dates, times, and currency"), and the gate used to reject them
        // and paste the raw transcript instead.
        assert!(
            evaluate(
                "call me on 5551234567 tomorrow",
                "Call me on 555-123-4567 tomorrow.",
                CleanupLevel::Light
            )
            .passed(),
            "a reformatted phone number has not been lost"
        );
        assert!(
            evaluate(
                "please transfer 50000 rupees to the vendor",
                "Please transfer 50,000 rupees to the vendor.",
                CleanupLevel::Light
            )
            .passed(),
            "a thousands separator has not been lost"
        );
    }

    #[test]
    fn unrelated_numbers_cannot_be_reassembled_into_the_missing_one() {
        // Every digit of "12345" is present here, in order — as three other numbers.
        // Matching per token rather than across the line is what keeps this a failure.
        assert_eq!(
            evaluate("order 12345 shipped", "Order 1 23 45 shipped.", CleanupLevel::Light),
            GateVerdict::Fail(GateReason::LostEntity("12345".to_string()))
        );
    }

    #[test]
    fn a_url_may_gain_a_scheme() {
        // Addresses stay substring-matched: the model adding "https://" has not
        // lost the address, and failing here would send the user raw text instead.
        let raw = "the docs are at example.com/setup okay";
        let clean = "The docs are at https://example.com/setup.";
        assert!(evaluate(raw, clean, CleanupLevel::Light).passed());
    }

    #[test]
    fn answering_a_question_is_banned() {
        let raw = "what time is the standup";
        let clean = "Here is the standup schedule: 9am."; // model answered instead of transcribing
        let v = evaluate(raw, clean, CleanupLevel::Light);
        assert!(matches!(v, GateVerdict::Fail(GateReason::BannedPattern(_))));
    }

    #[test]
    fn heavy_rewrite_exceeds_light_ceiling_but_ok_at_high() {
        let raw = "i went to the store and then i bought some milk and eggs and bread";
        let clean = "Purchased dairy and bakery goods."; // huge rewrite
        assert!(matches!(
            evaluate(raw, clean, CleanupLevel::Light),
            GateVerdict::Fail(_)
        ));
        // Still fails High too here because it also over-deletes; ensure ratio logic is sane
        // on a milder rewrite:
        let clean_mild = "I went to the store and bought milk, eggs, and bread.";
        assert!(evaluate(raw, clean_mild, CleanupLevel::Light).passed());
    }

    #[test]
    fn over_deletion_fails() {
        let raw = "the quarterly report is due on friday please review the budget section";
        let clean = "Report due Friday."; // dropped >40%
        assert!(matches!(
            evaluate(raw, clean, CleanupLevel::Medium),
            GateVerdict::Fail(GateReason::OverDeletion { .. })
        ));
    }

    #[test]
    fn none_level_always_passes() {
        assert!(evaluate("anything", "totally different", CleanupLevel::None).passed());
    }
}
