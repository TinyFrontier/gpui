use super::{
    AppleTextSystem, CFMutableAttributedString, CFRange, CFString, CTFont, CTLine, INVALID_GLYPH,
    TCFType, space_rules::rules_may_cross_spaces, utf16_cf_string,
};
use gpui::{
    FontId, FontMetrics, FontRun, GlyphId, LineLayout, Pixels, PlatformTextSystem as _,
    ShapedGlyph, ShapedGlyphs, ShapedRun, point, px,
};
use gpui_util::collections::FxHashMap;
use parking_lot::Mutex;
use smallvec::SmallVec;
use std::{
    collections::hash_map::Entry,
    mem,
    ops::{Range, RangeInclusive},
};

const MAX_LINE_LEN: usize = 4096;
const MAX_GENERATION_SIZE: usize = 512 * 1024;
const WORD_OVERHEAD: usize = 96;
const SIZED_FONT_OVERHEAD: usize = 256;

const SIMPLE_CHARS: [RangeInclusive<char>; 12] = [
    ' '..='~',
    '\u{a0}'..='\u{ac}',
    '\u{ae}'..='\u{24f}',
    '\u{370}'..='\u{482}',
    '\u{48a}'..='\u{52f}',
    '\u{1e00}'..='\u{1eff}',
    '\u{2010}'..='\u{2027}',
    '\u{2030}'..='\u{203a}',
    '\u{20a0}'..='\u{20bf}',
    '\u{2116}'..='\u{2116}',
    '\u{2122}'..='\u{2122}',
    '\u{2212}'..='\u{2212}',
];
const MAX_POSITION: f64 = (1u64 << 20) as f64;
const EXACT_FRACTIONS: f64 = (1u64 << 32) as f64;
const CHAR_BLOCKS: usize = 0x2240 / 64;

type SizedFont = (FontId, u32);
type WordText = SmallVec<[u8; 24]>;

#[derive(Default)]
pub(super) struct WordCache(Mutex<WordCacheState>);

#[derive(Default)]
struct WordCacheState {
    fonts: FxHashMap<FontId, Option<SimpleFont>>,
    current: Generation,
    previous: Generation,
}

#[derive(Default)]
struct Generation {
    words: FxHashMap<SizedFont, FxHashMap<WordText, Word>>,
    glyphs: Vec<WordGlyph>,
    size: usize,
}

struct SimpleFont {
    metrics: FontMetrics,
    space: GlyphId,
    chars: Box<[u64; CHAR_BLOCKS]>,
}

struct Word {
    glyphs: Range<u32>,
    width: f64,
    error: f64,
}

#[derive(Clone, Copy)]
struct WordGlyph {
    x: f64,
    id: u16,
    index: u16,
    is_emoji: bool,
}

impl SimpleFont {
    fn has(&self, ch: char) -> bool {
        let ch = ch as usize;
        self.chars
            .get(ch / 64)
            .is_some_and(|block| block >> (ch % 64) & 1 != 0)
    }
}

impl Generation {
    fn get(&self, font: SizedFont, text: &str) -> Option<&Word> {
        self.words.get(&font)?.get(text.as_bytes())
    }

    fn glyphs(&self, word: &Word) -> &[WordGlyph] {
        &self.glyphs[word.glyphs.start as usize..word.glyphs.end as usize]
    }

    fn insert(
        &mut self,
        font: SizedFont,
        text: &str,
        (width, error): (f64, f64),
        glyphs: impl Iterator<Item = WordGlyph>,
    ) {
        let words = self.words.entry(font).or_insert_with(|| {
            self.size += SIZED_FONT_OVERHEAD;
            FxHashMap::default()
        });
        let Entry::Vacant(entry) = words.entry(text.as_bytes().into()) else {
            return;
        };
        let start = self.glyphs.len();
        self.glyphs.extend(glyphs);
        let end = self.glyphs.len();
        self.size += WORD_OVERHEAD + text.len() + (end - start) * size_of::<WordGlyph>();
        entry.insert(Word {
            glyphs: start as u32..end as u32,
            width,
            error,
        });
    }
}

impl WordCacheState {
    fn touch(&mut self, font: SizedFont, text: &str) -> bool {
        if self.current.get(font, text).is_some() {
            return true;
        }
        let Some(word) = self.previous.get(font, text) else {
            return false;
        };
        let glyphs = self.previous.glyphs(word).iter().copied();
        self.current
            .insert(font, text, (word.width, word.error), glyphs);
        true
    }
}

fn word_end(text: &str, start: usize) -> usize {
    let bytes = text.as_bytes();
    (start + 1..text.len())
        .find(|&ix| bytes[ix] == b' ' && bytes[ix - 1] != b' ')
        .unwrap_or(text.len())
}

fn with_next_space(text: &str, word: Range<usize>) -> &str {
    &text[word.start..text.len().min(word.end + 1)]
}

fn adds_exactly(x: f64) -> bool {
    x.abs() < MAX_POSITION && (x * EXACT_FRACTIONS).fract() == 0.0
}

fn rounded(x: f64, error: f64) -> Option<Pixels> {
    let rounded = x as f32;
    let is_certain = x == 0.0 || (x - error) as f32 == (x + error) as f32;
    (is_certain && x.abs() < MAX_POSITION).then_some(px(rounded))
}

fn keeps_spaces(text: &str, glyphs: &[(usize, WordGlyph)], space: GlyphId) -> bool {
    let kept = glyphs
        .iter()
        .filter(|(index, _)| text.as_bytes()[*index] == b' ')
        .map(|(index, glyph)| (*index, u32::from(glyph.id)));
    kept.eq(text.match_indices(' ').map(|(index, _)| (index, space.0)))
}

impl AppleTextSystem {
    pub(super) fn layout_simple_line(
        &self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
    ) -> Option<LineLayout> {
        let &[FontRun { font_id, len }] = font_runs else {
            return None;
        };
        if len != text.len()
            || !(1..=MAX_LINE_LEN).contains(&len)
            || !(f32::MIN_POSITIVE..=f32::MAX).contains(&f32::from(font_size))
        {
            return None;
        }
        let cache = &mut *self.simple_lines.0.lock();
        let font = cache
            .fonts
            .entry(font_id)
            .or_insert_with(|| self.load_simple_font(font_id))
            .as_ref()?;
        let mut char_count = 0;
        for ch in text.chars() {
            if !font.has(ch) {
                return None;
            }
            char_count += 1;
        }
        let font_scale = f32::from(font_size) / font.metrics.units_per_em as f32;
        let ascent = (font.metrics.ascent * font_scale).max(0.0);
        let descent = (-font.metrics.descent * font_scale).max(0.0);
        let space = font.space;

        if cache.current.size >= MAX_GENERATION_SIZE {
            cache.previous = mem::take(&mut cache.current);
        }
        let sized_font = (font_id, f32::from(font_size).to_bits());
        let mut glyphs = ShapedGlyphs::with_capacity(char_count);
        let mut width = 0.0;
        let mut error = 0.0;
        let mut relative_error = 0.0;
        let mut start = 0;
        while start < len {
            let end = word_end(text, start);
            let key = with_next_space(text, start..end);
            let word = match cache.current.get(sized_font, key) {
                Some(word) => word,
                None => {
                    self.load_words(cache, text, start, font_id, font_size, space)?;
                    cache.current.get(sized_font, key)?
                }
            };
            if word.error > 0.0 {
                error += word.error;
                relative_error = char_count as f64 * f64::EPSILON;
            }
            for glyph in cache.current.glyphs(word) {
                let x = width + glyph.x;
                let x =
                    rounded(x, error + x.abs() * relative_error).filter(|x| *x >= Pixels::ZERO)?;
                glyphs.push(ShapedGlyph {
                    id: GlyphId(glyph.id.into()),
                    position: point(x, Pixels::ZERO),
                    index: start + usize::from(glyph.index),
                    is_emoji: glyph.is_emoji,
                });
            }
            width += word.width;
            start = end;
        }
        Some(LineLayout {
            runs: vec![ShapedRun { font_id, glyphs }],
            font_size,
            width: rounded(width, error + width.abs() * relative_error)?,
            ascent: px(ascent),
            descent: px(descent),
            len,
        })
    }

    fn load_simple_font(&self, font_id: FontId) -> Option<SimpleFont> {
        let space = self.glyph_for_char(font_id, ' ')?;
        let mut chars = Box::new([0; CHAR_BLOCKS]);
        let mut glyphs = Vec::new();
        for ch in SIMPLE_CHARS.into_iter().flatten() {
            if let Some(glyph) = self.glyph_for_char(font_id, ch) {
                chars[ch as usize / 64] |= 1 << (ch as usize % 64);
                glyphs.push(glyph.0);
            }
        }
        let font = self.state.read().fonts[font_id.0].font.native_font();
        let table = |tag: &[u8; 4]| font.get_font_table(u32::from_be_bytes(*tag));
        if rules_may_cross_spaces(table, space.0 as u16, glyphs.into_iter()) {
            return None;
        }
        Some(SimpleFont {
            metrics: self.font_metrics(font_id),
            space,
            chars,
        })
    }

    fn load_words(
        &self,
        cache: &mut WordCacheState,
        text: &str,
        from: usize,
        font_id: FontId,
        font_size: Pixels,
        space: GlyphId,
    ) -> Option<()> {
        let sized_font = (font_id, f32::from(font_size).to_bits());
        let mut missing = SmallVec::<[Range<usize>; 32]>::new();
        let mut start = from;
        while start < text.len() {
            let word = start..word_end(text, start);
            start = word.end;
            if !cache.touch(sized_font, with_next_space(text, word.clone())) {
                missing.push(word);
            }
        }
        let (Some(first), Some(last)) = (missing.first(), missing.last()) else {
            return Some(());
        };
        let origin = first.start;
        let part = with_next_space(text, origin..last.end);
        let (glyphs, width) = self.shape_words(part, font_id, font_size, space)?;
        for word in missing {
            let key = with_next_space(text, word.clone());
            let (start, end) = (word.start - origin, word.end - origin);
            let first = glyphs.partition_point(|glyph| glyph.0 < start);
            let last = glyphs.partition_point(|glyph| glyph.0 < end);
            let left = if start == 0 { 0.0 } else { glyphs[first].1.x };
            let right = glyphs.get(last).map_or(width, |glyph| glyph.1.x);
            let is_exact = adds_exactly(right)
                && glyphs[first..last]
                    .iter()
                    .all(|(_, glyph)| adds_exactly(glyph.x));
            let error = if is_exact {
                0.0
            } else {
                right.abs() * glyphs.len() as f64 * f64::EPSILON
            };
            let glyphs = glyphs[first..last].iter().map(|&(index, glyph)| WordGlyph {
                x: glyph.x - left,
                index: (index - start) as u16,
                ..glyph
            });
            cache
                .current
                .insert(sized_font, key, (right - left, error), glyphs);
        }
        Some(())
    }

    fn shape_words(
        &self,
        text: &str,
        font_id: FontId,
        font_size: Pixels,
        space: GlyphId,
    ) -> Option<(Vec<(usize, WordGlyph)>, f64)> {
        let state = self.state.read();
        let font = self.sized_fonts.get(font_id, font_size, || {
            state.fonts[font_id.0].font.native_font()
        });
        let font_attribute = CFString::from_static_string("NSFont");
        let mut string = CFMutableAttributedString::new();
        string.replace_str(&utf16_cf_string(text), CFRange::init(0, 0));
        string.set_attribute(
            CFRange::init(0, string.char_len()),
            font_attribute.as_concrete_TypeRef(),
            &font,
        );
        let line = CTLine::new_with_attributed_string(string.as_concrete_TypeRef());
        let offsets: SmallVec<[usize; 128]> = text.char_indices().map(|(ix, _)| ix).collect();
        let mut glyphs = Vec::<(usize, WordGlyph)>::with_capacity(offsets.len());
        for run in line.glyph_runs().iter() {
            let run_font = run
                .attributes()?
                .find(&font_attribute)?
                .downcast::<CTFont>()?;
            if run_font != font {
                return None;
            }
            for ((&id, position), &index) in run
                .glyphs()
                .iter()
                .zip(run.positions().iter())
                .zip(run.string_indices().iter())
            {
                let index = *offsets.get(index as usize)?;
                if id == INVALID_GLYPH
                    || position.y != 0.0
                    || glyphs.last().is_some_and(|last| last.0 > index)
                {
                    return None;
                }
                glyphs.push((
                    index,
                    WordGlyph {
                        x: position.x,
                        id,
                        index: 0,
                        is_emoji: state.is_color_glyph(font_id, GlyphId(id.into())),
                    },
                ));
            }
        }
        keeps_spaces(text, &glyphs, space).then(|| (glyphs, line.get_typographic_bounds().width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Font, font};
    use std::borrow::Cow;

    const RANDOM_FONTS: usize = 150;
    const LINES: [&str; 18] = [
        "The quick brown fox jumps over the lazy dog, \"AVATAR\" To. Yes! office affluent",
        "Съешь ещё этих мягких французских булок да выпей же чаю, Глава Т. Ау",
        "Ξεσκεπάζω την ψυχοφθόρα βδελυγμία, Αύριο Τα",
        "Größe façade Đà Nẵng – “naïve” … 5 € №7 ™",
        "let a = b != c && d >= e => f -> g; // --> ===",
        "To V. A T Y r , . y W A V",
        "10:45 12:30, 3/4 (1) +7 495 000-00-00",
        "word",
        " ",
        "    ",
        " leading",
        "trailing   ",
        "two  spaces   and    more",
        "no\u{a0}break space",
        "The dog. The dog The, dog The",
        "a b a b a b ab ba  a  b",
        "f i f f i fi f l",
        "T o To  T  o T",
    ];

    fn system() -> AppleTextSystem {
        let system = AppleTextSystem::new();
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/fonts/");
        let fonts = ["ibm-plex-sans/IBMPlexSans-Regular", "lilex/Lilex-Regular"]
            .map(|name| Cow::Owned(std::fs::read(format!("{root}{name}.ttf")).unwrap()));
        system.add_fonts(fonts.into()).unwrap();
        system
    }

    fn run(font_id: FontId, text: &str) -> [FontRun; 1] {
        let len = text.len();
        [FontRun { font_id, len }]
    }

    fn cached(system: &AppleTextSystem, text: &str, size: f32, id: FontId) -> Option<LineLayout> {
        system.layout_simple_line(text, px(size), &run(id, text))
    }

    fn assert_same_as_core_text(system: &AppleTextSystem, text: &str, size: f32, id: FontId) {
        assert!(
            is_same_as_core_text(system, text, size, id),
            "{text:?} at {size} in {id:?} took the old path"
        );
    }

    fn is_same_as_core_text(system: &AppleTextSystem, text: &str, size: f32, id: FontId) -> bool {
        let Some(actual) = cached(system, text, size, id) else {
            return false;
        };
        let expected =
            system
                .state
                .write()
                .layout_line(text, px(size), &run(id, text), &system.sized_fonts);
        let bits = |value: Pixels| f32::from(value).to_bits();
        let summary = |layout: &LineLayout| {
            let glyphs: Vec<_> = layout
                .runs
                .iter()
                .flat_map(|run| run.glyphs.iter().map(|glyph| (run.font_id, glyph.clone())))
                .map(|(font_id, glyph)| {
                    let x = bits(glyph.position.x);
                    let y = glyph.position.y;
                    (font_id, glyph.id, x, y, glyph.index, glyph.is_emoji)
                })
                .collect();
            let metrics = [
                layout.width,
                layout.ascent,
                layout.descent,
                layout.font_size,
            ];
            (glyphs, metrics.map(bits), layout.len)
        };
        assert_eq!(summary(&actual), summary(&expected), "{text:?} at {size}");
        true
    }

    #[test]
    fn test_simple_lines_match_core_text() {
        let system = system();
        let bold_italic = Font {
            weight: gpui::FontWeight::BOLD,
            ..font(".SystemUIFont").italic()
        };
        let fonts = [
            ".SystemUIFont",
            "Helvetica",
            "Helvetica Neue",
            "Menlo",
            "Arial",
            "Times New Roman",
            "IBM Plex Sans",
            "Lilex",
        ]
        .map(font);
        for font in fonts.iter().chain([&bold_italic]) {
            let id = system.font_id(font).unwrap();
            for size in [11.0, 13.0, 14.0, 13.7, 16.5, 24.0] {
                for text in LINES {
                    let has_glyphs = text
                        .chars()
                        .all(|ch| system.glyph_for_char(id, ch).is_some());
                    if has_glyphs {
                        assert_same_as_core_text(&system, text, size, id);
                    } else {
                        assert!(cached(&system, text, size, id).is_none());
                    }
                }
            }
        }
    }

    #[test]
    fn test_font_features_have_their_own_words() {
        let system = system();
        let mut plain = font("Lilex");
        let id = system.font_id(&plain).unwrap();
        plain.features = gpui::FontFeatures::disable_ligatures();
        let without_ligatures = system.font_id(&plain).unwrap();
        let glyphs = |id| {
            assert_same_as_core_text(&system, "a => b", 14.0, id);
            let layout = cached(&system, "a => b", 14.0, id).unwrap();
            let glyphs = layout.runs[0].glyphs.iter();
            glyphs.map(|glyph| glyph.id).collect::<Vec<_>>()
        };
        assert_ne!(glyphs(id), glyphs(without_ligatures));
    }

    #[test]
    fn test_other_lines_are_left_to_core_text() {
        let system = system();
        let id = system.font_id(&font("Helvetica")).unwrap();
        for text in [
            "",
            "a\tb",
            "a\nb",
            "soft\u{ad}hyphen",
            "e\u{301}",
            "и\u{483}",
            "\u{feff}a",
            "a\u{200d}b",
            "hi 👋",
            "‼ ⁉",
            "سلام",
            "abc שלום",
            "漢字",
            "ab\u{202e}cd",
        ] {
            assert!(cached(&system, text, 14.0, id).is_none(), "{text:?}");
        }
        assert!(cached(&system, "text", 0.0, id).is_none());
        assert!(cached(&system, "text", -1.0, id).is_none());
        assert!(cached(&system, "text", f32::NAN, id).is_none());
        assert!(cached(&system, "text", f32::INFINITY, id).is_none());
        assert!(cached(&system, "text", 1e6, id).is_none());
        assert!(cached(&system, &"a".repeat(MAX_LINE_LEN), 14.0, id).is_some());
        assert!(cached(&system, &"a".repeat(MAX_LINE_LEN + 1), 14.0, id).is_none());

        let part = |len| FontRun { font_id: id, len };
        for runs in [&[][..], &[part(2)], &[part(5)], &[part(2), part(2)]] {
            assert!(system.layout_simple_line("text", px(14.0), runs).is_none());
        }

        let id = system.font_id(&font("Arial Unicode MS")).unwrap();
        assert!(cached(&system, "text", 14.0, id).is_none());
    }

    #[test]
    fn test_ambiguous_positions_are_left_to_core_text() {
        let between = (f64::from(1.0f32) + f64::from(1.0f32.next_up())) / 2.0;
        assert_eq!(rounded(between, 0.0), Some(px(1.0)));
        assert_eq!(rounded(between, f64::EPSILON), None);
        assert_eq!(rounded(1.0, f64::EPSILON), Some(px(1.0)));
        assert_eq!(rounded(0.0, f64::EPSILON), Some(px(0.0)));
        assert_eq!(rounded(MAX_POSITION, 0.0), None);
        assert!(adds_exactly(0.5));
        assert!(!adds_exactly(0.1));
        assert!(!adds_exactly(MAX_POSITION));

        let system = system();
        let error_of = |name, text: &str, word| {
            let id = system.font_id(&font(name)).unwrap();
            assert!(cached(&system, text, 14.0, id).is_some());
            let cache = system.simple_lines.0.lock();
            let word = cache.current.get((id, 14.0f32.to_bits()), word);
            word.unwrap().error
        };
        assert_eq!(error_of("Helvetica", "one two", " two"), 0.0);
        let near = error_of("IBM Plex Sans", "one two", " two");
        let far = error_of("IBM Plex Sans", &("a ".repeat(200) + "three"), " three");
        assert!(0.0 < near && near < far);

        let id = system.font_id(&font("Helvetica")).unwrap();
        for (error, is_certain) in [(0.0, true), (1e-12, false)] {
            let mut cache = system.simple_lines.0.lock();
            let sized_font = (id, 14.0f32.to_bits());
            cache.current.words.clear();
            let glyphs = std::iter::empty();
            cache
                .current
                .insert(sized_font, "w", (between, error), glyphs);
            drop(cache);
            assert_eq!(cached(&system, "w", 14.0, id).is_some(), is_certain);
        }
    }

    #[test]
    fn test_unusual_glyphs_are_left_to_core_text() {
        let system = system();
        let id = system.font_id(&font("Arial")).unwrap();
        let space = system.glyph_for_char(id, ' ').unwrap();
        let is_simple = |text, space| system.shape_words(text, id, px(14.0), space).is_some();
        assert!(is_simple("a b", space));
        assert!(!is_simple("a b", GlyphId(space.0 + 1)));
        assert!(!is_simple("漢", space));
        assert!(!is_simple("\u{feff}a", space));
        assert!(!is_simple("אב", space));
        assert!(!is_simple("x\u{301}\u{302}", space));

        let glyph = |index: usize, id: GlyphId| {
            let id = id.0 as u16;
            let glyph = WordGlyph {
                x: 0.0,
                id,
                index: 0,
                is_emoji: false,
            };
            (index, glyph)
        };
        let letter = GlyphId(space.0 + 1);
        assert!(keeps_spaces(
            "a ",
            &[glyph(0, letter), glyph(1, space)],
            space
        ));
        assert!(keeps_spaces(
            "a ",
            &[glyph(0, space), glyph(1, space)],
            space
        ));
        assert!(!keeps_spaces("a ", &[glyph(0, letter)], space));
        assert!(!keeps_spaces("a ", &[glyph(0, space)], space));
        assert!(!keeps_spaces(
            "a ",
            &[glyph(0, letter), glyph(1, letter)],
            space
        ));
        let twice = [glyph(0, letter), glyph(1, space), glyph(1, space)];
        assert!(!keeps_spaces("a ", &twice, space));
    }

    #[test]
    fn test_word_cache_is_bounded_and_keeps_used_words() {
        let system = AppleTextSystem::new();
        let id = system.font_id(&font("Helvetica")).unwrap();
        let mut generations = 0;
        let mut last_size = 0;
        for line in 0..200 {
            let text: String = (0..400)
                .map(|ix| format!("{:x} ", line * 400 + ix))
                .collect();
            assert!(cached(&system, &text, 14.0 + line as f32 / 8.0, id).is_some());
            assert!(cached(&system, "kept", 14.0, id).is_some());

            let cache = system.simple_lines.0.lock();
            let limit = MAX_GENERATION_SIZE + 400 * (WORD_OVERHEAD + 128);
            assert!(cache.current.size < limit && cache.previous.size < limit);
            for generation in [&cache.current, &cache.previous] {
                let words: usize = generation.words.values().map(|words| words.len()).sum();
                let glyphs = generation.glyphs.len() * size_of::<WordGlyph>();
                let fonts = generation.words.len() * SIZED_FONT_OVERHEAD;
                assert!(words * WORD_OVERHEAD + glyphs + fonts <= generation.size);
            }
            generations += usize::from(cache.current.size < last_size);
            last_size = cache.current.size;
        }
        assert!(generations > 2);
        let cache = &mut *system.simple_lines.0.lock();
        let sized_font = (id, 14.0f32.to_bits());
        assert!(cache.touch(sized_font, "kept"));
        assert!(!cache.touch(sized_font, "0 "));
    }

    #[test]
    fn test_words_of_the_previous_generation_are_reused() {
        let cache = &mut WordCacheState::default();
        let sized_font = (FontId(0), 0);
        let glyphs = [1.0, 2.0].map(|x| WordGlyph {
            x,
            id: 3,
            index: 0,
            is_emoji: false,
        });
        for _ in 0..2 {
            cache
                .current
                .insert(sized_font, "ab", (4.0, 5.0), glyphs.into_iter());
        }
        assert_eq!(cache.current.glyphs.len(), 2);
        cache.previous = mem::take(&mut cache.current);
        assert!(!cache.touch(sized_font, "a"));
        assert!(cache.touch(sized_font, "ab"));
        let word = cache.current.get(sized_font, "ab").unwrap();
        assert_eq!((word.width, word.error), (4.0, 5.0));
        let x: Vec<_> = cache
            .current
            .glyphs(word)
            .iter()
            .map(|glyph| glyph.x)
            .collect();
        assert_eq!(x, [1.0, 2.0]);
    }

    fn layout_table(feature: &[u8; 4], lookups: &[(u16, Vec<u16>)], used: &[u16]) -> Vec<u16> {
        let tag = |tag: &[u8; 4]| tag.map(u16::from);
        let tag = |name| {
            let [a, b, c, d] = tag(name);
            [a << 8 | b, c << 8 | d]
        };
        let (default, latin, feature) = (tag(b"DFLT"), tag(b"latn"), tag(feature));
        let scripts = [&[2], &default[..], &[14], &latin, &[14]].concat();
        let scripts = [&scripts[..], &[4, 0, 0, 0xffff, 1, 0]].concat();
        let features = [&[1], &feature[..], &[8, 0, used.len() as u16], used].concat();
        let feature_offset = 10 + 2 * scripts.len();
        let lookup_offset = feature_offset + 2 * features.len();
        let mut table = vec![1, 0, 10, feature_offset as u16, lookup_offset as u16];
        table.extend(scripts);
        table.extend(features);
        table.push(lookups.len() as u16);
        let mut offset = 2 + 2 * lookups.len();
        for (_, subtable) in lookups {
            table.push(offset as u16);
            offset += 8 + 2 * subtable.len();
        }
        for (kind, subtable) in lookups {
            table.extend([*kind, 0, 1, 8]);
            table.extend(subtable);
        }
        table
    }

    fn single(from: u16, to: u16) -> (u16, Vec<u16>) {
        (1, vec![2, 8, 1, to, 1, 1, from])
    }

    fn ligature(first: u16, second: u16, to: u16) -> (u16, Vec<u16>) {
        (4, vec![1, 8, 1, 14, 1, 1, first, 1, 4, to, 2, second])
    }

    fn multiple(from: u16, to: [u16; 2]) -> (u16, Vec<u16>) {
        (2, vec![1, 8, 1, 14, 1, 1, from, 2, to[0], to[1]])
    }

    fn context(parts: [&[u16]; 3], change: Option<(u16, u16)>) -> (u16, Vec<u16>) {
        let glyphs = parts.concat();
        let records = change.map(|(position, lookup)| [position, lookup]);
        let len = 5 + glyphs.len() + records.map_or(0, |record| record.len());
        let mut coverages = (0..).map(|ix| 2 * len as u16 + 6 * ix);
        let mut table = vec![3];
        for part in parts {
            table.push(part.len() as u16);
            table.extend(coverages.by_ref().take(part.len()));
        }
        table.push(records.iter().len() as u16);
        table.extend(records.into_iter().flatten());
        table.extend(glyphs.into_iter().flat_map(|glyph| [1, 1, glyph]));
        (6, table)
    }

    fn font_with(tables: &[(&[u8; 4], Vec<u16>)]) -> (AppleTextSystem, FontId) {
        let path = "/../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf";
        let font_data = std::fs::read(format!("{}{path}", env!("CARGO_MANIFEST_DIR"))).unwrap();
        let number = |at: usize| u32::from_be_bytes(font_data[at..at + 4].try_into().unwrap());
        let count = usize::from(font_data[5]);
        let mut parts: Vec<(Vec<u8>, Vec<u8>)> = (0..count)
            .map(|ix| 12 + 16 * ix)
            .map(|at| {
                let start = number(at + 8) as usize;
                let data = &font_data[start..start + number(at + 12) as usize];
                (font_data[at..at + 4].to_vec(), data.to_vec())
            })
            .filter(|(tag, _)| {
                ![b"GDEF", b"GPOS", b"GSUB"]
                    .iter()
                    .any(|other| tag == *other)
            })
            .collect();
        for (tag, table) in tables {
            let bytes = table.iter().flat_map(|value| value.to_be_bytes());
            parts.push((tag.to_vec(), bytes.collect()));
        }
        parts.sort();
        let mut patched = font_data[..4].to_vec();
        patched.extend([0, parts.len() as u8, 0, 0, 0, 0, 0, 0]);
        let mut offset = 12 + 16 * parts.len();
        for (tag, data) in &parts {
            patched.extend(tag);
            patched.extend([0; 4]);
            patched.extend((offset as u32).to_be_bytes());
            patched.extend((data.len() as u32).to_be_bytes());
            offset += data.len().next_multiple_of(4);
        }
        for (_, mut data) in parts {
            data.resize(data.len().next_multiple_of(4), 0);
            patched.extend(data);
        }
        let system = AppleTextSystem::new();
        system.add_fonts(vec![Cow::Owned(patched)]).unwrap();
        let id = system.font_id(&font("IBM Plex Sans")).unwrap();
        (system, id)
    }

    fn glyph_ids() -> [u16; 5] {
        let (system, id) = font_with(&[]);
        let glyph = |ch| system.glyph_for_char(id, ch).unwrap().0 as u16;
        [' ', 'a', 'b', 'c', 'x'].map(glyph)
    }

    #[test]
    fn test_rules_that_carry_glyphs_across_a_space_are_left_to_core_text() {
        let [space, a, b, c, x] = glyph_ids();
        let after_b = vec![
            context([&[], &[space], &[b]], Some((0, 3))),
            context([&[], &[a], &[x]], Some((0, 4))),
            single(x, space),
            single(space, x),
            single(a, c),
        ];
        let joined = vec![single(space, x), ligature(a, x, c), single(x, space)];
        for (lookups, used) in [(after_b, &[0, 1, 2][..]), (joined, &[0, 1, 2])] {
            for text in ["a ", "a b"] {
                let (system, id) = font_with(&[(b"GSUB", layout_table(b"calt", &lookups, used))]);
                let line = system.layout_line(text, px(14.0), &run(id, text));
                assert_eq!(line.len, text.len());
                assert!(cached(&system, text, 14.0, id).is_none(), "{text:?}");
            }
        }
    }

    fn kern(first: u16, second: u16, by: i16) -> (u16, Vec<u16>) {
        let pair = vec![1, 12, 4, 0, 1, 18, 1, 1, first, 1, second, by as u16];
        (2, pair)
    }

    #[test]
    fn test_spaces_left_of_the_line_are_left_to_core_text() {
        let [space, a, ..] = glyph_ids();
        let lookups = [kern(a, space, -2000)];
        let (system, id) = font_with(&[(b"GPOS", layout_table(b"kern", &lookups, &[0]))]);
        assert!(is_same_as_core_text(&system, "b b", 14.0, id));
        for text in ["a ", "a b", "bbbb a a a b"] {
            assert!(!is_same_as_core_text(&system, text, 14.0, id), "{text:?}");
        }
        assert!(is_same_as_core_text(&system, "bbbbbb a b", 14.0, id));
    }

    #[test]
    fn test_letters_that_become_spaces_are_not_boundaries() {
        let [space, a, _, _, x] = glyph_ids();
        let (system, id) = font_with(&[
            (b"GSUB", layout_table(b"calt", &[single(x, space)], &[0])),
            (
                b"GPOS",
                layout_table(
                    b"kern",
                    &[kern(a, space, -200), kern(space, a, 300)],
                    &[0, 1],
                ),
            ),
        ]);
        let text = "axa xa ax x axxa  x a";
        let line = cached(&system, text, 14.0, id).unwrap();
        let is_space = |glyph: &&ShapedGlyph| glyph.id == GlyphId(space.into());
        assert_eq!(line.runs[0].glyphs.iter().filter(is_space).count(), 14);
        for text in [
            text, "a xa", "ax a", "xa ax", " x ", "x", "x x", "aa a", "axa a", "a  xx  a",
        ] {
            assert_same_as_core_text(&system, text, 14.0, id);
        }
        let plain = font_with(&[]);
        let width = |(system, id): &(AppleTextSystem, FontId), text| {
            cached(system, text, 14.0, *id).unwrap().width
        };
        assert_ne!(width(&(system, id), "a a"), width(&plain, "a a"));
    }

    #[test]
    fn test_random_rules_match_core_text() {
        let glyphs = glyph_ids();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as usize % below
        };
        let (mut accepted, mut refused) = (0, 0);
        for _ in 0..RANDOM_FONTS {
            let spaces = random(3) == 0;
            let glyph = |random: &mut dyn FnMut(usize) -> usize| {
                glyphs[if spaces { random(5) } else { 1 + random(4) }]
            };
            let mut lookups = Vec::new();
            let mut used = Vec::new();
            for ix in 0..1 + random(5) as u16 {
                let [p, q, r, s] = std::array::from_fn(|_| glyph(&mut random));
                let change = Some((0, random(usize::from(ix) + 1) as u16));
                lookups.push(match random(6) {
                    0 | 1 => single(p, glyphs[random(5)]),
                    2 => ligature(p, q, r),
                    3 => multiple(p, [q, r]),
                    4 => context([&[p], &[q], &[]], change.filter(|change| change.1 < ix)),
                    _ => context(
                        [&[], &[p, q], &[r, s][..random(3)]],
                        change.filter(|change| change.1 < ix),
                    ),
                });
                if random(4) > 0 {
                    used.push(ix);
                }
            }
            let (system, id) = font_with(&[(b"GSUB", layout_table(b"calt", &lookups, &used))]);
            for _ in 0..60 {
                let text: String = (0..1 + random(9))
                    .map(|_| [' ', 'a', 'b', 'c', 'x', ' '][random(6)])
                    .collect();
                if is_same_as_core_text(&system, &text, 14.0, id) {
                    accepted += 1;
                } else {
                    refused += 1;
                }
            }
        }
        assert!(accepted > 20 * RANDOM_FONTS && refused > 5 * RANDOM_FONTS);
    }
}
