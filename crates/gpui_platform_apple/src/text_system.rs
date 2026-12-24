use anyhow::anyhow;
use core_foundation::{
    array::{CFArray, CFArrayRef},
    attributed_string::CFMutableAttributedString,
    base::{CFRange, CFType, TCFType},
    data::CFData,
    number::CFNumber,
    string::CFString,
};
use core_foundation_sys::{
    base::{CFIndex, kCFAllocatorDefault},
    string::{CFStringCreateWithBytes, CFStringCreateWithCharacters, kCFStringEncodingASCII},
};
use core_graphics::{
    base::{CGFloat, CGGlyph, kCGImageAlphaPremultipliedLast},
    color_space::CGColorSpace,
    context::{CGContext, CGTextDrawingMode},
    geometry::{CGPoint, CGRect, CGSize},
};
use core_text::{
    font::{CTFont, CTFontNameSpecifier},
    font_collection::CTFontCollectionRef,
    font_descriptor::{
        CTFontDescriptor, CTFontTraits, kCTFontOrientationDefault, kCTFontSlantTrait,
        kCTFontSymbolicTrait, kCTFontWeightTrait, kCTFontWidthTrait,
    },
    line::CTLine,
    run::CTRun,
    string_attributes::{kCTFontAttributeName, kCTParagraphStyleAttributeName},
};
use font_kit::{
    font::Font as FontKitFont,
    handle::Handle,
    metrics::Metrics,
    properties::{Style as FontkitStyle, Weight as FontkitWeight},
    source::SystemSource,
    sources::mem::MemSource,
};
use gpui::{
    Bounds, ColorBitmapSupport, ColorGlyphSupport, ColrSupport, DevicePixels, FallbackFontClass,
    Font, FontData, FontFaceInfo, FontFallbacks, FontFeatures, FontId, FontMetrics, FontRun,
    FontStyle, FontWeight, GenericFontFamily, GlyphId, LineLayout, MissingGlyph, MissingGlyphSink,
    Pixels, PlatformTextSystem, RenderGlyphParams, Result, SUBPIXEL_VARIANTS_X, ShapedGlyph,
    ShapedGlyphs, ShapedRun, SharedString, Size, TextRenderingMode, UNSMOOTHED_GLYPH, point, px,
    size, swap_rgba_pa_to_bgra,
};
use gpui_util::collections::{FxHashMap, FxHashSet};
use gpui_util::font_data_cache::FontDataCache;
use objc2_core_text::{
    CTParagraphStyle, CTParagraphStyleSetting, CTParagraphStyleSpecifier, CTRunStatus,
};
use parking_lot::{RwLock, RwLockUpgradableReadGuard};
use pathfinder_geometry::{rect::RectF, vector::Vector2F};
use smallvec::SmallVec;
use std::{borrow::Cow, char, convert::TryFrom, ops::Range, ptr::NonNull, sync::Arc};
use unicode_segmentation::UnicodeSegmentation;

#[cfg(target_os = "macos")]
use {
    gpui::{Hsla, Rgba},
    std::sync::OnceLock,
};

use crate::open_type::{
    AddedFace, WeightAxis, apply_features_and_fallbacks, find_fallback, normalized_weight,
    serialize_face,
};

#[allow(non_upper_case_globals)]
const kCGImageAlphaOnly: u32 = 7;

mod simple_line;
mod space_rules;

/// Loads each font in `bytes` as its own handle: the named instances of a
/// variable font (Regular, Bold, ...), the fonts of a collection, or the one
/// font of any other font file. Each handle comes with the face's descriptor,
/// which Core Text needs to fall back to the face.
///
/// Loading the data as a single font would offer only a variable font's
/// default instance and a collection's first font.
///
/// Faces without a family or PostScript name are skipped: font-kit's
/// `MemSource` reads both through Core Text accessors that panic when a name
/// is missing.
fn fonts_in_data(bytes: Cow<'static, [u8]>) -> Result<Vec<(Handle, AddedFace)>> {
    unsafe extern "C" {
        fn CTFontManagerCreateFontDescriptorsFromData(
            data: core_foundation::data::CFDataRef,
        ) -> CFArrayRef;
    }
    let data = CFData::from_arc(Arc::new(bytes));
    // SAFETY: `data` is a valid CFData. The function follows the Create Rule,
    // so the returned array is owned here and wrapped exactly once.
    let descriptors = unsafe {
        let array_ref = CTFontManagerCreateFontDescriptorsFromData(data.as_concrete_TypeRef());
        if array_ref.is_null() {
            return Err(anyhow!("Could not load font data."));
        }
        CFArray::<CTFontDescriptor>::wrap_under_create_rule(array_ref)
    };
    if descriptors.is_empty() {
        return Err(anyhow!("Font data contains no fonts."));
    }
    Ok(descriptors
        .iter()
        .filter_map(|descriptor| {
            let native_font = core_text::font::new_from_descriptor(&descriptor, 16.0);
            let Some(family) = native_font.get_string_by_name_key(CTFontNameSpecifier::Family)
            else {
                log::warn!("skipping an added font without a family name");
                return None;
            };
            if native_font
                .get_string_by_name_key(CTFontNameSpecifier::PostScript)
                .is_none()
            {
                log::warn!("skipping an added font in family {family:?} without a PostScript name");
                return None;
            }
            let added_face =
                AddedFace::new(CTFontDescriptor::clone(&descriptor), family, &native_font);
            // SAFETY: `native_font` is a valid Core Text font that keeps its own
            // reference to the font data.
            let font =
                unsafe { font_kit::loaders::core_text::Font::from_native_font(&native_font) };
            Some((Handle::from_native(&font), added_face))
        })
        .collect())
}

/// Apple text system using CoreText for font shaping.
pub struct AppleTextSystem {
    state: RwLock<AppleTextSystemState>,
    // Cached glyph measurement and drawing need not wait for line layout.
    sized_fonts: SizedFonts,
    simple_lines: simple_line::WordCache,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct FontKey {
    font_family: SharedString,
    font_features: FontFeatures,
    font_fallbacks: Option<FontFallbacks>,
}

/// A loaded face with features and fallbacks.
#[derive(PartialEq, Eq, Hash)]
struct VariantKey {
    face: FontId,
    features: FontFeatures,
    fallbacks: Option<FontFallbacks>,
    /// Fallbacks can name faces the app added, so they are looked up again once there are more.
    added_faces: usize,
}

struct TabParagraphStyle(CFType);

// This contains only immutable CTParagraphStyle objects, which Core Text permits
// sharing across threads.
unsafe impl Send for TabParagraphStyle {}
unsafe impl Sync for TabParagraphStyle {}

#[derive(Clone)]
struct LoadedFont {
    font: FontKitFont,
    face_info: FontFaceInfo,
    metrics: font_kit::metrics::Metrics,
    weight_axis: Option<WeightAxis>,
}

struct AppleTextSystemState {
    memory_source: MemSource,
    added_faces: Vec<AddedFace>,
    system_source: SystemSource,
    fonts: Vec<LoadedFont>,
    serialized_faces: FontDataCache<FontId>,
    font_selections: FxHashMap<Font, FontId>,
    font_ids_by_postscript_name: FxHashMap<String, FontId>,
    /// The faces of whole families, loaded without features and fallbacks.
    font_ids_by_font_key: FxHashMap<FontKey, SmallVec<[FontId; 4]>>,
    variants: FxHashMap<VariantKey, FontId>,
    /// The source face includes its features and fallbacks. The coordinate is clamped.
    variations: FxHashMap<(FontId, u64), FontId>,
    tab_paragraph_styles: FxHashMap<(FontId, Pixels), TabParagraphStyle>,
    shaped_runs: ShapedRunCache,
    missing_glyph_sink: Option<Arc<dyn MissingGlyphSink>>,
}

/// Share fonts across layout, measurement and drawing. Core Text rebuilds
/// its glyph advance cache for every new `CTFont`.
#[derive(Default)]
struct SizedFonts(RwLock<FxHashMap<(FontId, u32), CTFont>>);

/// Font sizes can animate, so the cache is cleared rather than left to grow.
const MAX_SIZED_FONTS: usize = 256;

/// Shaped ASCII font runs, shared by the lines they appear in. Highlighted code repeats most of
/// its runs, and an edited line keeps all but one.
///
/// Runs unused while a whole generation fills up are dropped with the previous generation.
#[derive(Default)]
struct ShapedRunCache {
    current: ShapedRunGeneration,
    previous: ShapedRunGeneration,
}

#[derive(Default)]
struct ShapedRunGeneration {
    /// Runs by font and exact size, then by text. `None` marks a run that depends on its line.
    runs: FxHashMap<(FontId, u32), FxHashMap<Box<str>, Option<ShapedFontRun>>>,
    text_len: usize,
}

/// How much text a generation of [`ShapedRunCache`] holds, about 700 KiB with its glyphs.
const MAX_SHAPED_RUN_TEXT: usize = 16 * 1024;

/// Longer lines are always shaped whole, so that a single line can't fill the cache.
const MAX_LINE_FROM_SHAPED_RUNS: usize = MAX_SHAPED_RUN_TEXT / 4;

/// A font run of an ASCII line.
struct AsciiRun<'a> {
    text: &'a str,
    font_id: FontId,
    font_size: Pixels,
}

/// The glyphs of a font run, with positions and indices relative to its start.
struct ShapedFontRun {
    glyphs: Box<[ShapedRunGlyph]>,
    width: CGFloat,
}

struct ShapedRunGlyph {
    id: CGGlyph,
    index: u16,
    is_emoji: bool,
    position: CGPoint,
}

impl ShapedRunCache {
    /// Marks the run as used. Returns whether it is cached.
    fn touch(&mut self, run: &AsciiRun) -> bool {
        let font = run.sized_font();
        if self.get(run).is_some() {
            return true;
        }
        let Some((text, shaped)) = self
            .previous
            .runs
            .get_mut(&font)
            .and_then(|runs| runs.remove_entry(run.text))
        else {
            return false;
        };
        self.insert(font, text, shaped);
        true
    }

    fn insert(&mut self, font: (FontId, u32), text: Box<str>, shaped: Option<ShapedFontRun>) {
        let text_len = text.len();
        let replaced = self
            .current
            .runs
            .entry(font)
            .or_default()
            .insert(text, shaped);
        if replaced.is_none() {
            self.current.text_len += text_len;
        }
    }

    fn get(&self, run: &AsciiRun) -> Option<&Option<ShapedFontRun>> {
        self.current.runs.get(&run.sized_font())?.get(run.text)
    }

    /// Makes room for another line. The runs of a line are never dropped while it is laid out.
    fn start_line(&mut self) {
        if self.current.text_len >= MAX_SHAPED_RUN_TEXT {
            self.previous = std::mem::take(&mut self.current);
        }
    }
}

impl AsciiRun<'_> {
    fn sized_font(&self) -> (FontId, u32) {
        (self.font_id, f32::from(self.font_size).to_bits())
    }
}

impl AppleTextSystem {
    /// Create a new AppleTextSystem.
    pub fn new() -> Self {
        Self {
            state: RwLock::new(AppleTextSystemState {
                memory_source: MemSource::empty(),
                added_faces: Vec::new(),
                system_source: SystemSource::new(),
                fonts: Vec::new(),
                serialized_faces: FontDataCache::default(),
                font_selections: FxHashMap::default(),
                font_ids_by_postscript_name: FxHashMap::default(),
                font_ids_by_font_key: FxHashMap::default(),
                variants: FxHashMap::default(),
                variations: FxHashMap::default(),
                tab_paragraph_styles: FxHashMap::default(),
                shaped_runs: ShapedRunCache::default(),
                missing_glyph_sink: None,
            }),
            sized_fonts: SizedFonts::default(),
            simple_lines: simple_line::WordCache::default(),
        }
    }
}

impl Default for AppleTextSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl PlatformTextSystem for AppleTextSystem {
    fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.state.write().add_fonts(fonts)
    }

    fn all_font_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        let collection = core_text::font_collection::create_for_all_families();
        // NOTE: We intentionally avoid using `collection.get_descriptors()` here because
        // it has a memory leak bug in core-text v21.0.0. The upstream code uses
        // `wrap_under_get_rule` but `CTFontCollectionCreateMatchingFontDescriptors`
        // follows the Create Rule (caller owns the result), so it should use
        // `wrap_under_create_rule`. We call the function directly with correct memory management.
        unsafe extern "C" {
            fn CTFontCollectionCreateMatchingFontDescriptors(
                collection: CTFontCollectionRef,
            ) -> CFArrayRef;
        }
        let descriptors: Option<CFArray<CTFontDescriptor>> = unsafe {
            let array_ref =
                CTFontCollectionCreateMatchingFontDescriptors(collection.as_concrete_TypeRef());
            if array_ref.is_null() {
                None
            } else {
                Some(CFArray::wrap_under_create_rule(array_ref))
            }
        };
        let Some(descriptors) = descriptors else {
            return names;
        };
        for descriptor in descriptors.into_iter() {
            names.extend(lenient_font_attributes::family_name(&descriptor));
        }
        if let Ok(fonts_in_memory) = self.state.read().memory_source.all_families() {
            names.extend(fonts_in_memory);
        }
        names
    }

    fn font_id(&self, font: &Font) -> Result<FontId> {
        let lock = self.state.upgradable_read();
        if let Some(font_id) = lock.font_selections.get(font) {
            Ok(*font_id)
        } else {
            let mut lock = RwLockUpgradableReadGuard::upgrade(lock);
            let family_key = FontKey {
                font_family: font.family.clone(),
                font_features: FontFeatures::default(),
                font_fallbacks: None,
            };
            let candidates = if let Some(font_ids) = lock.font_ids_by_font_key.get(&family_key) {
                font_ids.as_slice()
            } else {
                let font_ids = lock.load_family(&font.family)?;
                lock.font_ids_by_font_key
                    .insert(family_key.clone(), font_ids);
                lock.font_ids_by_font_key[&family_key].as_ref()
            };

            let candidate_properties = candidates
                .iter()
                .map(|font_id| font_properties(&lock.fonts[font_id.0].font))
                .collect::<SmallVec<[_; 4]>>();

            let ix = font_kit::matching::find_best_match(
                &candidate_properties,
                &font_kit::properties::Properties {
                    style: fontkit_style(font.style),
                    weight: fontkit_weight(font.weight),
                    stretch: Default::default(),
                },
            )?;

            let font_id = candidates[ix];
            let font_id = lock.variant(font_id, font)?;
            let font_id = lock.instance_for_weight(font_id, font.weight);
            lock.font_selections.insert(font.clone(), font_id);
            Ok(font_id)
        }
    }

    fn font_metrics(&self, font_id: FontId) -> FontMetrics {
        font_kit_metrics_to_metrics(self.state.read().fonts[font_id.0].font.metrics())
    }

    fn generic_font_family(&self, family: GenericFontFamily) -> Option<SharedString> {
        let family = match family {
            GenericFontFamily::Serif => "Times New Roman",
            GenericFontFamily::SansSerif => "Helvetica",
            GenericFontFamily::Monospace => "Menlo",
            GenericFontFamily::Cursive => "Snell Roundhand",
            GenericFontFamily::Fantasy => "Papyrus",
        };
        Some(family.into())
    }

    fn font_data(&self, font_id: FontId) -> Option<FontData> {
        let state = self.state.read();
        if let Some(data) = state.serialized_faces.get(&font_id) {
            return Some(FontData { data, index: 0 });
        }
        let font = state.fonts.get(font_id.0)?.font.native_font();
        drop(state);
        let bytes = serialize_face(&font)?;
        let data = self.state.write().serialized_faces.insert(font_id, bytes);
        Some(FontData { data, index: 0 })
    }

    fn fallback_font(
        &self,
        font_id: FontId,
        character: char,
        excluded: &[FontId],
    ) -> Option<FontId> {
        let lock = self.state.upgradable_read();
        let font = lock.fonts.get(font_id.0)?.font.native_font();
        // A face can have several IDs for different feature and fallback settings.
        let excluded_names = std::iter::once(&font_id)
            .chain(excluded)
            .filter_map(|id| lock.fonts.get(id.0)?.font.postscript_name())
            .collect::<SmallVec<[_; 4]>>();
        let (fallback, fallback_name) = find_fallback(&font, character, |candidate| {
            let candidate = candidate.get_string_by_name_key(CTFontNameSpecifier::PostScript)?;
            if candidate == LAST_RESORT_POSTSCRIPT_NAME || excluded_names.contains(&candidate) {
                return None;
            }
            Some(candidate)
        })?;
        if let Some(id) = lock.font_ids_by_postscript_name.get(&fallback_name) {
            return Some(*id);
        }
        Some(
            RwLockUpgradableReadGuard::upgrade(lock)
                .id_for_native_font(fallback, Some(fallback_name)),
        )
    }

    fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
        Ok(bounds_from_rect(
            self.state.read().fonts[font_id.0]
                .font
                .typographic_bounds(glyph_id.0)?,
        ))
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        self.state.read().advance(font_id, glyph_id)
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        self.state.read().glyph_for_char(font_id, ch)
    }

    fn glyph_raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        Ok(self.raster_bounds(params))
    }

    fn rasterize_glyph(
        &self,
        params: &RenderGlyphParams,
        raster_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        self.draw_glyph(params, raster_bounds)
    }

    fn set_missing_glyph_sink(&self, sink: Option<Arc<dyn MissingGlyphSink>>) {
        self.state.write().missing_glyph_sink = sink;
    }

    fn layout_line(&self, text: &str, font_size: Pixels, font_runs: &[FontRun]) -> LineLayout {
        if let Some(layout) = self.layout_simple_line(text, font_size, font_runs) {
            return layout;
        }
        self.state
            .write()
            .layout_line(text, font_size, font_runs, &self.sized_fonts)
    }

    fn recommended_rendering_mode(
        &self,
        _font_id: FontId,
        _font_size: Pixels,
    ) -> TextRenderingMode {
        TextRenderingMode::Grayscale
    }

    #[cfg(target_os = "macos")]
    fn glyph_dilation_for_color(&self, color: Hsla) -> u8 {
        // When font smoothing is enabled, CoreGraphics thickens glyph strokes by an amount that
        // depends on the foreground color's luminance. We replicate the logic used by CoreGraphics
        // to select between the different levels of dilation.
        if !font_smoothing_allowed_by_user() {
            return 0;
        }
        let rgba: Rgba = color.into();
        let luminance = 0.2126 * rgba.r + 0.7152 * rgba.g + 0.0722 * rgba.b;
        let level = ((4.0 * luminance) + 0.5).floor() as i32;
        level.clamp(0, 4) as u8
    }
}

#[cfg(target_os = "macos")]
fn font_smoothing_allowed_by_user() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| {
        use core_foundation_sys::preferences::{
            CFPreferencesCopyAppValue, kCFPreferencesCurrentApplication,
        };

        let key = CFString::new("AppleFontSmoothing");
        let value_ref = unsafe {
            CFPreferencesCopyAppValue(key.as_concrete_TypeRef(), kCFPreferencesCurrentApplication)
        };
        if value_ref.is_null() {
            return true;
        }
        let value = unsafe { CFType::wrap_under_create_rule(value_ref) };
        let Some(number) = value.downcast_into::<CFNumber>() else {
            return true;
        };
        // Only an explicit value of `0` means that font smoothing is disabled.
        number.to_i64() != Some(0)
    })
}

impl AppleTextSystemState {
    fn add_fonts(&mut self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        let mut handles = Vec::new();
        let mut added_faces = Vec::new();
        let mut families = FxHashSet::default();
        for bytes in fonts {
            for (handle, added_face) in fonts_in_data(bytes)? {
                families.insert(added_face.family.clone());
                handles.push(handle);
                added_faces.push(added_face);
            }
        }
        if handles.is_empty() {
            return Ok(());
        }
        self.memory_source.add_fonts(handles.into_iter())?;
        self.added_faces.extend(added_faces);
        self.font_selections
            .retain(|font, _| font.fallbacks.is_none() && !families.contains(font.family.as_str()));
        self.font_ids_by_font_key.retain(|key, _| {
            key.font_fallbacks.is_none() && !families.contains(key.font_family.as_str())
        });
        Ok(())
    }

    fn load_family(&mut self, name: &str) -> Result<SmallVec<[FontId; 4]>> {
        let name = gpui::font_name_with_fallbacks(name, ".AppleSystemUIFont");

        let mut font_ids = SmallVec::new();
        let mut postscript_names_seen = FxHashSet::default();
        let (family, added) = match self.memory_source.select_family_by_name(name) {
            Ok(family) => (family, true),
            Err(_) => (self.system_source.select_family_by_name(name)?, false),
        };
        for font in family.fonts() {
            let mut font = font.load()?;

            apply_features_and_fallbacks(&mut font, &FontFeatures::default(), None, &[])?;
            let native_font = font.native_font();
            let full_name = native_font.get_string_by_name_key(CTFontNameSpecifier::Full);
            let postscript_name =
                native_font.get_string_by_name_key(CTFontNameSpecifier::PostScript);
            // This block contains a precautionary fix to guard against loading fonts
            // that might cause panics due to `.unwrap()`s up the chain.
            {
                // We use the 'm' character for text measurements in various spots
                // (e.g., the editor). However, at time of writing some of those usages
                // will panic if the font has no 'm' glyph.
                //
                // Therefore, we check up front that the font has the necessary glyph.
                let has_m_glyph = font.glyph_for_char('m').is_some();

                // HACK: The 'Segoe Fluent Icons' font does not have an 'm' glyph,
                // but we need to be able to load it for rendering Windows icons in
                // the Storybook (on macOS).
                let is_segoe_fluent_icons = full_name.as_deref() == Some("Segoe Fluent Icons");

                if !has_m_glyph && !is_segoe_fluent_icons {
                    // I spent far too long trying to track down why a font missing the 'm'
                    // character wasn't loading. This log statement will hopefully save
                    // someone else from suffering the same fate.
                    log::warn!("font {full_name:?} has no 'm' character and was not loaded");
                    continue;
                }
            }

            // font.properties() expects all four traits to be present and numeric.
            if !has_required_font_traits(&native_font.all_traits()) {
                log::error!(
                    "Failed to read traits for font {full_name:?} (PostScript name {postscript_name:?})"
                );
                continue;
            }

            let Some(postscript_name) = postscript_name else {
                log::warn!(
                    "font {full_name:?} in family {name:?} has no PostScript name; skipping"
                );
                continue;
            };
            // Dedup is scoped to this single `load_family` call (issue #55472).
            // The same family can be reloaded later, after `add_fonts`; a global
            // check against `font_ids_by_postscript_name` would skip every
            // already-registered font and leave the second call's `font_ids` empty.
            if !postscript_names_seen.insert(postscript_name.clone()) {
                log::warn!(
                    "skipping duplicate font {full_name:?} with PostScript name \
                     {postscript_name:?} in family {name:?}",
                );
                continue;
            }
            let font_id = FontId(self.fonts.len());
            font_ids.push(font_id);
            // Only app-added fonts use CSS weights as axis coordinates. Installed
            // fonts keep their named instances: SF's Ultralight is at 31, not 100.
            let weight_axis = if added {
                WeightAxis::of(&native_font)
            } else {
                None
            };
            self.font_ids_by_postscript_name
                .insert(postscript_name, font_id);
            self.fonts.push(LoadedFont {
                face_info: font_face_info(&font),
                metrics: font.metrics(),
                font,
                weight_axis,
            });
        }
        Ok(font_ids)
    }

    /// The loaded `face` with the features and fallbacks of `font`. Loading a whole family again
    /// for them would take milliseconds, and an app often uses them for one of its faces only.
    fn variant(&mut self, face: FontId, font: &Font) -> Result<FontId> {
        if font.features == FontFeatures::default() && font.fallbacks.is_none() {
            return Ok(face);
        }
        let key = VariantKey {
            face,
            features: font.features.clone(),
            fallbacks: font.fallbacks.clone(),
            added_faces: self.added_faces.len(),
        };
        if let Some(font_id) = self.variants.get(&key) {
            return Ok(*font_id);
        }
        let mut loaded = self.fonts[face.0].clone();
        apply_features_and_fallbacks(
            &mut loaded.font,
            &font.features,
            font.fallbacks.as_ref(),
            &self.added_faces,
        )?;
        let font_id = FontId(self.fonts.len());
        if let Some(name) = loaded.font.postscript_name() {
            self.font_ids_by_postscript_name.insert(name, font_id);
        }
        self.fonts.push(loaded);
        self.variants.insert(key, font_id);
        Ok(font_id)
    }

    fn instance_for_weight(&mut self, font_id: FontId, weight: FontWeight) -> FontId {
        let Some(axis) = self.fonts[font_id.0]
            .weight_axis
            .and_then(|axis| axis.at_weight(weight))
        else {
            return font_id;
        };
        *self
            .variations
            .entry((font_id, axis.current.to_bits()))
            .or_insert_with(|| {
                let id = FontId(self.fonts.len());
                let source = &self.fonts[font_id.0];
                let font = axis.apply(&source.font);
                self.fonts.push(LoadedFont {
                    metrics: font.metrics(),
                    font,
                    face_info: source.face_info.clone(),
                    weight_axis: Some(axis),
                });
                id
            })
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        Ok(size_from_vector2f(
            self.fonts[font_id.0].font.advance(glyph_id.0)?,
        ))
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        self.fonts[font_id.0].font.glyph_for_char(ch).map(GlyphId)
    }

    /// The ID of a font Core Text shaped a run with, found by its PostScript name. Fonts without
    /// one share an ID, as GPUI has no other name to tell them apart by.
    fn id_for_native_font(
        &mut self,
        requested_font: CTFont,
        postscript_name: Option<String>,
    ) -> FontId {
        let postscript_name = postscript_name.unwrap_or_default();
        if let Some(font_id) = self.font_ids_by_postscript_name.get(&postscript_name) {
            *font_id
        } else {
            let font_id = FontId(self.fonts.len());
            self.font_ids_by_postscript_name
                .insert(postscript_name, font_id);
            // SAFETY: a valid Core Text font; font-kit keeps its own reference.
            let font = unsafe {
                font_kit::loaders::core_text::Font::from_native_font(
                    &requested_font.clone_with_font_size(16.0),
                )
            };
            self.fonts.push(LoadedFont {
                face_info: font_face_info(&font),
                metrics: font.metrics(),
                font,
                weight_axis: None,
            });
            font_id
        }
    }

    fn fallback_font_class(&self, font_id: FontId) -> FallbackFontClass {
        self.fonts[font_id.0].face_info.fallback_class()
    }

    fn is_color_glyph(&self, font_id: FontId, glyph_id: GlyphId) -> bool {
        self.fonts
            .get(font_id.0)
            .is_some_and(|loaded| loaded.face_info.is_color_glyph(glyph_id))
    }
}

impl AppleTextSystem {
    fn raster_bounds(&self, params: &RenderGlyphParams) -> Bounds<DevicePixels> {
        // Optical sizing changes the outline, so measure the font we draw rather
        // than scaling the bounds of the base font.
        let rect = self.sized_fonts.with(
            params.font_id,
            params.font_size,
            || self.state.read().fonts[params.font_id.0].font.native_font(),
            |font| {
                font.get_bounding_rects_for_glyphs(
                    kCTFontOrientationDefault,
                    &[params.glyph_id.0 as CGGlyph],
                )
            },
        );
        // Color layers can draw ink even when the base glyph has no outline.
        if !params.is_emoji && rect.size.width == 0.0 && rect.size.height == 0.0 {
            return Bounds::default();
        }
        // Core Text's y axis points up. Flip it, round outward in device pixels,
        // and leave one pixel on each side for antialiasing.
        let scale = CGFloat::from(params.scale_factor);
        let rect = self.include_color_layers(rect, params);
        let left = rect.origin.x * scale;
        let top = -(rect.origin.y + rect.size.height) * scale;
        let right = (rect.origin.x + rect.size.width) * scale;
        let bottom = -rect.origin.y * scale;
        Bounds::from_corners(
            point(
                DevicePixels(left.floor() as i32),
                DevicePixels(top.floor() as i32),
            ),
            point(
                DevicePixels(right.ceil() as i32),
                DevicePixels(bottom.ceil() as i32),
            ),
        )
        .dilate(DevicePixels(1))
    }

    /// Core Text measures only the base glyph of a `COLR` glyph, which its color layers can extend
    /// past, so take the bounds of the whole font.
    fn include_color_layers(&self, rect: CGRect, params: &RenderGlyphParams) -> CGRect {
        if !params.is_emoji {
            return rect;
        }
        let font = self.sized_fonts.get(params.font_id, params.font_size, || {
            self.state.read().fonts[params.font_id.0].font.native_font()
        });
        if font.get_font_table(u32::from_be_bytes(*b"COLR")).is_none() {
            return rect;
        }
        let all = font.bounding_box();
        let left = rect.origin.x.min(all.origin.x);
        let bottom = rect.origin.y.min(all.origin.y);
        let right = (rect.origin.x + rect.size.width).max(all.origin.x + all.size.width);
        let top = (rect.origin.y + rect.size.height).max(all.origin.y + all.size.height);
        CGRect::new(
            &CGPoint::new(left, bottom),
            &CGSize::new(right - left, top - bottom),
        )
    }

    fn draw_glyph(
        &self,
        params: &RenderGlyphParams,
        glyph_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        if glyph_bounds.size.width.0 == 0 || glyph_bounds.size.height.0 == 0 {
            anyhow::bail!("glyph bounds are empty");
        } else {
            // Add an extra pixel when the subpixel variant isn't zero to make room for anti-aliasing.
            let mut bitmap_size = glyph_bounds.size;
            if params.subpixel_variant.x > 0 {
                bitmap_size.width += DevicePixels(1);
            }
            if params.subpixel_variant.y > 0 {
                bitmap_size.height += DevicePixels(1);
            }
            let bitmap_size = bitmap_size;

            let width = bitmap_size.width.0 as usize;
            let height = bitmap_size.height.0 as usize;
            let pixel_size = if params.is_emoji { 4 } else { 1 };
            let stride = width * pixel_size;

            let draw = |cx: CGContext| {
                // Map Core Text's baseline into the top-left-based raster bounds.
                cx.translate(
                    -glyph_bounds.origin.x.0 as CGFloat,
                    (glyph_bounds.origin.y.0 + glyph_bounds.size.height.0) as CGFloat,
                );
                cx.scale(
                    params.scale_factor as CGFloat,
                    params.scale_factor as CGFloat,
                );

                let subpixel_shift = params
                    .subpixel_variant
                    .map(|v| v as f32 / SUBPIXEL_VARIANTS_X as f32);
                if params.dilation == UNSMOOTHED_GLYPH {
                    cx.set_should_smooth_fonts(false);
                    cx.set_gray_fill_color(0.0, 1.0);
                } else if cfg!(target_os = "macos") && params.dilation > 0 {
                    let luminance = params.dilation as f64 * 0.25;
                    cx.set_should_smooth_fonts(true);
                    cx.set_gray_fill_color(luminance, 1.0);
                } else {
                    cx.set_gray_fill_color(0.0, 1.0);
                }
                // Core Graphics snaps color bitmaps to whole pixels. When the bottom edge falls
                // halfway, it rounds up for text drawn above the origin and down at the origin.
                // Lift the baseline a little so a cached glyph lands where a line of text would.
                let lift = if params.is_emoji {
                    1. / (1024. * params.scale_factor as CGFloat)
                } else {
                    0.
                };
                self.sized_fonts.with(
                    params.font_id,
                    params.font_size,
                    || self.state.read().fonts[params.font_id.0].font.native_font(),
                    |font| {
                        font.draw_glyphs(
                            &[params.glyph_id.0 as CGGlyph],
                            &[CGPoint::new(
                                (subpixel_shift.x / params.scale_factor) as CGFloat,
                                (subpixel_shift.y / params.scale_factor) as CGFloat + lift,
                            )],
                            cx,
                        )
                    },
                );
            };

            // Keep a small, independent bitmap per format on each rasterizing thread.
            // Core Graphics owns the storage, released with the thread-local context.
            const SIDE: usize = 128;
            thread_local! {
                static MASK: std::cell::RefCell<CGContext> = std::cell::RefCell::new(glyph_context(None, SIDE, SIDE, false));
                static COLOR: std::cell::RefCell<CGContext> = std::cell::RefCell::new(glyph_context(None, SIDE, SIDE, true));
            }
            let mut bytes = if width <= SIDE && height <= SIDE {
                let scratch = if params.is_emoji { &COLOR } else { &MASK };
                scratch.with_borrow_mut(|cx| {
                    let row = SIDE * pixel_size;
                    let offset = (SIDE - height) * row;
                    // The origin is at the bottom left, but the first row is at the top.
                    for line in cx.data()[offset..].chunks_exact_mut(row) {
                        line[..stride].fill(0);
                    }
                    cx.save();
                    draw(cx.clone());
                    cx.restore();
                    let mut bytes = Vec::with_capacity(stride * height);
                    for line in cx.data()[offset..].chunks_exact(row) {
                        bytes.extend_from_slice(&line[..stride]);
                    }
                    bytes
                })
            } else {
                let mut bytes = vec![0; stride * height];
                draw(glyph_context(
                    Some(&mut bytes),
                    width,
                    height,
                    params.is_emoji,
                ));
                bytes
            };

            if params.is_emoji {
                // Convert from RGBA with premultiplied alpha to BGRA with straight alpha.
                for pixel in bytes.chunks_exact_mut(4) {
                    swap_rgba_pa_to_bgra(pixel);
                }
            }

            Ok((bitmap_size, bytes))
        }
    }
}

fn glyph_context(bytes: Option<&mut [u8]>, width: usize, height: usize, color: bool) -> CGContext {
    let (space, alpha, stride) = if color {
        (
            CGColorSpace::create_device_rgb(),
            kCGImageAlphaPremultipliedLast,
            4 * width,
        )
    } else {
        (CGColorSpace::create_device_gray(), kCGImageAlphaOnly, width)
    };
    let cx = CGContext::create_bitmap_context(
        bytes.map(|b| b.as_mut_ptr().cast()),
        width,
        height,
        8,
        stride,
        &space,
        alpha,
    );
    cx.set_text_drawing_mode(CGTextDrawingMode::CGTextFill);
    cx.set_allows_antialiasing(true);
    cx.set_should_antialias(true);
    cx.set_allows_font_subpixel_positioning(true);
    cx.set_should_subpixel_position_fonts(true);
    cx.set_allows_font_subpixel_quantization(false);
    cx.set_should_subpixel_quantize_fonts(false);

    cx
}

impl SizedFonts {
    fn get(&self, font_id: FontId, size: Pixels, base_font: impl FnOnce() -> CTFont) -> CTFont {
        self.with(font_id, size, base_font, CTFont::clone)
    }

    fn with<R>(
        &self,
        font_id: FontId,
        size: Pixels,
        base_font: impl FnOnce() -> CTFont,
        f: impl FnOnce(&CTFont) -> R,
    ) -> R {
        let key = (font_id, f32::from(size).to_bits());
        if let Some(font) = self.0.read().get(&key) {
            return f(font);
        }
        // Layout already holds the state lock. Never acquire it from inside
        // the cache lock when resolving a fallback face for rasterization.
        let base = base_font();
        let mut fonts = self.0.write();
        if let Some(font) = fonts.get(&key) {
            return f(font);
        }
        if fonts.len() >= MAX_SIZED_FONTS {
            fonts.clear();
        }
        let font = base.clone_with_font_size(size.into());
        let result = f(&font);
        fonts.insert(key, font);
        result
    }
}

impl AppleTextSystemState {
    /// Assembles an ASCII line of several font runs from the runs shaped for earlier lines.
    ///
    /// Core Text gives the same glyphs either way: `layout_line` alternates the font size, so
    /// adjacent runs are never joined or kerned, and ASCII needs no reordering. Returns `None` if
    /// the line is long or has tabs or characters its fonts lack.
    fn layout_line_from_shaped_runs(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        sized_fonts: &SizedFonts,
    ) -> Option<LineLayout> {
        if font_runs.len() < 2
            || text.len() > MAX_LINE_FROM_SHAPED_RUNS
            || font_runs.iter().map(|run| run.len).sum::<usize>() != text.len()
            || text.bytes().any(|byte| byte.is_ascii_control())
        {
            return None;
        }
        let mut max_ascent = 0.0f32;
        let mut max_descent = 0.0f32;
        let mut line_runs = SmallVec::<[AsciiRun; 16]>::new();
        let mut rest = text;
        for run in font_runs {
            let metrics = &self.fonts[run.font_id.0].metrics;
            let font_scale = f32::from(font_size) / metrics.units_per_em as f32;
            max_ascent = max_ascent.max(metrics.ascent * font_scale);
            max_descent = max_descent.max(-metrics.descent * font_scale);
            if run.len == 0 {
                continue;
            }
            let run_text;
            (run_text, rest) = rest.split_at(run.len);
            line_runs.push(AsciiRun {
                text: run_text,
                font_id: run.font_id,
                font_size: if line_runs.len() % 2 == 1 {
                    px(f32::from(font_size).next_up())
                } else {
                    font_size
                },
            });
        }

        self.shaped_runs.start_line();
        let mut resolved = SmallVec::<[_; 16]>::new();
        for (ix, run) in line_runs.iter().enumerate() {
            if let Some(shaped) = self.shaped_runs.get(run) {
                resolved.push((run, shaped));
                continue;
            }

            // Inserting or promoting runs can invalidate references into the current generation.
            drop(resolved);
            let missing: SmallVec<[usize; 16]> = (ix..line_runs.len())
                .filter(|&ix| !self.shaped_runs.touch(&line_runs[ix]))
                .collect();
            // One Core Text line costs less than many short ones.
            if missing.len() * 2 > line_runs.len() {
                self.shape_ascii_runs(&line_runs, sized_fonts);
            } else {
                for ix in missing {
                    self.shape_ascii_runs(&line_runs[ix..=ix], sized_fonts);
                }
            }
            resolved = SmallVec::with_capacity(line_runs.len());
            for run in &line_runs {
                resolved.push((run, self.shaped_runs.get(run)?));
            }
            break;
        }

        let mut runs = Vec::new();
        let mut width: CGFloat = 0.0;
        let mut start = 0;
        for group in resolved.chunk_by(|a, b| a.0.font_id == b.0.font_id) {
            let count = group.iter().try_fold(0, |count, (_, shaped)| {
                Some(count + shaped.as_ref()?.glyphs.len())
            })?;
            let mut glyphs = ShapedGlyphs::with_capacity(count);
            for (run, shaped) in group {
                let shaped = shaped.as_ref()?;
                for glyph in &shaped.glyphs {
                    let position = glyph.position;
                    glyphs.push(ShapedGlyph {
                        id: GlyphId(glyph.id.into()),
                        position: point((width + position.x) as f32, -position.y as f32).map(px),
                        index: start + usize::from(glyph.index),
                        is_emoji: glyph.is_emoji,
                    });
                }
                width += shaped.width;
                start += run.text.len();
            }
            runs.push(ShapedRun {
                font_id: group[0].0.font_id,
                glyphs,
            });
        }
        Some(LineLayout {
            runs,
            font_size,
            width: width.into(),
            ascent: max_ascent.into(),
            descent: max_descent.into(),
            len: text.len(),
        })
    }

    /// Shapes adjacent runs of a line in one Core Text line and caches each of them. Runs that need
    /// a fallback font are cached as `None`, since the fallback is up to the whole line.
    fn shape_ascii_runs(&mut self, runs: &[AsciiRun], sized_fonts: &SizedFonts) {
        let text: String = runs.iter().map(|run| run.text).collect();
        let mut string = CFMutableAttributedString::new();
        string.replace_str(
            &utf16_cf_string_with_ascii(&text, true),
            CFRange::init(0, 0),
        );
        struct Source {
            range: Range<usize>,
            font: CTFont,
            glyphs: Vec<ShapedRunGlyph>,
            width: CGFloat,
            is_complete: bool,
        }
        let mut start = 0;
        let mut sources: SmallVec<[Source; 16]> = runs
            .iter()
            .map(|run| {
                let range = start..start + run.text.len();
                start = range.end;
                let font = sized_fonts.get(run.font_id, run.font_size, || {
                    self.fonts[run.font_id.0].font.native_font()
                });
                let cf_range = CFRange::init(range.start as CFIndex, range.len() as CFIndex);
                // SAFETY: the range covers this run in the attributed string.
                unsafe {
                    string.set_attribute(cf_range, kCTFontAttributeName, &font);
                }
                Source {
                    glyphs: Vec::with_capacity(range.len()),
                    range,
                    font,
                    width: 0.0,
                    is_complete: true,
                }
            })
            .collect();

        let line = CTLine::new_with_attributed_string(string.as_concrete_TypeRef());
        // The left edge of the current Core Text run in the line.
        let mut line_x: CGFloat = 0.0;
        for glyph_run in line.glyph_runs().iter() {
            let indices = glyph_run.string_indices();
            let Some(&first) = indices.first() else {
                continue;
            };
            let source_ix = sources.partition_point(|source| source.range.end <= first as usize);
            let source = &mut sources[source_ix];
            let font_id = runs[source_ix].font_id;
            let run_width = glyph_run.get_typographic_bounds().width;
            let uses_requested_font = glyph_run.attributes().is_some_and(|attributes| {
                // SAFETY: `kCTFontAttributeName` is an immutable string constant.
                attributes
                    .find(unsafe { kCTFontAttributeName })
                    .and_then(|font| font.downcast::<CTFont>())
                    .is_some_and(|font| font == source.font)
            });
            source.is_complete &= uses_requested_font;
            let source_x = line_x - source.width;
            for ((&id, position), &index) in glyph_run
                .glyphs()
                .iter()
                .zip(glyph_run.positions().iter())
                .zip(indices.iter())
            {
                source.is_complete &= id != 0 && id != INVALID_GLYPH;
                source.glyphs.push(ShapedRunGlyph {
                    id,
                    index: (index as usize - source.range.start) as u16,
                    is_emoji: self.fonts[font_id.0]
                        .face_info
                        .is_color_glyph(GlyphId(id.into())),
                    position: CGPoint::new(position.x - source_x, position.y),
                });
            }
            source.width += run_width;
            line_x += run_width;
        }
        for (run, source) in runs.iter().zip(sources) {
            let shaped = source.is_complete.then(|| ShapedFontRun {
                glyphs: source.glyphs.into(),
                width: source.width,
            });
            self.shaped_runs
                .insert(run.sized_font(), run.text.into(), shaped);
        }
    }

    fn layout_line(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        sized_fonts: &SizedFonts,
    ) -> LineLayout {
        // Core Text would shape the text at the size its base font was loaded with.
        if font_size <= Pixels::ZERO {
            return LineLayout {
                font_size,
                len: text.len(),
                ..Default::default()
            };
        }
        // Construct the attributed string, converting UTF8 ranges to UTF16 ranges.
        let mut string = CFMutableAttributedString::new();
        let mut requested_fonts = SmallVec::<[(CFIndex, CTFont); 4]>::new();
        let mut max_ascent = 0.0f32;
        let mut max_descent = 0.0f32;

        let text_is_ascii = text.is_ascii();
        if text_is_ascii
            && let Some(layout) =
                self.layout_line_from_shaped_runs(text, font_size, font_runs, sized_fonts)
        {
            return layout;
        }
        {
            string.replace_str(
                &utf16_cf_string_with_ascii(text, text_is_ascii),
                CFRange::init(0, 0),
            );
            let mut text = text;
            let mut utf16_start = 0;
            // CoreText merges adjacent runs that end up in equal fonts, including runs of
            // different fonts that fall back to the same one, so every other run that draws
            // text is set a hair larger to keep ligatures from forming across them. The first
            // run keeps its exact size: SF tracks by its exact point size, and a nudged size
            // draws wider or narrower than AppKit sets the same text.
            let mut break_ligature = false;
            for run in font_runs {
                let text_run;
                (text_run, text) = text.split_at(run.len);

                let length = if text_is_ascii || text_run.is_ascii() {
                    text_run.len() as CFIndex
                } else {
                    text_run.encode_utf16().count() as CFIndex
                };
                let cf_range = CFRange::init(utf16_start, length);
                utf16_start += length;
                let loaded = &self.fonts[run.font_id.0];
                let font = &loaded.font;

                let font_metrics = &loaded.metrics;
                let font_scale = f32::from(font_size) / font_metrics.units_per_em as f32;
                max_ascent = max_ascent.max(font_metrics.ascent * font_scale);
                max_descent = max_descent.max(-font_metrics.descent * font_scale);

                let font_size = if break_ligature {
                    px(f32::from(font_size).next_up())
                } else {
                    font_size
                };
                let sized_font = sized_fonts.get(run.font_id, font_size, || font.native_font());
                // SAFETY: the range covers this run in the attributed string.
                unsafe {
                    string.set_attribute(cf_range, kCTFontAttributeName, &sized_font);
                }
                requested_fonts.push((utf16_start, sized_font));
                // Files often start with a byte order mark, which draws nothing, so a run of just
                // that mark at the start of the line doesn't take the exact size from the text
                // after it.
                let leading_byte_order_mark = cf_range.location == 0 && text_run == "\u{feff}";
                if length > 0 && !leading_byte_order_mark {
                    break_ligature = !break_ligature;
                }
            }
        }
        if text.as_bytes().contains(&b'\t')
            && let Some(first_run) = font_runs.first()
        {
            let key = (first_run.font_id, font_size);
            // Font sizes can animate, as for `sized_fonts`.
            if self.tab_paragraph_styles.len() >= MAX_SIZED_FONTS
                && !self.tab_paragraph_styles.contains_key(&key)
            {
                self.tab_paragraph_styles.clear();
            }
            let paragraph_style = self.tab_paragraph_styles.entry(key).or_insert_with(|| {
                let mut space = CFMutableAttributedString::new();
                space.replace_str(&CFString::new(" "), CFRange::init(0, 0));
                let font = &self.fonts[first_run.font_id.0].font;
                unsafe {
                    space.set_attribute(
                        CFRange::init(0, 1),
                        kCTFontAttributeName,
                        &font.native_font().clone_with_font_size(font_size.into()),
                    );
                }
                let space = CTLine::new_with_attributed_string(space.as_concrete_TypeRef());
                let interval = 4.0 * space.get_typographic_bounds().width;
                let tab_stops = CFArray::<CFType>::from_CFTypes(&[]);
                let tab_stops = tab_stops.as_concrete_TypeRef();
                let settings = [
                    CTParagraphStyleSetting {
                        spec: CTParagraphStyleSpecifier::TabStops,
                        valueSize: std::mem::size_of_val(&tab_stops),
                        value: NonNull::from(&tab_stops).cast(),
                    },
                    CTParagraphStyleSetting {
                        spec: CTParagraphStyleSpecifier::DefaultTabInterval,
                        valueSize: std::mem::size_of_val(&interval),
                        value: NonNull::from(&interval).cast(),
                    },
                ];
                let paragraph_style =
                    unsafe { CTParagraphStyle::new(settings.as_ptr(), settings.len()) };
                TabParagraphStyle(unsafe {
                    CFType::wrap_under_get_rule(
                        (&*paragraph_style as *const CTParagraphStyle).cast(),
                    )
                })
            });
            unsafe {
                string.set_attribute(
                    CFRange::init(0, string.char_len()),
                    kCTParagraphStyleAttributeName,
                    &paragraph_style.0,
                );
            }
        }
        // Retrieve the glyphs from the shaped line, converting UTF16 offsets to UTF8 offsets.
        let line = CTLine::new_with_attributed_string(string.as_concrete_TypeRef());
        let glyph_runs = line.glyph_runs();
        let mut runs = <Vec<ShapedRun>>::with_capacity(glyph_runs.len() as usize);
        let mut ix_converter = StringIndexConverter::new(text);
        let mut missing_text_indices = Vec::new();
        let mut hanging_space_x = 0.;
        let joins_characters = !text_is_ascii && text.chars().any(may_join_another);
        let letter_starts = if joins_characters {
            text.grapheme_indices(true).map(|(ix, _)| ix).collect()
        } else {
            Vec::new()
        };
        let mut run_glyphs = Vec::new();
        for run in glyph_runs.into_iter() {
            let attributes = run.attributes().unwrap();
            let font = unsafe {
                attributes
                    .get(kCTFontAttributeName)
                    .downcast::<CTFont>()
                    .unwrap()
            };
            // PostScript names don't distinguish feature and fallback configurations.
            // Use the source run's ID unless Core Text substituted a different font.
            let indices = run.string_indices();
            let Some(&first) = indices.first() else {
                continue;
            };
            let source = requested_fonts.partition_point(|(end, _)| *end <= first);
            let (font_id, is_last_resort) = if requested_fonts
                .get(source)
                .is_some_and(|(_, requested)| *requested == font)
            {
                (font_runs[source].font_id, false)
            } else {
                let name = font.get_string_by_name_key(CTFontNameSpecifier::PostScript);
                let is_last_resort = self.missing_glyph_sink.is_some()
                    && name.as_deref() == Some(LAST_RESORT_POSTSCRIPT_NAME);
                (self.id_for_native_font(font, name), is_last_resort)
            };

            let glyphs = match runs.last_mut() {
                Some(run) if run.font_id == font_id => &mut run.glyphs,
                Some(run) if run.glyphs.is_empty() => {
                    run.font_id = font_id;
                    &mut run.glyphs
                }
                _ => {
                    runs.push(ShapedRun {
                        font_id,
                        glyphs: ShapedGlyphs::with_capacity(
                            run.glyph_count().try_into().unwrap_or(0),
                        ),
                    });
                    &mut runs.last_mut().unwrap().glyphs
                }
            };
            for ((&glyph_id, position), &glyph_utf16_ix) in run
                .glyphs()
                .iter()
                .zip(run.positions().iter())
                .zip(indices.iter())
            {
                if glyph_id == INVALID_GLYPH {
                    continue;
                }
                let glyph_utf16_ix = usize::try_from(glyph_utf16_ix).unwrap();
                let utf8_ix = if text_is_ascii {
                    glyph_utf16_ix
                } else {
                    ix_converter.seek_utf16_ix(glyph_utf16_ix);
                    ix_converter.utf8_ix
                };
                if is_last_resort || glyph_id == 0 {
                    missing_text_indices.push(utf8_ix);
                }
                if position.x < hanging_space_x && text[utf8_ix..].starts_with(char::is_whitespace)
                {
                    hanging_space_x = position.x;
                }
                let glyph = ShapedGlyph {
                    id: GlyphId(glyph_id as u32),
                    position: point(position.x as f32, -position.y as f32).map(px),
                    index: utf8_ix,
                    is_emoji: self.is_color_glyph(font_id, GlyphId(glyph_id.into())),
                };
                if joins_characters {
                    run_glyphs.push(glyph);
                } else {
                    glyphs.push(glyph);
                }
            }
            if joins_characters {
                join_clusters(
                    text,
                    &letter_starts,
                    &mut run_glyphs,
                    is_right_to_left(&run),
                );
                for glyph in run_glyphs.drain(..) {
                    glyphs.push(glyph);
                }
            }
        }
        if runs.last().is_some_and(|run| run.glyphs.is_empty()) {
            runs.pop();
        }
        // Core Text hangs the spaces at the end of a right-to-left line over its left edge, but
        // counts them in the width.
        if hanging_space_x < 0. {
            for run in &mut runs {
                run.glyphs.translate(0, px(-hanging_space_x as f32));
            }
        }
        if let Some(sink) = &self.missing_glyph_sink {
            let missing_glyphs =
                MissingGlyph::for_text_indices(text, font_runs, missing_text_indices, |font_id| {
                    self.fallback_font_class(font_id)
                });
            if !missing_glyphs.is_empty() {
                sink.report(missing_glyphs);
            }
        }
        let typographic_bounds = line.get_typographic_bounds();
        LineLayout {
            runs,
            font_size,
            width: typographic_bounds.width.into(),
            ascent: max_ascent.into(),
            descent: max_descent.into(),
            len: text.len(),
        }
    }
}

fn is_right_to_left(run: &CTRun) -> bool {
    // SAFETY: Both types stand for the same Core Text object, which `run` keeps alive.
    let status = unsafe { (*run.as_concrete_TypeRef().cast::<objc2_core_text::CTRun>()).status() };
    status.contains(CTRunStatus::RightToLeft)
}

/// Whether a character may form one letter with the one before or after it. Most text has none, and
/// each of its characters stands alone: Latin, Greek and Cyrillic letters, punctuation, symbols, and
/// Chinese, Japanese and Korean characters.
fn may_join_another(character: char) -> bool {
    !matches!(
        character,
        '\0'..='\u{2ff}'
            | '\u{370}'..='\u{482}'
            | '\u{48a}'..='\u{590}'
            | '\u{200e}'..='\u{20cf}'
            | '\u{2100}'..='\u{2bff}'
            | '\u{3000}'..='\u{3029}'
            | '\u{3030}'..='\u{3098}'
            | '\u{309b}'..='\u{9fff}'
            | '\u{ac00}'..='\u{d7a3}'
            | '\u{ff01}'..='\u{ff9d}'
    )
}

/// Whether the character at `index` always belongs to the letter before it.
fn is_mark(text: &str, index: usize) -> bool {
    let Some(character) = text[index..].chars().next() else {
        return false;
    };
    let mut with_letter = [b'a'; 5];
    let len = 1 + character.encode_utf8(&mut with_letter[1..]).len();
    str::from_utf8(&with_letter[..len]).is_ok_and(|text| text.graphemes(true).count() == 1)
}

/// Gives all glyphs of a cluster in a run the index of its first character, as the other platforms'
/// text systems do. `letter_starts` are the starts of all letters of the text.
///
/// Core Text gives each glyph the index of its own character. A mark over a letter has another
/// index than the letter then, and Indic scripts draw some characters before the ones they follow
/// in the text, such as the vowel sign of हि. Carets and hits need whole letters in the order in
/// which the run reads.
fn join_clusters(
    text: &str,
    letter_starts: &[usize],
    glyphs: &mut [ShapedGlyph],
    is_right_to_left: bool,
) {
    let mut indices = glyphs
        .iter()
        .map(|glyph| glyph.index)
        .collect::<SmallVec<[usize; 64]>>();
    indices.sort_unstable();
    let Some(&run_start) = indices.first() else {
        return;
    };
    // The letter of a mark in another font is in another run.
    let letter_start = |index| {
        letter_starts[letter_starts.partition_point(|&start| start <= index) - 1].max(run_start)
    };
    indices.dedup_by_key(|index| letter_start(*index));
    // The second letter of a ligature, like the alef of لا, has no glyph but those of its marks. They
    // belong to the first letter. A letter with other glyphs stays a letter, like र्टी without a
    // glyph for its first character.
    indices.retain(|index| *index == letter_start(*index) || !is_mark(text, *index));
    let starts = indices
        .into_iter()
        .map(letter_start)
        .collect::<SmallVec<[usize; 64]>>();
    let cluster_start = |index| starts[starts.partition_point(|&start| start <= index) - 1];

    if is_right_to_left {
        // The left edge of a cluster is the one of its first glyph. Marks come before their letter,
        // and so do dots that a font draws as glyphs of their own.
        for letter in glyphs.chunk_by_mut(|a, b| cluster_start(a.index) == cluster_start(b.index)) {
            letter.reverse();
            letter.sort_by_key(|glyph| glyph.index);
            let start = cluster_start(letter[0].index);
            for glyph in letter {
                glyph.index = start;
            }
        }
        return;
    }

    // Join the letters that trade places. A cluster starts where all glyphs before it are of
    // earlier text and all others are not.
    let mut following = SmallVec::<[usize; 32]>::from_elem(0, glyphs.len());
    let mut smallest = usize::MAX;
    for (glyph, following) in glyphs.iter_mut().zip(&mut following).rev() {
        glyph.index = cluster_start(glyph.index);
        smallest = smallest.min(glyph.index);
        *following = smallest;
    }
    let mut cluster = smallest;
    let mut largest = None;
    for (glyph, following) in glyphs.iter_mut().zip(following) {
        if largest.is_some_and(|largest| largest < following) {
            cluster = following;
        }
        largest = largest.max(Some(glyph.index));
        glyph.index = cluster;
    }
}

/// The font Core Text falls back to once no other font covers a character. It draws a placeholder
/// for every character, so its glyphs aren't missing by id.
const LAST_RESORT_POSTSCRIPT_NAME: &str = "LastResort";

/// `kCGFontIndexInvalid`: the id Core Text gives a glyph that draws nothing, such as one for a
/// byte order mark at the start of a line. No font has a glyph with this id.
const INVALID_GLYPH: CGGlyph = 0xFFFF;

/// `text` as a `CFString` of its UTF-16 code units. `CFString::new` decodes UTF-8 and drops a
/// leading U+FEFF as a byte order mark, which would shift every UTF-16 index after it.
pub(crate) fn utf16_cf_string(text: &str) -> CFString {
    utf16_cf_string_with_ascii(text, text.is_ascii())
}

fn utf16_cf_string_with_ascii(text: &str, is_ascii: bool) -> CFString {
    if is_ascii {
        // SAFETY: `text` contains only ASCII bytes (no leading U+FEFF) and outlives the call, which copies them.
        let string = unsafe {
            CFStringCreateWithBytes(
                kCFAllocatorDefault,
                text.as_ptr(),
                text.len() as CFIndex,
                kCFStringEncodingASCII,
                0,
            )
        };
        // SAFETY: `CFStringCreateWithBytes` returns a new string the caller owns.
        return unsafe { CFString::wrap_under_create_rule(string) };
    }
    let utf16: SmallVec<[u16; 128]> = text.encode_utf16().collect();
    // SAFETY: `utf16` holds `utf16.len()` code units and outlives the call, which copies them.
    let string = unsafe {
        CFStringCreateWithCharacters(kCFAllocatorDefault, utf16.as_ptr(), utf16.len() as CFIndex)
    };
    // SAFETY: `CFStringCreateWithCharacters` returns a new string the caller owns.
    unsafe { CFString::wrap_under_create_rule(string) }
}

#[derive(Debug, Clone)]
struct StringIndexConverter<'a> {
    text: &'a str,
    /// Index in UTF-8 bytes
    utf8_ix: usize,
    /// Index in UTF-16 code units
    utf16_ix: usize,
}

impl<'a> StringIndexConverter<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            text,
            utf8_ix: 0,
            utf16_ix: 0,
        }
    }

    fn seek_utf16_ix(&mut self, utf16_target: usize) {
        if self.utf16_ix < utf16_target {
            for c in self.text[self.utf8_ix..].chars() {
                self.utf8_ix += c.len_utf8();
                self.utf16_ix += c.len_utf16();
                if self.utf16_ix >= utf16_target {
                    break;
                }
            }
        } else if self.utf16_ix > utf16_target {
            // Right-to-left runs visit clusters in descending text order.
            for (ix, c) in self.text[..self.utf8_ix].char_indices().rev() {
                let previous = self.utf16_ix - c.len_utf16();
                if previous < utf16_target {
                    break;
                }
                self.utf8_ix = ix;
                self.utf16_ix = previous;
            }
        }
    }
}

/// The glyphs Core Text draws in color, which include `COLR` version 1 paint graphs.
const COLOR_GLYPH_SUPPORT: ColorGlyphSupport = ColorGlyphSupport {
    colr: ColrSupport::LayersAndPaintGraphs,
    bitmaps: ColorBitmapSupport::DrawnAndMirrored,
};

fn has_required_font_traits(traits: &CTFontTraits) -> bool {
    // SAFETY: Core Text exports these keys as immutable string constants.
    let keys = unsafe {
        [
            kCTFontSymbolicTrait,
            kCTFontWidthTrait,
            kCTFontWeightTrait,
            kCTFontSlantTrait,
        ]
    };
    keys.into_iter().all(|key| {
        traits
            .find(key)
            .is_some_and(|value| value.downcast::<CFNumber>().is_some())
    })
}

/// Core Text tells only whether a font has color glyphs, not which ones, so the tables are read
/// directly.
fn font_face_info(font: &FontKitFont) -> FontFaceInfo {
    let font = font.native_font();
    FontFaceInfo::from_tables(
        |tag| font.get_font_table(u32::from_be_bytes(tag)),
        COLOR_GLYPH_SUPPORT,
    )
}

fn font_kit_metrics_to_metrics(metrics: Metrics) -> FontMetrics {
    FontMetrics {
        units_per_em: metrics.units_per_em,
        ascent: metrics.ascent,
        descent: metrics.descent,
        line_gap: metrics.line_gap,
        underline_position: metrics.underline_position,
        underline_thickness: metrics.underline_thickness,
        cap_height: metrics.cap_height,
        x_height: metrics.x_height,
        bounding_box: bounds_from_rect(metrics.bounding_box),
    }
}

fn bounds_from_rect(rect: RectF) -> Bounds<f32> {
    Bounds {
        origin: point(rect.origin_x(), rect.origin_y()),
        size: size(rect.width(), rect.height()),
    }
}

// impl From<Vector2I> for Size<DevicePixels> {
//     fn from(value: Vector2I) -> Self {
//         size(value.x().into(), value.y().into())
//     }
// }

// impl From<RectI> for Bounds<i32> {
//     fn from(rect: RectI) -> Self {
//         Bounds {
//             origin: point(rect.origin_x(), rect.origin_y()),
//             size: size(rect.width(), rect.height()),
//         }
//     }
// }

// impl From<Point<u32>> for Vector2I {
//     fn from(size: Point<u32>) -> Self {
//         Vector2I::new(size.x as i32, size.y as i32)
//     }
// }

fn size_from_vector2f(vec: Vector2F) -> Size<f32> {
    size(vec.x(), vec.y())
}

/// The properties of a face with the CSS weight of Apple's Medium, Heavy and Black. font-kit reads
/// them as 530, 780 and 810, so asking for 500 or 800 would select Regular or Black.
fn font_properties(font: &FontKitFont) -> font_kit::properties::Properties {
    let mut properties = font.properties();
    let weight = normalized_weight(&font.native_font());
    for (apple_weight, css_weight) in [(0.23, 500.), (0.56, 800.), (0.62, 900.)] {
        if (weight - apple_weight).abs() < 0.005 {
            properties.weight = FontkitWeight(css_weight);
        }
    }
    properties
}

fn fontkit_weight(value: FontWeight) -> FontkitWeight {
    FontkitWeight(value.0)
}

fn fontkit_style(style: FontStyle) -> FontkitStyle {
    match style {
        FontStyle::Normal => FontkitStyle::Normal,
        FontStyle::Italic => FontkitStyle::Italic,
        FontStyle::Oblique => FontkitStyle::Oblique,
    }
}

#[cfg(test)]
mod variant_tests {
    use super::{
        AppleTextSystem, FontFallbacks, FontFeatures, FontId, FontRun, FontWeight, LoadedFont,
        PlatformTextSystem, apply_features_and_fallbacks,
    };
    use gpui::{font, px};
    use std::borrow::Cow;

    #[test]
    fn features_and_fallbacks_load_only_the_face_in_use() {
        let text_system = AppleTextSystem::new();
        let loaded = || text_system.state.read().fonts.len();
        let plain = font(".SystemUIFont");
        let plain_id = text_system.font_id(&plain).unwrap();
        let family = loaded();
        assert!(family > 1);

        let mut digits = plain.clone();
        digits.features = FontFeatures::new([("tnum".parse().unwrap(), 1)]);
        let digits_id = text_system.font_id(&digits).unwrap();
        assert_ne!(digits_id, plain_id);
        assert_eq!(loaded(), family + 1);
        let mut bold = digits.clone();
        bold.weight = FontWeight::BOLD;
        assert_ne!(text_system.font_id(&bold).unwrap(), digits_id);
        assert_eq!(loaded(), family + 2);
        let mut with_fallbacks = digits.clone();
        with_fallbacks.fallbacks = Some(FontFallbacks::from_fonts(vec!["Menlo".into()]));
        assert_ne!(text_system.font_id(&with_fallbacks).unwrap(), digits_id);
        assert_eq!(loaded(), family + 3);

        let mut zeros = plain.clone();
        zeros.features = FontFeatures::new([("zero".parse().unwrap(), 1)]);
        assert_ne!(text_system.font_id(&zeros).unwrap(), digits_id);
        assert_eq!(loaded(), family + 4);

        for (font, id) in [(&plain, plain_id), (&digits, digits_id)] {
            assert_eq!(text_system.font_id(font).unwrap(), id);
        }
        assert_eq!(loaded(), family + 4);
    }

    #[test]
    fn weights_that_select_the_same_face_share_its_variant() {
        let text_system = AppleTextSystem::new();
        let mut font = font("Helvetica");
        font.features = FontFeatures::new([("liga".parse().unwrap(), 0)]);
        let id = text_system.font_id(&font).unwrap();
        let loaded = text_system.state.read().fonts.len();
        font.weight = FontWeight(410.);
        assert_eq!(text_system.font_id(&font).unwrap(), id);
        assert_eq!(text_system.state.read().fonts.len(), loaded);
    }

    #[test]
    fn features_and_fallbacks_match_a_face_loaded_with_them() {
        let text = "0123 1/2 office fi 11:11 \u{e000}";
        let line = |text_system: &AppleTextSystem, font_id| {
            let runs = [FontRun {
                len: text.len(),
                font_id,
            }];
            let layout = text_system.layout_line(text, px(17.), &runs);
            layout
                .runs
                .iter()
                .flat_map(|run| run.glyphs.iter())
                .map(|glyph| (glyph.id, glyph.index, glyph.position))
                .collect::<Vec<_>>()
        };
        let mut lines = Vec::new();
        for (family, features, fallback) in [
            (".SystemUIFont", vec![], None),
            (".SystemUIFont", vec![("tnum", 1)], None),
            (".SystemUIFont", vec![("frac", 1), ("tnum", 1)], None),
            ("Helvetica", vec![("liga", 0)], None),
            ("Helvetica", vec![], Some("Menlo")),
        ] {
            let mut font = font(family);
            font.features = FontFeatures::new(
                features
                    .iter()
                    .map(|(tag, value)| (tag.parse().unwrap(), *value)),
            );
            font.fallbacks = fallback.map(|name| FontFallbacks::from_fonts(vec![name.into()]));
            let text_system = AppleTextSystem::new();
            let font_id = text_system.font_id(&font).unwrap();
            let made = line(&text_system, font_id);

            // Load the same face again, and give it the features and fallbacks directly.
            let mut state = text_system.state.write();
            let name = state.fonts[font_id.0].font.postscript_name().unwrap();
            let family = gpui::font_name_with_fallbacks(family, ".AppleSystemUIFont");
            let handles = state.system_source.select_family_by_name(family).unwrap();
            let mut face = handles
                .fonts()
                .iter()
                .map(|handle| handle.load().unwrap())
                .find(|face| face.postscript_name().as_ref() == Some(&name))
                .unwrap();
            apply_features_and_fallbacks(&mut face, &font.features, font.fallbacks.as_ref(), &[])
                .unwrap();
            let direct_id = FontId(state.fonts.len());
            let direct = LoadedFont {
                font: face,
                ..state.fonts[font_id.0].clone()
            };
            state.fonts.push(direct);
            drop(state);
            assert_eq!(made, line(&text_system, direct_id), "{font:?}");
            lines.push(made);
        }
        assert_ne!(lines[0], lines[1]);
        assert_ne!(lines[1], lines[2]);
    }

    #[test]
    fn fallbacks_find_a_family_that_is_added_later() {
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![Cow::Borrowed(include_bytes!(
                "../../gpui/test_fonts/GpuiTestColor.ttf"
            ))])
            .unwrap();
        let mut primary = font("GpuiTestColor");
        primary.features = FontFeatures::new([("liga".parse().unwrap(), 0)]);
        primary.fallbacks = Some(FontFallbacks::from_fonts(vec!["GpuiTestFallback".into()]));
        let before = fonts.font_id(&primary).unwrap();
        fonts
            .add_fonts(vec![Cow::Borrowed(include_bytes!(
                "../../gpui/test_fonts/GpuiTestFallback-Regular.ttf"
            ))])
            .unwrap();
        primary.weight = FontWeight::BOLD;
        let after = fonts.font_id(&primary).unwrap();
        assert_ne!(before, after);
        let regular = fonts.font_id(&font("GpuiTestFallback")).unwrap();
        assert_eq!(fonts.fallback_font(after, 'y', &[]), Some(regular));
    }
}

// Some fonts may have no attributes despite `core_text` requiring them (and panicking).
// This is the same version as `core_text` has without `expect` calls.
mod lenient_font_attributes {
    use core_foundation::{
        base::{CFRetain, CFType, TCFType},
        string::{CFString, CFStringRef},
    };
    use core_text::font_descriptor::{
        CTFontDescriptor, CTFontDescriptorCopyAttribute, kCTFontFamilyNameAttribute,
    };

    pub(super) fn family_name(descriptor: &CTFontDescriptor) -> Option<String> {
        unsafe { get_string_attribute(descriptor, kCTFontFamilyNameAttribute) }
    }

    fn get_string_attribute(
        descriptor: &CTFontDescriptor,
        attribute: CFStringRef,
    ) -> Option<String> {
        unsafe {
            let value = CTFontDescriptorCopyAttribute(descriptor.as_concrete_TypeRef(), attribute);
            if value.is_null() {
                return None;
            }

            let value = CFType::wrap_under_create_rule(value);
            assert!(value.instance_of::<CFString>());
            let s = wrap_under_get_rule(value.as_CFTypeRef() as CFStringRef);
            Some(s.to_string())
        }
    }

    unsafe fn wrap_under_get_rule(reference: CFStringRef) -> CFString {
        unsafe {
            assert!(!reference.is_null(), "Attempted to create a NULL object.");
            let reference = CFRetain(reference as *const ::std::os::raw::c_void) as CFStringRef;
            TCFType::wrap_under_create_rule(reference)
        }
    }
}

#[cfg(test)]
mod optical_size_tests {
    use super::*;
    use gpui::{font, px};

    #[test]
    fn test_fallback_font_follows_the_optical_size() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font(".SystemUIFont")).unwrap();
        for text in ["שלום", "Բարեւ"] {
            let runs = [FontRun {
                font_id,
                len: text.len(),
            }];
            fonts.layout_line(text, px(12.), &runs);
            let line = fonts.layout_line(text, px(32.), &runs);

            let mut width = 0.;
            for run in &line.runs {
                let native = fonts.state.read().fonts[run.font_id.0]
                    .font
                    .native_font()
                    .clone_with_font_size(32.);
                let glyphs = run
                    .glyphs
                    .iter()
                    .map(|glyph| glyph.id.0 as u16)
                    .collect::<Vec<_>>();
                // SAFETY: `glyphs` holds `glyphs.len()` glyphs, and no advances are asked for.
                width += unsafe {
                    native.get_advances_for_glyphs(
                        0,
                        glyphs.as_ptr(),
                        std::ptr::null_mut(),
                        glyphs.len() as _,
                    )
                };
            }
            let expected = f32::from(line.width);
            assert!(
                (width as f32 - expected).abs() < 1.,
                "{text}: glyphs are {width} px wide in a {expected} px line"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CFNumber, CFString, CTFontTraits, MAX_SHAPED_RUN_TEXT, MAX_SIZED_FONTS,
        has_required_font_traits, join_clusters, kCTFontSlantTrait, kCTFontSymbolicTrait,
        kCTFontWeightTrait, kCTFontWidthTrait, may_join_another,
    };
    use crate::AppleTextSystem;
    use core_foundation::base::TCFType;
    use core_text::font::CTFontNameSpecifier;
    use gpui::{
        DevicePixels, FontFallbacks, FontRun, FontWeight, GlyphId, LineLayout, PlatformTextSystem,
        RenderGlyphParams, ShapedGlyph, font, point, px,
    };
    use std::{borrow::Cow, sync::Arc};
    use unicode_segmentation::{GraphemeCursor, UnicodeSegmentation};

    #[test]
    fn required_font_traits_must_be_present_and_numeric() {
        // SAFETY: Core Text owns these constant strings for the lifetime of the process.
        let mut pairs = unsafe {
            [
                CFString::wrap_under_get_rule(kCTFontSymbolicTrait),
                CFString::wrap_under_get_rule(kCTFontWidthTrait),
                CFString::wrap_under_get_rule(kCTFontWeightTrait),
                CFString::wrap_under_get_rule(kCTFontSlantTrait),
            ]
        }
        .map(|key| (key, CFNumber::from(0).as_CFType()));

        let valid = |pairs: &[_]| has_required_font_traits(&CTFontTraits::from_CFType_pairs(pairs));
        assert!(!valid(&pairs[..3]));
        assert!(valid(&pairs));
        pairs[3].1 = CFString::new("invalid").as_CFType();
        assert!(!valid(&pairs));
    }

    #[test]
    fn test_font_data_reopens_the_selected_face() {
        let fonts = AppleTextSystem::new();
        let mut font = font("Helvetica");
        font.weight = FontWeight::BOLD;
        let id = fonts.font_id(&font).unwrap();
        let data = fonts.font_data(id).unwrap();
        assert_eq!(data.index, 0);
        assert!(Arc::ptr_eq(&data.data, &fonts.font_data(id).unwrap().data));
        let reopened = core_text::font::new_from_buffer(data.data.as_ref().as_ref()).unwrap();
        let native = fonts.state.read().fonts[id.0].font.native_font();
        assert_eq!(
            reopened.get_string_by_name_key(CTFontNameSpecifier::PostScript),
            native.get_string_by_name_key(CTFontNameSpecifier::PostScript),
        );
    }

    #[test]
    fn fallback_skips_an_excluded_face_after_its_features_change() {
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![
                Cow::Borrowed(include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf")),
                Cow::Borrowed(include_bytes!(
                    "../../gpui/test_fonts/GpuiTestFallback-Regular.ttf"
                )),
                Cow::Borrowed(include_bytes!(
                    "../../gpui/test_fonts/GpuiTestFallback-Bold.ttf"
                )),
            ])
            .unwrap();
        let mut primary = font("GpuiTestColor");
        primary.fallbacks = Some(FontFallbacks::from_fonts(vec!["GpuiTestFallback".into()]));
        let primary = fonts.font_id(&primary).unwrap();
        let mut fallback = font("GpuiTestFallback");
        let regular = fonts.font_id(&fallback).unwrap();
        assert_eq!(fonts.fallback_font(primary, 'y', &[]), Some(regular));

        fallback.features = gpui::FontFeatures::disable_ligatures();
        assert_ne!(fonts.font_id(&fallback).unwrap(), regular);
        fallback.weight = FontWeight::BOLD;
        let bold = fonts.font_id(&fallback).unwrap();
        assert_eq!(fonts.fallback_font(primary, 'y', &[regular]), Some(bold));
    }

    #[test]
    fn test_fallback_font_skips_excluded_face_in_app_cascade() {
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![
                Cow::Borrowed(include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf")),
                Cow::Borrowed(include_bytes!(
                    "../../gpui/test_fonts/GpuiTestFallback-Regular.ttf"
                )),
                Cow::Borrowed(include_bytes!(
                    "../../gpui/test_fonts/GpuiTestFallback-Bold.ttf"
                )),
            ])
            .unwrap();
        let mut primary = font("GpuiTestColor");
        primary.fallbacks = Some(FontFallbacks::from_fonts(vec!["GpuiTestFallback".into()]));
        let primary = fonts.font_id(&primary).unwrap();
        let mut fallback = font("GpuiTestFallback");
        let regular = fonts.font_id(&fallback).unwrap();
        fallback.weight = FontWeight::BOLD;
        let bold = fonts.font_id(&fallback).unwrap();

        assert_eq!(fonts.glyph_for_char(primary, 'y'), None);
        assert_eq!(fonts.fallback_font(primary, 'y', &[]), Some(regular));
        assert_eq!(fonts.fallback_font(primary, 'y', &[regular]), Some(bold));
    }

    #[test]
    fn add_fonts_does_not_keep_faces_when_a_batch_fails() {
        let batch = || -> Vec<Cow<'static, [u8]>> {
            vec![
                Cow::Borrowed(include_bytes!(
                    "../../gpui/test_fonts/GpuiTestFallback-Regular.ttf"
                )),
                Cow::Borrowed(b"not a font"),
            ]
        };
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![Cow::Borrowed(include_bytes!(
                "../../gpui/test_fonts/GpuiTestColor.ttf"
            ))])
            .unwrap();
        let mut primary = font("GpuiTestColor");
        primary.fallbacks = Some(FontFallbacks::from_fonts(vec!["GpuiTestFallback".into()]));
        assert!(fonts.add_fonts(batch()).is_err());
        let primary = fonts.font_id(&primary).unwrap();
        let fallback_family = fonts.fallback_font(primary, 'y', &[]).map(|id| {
            fonts.state.read().fonts[id.0]
                .font
                .native_font()
                .family_name()
        });
        assert_ne!(fallback_family.as_deref(), Some("GpuiTestFallback"));

        let fonts = AppleTextSystem::new();
        assert!(fonts.add_fonts(batch()).is_err());
        assert!(fonts.state.read().added_faces.is_empty());
    }

    #[test]
    fn test_layout_line_sets_a_lone_run_at_its_exact_size() {
        use core_foundation::attributed_string::CFMutableAttributedString;
        use core_foundation::base::{CFRange, TCFType};
        use core_foundation::string::CFString;
        use core_text::line::CTLine;
        use core_text::string_attributes::kCTFontAttributeName;

        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font(".SystemUIFont")).unwrap();
        let text = "Hamburgefonstiv 0123 Wafer";
        let bom = "\u{feff}";
        let with_bom = format!("{bom}{text}");
        for size in [11., 17., 22.] {
            let exact = fonts.state.read().fonts[font_id.0]
                .font
                .native_font()
                .clone_with_font_size(size as f64);
            let mut string = CFMutableAttributedString::new();
            string.replace_str(&CFString::new(text), CFRange::init(0, 0));
            let range = CFRange::init(0, string.char_len());
            unsafe { string.set_attribute(range, kCTFontAttributeName, &exact) };
            let line = CTLine::new_with_attributed_string(string.as_concrete_TypeRef());
            let width = line.get_typographic_bounds().width as f32;

            let layout = fonts.layout_line(
                text,
                px(size),
                &[FontRun {
                    font_id,
                    len: text.len(),
                }],
            );
            assert_eq!(f32::from(layout.width), width, "{size} px");

            // A run of only a BOM draws nothing, so it must not count as the previous run.
            let layout = fonts.layout_line(
                &with_bom,
                px(size),
                &[
                    FontRun {
                        font_id,
                        len: bom.len(),
                    },
                    FontRun {
                        font_id,
                        len: text.len(),
                    },
                ],
            );
            assert_eq!(f32::from(layout.width), width, "{size} px after a BOM run");
        }
    }

    #[test]
    fn tab_paragraph_styles_stay_bounded_while_the_font_size_animates() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        for step in 0..MAX_SIZED_FONTS + 10 {
            fonts.layout_line(
                "a\tc",
                px(10. + step as f32 * 0.1),
                &[FontRun { font_id, len: 3 }],
            );
        }
        assert!(fonts.state.read().tab_paragraph_styles.len() <= MAX_SIZED_FONTS);
    }

    #[test]
    fn test_tab_paragraph_styles_are_cached_by_font_and_size() {
        let fonts = AppleTextSystem::new();
        let font_ids = [
            fonts.font_id(&font("Apple Chancery")).unwrap(),
            fonts.font_id(&font("Arial Unicode MS")).unwrap(),
        ];
        let mut entry_count = 0;
        for font_id in font_ids {
            for font_size in [px(12.), px(24.)] {
                fonts.layout_line("abc", font_size, &[FontRun { font_id, len: 3 }]);
                assert_eq!(fonts.state.read().tab_paragraph_styles.len(), entry_count);
                fonts.layout_line("a\tc", font_size, &[FontRun { font_id, len: 3 }]);
                entry_count += 1;
                let style = {
                    let state = fonts.state.read();
                    assert_eq!(state.tab_paragraph_styles.len(), entry_count);
                    state
                        .tab_paragraph_styles
                        .get(&(font_id, font_size))
                        .map(|style| style.0.as_CFTypeRef())
                };
                assert!(style.is_some());
                for text in ["def", "\t", "a\tb"] {
                    fonts.layout_line(
                        text,
                        font_size,
                        &[FontRun {
                            font_id,
                            len: text.len(),
                        }],
                    );
                    let state = fonts.state.read();
                    assert_eq!(state.tab_paragraph_styles.len(), entry_count);
                    assert_eq!(
                        state
                            .tab_paragraph_styles
                            .get(&(font_id, font_size))
                            .map(|style| style.0.as_CFTypeRef()),
                        style
                    );
                }
            }
        }
    }

    #[test]
    fn test_system_ui_font_works_as_a_fallback() {
        let fonts = AppleTextSystem::new();
        // Courier lacks these characters.
        let text = "₽→ы";
        let shape = |fallback: &str| {
            let mut primary = font("Courier");
            primary.fallbacks = Some(FontFallbacks::from_fonts(vec![fallback.into()]));
            let font_id = fonts.font_id(&primary).unwrap();
            let len = text.len();
            fonts
                .layout_line(text, px(16.), &[FontRun { font_id, len }])
                .runs
                .iter()
                .flat_map(|run| run.glyphs.iter().map(|glyph| (run.font_id, glyph.id)))
                .collect::<Vec<_>>()
        };
        assert_eq!(shape(".SystemUIFont"), shape(".AppleSystemUIFont"));
    }

    #[test]
    fn test_layout_line_shapes_repeated_runs_like_the_whole_line() {
        const TOKENS: [&str; 20] = [
            "self", ".", "(", ")", " ", "    ", "->", "=>", "!=", "::", "fi", "ffi", "AV", "To",
            "let", "0x1F", "//", "\"a b\"", "www", "-",
        ];
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![
                Cow::Borrowed(include_bytes!(
                    "../../../assets/fonts/lilex/Lilex-Regular.ttf"
                )),
                Cow::Borrowed(include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf")),
            ])
            .unwrap();
        // The last font lacks most of the characters.
        let font_ids = ["Lilex", ".SystemUIFont", "Helvetica", "GpuiTestColor"]
            .map(|family| fonts.font_id(&font(family)).unwrap());
        let mut seed = 1u32;
        let mut random = |end: usize| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 16) as usize % end
        };
        for line_index in 0..2_000 {
            let font_size = px([12., 13.5, 15.][random(3)]);
            let mut text = String::new();
            let mut runs = Vec::new();
            for _ in 0..2 + random(6) {
                let start = text.len();
                for _ in 0..random(3) {
                    text.push_str(TOKENS[random(TOKENS.len())]);
                }
                // Most lines use one font, like highlighted code.
                let font_id = font_ids[if line_index % 2 == 0 {
                    line_index / 2 % font_ids.len()
                } else {
                    random(font_ids.len())
                }];
                let len = text.len() - start;
                runs.push(FontRun { font_id, len });
            }
            let line = fonts.layout_line(&text, font_size, &runs);

            // Only ASCII runs are shaped on their own, so another letter has the whole line shaped.
            runs.push(FontRun {
                font_id: font_ids[0],
                len: "é".len(),
            });
            let whole = fonts.layout_line(&format!("{text}é"), font_size, &runs);

            let glyphs = |line: &LineLayout| {
                line.runs
                    .iter()
                    .flat_map(|run| run.glyphs.iter().map(|glyph| (run.font_id, glyph.clone())))
                    .collect::<Vec<_>>()
            };
            let mut expected = glyphs(&whole);
            let (_, end) = expected.pop().unwrap();
            let actual = glyphs(&line);
            assert_eq!(actual.len(), expected.len(), "{text:?} {runs:?}");
            for ((font_id, glyph), (expected_font_id, expected)) in actual.iter().zip(&expected) {
                assert_eq!(font_id, expected_font_id, "{text:?} {runs:?}");
                assert_eq!(glyph.id, expected.id, "{text:?} {runs:?}");
                assert_eq!(glyph.index, expected.index, "{text:?} {runs:?}");
                assert_eq!(glyph.is_emoji, expected.is_emoji, "{text:?} {runs:?}");
                let offset = glyph.position - expected.position;
                assert!(
                    offset.x.abs() < px(0.001) && offset.y.abs() < px(0.001),
                    "{text:?} {runs:?}: {glyph:?} instead of {expected:?}"
                );
            }
            assert!(
                (line.width - end.position.x).abs() < px(0.001),
                "{text:?} {runs:?}"
            );
        }
    }

    #[test]
    fn test_layout_line_reuses_sized_fonts() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        let runs = [FontRun { font_id, len: 2 }, FontRun { font_id, len: 3 }];
        fonts.layout_line("fi fl", px(16.), &runs);
        let first = fonts.sized_fonts.0.read().clone();
        fonts.layout_line("fi fl", px(16.), &runs);
        let second = fonts.sized_fonts.0.read().clone();

        // The exact size and its `next_up()` neighbour for the second run.
        assert_eq!(first.len(), 2);
        for (key, font) in &first {
            // `CTFont`'s `==` is `CFEqual`, which holds for a rebuilt copy too.
            assert_eq!(
                font.as_concrete_TypeRef(),
                second[key].as_concrete_TypeRef()
            );
        }
    }

    #[test]
    fn test_mirrored_emoji_keep_their_color() {
        let fonts = AppleTextSystem::new();
        let system_font = fonts.font_id(&font(".SystemUIFont")).unwrap();
        for text in ["🚶", "🚶‍➡️", "🏃🏽‍➡️", "🧑‍🦽‍➡️"] {
            let run = FontRun {
                len: text.len(),
                font_id: system_font,
            };
            let line = fonts.layout_line(text, px(26.), &[run]);
            if line.runs.iter().map(|run| run.glyphs.len()).sum::<usize>() != 1 {
                // Apple Color Emoji has mirrored emoji since macOS 14.4.
                continue;
            }
            let (font_id, glyph) = (line.runs[0].font_id, &line.runs[0].glyphs[0]);
            assert!(glyph.is_emoji, "{text}");
            let params = RenderGlyphParams {
                font_id,
                glyph_id: glyph.id,
                font_size: px(26.),
                subpixel_variant: point(0, 0),
                scale_factor: 2.,
                is_emoji: glyph.is_emoji,
                subpixel_rendering: false,
                dilation: 0,
            };
            let bounds = fonts.glyph_raster_bounds(&params).unwrap();
            let (_, bitmap) = fonts.rasterize_glyph(&params, bounds).unwrap();
            assert!(
                bitmap
                    .chunks_exact(4)
                    .any(|pixel| pixel[3] == 255 && pixel[0].abs_diff(pixel[2]) > 64),
                "{text}"
            );
        }
    }

    #[test]
    fn test_layout_line_bounds_its_sized_fonts() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        for step in 0..MAX_SIZED_FONTS + 10 {
            let size = px(10. + step as f32 / 64.);
            fonts.layout_line("a", size, &[FontRun { font_id, len: 1 }]);
        }
        assert!(fonts.sized_fonts.0.read().len() <= MAX_SIZED_FONTS);
    }

    #[test]
    fn test_shaped_runs_merge_across_empty_runs_and_promote_fallback() {
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![Cow::Borrowed(include_bytes!(
                "../../gpui/test_fonts/GpuiTestColor.ttf"
            ))])
            .unwrap();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        let color = fonts.font_id(&font("GpuiTestColor")).unwrap();
        let mut runs = [
            FontRun { font_id, len: 2 },
            FontRun {
                font_id: color,
                len: 0,
            },
            FontRun { font_id, len: 2 },
        ];
        for _ in 0..2 {
            let line = fonts.layout_line("abcd", px(16.), &runs);
            assert_eq!(line.runs.len(), 1);
            assert_eq!(
                line.runs[0]
                    .glyphs
                    .iter()
                    .map(|g| g.index)
                    .collect::<Vec<_>>(),
                [0, 1, 2, 3]
            );
        }
        runs[0].font_id = color;
        fonts.layout_line("abcd", px(16.), &runs);
        fonts.state.write().shaped_runs.current.text_len = MAX_SHAPED_RUN_TEXT;
        for _ in 0..2 {
            let line = fonts.layout_line("abcd", px(16.), &runs);
            assert_ne!(line.runs[0].font_id, color);
            let state = fonts.state.read();
            let current = &state.shaped_runs.current;
            assert!(current.runs[&(color, 16f32.to_bits())]["ab"].is_none());
            assert_eq!(current.text_len, 4);
        }
    }

    #[test]
    fn test_shaped_runs_are_kept_while_used_and_bounded() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        let mut kept = None;
        for step in 0..MAX_SHAPED_RUN_TEXT {
            let runs = [FontRun { font_id, len: 3 }, FontRun { font_id, len: 5 }];
            fonts.layout_line(&format!("let{step:05}"), px(16.), &runs);

            let state = fonts.state.read();
            let cache = &state.shaped_runs;
            assert!(cache.current.text_len <= MAX_SHAPED_RUN_TEXT + 8);
            assert!(cache.previous.text_len <= MAX_SHAPED_RUN_TEXT + 8);
            let run = [&cache.current, &cache.previous]
                .into_iter()
                .find_map(|generation| {
                    generation
                        .runs
                        .get(&(font_id, 16f32.to_bits()))?
                        .get("let")?
                        .as_ref()
                })
                .unwrap();
            let glyphs = run.glyphs.as_ptr();
            assert_eq!(*kept.get_or_insert(glyphs), glyphs);
        }
    }

    #[test]
    fn test_rasterization_caches_fonts_not_sized_by_layout() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        // Like a fallback face, this font has no layout entry at the requested size.
        let params = RenderGlyphParams {
            font_id,
            glyph_id: fonts.glyph_for_char(font_id, 'o').unwrap(),
            font_size: px(30.),
            scale_factor: 2.,
            subpixel_variant: Default::default(),
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        };
        let key = (font_id, f32::from(params.font_size).to_bits());
        let bounds = fonts.glyph_raster_bounds(&params).unwrap();
        let measured = fonts.sized_fonts.0.read()[&key].clone();
        fonts.rasterize_glyph(&params, bounds).unwrap();
        assert_eq!(
            measured.as_concrete_TypeRef(),
            fonts.sized_fonts.0.read()[&key].as_concrete_TypeRef()
        );

        // Cached bounds may outlive the sized font.
        fonts.sized_fonts.0.write().clear();
        fonts.rasterize_glyph(&params, bounds).unwrap();
        assert!(fonts.sized_fonts.0.read().contains_key(&key));
    }

    #[test]
    fn test_glyph_context_reuse() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        let mut params = RenderGlyphParams {
            font_id,
            glyph_id: fonts.glyph_for_char(font_id, 'j').unwrap(),
            font_size: px(16.),
            scale_factor: 1.,
            subpixel_variant: point(2, 0),
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        };
        let rasterize =
            |p: &RenderGlyphParams| fonts.rasterize_glyph(p, fonts.raster_bounds(p)).unwrap();
        let first = rasterize(&params);
        let original = params.clone();
        params.glyph_id = fonts.glyph_for_char(font_id, 'W').unwrap();
        params.scale_factor = 3.;
        params.dilation = 3;
        rasterize(&params);
        assert_eq!(rasterize(&original), first);
    }

    #[test]
    fn test_unsmoothed_glyphs_are_thinner() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font(".SystemUIFont")).unwrap();
        let ink = |dilation| {
            let params = RenderGlyphParams {
                font_id,
                glyph_id: fonts.glyph_for_char(font_id, 'o').unwrap(),
                font_size: px(13.),
                subpixel_variant: point(0, 0),
                scale_factor: 2.,
                is_emoji: false,
                subpixel_rendering: false,
                dilation,
            };
            let bounds = fonts.glyph_raster_bounds(&params).unwrap();
            let (_, bitmap) = fonts.rasterize_glyph(&params, bounds).unwrap();
            bitmap.iter().map(|&a| a as u32).sum::<u32>()
        };
        assert!(ink(gpui::UNSMOOTHED_GLYPH) > 0);
        assert!(ink(gpui::UNSMOOTHED_GLYPH) <= ink(0));
        assert!(ink(gpui::UNSMOOTHED_GLYPH) < ink(4));
    }

    #[test]
    fn test_emoji_sit_where_a_line_of_text_puts_them() {
        let fonts = AppleTextSystem::new();
        let text = "😀";
        let system_font = fonts.font_id(&font(".SystemUIFont")).unwrap();
        let run = FontRun {
            len: text.len(),
            font_id: system_font,
        };
        let line = fonts.layout_line(text, px(26.), &[run]);
        let (font_id, glyph) = (line.runs[0].font_id, &line.runs[0].glyphs[0]);
        assert!(glyph.is_emoji);
        let glyph_id = glyph.id;
        for font_size in [12., 13., 15., 18., 22., 26., 30., 32.] {
            let params = RenderGlyphParams {
                font_id,
                glyph_id,
                font_size: px(font_size),
                subpixel_variant: point(0, 0),
                scale_factor: 2.,
                is_emoji: true,
                subpixel_rendering: false,
                dilation: 0,
            };
            let bounds = fonts.glyph_raster_bounds(&params).unwrap();
            let (size, bitmap) = fonts.rasterize_glyph(&params, bounds).unwrap();
            let rows = |bitmap: &[u8], width: usize| {
                bitmap
                    .chunks_exact(width * 4)
                    .rposition(|row| row.chunks_exact(4).any(|pixel| pixel[3] > 0))
                    .unwrap() as i32
            };
            let last = rows(&bitmap, size.width.0 as usize) + bounds.origin.y.0;

            const SIDE: usize = 128;
            const BASELINE: i32 = 32;
            let mut context = crate::text_system::glyph_context(None, SIDE, SIDE, true);
            context.scale(2., 2.);
            let native = fonts.state.read().fonts[font_id.0]
                .font
                .native_font()
                .clone_with_font_size(font_size as f64);
            native.draw_glyphs(
                &[glyph_id.0 as _],
                &[core_graphics::geometry::CGPoint::new(
                    8.,
                    BASELINE as f64 / 2.,
                )],
                context.clone(),
            );
            let line = rows(context.data(), SIDE) - (SIDE as i32 - BASELINE);
            assert_eq!(last, line, "{font_size}");
        }
    }

    #[test]
    fn test_round_glyphs_fit_their_raster_bounds() {
        let fonts = AppleTextSystem::new();
        const MARGIN: usize = 16;
        for (weight, ch) in [(FontWeight::NORMAL, 'o'), (FontWeight::BOLD, '0')] {
            let mut system_font = font(".SystemUIFont");
            system_font.weight = weight;
            let font_id = fonts.font_id(&system_font).unwrap();
            let glyph_id = fonts.glyph_for_char(font_id, ch).unwrap();
            for (font_size, scale_factor) in
                [(16., 1.), (30., 2.), (48., 2.), (128., 2.), (96., 3.)]
            {
                let label = format!("{ch:?} at {font_size} px, {scale_factor}x, weight {weight:?}");
                let params = RenderGlyphParams {
                    font_id,
                    glyph_id,
                    font_size: px(font_size),
                    subpixel_variant: point(0, 0),
                    scale_factor,
                    is_emoji: false,
                    subpixel_rendering: false,
                    dilation: 0,
                };
                let bounds = fonts.glyph_raster_bounds(&params).unwrap();
                let (bitmap_size, bitmap) = fonts.rasterize_glyph(&params, bounds).unwrap();
                // Render with room on every side to expose ink clipped by the normal bounds.
                let wide = bounds.dilate(DevicePixels(MARGIN as i32));
                let (wide_size, wide_bitmap) = fonts.rasterize_glyph(&params, wide).unwrap();
                assert!(wide_bitmap.iter().any(|&a| a != 0), "{label}: blank glyph");

                let width = bitmap_size.width.0 as usize;
                let wide_width = wide_size.width.0 as usize;
                let mut padded = vec![0; wide_bitmap.len()];
                for (y, row) in bitmap.chunks_exact(width).enumerate() {
                    let start = (y + MARGIN) * wide_width + MARGIN;
                    padded[start..start + width].copy_from_slice(row);
                }
                assert!(padded == wide_bitmap, "{label}: clipped or shifted glyph");
            }
        }
    }

    #[test]
    fn test_named_weights_select_their_faces() {
        let fonts = AppleTextSystem::new();
        for (family, weight, face) in [
            (".SystemUIFont", FontWeight::NORMAL, "Regular"),
            (".SystemUIFont", FontWeight::MEDIUM, "Medium"),
            (".SystemUIFont", FontWeight::SEMIBOLD, "Semibold"),
            (".SystemUIFont", FontWeight::BOLD, "Bold"),
            (".SystemUIFont", FontWeight::EXTRA_BOLD, "Heavy"),
            (".SystemUIFont", FontWeight::BLACK, "Black"),
            ("Helvetica Neue", FontWeight::MEDIUM, "Medium"),
            ("Avenir Next", FontWeight::MEDIUM, "Medium"),
        ] {
            let mut font = font(family);
            font.weight = weight;
            let id = fonts.font_id(&font).unwrap();
            let name = fonts.state.read().fonts[id.0].font.postscript_name();
            let name = name.unwrap();
            assert!(name.ends_with(&format!("-{face}")), "{weight:?}: {name}");
        }
    }

    #[test]
    fn test_text_with_a_font_size_of_zero_takes_no_space() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        for lengths in [&[5][..], &[2, 3]] {
            let runs: Vec<_> = lengths
                .iter()
                .map(|&len| FontRun { font_id, len })
                .collect();
            let layout = fonts.layout_line("a\tbcd", px(0.), &runs);
            assert_eq!((layout.width, layout.len), (px(0.), 5));
            assert!(layout.runs.is_empty());
        }
    }

    #[test]
    fn test_color_layers_fit_their_raster_bounds() {
        let color: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf");
        let color_v1: &[u8] = include_bytes!("../../gpui/test_fonts/GpuiTestColorV1.ttf");
        for (family, data) in [("GpuiTestColor", color), ("GpuiTestColorV1", color_v1)] {
            let fonts = AppleTextSystem::new();
            fonts.add_fonts(vec![Cow::Borrowed(data)]).unwrap();
            let font_id = fonts.font_id(&font(family)).unwrap();
            let params = RenderGlyphParams {
                font_id,
                glyph_id: fonts.glyph_for_char(font_id, 'A').unwrap(),
                font_size: px(48.),
                subpixel_variant: point(0, 0),
                scale_factor: 2.,
                is_emoji: true,
                subpixel_rendering: false,
                dilation: 0,
            };
            let ink = |bounds| {
                let (_, pixels) = fonts.rasterize_glyph(&params, bounds).unwrap();
                pixels.chunks_exact(4).filter(|pixel| pixel[3] > 0).count()
            };
            let bounds = fonts.glyph_raster_bounds(&params).unwrap();
            let all = ink(bounds.dilate(DevicePixels(200)));
            assert_eq!(ink(bounds), all, "{family}: clipped glyph");
        }
    }

    #[test]
    fn characters_that_stand_alone_have_letter_boundaries_on_both_sides() {
        for character in ('\0'..=char::MAX).filter(|&character| !may_join_another(character)) {
            let text = format!("a{character}a");
            for index in [1, 1 + character.len_utf8()] {
                let mut cursor = GraphemeCursor::new(index, text.len(), true);
                assert_eq!(
                    cursor.is_boundary(&text, 0),
                    Ok(true),
                    "{character:?} at {index}"
                );
            }
        }
    }

    #[test]
    fn carets_around_arabic_words_stand_at_their_edges() {
        let system = AppleTextSystem::new();
        let font_id = system.font_id(&font(".SystemUIFont")).unwrap();
        // The system font draws the dots of في with glyphs of their own, and لإ with one glyph.
        for word in ["في", "ل\u{652}إ\u{650}س", "الْإِسْلَامُ"] {
            let len = word.len();
            let layout = system.layout_line(word, px(16.), &[FontRun { len, font_id }]);
            let caret = |index| {
                let bounds = layout.caret_bounds_for_index(index, px(20.));
                bounds.unwrap().origin.x
            };
            assert_eq!((caret(0), caret(len)), (layout.width, px(0.)), "{word}");
        }
    }

    #[test]
    fn letters_that_trade_places_join_and_others_stay_apart() {
        // Returns the place of each glyph in the run before, and its cluster.
        let clusters = |text: &str, indices: &[usize], is_right_to_left| {
            let mut glyphs = indices
                .iter()
                .enumerate()
                .map(|(ix, &index)| ShapedGlyph {
                    id: GlyphId(ix as u32),
                    position: point(px(ix as f32), px(0.)),
                    index,
                    is_emoji: false,
                })
                .collect::<Vec<_>>();
            let letter_starts = text.grapheme_indices(true).map(|(ix, _)| ix);
            join_clusters(
                text,
                &letter_starts.collect::<Vec<_>>(),
                &mut glyphs,
                is_right_to_left,
            );
            glyphs
                .iter()
                .map(|glyph| (glyph.id.0, glyph.index))
                .collect::<Vec<_>>()
        };
        // The first letter of ರ್ಮ is drawn after the second, and they are two graphemes.
        assert_eq!(
            clusters("ಅರ್ಮಅ", &[0, 9, 3, 12], false),
            [(0, 0), (1, 3), (2, 3), (3, 12)]
        );
        // The last of three letters is drawn before the others, so all of them join.
        assert_eq!(
            clusters("abcde", &[0, 3, 1, 2, 4], false),
            [(0, 0), (1, 1), (2, 1), (3, 1), (4, 4)]
        );
        // A run of its own for the last letter and its mark.
        assert_eq!(clusters("कमि", &[6, 3], false), [(0, 3), (1, 3)]);
        // Only the letter tells the left edge of its cluster, so it comes before its marks.
        assert_eq!(
            clusters("ש\u{5b8}\u{5c1}ל", &[6, 2, 4, 0], true),
            [(0, 6), (3, 0), (1, 0), (2, 0)]
        );
        // Some fonts draw the dots of a letter with a glyph of their own.
        assert_eq!(clusters("ن", &[0, 0], true), [(1, 0), (0, 0)]);
        assert_eq!(
            clusters("زن\u{650}", &[4, 2, 2, 0, 0], true),
            [(2, 2), (1, 2), (0, 2), (4, 0), (3, 0)]
        );
        // The system font draws lam and alef with one glyph, which gets the index of the lam. The
        // mark on the alef belongs to it too.
        assert_eq!(
            clusters("ل\u{652}إ\u{650}س", &[8, 6, 2, 0], true),
            [(0, 8), (3, 0), (2, 0), (1, 0)]
        );
        // One glyph for three letters, with marks on the second and third.
        assert_eq!(
            clusters("لل\u{651}ه\u{650}", &[8, 4, 0], true),
            [(2, 0), (1, 0), (0, 0)]
        );
        // Core Text gives no glyph of र्टी the index of the र, but it is a letter of its own.
        assert_eq!(
            clusters("पार्टी", &[0, 3, 12, 15], false),
            [(0, 0), (1, 0), (2, 6), (3, 6)]
        );
        // The vowel sign of the third letter is drawn before the ligature with the second.
        assert_eq!(
            clusters("ಸ್ತ್ರೀ", &[0, 3, 9, 15], false),
            [(0, 0), (1, 0), (2, 0), (3, 0)]
        );
        // The letter of the mark is in another run.
        assert_eq!(clusters("a\u{301}b", &[1, 3], false), [(0, 1), (1, 3)]);
        assert_eq!(clusters("", &[], false), []);
    }
}
