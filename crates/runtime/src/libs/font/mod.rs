//! `ps3recomp/libs/font`.
//!
//! cellFont over a TrueType rasterizer, and the FreeType-flavoured cellFontFT and cellFreeType
//! interfaces, which answer without one.
//!
//! cellL10n, the C's character-set converter, isn't here: its functions had invented
//! signatures and names outside the `cell`/`sce`/`sys` prefixes the NID generator registers, so
//! no title ever reached them, and their imports answer as unregistered ones always did.

pub mod cell_font;
pub mod face;
pub mod font_ft;
pub mod freetype;

#[allow(
    clippy::wildcard_imports,
    reason = "the export table names every handler"
)]
use {cell_font::*, font_ft::*, freetype::*};

/// The firmware names this directory serves.
pub static EXPORTS: &[crate::hle::Export] = crate::hle_exports![
    cellFontInit,
    cellFontInitializeWithRevision,
    cellFontEnd,
    cellFontOpenFontFile,
    cellFontOpenFontMemory,
    cellFontOpenFontset,
    cellFontCloseFont,
    cellFontSetFontOpenMode,
    cellFontCreateRenderer,
    cellFontDestroyRenderer,
    cellFontBindRenderer,
    cellFontUnbindRenderer,
    cellFontSetScalePixel,
    cellFontSetupRenderScalePixel,
    cellFontSetEffectWeight,
    cellFontSetEffectSlant,
    cellFontGetHorizontalLayout,
    cellFontGetRenderCharGlyphMetrics,
    cellFontGetRenderCharGlyphMetricsVertical,
    cellFontRenderCharGlyphImage,
    cellFontFTInit,
    cellFontFTEnd,
    cellFontFTOpenFontFile,
    cellFontFTOpenFontMemory,
    cellFontFTCloseFont,
    cellFontFTSetFontSize,
    cellFontFTGetFontMetrics,
    cellFontFTGetGlyphMetrics,
    cellFontFTRenderGlyph,
    cellFontFTGetCharGlyphCode,
    cellFontFTGetKerning,
    cellFreeTypeInit,
    cellFreeTypeEnd,
    cellFreeTypeGetVersion,
    cellFreeTypeGetLibrary,
];
