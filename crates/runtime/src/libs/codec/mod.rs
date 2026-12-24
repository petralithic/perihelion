//! cellAtrac and the still-image decoders (`ps3recomp/libs/codec` before the port).

pub mod atrac;
pub mod image;

#[allow(
    clippy::wildcard_imports,
    reason = "the export table names every handler"
)]
use {atrac::*, image::*};

/// The firmware names this directory serves.
pub static EXPORTS: &[crate::hle::Export] = crate::hle_exports![
    cellAtracSetDataAndGetMemSize,
    cellAtracCreateDecoder,
    cellAtracCreateDecoderExt,
    cellAtracDeleteDecoder,
    cellAtracDecode,
    cellAtracGetRemainFrame,
    cellAtracGetChannel,
    cellAtracGetMaxSample,
    cellAtracGetNextSample,
    cellAtracGetSoundInfo,
    cellAtracGetNextDecodePosition,
    cellAtracGetBitrate,
    cellAtracGetLoopInfo,
    cellAtracSetLoopNum,
    cellAtracResetPlayPosition,
    cellPngDecCreate,
    cellPngDecDestroy,
    cellPngDecOpen,
    cellPngDecReadHeader,
    cellPngDecSetParameter,
    cellPngDecDecodeData,
    cellPngDecClose,
    cellJpgDecCreate,
    cellJpgDecDestroy,
    cellJpgDecOpen,
    cellJpgDecReadHeader,
    cellJpgDecSetParameter,
    cellJpgDecDecodeData,
    cellJpgDecClose,
    cellGifDecCreate,
    cellGifDecDestroy,
    cellGifDecOpen,
    cellGifDecReadHeader,
    cellGifDecSetParameter,
    cellGifDecDecodeData,
    cellGifDecClose,
];
