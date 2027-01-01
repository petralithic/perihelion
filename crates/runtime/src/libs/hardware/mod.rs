//! Cameras, motion controllers and USB devices a title drives itself, on a console with none
//! plugged in. A title that only looks for one is told there is none and goes on without it.
//!
//! Names, arguments and structures are those of PSL1GHT's headers, the open PS3 SDK. The C these
//! replace (`ps3recomp/libs/hardware`, last at `8f43b402`) had made up most of its error codes.

pub mod camera;
pub mod gem;
pub mod usbd;

#[allow(
    clippy::wildcard_imports,
    reason = "the export table names every handler"
)]
use {camera::*, gem::*, usbd::*};

/// The firmware names this directory serves.
pub static EXPORTS: &[crate::hle::Export] = crate::hle_exports![
    cellCameraInit,
    cellCameraEnd,
    cellCameraOpen,
    cellCameraOpenEx,
    cellCameraClose,
    cellCameraStart,
    cellCameraStop,
    cellCameraReset,
    cellCameraRead,
    cellCameraReadEx,
    cellCameraReadComplete,
    cellCameraIsAttached,
    cellCameraIsAvailable,
    cellCameraIsOpen,
    cellCameraIsStarted,
    cellCameraGetType,
    cellCameraGetDeviceGUID,
    cellCameraGetBufferSize,
    cellCameraGetBufferInfoEx,
    cellCameraGetAttribute,
    cellCameraSetAttribute,
    cellCameraPrepExtensionUnit,
    cellCameraCtrlExtensionUnit,
    cellCameraGetExtensionUnit,
    cellCameraSetExtensionUnit,
    cellCameraSetNotifyEventQueue,
    cellCameraSetNotifyEventQueue2,
    cellCameraRemoveNotifyEventQueue,
    cellCameraRemoveNotifyEventQueue2,
    cellGemInit,
    cellGemEnd,
    cellGemGetInfo,
    cellGemGetMemorySize,
    cellGemGetState,
    cellGemGetInertialState,
    cellGemGetImageState,
    cellGemGetStatusFlags,
    cellGemClearStatusFlags,
    cellGemGetTrackerHue,
    cellGemGetRGB,
    cellGemForceRGB,
    cellGemGetRumble,
    cellGemSetRumble,
    cellGemCalibrate,
    cellGemInvalidateCalibration,
    cellGemReset,
    cellGemSetYaw,
    cellGemFilterState,
    cellGemEnableMagnetometer,
    cellGemEnableCameraPitchAngleCorrection,
    cellGemWriteExternalPort,
    cellGemGetAccelerometerPositionInDevice,
    cellGemGetEnvironmentLightingColor,
    cellGemGetCameraState,
    cellGemGetHuePixels,
    cellGemGetAllTrackableHues,
    cellGemTrackHues,
    cellGemIsTrackableHue,
    cellGemHSVtoRGB,
    cellGemPrepareCamera,
    cellGemPrepareVideoConvert,
    cellGemUpdateStart,
    cellGemUpdateFinish,
    cellGemConvertVideoStart,
    cellGemConvertVideoFinish,
    cellUsbdInit,
    cellUsbdEnd,
    cellUsbdRegisterLdd,
    cellUsbdUnregisterLdd,
    cellUsbdRegisterExtraLdd,
    cellUsbdRegisterExtraLdd2,
    cellUsbdUnregisterExtraLdd,
    cellUsbdOpenPipe,
    cellUsbdClosePipe,
    cellUsbdControlTransfer,
    cellUsbdBulkTransfer,
    cellUsbdInterruptTransfer,
    cellUsbdIsochronousTransfer,
    cellUsbdHSIsochronousTransfer,
    cellUsbdScanStaticDescriptor,
    cellUsbdGetPrivateData,
    cellUsbdSetPrivateData,
    cellUsbdGetDeviceLocation,
    cellUsbdGetDeviceSpeed,
    cellUsbdAllocateMemory,
    cellUsbdFreeMemory,
];

#[cfg(test)]
mod tests {
    /// The import numbers of PSL1GHT's libcamera and libgem, which a title asks for. A name spelled
    /// wrong here would be one no title finds.
    const CAMERA: [u32; 28] = [
        0x02F5_CED0,
        0x0E63_C444,
        0x21FC_151F,
        0x2DEA_3E9B,
        0x379C_5DD6,
        0x3845_D39B,
        0x4467_3F07,
        0x456D_C4AA,
        0x532B_8AAA,
        0x58BC_5870,
        0x5AD4_6570,
        0x5D25_F866,
        0x5EEB_F24E,
        0x602E_2052,
        0x61DF_BE83,
        0x7DAC_520C,
        0x7E06_3BBC,
        0x81F8_3DB9,
        0x8CA5_3DDE,
        0x8CD5_6EEE,
        0x9B98_D258,
        0xA7FD_2F5B,
        0xB064_7E5A,
        0xB602_E328,
        0xBF47_C5DD,
        0xE28B_206B,
        0xEB6F_95FB,
        0xFA16_0F24,
    ];
    const GEM: [u32; 36] = [
        0x02EB_41BB,
        0x0ECD_2261,
        0x13EA_7C64,
        0x18EA_899A,
        0x1A13_D010,
        0x1A25_18A2,
        0x1B30_CC22,
        0x1F63_28D8,
        0x2D2C_2764,
        0x2E0A_170D,
        0x41AE_9C31,
        0x4219_DE31,
        0x4960_9306,
        0x6441_D38D,
        0x6A5B_7048,
        0x6DB6_B007,
        0x6DCE_048C,
        0x6FC4_C791,
        0x77E0_8704,
        0x8BEF_AC67,
        0x928A_C5F8,
        0x92CC_4B34,
        0x9B97_14A4,
        0x9E1D_FF96,
        0xA03E_F587,
        0xAFA9_9EAD,
        0xB8EF_56A6,
        0xC078_96F9,
        0xC762_2586,
        0xCE6D_7791,
        0xD37B_127A,
        0xDE54_E2FC,
        0xE1F8_5A80,
        0xE3E4_F0D6,
        0xFB58_87F9,
        0xFEE3_3481,
    ];

    #[test]
    fn every_name_is_one_the_firmware_has() {
        let mut named = 0;
        for e in super::EXPORTS {
            let name = e.name.to_bytes();
            // The older form of OpenEx, which the SDK's list leaves out.
            if name == b"cellCameraOpen" {
                continue;
            }
            let known: &[u32] = if name.starts_with(b"cellCamera") {
                &CAMERA
            } else if name.starts_with(b"cellGem") {
                &GEM
            } else {
                continue;
            };
            assert!(known.contains(&crate::hle::nid(name)), "{:?}", e.name);
            named += 1;
        }
        assert_eq!(named, CAMERA.len() + GEM.len(), "and none is missing");
    }
}
