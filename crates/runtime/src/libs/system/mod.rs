//! `ps3recomp/libs/system`: system callbacks and settings, message dialogs, the title and
//! its data, saves, the clock and the user.
//!
//! Only what A Crack in Time and the next Ratchet & Clank games import; docs/ARCHITECTURE.md,
//! "Removed libraries", lists the rest.

pub mod format;
pub mod game;
pub mod msg_dialog;
pub mod param;
pub mod psf;
pub mod rtc;
pub mod savedata;
pub mod sys_prx;
pub mod sysmodule;
pub mod sysutil;
pub mod user_info;
pub mod web_browser;

use {
    game::content::{
        cellGameBootCheck, cellGameContentErrorDialog, cellGameContentPermit,
        cellGameCreateGameData, cellGameDataCheck, cellGameGetParamInt, cellGameGetParamString,
        cellGameSetParamString,
    },
    game::{cellGameDataCheckCreate, cellGameDataCheckCreate2, cellHddGameCheck},
    msg_dialog::progress::{
        cellMsgDialogClose, cellMsgDialogProgressBarInc, cellMsgDialogProgressBarSetMsg,
    },
    msg_dialog::{cellMsgDialogAbort, cellMsgDialogOpen2},
    param::cellSysutilGetSystemParamInt,
    rtc::calendar::{
        cellRtcConvertLocalTimeToUtc, cellRtcGetCurrentClockLocalTime, cellRtcGetDaysInMonth,
        cellRtcGetTick, cellRtcSetTick,
    },
    rtc::{cellRtcConvertUtcToLocalTime, cellRtcGetCurrentTick},
    savedata::{cellSaveDataDelete2, cellSaveDataListLoad2, cellSaveDataListSave2},
    sys_prx::modules::{
        sys_prx_load_module, sys_prx_load_module_on_memcontainer, sys_prx_register_library,
    },
    sys_prx::{
        _sys_memcmp, _sys_memcpy, _sys_memset, _sys_strcat, _sys_strcpy, _sys_strlen, _sys_strncmp,
        _sys_strncpy, _sys_trap_process, sys_game_process_exitspawn, sys_process_exit,
        sys_process_get_paramsfo, sys_prx_exitspawn_with_level, sys_prx_get_module_id_by_name,
    },
    sysmodule::{
        cellSysmoduleFinalize, cellSysmoduleInitialize, cellSysmoduleLoadModule,
        cellSysmoduleLoadModuleEx, cellSysmoduleUnloadModule, cellSysmoduleUnloadModuleEx,
    },
    sysutil::{
        cellDiscGameGetBootDiscInfo, cellSysCacheClear, cellSysCacheMount,
        cellSysutilCheckCallback, cellSysutilRegisterCallback, cellSysutilUnregisterCallback,
    },
    user_info::cellUserInfoGetStat,
    user_info::select::{
        cellUserInfoEnableOverlay, cellUserInfoGetList, cellUserInfoSelectUser_SetList,
    },
    web_browser::{
        cellWebBrowserConfig2, cellWebBrowserConfigSetFunction2, cellWebBrowserCreate2,
        cellWebBrowserDestroy2, cellWebBrowserEstimate2, cellWebBrowserInitialize,
        cellWebBrowserShutdown,
    },
};

/// The firmware names this directory serves.
pub static EXPORTS: &[crate::hle::Export] = crate::hle_exports![
    _sys_memcmp,
    _sys_memcpy,
    _sys_memset,
    _sys_strcat,
    _sys_strcpy,
    _sys_strlen,
    _sys_strncmp,
    _sys_strncpy,
    _sys_trap_process,
    sys_game_process_exitspawn,
    sys_process_exit,
    sys_process_get_paramsfo,
    sys_prx_exitspawn_with_level,
    sys_prx_get_module_id_by_name,
    sys_prx_load_module,
    sys_prx_load_module_on_memcontainer,
    sys_prx_register_library,
    cellDiscGameGetBootDiscInfo,
    cellGameBootCheck,
    cellGameContentErrorDialog,
    cellGameContentPermit,
    cellGameCreateGameData,
    cellGameDataCheck,
    cellGameDataCheckCreate,
    cellGameDataCheckCreate2,
    cellGameGetParamInt,
    cellGameGetParamString,
    cellGameSetParamString,
    cellHddGameCheck,
    cellMsgDialogAbort,
    cellMsgDialogClose,
    cellMsgDialogOpen2,
    cellMsgDialogProgressBarInc,
    cellMsgDialogProgressBarSetMsg,
    cellRtcConvertLocalTimeToUtc,
    cellRtcGetCurrentClockLocalTime,
    cellRtcGetDaysInMonth,
    cellRtcGetTick,
    cellRtcSetTick,
    cellRtcGetCurrentTick,
    cellRtcConvertUtcToLocalTime,
    cellSaveDataDelete2,
    cellSaveDataListLoad2,
    cellSaveDataListSave2,
    cellSysCacheClear,
    cellSysCacheMount,
    cellSysmoduleFinalize,
    cellSysmoduleInitialize,
    cellSysmoduleLoadModule,
    cellSysmoduleLoadModuleEx,
    cellSysmoduleUnloadModule,
    cellSysmoduleUnloadModuleEx,
    cellSysutilCheckCallback,
    cellSysutilGetSystemParamInt,
    cellSysutilRegisterCallback,
    cellSysutilUnregisterCallback,
    cellUserInfoEnableOverlay,
    cellUserInfoGetList,
    cellUserInfoGetStat,
    cellUserInfoSelectUser_SetList,
    cellWebBrowserConfig2,
    cellWebBrowserConfigSetFunction2,
    cellWebBrowserCreate2,
    cellWebBrowserDestroy2,
    cellWebBrowserEstimate2,
    cellWebBrowserInitialize,
    cellWebBrowserShutdown,
];
