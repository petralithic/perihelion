//! Calls of the online libraries that only a signed-in console gets anywhere with: Into the
//! Nexus imports them, and none can be of use here. Each answers an error, so that the title
//! takes its offline path, leaves its outputs alone, and is logged the first time.
//!
//! - What needs PSN (matching, signaling, rankings, title storage, messages, the terms of
//!   service) answers sceNp's OFFLINE, as [`super::np`] does.
//! - What names a context or request answers "no such id": none was ever handed out.
//! - A certificate's fields are only there inside an SSL callback, which never comes.
//! - Starting and stopping sceNp2 works, as it does on a console that isn't signed in: a title
//!   does it before it looks at the sign-in state.
//!
//! The codes are the ones this runtime already uses for sceNp and cellSsl, except [`NO_ID`],
//! from this repository's earlier C sceNp header.

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{CELL_OK, err};
use crate::lv2::cell::first;
use std::sync::atomic::AtomicU32;

const OFFLINE: i32 = err(0x8002_AA0C);
const NO_ID: i32 = err(0x8002_AA06);
/// `SCE_NP_*_DATA_NOT_FOUND` as [`super::np_basic`] has it: the list is empty.
const EMPTY: i32 = err(0x8002_AA08);
const NO_CERTIFICATE: i32 = err(0x8072_0103);

macro_rules! answers {
    ($($answer:ident: $($name:ident),* $(,)?;)*) => {
        $($(
            pub fn $name() -> i32 {
                static CALLS: AtomicU32 = AtomicU32::new(0);
                if first(&CALLS, 1) {
                    println!(concat!("[network] ", stringify!($name), ": 0x{:08X} ({})"), $answer, stringify!($answer));
                }
                $answer
            }
        )*)*

        /// The firmware names here.
        pub static EXPORTS: &[crate::hle::Export] = crate::hle_exports![$($($name),*),*];

        #[cfg(test)]
        const ANSWERS: &[(&str, fn() -> i32, i32)] = &[$($((stringify!($name), $name, $answer)),*),*];
    };
}

answers! {
    CELL_OK:
        sceNp2Init, sceNp2Term;
    OFFLINE:
        sceNpManagerSubSignin, sceNpManagerSubSignout,
        sceNpBasicSendMessageGui, sceNpBasicAddFriend, sceNpBasicAddPlayersHistory,
        sceNpBasicRecvMessageAttachmentLoad,
        sceNpSignalingCreateCtx,
        sceNpScoreCreateTitleCtx, sceNpScoreCreateTransactionCtx,
        sceNpScoreGetRankingByRangeAsync, sceNpScoreGetRankingByNpIdAsync,
        sceNpScoreRecordScoreAsync,
        sceNpLookupTitleSmallStorageAsync,
        sceNpTusCreateTitleCtx, sceNpTusCreateTransactionCtx,
        sceNpTusGetDataAsync, sceNpTusSetDataAsync,
        sceNpMatching2CreateContext, sceNpMatching2ContextStartAsync,
        sceNpMatching2GetServerIdListLocal, sceNpMatching2GetServerInfo,
        sceNpMatching2GetWorldInfoList, sceNpMatching2CreateJoinRoom, sceNpMatching2JoinRoom,
        sceNpMatching2LeaveRoom, sceNpMatching2KickoutRoomMember, sceNpMatching2SearchRoom,
        sceNpMatching2SetRoomDataExternal, sceNpMatching2GetRoomDataExternalList,
        sceNpMatching2SetRoomDataInternal, sceNpMatching2SetRoomMemberDataInternal,
        sceNpMatching2GetUserInfoList,
        sceNpEulaCheckEulaStatus, sceNpEulaShowCurrentEula;
    NO_ID:
        sceNpSignalingDestroyCtx, sceNpSignalingActivateConnection,
        sceNpSignalingDeactivateConnection, sceNpSignalingTerminateConnection,
        sceNpSignalingGetConnectionStatus, sceNpSignalingGetConnectionInfo,
        sceNpScoreDestroyTitleCtx, sceNpScoreDestroyTransactionCtx, sceNpScorePollAsync,
        sceNpScoreAbortTransaction,
        sceNpTusDestroyTitleCtx, sceNpTusDestroyTransactionCtx, sceNpTusAbortTransaction,
        sceNpMatching2DestroyContext, sceNpMatching2ContextStop,
        sceNpMatching2RegisterContextCallback, sceNpMatching2RegisterRoomEventCallback,
        sceNpMatching2RegisterRoomMessageCallback, sceNpMatching2SetDefaultRequestOptParam,
        sceNpMatching2GetEventData, sceNpMatching2ClearEventData,
        sceNpEulaAbort;
    EMPTY:
        sceNpBasicGetBlockListEntry;
    NO_CERTIFICATE:
        cellSslCertGetNameEntryInfo, cellSslCertGetNameEntryCount,
        cellSslCertGetRsaPublicKeyExponent, cellSslCertGetRsaPublicKeyModulus,
        cellSslCertGetSubjectName, cellSslCertGetIssuerName;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Titles test for a negative result.
    #[test]
    fn everything_but_starting_and_stopping_fails() {
        for &(name, call, answer) in ANSWERS {
            assert_eq!(call(), answer, "{name}");
            let ok = matches!(name, "sceNp2Init" | "sceNp2Term");
            assert_eq!(answer < 0, !ok, "{name}");
        }
        assert_eq!(ANSWERS.len(), EXPORTS.len());
    }

    /// The names' hashes against the import table's, for one call of each library.
    #[test]
    fn the_names_are_the_ones_imported() {
        for (name, nid) in NIDS {
            assert_eq!(crate::hle::nid(name.as_bytes()), *nid, "{name}");
            assert!(ANSWERS.iter().any(|a| a.0 == *name), "{name}");
        }
    }

    const NIDS: &[(&str, u32)] = &[
        ("sceNp2Init", 0x4125_1F74),
        ("sceNpMatching2CreateContext", 0x9CBC_E3F2),
        ("sceNpManagerSubSignin", 0x4423_81F7),
        ("sceNpSignalingCreateCtx", 0x6356_082E),
        ("sceNpScorePollAsync", 0xA7A0_90E5),
        ("sceNpTusSetDataAsync", 0xE847_341F),
        ("sceNpEulaCheckEulaStatus", 0x59D1_629A),
        ("sceNpLookupTitleSmallStorageAsync", 0x860B_1756),
        ("cellSslCertGetIssuerName", 0xAE6E_B491),
    ];
}
