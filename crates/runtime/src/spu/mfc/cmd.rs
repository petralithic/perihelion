//! MFC command words, decoded once into what the engine does with them.

/// `MFC_SDCRZ_CMD`: storage-control range zero, no local store operand.
pub const SDCRZ: u32 = 0x89;
/// `MFC_BARRIER_CMD`, `MFC_EIEIO_CMD`, `MFC_SYNC_CMD`.
pub const BARRIER: u32 = 0xC0;
pub const EIEIO: u32 = 0xC8;
pub const SYNC: u32 = 0xCC;
/// The list variants' bit.
pub const LIST: u32 = 0x04;

/// What a command does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Guest memory into local store: any command with bit 0x40 (GET, GETB, GETF and lists).
    Get,
    /// Local store out to guest memory: bit 0x20 without 0x40 (PUT, PUTB, PUTF, PUTR, SNDSIG
    /// and lists).
    Put,
    /// Zero a range of guest memory (the low halfword is 0x89; the high one carries the
    /// replacement and transfer class).
    Sdcrz,
    /// Barrier, eieio, sync: ordering, which transfers that finish as issued already give.
    Order,
    /// Nothing this engine moves.
    Other,
}

/// A decoded MFC command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Command {
    /// The word written to `MFC_Cmd`.
    pub raw: u32,
    pub kind: Kind,
    /// A list command: `MFC_EAL` holds the list's local store address.
    pub list: bool,
}

impl Command {
    /// Decodes `raw` as the C engine did: storage control by the low halfword, the ordering
    /// commands by the exact word, then the GET and PUT bits.
    #[must_use]
    pub const fn decode(raw: u32) -> Self {
        let kind = if raw & 0xFFFF == SDCRZ {
            Kind::Sdcrz
        } else if matches!(raw, BARRIER | EIEIO | SYNC) {
            Kind::Order
        } else if raw & 0x40 != 0 {
            Kind::Get
        } else if raw & 0x20 != 0 {
            Kind::Put
        } else {
            Kind::Other
        };
        let list = matches!(kind, Kind::Get | Kind::Put) && raw & LIST != 0;
        Self { raw, kind, list }
    }

    /// The command each element of a list runs as.
    #[must_use]
    pub const fn element(self) -> Self {
        Self {
            raw: self.raw & !LIST,
            list: false,
            ..self
        }
    }

    /// "GET" or "PUT", for reports.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self.kind {
            Kind::Get => "GET",
            Kind::Put => "PUT",
            Kind::Sdcrz => "SDCRZ",
            Kind::Order => "SYNC",
            Kind::Other => "CMD",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_as_the_c_engine_did() {
        let k = |raw| Command::decode(raw).kind;
        for raw in [0x40, 0x41, 0x42, 0x44, 0x45, 0x46] {
            assert_eq!(k(raw), Kind::Get, "{raw:#x}");
        }
        for raw in [0x20, 0x21, 0x22, 0x24, 0x25, 0x26, 0x30, 0xA0] {
            assert_eq!(k(raw), Kind::Put, "{raw:#x}");
        }
        assert_eq!(k(0x89), Kind::Sdcrz);
        assert_eq!(k(0x0102_0089), Kind::Sdcrz);
        for raw in [0xC0, 0xC8, 0xCC] {
            assert_eq!(k(raw), Kind::Order);
        }
        assert_eq!(k(0x0100_00C0), Kind::Get, "only the exact word orders");
        assert_eq!(k(0x00), Kind::Other);
        assert!(Command::decode(0x44).list && Command::decode(0x26).list);
        assert!(!Command::decode(0x40).list && !Command::decode(0x8C).list);
        assert_eq!(Command::decode(0x45).element(), Command::decode(0x41));
    }
}
