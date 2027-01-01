//! What the GPU tripped on when the device is lost (a page fault and its address, a timeout, the vendor's own codes),
//! where the driver has `VK_EXT_device_fault`. Without it a lost device says nothing more.

use ash::{ext::device_fault, vk};
use std::ffi::c_char;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};

/// Records of a kind that are asked for at most.
const MOST: usize = 64;

static CALLS: Mutex<Option<device_fault::Device>> = Mutex::new(None);

/// `calls` of the device in use, or none: it goes.
pub fn set(calls: Option<device_fault::Device>) {
    *CALLS.lock().unwrap_or_else(PoisonError::into_inner) = calls;
}

/// A driver's string, which may lack its end.
fn text(s: &[c_char]) -> String {
    let bytes = s.iter().map(|c| u8::from_ne_bytes(c.to_ne_bytes()));
    let bytes: Vec<u8> = bytes.take_while(|b| *b != 0).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// `vk::DeviceFaultAddressTypeEXT`.
const fn kind(n: i32) -> &'static str {
    match n {
        0 => "none",
        1 => "read (invalid)",
        2 => "write (invalid)",
        3 => "execute (invalid)",
        4 => "instruction pointer unknown",
        5 => "instruction pointer invalid",
        6 => "instruction pointer fault",
        _ => "?",
    }
}

/// A call failed with `e`: for a lost device, once, what the driver knows.
pub fn report(e: vk::Result) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if e != vk::Result::ERROR_DEVICE_LOST || SAID.swap(true, Relaxed) {
        return;
    }
    eprintln!("[RSX vulkan] DEVICE LOST -- the GPU stopped this process's work (driver reset)");
    let calls = CALLS.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(calls) = calls.as_ref() else {
        eprintln!("[RSX vulkan] device fault: no VK_EXT_device_fault, no details");
        return;
    };
    let get = calls.fp().get_device_fault_info_ext;
    let mut counts = vk::DeviceFaultCountsEXT::default();
    // SAFETY: the device is there, lost or not; only the counts are asked for.
    let r = unsafe { get(calls.device(), &raw mut counts, std::ptr::null_mut()) };
    if r != vk::Result::SUCCESS && counts.address_info_count == 0 && counts.vendor_info_count == 0 {
        eprintln!("[RSX vulkan] device fault: no report");
        return;
    }
    let mut addresses = [vk::DeviceFaultAddressInfoEXT::default(); MOST];
    let mut vendors = [vk::DeviceFaultVendorInfoEXT::default(); MOST];
    counts.address_info_count = counts.address_info_count.min(MOST as u32);
    counts.vendor_info_count = counts.vendor_info_count.min(MOST as u32);
    counts.vendor_binary_size = 0;
    let mut info = vk::DeviceFaultInfoEXT::default();
    if counts.address_info_count != 0 {
        info.p_address_infos = addresses.as_mut_ptr();
    }
    if counts.vendor_info_count != 0 {
        info.p_vendor_infos = vendors.as_mut_ptr();
    }
    // SAFETY: there is room for as many as the counts say.
    let r = unsafe { get(calls.device(), &raw mut counts, &raw mut info) };
    // Refused, none of it means anything.
    if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
        eprintln!("[RSX vulkan] device fault: query failed ({r})");
        return;
    }
    let addresses = &addresses[..(counts.address_info_count as usize).min(MOST)];
    let vendors = &vendors[..(counts.vendor_info_count as usize).min(MOST)];
    eprintln!(
        "[RSX vulkan] device fault ({r}): \"{}\", {} address(es), {} vendor record(s)",
        text(&info.description),
        addresses.len(),
        vendors.len()
    );
    for a in addresses {
        eprintln!(
            "[RSX vulkan] device fault: {} at {:#X} (+/- {:#X})",
            kind(a.address_type.as_raw()),
            a.reported_address,
            a.address_precision
        );
    }
    for v in vendors {
        eprintln!(
            "[RSX vulkan] device fault: vendor \"{}\" code {:#X} data {:#X}",
            text(&v.description),
            v.vendor_fault_code,
            v.vendor_fault_data
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_string_ends_where_it_ends() {
        let s = |t: &[u8]| t.iter().map(|b| *b as c_char).collect::<Vec<_>>();
        assert_eq!(text(&s(b"page fault\0junk")), "page fault");
        assert_eq!(text(&s(b"no end")), "no end");
        assert_eq!(text(&[]), "");
    }
}
