//! Features in the `pNext` chain a device is made with.
//!
//! A structure may be in it once, and Vulkan's collections of a
//! version's features can't be beside the structures they are made of: so one that is there gets the field.

use ash::vk::{self, StructureType as Kind};
use std::ffi::c_void;

/// The structure of `kind` in `chain`.
///
/// # Safety
/// A chain of live structures, and `T` is the type of that kind.
pub unsafe fn find<'a, T>(chain: *mut c_void, kind: Kind) -> Option<&'a mut T> {
    let mut at = chain.cast::<vk::BaseOutStructure>();
    // SAFETY: the caller's contract; all of them begin so.
    unsafe {
        while let Some(s) = at.as_mut() {
            if s.s_type == kind {
                return Some(&mut *at.cast());
            }
            at = s.p_next.cast();
        }
    }
    None
}

/// Puts `it`, which stays, second in the chain.
///
/// # Safety
/// A chain of live structures with at least one, and `T` begins as they all do.
pub unsafe fn add<T>(chain: *mut c_void, it: &'static mut T) {
    let (first, it) = (
        chain.cast::<vk::BaseOutStructure>(),
        (&raw mut *it).cast::<vk::BaseOutStructure>(),
    );
    // SAFETY: the caller's contract.
    unsafe {
        (*it).p_next = (*first).p_next;
        (*first).p_next = it;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_there_is_found_and_what_is_added_keeps_the_rest() {
        let mut last = vk::PhysicalDeviceVulkan12Features::default();
        let mut first = vk::PhysicalDeviceFeatures2::default().push_next(&mut last);
        let chain = (&raw mut first).cast::<c_void>();
        let new = Box::leak(Box::new(
            vk::PhysicalDeviceSubgroupSizeControlFeatures::default(),
        ));
        // SAFETY: the chain above.
        unsafe {
            let sizes = Kind::PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
            assert!(find::<vk::PhysicalDeviceSubgroupSizeControlFeatures>(chain, sizes).is_none());
            add(chain, new);
            find::<vk::PhysicalDeviceSubgroupSizeControlFeatures>(chain, sizes)
                .unwrap()
                .subgroup_size_control = 1;
            let v12 = Kind::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
            find::<vk::PhysicalDeviceVulkan12Features>(chain, v12)
                .unwrap()
                .shader_float16 = 1;
        }
        assert_eq!(last.shader_float16, 1);
    }
}
