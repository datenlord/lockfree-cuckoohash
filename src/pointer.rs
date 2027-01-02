use clippy_utilities::{Cast, OverflowArithmetic};
use crossbeam_epoch::Guard;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Bit mask for the 2-bit slot state tag stored in the lowest bits of `SharedPtr`.
const LOWER_U2_MASK: usize = 3;
/// Bit mask for the 56 lower bits (raw pointer + 2-bit state tag) of `SharedPtr`.
const HIGHER_U8_DATA_MASK: usize = (1_usize << 56) - 1;
/// Bit mask for the 54-bit 4-byte-aligned raw pointer stored in `SharedPtr`.
const RAW_PTR_MASK: usize = HIGHER_U8_DATA_MASK & !LOWER_U2_MASK;

/// `AtomicPtr` is a pointer which can only be manipulated by
/// atomic operations.
#[derive(Debug)]
pub struct AtomicPtr<T: ?Sized> {
    /// `data` is the value of the atomic pointer.
    data: AtomicUsize,
    /// used for type inference.
    _marker: PhantomData<*mut T>,
}

unsafe impl<T: ?Sized + Send + Sync> Send for AtomicPtr<T> {}
unsafe impl<T: ?Sized + Send + Sync> Sync for AtomicPtr<T> {}

impl<T> AtomicPtr<T> {
    /// `from_usize` creates an `AtomicPtr` from `usize`.
    const fn from_usize(data: usize) -> Self {
        Self {
            data: AtomicUsize::new(data),
            _marker: PhantomData,
        }
    }

    /// `new` creates the `value` on heap and returns its `AtomicPtr`.
    #[allow(clippy::as_conversions)]
    pub fn new(value: T) -> Self {
        let b = Box::new(value);
        let raw_ptr = Box::into_raw(b);
        Self::from_usize(raw_ptr as usize)
    }

    /// `null` returns a `AtomicPtr` with a null pointer.
    pub const fn null() -> Self {
        Self::from_usize(0)
    }

    /// `load` atomically loads the pointer.
    #[inline]
    pub fn load<'g>(&self, ord: Ordering, _: &'g Guard) -> SharedPtr<'g, T> {
        SharedPtr::from_usize(self.data.load(ord))
    }

    /// `compare_and_set` wraps the `compare_exchange` method of `AtomicUsize`.
    #[inline]
    pub fn compare_and_set<'g>(
        &self,
        current_ptr: SharedPtr<'_, T>,
        new_ptr: SharedPtr<'_, T>,
        ord: Ordering,
        _: &'g Guard,
    ) -> Result<SharedPtr<'g, T>, (SharedPtr<'g, T>, SharedPtr<'g, T>)> {
        let new = new_ptr.as_usize();
        // TODO: different ordering.
        self.data
            .compare_exchange(current_ptr.as_usize(), new, ord, ord)
            .map(|_| SharedPtr::from_usize(current_ptr.as_usize()))
            .map_err(|current| (SharedPtr::from_usize(current), SharedPtr::from_usize(new)))
    }
}

/// `SharedPtr` is a pointer which can be shared by multi-threads.
/// `SharedPtr` can only be used with 64bit-wide pointer, and the
/// pointer address must be 4-byte aligned.
pub struct SharedPtr<'g, T: 'g> {
    /// `data` is the value of the pointers.
    /// It will be spilt into three parts:
    /// [higher_u8, raw_pointer, lower_u2]
    ///    8 bits     54 bits     2 bits
    data: usize,
    /// used for type inference.
    _marker: PhantomData<(&'g (), *const T)>,
}

impl<T> Clone for SharedPtr<'_, T> {
    fn clone(&self) -> Self {
        Self {
            data: self.data,
            _marker: PhantomData,
        }
    }
}

impl<T> Copy for SharedPtr<'_, T> {}

impl<T> SharedPtr<'_, T> {
    /// `from_usize` creates a `SharedPtr` from a `usize`.
    pub const fn from_usize(data: usize) -> Self {
        SharedPtr {
            data,
            _marker: PhantomData,
        }
    }

    /// `from_box` creates a `SharedPtr` from a `Box`.
    pub fn from_box(b: Box<T>) -> Self {
        Self::from_raw(Box::into_raw(b))
    }

    /// `from_raw` creates a `SharedPtr` from a raw pointer.
    #[allow(clippy::as_conversions)]
    pub fn from_raw(raw: *const T) -> Self {
        Self::from_usize(raw as usize)
    }

    /// `null` returns a null `SharedPtr`.
    pub const fn null() -> Self {
        Self::from_usize(0)
    }

    /// `into_box` converts the pointer into a Box<T>.
    #[must_use]
    pub unsafe fn into_box(self) -> Box<T> {
        Box::from_raw(self.as_mut_raw())
    }

    /// `as_usize` converts the pointer to `usize`.
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.data
    }

    /// `higher_u8` extracts the higher 8 bits.
    #[inline]
    pub fn higher_u8(self) -> u8 {
        self.data.overflow_shr(56).cast::<u8>()
    }

    /// `lower_u2` extracts the lower 2 bits.
    #[inline]
    pub fn lower_u2(self) -> u8 {
        (self.data & LOWER_U2_MASK).cast::<u8>()
    }

    /// `decompose` decomposes the pointer into three parts:
    /// 1. the higher 8 bits
    /// 2. the raw pointer
    /// 3. the lower 2 bits
    #[inline]
    #[allow(clippy::as_conversions)]
    pub fn decompose(self) -> (u8, *const T, u8) {
        let data = self.data;
        (
            data.overflow_shr(56).cast::<u8>(),
            (data & RAW_PTR_MASK) as *const T,
            (data & LOWER_U2_MASK).cast::<u8>(),
        )
    }

    /// `as_raw` extracts the raw pointer.
    #[inline]
    #[allow(clippy::as_conversions)]
    pub fn as_raw(self) -> *const T {
        (self.data & RAW_PTR_MASK) as *const T
    }

    /// `as_mut_raw` extracts the mutable raw pointer.
    #[inline]
    #[allow(clippy::as_conversions)]
    pub fn as_mut_raw(self) -> *mut T {
        let const_raw = self.as_raw();
        const_raw as *mut T
    }

    /// `with_lower_u2` resets the lower 2 bits of the pointer.
    #[inline]
    pub fn with_lower_u2(self, lower_u8: u8) -> Self {
        // Convert a u8 to usize is always safe.
        Self::from_usize((self.data & !LOWER_U2_MASK) | lower_u8.cast::<usize>())
    }

    /// `with_higher_u8` resets the higher 8 bits of pointer.
    #[inline]
    pub fn with_higher_u8(self, higher_u8: u8) -> Self {
        let data = self.data;
        // Convert a u8 to usize is always safe.
        Self::from_usize(
            (data & HIGHER_U8_DATA_MASK) | ((higher_u8.cast::<usize>()).overflowing_shl(56).0),
        )
    }
}

#[cfg(test)]
#[allow(clippy::all, clippy::restriction)]
mod tests {
    use super::SharedPtr;

    #[test]
    fn test_shared_ptr_bitfields() {
        let aligned_addrs: [usize; 5] = [
            0,
            4,
            0x0000_1234_5678_9abc,
            (1_usize << 55) | 8,
            ((1_usize << 56) - 1) & !3_usize,
        ];
        for &addr in &aligned_addrs {
            for &hi in &[0_u8, 1, 0x7f, 0xab, 0xff] {
                for &lo in &[0_u8, 1, 2] {
                    let ptr = SharedPtr::<u64>::from_usize(addr)
                        .with_higher_u8(hi)
                        .with_lower_u2(lo);
                    assert_eq!(ptr.higher_u8(), hi);
                    assert_eq!(ptr.lower_u2(), lo);
                    assert_eq!(ptr.as_raw() as usize, addr);
                    let (d_hi, d_raw, d_lo) = ptr.decompose();
                    assert_eq!((d_hi, d_raw as usize, d_lo), (hi, addr, lo));
                }
            }
        }
    }
}
