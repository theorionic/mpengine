//! Read-only file mappings and page-aligned buffers (for O_DIRECT reads).

use anyhow::{bail, Context, Result};
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;

pub struct Mmap {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        Self::map(&f)
    }

    pub fn map(f: &File) -> Result<Self> {
        let len = f.metadata()?.len() as usize;
        if len == 0 {
            return Ok(Mmap { ptr: std::ptr::NonNull::dangling().as_ptr(), len: 0 });
        }
        let ptr = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, f.as_raw_fd(), 0) };
        if ptr == libc::MAP_FAILED {
            bail!("mmap: {}", std::io::Error::last_os_error());
        }
        Ok(Mmap { ptr: ptr as *mut u8, len })
    }

    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn advise(&self, advice: libc::c_int) {
        if self.len > 0 {
            unsafe { libc::madvise(self.ptr as *mut libc::c_void, self.len, advice) };
        }
    }

    /// madvise on the pages covering [off, off + len).
    pub fn advise_range(&self, off: usize, len: usize, advice: libc::c_int) {
        let page = page_size();
        let start = off / page * page;
        let end = (off + len).min(self.len);
        if end > start {
            unsafe { libc::madvise(self.ptr.add(start) as *mut libc::c_void, end - start, advice) };
        }
    }

    /// Read every page now (one sequential pass), so later accesses don't fault.
    pub fn populate(&self) {
        self.advise(libc::MADV_WILLNEED);
        let page = page_size();
        let mut x = 0u8;
        for off in (0..self.len).step_by(page) {
            x ^= unsafe { std::ptr::read_volatile(self.ptr.add(off)) };
        }
        std::hint::black_box(x);
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe { libc::munmap(self.ptr as *mut libc::c_void, self.len) };
        }
    }
}

pub fn page_size() -> usize {
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

/// A zeroed heap buffer with the given alignment (a power of two).
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    align: usize,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new(len: usize, align: usize) -> Self {
        if len == 0 {
            return AlignedBuf { ptr: align as *mut u8, len: 0, align };
        }
        let layout = std::alloc::Layout::from_size_align(len, align).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "out of memory ({len} bytes)");
        AlignedBuf { ptr, len, align }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe { std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.len, self.align).unwrap()) };
        }
    }
}
