//! Wake-up object that a front end can wait on next to its own events.

#[cfg(unix)]
pub use unix::Signal;
#[cfg(windows)]
pub use windows::Signal;

#[cfg(unix)]
mod unix {
    use std::{
        io::{Read, Write},
        os::{fd::AsRawFd, unix::net::UnixStream},
    };

    pub struct Signal(Option<(UnixStream, UnixStream)>);

    impl Signal {
        pub fn new() -> Self {
            let pair = UnixStream::pair().and_then(|(a, b)| {
                a.set_nonblocking(true)?;
                b.set_nonblocking(true)?;
                Ok((a, b))
            });
            Self(pair.ok())
        }

        /// Descriptor that polls readable while the signal is set, or -1.
        pub fn handle(&self) -> isize {
            self.0.as_ref().map_or(-1, |p| p.0.as_raw_fd() as isize)
        }

        pub fn set(&self) {
            // A full buffer already wakes the reader.
            let _ = self.0.as_ref().map(|p| (&p.1).write(&[1]));
        }

        pub fn clear(&self) {
            let mut b = [0; 64];
            while self.0.as_ref().is_some_and(|p| (&p.0).read(&mut b).is_ok_and(|n| n == b.len())) {}
        }
    }
}

#[cfg(windows)]
mod windows {
    use std::{ffi::c_void, ptr};

    unsafe extern "system" {
        fn CreateEventW(security: *mut c_void, manual: i32, initial: i32, name: *const u16) -> *mut c_void;
        fn SetEvent(event: *mut c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    pub struct Signal(*mut c_void);

    // SAFETY: event handles may be used from any thread.
    unsafe impl Send for Signal {}
    unsafe impl Sync for Signal {}

    impl Signal {
        pub fn new() -> Self {
            // SAFETY: null arguments ask for defaults; the event resets on wait.
            Self(unsafe { CreateEventW(ptr::null_mut(), 0, 0, ptr::null()) })
        }

        /// Event handle, or -1.
        pub fn handle(&self) -> isize {
            if self.0.is_null() { -1 } else { self.0 as isize }
        }

        pub fn set(&self) {
            // SAFETY: the handle lives as long as `self`.
            unsafe { SetEvent(self.0) };
        }

        pub fn clear(&self) {}
    }

    impl Drop for Signal {
        fn drop(&mut self) {
            // SAFETY: closed once, by its owner.
            unsafe { CloseHandle(self.0) };
        }
    }
}

impl Default for Signal {
    fn default() -> Self {
        Self::new()
    }
}
