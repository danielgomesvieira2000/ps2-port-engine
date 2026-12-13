//! Native runner for cppcheck's compiled shared library, bypassing Python ctypes callbacks.

use std::cell::Cell;
use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};

use crate::collect::VerifiedFunc;
use crate::emu::{Machine, M32};
use crate::testmem::ProfilePool;
use crate::testplan::{self, VERIFY_BUDGET};

type ReadFn = extern "C" fn(u32, u32, u32) -> u64;
type WriteFn = extern "C" fn(u32, u64, u32);
type CallFn = extern "C" fn(u32, *const u64, u32, u32) -> u64;
type SetMemoryFn = extern "C" fn(ReadFn, WriteFn, CallFn);
type B3CallFn = extern "C" fn(u32, *const u64, *mut i32) -> c_int;

struct CallbackCtx {
    machine: *mut Machine,
    error: Option<String>,
    budget: i64,
}

thread_local! {
    static CTX: Cell<*mut CallbackCtx> = const { Cell::new(std::ptr::null_mut()) };
}

extern "C" fn on_read(addr: u32, size: u32, is_signed: u32) -> u64 {
    let ctx_ptr = CTX.with(|c| c.get());
    if ctx_ptr.is_null() { return 0; }
    unsafe {
        let ctx = &mut *ctx_ptr;
        if ctx.error.is_some() { return 0; }
        let m = &mut *ctx.machine;
        match m.memory.read_int(addr, size as usize, is_signed != 0) {
            Ok(v) => v as u64,
            Err(e) => {
                ctx.error = Some(e.message());
                0
            }
        }
    }
}

extern "C" fn on_write(addr: u32, value: u64, size: u32) {
    let ctx_ptr = CTX.with(|c| c.get());
    if ctx_ptr.is_null() { return; }
    unsafe {
        let ctx = &mut *ctx_ptr;
        if ctx.error.is_some() { return; }
        let m = &mut *ctx.machine;
        let mask = if size >= 8 { u64::MAX } else { (1u64 << (8 * size)) - 1 };
        if let Err(e) = m.memory.write_int(addr, value & mask, size as usize) {
            ctx.error = Some(e.message());
        }
    }
}

extern "C" fn on_call(addr: u32, args_ptr: *const u64, stack_top: u32, float_result: u32) -> u64 {
    let ctx_ptr = CTX.with(|c| c.get());
    if ctx_ptr.is_null() { return 0; }
    unsafe {
        let ctx = &mut *ctx_ptr;
        if ctx.error.is_some() { return 0; }
        let m = &mut *ctx.machine;
        let args = std::slice::from_raw_parts(args_ptr, 17);
        match m.call(addr, args, ctx.budget, Some(stack_top)) {
            Ok(_) => {
                if float_result != 0 {
                    m.fpr[0] & M32
                } else {
                    m.get(2)
                }
            }
            Err(e) => {
                ctx.error = Some(e.message());
                0
            }
        }
    }
}

#[cfg(unix)]
mod dynlib {
    use super::*;
    const RTLD_NOW: c_int = 2;
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub struct Library(*mut c_void);
    impl Library {
        pub fn open(path: &str) -> Result<Self, String> {
            let cpath = CString::new(path).map_err(|e| e.to_string())?;
            let h = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW) };
            if h.is_null() {
                Err(format!("dlopen failed for {}", path))
            } else {
                Ok(Library(h))
            }
        }
        pub fn symbol(&self, name: &str) -> Result<*mut c_void, String> {
            let cname = CString::new(name).map_err(|e| e.to_string())?;
            let s = unsafe { dlsym(self.0, cname.as_ptr()) };
            if s.is_null() {
                Err(format!("symbol not found: {}", name))
            } else {
                Ok(s)
            }
        }
    }
    impl Drop for Library {
        fn drop(&mut self) {
            unsafe { dlclose(self.0); }
        }
    }
}

#[cfg(windows)]
mod dynlib {
    use super::*;
    unsafe extern "system" {
        fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
        fn FreeLibrary(hLibModule: *mut c_void) -> c_int;
    }

    pub struct Library(*mut c_void);
    impl Library {
        pub fn open(path: &str) -> Result<Self, String> {
            let cpath = CString::new(path).map_err(|e| e.to_string())?;
            let h = unsafe { LoadLibraryA(cpath.as_ptr()) };
            if h.is_null() {
                Err(format!("LoadLibraryA failed for {}", path))
            } else {
                Ok(Library(h))
            }
        }
        pub fn symbol(&self, name: &str) -> Result<*mut c_void, String> {
            let cname = CString::new(name).map_err(|e| e.to_string())?;
            let s = unsafe { GetProcAddress(self.0, cname.as_ptr()) };
            if s.is_null() {
                Err(format!("symbol not found: {}", name))
            } else {
                Ok(s)
            }
        }
    }
    impl Drop for Library {
        fn drop(&mut self) {
            unsafe { FreeLibrary(self.0); }
        }
    }
}

pub struct CompiledCheckResult {
    pub kept: Vec<u32>,
    pub disagreed: Vec<u32>,
    pub untestable: Vec<u32>,
}

/// Run every emitted function in `dll_path` against its recorded Expectation.
pub fn run_compiled_check(
    dll_path: &str,
    verified: &[VerifiedFunc],
    emitted_addrs: &[u32],
    machine: &mut Machine,
    pool: &ProfilePool,
) -> Result<CompiledCheckResult, String> {
    let lib = dynlib::Library::open(dll_path)?;
    let set_mem: SetMemoryFn = unsafe { std::mem::transmute(lib.symbol("b3_set_memory")?) };
    let b3_call: B3CallFn = unsafe { std::mem::transmute(lib.symbol("b3_call")?) };
    set_mem(on_read, on_write, on_call);

    let emitted_set: std::collections::HashSet<u32> = emitted_addrs.iter().copied().collect();
    let scratch = machine.layout.scratch;

    let mut kept = Vec::new();
    let mut disagreed = Vec::new();
    let mut untestable = Vec::new();

    for vf in verified {
        let addr = vf.func.addr;
        if !emitted_set.contains(&addr) {
            continue;
        }
        let exp = &vf.expectation;
        let float_result = vf.derivation.returns_float;
        let mut status = 0u8; // 0 = ok, 1 = mismatch, 2 = failed

        for case in 0..exp.arg_sets.len() {
            let Some((expected, expected_effects)) = exp.record[case] else {
                continue;
            };
            machine.memory.end_journal();
            let _ = machine.memory.write(scratch, pool.get(exp.profile, addr as u64 + case as u64));
            machine.memory.begin_journal();

            let mut values = exp.arg_sets[case];
            if exp.arg_len < 17 {
                values[16] = 0;
            }
            let mut result_i32: i32 = 0;
            let mut ctx = CallbackCtx {
                machine: machine as *mut Machine,
                error: None,
                budget: VERIFY_BUDGET,
            };
            CTX.with(|c| c.set(&mut ctx as *mut CallbackCtx));
            let kind = b3_call(addr, values.as_ptr(), &mut result_i32 as *mut i32);
            CTX.with(|c| c.set(std::ptr::null_mut()));

            let call_err = ctx.error.take();
            if call_err.is_some() || kind == 0 {
                machine.memory.rollback();
                machine.memory.end_journal();
                status = 2;
                break;
            }
            let replayed = testplan::effects_digest(&machine.memory);
            machine.memory.rollback();
            machine.memory.end_journal();

            let actual: Option<i64> = if kind == 2 { None } else { Some(result_i32 as i64) };
            if let Some(act) = actual {
                if float_result {
                    if expected != ((act as u64) & M32) as i64 {
                        status = 1;
                        break;
                    }
                } else if expected != act {
                    status = 1;
                    break;
                }
            }
            if replayed != expected_effects {
                status = 1;
                break;
            }
        }

        match status {
            0 => kept.push(addr),
            1 => disagreed.push(addr),
            _ => untestable.push(addr),
        }
    }

    Ok(CompiledCheckResult { kept, disagreed, untestable })
}
