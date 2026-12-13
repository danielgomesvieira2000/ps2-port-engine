//! Shared configuration and function metadata structs.

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub gp: u64,
    pub image_start: u32,
    pub image_end: u32,
    pub scratch: u32,
    pub scratch_size: u32,
    pub stack_top: u32,
    pub stack_size: u32,
    pub return_sentinel: u32,
}

pub const MAX_FRAME_SIZE: u32 = 0x4000;

impl Layout {
    #[inline] pub fn stack_low(&self) -> u32 { self.stack_top - self.stack_size }
    #[inline] pub fn callee_stack_top(&self) -> u32 { self.stack_top - MAX_FRAME_SIZE }
}

#[derive(Clone, Debug)]
pub struct FuncInfo {
    pub addr: u32,
    pub end: u32,
    pub size: u32,
    pub has_return: bool,
    pub callers_count: usize,
    pub chunks: Vec<(u32, u32)>,
}
