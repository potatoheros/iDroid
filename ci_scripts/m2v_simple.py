"""Patch block.rs, coherence.rs, device.rs, pass_barriers.rs, cache/mod.rs."""

from pathlib import Path
from patch_io import patch_file, replace_once


def _patch_block(text: str) -> str:
    old = """    /// For a `MemoryClass::Shared` pool block on an Android device where
    /// [`Device::exports_shared_dmabuf`](crate::Device::exports_shared_dmabuf) is true: the
    /// underlying allocation's exported `dma-buf` fd and this block's byte offset within it.
    #[cfg(unix)]
    pub fn dmabuf(&self) -> Option<(Arc<std::os::fd::OwnedFd>, u64)> {"""
    new = """    /// Whether this block requires explicit `Coherence` cache maintenance
    /// (`vkFlushMappedMemoryRanges` / `vkInvalidateMappedMemoryRanges`) when reached through a raw
    /// GPU address without an explicit binding: true for non-coherent host-pointer imports
    /// (`Own::Import { vk_mapped: true }`) and for pooled `MemoryClass::Shared` blocks whose
    /// memory is not host-coherent (including non-coherent `/dev/dma_heap/system` imports, while
    /// coherent exported `DMA_BUF` pool blocks return false). Consumers that expose its GPU
    /// address without binding it must declare the block (e.g. via `declare_read_block` or
    /// `use_heap`) on commits that may reach it.
    pub fn needs_coherence(&self) -> bool {
        let Ok((core, block)) = self.held() else {
            return false;
        };
        let Some(coherence) = core.coherence.as_ref() else {
            return false;
        };
        crate::coherence::Range::of_block(&block.memory, 0, block.memory.len, coherence.atom)
            .is_some()
    }

    /// For a `MemoryClass::Shared` pool block on an Android device where
    /// [`Device::exports_shared_dmabuf`](crate::Device::exports_shared_dmabuf) is true: the
    /// underlying allocation's exported or (on aarch64 Android) `/dev/dma_heap/system` imported
    /// `dma-buf` fd and this block's byte offset within it.
    #[cfg(unix)]
    pub fn dmabuf(&self) -> Option<(Arc<std::os::fd::OwnedFd>, u64)> {"""
    return replace_once(text, old, new, "block.rs")


def _patch_coherence(text: str) -> str:
    text = replace_once(
        text,
        "fn block_needs_coherence(own: Option<crate::memory::Own>, exported_dmabuf: bool) -> bool {\n"
        "    match own {\n"
        "        None => !exported_dmabuf,",
        "fn block_needs_coherence(own: Option<crate::memory::Own>, coherent_dmabuf: bool) -> bool {\n"
        "    match own {\n"
        "        None => !coherent_dmabuf,",
        "coherence.rs:block_needs_coherence",
    )
    text = replace_once(
        text,
        "/// memory of the non-exported pool or a non-coherent host-pointer import mapped for coherence,\n"
        "    /// which the runtime maps whole; `None` for a Private block, a coherent exported DMA-BUF pool\n"
        "    /// block (`shared_dmabuf_memory_type` is always `HOST_COHERENT`), a coherent import, an export,\n"
        "    /// or no bytes.\n"
        "    pub(crate) fn of_block(memory: &Memory, offset: u64, len: u64, atom: u64) -> Option<Range> {\n"
        "        let needs_coherence = block_needs_coherence(memory.own, memory.is_exported_dmabuf());",
        "/// memory of the non-coherent pool (including non-coherent aarch64 Android `/dev/dma_heap/system`\n"
        "    /// imports, which require `declare_read_block` or `use_heap` when reached solely by GPU address)\n"
        "    /// or a non-coherent host-pointer import mapped for coherence, which the runtime maps whole;\n"
        "    /// `None` for a Private block, a coherent exported DMA-BUF pool block, a coherent import,\n"
        "    /// an export, or no bytes.\n"
        "    pub(crate) fn of_block(memory: &Memory, offset: u64, len: u64, atom: u64) -> Option<Range> {\n"
        "        let needs_coherence = block_needs_coherence(memory.own, memory.is_coherent_dmabuf());",
        "coherence.rs:of_block",
    )
    text = replace_once(
        text,
        "        assert!(block_needs_coherence(None, false));\n"
        "        assert!(!block_needs_coherence(None, true));",
        "        // Non-coherent pool block or non-coherent dma-heap import.\n"
        "        assert!(block_needs_coherence(None, false));\n"
        "        // Coherent exported DMA-BUF pool block skips coherence.\n"
        "        assert!(!block_needs_coherence(None, true));",
        "coherence.rs:tests",
    )
    return text


def apply_simple(m2v_root: Path) -> None:
    rt = m2v_root / "crates/metal2vulkan-runtime/src"
    patch_file(rt / "block.rs", _patch_block)
    patch_file(rt / "coherence.rs", _patch_coherence)
    patch_file(rt / "device.rs", _patch_device)
    patch_file(rt / "import.rs", _patch_import_identity)
    patch_file(rt / "tests/pass_barriers.rs", _patch_pass_barriers)
    patch_file(m2v_root / "crates/metal2vulkan/src/cache/mod.rs", _patch_runtime_version)


def _patch_import_identity(text: str) -> str:
    return replace_once(
        text,
        "fn identity(fd: std::os::fd::RawFd) -> Option<(libc::dev_t, libc::ino_t)> {",
        "pub(crate) fn identity(fd: std::os::fd::RawFd) -> Option<(libc::dev_t, libc::ino_t)> {",
        "import.rs:pub_crate_identity",
    )


def _patch_device(text: str) -> str:
    text = _patch_device_objects(text)
    old_doc = """    /// Whether `MemoryClass::Shared` pool allocations can export a coherent, CPU-mappable `DMA_BUF` fd
    /// (available on Android drivers that pass the startup export + `mmap` coherence probe).
    pub fn exports_shared_dmabuf(&self) -> bool {
        self.shared.core.exports.shared_dmabuf()
    }

    /// Opts this device into exporting `MemoryClass::Shared` pool allocations as `DMA_BUF` fds
    /// when the device supports it, returning whether Shared `DMA_BUF` export is now enabled.
    pub fn enable_shared_dmabuf(&self) -> bool {"""
    new_doc = """    /// Whether `MemoryClass::Shared` pool allocations can be backed by a CPU-mappable `DMA_BUF` fd
    /// (available on Android drivers that pass the startup probe: either coherent Vulkan export or,
    /// on aarch64 Android, non-dedicated `/dev/dma_heap/system` import verified by a bidirectional
    /// GPU round-trip probe). On non-coherent memory types the pool blocks are maintained by
    /// `Coherence`; consumers exposing their GPU address without binding them must declare the
    /// block when [`Block::needs_coherence`](crate::Block::needs_coherence) is true.
    pub fn exports_shared_dmabuf(&self) -> bool {
        self.shared.core.exports.shared_dmabuf()
    }

    /// Opts this device into backing `MemoryClass::Shared` pool allocations with CPU-mappable
    /// `DMA_BUF` fds (coherent Vulkan export or, on aarch64 Android, `/dev/dma_heap/system` import)
    /// when the device supports it, returning whether Shared `DMA_BUF` backing is now enabled.
    pub fn enable_shared_dmabuf(&self) -> bool {"""
    return replace_once(text, old_doc, new_doc, "device.rs:docs")


def _patch_device_objects(text: str) -> str:
    text = replace_once(
        text,
        "                &capabilities,\n"
        "                &counters,\n"
        "                (window, buffers, planes, inputs, fetch_elements),",
        "                &capabilities,\n"
        "                atom,\n"
        "                &counters,\n"
        "                (window, buffers, planes, inputs, fetch_elements),",
        "device.rs:call_objects",
    )
    text = replace_once(
        text,
        "    capabilities: &floor::Capabilities,\n"
        "    counters: &Counters,\n"
        "    (window, buffers, planes, inputs, fetch_elements): (u32, u32, bool, u32, u32),",
        "    capabilities: &floor::Capabilities,\n"
        "    non_coherent_atom: u64,\n"
        "    counters: &Counters,\n"
        "    (window, buffers, planes, inputs, fetch_elements): (u32, u32, bool, u32, u32),",
        "device.rs:fn_objects",
    )
    return replace_once(
        text,
        "            capabilities.queue_family,\n"
        "            &capabilities.extensions,\n"
        "            memory_types.shared,\n"
        "        )\n"
        "    }?;",
        "            capabilities.queue_family,\n"
        "            &capabilities.extensions,\n"
        "            non_coherent_atom,\n"
        "            memory_types.shared,\n"
        "        )\n"
        "    }?;",
        "device.rs:exports_new",
    )


def _patch_pass_barriers(text: str) -> str:
    old = '    ("export.rs", "probe_dmabuf_gpu_coherence", Ordered::Caller),'
    new = (
        old
        + "\n    // One-shot startup dma-heap GPU round-trip probe during `Device::new`, before `Submit` exists;\n"
        "    // closes its writes with a `TRANSFER -> HOST` barrier and submits via `submit_infos` + `queue_wait_idle`.\n"
        '    ("export.rs", "probe_dma_heap_gpu_roundtrip", Ordered::Caller),'
    )
    return replace_once(text, old, new, "pass_barriers.rs")


def _patch_runtime_version(text: str) -> str:
    return replace_once(
        text,
        "pub const RUNTIME_VERSION: u32 = 2750;",
        "pub const RUNTIME_VERSION: u32 = 2751;",
        "cache/mod.rs:RUNTIME_VERSION",
    )
