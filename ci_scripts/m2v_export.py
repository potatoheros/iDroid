"""Patch crates/metal2vulkan-runtime/src/export.rs (part 1: enum, Exports, dma-heap helpers)."""

from pathlib import Path
from patch_io import patch_file, replace_once

SHARED_ENUM = """/// How Android `MemoryClass::Shared` pool allocations obtain a CPU-mappable `DMA_BUF` fd.
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SharedDmaBuf {
    /// Allocated by Vulkan with `VkExportMemoryAllocateInfo(DMA_BUF_EXT)` and exported via
    /// `vkGetMemoryFdKHR` (always `HOST_COHERENT`).
    Export(u32),
    /// Allocated from `/dev/dma_heap/system` and imported via
    /// `VkImportMemoryFdInfoKHR(DMA_BUF_EXT)` on aarch64 Android drivers that support
    /// non-dedicated `DMA_BUF_EXT` import and pass the bidirectional GPU visibility probe
    /// (including non-coherent Shared memory types maintained by `Coherence`, where address-only
    /// GPU accesses require declaring the block when `Block::needs_coherence` is true).
    DmaHeapImport(u32),
}

impl SharedDmaBuf {
    /// The Vulkan memory type index used for Shared `DMA_BUF` pool allocations.
    pub(crate) fn memory_type(self) -> u32 {
        match self {
            Self::Export(mt) | Self::DmaHeapImport(mt) => mt,
        }
    }
}

"""

EXPORTS_ANDROID_BLOCK = """        #[cfg(target_os = "android")]
        let shared_dmabuf = {
            let feats = if enabled(ash::khr::external_memory_fd::NAME)
                && enabled(ash::ext::external_memory_dma_buf::NAME)
            {
                dmabuf_features(ExportHandle::DmaBuf)
            } else {
                vk::ExternalMemoryFeatureFlags::empty()
            };
            let non_dedicated = !feats.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY);
            // Probe coherent export first (even when `shared_memory_type` is non-coherent, e.g.
            // Mali/PanVK with COHERENCY_NONE): `probe_shared_dmabuf` requires HOST_COHERENT and
            // verifies GPU <-> mmap coherence with zero cache maintenance.
            let mut found = if offered[1]
                && non_dedicated
                && feats.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
            {
                if let Some(fds) = fd.as_ref() {
                    // SAFETY: live instance/physical/device; `queue` is exclusively owned at startup.
                    let mem_props =
                        unsafe { instance.get_physical_device_memory_properties(physical) };
                    unsafe {
                        probe_shared_dmabuf(
                            device,
                            queue,
                            queue_family,
                            fds,
                            &mem_props,
                            shared_memory_type,
                        )?
                    }
                    .map(SharedDmaBuf::Export)
                } else {
                    None
                }
            } else {
                None
            };
            #[cfg(target_arch = "aarch64")]
            if found.is_none()
                && non_dedicated
                && feats.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
            {
                if let Some(fds) = fd.as_ref() {
                    // SAFETY: live instance/physical/device; `queue` is exclusively owned at startup.
                    let mem_props =
                        unsafe { instance.get_physical_device_memory_properties(physical) };
                    let shared_coherent = (shared_memory_type < mem_props.memory_type_count.min(32))
                        && mem_props.memory_types[shared_memory_type as usize]
                            .property_flags
                            .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
                    found = unsafe {
                        probe_dma_heap_shared_dmabuf(
                            device,
                            fds,
                            &mem_props,
                            queue_family,
                            queue,
                            non_coherent_atom,
                            shared_memory_type,
                            shared_coherent,
                        )?
                    }
                    .map(SharedDmaBuf::DmaHeapImport);
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            let _ = non_coherent_atom;
            found
        };"""


def _patch_exports_struct(text: str) -> str:
    text = replace_once(
        text,
        "/// What the device exports, read once as it is made.\npub(crate) struct Exports {",
        SHARED_ENUM + "/// What the device exports, read once as it is made.\npub(crate) struct Exports {",
        "export.rs:SharedDmaBuf",
    )
    text = replace_once(
        text,
        "    shared_dmabuf_memory_type: Option<u32>,",
        "    shared_dmabuf: Option<SharedDmaBuf>,",
        "export.rs:field",
    )
    text = replace_once(
        text,
        "        queue_family: u32,\n        extensions: &[&CStr],\n        shared_memory_type: u32,",
        "        queue_family: u32,\n        extensions: &[&CStr],\n        non_coherent_atom: u64,\n        shared_memory_type: u32,",
        "export.rs:Exports::new_sig",
    )
    old_start = '        #[cfg(target_os = "android")]\n        let shared_dmabuf_memory_type = {'
    old_end = '        #[cfg(not(target_os = "android"))]\n        let shared_dmabuf_memory_type: Option<u32> = {'
    s_idx = text.index(old_start)
    e_idx = text.index(old_end)
    text = text[:s_idx] + EXPORTS_ANDROID_BLOCK + "\n        " + text[e_idx:].lstrip()
    text = replace_once(
        text,
        "        #[cfg(not(target_os = \"android\"))]\n"
        "        let shared_dmabuf_memory_type: Option<u32> = {\n"
        "            let _ = (queue, queue_family, shared_memory_type);\n"
        "            None\n"
        "        };\n"
        "        Ok(Exports {\n"
        "            offered,\n"
        "            shared_dmabuf_memory_type,",
        "        #[cfg(not(target_os = \"android\"))]\n"
        "        let shared_dmabuf: Option<SharedDmaBuf> = {\n"
        "            let _ = (queue, queue_family, non_coherent_atom, shared_memory_type);\n"
        "            None\n"
        "        };\n"
        "        Ok(Exports {\n"
        "            offered,\n"
        "            shared_dmabuf,",
        "export.rs:non_android",
    )
    old_methods = (
        "    /// Whether `MemoryClass::Shared` pool allocations can export a coherent, CPU-mappable `DMA_BUF`.\n"
        "    pub(crate) fn shared_dmabuf(&self) -> bool {\n"
        "        self.shared_dmabuf_memory_type.is_some()\n"
        "    }\n\n"
        "    /// Opts this device into exporting `MemoryClass::Shared` pool allocations as `DMA_BUF` fds.\n"
        "    /// Returns `true` when the startup probe passed and exporting is now enabled.\n"
        "    pub(crate) fn enable_shared_dmabuf(&self) -> bool {\n"
        "        if self.shared_dmabuf_memory_type.is_none() {\n"
        "            return false;\n"
        "        }\n"
        "        self.shared_dmabuf_enabled.store(true, Ordering::Release);\n"
        "        true\n"
        "    }\n\n"
        "    /// Memory type index for `MemoryClass::Shared` `DMA_BUF`-exported pool allocations when both\n"
        "    /// supported by the device and opted into via [`Self::enable_shared_dmabuf`].\n"
        "    pub(crate) fn shared_dmabuf_memory_type(&self) -> Option<u32> {\n"
        "        self.shared_dmabuf_enabled\n"
        "            .load(Ordering::Acquire)\n"
        "            .then_some(self.shared_dmabuf_memory_type)\n"
        "            .flatten()\n"
        "    }"
    )
    new_methods = (
        "    /// Whether `MemoryClass::Shared` pool allocations can provide a CPU-mappable `DMA_BUF`.\n"
        "    pub(crate) fn shared_dmabuf(&self) -> bool {\n"
        "        self.shared_dmabuf.is_some()\n"
        "    }\n\n"
        "    /// Opts this device into backing `MemoryClass::Shared` pool allocations with `DMA_BUF` fds.\n"
        "    /// Returns `true` when the startup probe passed and the pool `DMA_BUF` mode is now enabled.\n"
        "    pub(crate) fn enable_shared_dmabuf(&self) -> bool {\n"
        "        if self.shared_dmabuf.is_none() {\n"
        "            return false;\n"
        "        }\n"
        "        self.shared_dmabuf_enabled.store(true, Ordering::Release);\n"
        "        true\n"
        "    }\n\n"
        "    /// Active `SharedDmaBuf` strategy when supported and opted into via [`Self::enable_shared_dmabuf`].\n"
        "    pub(crate) fn shared_dmabuf_mode(&self) -> Option<SharedDmaBuf> {\n"
        "        self.shared_dmabuf_enabled\n"
        "            .load(Ordering::Acquire)\n"
        "            .then_some(self.shared_dmabuf)\n"
        "            .flatten()\n"
        "    }\n\n"
        "    /// Memory type index for `MemoryClass::Shared` `DMA_BUF` pool allocations when both\n"
        "    /// supported by the device and opted into via [`Self::enable_shared_dmabuf`].\n"
        "    pub(crate) fn shared_dmabuf_memory_type(&self) -> Option<u32> {\n"
        "        self.shared_dmabuf_mode().map(SharedDmaBuf::memory_type)\n"
        "    }"
    )
    return replace_once(text, old_methods, new_methods, "export.rs:methods")


def apply_export(m2v_root: Path, probe_rs: str) -> None:
    path = m2v_root / "crates/metal2vulkan-runtime/src/export.rs"
    patch_file(path, lambda t: replace_once(_patch_exports_struct(t), "\nimpl Device {", "\n" + probe_rs + "\nimpl Device {", "export.rs:append_probes"))
