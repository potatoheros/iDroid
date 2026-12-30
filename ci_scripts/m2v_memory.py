"""Patch crates/metal2vulkan-runtime/src/memory.rs (coherent flag + budget-first retry)."""

from pathlib import Path
from patch_io import patch_file, replace_all, replace_once

ALLOC_HELPER = """
/// Imports a freshly allocated `/dev/dma_heap/system` `dma-buf` into `memory_type_index` for a
/// `MemoryClass::Shared` pool allocation on aarch64 Android. Reserves the host-memory budget
/// (`charge_host`) BEFORE allocating dma-heap pages, classifies `ENOMEM` as
/// `ERROR_OUT_OF_HOST_MEMORY` so `allocate_retried` reclaims idle pool allocations and retries,
/// clones a fresh descriptor and records its identity per attempt, and guards failed-import fd
/// cleanup with `crate::export::close_unimported_fd`.
///
/// # Safety
///
/// `memory_type_index` passed the startup `/dev/dma_heap/system` import probe for
/// `floor::BUFFER_USAGE`.
#[cfg(all(target_os = "android", target_arch = "aarch64"))]
unsafe fn allocate_dma_heap_shared(
    core: &Core,
    alloc_size: u64,
    memory_type_index: u32,
    bytes: u64,
    site: Option<Site>,
) -> Result<(vk::DeviceMemory, bool, std::os::fd::OwnedFd), Error> {
    use std::os::fd::{AsRawFd, IntoRawFd};
    #[cfg(not(all(test, any(m2v_gpu, m2v_cpu_icd))))]
    let max = core.max_allocations;
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    let max = core.spill_max_allocations();
    let result = allocate_retried(core, MemoryClass::Shared, || {
        charge_host(core, bytes)?;
        let fd = match crate::export::alloc_dma_heap_fd(alloc_size) {
            Ok(fd) => fd,
            Err(error) => {
                core.counters.fall_by(Gauge::HostBytes, bytes);
                return Err(error);
            }
        };
        let dup = match fd.try_clone() {
            Ok(dup) => dup,
            Err(error) => {
                core.counters.fall_by(Gauge::HostBytes, bytes);
                return Err(crate::export::classify_dma_heap_alloc_error(error));
            }
        };
        let identity = crate::import::identity(dup.as_raw_fd());
        let raw = dup.into_raw_fd();
        let mut export_flags = payload_flags();
        let mut import_mem = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
            .fd(raw);
        let allocate_info = vk::MemoryAllocateInfo::default()
            .allocation_size(alloc_size)
            .memory_type_index(memory_type_index)
            .push_next(&mut export_flags)
            .push_next(&mut import_mem);
        let made = unsafe { allocate(&core.device, &core.counters, max, &allocate_info, site) };
        match made {
            Ok(memory) => Ok((memory, fd)),
            Err(error) => {
                crate::export::close_unimported_fd(raw, identity);
                core.counters.fall_by(Gauge::HostBytes, bytes);
                Err(error)
            }
        }
    });
    result.map(|(memory, fd)| (memory, false, fd))
}
"""


def _patch_fields(text: str) -> str:
    text = replace_once(
        text,
        "    exported_dmabuf: bool,\n    /// A Private block in another memory type",
        "    exported_dmabuf: bool,\n"
        "    /// True only when this external `DMA_BUF` Shared pool block is `HOST_COHERENT`.\n"
        "    dmabuf_coherent: bool,\n"
        "    /// A Private block in another memory type",
        "memory.rs:Memory_field",
    )
    text = replace_once(
        text,
        "    pub(crate) fn is_exported_dmabuf(&self) -> bool {\n        self.exported_dmabuf\n    }",
        "    pub(crate) fn is_exported_dmabuf(&self) -> bool {\n        self.exported_dmabuf\n    }\n\n"
        "    /// Whether this pooled block is backed by a `HOST_COHERENT` `DMA_BUF` allocation.\n"
        "    pub(crate) fn is_coherent_dmabuf(&self) -> bool {\n        self.dmabuf_coherent\n    }",
        "memory.rs:is_coherent_dmabuf",
    )
    text = replace_once(
        text,
        "    memory_type: u32,\n    exported_dmabuf: bool,\n    spilled: bool,\n    /// The host charge",
        "    memory_type: u32,\n    exported_dmabuf: bool,\n    dmabuf_coherent: bool,\n    spilled: bool,\n    /// The host charge",
        "memory.rs:Allocation_field",
    )
    text = replace_once(
        text,
        "    memory_type: u32,\n    exported_dmabuf: bool,\n    spilled: bool,\n    sides: Sides,",
        "    memory_type: u32,\n    exported_dmabuf: bool,\n    dmabuf_coherent: bool,\n    spilled: bool,\n    sides: Sides,",
        "memory.rs:Carve_field",
    )
    text = replace_all(
        text,
        "            exported_dmabuf: false,",
        "            exported_dmabuf: false,\n            dmabuf_coherent: false,",
        "memory.rs:false_literals",
        min_count=2,
    )
    return replace_all(
        text,
        "            exported_dmabuf: self.exported_dmabuf,",
        "            exported_dmabuf: self.exported_dmabuf,\n            dmabuf_coherent: self.dmabuf_coherent,",
        "memory.rs:self_literals",
        min_count=2,
    )


def _patch_make_allocation(text: str) -> str:
    text = replace_once(
        text,
        "fn make_allocation(",
        ALLOC_HELPER + "\nfn make_allocation(",
        "memory.rs:insert_alloc_helper",
    )
    text = replace_once(
        text,
        "    let export_dmabuf_mt = if class == MemoryClass::Shared && replay.is_none() {\n"
        "        core.exports.shared_dmabuf_memory_type()\n"
        "    } else {\n"
        "        None\n"
        "    };\n"
        "    let export_dmabuf = export_dmabuf_mt.is_some();",
        "    let shared_dmabuf = if class == MemoryClass::Shared && replay.is_none() {\n"
        "        core.exports.shared_dmabuf_mode()\n"
        "    } else {\n"
        "        None\n"
        "    };\n"
        "    let export_dmabuf_mt = shared_dmabuf.map(crate::export::SharedDmaBuf::memory_type);\n"
        "    let export_dmabuf = export_dmabuf_mt.is_some();\n"
        "    let dmabuf_coherent = matches!(shared_dmabuf, Some(crate::export::SharedDmaBuf::Export(_)))\n"
        "        || (matches!(shared_dmabuf, Some(crate::export::SharedDmaBuf::DmaHeapImport(_)))\n"
        "            && core.coherence.is_none());",
        "memory.rs:shared_dmabuf_mode",
    )
    old_alloc = (
        "    if export_dmabuf {\n"
        "        allocate_info = allocate_info.push_next(&mut export_mem);\n"
        "    }\n"
        "    let bits = requirements.memory_type_bits;\n"
        "    // SAFETY: the floor chose the memory type for buffers of this usage on this device, and\n"
        "    // `bufferDeviceAddress` is enabled; a spill takes a type the buffer's requirements allow.\n"
        "    let (memory, took) =\n"
        "        match unsafe { allocate_spilling(core, class, bits, &allocate_info, len, site) } {"
    )
    new_alloc = """    if matches!(shared_dmabuf, Some(crate::export::SharedDmaBuf::Export(_))) {
        allocate_info = allocate_info.push_next(&mut export_mem);
    }
    let bits = requirements.memory_type_bits;
    #[cfg(all(target_os = "android", target_arch = "aarch64"))]
    let mut imported_dmabuf: Option<std::os::fd::OwnedFd> = None;
    let alloc_result = match shared_dmabuf {
        Some(crate::export::SharedDmaBuf::DmaHeapImport(_)) => {
            #[cfg(all(target_os = "android", target_arch = "aarch64"))]
            {
                let alloc_size = requirements.size.max(len);
                match unsafe { allocate_dma_heap_shared(core, alloc_size, index, len, site) } {
                    Ok((memory, spilled, fd)) => {
                        imported_dmabuf = Some(fd);
                        Ok((
                            memory,
                            Took {
                                bytes: len,
                                spilled,
                                charged: len,
                            },
                        ))
                    }
                    Err(error) => Err(error),
                }
            }
            #[cfg(not(all(target_os = "android", target_arch = "aarch64")))]
            {
                Err(Error::Vulkan {
                    call: "vkAllocateMemory",
                    result: vk::Result::ERROR_EXTENSION_NOT_PRESENT,
                })
            }
        }
        // SAFETY: the floor chose the memory type for buffers of this usage on this device, and
        // `bufferDeviceAddress` is enabled; a spill takes a type the buffer's requirements allow.
        _ => unsafe { allocate_spilling(core, class, bits, &allocate_info, len, site) },
    };
    let (memory, took) = match alloc_result {"""
    text = replace_once(text, old_alloc, new_alloc, "memory.rs:alloc_match")
    text = replace_once(
        text,
        "        exported_dmabuf: export_dmabuf,",
        "        exported_dmabuf: export_dmabuf,\n        dmabuf_coherent,",
        "memory.rs:allocation_init",
    )
    old_fd = """        #[cfg(unix)]
        if export_dmabuf {
            match core
                .exports
                .handle(allocation.memory, crate::ExportHandle::DmaBuf)
            {
                Ok(fd) => allocation.dmabuf = Some(Arc::new(fd)),
                Err(error) => {
                    free_allocation(core, allocation);
                    return Err(error);
                }
            }
        }"""
    new_fd = """        #[cfg(unix)]
        if export_dmabuf {
            #[cfg(all(target_os = "android", target_arch = "aarch64"))]
            let already = imported_dmabuf;
            #[cfg(not(all(target_os = "android", target_arch = "aarch64")))]
            let already: Option<std::os::fd::OwnedFd> = None;
            if let Some(fd) = already {
                allocation.dmabuf = Some(Arc::new(fd));
            } else {
                match core
                    .exports
                    .handle(allocation.memory, crate::ExportHandle::DmaBuf)
                {
                    Ok(fd) => allocation.dmabuf = Some(Arc::new(fd)),
                    Err(error) => {
                        free_allocation(core, allocation);
                        return Err(error);
                    }
                }
            }
        }"""
    text = replace_once(text, old_fd, new_fd, "memory.rs:store_fd")
    return replace_once(
        text,
        "            exported_dmabuf,\n            spilled: false,",
        "            exported_dmabuf,\n            dmabuf_coherent: exported_dmabuf,\n            spilled: false,",
        "memory.rs:dummy_alloc",
    )


def apply_memory(m2v_root: Path) -> None:
    path = m2v_root / "crates/metal2vulkan-runtime/src/memory.rs"
    patch_file(path, lambda t: _patch_make_allocation(_patch_fields(t)))
