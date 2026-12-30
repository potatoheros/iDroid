"""Patch reims-vgpu files for escaped non-coherent Shared pool block declarations."""

from pathlib import Path
from patch_io import patch_file, replace_once

KEEP_IMPORT_RS = """/// Registers a non-coherent `block` (`rt::Block::needs_coherence`) in [`IMPORTS`] without a
/// `fresh` strong reference, returning the shared `Arc<EscapedImport>` for holders such as
/// [`KnownBlocks`](super::buffer::KnownBlocks) to retain. Reuses any live entry for `block.id`.
pub(super) fn keep_import(block: &rt::Block) -> Arc<EscapedImport> {
    let id = block.id;
    let mut imports = IMPORTS.lock();
    if let Some(existing) = imports.get(&id).and_then(|e| e.import.upgrade()) {
        return existing;
    }
    let import = Arc::new(EscapedImport {
        block: block.clone(),
    });
    let entry = ImportEntry {
        import: Arc::downgrade(&import),
        fresh: None,
    };
    let replaced = imports.insert(id, entry);
    if replaced.is_none() {
        LIVE_IMPORTS.fetch_add(1, Ordering::Release);
    }
    drop(imports);
    drop(replaced);
    import
}

/// The live non-coherent import or Shared pool entry for `id`, if any."""


def _patch_graphics_rs(text: str) -> str:
    old = """/// `pool_add_fd(ctx, physical_address, host_address, length, dmabuf_fd, fd_offset)`: like
/// `pool_add`, for a host that maps the piece into guest processes from an exported dma-buf
/// descriptor rather than from `host_address`. `dmabuf_fd` is borrowed for the duration of the
/// call; the host must duplicate it if it needs the descriptor past return. `fd_offset` is the
/// piece's byte offset inside `dmabuf_fd`."""
    new = """/// `pool_add_fd(ctx, physical_address, host_address, length, dmabuf_fd, fd_offset)`: like
/// `pool_add`, for a host that maps the piece into guest processes from a backing `dma-buf`
/// descriptor (coherent Vulkan export, or aarch64 Android `/dev/dma_heap/system` import including
/// non-coherent memory types maintained by `Coherence`) rather than from `host_address`.
/// `dmabuf_fd` is borrowed for the duration of the call; the host must duplicate it if it needs
/// the descriptor past return. `fd_offset` is the piece's byte offset inside `dmabuf_fd`."""
    return replace_once(text, old, new, "reims-vgpu-c/src/graphics.rs")


def _patch_resource_rs(text: str) -> str:
    old = """    /// No Metal counterpart: a direct non-coherent host-pointer import backing this heap that
    /// needs `use_heap` cache-maintenance declarations on commits when its resources may be
    /// reached through raw GPU addresses. `None` for coherent imports, pool blocks, and copies."""
    new = """    /// No Metal counterpart: a direct non-coherent host-pointer import or non-coherent Shared pool
    /// block backing this heap that needs `use_heap` / `declare_read_block` cache-maintenance
    /// declarations on commits when its resources may be reached through raw GPU addresses.
    /// `None` for coherent imports, coherent pool blocks, and copies."""
    return replace_once(text, old, new, "core/platform/resource.rs")


def _patch_copied_rs(text: str) -> str:
    text = replace_once(
        text,
        "/// A live direct non-coherent host-pointer import (`rt::Block::is_non_coherent_import`) tracked\n"
        "/// in [`EscapedCopies`](crate::core::platform::command::EscapedCopies). An unbound read\n"
        "/// declares its block with `declare_read_block` for a submission flush. A possible write uses",
        "/// A live block requiring explicit `Coherence` cache maintenance (`rt::Block::needs_coherence`:\n"
        "/// either a direct non-coherent host-pointer import or a non-coherent `MemoryClass::Shared` pool\n"
        "/// block) tracked in [`EscapedCopies`](crate::core::platform::command::EscapedCopies). An unbound\n"
        "/// read declares its block with `declare_read_block` for a submission flush. A possible write uses",
        "copied.rs:EscapedImport_doc",
    )
    text = replace_once(
        text,
        "/// Live direct non-coherent host-pointer imports, by their block id.\n"
        "static IMPORTS: Mutex<BTreeMap<rt::BlockId, ImportEntry>> = Mutex::new(BTreeMap::new());\n\n"
        "/// How many direct non-coherent host-pointer imports are live.",
        "/// Live non-coherent imported or Shared pool blocks tracked for escaped cache maintenance, by id.\n"
        "static IMPORTS: Mutex<BTreeMap<rt::BlockId, ImportEntry>> = Mutex::new(BTreeMap::new());\n\n"
        "/// How many entries live in [`IMPORTS`].",
        "copied.rs:IMPORTS_doc",
    )
    return replace_once(
        text,
        "/// The live non-coherent host-pointer import for `id`, if any.",
        KEEP_IMPORT_RS,
        "copied.rs:keep_import",
    )


def _patch_heap_rs(text: str) -> str:
    text = replace_once(
        text,
        "    /// The direct non-coherent host-pointer import it lies over (`super::copied::EscapedImport`),\n"
        "    /// declared to rt when a command may reach it by address. `None` for any other.",
        "    /// The direct non-coherent host-pointer import or non-coherent Shared pool block it lies over\n"
        "    /// (`super::copied::EscapedImport`), declared to rt when a command may reach it by address.\n"
        "    /// `None` for any other.",
        "heap.rs:field_doc",
    )
    old_new = (
        "    /// The copy of host pages (`super::copied`) or non-coherent host-pointer import / Shared pool\n"
        "    /// block (`super::copied::EscapedImport`) it lies over, where it lies over one."
    )
    for old in (
        "    /// The copy of host pages (`super::copied`) or direct non-coherent host-pointer import\n"
        "    /// (`super::copied::EscapedImport`) it lies over, where it lies over one.",
        "    /// The copy of host pages it lies over (`super::copied`), where it lies over one.",
    ):
        if old in text:
            return replace_once(text, old, old_new, "heap.rs:escaped_copy_doc")
    return text


def _patch_decode_mod_rs(text: str) -> str:
    old = """                    Some(heap) => {
                        let live = self.made_as(kind, pin, heap.gpu_address());
                        self.store(m.obj_id, Entry::of(ObjHandle::Heap(heap)).counted(live));
                        Ok(Ok(()))
                    }"""
    new = """                    Some(heap) => {
                        let live = self.made_as(kind, pin, heap.gpu_address());
                        let listed = heap.non_coherent_import().map(|imp| {
                            let context = self.context_made(context_of(m.obj_id));
                            escape::Listed::new(&context.escapes, imp)
                        });
                        let mut entry = Entry::of(ObjHandle::Heap(heap)).counted(live);
                        entry.listed = listed;
                        self.store(m.obj_id, entry);
                        Ok(Ok(()))
                    }"""
    return replace_once(text, old, new, "graphics/decode/mod.rs")


def _patch_buffer_rs(text: str, test_rs: str) -> str:
    text = replace_once(
        text,
        "    /// The direct non-coherent host-pointer import it lies over (`super::copied::EscapedImport`),\n"
        "    /// declared to rt when a command may reach it by address. `None` for any other.",
        "    /// The direct non-coherent host-pointer import or non-coherent Shared pool block it lies over\n"
        "    /// (`super::copied::EscapedImport`), declared to rt when a command may reach it by address.\n"
        "    /// `None` for any other.",
        "buffer.rs:field_doc",
    )
    text = replace_once(
        text,
        "    /// The direct non-coherent host-pointer import each known block that is one holds, by its block.",
        "    /// The direct non-coherent host-pointer import or non-coherent Shared pool block each known\n"
        "    /// block that requires cache maintenance holds, by its block.",
        "buffer.rs:imports_doc",
    )
    text = replace_once(
        text,
        "        let import = super::copied::import_of(block.id);",
        "        let import = super::copied::import_of(block.id)\n"
        "            .or_else(|| block.needs_coherence().then(|| super::copied::keep_import(&block)));",
        "buffer.rs:know",
    )
    text = replace_once(
        text,
        "/// `escaped_import` where it lies over a direct non-coherent host-pointer import, running\n"
        "/// `deallocator` as it goes where given.",
        "/// `escaped_import` where it lies over a non-coherent host-pointer import or Shared pool block,\n"
        "/// running `deallocator` as it goes where given.",
        "buffer.rs:buffer_of_doc",
    )
    text = replace_once(
        text,
        "    /// The copy of host pages (`super::copied`) or direct non-coherent host-pointer import\n"
        "    /// (`super::copied::EscapedImport`) it lies over, where it lies over one.",
        "    /// The copy of host pages (`super::copied`) or non-coherent host-pointer import / Shared pool\n"
        "    /// block (`super::copied::EscapedImport`) it lies over, where it lies over one.",
        "buffer.rs:escaped_copy_doc",
    )
    idx = text.rfind("\n}\n")
    if idx < 0:
        raise RuntimeError("[buffer.rs] could not find trailing mod tests closing brace")
    return text[:idx] + "\n" + test_rs + "}\n"


def apply_rvg(rvg_root: Path, test_rs: str) -> None:
    patch_file(rvg_root / "crates/reims-vgpu-c/src/graphics.rs", _patch_graphics_rs)
    patch_file(rvg_root / "crates/reims-vgpu-vulkan/src/core/platform/resource.rs", _patch_resource_rs)
    patch_file(rvg_root / "crates/reims-vgpu-vulkan/src/rt_platform/copied.rs", _patch_copied_rs)
    patch_file(rvg_root / "crates/reims-vgpu-vulkan/src/rt_platform/heap.rs", _patch_heap_rs)
    patch_file(rvg_root / "crates/reims-vgpu/src/graphics/decode/mod.rs", _patch_decode_mod_rs)
    patch_file(rvg_root / "crates/reims-vgpu-vulkan/src/rt_platform/buffer.rs", lambda t: _patch_buffer_rs(t, test_rs))
