#[cfg(all(target_os = "android", target_arch = "aarch64"))]
#[repr(C)]
struct DmaHeapAllocationData {
    len: u64,
    fd: u32,
    fd_flags: u32,
    heap_flags: u64,
}

/// `_IOWR('H', 0x0, struct dma_heap_allocation_data)` on Linux aarch64.
#[cfg(all(target_os = "android", target_arch = "aarch64"))]
const DMA_HEAP_IOCTL_ALLOC: libc::c_int = 0xc018_4800u32 as libc::c_int;

/// Closes `raw` after a failed Vulkan fd import only if it still names the same open file
/// (`identity` recorded before `vkAllocateMemory`), protecting against drivers that close an
/// imported fd despite returning an error while another thread reuses the descriptor number.
#[cfg(all(unix, any(test, all(target_os = "android", target_arch = "aarch64"))))]
pub(crate) fn close_unimported_fd(
    raw: std::os::fd::RawFd,
    identity: Option<(libc::dev_t, libc::ino_t)>,
) {
    use std::os::fd::{FromRawFd, OwnedFd};
    if identity.is_some() && identity == crate::import::identity(raw) {
        // SAFETY: `raw` still names the exact open file recorded before the failed import, and
        // no one else owns it.
        drop(unsafe { OwnedFd::from_raw_fd(raw) });
    }
}

/// Classifies a `/dev/dma_heap/system` allocation error so `ENOMEM` enters `allocate_retried`'s
/// idle-allocation reclamation path for `MemoryClass::Shared`.
#[cfg(any(test, all(target_os = "android", target_arch = "aarch64")))]
pub(crate) fn classify_dma_heap_alloc_error(err: std::io::Error) -> Error {
    let is_enomem = err.kind() == std::io::ErrorKind::OutOfMemory
        || {
            #[cfg(unix)]
            {
                err.raw_os_error() == Some(libc::ENOMEM)
            }
            #[cfg(not(unix))]
            {
                false
            }
        };
    if is_enomem {
        Error::Vulkan {
            call: "dma_heap_alloc",
            result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        }
    } else {
        Error::Vulkan {
            call: "dma_heap_alloc",
            result: vk::Result::ERROR_INVALID_EXTERNAL_HANDLE,
        }
    }
}

/// Allocates a zeroed `dma-buf` fd of `len` bytes from Android's `/dev/dma_heap/system`.
#[cfg(all(target_os = "android", target_arch = "aarch64"))]
pub(crate) fn alloc_dma_heap_fd(len: u64) -> Result<std::os::fd::OwnedFd, Error> {
    use std::os::fd::FromRawFd;
    const PATH: &[u8] = b"/dev/dma_heap/system\0";
    // SAFETY: `PATH` is NUL-terminated.
    let heap_fd = unsafe {
        libc::open(
            PATH.as_ptr().cast::<libc::c_char>(),
            libc::O_RDONLY | libc::O_CLOEXEC,
        )
    };
    if heap_fd < 0 {
        return Err(classify_dma_heap_alloc_error(std::io::Error::last_os_error()));
    }
    let mut data = DmaHeapAllocationData {
        len,
        fd: 0,
        fd_flags: (libc::O_RDWR | libc::O_CLOEXEC) as u32,
        heap_flags: 0,
    };
    // SAFETY: `heap_fd` is an open dma-heap device fd and `data` matches kernel ABI.
    let rc = unsafe { libc::ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &mut data) };
    let err = (rc < 0).then(std::io::Error::last_os_error);
    // SAFETY: `heap_fd` was opened above.
    unsafe { libc::close(heap_fd) };
    if let Some(err) = err {
        return Err(classify_dma_heap_alloc_error(err));
    }
    // SAFETY: `DMA_HEAP_IOCTL_ALLOC` succeeded and returned a new open dma-buf fd.
    Ok(unsafe { std::os::fd::OwnedFd::from_raw_fd(data.fd as libc::c_int) })
}

/// Picks a `HOST_VISIBLE` memory type allowed by `type_bits` for the startup probe staging buffer,
/// preferring `HOST_COHERENT`. Returns `(memory_type_index, is_coherent)`.
#[cfg(any(test, all(target_os = "android", target_arch = "aarch64")))]
fn probe_staging_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
) -> Option<(u32, bool)> {
    let count = mem_props.memory_type_count.min(32);
    let mut fallback = None;
    for i in 0..count {
        if type_bits & (1u32 << i) == 0 {
            continue;
        }
        let flags = mem_props.memory_types[i as usize].property_flags;
        if !flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            continue;
        }
        if flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT) {
            return Some((i, true));
        }
        fallback.get_or_insert((i, false));
    }
    fallback
}

/// Builds a `VkMappedMemoryRange` aligned to `non_coherent_atom` within `total_len`.
#[cfg(any(test, all(target_os = "android", target_arch = "aarch64")))]
fn probe_flush_range(
    memory: vk::DeviceMemory,
    offset: u64,
    len: u64,
    total_len: u64,
    non_coherent_atom: u64,
) -> vk::MappedMemoryRange<'static> {
    let atom = non_coherent_atom.max(1);
    if offset.is_multiple_of(atom) {
        let aligned = len.next_multiple_of(atom);
        let size = if offset.saturating_add(aligned) >= total_len {
            vk::WHOLE_SIZE
        } else {
            aligned
        };
        vk::MappedMemoryRange::default()
            .memory(memory)
            .offset(offset)
            .size(size)
    } else {
        vk::MappedMemoryRange::default()
            .memory(memory)
            .offset(0)
            .size(vk::WHOLE_SIZE)
    }
}

/// Verifies bidirectional GPU visibility across the guest-style `mmap` alias (`mapped`) and the
/// Vulkan mapping (`vptr`) of an imported `dma-buf`, using `cmd_pipeline_barrier2` and
/// `crate::submit::submit_infos` (with safe teardown on unrecoverable sync errors).
#[cfg(all(target_os = "android", target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
unsafe fn probe_dma_heap_gpu_roundtrip(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    queue_family: u32,
    queue: vk::Queue,
    non_coherent_atom: u64,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    vptr: *mut std::ffi::c_void,
    mapped: *mut std::ffi::c_void,
    total_len: u64,
    shared_coherent: bool,
) -> ProbeSync {
    const SUB_OFF: u64 = 32 << 10;
    const SUB_WORDS: usize = 1024;
    const SUB_BYTES: u64 = (SUB_WORDS * 4) as u64;
    const PAT_LO: u32 = 0x5a5a_0000;
    const PAT_HI: u32 = 0x3c3c_0000;
    const FILL_LO: u32 = 0xa5a5_5a5a;
    const FILL_HI: u32 = 0xface_b00c;

    let stage_info = vk::BufferCreateInfo::default()
        .size(SUB_BYTES * 2)
        .usage(vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let Ok(sbuf) = (unsafe { device.create_buffer(&stage_info, None) }) else {
        return ProbeSync::Done(false);
    };
    let sreq = unsafe { device.get_buffer_memory_requirements(sbuf) };
    let Some((smt, stage_coherent)) = probe_staging_memory_type(mem_props, sreq.memory_type_bits)
    else {
        unsafe { device.destroy_buffer(sbuf, None) };
        return ProbeSync::Done(false);
    };
    let salloc = vk::MemoryAllocateInfo::default()
        .allocation_size(sreq.size.max(SUB_BYTES * 2))
        .memory_type_index(smt);
    let Ok(smem) = (unsafe { device.allocate_memory(&salloc, None) }) else {
        unsafe { device.destroy_buffer(sbuf, None) };
        return ProbeSync::Done(false);
    };
    let mut sync = ProbeSync::Done(false);
    let mut stage_idle = true;
    if unsafe { device.bind_buffer_memory(sbuf, smem, 0) }.is_ok() {
        if let Ok(sptr) =
            unsafe { device.map_memory(smem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
        {
            let pool_ci = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                .queue_family_index(queue_family);
            if let Ok(pool) = unsafe { device.create_command_pool(&pool_ci, None) } {
                let cb_ai = vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                if let Ok(cbs) = unsafe { device.allocate_command_buffers(&cb_ai) } {
                    let cb = cbs[0];
                    let m_lo = mapped.cast::<u32>();
                    let m_hi = unsafe { mapped.cast::<u8>().add(SUB_OFF as usize).cast::<u32>() };
                    let v_lo = vptr.cast::<u32>();
                    let v_hi = unsafe { vptr.cast::<u8>().add(SUB_OFF as usize).cast::<u32>() };
                    for i in 0..SUB_WORDS {
                        unsafe {
                            std::sync::atomic::AtomicU32::from_ptr(m_lo.add(i))
                                .store(PAT_LO + i as u32, std::sync::atomic::Ordering::SeqCst);
                            std::sync::atomic::AtomicU32::from_ptr(m_hi.add(i))
                                .store(PAT_HI + i as u32, std::sync::atomic::Ordering::SeqCst);
                        }
                    }
                    let ranges = [
                        probe_flush_range(memory, 0, SUB_BYTES, total_len, non_coherent_atom),
                        probe_flush_range(memory, SUB_OFF, SUB_BYTES, total_len, non_coherent_atom),
                    ];
                    let flushed = shared_coherent
                        || unsafe { device.flush_mapped_memory_ranges(&ranges) }.is_ok();
                    let begin = vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                    let copies = [
                        vk::BufferCopy {
                            src_offset: 0,
                            dst_offset: 0,
                            size: SUB_BYTES,
                        },
                        vk::BufferCopy {
                            src_offset: SUB_OFF,
                            dst_offset: SUB_BYTES,
                            size: SUB_BYTES,
                        },
                    ];
                    let recorded = flushed
                        && unsafe {
                            device.begin_command_buffer(cb, &begin).and_then(|()| {
                                device.cmd_copy_buffer(cb, buffer, sbuf, &copies);
                                let mem_bar = [vk::MemoryBarrier2::default()
                                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                                    .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
                                    .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
                                let dep1 = vk::DependencyInfo::default().memory_barriers(&mem_bar);
                                device.cmd_pipeline_barrier2(cb, &dep1);
                                device.cmd_fill_buffer(cb, buffer, 0, SUB_BYTES, FILL_LO);
                                device.cmd_fill_buffer(cb, buffer, SUB_OFF, SUB_BYTES, FILL_HI);
                                let host_bar = [vk::MemoryBarrier2::default()
                                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                                let dep2 = vk::DependencyInfo::default().memory_barriers(&host_bar);
                                device.cmd_pipeline_barrier2(cb, &dep2);
                                device.end_command_buffer(cb)
                            })
                        }
                        .is_ok();
                    if recorded {
                        let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
                        let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmds)];
                        match unsafe { crate::submit::submit_infos(device, queue, &submit) } {
                            Err(e) if e == vk::Result::ERROR_DEVICE_LOST => {
                                sync = ProbeSync::Failed {
                                    error: Error::vulkan("vkQueueSubmit2")(e),
                                    idle: true,
                                };
                            }
                            Err(_) => {}
                            Ok(()) => match unsafe { device.queue_wait_idle(queue) } {
                                Ok(()) => {
                                    let srange = [vk::MappedMemoryRange::default()
                                        .memory(smem)
                                        .offset(0)
                                        .size(vk::WHOLE_SIZE)];
                                    let sinval = stage_coherent
                                        || unsafe { device.invalidate_mapped_memory_ranges(&srange) }
                                            .is_ok();
                                    let inval = shared_coherent
                                        || unsafe { device.invalidate_mapped_memory_ranges(&ranges) }
                                            .is_ok();
                                    let ok = sinval
                                        && inval
                                        && (0..SUB_WORDS).all(|i| unsafe {
                                            use std::sync::atomic::{AtomicU32, Ordering};
                                            AtomicU32::from_ptr(sptr.cast::<u32>().add(i))
                                                .load(Ordering::SeqCst)
                                                == PAT_LO + i as u32
                                                && AtomicU32::from_ptr(
                                                    sptr.cast::<u32>().add(SUB_WORDS + i),
                                                )
                                                .load(Ordering::SeqCst)
                                                    == PAT_HI + i as u32
                                                && AtomicU32::from_ptr(m_lo.add(i))
                                                    .load(Ordering::SeqCst)
                                                    == FILL_LO
                                                && AtomicU32::from_ptr(m_hi.add(i))
                                                    .load(Ordering::SeqCst)
                                                    == FILL_HI
                                                && AtomicU32::from_ptr(v_lo.add(i))
                                                    .load(Ordering::SeqCst)
                                                    == FILL_LO
                                                && AtomicU32::from_ptr(v_hi.add(i))
                                                    .load(Ordering::SeqCst)
                                                    == FILL_HI
                                        });
                                    sync = ProbeSync::Done(ok);
                                }
                                Err(e) => {
                                    stage_idle = e == vk::Result::ERROR_DEVICE_LOST
                                        || matches!(
                                            unsafe { device.device_wait_idle() },
                                            Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST)
                                        );
                                    sync = ProbeSync::Failed {
                                        error: Error::vulkan("vkQueueWaitIdle")(e),
                                        idle: stage_idle,
                                    };
                                }
                            },
                        }
                    }
                }
                if stage_idle {
                    unsafe { device.destroy_command_pool(pool, None) };
                }
            }
            unsafe { device.unmap_memory(smem) };
        }
    }
    if stage_idle {
        unsafe {
            device.destroy_buffer(sbuf, None);
            device.free_memory(smem, None);
        }
    }
    sync
}

/// Startup probe on aarch64 Android verifying that a 64 KiB `/dev/dma_heap/system` `dma-buf`
/// imports into `shared_memory_type` with `floor::BUFFER_USAGE` and `DEVICE_ADDRESS`, maps via
/// both `vkMapMemory` and `mmap`, and passes bidirectional GPU read/write visibility through the
/// guest-style `mmap` alias (with sub-range `vkFlush`/`vkInvalidate` when non-coherent).
#[cfg(all(target_os = "android", target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
unsafe fn probe_dma_heap_shared_dmabuf(
    device: &ash::Device,
    fds: &ash::khr::external_memory_fd::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    queue_family: u32,
    queue: vk::Queue,
    non_coherent_atom: u64,
    shared_memory_type: u32,
    shared_coherent: bool,
) -> Result<Option<u32>, Error> {
    use std::os::fd::{AsRawFd, IntoRawFd};
    const PROBE_LEN: u64 = 64 << 10;
    if shared_memory_type >= mem_props.memory_type_count.min(32)
        || !mem_props.memory_types[shared_memory_type as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
    {
        return Ok(None);
    }
    let Ok(fd) = alloc_dma_heap_fd(PROBE_LEN) else {
        return Ok(None);
    };
    let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let buf_info = vk::BufferCreateInfo::default()
        .push_next(&mut ext_buf)
        .size(PROBE_LEN)
        .usage(floor::BUFFER_USAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let Ok(buffer) = (unsafe { device.create_buffer(&buf_info, None) }) else {
        return Ok(None);
    };
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let mut fd_props = vk::MemoryFdPropertiesKHR::default();
    if unsafe {
        fds.get_memory_fd_properties(
            vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
            fd.as_raw_fd(),
            &mut fd_props,
        )
    }
    .is_err()
    {
        unsafe { device.destroy_buffer(buffer, None) };
        return Ok(None);
    }
    let bits = req.memory_type_bits & fd_props.memory_type_bits;
    if req.size > PROBE_LEN || (bits & (1u32 << shared_memory_type)) == 0 {
        unsafe { device.destroy_buffer(buffer, None) };
        return Ok(None);
    }
    let Ok(dup) = fd.try_clone() else {
        unsafe { device.destroy_buffer(buffer, None) };
        return Ok(None);
    };
    let identity = crate::import::identity(dup.as_raw_fd());
    let dup_raw = dup.into_raw_fd();
    let mut import_info = vk::ImportMemoryFdInfoKHR::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
        .fd(dup_raw);
    let mut flags = memory::payload_flags();
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(PROBE_LEN)
        .memory_type_index(shared_memory_type)
        .push_next(&mut import_info)
        .push_next(&mut flags);
    let Ok(memory) = (unsafe { device.allocate_memory(&alloc_info, None) }) else {
        close_unimported_fd(dup_raw, identity);
        unsafe { device.destroy_buffer(buffer, None) };
        return Ok(None);
    };
    let mut ok = false;
    let mut completed = true;
    let mut sync_error: Option<Error> = None;
    if unsafe { device.bind_buffer_memory(buffer, memory, 0) }.is_ok() {
        let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let bda = unsafe { device.get_buffer_device_address(&bda_info) };
        if bda != 0 {
            if let Ok(vptr) =
                unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
            {
                let mapped = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        PROBE_LEN as usize,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED,
                        fd.as_raw_fd(),
                        0,
                    )
                };
                if mapped != libc::MAP_FAILED {
                    match unsafe {
                        probe_dma_heap_gpu_roundtrip(
                            device,
                            mem_props,
                            queue_family,
                            queue,
                            non_coherent_atom,
                            buffer,
                            memory,
                            vptr,
                            mapped,
                            PROBE_LEN,
                            shared_coherent,
                        )
                    } {
                        ProbeSync::Done(coherent) => ok = coherent,
                        ProbeSync::Failed { error, idle } => {
                            completed = idle;
                            sync_error = Some(error);
                        }
                    }
                    unsafe { libc::munmap(mapped, PROBE_LEN as usize) };
                }
                unsafe { device.unmap_memory(memory) };
            }
        }
    }
    if completed {
        unsafe {
            device.destroy_buffer(buffer, None);
            device.free_memory(memory, None);
        }
    }
    if let Some(error) = sync_error {
        return Err(error);
    }
    Ok(ok.then_some(shared_memory_type))
}

#[cfg(test)]
mod shared_dmabuf_tests {
    use super::{
        classify_dma_heap_alloc_error, probe_flush_range, probe_staging_memory_type, Error,
        SharedDmaBuf,
    };
    use ash::vk;

    #[test]
    fn shared_dmabuf_reports_memory_type() {
        assert_eq!(SharedDmaBuf::Export(1).memory_type(), 1);
        assert_eq!(SharedDmaBuf::DmaHeapImport(2).memory_type(), 2);
    }

    #[test]
    fn classify_enomem_maps_to_out_of_host_memory() {
        let oom = std::io::Error::from(std::io::ErrorKind::OutOfMemory);
        assert!(matches!(
            classify_dma_heap_alloc_error(oom),
            Error::Vulkan {
                result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                ..
            }
        ));
        #[cfg(unix)]
        {
            let enomem = std::io::Error::from_raw_os_error(libc::ENOMEM);
            assert!(matches!(
                classify_dma_heap_alloc_error(enomem),
                Error::Vulkan {
                    result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                    ..
                }
            ));
        }
        let other = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        assert!(matches!(
            classify_dma_heap_alloc_error(other),
            Error::Vulkan {
                result: vk::Result::ERROR_INVALID_EXTERNAL_HANDLE,
                ..
            }
        ));
    }

    #[test]
    fn probe_staging_prefers_coherent_host_visible() {
        let mut props = vk::PhysicalDeviceMemoryProperties::default();
        props.memory_type_count = 3;
        props.memory_types[0].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        props.memory_types[1].property_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED;
        props.memory_types[2].property_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        assert_eq!(probe_staging_memory_type(&props, 0b111), Some((2, true)));
        assert_eq!(probe_staging_memory_type(&props, 0b011), Some((1, false)));
        assert_eq!(probe_staging_memory_type(&props, 0b001), None);
    }

    #[test]
    fn probe_flush_range_aligns_to_atom_or_whole_size() {
        let r1 = probe_flush_range(vk::DeviceMemory::null(), 32 << 10, 4096, 64 << 10, 64);
        assert_eq!((r1.offset, r1.size), (32 << 10, 4096));
        let r2 = probe_flush_range(vk::DeviceMemory::null(), 32 << 10, 4096, 64 << 10, 65536);
        assert_eq!((r2.offset, r2.size), (0, vk::WHOLE_SIZE));
    }

    #[cfg(unix)]
    #[test]
    fn close_unimported_fd_closes_same_file_and_spares_reused_fd() {
        use super::close_unimported_fd;
        use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
        let make_pipe = || -> (OwnedFd, OwnedFd) {
            let mut fds = [0 as libc::c_int; 2];
            // SAFETY: valid 2-int output array.
            assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
            // SAFETY: pipe succeeded and returned two owned fds.
            unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) }
        };
        let (r1, _w1) = make_pipe();
        let dup1 = r1.try_clone().expect("dup1");
        let id1 = crate::import::identity(dup1.as_raw_fd());
        let raw1 = dup1.into_raw_fd();
        close_unimported_fd(raw1, id1);
        // SAFETY: checking whether `raw1` was closed.
        assert_eq!(unsafe { libc::fcntl(raw1, libc::F_GETFD) }, -1);

        let (r2, _w2) = make_pipe();
        let (r3, _w3) = make_pipe();
        let dup2_src = r2.try_clone().expect("dup2_src");
        let id2 = crate::import::identity(dup2_src.as_raw_fd());
        let raw2 = dup2_src.into_raw_fd();
        let id3 = crate::import::identity(r3.as_raw_fd());
        assert_ne!(id2, id3);
        // SAFETY: simulate driver closing `raw2` and another thread reusing the number for `r3`.
        assert_eq!(unsafe { libc::dup2(r3.as_raw_fd(), raw2) }, raw2);
        close_unimported_fd(raw2, id2);
        assert_eq!(crate::import::identity(raw2), id3);
        // SAFETY: `raw2` still holds the dup of `r3` owned by this test.
        drop(unsafe { OwnedFd::from_raw_fd(raw2) });
    }
}
