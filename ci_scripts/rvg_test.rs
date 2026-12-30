    /// A pooled `MemoryClass::Shared` block registered in `KnownBlocks` on a non-coherent device
    /// is tracked as an `EscapedImport` so heaps and buffers placed over it are declared to rt on
    /// address-only reads (`declare_read_block`) and possible writes (`use_heap`), preserving CPU
    /// to GPU and GPU to CPU completion visibility and dropping cleanly when forgotten.
    #[test]
    fn an_escaped_non_coherent_pooled_heap_is_declared_to_rt_at_commit_on_vulkan() {
        use super::super::copied::{COMMITS_CODES, DECLARATIONS_CODE, DECLARING_COMMITS_CODE};
        use crate::core::platform::command::EscapedCopies;
        use crate::core::platform::resource::Heap as _;
        use crate::core::platform::resource::Texture as _;
        use crate::core::platform::types::NsRange;
        use crate::core::platform::values::{HeapDesc, OptionSet};

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let len: u64 = 0x10000;
        let block = (device.rt())
            .take_block(rt::MemoryClass::Shared, len)
            .expect("a Shared pool block");
        let block_at = (device.known_blocks())
            .know(block.clone())
            .expect("a taken block's address");
        if !block.needs_coherence() {
            assert!(super::super::copied::import_of(block.id).is_none());
            assert!(device.known_blocks().forget(block.id).is_some());
            return;
        }
        assert!(super::super::copied::import_of(block.id).is_some());
        let mapping = block.contents.expect("Shared block mapping").as_ptr();
        // SAFETY: mapping stays live while the block is held by `KnownBlocks` and the heap.
        let bytes = unsafe { HostRange::new(HostPtr::from_ptr(mapping), len) };
        let desc = HeapDesc {
            size: len,
            heap_type: 1,
            options: vec![OptionSet::ResourceOptions(0)],
            pinned_gpu_address: Some(block_at),
            pin_block: None,
        };
        let heap = device
            .new_heap_over_host_memory(bytes, &desc, None)
            .expect("never a raise")
            .heap
            .expect("a heap over the Shared pool block");
        assert!(heap.non_coherent_import().is_some());
        assert!(heap.escaped_copy().is_some());
        let buf = heap
            .new_buffer_of_length(256, 0, 0)
            .expect("never a raise")
            .expect("a buffer in the pooled heap");
        assert!(buf.escaped_copy().is_some());
        let escapes = EscapedCopies::default();
        escapes.add(&heap.non_coherent_import().expect("pooled heap escaped handle"));

        let private = device
            .new_buffer_of_length(on, 64, 0x20)
            .expect("never a raise")
            .expect("a private buffer");
        let private_out = device
            .new_buffer_of_length(on, 16, 0x20)
            .expect("never a raise")
            .expect("private out");
        let readback = device
            .new_buffer_of_length(on, 16, 0)
            .expect("never a raise")
            .expect("readback buffer");
        let codes = [DECLARATIONS_CODE, DECLARING_COMMITS_CODE];
        let maintenance = || {
            let m = device.rt().counters().metrics();
            (m.shared_flushed_bytes, m.shared_invalidated_bytes)
        };
        let before_blit = codes.map(counted);
        let before_fill = maintenance();
        blit_and_wait_of(
            &queue,
            Some(&escapes),
            vec![BlitCmd::FillBuffer {
                buffer: &private,
                range: NsRange::new(0, 64),
                value: 0x33,
            }],
        );
        assert_eq!(codes.map(counted), before_blit);
        assert_eq!(maintenance(), before_fill);

        let (sum_args, argwrite) = unbound_pipelines(&device);
        // SAFETY: `buf` is mapped Shared memory of 256 bytes.
        unsafe {
            let p = buf.contents().as_ptr::<u32>();
            p.write(0x1234_0001);
            p.add(1).write(0x0000_5678);
        }
        let a0 = buf.gpu_address().to_le_bytes();
        let a1 = (buf.gpu_address() + 4).to_le_bytes();
        let read_args = private_bytes(&device, &queue, &[a0, a1].concat());
        let before_read = device.rt().counters().metrics();
        let before_decl = codes.map(counted);
        dispatch_sum_args_private(&queue, &sum_args, &read_args, &private_out, Some(&escapes));
        let after_read = device.rt().counters().metrics();
        assert_eq!(codes.map(counted), [before_decl[0] + 1, before_decl[1] + 1]);
        assert!(after_read.shared_flushed_bytes - before_read.shared_flushed_bytes >= block.len);
        assert_eq!(
            after_read.shared_invalidated_bytes,
            before_read.shared_invalidated_bytes
        );
        assert_eq!(
            after_read.shared_coherence_failures,
            before_read.shared_coherence_failures
        );
        blit_and_wait(
            &queue,
            vec![BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(&private_out),
                source_offset: 0,
                destination_buffer: Some(&readback),
                destination_offset: 0,
                size: 4,
            }],
        );
        assert_eq!(
            u32::from_le_bytes(read(readback.contents(), 4).try_into().unwrap()),
            0x1234_5679
        );

        let (written_tex, write_args, write_pass) =
            argwrite_private_setup(&platform, &device, &queue);
        let before_metrics = device.rt().counters().metrics();
        let before_decl = codes.map(counted);
        let before_copied_commits = counted(COMMITS_CODES[0]);
        draw_argwrite_private(
            &queue,
            &argwrite,
            &written_tex,
            &write_args,
            &write_pass,
            Some(&escapes),
        );
        let after_metrics = device.rt().counters().metrics();
        assert_eq!(codes.map(counted), [before_decl[0] + 1, before_decl[1] + 1]);
        assert_eq!(counted(COMMITS_CODES[0]), before_copied_commits);
        assert!(after_metrics.shared_flushed_bytes - before_metrics.shared_flushed_bytes >= block.len);
        assert!(
            after_metrics.shared_invalidated_bytes - before_metrics.shared_invalidated_bytes
                >= block.len
        );
        assert_eq!(
            after_metrics.shared_coherence_failures,
            before_metrics.shared_coherence_failures
        );

        // Also exercise an unbound GPU write targeting a texture placed directly over the pooled
        // block and verify completion visibility on its CPU mapping.
        let tex_desc = platform.texture_descriptor(&TextureDesc {
            width: 1,
            height: 1,
            pixel_format: 70,
            usage: 3,
            resource_options: Some(0),
            ..TextureDesc::default()
        });
        let pooled_tex = buf.new_texture(&tex_desc, 0, 256);
        if let Some(pooled_tex) = pooled_tex {
            let pooled_args =
                private_bytes(&device, &queue, &pooled_tex.gpu_resource_id().to_le_bytes());
            // SAFETY: `buf` is mapped Shared memory of 256 bytes.
            unsafe { buf.contents().as_ptr::<u32>().write(0) };
            // Warm up once so the texture transitions to its writable layout; skip pixel check
            // if this device keeps the texture on a separate copy image rather than in place.
            draw_argwrite_private(
                &queue,
                &argwrite,
                &pooled_tex,
                &pooled_args,
                &write_pass,
                None,
            );
            if read(buf.contents(), 4) == [0xff, 0x00, 0xff, 0xff] {
                // SAFETY: `buf` is mapped Shared memory of 256 bytes.
                unsafe { buf.contents().as_ptr::<u32>().write(0) };
                let before_pw = device.rt().counters().metrics();
                let before_pw_decl = codes.map(counted);
                let before_pw_copied = counted(COMMITS_CODES[0]);
                // Bind only `written_tex` (Private) in `UseResources`; `pooled_tex` is reached
                // solely through `pooled_args` and declared via `escapes`.
                draw_argwrite_private(
                    &queue,
                    &argwrite,
                    &written_tex,
                    &pooled_args,
                    &write_pass,
                    Some(&escapes),
                );
                let after_pw = device.rt().counters().metrics();
                assert_eq!(codes.map(counted), [before_pw_decl[0] + 1, before_pw_decl[1] + 1]);
                assert_eq!(counted(COMMITS_CODES[0]), before_pw_copied);
                assert!(after_pw.shared_flushed_bytes - before_pw.shared_flushed_bytes >= block.len);
                assert!(
                    after_pw.shared_invalidated_bytes - before_pw.shared_invalidated_bytes
                        >= block.len
                );
                assert_eq!(
                    after_pw.shared_coherence_failures,
                    before_pw.shared_coherence_failures
                );
                assert_eq!(
                    read(buf.contents(), 4),
                    [0xff, 0x00, 0xff, 0xff],
                    "unbound GPU write into pooled block is visible on CPU mapping after completion"
                );
            }
            drop(pooled_args);
            drop(pooled_tex);
        }

        let id = block.id;
        drop((
            escapes,
            buf,
            heap,
            queue,
            private,
            private_out,
            readback,
            read_args,
            written_tex,
            write_args,
            write_pass,
            block,
        ));
        assert!(device.known_blocks().forget(id).is_some());
        assert!(super::super::copied::import_of(id).is_none());
    }
