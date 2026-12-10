//! Test-only upload implementation for byte-for-byte checks on Vulkan.
//! Keep upload() as the default until round trips and timings pass on hardware.
//! HOST_VISIBLE mapped memory is driver-managed. This does not guarantee OS
//! page locking and must not be passed to mlock without ownership of the pages.

use super::{Buffer, Commands, Device};
use anyhow::Result;
use ash::vk;
use std::sync::{atomic::Ordering, Arc};

const SLOT: usize = 8 * 1024 * 1024;

fn stage(slot: &Buffer, bytes: &[u8]) -> Result<()> {
    slot.write(0, bytes)?;
    let pad = bytes.len().next_multiple_of(4) - bytes.len();
    if pad != 0 {
        slot.write(bytes.len(), &[0; 3][..pad])?;
    }
    Ok(())
}

impl Device {
    /// Overlap CPU preparation with a single outstanding Vulkan transfer.
    /// Return only after the last transfer completes, as upload() does.
    pub(crate) fn upload_overlapped(self: &Arc<Self>, data: &[u8]) -> Result<Arc<Buffer>> {
        if data.len() <= SLOT {
            return self.upload(data);
        }
        let destination = self.storage(data.len())?;
        let slots = [self.host(SLOT)?, self.host(SLOT)?];
        let mut commands = Commands::new(Arc::clone(self), 1)?;
        let mut chunks = data.chunks(SLOT).enumerate().peekable();
        stage(&slots[0], &data[..SLOT])?;
        while let Some((i, bytes)) = chunks.next() {
            commands.begin()?;
            // Both buffers outlive the fence. Every offset is aligned, and
            // storage() rounds up to the same four-byte boundary as stage().
            unsafe {
                self.raw.cmd_copy_buffer(
                    commands.raw,
                    slots[i % 2].raw,
                    destination.raw,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: (i * SLOT) as u64,
                        size: bytes.len().next_multiple_of(4) as u64,
                    }],
                );
            }
            commands.transfer_to_compute();
            // Never write the submitted slot until its fence has joined.
            // submit_with_host_work joins even if preparing the next slot fails.
            commands.submit_with_host_work(|| {
                if let Some((j, next)) = chunks.peek() {
                    stage(&slots[*j % 2], next)?;
                }
                Ok(())
            })?;
        }
        self.uploads.fetch_add(data.len() as u64, Ordering::Relaxed);
        Ok(destination)
    }
}

#[test]
#[ignore = "requires explicit Vulkan execution"]
fn software_vulkan_overlapped_upload_round_trip() -> Result<()> {
    assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
    let device = Device::new(&super::DeviceOptions {
        allow_software: true,
        host_memory_budget_bytes: 64 * 1024 * 1024,
        memory_budget_bytes: 64 * 1024 * 1024,
        ..Default::default()
    })?;
    let initial = (device.reserved(), device.host_reserved());
    for length in [17usize, 2 * SLOT + 3] {
        // Cross two fences, reuse the first slot and check a partial final word.
        let input: Vec<u8> = (0..length).map(|i| (i % 251) as u8).collect();
        let size = length.next_multiple_of(4);
        let uploaded = device.upload_overlapped(&input)?;
        let readback = device.host(size)?;
        let mut command = Commands::new(Arc::clone(&device), 1)?;
        command.begin()?;
        // SAFETY: both live buffers cover the aligned region. The dependency
        // orders every earlier copy on this queue before the readback.
        unsafe {
            device.raw.cmd_pipeline_barrier(
                command.raw, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
                &[], &[],
            );
            device.raw.cmd_copy_buffer(
                command.raw, uploaded.raw, readback.raw,
                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: size as u64 }],
            );
        }
        command.transfer_to_host();
        command.submit()?;
        let mut bytes = vec![0xffu8; size];
        readback.read(0, &mut bytes)?;
        assert!(bytes[..length] == input[..], "Vulkan upload changed input bytes");
        assert!(bytes[length..].iter().all(|&byte| byte == 0));
    }
    assert_eq!((device.reserved(), device.host_reserved()), initial);
    Ok(())
}
