use std::sync::Arc;

use ash::vk;
use educe::Educe;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme};

use crate::vulkan::{SharedAllocator, set_name};

#[derive(Educe)]
#[educe(Debug)]
pub struct Image {
    pub image: vk::Image,
    pub view: vk::ImageView,
    #[educe(Debug(ignore))]
    pub allocation: Option<ImageAllocation>,
}

pub struct ImageAllocation {
    memory: Allocation,
    device: Arc<ash::Device>,
    allocator: SharedAllocator,
}

impl Drop for Image {
    fn drop(&mut self) {
        let allocation = self.allocation.take();
        if let Some(allocation) = allocation {
            unsafe {
                allocation.device.destroy_image_view(self.view, None);
                allocation.device.destroy_image(self.image, None);
            }
            allocation
                .allocator
                .lock()
                .unwrap()
                .free(allocation.memory)
                .unwrap();
        }
    }
}

pub fn create_image(
    device: &Arc<ash::Device>,
    allocator: &SharedAllocator,
    name: &str,
    extent: vk::Extent3D,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    subresource_range: vk::ImageSubresourceRange,
) -> Image {
    let image_type = if extent.depth == 1 {
        vk::ImageType::TYPE_2D
    } else if extent.height == 1 {
        vk::ImageType::TYPE_1D
    } else {
        vk::ImageType::TYPE_3D
    };
    let create_info = vk::ImageCreateInfo {
        extent,
        format,
        usage,
        image_type,
        samples: vk::SampleCountFlags::TYPE_1,
        mip_levels: 1,
        array_layers: 1,
        ..Default::default()
    };

    let image = unsafe { device.create_image(&create_info, None).unwrap() };
    let requirements = unsafe { device.get_image_memory_requirements(image) };
    let allocation = allocator
        .lock()
        .unwrap()
        .allocate(&AllocationCreateDesc {
            requirements,
            name,
            location: gpu_allocator::MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })
        .unwrap();

    unsafe {
        device
            .bind_image_memory(image, allocation.memory(), allocation.offset())
            .unwrap();
    }
    let view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo {
                subresource_range,
                format,
                image,
                view_type: match image_type {
                    vk::ImageType::TYPE_1D => vk::ImageViewType::TYPE_1D,
                    vk::ImageType::TYPE_2D => vk::ImageViewType::TYPE_2D,
                    vk::ImageType::TYPE_3D => vk::ImageViewType::TYPE_3D,
                    _ => panic!("unknown image type: {:?}", image_type),
                },
                ..Default::default()
            },
            None,
        )
    }
    .unwrap();
    set_name(image, name);
    set_name(view, &format!("{}_view", name));

    Image {
        image,
        view,
        allocation: Some(ImageAllocation {
            memory: allocation,
            allocator: allocator.clone(),
            device: device.clone(),
        }),
    }
}
