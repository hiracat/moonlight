use std::sync::Arc;
use tracing::debug;

use crate::vulkan::{VulkanContext, set_name};
use ash::vk;
pub mod image_attachments;

pub struct SwapchainResources {
    pub swapchain: vk::SwapchainKHR,
    pub swapchain_image_format: vk::SurfaceFormatKHR,
    pub swapchain_loader: ash::khr::swapchain::Device,
    // the images that are managed by the swapchain, indexed by swapchain_image_index
    pub swapchain_images: Vec<vk::Image>,
    pub swapchain_image_views: Vec<vk::ImageView>,

    pub image_extent: vk::Extent2D,

    device: Arc<ash::Device>,
}
impl Drop for SwapchainResources {
    fn drop(&mut self) {
        unsafe {
            for view in &self.swapchain_image_views {
                self.device.destroy_image_view(*view, None);
            }
            self.swapchain_loader
                .destroy_swapchain(self.swapchain, None);
        }
    }
}

impl SwapchainResources {
    pub fn create(context: &VulkanContext, old_swapchain: Option<vk::SwapchainKHR>) -> Self {
        debug!(?old_swapchain, "creating swapchain");
        let swapchain_loader = &context.swapchain_loader;

        let capabilities = unsafe {
            context
                .surface_loader
                .get_physical_device_surface_capabilities(context.physical_device, context.surface)
        }
        .unwrap();

        let window_size = if capabilities.current_extent.width != u32::MAX {
            capabilities.current_extent
        } else {
            let inner = context.window.inner_size();
            vk::Extent2D {
                width: inner.width.clamp(
                    capabilities.min_image_extent.width,
                    capabilities.max_image_extent.width,
                ),
                height: inner.height.clamp(
                    capabilities.min_image_extent.height,
                    capabilities.max_image_extent.height,
                ),
            }
        };

        let image_count = if capabilities.min_image_count == capabilities.max_image_count {
            capabilities.max_image_count
        } else {
            capabilities.min_image_count + 1
        };
        let color_subresource_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            level_count: 1,
            layer_count: 1,
            base_mip_level: 0,
            base_array_layer: 0,
        };
        let swapchain_image_formats = unsafe {
            context
                .surface_loader
                .get_physical_device_surface_formats(context.physical_device, context.surface)
                .unwrap()
        };
        let swapchain_image_format =
            SwapchainResources::choose_swapchain_format(&swapchain_image_formats).unwrap();

        let swapchain_create_info = vk::SwapchainCreateInfoKHR {
            image_usage: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST,
            surface: context.surface,
            min_image_count: image_count,
            image_sharing_mode: vk::SharingMode::EXCLUSIVE,
            image_color_space: swapchain_image_format.color_space,
            image_format: swapchain_image_format.format,
            image_extent: window_size,
            present_mode: vk::PresentModeKHR::FIFO,
            pre_transform: vk::SurfaceTransformFlagsKHR::IDENTITY,
            old_swapchain: old_swapchain.unwrap_or(vk::SwapchainKHR::null()),
            composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
            clipped: vk::TRUE,
            image_array_layers: 1,
            p_queue_family_indices: &context.queue_family_index,
            queue_family_index_count: 1,

            ..Default::default()
        };

        let swapchain = unsafe {
            swapchain_loader
                .create_swapchain(&swapchain_create_info, None)
                .unwrap()
        };
        let swapchain_images = unsafe {
            swapchain_loader
                .get_swapchain_images(swapchain)
                .expect("Failed to get Swapchain Images.")
        };
        for image in &swapchain_images {
            set_name(*image, "swapchain image");
        }

        let mut swapchain_image_views = Vec::new();
        for image in &swapchain_images {
            let swapchain_image_view = unsafe {
                context.device.create_image_view(
                    &vk::ImageViewCreateInfo {
                        format: swapchain_image_format.format,
                        image: *image,
                        view_type: vk::ImageViewType::TYPE_2D,
                        subresource_range: color_subresource_range,
                        ..Default::default()
                    },
                    None,
                )
            }
            .unwrap();
            swapchain_image_views.push(swapchain_image_view);
        }

        Self {
            device: context.device.clone(),
            image_extent: window_size,
            swapchain_loader: swapchain_loader.clone(),
            swapchain,
            swapchain_image_format,
            swapchain_images,
            swapchain_image_views,
        }
    }

    pub fn choose_swapchain_format(
        formats: &[vk::SurfaceFormatKHR],
    ) -> Option<vk::SurfaceFormatKHR> {
        let preferred_color_space = vk::ColorSpaceKHR::SRGB_NONLINEAR;
        let preferred_formats = vec![
            vk::Format::B8G8R8A8_SRGB,
            vk::Format::R8G8B8A8_SRGB,
            vk::Format::B8G8R8A8_UNORM,
            vk::Format::R8G8B8A8_UNORM,
        ];

        for available in formats {
            for format in &preferred_formats {
                if available.format == *format && available.color_space == preferred_color_space {
                    return Some(*available);
                }
            }
        }
        formats.first().copied()
    }
}

pub fn create_semaphores(device: &ash::Device, count: usize) -> Vec<vk::Semaphore> {
    let mut semaphores = Vec::with_capacity(count);
    for _ in 0..count {
        semaphores.push(unsafe {
            device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                .unwrap()
        });
    }
    semaphores
}
