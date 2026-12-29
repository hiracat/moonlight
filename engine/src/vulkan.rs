use std::{
    ffi::{CStr, CString},
    marker::PhantomData,
    ptr,
    sync::{Arc, Mutex, OnceLock},
};

use ash::vk::{self, Handle};
use gpu_allocator::{
    AllocatorDebugSettings,
    vulkan::{Allocator, AllocatorCreateDesc},
};
use tracing::{debug, error, info, trace, warn};
#[allow(deprecated)]
use winit::{
    event_loop::ActiveEventLoop,
    raw_window_handle::{HasRawDisplayHandle, HasRawWindowHandle},
    window::Window,
};

pub type SharedAllocator = Arc<Mutex<Allocator>>;
pub type QueueFamilyIndex = u32;
pub const VALIDATION_ENABLE: bool = true;

pub struct VulkanContext {
    // needs to be kept alive, dont forget is very important
    // anything that starts with ash:: and not vk:: impliments drop
    pub entry: ash::Entry,
    pub instance: Arc<ash::Instance>,
    pub device: Arc<ash::Device>,
    pub physical_device: vk::PhysicalDevice,
    pub surface_loader: ash::khr::surface::Instance,
    pub swapchain_loader: ash::khr::swapchain::Device,

    debug_messenger: vk::DebugUtilsMessengerEXT,
    debug_utils_loader: ash::ext::debug_utils::Instance,

    pub allocator: Option<SharedAllocator>,
    pub queue: vk::Queue,
    pub queue_family_index: QueueFamilyIndex,

    pub window: Arc<Window>,
    pub surface: vk::SurfaceKHR,

    pub one_time_submit_buffer: vk::CommandBuffer,
    pub one_time_submit_pool: vk::CommandPool,
}

impl VulkanContext {
    pub fn allocator(&self) -> SharedAllocator {
        self.allocator.as_ref().unwrap().clone()
    }
    pub fn init(event_loop: &ActiveEventLoop) -> Self {
        let entry = unsafe { ash::Entry::load().unwrap() };
        let window = create_window(event_loop);
        let instance = create_instance(&entry, event_loop);
        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
        let surface = unsafe {
            ash_window::create_surface(
                &entry,
                &instance,
                // idk what to do about this, i need the raw handle
                #[allow(deprecated)]
                event_loop.raw_display_handle().unwrap(),
                #[allow(deprecated)]
                window.raw_window_handle().unwrap(),
                None,
            )
            .unwrap()
        };

        //need to make this optional to put stuff inside
        let debug_utils_loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
        let mut debug_messenger = vk::DebugUtilsMessengerEXT::null();
        if VALIDATION_ENABLE {
            debug_messenger = setup_debug_utils(&debug_utils_loader);
            debug!("set up debug utility");
        }

        let required_extensions = [
            ash::vk::KHR_SWAPCHAIN_NAME,
            ash::vk::KHR_SHADER_NON_SEMANTIC_INFO_NAME,
        ];
        let (physical_device, queue_family_index) =
            create_physical_device(&instance, surface, &required_extensions);
        let (device, queue) = create_device(
            &instance,
            physical_device,
            queue_family_index,
            &required_extensions,
        );
        if VALIDATION_ENABLE {
            init_debug_utils(&instance, &device);
        }

        let memory_allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device,
            buffer_device_address: false,
            allocation_sizes: Default::default(),
            debug_settings: AllocatorDebugSettings::default(),
        })
        .unwrap();

        let pool_create_info = vk::CommandPoolCreateInfo {
            flags: vk::CommandPoolCreateFlags::empty(),
            queue_family_index,
            ..Default::default()
        };
        let one_time_command_pool =
            unsafe { device.create_command_pool(&pool_create_info, None).unwrap() };

        let alloc_info = vk::CommandBufferAllocateInfo {
            level: vk::CommandBufferLevel::PRIMARY,
            command_pool: one_time_command_pool,
            command_buffer_count: 1,
            ..Default::default()
        };
        let one_time_submit_buffer =
            unsafe { device.allocate_command_buffers(&alloc_info).unwrap()[0] };
        let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);

        Self {
            swapchain_loader,
            surface_loader,
            one_time_submit_pool: one_time_command_pool,
            one_time_submit_buffer,
            entry,
            instance: Arc::new(instance),
            device: Arc::new(device),
            physical_device,
            queue,
            queue_family_index,
            allocator: Some(Arc::new(Mutex::new(memory_allocator))),
            debug_messenger,
            debug_utils_loader,
            window,
            surface,
        }
    }
}
impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            let allocator = self.allocator.take().unwrap();
            drop(allocator);
            self.device
                .destroy_command_pool(self.one_time_submit_pool, None);
            self.device.destroy_device(None);

            self.debug_utils_loader
                .destroy_debug_utils_messenger(self.debug_messenger, None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}
pub fn create_instance(entry: &ash::Entry, event_loop: &ActiveEventLoop) -> ash::Instance {
    let engine_name = c"moonlight";
    let app_info = vk::ApplicationInfo {
        api_version: vk::make_api_version(0, 1, 3, 0),
        p_engine_name: engine_name.as_ptr(),
        ..Default::default()
    };

    #[allow(deprecated)]
    let required_instance_extensions =
        ash_window::enumerate_required_extensions(event_loop.raw_display_handle().unwrap())
            .unwrap();

    let mut instance_extensions: Vec<_> = required_instance_extensions.to_vec();
    instance_extensions.push(vk::EXT_DEBUG_UTILS_NAME.as_ptr());

    let validation_layer = c"VK_LAYER_KHRONOS_validation";
    let validation_features = [
        vk::ValidationFeatureEnableEXT::BEST_PRACTICES,
        vk::ValidationFeatureEnableEXT::GPU_ASSISTED,
        vk::ValidationFeatureEnableEXT::GPU_ASSISTED_RESERVE_BINDING_SLOT,
        vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION,
        vk::ValidationFeatureEnableEXT::DEBUG_PRINTF,
    ];
    let validation_features_info = vk::ValidationFeaturesEXT {
        enabled_validation_feature_count: validation_features.len() as u32,
        p_enabled_validation_features: validation_features.as_ptr(),
        disabled_validation_feature_count: 0,
        p_disabled_validation_features: std::ptr::null(),
        ..Default::default()
    };

    let validation_layers = if VALIDATION_ENABLE {
        vec![validation_layer.as_ptr()]
    } else {
        vec![]
    };

    let create_info = vk::InstanceCreateInfo {
        p_next: &validation_features_info as *const _ as *const std::ffi::c_void,
        p_application_info: &app_info,

        enabled_layer_count: validation_layers.len() as u32,
        pp_enabled_layer_names: validation_layers.as_ptr(),

        pp_enabled_extension_names: instance_extensions.as_ptr(),
        enabled_extension_count: instance_extensions.len() as u32,
        ..Default::default()
    };

    unsafe { entry.create_instance(&create_info, None).unwrap() }
}
pub fn setup_debug_utils(
    debug_utils_loader: &ash::ext::debug_utils::Instance,
) -> vk::DebugUtilsMessengerEXT {
    let messenger_ci = populate_debug_messenger_create_info();

    unsafe {
        debug_utils_loader
            .create_debug_utils_messenger(&messenger_ci, None)
            .expect("Debug Utils Callback")
    }
}
unsafe extern "system" fn vulkan_debug_utils_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    message_type: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT,
    _p_user_data: *mut std::ffi::c_void,
) -> vk::Bool32 {
    let kind = match message_type {
        vk::DebugUtilsMessageTypeFlagsEXT::GENERAL => "general",
        vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE => "performance",
        vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION => "validation",
        _ => "unknown",
    };
    let msg = unsafe { CStr::from_ptr((*p_callback_data).p_message) }.to_string_lossy();
    match message_severity {
        vk::DebugUtilsMessageSeverityFlagsEXT::VERBOSE => trace!(kind = kind, "{}", msg),
        vk::DebugUtilsMessageSeverityFlagsEXT::INFO => info!(kind = kind, "{}", msg),
        vk::DebugUtilsMessageSeverityFlagsEXT::WARNING => warn!(kind = kind, "{}", msg),
        _ => error!(kind = kind, "{}", msg),
    }

    vk::FALSE
}
fn populate_debug_messenger_create_info() -> vk::DebugUtilsMessengerCreateInfoEXT<'static> {
    vk::DebugUtilsMessengerCreateInfoEXT {
        s_type: vk::StructureType::DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
        p_next: ptr::null(),
        flags: vk::DebugUtilsMessengerCreateFlagsEXT::empty(),
        message_severity: vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
            | vk::DebugUtilsMessageSeverityFlagsEXT::VERBOSE
            | vk::DebugUtilsMessageSeverityFlagsEXT::INFO
            | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,

        message_type: vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
            | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE
            | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
        pfn_user_callback: Some(vulkan_debug_utils_callback),
        p_user_data: ptr::null_mut(),
        _marker: PhantomData,
    }
}
pub fn create_physical_device(
    instance: &ash::Instance,
    // TODO: should use this to test surface support but dont feel like it
    _surface: vk::SurfaceKHR,
    required_extensions: &[&CStr],
) -> (vk::PhysicalDevice, QueueFamilyIndex) {
    let physical_devices = unsafe { instance.enumerate_physical_devices().unwrap() };

    physical_devices
        .iter()
        .copied()
        // this is desctructuring, think of it as &physical_device is like a (&,physcal_device) tuple,
        // and its doing let (&,physical_device) = physical_device_reference
        // the reference matches the reference, and the name matches the underlying data
        .filter(|&physical_device| {
            let properties = unsafe {
                instance
                    .enumerate_device_extension_properties(physical_device)
                    .unwrap()
            };

            required_extensions.iter().all(|&required_name| {
                properties.iter().any(|extension_properties| {
                    *required_name == *extension_properties.extension_name_as_c_str().unwrap()
                })
            })
        })
        .filter_map(|physical_device| {
            let queue_family_properties = unsafe {
                let len =
                    instance.get_physical_device_queue_family_properties2_len(physical_device);
                let mut out = vec![vk::QueueFamilyProperties2::default(); len];

                instance.get_physical_device_queue_family_properties2(physical_device, &mut out);
                out
            };

            queue_family_properties
                .iter() // iterate over all available queues for each device
                .enumerate() // returns iterator of (index, queue_family_properties)
                .position(|(_, queue_family_properties)| {
                    queue_family_properties
                        .queue_family_properties
                        .queue_flags
                        .intersects(vk::QueueFlags::GRAPHICS)
                })
                .map(|index| (physical_device, index as u32))
        })
        .min_by_key(|(physical_device, _)| {
            let mut properties = vk::PhysicalDeviceProperties2::default();
            unsafe {
                instance.get_physical_device_properties2(*physical_device, &mut properties);
            };
            match properties.properties.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                vk::PhysicalDeviceType::CPU => 3,
                vk::PhysicalDeviceType::OTHER => 4,
                _ => 5,
            }
        })
        .expect("no qualified gpu")
}
pub fn create_device(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue_family_index: QueueFamilyIndex,
    required_extensions: &[&CStr],
) -> (ash::Device, vk::Queue) {
    let enabled_features = unsafe { instance.get_physical_device_features(physical_device) };
    let queue_create_infos = [vk::DeviceQueueCreateInfo {
        queue_family_index,
        queue_count: 1,
        p_queue_priorities: [1.0].as_ptr(),
        ..Default::default()
    }];
    let mut required_extensions: Vec<*const i8> = required_extensions
        .iter()
        .map(|cstr| cstr.as_ptr())
        .collect();
    required_extensions.push(vk::EXT_ROBUSTNESS2_NAME.as_ptr());
    let mut vulkan11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
    let mut sync2 = vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true);
    let mut dynamic_rendering =
        vk::PhysicalDeviceDynamicRenderingFeatures::default().dynamic_rendering(true);
    let mut demote = vk::PhysicalDeviceShaderDemoteToHelperInvocationFeatures::default()
        .shader_demote_to_helper_invocation(true);
    let mut robustness2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
        .robust_buffer_access2(true)
        .robust_image_access2(true)
        .null_descriptor(true);

    let create_info = vk::DeviceCreateInfo::default()
        .enabled_features(&enabled_features)
        .enabled_extension_names(&required_extensions)
        .queue_create_infos(&queue_create_infos)
        .push_next(&mut vulkan11)
        .push_next(&mut sync2)
        .push_next(&mut dynamic_rendering)
        .push_next(&mut demote)
        .push_next(&mut robustness2);

    let device = unsafe {
        instance
            .create_device(physical_device, &create_info, None)
            .unwrap()
    };
    let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

    (device, queue)
}

pub fn create_window(event_loop: &ActiveEventLoop) -> Arc<Window> {
    Arc::new(
        event_loop
            .create_window(Window::default_attributes().with_title("moonlight"))
            .expect("failed to create window"),
    )
}
pub static DEBUG_UTILS: OnceLock<ash::ext::debug_utils::Device> = OnceLock::new();
pub fn init_debug_utils(instance: &ash::Instance, device: &ash::Device) {
    let _ = DEBUG_UTILS.set(ash::ext::debug_utils::Device::new(instance, device));
}
pub fn set_name<T: Handle>(object: T, name: &str) {
    let Some(du) = DEBUG_UTILS.get() else {
        warn!("failed to set name to {}", name);
        return;
    };
    let name = CString::new(name).unwrap();
    let info = vk::DebugUtilsObjectNameInfoEXT::default()
        .object_handle(object)
        .object_name(&name);
    unsafe {
        let _ = du.set_debug_utils_object_name(&info);
    }
}
