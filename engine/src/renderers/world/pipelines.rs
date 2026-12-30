use std::collections::BTreeMap;
use std::ffi::{self, CString, c_void};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::{fs, marker};
use std::{
    path::{self, Path},
    ptr,
};

use ash::vk::{self, ShaderStageFlags};
use bytemuck::bytes_of;
use educe::Educe;
use egui::TextBuffer;
use rspirv_reflect::rspirv::dr::Instruction;
use rspirv_reflect::{self as rr, Reflection};
use ultraviolet::Vec3;

use crate::core::TerrainMap;
use crate::ecs::{Not, NotM, Opt, OptM, ReqM, World};
use crate::renderers::world::descriptors2::DescriptorManager;
use crate::renderers::world::draw::{DrawStyle, PipelineJob};
use crate::renderers::world::pipelines2::{ImageHandle, IndexBy};
use crate::renderers::world::{descriptors2, pipelines2};
use crate::resources::{
    Animated, AnimatedVertex, ResourceManager, Skybox, SsboHandle, Vertex, VertexLayout,
};
use crate::resources::{Material, Mesh};
use crate::ubo::{CameraInverseUBO, CameraUBO, MaterialUBO, MeshInfo, ModelUBO, TerrainUBO};
use crate::vulkan::{SharedAllocator, set_name};
use crate::{
    components::{Camera, Transform},
    ecs::Req,
    renderers::world::draw::DrawJob,
};
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct PipelineHandle {
    pub is_compute: bool,
    pub name: String,
    arr_index: usize,
}

#[derive(Debug, Clone)]
struct RadianceConfig {
    grid_origin: Vec3,
    // flored because uv doesnt have int vecs
    top_level_probes_x: u32,
    top_level_probes_y: u32,
    top_level_probes_z: u32,
    smallest_object_size: f32,
    cascade_count: u32,
    sqrt_ray_count: u32,
}

pub type PipelineFn = Box<
    dyn Fn(
        &mut World,
        &mut ResourceManager,
        &mut DescriptorManager,
        PipelineHandle,
        vk::Extent2D,
    ) -> PipelineJob,
>;

pub type PipelineFn2 = Box<
    dyn Fn(
        &mut World,
        &mut ResourceManager,
        &mut descriptors2::DescriptorManager,
        pipelines2::Pipeline,
        vk::Extent2D,
    ) -> PipelineJob,
>;

#[derive(Educe)]
#[educe(Debug)]
pub struct PipelineBundle {
    pub name: String,
    pub pipeline: vk::Pipeline,
    is_compute: bool,

    #[educe(Debug(ignore))]
    pub write_data_and_build_draw_jobs: PipelineFn,
    #[educe(Debug(ignore))]
    device: Arc<ash::Device>,
}
impl Drop for PipelineBundle {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
        }
    }
}
#[derive(Debug, Clone)]
pub struct RadianceMeshBuffers {
    pub position_ssbo: SsboHandle,
    pub index_ssbo: SsboHandle,
    pub mesh_infos: Vec<MeshInfo>,
}
// CREATE ALL THE ENGINES BUILTIN GRAPHICS PIPELINES(I want to extend to being able to add your
// own)
pub fn create_builtin_graphics_pipelines2(
    device: &Arc<ash::Device>,
    allocator: &SharedAllocator,
    swapchain_image_format: vk::Format,
) -> (pipelines2::PipelineManager, ImageHandle) {
    let mut pipeline_manager = pipelines2::PipelineManager::new(device, allocator);

    let final_color = pipeline_manager.import_image(
        "final image",
        swapchain_image_format,
        IndexBy::SwapchainImageIndex,
    );

    let mut static_geometry = pipeline_manager
        .graphics_pipeline(
            "static geometry",
            Path::new("shaders/geometry.spv"),
            "staticVertMain",
            "fragMain",
            Box::new(
                |world: &mut World,
                 _resource_manager: &mut ResourceManager,
                 descriptor_manager: &mut descriptors2::DescriptorManager,
                 handle: pipelines2::Pipeline,
                 _extent| {
                    let mut jobs = Vec::new();
                    let camera = world.get_resource::<Camera>().unwrap();

                    let camera_handle = descriptor_manager.request_bind(
                        handle,
                        1,
                        0,
                        descriptors2::BindingData::Uniform {
                            data: bytes_of(&CameraUBO::from(camera)).to_vec(),
                        },
                    );

                    for entity in
                        world.query::<(Req<Mesh>, Req<Transform>, Opt<Material>, Not<Animated>)>()
                    {
                        let (_entityid, (mesh, transform, material)) = entity;
                        if mesh.animated {
                            continue;
                        }
                        if let Some(material) = material
                            && material.alpha_clip.is_some()
                        {
                            continue;
                        }

                        let model_handle = descriptor_manager.request_bind(
                            handle,
                            0,
                            0,
                            descriptors2::BindingData::Uniform {
                                data: bytes_of(&ModelUBO::from(transform)).to_vec(),
                            },
                        );
                        let image_handle = descriptor_manager.request_bind(
                            handle,
                            2,
                            0,
                            descriptors2::BindingData::Texture {
                                texture: material.map(|x| x.albedo).unwrap_or_default(),
                            },
                        );

                        jobs.push(DrawJob {
                            mesh: DrawStyle::Mesh(*mesh),
                            descriptor_sets: vec![
                                model_handle,
                                camera_handle.clone(),
                                image_handle,
                            ],
                        });
                    }

                    PipelineJob::Graphics(jobs)
                },
            ),
        )
        .vertex_input::<Vertex>();

    let albedo = static_geometry.write_new("albedo", vk::Format::A2B10G10R10_UNORM_PACK32);
    let normal = static_geometry.write_new("normal", vk::Format::R16G16B16A16_SFLOAT);
    let position = static_geometry.write_new("position", vk::Format::R32G32B32A32_SFLOAT);
    let depth = static_geometry.depth_new(
        "depth",
        vk::Format::D32_SFLOAT,
        DepthStencilState::reversed_z(true),
    );

    let mut animated_geometry = pipeline_manager
        .graphics_pipeline(
            "animated geometry",
            Path::new("shaders/geometry.spv"),
            "animatedVertMain",
            "fragMain",
            Box::new(
                |world: &mut World,
                 resource_manager: &mut ResourceManager,
                 descriptor_manager: &mut descriptors2::DescriptorManager,
                 handle: pipelines2::Pipeline,
                 _extent| {
                    let mut jobs = Vec::new();
                    let camera = world.get_resource::<Camera>().unwrap();

                    let camera_handle = descriptor_manager.request_bind(
                        handle,
                        1,
                        0,
                        descriptors2::BindingData::Uniform {
                            data: bytes_of(&CameraUBO::from(camera)).to_vec(),
                        },
                    );

                    for entity in world
                        .query_mut::<(ReqM<Mesh>, ReqM<Transform>, OptM<Material>, OptM<Animated>)>(
                        )
                    {
                        let (_entityid, (mesh, transform, material, _animation)) = entity;
                        if !mesh.animated {
                            continue;
                        }
                        if let Some(material) = &material
                            && material.alpha_clip.is_some()
                        {
                            continue;
                        }

                        let model_handle = descriptor_manager.request_bind(
                            handle,
                            0,
                            0,
                            descriptors2::BindingData::Uniform {
                                data: bytes_of(&ModelUBO::from(&*transform)).to_vec(),
                            },
                        );
                        let image_handle = descriptor_manager.request_bind(
                            handle,
                            2,
                            0,
                            descriptors2::BindingData::Texture {
                                texture: material.map(|x| x.albedo).unwrap_or_default(),
                            },
                        );
                        let transform_handle = descriptor_manager.request_bind(
                            handle,
                            3,
                            0,
                            descriptors2::BindingData::Ssbo {
                                buffer: resource_manager
                                    .animation_resources
                                    .skeleton_transform_handle,
                            },
                        );
                        let normal_handle = descriptor_manager.request_bind(
                            handle,
                            3,
                            1,
                            descriptors2::BindingData::Ssbo {
                                buffer: resource_manager.animation_resources.skeleton_normal_handle,
                            },
                        );

                        jobs.push(DrawJob {
                            mesh: DrawStyle::Mesh(*mesh),
                            descriptor_sets: vec![
                                model_handle,
                                camera_handle.clone(),
                                image_handle,
                                transform_handle,
                                normal_handle,
                            ],
                        });
                    }

                    PipelineJob::Graphics(jobs)
                },
            ),
        )
        .vertex_input::<AnimatedVertex>();
    let _ = animated_geometry.write(albedo);
    let _ = animated_geometry.write(normal);
    let _ = animated_geometry.write(position);
    let _ = animated_geometry.depth(depth, DepthStencilState::reversed_z(true));

    let mut clipped_geometry = pipeline_manager
        .graphics_pipeline(
            "clipped geometry",
            Path::new("shaders/geometry.spv"),
            "staticVertMain",
            "clippedFragMain",
            Box::new(
                |world: &mut World,
                 _resource_manager: &mut ResourceManager,
                 descriptor_manager: &mut descriptors2::DescriptorManager,
                 handle: pipelines2::Pipeline,
                 _extent| {
                    let mut jobs = Vec::new();
                    let camera = world.get_resource::<Camera>().unwrap();

                    let camera_handle = descriptor_manager.request_bind(
                        handle,
                        1,
                        0,
                        descriptors2::BindingData::Uniform {
                            data: bytes_of(&CameraUBO::from(camera)).to_vec(),
                        },
                    );

                    for entity in world
                        .query_mut::<(ReqM<Mesh>, ReqM<Transform>, ReqM<Material>, NotM<Animated>)>(
                        )
                    {
                        let (_entityid, (mesh, transform, material)) = entity;
                        if material.alpha_clip.is_none() {
                            continue;
                        }

                        if mesh.animated {
                            continue;
                        }

                        let model_handle = descriptor_manager.request_bind(
                            handle,
                            0,
                            0,
                            descriptors2::BindingData::Uniform {
                                data: bytes_of(&ModelUBO::from(&*transform)).to_vec(),
                            },
                        );
                        let image_handle = descriptor_manager.request_bind(
                            handle,
                            2,
                            0,
                            descriptors2::BindingData::Texture {
                                texture: material.albedo,
                            },
                        );
                        let material_handle = descriptor_manager.request_bind(
                            handle,
                            2,
                            1,
                            descriptors2::BindingData::Uniform {
                                data: bytes_of(&Into::<MaterialUBO>::into(&*material)).to_owned(),
                            },
                        );

                        jobs.push(DrawJob {
                            mesh: DrawStyle::Mesh(*mesh),
                            descriptor_sets: vec![
                                model_handle,
                                camera_handle.clone(),
                                image_handle,
                                material_handle,
                            ],
                        });
                    }

                    PipelineJob::Graphics(jobs)
                },
            ),
        )
        .vertex_input::<Vertex>()
        .cull_mode(vk::CullModeFlags::NONE);
    let _ = clipped_geometry.write(albedo);
    let _ = clipped_geometry.write(normal);
    let _ = clipped_geometry.write(position);
    let _ = clipped_geometry.depth(depth, DepthStencilState::reversed_z(true));

    let mut terrain = pipeline_manager.graphics_pipeline(
        "terrain",
        Path::new("shaders/terrain.spv"),
        "vertMain",
        "fragMain",
        Box::new(
            |world: &mut World,
             _resource_manager: &mut ResourceManager,
             descriptor_manager: &mut descriptors2::DescriptorManager,
             handle: pipelines2::Pipeline,
             _extent| {
                let camera = world.get_resource::<Camera>().unwrap();
                let heightmap = world.get_resource::<TerrainMap>().unwrap();

                let height_map_handle = descriptor_manager.request_bind(
                    handle,
                    0,
                    0,
                    descriptors2::BindingData::Uniform {
                        data: bytes_of(&TerrainUBO::from(heightmap)).to_vec(),
                    },
                );
                let camera_handle = descriptor_manager.request_bind(
                    handle,
                    0,
                    1,
                    descriptors2::BindingData::Uniform {
                        data: bytes_of(&CameraUBO::from(camera)).to_vec(),
                    },
                );
                let height_texture_handle = descriptor_manager.request_bind(
                    handle,
                    0,
                    2,
                    descriptors2::BindingData::Texture {
                        texture: heightmap.map,
                    },
                );

                let jobs = vec![DrawJob {
                    mesh: DrawStyle::VertexCount(
                        (heightmap.resolution - 1) * (heightmap.resolution - 1) * 6,
                    ),
                    descriptor_sets: vec![height_map_handle, camera_handle, height_texture_handle],
                }];
                PipelineJob::Graphics(jobs)
            },
        ),
    );
    // shadow here to make sure that all of these happen first
    let albedo = terrain.write(albedo);
    let normal = terrain.write(normal);
    let position = terrain.write(position);
    let depth = terrain.depth(depth, DepthStencilState::reversed_z(true));

    let mut basic_pass = pipeline_manager.graphics_pipeline(
        "basic pass",
        path::Path::new("shaders/basic_pass2.spv"),
        "vertMain",
        "fragMain",
        Box::new(
            move |world: &mut World,
                  _resource_manager: &mut ResourceManager,
                  descriptor_manager: &mut descriptors2::DescriptorManager,
                  handle: pipelines2::Pipeline,
                  _extent| {
                let albedo_binding = descriptor_manager.request_bind(
                    handle,
                    0,
                    0,
                    descriptors2::BindingData::RenderGraphImage { id: albedo },
                );
                // let normal_binding = descriptor_manager.request_bind(
                //     handle,
                //     0,
                //     1,
                //     descriptors2::BindingData::RenderGraphImage { id: normal },
                // );
                // let position_binding = descriptor_manager.request_bind(
                //     handle,
                //     0,
                //     2,
                //     descriptors2::BindingData::RenderGraphImage { id: position },
                // );
                let jobs = vec![DrawJob {
                    mesh: DrawStyle::VertexCount(3),
                    descriptor_sets: vec![albedo_binding /*normal_binding, position_binding*/],
                }];
                PipelineJob::Graphics(jobs)
            },
        ),
    );
    basic_pass.reads(albedo);
    basic_pass.reads(position);
    basic_pass.reads(normal);
    let final_color = basic_pass.write(final_color);
    let mut skybox = pipeline_manager.graphics_pipeline(
        "skybox",
        Path::new("shaders/skybox.spv"),
        "vertMain",
        "fragMain",
        Box::new(
            |world: &mut World,
             _resource_manager: &mut ResourceManager,
             descriptor_manager: &mut descriptors2::DescriptorManager,
             handle: pipelines2::Pipeline,
             _extent| {
                let cubemap = *world.get_resource::<Skybox>().unwrap();
                let camera = world.get_resource::<Camera>().unwrap();

                let camera_handle = descriptor_manager.request_bind(
                    handle,
                    0,
                    0,
                    descriptors2::BindingData::Uniform {
                        data: bytes_of(&CameraInverseUBO::from(camera)).to_vec(),
                    },
                );
                let cubemap_handle = descriptor_manager.request_bind(
                    handle,
                    1,
                    0,
                    descriptors2::BindingData::Texture {
                        texture: cubemap.material.albedo,
                    },
                );

                let jobs = vec![DrawJob {
                    mesh: DrawStyle::VertexCount(3),
                    descriptor_sets: vec![camera_handle, cubemap_handle],
                }];
                PipelineJob::Graphics(jobs)
            },
        ),
    );
    skybox.reads(albedo);
    skybox.reads(position);
    skybox.reads(normal);
    skybox.reads(depth);
    skybox.write(final_color);
    skybox.depth(
        depth,
        DepthStencilState::reversed_z(false).compare(vk::CompareOp::EQUAL),
    );

    (pipeline_manager, final_color)
}

/*--------------PIPELINE CREATION HELPERS-------------
-----------------------------------------------------*/
#[derive(Clone, Debug)]
pub struct VertexInputState {
    pub vertex_binding_descriptions: Vec<vk::VertexInputBindingDescription>,
    pub vertex_attribute_descriptions: Vec<vk::VertexInputAttributeDescription>,
}
impl VertexInputState {
    pub fn none() -> Self {
        Self {
            vertex_binding_descriptions: vec![],
            vertex_attribute_descriptions: vec![],
        }
    }
    pub fn per_vertex<V: VertexLayout>() -> Self {
        Self {
            vertex_attribute_descriptions: V::get_vertex_attributes(),
            vertex_binding_descriptions: vec![vk::VertexInputBindingDescription {
                binding: 0,
                stride: std::mem::size_of::<V>() as u32,
                input_rate: vk::VertexInputRate::VERTEX,
            }],
        }
    }
}
#[derive(Clone)]
pub struct InputAssemblyState {
    pub topology: vk::PrimitiveTopology,
    pub primitive_restart_enable: bool,
}
#[derive(Clone, Debug)]
pub struct SpecalizationInfo {
    pub map_entries: Vec<vk::SpecializationMapEntry>,
    pub data: Vec<u8>,
}
#[derive(Clone)]
pub struct Viewport {
    pub viewport: Vec<vk::Viewport>,
    pub scissor: Vec<vk::Rect2D>,
}
#[derive(Clone)]
pub struct ShaderStage {
    pub module: Arc<ShaderModule>,
    pub kind: vk::ShaderStageFlags,
    //NOTE: specalization info is like compiler injected #defines, set constants to avoid
    //recompiling shader
    pub entry_point: ffi::CString,
    pub specalization_info: Option<SpecalizationInfo>,
}

pub struct ShaderModule {
    pub shader: vk::ShaderModule,
    device: Arc<ash::Device>,
}

impl Drop for ShaderModule {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_shader_module(self.shader, None);
        }
    }
}

#[derive(Clone)]
pub struct RasterState {
    pub depth_clamp_enable: bool,
    pub rasterizer_discard_enable: bool,
    pub polygon_mode: vk::PolygonMode,
    pub cull_mode: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    pub depth_bias_enable: bool,
    pub depth_bias_constant_factor: f32,
    pub depth_bias_clamp: f32,
    pub depth_bias_slope_factor: f32,
    pub line_width: f32,
}

#[derive(Clone)]
pub struct MultisampleState {
    pub rasterization_samples: vk::SampleCountFlags,
    pub sample_shading_enable: bool,
    pub min_sample_shading: f32,
    pub sample_mask: Option<u32>,
    pub alpha_to_coverage_enable: bool,
    pub alpha_to_one_enable: bool,
}

#[derive(Clone)]
pub struct ColorBlendState {
    pub logic_op: Option<vk::LogicOp>,
    pub attachments: Vec<vk::PipelineColorBlendAttachmentState>,
    pub blend_constants: [f32; 4],
}
#[derive(Clone, Default, Debug)]
pub struct DepthStencilState {
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: vk::CompareOp,
    pub depth_bounds_test_enable: bool,
    pub stencil_test_enable: bool,
    pub front: vk::StencilOpState,
    pub back: vk::StencilOpState,
    pub min_depth_bounds: f32,
    pub max_depth_bounds: f32,
}
impl DepthStencilState {
    pub fn disabled() -> Self {
        DepthStencilState {
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_op: vk::CompareOp::NEVER,
            depth_bounds_test_enable: false,
            stencil_test_enable: false,
            front: vk::StencilOpState {
                ..Default::default()
            },
            back: vk::StencilOpState {
                ..Default::default()
            },
            min_depth_bounds: 0.0,
            max_depth_bounds: 0.0,
        }
    }
    pub fn reversed_z(write: bool) -> Self {
        Self {
            depth_test_enable: true,
            depth_write_enable: write,
            depth_compare_op: vk::CompareOp::GREATER_OR_EQUAL,
            ..Self::disabled()
        }
    }
    pub fn compare(mut self, op: vk::CompareOp) -> Self {
        self.depth_compare_op = op;
        self
    }
}
pub fn opaque() -> vk::PipelineColorBlendAttachmentState {
    vk::PipelineColorBlendAttachmentState {
        blend_enable: vk::FALSE,
        color_write_mask: vk::ColorComponentFlags::RGBA,
        ..Default::default()
    }
}
pub fn additive() -> vk::PipelineColorBlendAttachmentState {
    vk::PipelineColorBlendAttachmentState {
        color_blend_op: vk::BlendOp::ADD,
        src_color_blend_factor: vk::BlendFactor::ONE,
        dst_color_blend_factor: vk::BlendFactor::ONE,
        alpha_blend_op: vk::BlendOp::MAX,
        src_alpha_blend_factor: vk::BlendFactor::ONE,
        dst_alpha_blend_factor: vk::BlendFactor::ONE,
        color_write_mask: vk::ColorComponentFlags::RGBA,
        blend_enable: vk::TRUE,
    }
}

#[derive(Clone)]
pub struct TesselationState {
    pub patch_control_points: u32,
}

#[derive(Clone)]
pub struct GraphicsPipelineDesc {
    pub vertex_input_state: VertexInputState,
    pub input_assembly: InputAssemblyState,
    pub viewport_state: Option<Viewport>,
    pub raster_state: RasterState,
    pub multisample_state: MultisampleState,
    pub depth_stencil_state: DepthStencilState,
    pub color_blend_state: ColorBlendState,
    pub dynamic_state: Vec<vk::DynamicState>,
    pub tesselation_state: Option<TesselationState>,
    pub color_attachment_formats: Vec<vk::Format>,
    pub depth_attachment_format: Option<vk::Format>,
}
impl GraphicsPipelineDesc {
    pub fn new() -> Self {
        GraphicsPipelineDesc {
            tesselation_state: None,
            viewport_state: None,
            dynamic_state: vec![vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR],
            multisample_state: MultisampleState {
                rasterization_samples: vk::SampleCountFlags::TYPE_1,
                sample_shading_enable: false,
                min_sample_shading: 0.0,
                sample_mask: None,
                alpha_to_coverage_enable: false,
                alpha_to_one_enable: false,
            },
            raster_state: RasterState {
                cull_mode: vk::CullModeFlags::BACK,
                front_face: vk::FrontFace::COUNTER_CLOCKWISE,
                line_width: 1.0,
                depth_clamp_enable: false,
                rasterizer_discard_enable: false,
                polygon_mode: vk::PolygonMode::FILL,
                depth_bias_enable: false,
                depth_bias_constant_factor: 0.0,
                depth_bias_clamp: 0.0,
                depth_bias_slope_factor: 0.0,
            },
            input_assembly: InputAssemblyState {
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                primitive_restart_enable: false,
            },
            vertex_input_state: VertexInputState::none(),
            color_blend_state: ColorBlendState {
                logic_op: None,
                attachments: vec![],
                blend_constants: [0.0; 4],
            },
            depth_stencil_state: DepthStencilState {
                depth_test_enable: false,
                depth_write_enable: false,
                ..Default::default()
            },
            depth_attachment_format: None,
            color_attachment_formats: vec![],
        }
    }
    pub fn vertex_input(mut self, v: VertexInputState) -> Self {
        self.vertex_input_state = v;
        self
    }
    pub fn depth(mut self, format: vk::Format, state: DepthStencilState) -> Self {
        self.depth_stencil_state = state;
        self.depth_attachment_format = Some(format);
        self
    }
    pub fn cull(mut self, cull: vk::CullModeFlags) -> Self {
        self.raster_state.cull_mode = cull;
        self
    }
    pub fn color_targets(mut self, formats: &[vk::Format]) -> Self {
        self.color_attachment_formats = formats.to_vec();
        self.color_blend_state.attachments = vec![opaque(); formats.len()];
        self
    }
    pub fn blend_all(mut self, b: vk::PipelineColorBlendAttachmentState) -> Self {
        self.color_blend_state.attachments.fill(b);
        self
    }
}

impl Default for GraphicsPipelineDesc {
    fn default() -> Self {
        Self::new()
    }
}

pub fn create_graphics_pipeline(
    device: &ash::Device,
    desc: &GraphicsPipelineDesc,
    shaders: &[ShaderStage],
    pipeline_layout: vk::PipelineLayout,
) -> Result<vk::Pipeline, (vk::Pipeline, vk::Result)> {
    let mut stages = Vec::new();
    for shader in shaders {
        let specalization_info =
            shader
                .specalization_info
                .as_ref()
                .map(|info| vk::SpecializationInfo {
                    map_entry_count: info.map_entries.len() as u32,
                    p_map_entries: info.map_entries.as_ptr(),
                    p_data: info.data.as_ptr() as *const c_void,
                    data_size: info.data.len(),
                    _marker: marker::PhantomData,
                });

        stages.push(vk::PipelineShaderStageCreateInfo {
            p_specialization_info: specalization_info.as_ref().map_or(ptr::null(), |info| info),
            stage: shader.kind,
            module: shader.module.shader,
            p_name: shader.entry_point.as_ptr(),
            ..Default::default()
        });
    }

    let vertex_input_state = vk::PipelineVertexInputStateCreateInfo {
        p_vertex_binding_descriptions: desc.vertex_input_state.vertex_binding_descriptions.as_ptr(),
        p_vertex_attribute_descriptions: desc
            .vertex_input_state
            .vertex_attribute_descriptions
            .as_ptr(),
        vertex_binding_description_count: desc.vertex_input_state.vertex_binding_descriptions.len()
            as u32,
        vertex_attribute_description_count: desc
            .vertex_input_state
            .vertex_attribute_descriptions
            .len() as u32,
        ..Default::default()
    };

    let input_assembly_state = vk::PipelineInputAssemblyStateCreateInfo {
        topology: desc.input_assembly.topology,
        primitive_restart_enable: desc.input_assembly.primitive_restart_enable.into(),
        ..Default::default()
    };

    let viewport_state = vk::PipelineViewportStateCreateInfo {
        p_scissors: desc
            .viewport_state
            .as_ref()
            .map_or(ptr::null(), |x| x.scissor.as_ptr()),
        p_viewports: desc
            .viewport_state
            .as_ref()
            .map_or(ptr::null(), |x| x.viewport.as_ptr()),
        scissor_count: desc
            .viewport_state
            .as_ref()
            .map_or(1, |x| x.scissor.len() as u32),
        viewport_count: desc
            .viewport_state
            .as_ref()
            .map_or(1, |x| x.viewport.len() as u32),
        ..Default::default()
    };

    let rasterization_state = vk::PipelineRasterizationStateCreateInfo {
        depth_clamp_enable: desc.raster_state.depth_clamp_enable.into(),
        rasterizer_discard_enable: desc.raster_state.rasterizer_discard_enable.into(),
        polygon_mode: desc.raster_state.polygon_mode,
        cull_mode: desc.raster_state.cull_mode,
        front_face: desc.raster_state.front_face,
        depth_bias_enable: desc.raster_state.depth_bias_enable.into(),
        depth_bias_constant_factor: desc.raster_state.depth_bias_constant_factor,
        depth_bias_clamp: desc.raster_state.depth_bias_clamp,
        depth_bias_slope_factor: desc.raster_state.depth_bias_slope_factor,
        line_width: desc.raster_state.line_width,

        ..Default::default()
    };

    let multisample_state = vk::PipelineMultisampleStateCreateInfo {
        rasterization_samples: desc.multisample_state.rasterization_samples,
        sample_shading_enable: desc.multisample_state.sample_shading_enable.into(),
        min_sample_shading: desc.multisample_state.min_sample_shading,
        p_sample_mask: desc
            .multisample_state
            .sample_mask
            .as_ref()
            .map_or(ptr::null(), |x| x),
        alpha_to_coverage_enable: desc.multisample_state.alpha_to_coverage_enable.into(),
        alpha_to_one_enable: desc.multisample_state.alpha_to_one_enable.into(),

        ..Default::default()
    };

    let color_blend_state = vk::PipelineColorBlendStateCreateInfo {
        logic_op_enable: desc.color_blend_state.logic_op.is_some().into(),
        logic_op: desc.color_blend_state.logic_op.unwrap_or(vk::LogicOp::AND),
        attachment_count: desc.color_blend_state.attachments.len() as u32,
        p_attachments: desc.color_blend_state.attachments.as_ptr(),
        blend_constants: desc.color_blend_state.blend_constants,

        ..Default::default()
    };
    let depth_stencil_state = vk::PipelineDepthStencilStateCreateInfo {
        depth_test_enable: desc.depth_stencil_state.depth_test_enable.into(),
        depth_write_enable: desc.depth_stencil_state.depth_write_enable.into(),

        depth_compare_op: desc.depth_stencil_state.depth_compare_op,
        depth_bounds_test_enable: desc.depth_stencil_state.depth_bounds_test_enable.into(),

        stencil_test_enable: desc.depth_stencil_state.stencil_test_enable.into(),
        front: desc.depth_stencil_state.front,
        back: desc.depth_stencil_state.back,

        min_depth_bounds: desc.depth_stencil_state.min_depth_bounds,
        max_depth_bounds: desc.depth_stencil_state.max_depth_bounds,

        ..Default::default()
    };
    let dynamic_state = vk::PipelineDynamicStateCreateInfo {
        dynamic_state_count: desc.dynamic_state.len() as u32,
        p_dynamic_states: desc.dynamic_state.as_ptr(),

        ..Default::default()
    };

    let tesselation_state =
        desc.tesselation_state
            .as_ref()
            .map(|x| vk::PipelineTessellationStateCreateInfo {
                patch_control_points: x.patch_control_points,

                ..Default::default()
            });
    let mut pipeline_rendering_info = vk::PipelineRenderingCreateInfo {
        color_attachment_count: desc.color_attachment_formats.len() as u32,
        p_color_attachment_formats: desc.color_attachment_formats.as_ptr(),
        depth_attachment_format: desc
            .depth_attachment_format
            .unwrap_or(vk::Format::UNDEFINED),
        ..Default::default()
    };

    let tessellation_state_info =
        tesselation_state.map(|x| vk::PipelineTessellationStateCreateInfo {
            patch_control_points: x.patch_control_points,
            ..Default::default()
        });
    let create_info = vk::GraphicsPipelineCreateInfo {
        p_stages: stages.as_ptr(),
        stage_count: stages.len() as u32,
        // How vertex data is read from the vertex buffers into the vertex shader.
        p_vertex_input_state: &vertex_input_state,
        // How vertices are arranged into primitive shapes. The default primitive shape
        // is a triangle.
        p_input_assembly_state: &input_assembly_state,
        // How primitives are transformed and clipped to fit the framebuffer. We use a
        // resizable viewport, set to draw over the entire window.
        p_viewport_state: &viewport_state,
        // How polygons are culled and converted into a raster of pixels. The default
        // value does not perform any culling.
        p_rasterization_state: &rasterization_state,
        // How multiple fragment shader samples are converted to a single pixel value.
        // The default value does not perform any multisampling.
        p_multisample_state: &multisample_state,
        // How pixel values are combined with the values already present in the
        // framebuffer. The default value overwrites the old value with the new one,
        // without any blending.
        p_color_blend_state: &color_blend_state,

        p_depth_stencil_state: &depth_stencil_state,

        // Dynamic states allows us to specify parts of the pipeline settings when
        // recording the command buffer, before we perform drawing. Here, we specify
        // that the viewport should be dynamic.
        p_dynamic_state: &dynamic_state,
        p_tessellation_state: tessellation_state_info
            .as_ref()
            .map_or(ptr::null(), |x| x as *const _),

        layout: pipeline_layout,

        // if deriving from a graphics pipeline, the index
        base_pipeline_index: 0,
        // and the handle to that pipeline
        base_pipeline_handle: vk::Pipeline::null(),
        p_next: &mut pipeline_rendering_info as *mut _ as *const c_void,
        ..Default::default()
    };

    unsafe {
        Ok(
            match device.create_graphics_pipelines(vk::PipelineCache::null(), &[create_info], None)
            {
                Ok(it) => it[0],
                Err(err) => {
                    let pipeline = err.0[0];
                    let err = err.1;
                    return Err((pipeline, err));
                }
            },
        )
    }
}

pub fn create_compute_pipeline(
    device: &ash::Device,
    shader: &ShaderStage,
    pipeline_layout: vk::PipelineLayout,
) -> Result<vk::Pipeline, (vk::Pipeline, vk::Result)> {
    let specalization_info =
        shader
            .specalization_info
            .as_ref()
            .map(|info| vk::SpecializationInfo {
                map_entry_count: info.map_entries.len() as u32,
                p_map_entries: info.map_entries.as_ptr(),
                p_data: info.data.as_ptr() as *const c_void,
                data_size: info.data.len(),
                _marker: marker::PhantomData,
            });

    let stage = vk::PipelineShaderStageCreateInfo {
        p_specialization_info: specalization_info.as_ref().map_or(ptr::null(), |info| info),
        stage: shader.kind,
        module: shader.module.shader,
        p_name: shader.entry_point.as_ptr(),
        ..Default::default()
    };

    let create_info = vk::ComputePipelineCreateInfo {
        layout: pipeline_layout,
        // if deriving from a graphics pipeline, the index
        base_pipeline_index: 0,
        // and the handle to that pipeline
        base_pipeline_handle: vk::Pipeline::null(),
        stage,
        ..Default::default()
    };

    unsafe {
        Ok(
            match device.create_compute_pipelines(vk::PipelineCache::null(), &[create_info], None) {
                Ok(it) => it[0],
                Err(err) => {
                    let pipeline = err.0[0];
                    let err = err.1;
                    return Err((pipeline, err));
                }
            },
        )
    }
}

pub struct GetPipelineDataResult(
    pub Vec<ShaderStage>,
    pub BTreeMap<u32, BTreeMap<u32, rr::DescriptorInfo>>,
    pub BTreeMap<u32, BTreeMap<u32, rr::DescriptorInfo>>,
);

pub struct GetPipelineDataSlangResult(
    pub Vec<ShaderStage>,
    pub BTreeMap<u32, BTreeMap<u32, rr::DescriptorInfo>>,
);

pub fn get_pipeline_data_slang(
    device: Arc<ash::Device>,
    shader_path: &path::Path,
    entry_names: &[&str],
) -> GetPipelineDataSlangResult {
    let (shader_code, shader_reflection) = load_path_data(shader_path);

    let module_create_info = vk::ShaderModuleCreateInfo {
        p_code: shader_code.as_ptr(),
        code_size: shader_code.len() * 4,
        ..Default::default()
    };

    let mut stages = Vec::new();

    for name in entry_names {
        tracing::trace!(
            "getting shader entry {} at {} with entry names {:?}",
            name,
            shader_path.to_string_lossy(),
            shader_reflection
                .0
                .entry_points
                .iter()
                .map(|x| get_entry_name(x).to_string_lossy().into_owned())
                .collect::<Vec<_>>()
        );
        let vertex_module = unsafe {
            device
                .create_shader_module(&module_create_info, None)
                .unwrap()
        };
        let stage = ShaderStage {
            module: Arc::new(ShaderModule {
                shader: vertex_module,
                device: device.clone(),
            }),
            kind: get_shader_kind(&shader_reflection, name),
            entry_point: CString::from_str(name).unwrap(),
            specalization_info: None,
        };
        stages.push(stage);
    }
    let stage_descriptor_sets = shader_reflection.get_descriptor_sets().unwrap();

    GetPipelineDataSlangResult(stages, stage_descriptor_sets)
}

/*-------------------SHADER REFLECTION----------------
-----------------------------------------------------*/
const ASM_ENTRY_POINT_EXECUTION_MODEL_IDX: usize = 0;
const ASM_ENTRY_POINT_NAME_IDX: usize = 2;
pub fn create_pipeline_layout_from_slang(
    device: Arc<ash::Device>,
    path: &path::Path,
    vertex_entry: &str,
    fragment_entry: &str,
) -> (
    Vec<ShaderStage>,
    vk::PipelineLayout,
    Vec<vk::DescriptorSetLayout>,
) {
    let (code, reflection) = load_path_data(path);

    assert_eq!(
        reflection.0.entry_points.len(),
        2,
        "only single shaders with vertex + fragment are supported"
    );

    let module_create_info = vk::ShaderModuleCreateInfo {
        p_code: code.as_ptr(),
        code_size: code.len() * 4,
        ..Default::default()
    };
    let vertex_module = unsafe {
        device
            .create_shader_module(&module_create_info, None)
            .unwrap()
    };
    let fragment_module = unsafe {
        device
            .create_shader_module(&module_create_info, None)
            .unwrap()
    };
    let vertex_stage = ShaderStage {
        module: Arc::new(ShaderModule {
            shader: vertex_module,
            device: device.clone(),
        }),
        kind: ShaderStageFlags::VERTEX,
        entry_point: CString::from_str(vertex_entry).unwrap(),
        specalization_info: None,
    };

    let fragment_stage = ShaderStage {
        module: Arc::new(ShaderModule {
            shader: fragment_module,
            device: device.clone(),
        }),
        kind: ShaderStageFlags::FRAGMENT,
        entry_point: CString::from_str(fragment_entry).unwrap(),
        specalization_info: None,
    };

    let descriptor_sets = reflection.get_descriptor_sets().unwrap();
    let max_set = *descriptor_sets.keys().max().unwrap_or(&0);
    //NOTE: CREATE SET LAYOUT PER SET IN THE FILE
    let mut set_layouts = Vec::new();
    for set_index in 0..=max_set {
        let mut bindings = Vec::new();
        let shader_bindings = descriptor_sets.get(&set_index);

        let max_binding = {
            let max = shader_bindings.and_then(|x| x.keys().max());
            assert!(max.is_some());
            *max.unwrap_or(&0)
        };

        for binding_index in 0..=max_binding {
            let binding_info = shader_bindings.and_then(|x| x.get(&binding_index));

            if binding_info.is_none() {
                continue;
            }

            let mut accumulated_binding = vk::DescriptorSetLayoutBinding {
                stage_flags: vk::ShaderStageFlags::empty(),
                binding: binding_index,
                descriptor_type: vk::DescriptorType::from_raw(0),
                descriptor_count: 0,
                p_immutable_samplers: ptr::null(),
                ..Default::default()
            };

            if let Some(info) = binding_info {
                accumulated_binding = vk::DescriptorSetLayoutBinding {
                    descriptor_count: match info.binding_count {
                        rspirv_reflect::BindingCount::One => 1,
                        rspirv_reflect::BindingCount::StaticSized(x) => x as u32,
                        rspirv_reflect::BindingCount::Unbounded => 1024,
                    },
                    stage_flags: vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::VERTEX,
                    descriptor_type: vk::DescriptorType::from_raw(info.ty.0 as i32),
                    ..accumulated_binding
                }
            }
            bindings.push(accumulated_binding);
        }

        let set_layout_create_info = vk::DescriptorSetLayoutCreateInfo {
            p_bindings: bindings.as_ptr(),
            binding_count: bindings.len() as u32,
            ..Default::default()
        };
        let set_layout = unsafe {
            device
                .create_descriptor_set_layout(&set_layout_create_info, None)
                .unwrap()
        };
        set_name(set_layout, &path.to_string_lossy());
        set_layouts.push(set_layout);
    }
    let mut push_constant_ranges = Vec::new();

    // PERF: better to make them
    // not overlap if posslbe tho later
    if let Some(range) = reflection.get_push_constant_range().unwrap() {
        let range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            size: range.size,
            offset: range.offset,
        };
        push_constant_ranges.push(range);
    }

    // NOTE: per shader, and can overlap between vert and frag so is fine,
    let pipeline_layout_create_info = vk::PipelineLayoutCreateInfo {
        set_layout_count: set_layouts.len() as u32,
        p_set_layouts: set_layouts.as_ptr(),
        push_constant_range_count: push_constant_ranges.len() as u32,
        p_push_constant_ranges: push_constant_ranges.as_ptr(),

        ..Default::default()
    };
    let pipeline_layout = unsafe {
        device
            .create_pipeline_layout(&pipeline_layout_create_info, None)
            .unwrap()
    };

    (
        vec![vertex_stage, fragment_stage],
        pipeline_layout,
        set_layouts,
    )
}

fn load_path_data(path: &path::Path) -> (Vec<u32>, Reflection) {
    let out_dir = PathBuf::from(env!("OUT_DIR"));
    let bytes = fs::read(out_dir.join(path))
        .unwrap_or_else(|_| panic!("failed to read file: {}", path.to_string_lossy().as_str()));
    let code: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let reflect_path = path.with_extension("reflect.spv");
    let reflect_bytes = fs::read(out_dir.join(&reflect_path)).expect("failed to read reflect file");
    let reflection = rr::Reflection::new_from_spirv(&reflect_bytes).unwrap();
    (code, reflection)
}
fn get_entry_name(reflection: &Instruction) -> ffi::CString {
    let entry_point_name = reflection.operands[ASM_ENTRY_POINT_NAME_IDX].unwrap_literal_string();

    ffi::CString::new(entry_point_name).unwrap()
}
fn get_shader_kind(reflection: &Reflection, entry_name: &str) -> vk::ShaderStageFlags {
    let raw_stage = reflection
        .0
        .entry_points
        .iter()
        .find(|x| get_entry_name(x).to_string_lossy() == entry_name)
        .unwrap_or_else(|| panic!("failed to find entry point {} in shader ", entry_name))
        .operands[ASM_ENTRY_POINT_EXECUTION_MODEL_IDX]
        .unwrap_execution_model();

    vk::ShaderStageFlags::from_raw(0b1 << (raw_stage as u32))
}
