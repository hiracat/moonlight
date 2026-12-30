use core::panic;
use std::{cell::RefCell, collections::HashMap, hash::Hash, path, rc::Rc, sync::Arc};

use ash::vk::{self};
use educe::Educe;
use tracing::{debug, info, trace};

use crate::{
    ecs,
    renderers::world::{
        descriptors2::{self, BindingHandle},
        draw::{FRAMES_IN_FLIGHT, PipelineJob},
        pipelines::{
            DepthStencilState, GraphicsPipelineDesc, PipelineFn2, VertexInputState,
            create_compute_pipeline, create_graphics_pipeline, get_pipeline_data_slang, opaque,
        },
        swapchain::image_attachments::{Image, create_image},
    },
    resources::{ResourceManager, VertexLayout},
    vulkan::{SharedAllocator, set_name},
};

pub struct PipelineManager {
    inner: Rc<RefCell<PipelineManagerInner>>,
}
impl PipelineManager {
    pub fn new(device: &Arc<ash::Device>, allocator: &SharedAllocator) -> Self {
        Self {
            inner: Rc::new(RefCell::new(PipelineManagerInner::new(
                device.clone(),
                allocator.clone(),
            ))),
        }
    }
    pub fn get_pipeline_name(&self, pipeline: Pipeline) -> String {
        self.inner.borrow().pipelines[pipeline.idx].name.clone()
    }
    pub fn image_size(&mut self, image: ImageHandle, size: ImageSize) {
        self.inner.borrow_mut().image_size(image, size);
    }
    pub fn update_all_pipelines(
        &mut self,
        world: &mut ecs::World,
        resources: &mut ResourceManager,
        frame: usize,
        extent: vk::Extent2D,
    ) -> HashMap<Pipeline, PipelineJob> {
        self.inner
            .borrow_mut()
            .update_all_pipelines(world, resources, frame, extent)
    }
    pub fn update_imported_image(
        &mut self,
        image: ImageHandle,
        i: Vec<vk::Image>,
        v: Vec<vk::ImageView>,
    ) {
        self.inner.borrow_mut().update_imported_image(image, i, v);
    }
    pub fn begin_frame(&mut self, frame: usize) {
        self.inner.borrow_mut().begin_frame(frame);
    }
    pub fn get_pipeline(&self, pipeline: Pipeline) -> vk::Pipeline {
        self.inner.borrow().get_pipeline(pipeline)
    }
    #[deprecated(
        note = "getting a handle is required before the closure, but should be referenced by name or some other identifier"
    )]
    pub fn forward_declare_image(&mut self, name: &str, format: vk::Format) -> ImageHandle {
        self.inner.borrow_mut().forward_declare_image(name, format)
    }
    pub fn bind_resources(
        &self,
        frame_in_flight: usize,
        swapchain_image_index: usize,
        compiled: &CompiledRenderGraph,
        resources: &mut ResourceManager,
        pipeline: Pipeline,
        bindings: &[BindingHandle],
    ) -> (vk::PipelineLayout, Vec<vk::DescriptorSet>) {
        let manager = &mut *self.inner.borrow_mut();
        let dm = &mut manager.descriptor_managers[frame_in_flight];
        dm.bind(
            &manager.image_resources,
            resources,
            compiled,
            pipeline,
            bindings,
            swapchain_image_index,
            frame_in_flight,
        )
    }
    fn allocate_new_uid(&self) -> usize {
        self.inner.borrow_mut().allocate_uid()
    }
    fn get_image_name(&self, image: ImageHandle) -> String {
        self.inner.borrow().get_image(image).name.clone()
    }

    pub fn graphics_pipeline(
        &mut self,
        name: &str,
        path: &path::Path,
        vertex_entry: &str,
        fragment_entry: &str,
        bind_fn: PipelineFn2,
    ) -> GraphicsPipelineBuilder {
        let decl = PipelineDeclaration {
            uid: self.allocate_new_uid(),
            entry: PipelineEntry::Graphics {
                vertex: vertex_entry.to_owned(),
                fragment: fragment_entry.to_owned(),
            },
            name: name.to_owned(),
            path: path.to_owned(),
            bind_fn,
            vertex_input: None,
            depth_state: None,
            cull_mode: None,
            image_writes: Vec::new(),
            image_reads: Vec::new(),
            pipeline: None,
            blend_all: None,
        };
        GraphicsPipelineBuilder {
            manager: self.inner.clone(),
            pipeline: self.inner.borrow_mut().allocate_new_pipeline(decl),
        }
    }
    pub fn compute_pipeline(
        &mut self,
        name: &str,
        path: &path::Path,
        entry_point: &str,
        bind_fn: PipelineFn2,
    ) -> ComputePipelineBuilder {
        let decl = PipelineDeclaration {
            uid: 0,
            entry: PipelineEntry::Compute(entry_point.to_owned()),
            name: name.to_owned(),
            path: path.to_owned(),
            bind_fn,
            vertex_input: None,
            depth_state: None,
            cull_mode: None,
            image_writes: Vec::new(),
            image_reads: Vec::new(),
            pipeline: None,
            blend_all: None,
        };
        ComputePipelineBuilder {
            manager: self.inner.clone(),
            pipeline: self.inner.borrow_mut().allocate_new_pipeline(decl),
        }
    }
    pub fn import_image(
        &mut self,
        name: &str,
        format: vk::Format,
        index_by: IndexBy,
    ) -> ImageHandle {
        self.inner.borrow_mut().import_image(name, format, index_by)
    }

    pub fn compile(
        &mut self,
        output_image: ImageHandle,
        swapchain_image_extent: vk::Extent2D,
        swapchain_image_count: usize,
    ) -> CompiledRenderGraph {
        let mut execution_order = Vec::new();

        debug!("using output image {}", self.get_image_name(output_image));
        loop {
            let mut indegrees = Vec::new();
            for (idx, pipeline) in self.inner.borrow().pipelines.iter().enumerate() {
                if execution_order.contains(&Pipeline {
                    idx,
                    uid: pipeline.uid,
                }) {
                    continue;
                };
                let dependant_pipeline = Pipeline {
                    idx,
                    uid: pipeline.uid,
                };
                let indegree_count = self
                    .inner
                    .borrow()
                    .pipelines
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, pipeline)| {
                        match execution_order.contains(&Pipeline {
                            idx,
                            uid: pipeline.uid,
                        }) {
                            false => Some(pipeline),
                            true => None,
                        }
                    })
                    .fold(0, |accumulator, possible_dependancy| {
                        let depends = depends_on(pipeline, possible_dependancy);
                        depends as u32 + accumulator
                    });

                indegrees.push((dependant_pipeline, (indegree_count, pipeline.name.clone())));
            }
            if indegrees.is_empty() {
                break;
            }
            execution_order.extend(
                indegrees
                    .into_iter()
                    .filter(|(_pipeline, indegrees)| indegrees.0 == 0)
                    .map(|(pipeline, _)| pipeline),
            );
        }
        let mut indented_order = String::new();
        for (idx, pipeline) in execution_order.iter().enumerate() {
            let mut inner = self.inner.borrow_mut();
            let name = &inner.get_pipeline_decl(*pipeline).name;
            indented_order.push_str(&format!("    {}: {}:{}\n", idx, name, pipeline.uid));
        }
        info!("pipeline execution order: \n{}", indented_order);

        let mut execs = Vec::new();
        for pipeline in execution_order {
            let mut inner = self.inner.borrow_mut();
            let decl = inner.get_pipeline_decl(pipeline);
            trace!(
                "pipeline: {} uses writes: {:?}\n reads:{:?}",
                decl.name, decl.image_writes, decl.image_reads
            );
            let mut uses = Vec::new();

            for read in &decl.image_reads {
                uses.push(*read);
            }
            for write in &decl.image_writes {
                let write_invalid = uses.iter().any(|x| {
                    let same_image = x.uid == write.uid;
                    let same_generation = x.generation == write.generation;
                    same_image && !same_generation
                });
                assert!(
                    !write_invalid,
                    "pipeline cannot read and write to the same image with different generations"
                );
                uses.push(*write);
            }
            trace!("    pipeline: calculated usage{:?}", uses);
            execs.push(PipelineExecution { pipeline, uses });
        }

        self.allocate_vulkan_resources(swapchain_image_extent, swapchain_image_count);
        let sampler_create_info = vk::SamplerCreateInfo {
            flags: vk::SamplerCreateFlags::empty(),

            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,

            mipmap_mode: vk::SamplerMipmapMode::LINEAR,

            address_mode_u: vk::SamplerAddressMode::REPEAT,
            address_mode_v: vk::SamplerAddressMode::REPEAT,
            address_mode_w: vk::SamplerAddressMode::REPEAT,

            mip_lod_bias: 0.0,
            anisotropy_enable: vk::TRUE,
            max_anisotropy: 16.0,

            compare_enable: vk::FALSE,
            compare_op: vk::CompareOp::ALWAYS,

            min_lod: 0.0,
            max_lod: vk::LOD_CLAMP_NONE, // or the max mip level of your texture

            border_color: vk::BorderColor::INT_OPAQUE_BLACK,
            unnormalized_coordinates: vk::FALSE,

            ..Default::default()
        };
        let sampler = unsafe {
            self.inner
                .borrow()
                .device
                .create_sampler(&sampler_create_info, None)
        }
        .unwrap();
        CompiledRenderGraph {
            execs,
            manager: self.inner.clone(),
            global_sampler: sampler,
        }
    }
    fn allocate_vulkan_resources(
        &mut self,
        swapchain_image_extent: vk::Extent2D,
        swapchain_image_count: usize,
    ) {
        let mut pipelines = Vec::new();
        let manager = &mut *self.inner.borrow_mut();
        for i in 0..manager.pipelines.len() {
            let pipeline_handle = Pipeline {
                idx: i,
                uid: manager.pipelines[i].uid,
            };
            let desc = manager.calculate_graphics_pipeline_desc(pipeline_handle);
            let shader_data = get_pipeline_data_slang(
                manager.device.clone(),
                &manager.pipelines[i].path,
                &manager.pipelines[i].entry.to_vec(),
            );

            match manager.pipelines[i].entry {
                PipelineEntry::Graphics { .. } => {
                    let pipeline_layout = manager.descriptor_managers[0]
                        .add_graphics_pipeline(pipeline_handle, shader_data.1.clone());
                    for dm in manager.descriptor_managers.iter_mut().skip(1) {
                        dm.add_graphics_pipeline(pipeline_handle, shader_data.1.clone());
                    }
                    pipelines.push((
                        pipeline_handle,
                        create_graphics_pipeline(
                            &manager.device,
                            &desc,
                            &shader_data.0,
                            pipeline_layout,
                        )
                        .unwrap(),
                    ));
                    set_name(pipelines.last().unwrap().1, &manager.pipelines[i].name);
                }
                PipelineEntry::Compute(_) => {
                    let pipeline_layout = manager.descriptor_managers[0]
                        .add_compute_pipeline(pipeline_handle, shader_data.1.clone());
                    for dm in manager.descriptor_managers.iter_mut().skip(1) {
                        dm.add_compute_pipeline(pipeline_handle, shader_data.1.clone());
                    }

                    pipelines.push((
                        pipeline_handle,
                        create_compute_pipeline(
                            &manager.device,
                            &shader_data.0[0],
                            pipeline_layout,
                        )
                        .unwrap(),
                    ));
                    set_name(pipelines.last().unwrap().1, &manager.pipelines[i].name);
                }
            }
        }
        let backing_resources = &mut manager.image_resources;
        let images = &manager.images;
        let device = &manager.device;
        let allocator = &manager.allocator;

        for image in images {
            if image.imported {
                continue;
            }
            let mut backing_images = Vec::new();
            for i in 0..image.index_by.to_count(swapchain_image_count) {
                let vk_image = create_image(
                    device,
                    allocator,
                    &image.name,
                    image.size.to_extent(swapchain_image_extent),
                    image.format,
                    image.usage,
                    vk::ImageSubresourceRange {
                        aspect_mask: image.aspect,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                );
                set_name(vk_image.image, &format!("{}: {}", image.name, i));
                //TODO: this needs to account for stencil
                let aspect_flags = if is_depth_format(image.format) {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::COLOR
                };
                let backing_image = BackingImage {
                    last_stage: vk::PipelineStageFlags2::NONE,
                    last_access: vk::AccessFlags2::NONE,
                    image: vk_image,
                    layout: vk::ImageLayout::UNDEFINED,
                    last_written_frame: usize::MAX,
                    aspect_flags,
                };
                backing_images.push(backing_image);
            }
            backing_resources.insert(
                image.uid,
                ImageResource {
                    index_by: image.index_by,
                    backing: backing_images,
                },
            );
        }
        for pipeline in pipelines {
            manager.pipelines[pipeline.0.idx].pipeline = Some(pipeline.1);
        }
    }

    pub fn update_sized_images(
        &self,
        swapchain_image_extent: vk::Extent2D,
        swapchain_image_count: usize,
    ) {
        let manager = &mut *self.inner.borrow_mut();
        let device = manager.device.clone();
        let allocator = manager.allocator.clone();
        for image in &manager.images {
            for i in 0..image.index_by.to_count(swapchain_image_count) {
                match image.size {
                    ImageSize::Fixed(_) => (),
                    ImageSize::Swapchain | ImageSize::Calculated(_) => {
                        let vk_image = create_image(
                            &device,
                            &allocator,
                            &image.name,
                            image.size.to_extent(swapchain_image_extent),
                            image.format,
                            image.usage,
                            vk::ImageSubresourceRange {
                                aspect_mask: image.aspect,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            },
                        );
                        set_name(vk_image.image, &format!("{}: {}", image.name, i));
                        let image_resource = manager.image_resources.get_mut(&image.uid).unwrap();
                        // the other image will be dropped and cleaned up
                        let image = &mut image_resource.backing[i];
                        image.image = vk_image;
                        image.layout = vk::ImageLayout::UNDEFINED;
                        image.last_access = vk::AccessFlags2::NONE;
                        image.last_written_frame = usize::MAX;
                        image.last_stage = vk::PipelineStageFlags2::NONE;
                    }
                }
            }
        }
    }
}

fn depends_on(pipeline: &PipelineDeclaration, possible_dependancy: &PipelineDeclaration) -> bool {
    if possible_dependancy.uid == pipeline.uid {
        return false;
    }
    possible_dependancy
        .image_writes
        .iter()
        .any(|before_writes| {
            pipeline.image_reads.iter().any(|this_reads| {
                this_reads.uid == before_writes.uid
                    && before_writes.generation < this_reads.generation
            })
        })
}

#[derive(Debug)]
enum PipelineEntry {
    Graphics { vertex: String, fragment: String },
    Compute(String),
}
impl PipelineEntry {
    fn to_vec(&self) -> Vec<&str> {
        match self {
            PipelineEntry::Graphics { vertex, fragment } => vec![vertex, fragment],
            PipelineEntry::Compute(main) => vec![main],
        }
    }
}
#[derive(Educe)]
#[educe(Debug)]
struct PipelineDeclaration {
    uid: usize,
    entry: PipelineEntry,
    name: String,
    path: path::PathBuf,
    #[educe(Debug(ignore))]
    bind_fn: PipelineFn2,
    vertex_input: Option<VertexInputState>,
    depth_state: Option<DepthStencilState>,
    cull_mode: Option<vk::CullModeFlags>,
    blend_all: Option<vk::PipelineColorBlendAttachmentState>,
    image_writes: Vec<ImageHandle>,
    image_reads: Vec<ImageHandle>,
    pipeline: Option<vk::Pipeline>,
}
pub struct GraphicsPipelineBuilder {
    manager: Rc<RefCell<PipelineManagerInner>>,
    pipeline: Pipeline,
}
pub struct ComputePipelineBuilder {
    manager: Rc<RefCell<PipelineManagerInner>>,
    pipeline: Pipeline,
}
pub enum ImageSize {
    Swapchain,
    Fixed(vk::Extent3D),
    /// takes in the size of the swapchain, and can return any extent3d
    Calculated(Box<dyn Fn(vk::Extent2D) -> vk::Extent3D>),
}
impl ImageSize {
    fn to_extent(&self, swapchaim_image_size: vk::Extent2D) -> vk::Extent3D {
        match self {
            ImageSize::Swapchain => swapchaim_image_size.into(),
            ImageSize::Fixed(extent3_d) => *extent3_d,
            ImageSize::Calculated(function) => (function)(swapchaim_image_size),
        }
    }
}
impl GraphicsPipelineBuilder {
    pub fn vertex_input<T: VertexLayout>(self) -> Self {
        self.manager
            .borrow_mut()
            .get_pipeline_decl(self.pipeline)
            .vertex_input = Some(VertexInputState::per_vertex::<T>());
        self
    }
    pub fn blend_state(self, blend_state: vk::PipelineColorBlendAttachmentState) -> Self {
        self.manager
            .borrow_mut()
            .get_pipeline_decl(self.pipeline)
            .blend_all = Some(blend_state);
        self
    }
    pub fn cull_mode(self, blend_state: vk::CullModeFlags) -> Self {
        self.manager
            .borrow_mut()
            .get_pipeline_decl(self.pipeline)
            .cull_mode = Some(blend_state);
        self
    }
    pub fn depth_new(
        self,
        name: &str,
        format: vk::Format,
        depth_state: DepthStencilState,
    ) -> ImageHandle {
        assert!(is_depth_format(format));
        let mut image = self.manager.borrow_mut().allocate_new_image(
            name,
            format,
            IndexBy::FrameInFlight,
            ImageAccess::DepthTarget,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            vk::ImageAspectFlags::DEPTH,
        );
        self.manager
            .borrow_mut()
            .get_pipeline_decl(self.pipeline)
            .image_writes
            .push(image);
        self.manager
            .borrow_mut()
            .get_pipeline_decl(self.pipeline)
            .depth_state = Some(depth_state);
        image.generation += 1;
        image
    }
    pub fn depth(self, mut image: ImageHandle, depth_state: DepthStencilState) -> ImageHandle {
        image.access_mode = ImageAccess::DepthTarget;
        self.manager.borrow_mut().images[image.idx].usage |=
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        self.manager.borrow_mut().images[image.idx].aspect |= vk::ImageAspectFlags::DEPTH;
        self.manager
            .borrow_mut()
            .get_pipeline_decl(self.pipeline)
            .image_writes
            .push(image);
        self.manager
            .borrow_mut()
            .get_pipeline_decl(self.pipeline)
            .depth_state = Some(depth_state);
        image.generation += 1;
        image
    }
    pub fn write_new(&mut self, name: &str, format: vk::Format) -> ImageHandle {
        let mut image = self.manager.borrow_mut().allocate_new_image(
            name,
            format,
            IndexBy::FrameInFlight,
            ImageAccess::ColorTarget,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        );
        self.manager
            .borrow_mut()
            .get_pipeline_decl(self.pipeline)
            .image_writes
            .push(image);
        image.generation += 1;
        image
    }
    pub fn write(&mut self, mut image: ImageHandle) -> ImageHandle {
        image.access_mode = ImageAccess::ColorTarget;
        self.manager.borrow_mut().images[image.idx].usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        self.manager.borrow_mut().images[image.idx].aspect |= vk::ImageAspectFlags::COLOR;
        self.manager
            .borrow_mut()
            .get_pipeline_decl(self.pipeline)
            .image_writes
            .push(image);
        image.generation += 1;
        image
    }
    pub fn storage_image(&mut self, mut image: ImageHandle) -> ImageHandle {
        image.access_mode = ImageAccess::StorageReadWrite;
        self.manager.borrow_mut().images[image.idx].usage |= vk::ImageUsageFlags::STORAGE;
        self.manager.borrow_mut().images[image.idx].aspect |= vk::ImageAspectFlags::COLOR;
        self.manager
            .borrow_mut()
            .get_pipeline_decl(self.pipeline)
            .image_writes
            .push(image);
        image.generation += 1;
        image
    }
    pub fn storage_image_new(&mut self, name: &str, format: vk::Format) -> ImageHandle {
        let mut image = self.manager.borrow_mut().allocate_new_image(
            name,
            format,
            IndexBy::FrameInFlight,
            ImageAccess::StorageWrite,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        );
        self.manager
            .borrow_mut()
            .get_pipeline_decl(self.pipeline)
            .image_writes
            .push(image);
        image.generation += 1;
        image
    }
    pub fn reads(&mut self, mut image: ImageHandle) {
        image.access_mode = ImageAccess::Sampled;
        self.manager.borrow_mut().images[image.idx].usage |= vk::ImageUsageFlags::SAMPLED;
        self.manager
            .borrow_mut()
            .get_pipeline_decl(self.pipeline)
            .image_reads
            .push(image);
    }
}
impl ComputePipelineBuilder {
    pub fn storage_image_new(&mut self, name: &str, format: vk::Format) -> ImageHandle {
        let mut image = self.manager.borrow_mut().allocate_new_image(
            name,
            format,
            IndexBy::FrameInFlight,
            ImageAccess::StorageWrite,
            vk::ImageUsageFlags::STORAGE,
            vk::ImageAspectFlags::COLOR,
        );
        self.manager
            .borrow_mut()
            .get_pipeline_decl(self.pipeline)
            .image_writes
            .push(image);
        image.generation += 1;
        image
    }
    pub fn storage_image(&mut self, mut image: ImageHandle) -> ImageHandle {
        image.access_mode = ImageAccess::StorageReadWrite;
        self.manager.borrow_mut().images[image.idx].usage |= vk::ImageUsageFlags::STORAGE;
        self.manager.borrow_mut().images[image.idx].aspect |= vk::ImageAspectFlags::COLOR;
        self.manager
            .borrow_mut()
            .get_pipeline_decl(self.pipeline)
            .image_writes
            .push(image);
        image.generation += 1;
        image
    }
    pub fn reads(&mut self, mut image: ImageHandle) {
        image.access_mode = ImageAccess::Sampled;
        self.manager.borrow_mut().images[image.idx].usage |= vk::ImageUsageFlags::SAMPLED;
        self.manager.borrow_mut().images[image.idx].aspect |= vk::ImageAspectFlags::COLOR;
        self.manager
            .borrow_mut()
            .get_pipeline_decl(self.pipeline)
            .image_reads
            .push(image);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pipeline {
    idx: usize,
    uid: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageHandle {
    idx: usize,
    uid: usize,
    generation: u32,
    imported: bool,
    access_mode: ImageAccess,
}
struct FullImage {
    name: String,
    uid: usize,
    format: vk::Format,
    size: ImageSize,
    index_by: IndexBy,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
    imported: bool,
}
#[derive(Debug)]
pub struct ImageResource {
    index_by: IndexBy,
    backing: Vec<BackingImage>,
}
#[derive(Debug)]
struct BackingImage {
    image: Image,
    // this will be preemptively updated, but should reflect the current guess as to its layout
    // after te current pipeline runs
    layout: vk::ImageLayout,
    last_access: vk::AccessFlags2,
    last_stage: vk::PipelineStageFlags2,
    aspect_flags: vk::ImageAspectFlags,
    // set this to a monotically increasnig counter
    // vk::AttachmentLoadOp::CLEAR, then after that it can use vk::AttachmentLoadOp::LOAD
    last_written_frame: usize,
}
#[derive(Debug, Copy, Clone)]
pub enum IndexBy {
    FrameInFlight,
    SwapchainImageIndex,
    None,
}
impl IndexBy {
    fn to_index(self, frame_in_flight: usize, swapchain_image_index: usize) -> usize {
        match self {
            IndexBy::FrameInFlight => frame_in_flight,
            IndexBy::SwapchainImageIndex => swapchain_image_index,
            IndexBy::None => 0,
        }
    }
    fn to_count(self, swapchain_image_count: usize) -> usize {
        match self {
            IndexBy::FrameInFlight => FRAMES_IN_FLIGHT,
            IndexBy::SwapchainImageIndex => swapchain_image_count,
            IndexBy::None => 1,
        }
    }
}

struct PipelineManagerInner {
    device: Arc<ash::Device>,
    allocator: SharedAllocator,
    pipelines: Vec<PipelineDeclaration>,
    images: Vec<FullImage>,
    // from uid to imported image details
    image_resources: HashMap<usize, ImageResource>,
    descriptor_managers: [descriptors2::DescriptorManager; FRAMES_IN_FLIGHT],
    next_uid: usize,
    frame_index: usize,
}
impl PipelineManagerInner {
    fn new(device: Arc<ash::Device>, allocator: SharedAllocator) -> Self {
        Self {
            device: device.clone(),
            images: Vec::new(),
            allocator: allocator.clone(),
            image_resources: HashMap::new(),
            frame_index: 0,
            pipelines: Vec::new(),
            next_uid: 0,
            descriptor_managers: std::array::from_fn(|_| {
                descriptors2::DescriptorManager::new(device.clone(), allocator.clone())
            }),
        }
    }
    fn begin_frame(&mut self, frame_in_flight: usize) {
        self.descriptor_managers[frame_in_flight].begin_frame();
    }
    fn get_pipeline(&self, pipeline: Pipeline) -> vk::Pipeline {
        let pipeline_decl = &self.pipelines[pipeline.idx];
        if pipeline_decl.uid == pipeline.uid {
            pipeline_decl.pipeline.expect("pieline should be valid")
        } else {
            panic!("attempted to get a pipeline that no longer exists");
        }
    }
    fn get_pipeline_decl(&mut self, pipeline: Pipeline) -> &mut PipelineDeclaration {
        let pipeline_decl = &mut self.pipelines[pipeline.idx];
        if pipeline_decl.uid == pipeline.uid {
            pipeline_decl
        } else {
            panic!("attempted to get a pipeline that no longer exists");
        }
    }
    fn get_image(&self, image: ImageHandle) -> &FullImage {
        let full_image = &self.images[image.idx];
        assert_eq!(
            full_image.uid, image.uid,
            "attempted to get an image that no longer exists"
        );
        full_image
    }
    fn get_image_mut(&mut self, image: ImageHandle) -> &mut FullImage {
        let full_image = &mut self.images[image.idx];
        assert_eq!(
            full_image.uid, image.uid,
            "attempted to get an image that no longer exists"
        );
        full_image
    }
    fn forward_declare_image(&mut self, name: &str, format: vk::Format) -> ImageHandle {
        self.allocate_new_image(
            name,
            format,
            IndexBy::None,
            ImageAccess::None,
            vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::empty(),
        )
    }
    fn allocate_new_pipeline(&mut self, decl: PipelineDeclaration) -> Pipeline {
        let uid = self.allocate_uid();
        self.pipelines.push(decl);
        self.pipelines.last_mut().unwrap().uid = uid;
        Pipeline {
            idx: self.pipelines.len() - 1,
            uid,
        }
    }
    pub fn image_size(&mut self, image: ImageHandle, size: ImageSize) {
        let image = self.get_image_mut(image);
        image.size = size;
    }
    // i am going through all of these functions and imlpimenting these
    // color targets dont have to be the same resulution as the swapchain
    // do i need to specify the extent for all iamges now how do i deal with this
    // i should spefify the image size via pipeline_manager.image_size(handle, sizestate)
    // otherwise it defaults to the swapchains size.
    // besides that i need to do the topological sort and other stuff too probably i dont know there
    // is much to do
    fn allocate_new_image(
        &mut self,
        name: &str,
        format: vk::Format,
        index_by: IndexBy,
        access_mode: ImageAccess,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> ImageHandle {
        let uid = self.allocate_uid();
        self.images.push(FullImage {
            name: name.to_owned(),
            uid,
            imported: false,
            format,
            size: ImageSize::Swapchain,
            index_by,
            usage,
            aspect,
        });
        ImageHandle {
            idx: self.images.len() - 1,
            generation: 0,
            uid,
            imported: false,
            access_mode,
        }
    }
    fn import_image(&mut self, name: &str, format: vk::Format, index_by: IndexBy) -> ImageHandle {
        let uid = self.allocate_uid();
        self.images.push(FullImage {
            name: name.to_owned(),
            uid,
            format,
            size: ImageSize::Swapchain,
            index_by,
            imported: true,
            usage: vk::ImageUsageFlags::TRANSFER_DST,
            aspect: vk::ImageAspectFlags::empty(),
        });
        ImageHandle {
            idx: self.images.len() - 1,
            uid,
            generation: 0,
            imported: true,
            access_mode: ImageAccess::None,
        }
    }
    fn update_imported_image(
        &mut self,
        image: ImageHandle,
        i: Vec<vk::Image>,
        v: Vec<vk::ImageView>,
    ) {
        let image = &self.images[image.idx];
        if !image.imported {
            panic!(
                "attempted to update imported images for a non imported image: {}",
                image.name
            );
        }
        let aspect_flags = if is_depth_format(image.format) {
            //TODO: need to check if the image supports stencil operations, but not important yet
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        };
        self.image_resources.insert(
            image.uid,
            ImageResource {
                index_by: IndexBy::SwapchainImageIndex,
                backing: Vec::new(),
            },
        );
        let imported_image = self.image_resources.get_mut(&image.uid).unwrap();
        for (idx, image) in i.iter().enumerate() {
            imported_image.backing.push(BackingImage {
                image: Image {
                    image: *image,
                    view: v[idx],
                    allocation: None,
                },
                last_access: vk::AccessFlags2::NONE,
                aspect_flags,
                last_stage: vk::PipelineStageFlags2::NONE,
                layout: vk::ImageLayout::UNDEFINED,
                // never equal to the current frame, so this will always be written to the next frame
                last_written_frame: usize::MAX,
            });
        }
    }
    fn allocate_uid(&mut self) -> usize {
        let uid = self.next_uid;
        self.next_uid += 1;
        uid
    }
    fn update_all_pipelines(
        &mut self,
        world: &mut ecs::World,
        resource_manager: &mut ResourceManager,
        frame_in_flight: usize,
        extent: vk::Extent2D,
    ) -> HashMap<Pipeline, PipelineJob> {
        let mut jobs: HashMap<Pipeline, PipelineJob> = HashMap::new();
        for (idx, pipeline) in self.pipelines.iter().enumerate() {
            let handle = Pipeline {
                idx,
                uid: pipeline.uid,
            };
            let job_set = (pipeline.bind_fn)(
                world,
                resource_manager,
                &mut self.descriptor_managers[frame_in_flight],
                handle,
                extent,
            );
            jobs.insert(handle, job_set);
        }
        jobs
    }
    fn calculate_graphics_pipeline_desc(&self, pipeline: Pipeline) -> GraphicsPipelineDesc {
        let decl = &self.pipelines[pipeline.idx];
        assert!(decl.uid == pipeline.uid);
        let mut color_formats = Vec::new();
        let mut depth_format = vk::Format::UNDEFINED;
        for write in &decl.image_writes {
            let full_image = &self.images[write.idx];
            if write.access_mode == ImageAccess::ColorTarget {
                color_formats.push(full_image.format);
            }
            if write.access_mode == ImageAccess::DepthTarget {
                depth_format = full_image.format;
            }
        }

        GraphicsPipelineDesc::new()
            .vertex_input(
                decl.vertex_input
                    .clone()
                    .unwrap_or(VertexInputState::none()),
            )
            .color_targets(&color_formats)
            .depth(
                depth_format,
                decl.depth_state
                    .clone()
                    .unwrap_or(DepthStencilState::disabled()),
            )
            .blend_all(opaque())
            .cull(decl.cull_mode.unwrap_or(vk::CullModeFlags::BACK))
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImageAccess {
    ColorTarget,
    DepthTarget,
    Sampled,
    StorageRead,
    StorageWrite,
    StorageReadWrite,
    None,
}
struct PipelineExecution {
    pipeline: Pipeline,
    uses: Vec<ImageHandle>,
}
pub struct CompiledRenderGraph {
    manager: Rc<RefCell<PipelineManagerInner>>,
    execs: Vec<PipelineExecution>,
    global_sampler: vk::Sampler,
}
impl CompiledRenderGraph {
    pub fn commands(
        &self,
        frame_in_flight: usize,
        swapchain_image_index: usize,
    ) -> Vec<GraphCommand> {
        let mut commands = Vec::new();
        let mut manager = self.manager.borrow_mut();
        for execution in &self.execs {
            let decl = &manager.pipelines[execution.pipeline.idx];
            let pipeline_name = decl.name.clone();
            let frame_index = manager.frame_index;

            match decl.entry {
                PipelineEntry::Graphics { .. } => {
                    let mut color_attachments = Vec::new();
                    let mut depth = vk::RenderingAttachmentInfo::default();
                    for usage in &execution.uses {
                        let dst_layout;
                        let dst_stage;
                        let dst_access;

                        let image_name = manager.get_image(*usage).name.clone();
                        let image = manager
                            .image_resources
                            .get_mut(&usage.uid)
                            .expect("should always be found");
                        let image_index = image
                            .index_by
                            .to_index(frame_in_flight, swapchain_image_index);
                        let image = &mut image.backing[image_index];
                        let image_needs_clear = image.last_written_frame != frame_index;
                        if image_needs_clear
                            && (image.aspect_flags & vk::ImageAspectFlags::DEPTH)
                                == vk::ImageAspectFlags::empty()
                        {
                            // let layout_transition = build_layout_transition(
                            //     vk::ImageLayout::GENERAL,
                            //     image,
                            //     vk::PipelineStageFlags2::CLEAR,
                            //     vk::AccessFlags2::TRANSFER_WRITE,
                            // );
                            // commands.extend(layout_transition);
                            // commands.push(GraphCommand::ClearImage {
                            //     image: image.image.image,
                            //     image_layout: vk::ImageLayout::GENERAL,
                            //     range: vk::ImageSubresourceRange {
                            //         aspect_mask: image.aspect_flags,
                            //         base_mip_level: 0,
                            //         level_count: 1,
                            //         base_array_layer: 0,
                            //         layer_count: 1,
                            //     },
                            // });
                        }

                        match usage.access_mode {
                            ImageAccess::ColorTarget => {
                                let load_op = if image_needs_clear {
                                    vk::AttachmentLoadOp::CLEAR
                                } else {
                                    vk::AttachmentLoadOp::LOAD
                                };
                                dst_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                                dst_stage = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
                                dst_access = vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                                    | vk::AccessFlags2::COLOR_ATTACHMENT_READ;
                                color_attachments.push(vk::RenderingAttachmentInfo {
                                    image_view: image.image.view,
                                    image_layout: dst_layout,
                                    load_op,
                                    store_op: vk::AttachmentStoreOp::STORE,
                                    ..Default::default()
                                });
                            }
                            ImageAccess::DepthTarget => {
                                dst_layout = vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL;
                                //PERF: i need to find some system which tracks the old accesses,
                                //and puts in the new flags smartly because if the old flag was
                                //write, then the new one needs to block on reads, instead of
                                //blocking on both
                                dst_stage = vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
                                dst_access = vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ;

                                let load_op = if image_needs_clear {
                                    vk::AttachmentLoadOp::CLEAR
                                } else {
                                    vk::AttachmentLoadOp::LOAD
                                };
                                depth = vk::RenderingAttachmentInfo {
                                    image_view: image.image.view,
                                    image_layout: dst_layout,
                                    load_op,
                                    store_op: vk::AttachmentStoreOp::STORE,
                                    ..Default::default()
                                };
                            }
                            ImageAccess::Sampled => {
                                dst_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                                //PERF: this should instead be based on where exactly the shader
                                //reads, whether in the vertex or fragment shader, top of pipe
                                //should be fine
                                dst_stage = vk::PipelineStageFlags2::ALL_GRAPHICS;
                                dst_access = vk::AccessFlags2::COLOR_ATTACHMENT_READ;
                            }
                            ImageAccess::StorageRead
                            | ImageAccess::StorageWrite
                            | ImageAccess::StorageReadWrite => {
                                dst_layout = vk::ImageLayout::GENERAL;
                                // TODO: i have absolutely no idea if this is right, read the spec
                                // but im lazy
                                dst_stage = vk::PipelineStageFlags2::TOP_OF_PIPE;
                                dst_access = vk::AccessFlags2::SHADER_STORAGE_READ
                                    | vk::AccessFlags2::SHADER_STORAGE_WRITE;
                            } // intentionally empty, descriptor
                            // manager is what binds here
                            ImageAccess::None => panic!(
                                "image:{} must eventuall have a usage, call .writes or .storage_image on pipeline {}",
                                manager.get_image(*usage).name,
                                pipeline_name
                            ),
                        }
                        let layout_transition =
                            build_layout_transition(dst_layout, image, dst_stage, dst_access);
                        if let Some(trasition) = layout_transition {
                            commands.push(trasition);
                        }
                        image.last_written_frame = frame_index;
                    }
                    commands.push(GraphCommand::BeginRendering {
                        color_attachments,
                        depth,
                    });
                    commands.push(GraphCommand::RunPipeline(
                        vk::PipelineBindPoint::GRAPHICS,
                        execution.pipeline,
                    ));
                    commands.push(GraphCommand::EndRendering);
                }
                PipelineEntry::Compute(_) => {
                    for usage in &execution.uses {
                        let image = manager
                            .image_resources
                            .get_mut(&usage.uid)
                            .expect("should always be found");
                        let image_needs_clear = image.backing[image
                            .index_by
                            .to_index(frame_in_flight, swapchain_image_index)]
                        .last_written_frame
                            != frame_index;
                        let (dst_layout, dst_stage, dst_access) = match usage.access_mode {
                            ImageAccess::ColorTarget => unreachable!(
                                "the api should not allow for color targets on compute pipelines"
                            ),
                            ImageAccess::DepthTarget => unreachable!(
                                "the api should not allow for depth targets on compute pipelines"
                            ),
                            ImageAccess::Sampled => (
                                //TODO: this is stupid, it should be read only, its a problem with the api, and would be
                                //much easier to fix with shader reflection
                                vk::ImageLayout::GENERAL,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_STORAGE_READ,
                            ),
                            //TODO: this type might not need to exist at all, i am not sure, perhaps
                            //it does for image sampler stuff but i dont think so
                            ImageAccess::StorageRead => (
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_STORAGE_READ,
                            ),
                            ImageAccess::StorageWrite => (
                                vk::ImageLayout::GENERAL,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                            ),
                            ImageAccess::StorageReadWrite => (
                                vk::ImageLayout::GENERAL,
                                vk::PipelineStageFlags2::COMPUTE_SHADER
                                    | vk::PipelineStageFlags2::CLEAR,
                                vk::AccessFlags2::SHADER_STORAGE_READ
                                    | vk::AccessFlags2::SHADER_STORAGE_WRITE
                                    | vk::AccessFlags2::TRANSFER_WRITE,
                            ),
                            ImageAccess::None => unreachable!(),
                        };
                        let layout_transition = build_layout_transition(
                            dst_layout,
                            &mut image.backing[image
                                .index_by
                                .to_index(frame_in_flight, swapchain_image_index)],
                            dst_stage,
                            dst_access,
                        );
                        if let Some(trasition) = layout_transition {
                            commands.push(trasition);
                        }
                        image.backing[image
                            .index_by
                            .to_index(frame_in_flight, swapchain_image_index)]
                        .last_written_frame = frame_index;
                    }
                    commands.push(GraphCommand::RunPipeline(
                        vk::PipelineBindPoint::COMPUTE,
                        execution.pipeline,
                    ));
                }
            }
        }
        manager.frame_index += 1;
        commands
    }
}

fn build_layout_transition(
    target_layout: vk::ImageLayout,
    image: &mut BackingImage,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) -> Option<GraphCommand> {
    let transition = if target_layout != image.layout {
        Some(GraphCommand::ImageBarrier {
            image: image.image.image,
            src_layout: image.layout,
            dst_layout: target_layout,
            src_stage: image.last_stage,
            dst_stage,
            src_access: image.last_access,
            dst_access,
            aspect_mask: image.aspect_flags,
        })
    } else {
        None
    };
    image.last_stage = dst_stage;
    image.last_access = dst_access;
    image.layout = target_layout;
    transition
}
impl CompiledRenderGraph {
    pub fn global_sampler(&self) -> vk::Sampler {
        self.global_sampler
    }
}
pub fn get_view_from_id(
    image_resources: &HashMap<usize, ImageResource>,
    id: ImageHandle,
    frame_in_flight: usize,
    swapchain_image_index: usize,
) -> Option<vk::ImageView> {
    // catch mixed up args
    assert!(frame_in_flight <= FRAMES_IN_FLIGHT);
    image_resources.get(&id.uid).map(|x| {
        let index = x.index_by.to_index(frame_in_flight, swapchain_image_index);
        x.backing[index].image.view
    })
}

pub enum GraphCommand {
    ClearImage {
        image: vk::Image,
        image_layout: vk::ImageLayout,
        range: vk::ImageSubresourceRange,
    },
    BeginRendering {
        color_attachments: Vec<vk::RenderingAttachmentInfo<'static>>,
        depth: vk::RenderingAttachmentInfo<'static>,
    },
    EndRendering,
    ImageBarrier {
        image: vk::Image,
        src_layout: vk::ImageLayout,
        dst_layout: vk::ImageLayout,
        src_stage: vk::PipelineStageFlags2,
        dst_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_access: vk::AccessFlags2,
        aspect_mask: vk::ImageAspectFlags,
    },
    RunPipeline(vk::PipelineBindPoint, Pipeline),
}
fn is_depth_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::D16_UNORM
            | vk::Format::D32_SFLOAT
            | vk::Format::D16_UNORM_S8_UINT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT
            | vk::Format::X8_D24_UNORM_PACK32
            | vk::Format::S8_UINT
    )
}
