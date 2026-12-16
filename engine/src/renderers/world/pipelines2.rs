use std::{cell::RefCell, collections::HashMap, path, rc::Rc, sync::Arc};

use ash::vk;

use crate::{
    ecs,
    renderers::world::{
        descriptors2::{self, BindingHandle},
        draw::PipelineJob,
        pipelines::{DepthStencilState, PipelineFn2, VertexInputState},
    },
    resources::{ResourceManager, VertexLayout},
    vulkan::SharedAllocator,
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
    pub fn begin_frame(&mut self, frame: usize) {}
    pub fn get_pipeline(&self, pipeline: Pipeline) -> vk::Pipeline {
        vk::Pipeline::null()
    }
    #[deprecated(
        note = "getting a handle is required before the closure, but should be referenced by name or some other identifier"
    )]
    pub fn forward_declare_image(
        &mut self,
        name: &str,
        format: vk::Format,
        extent: vk::Extent3D,
    ) -> ImageHandle {
        ImageHandle { idx: 0, uid: 0 }
    }

    pub fn graphics_pipeline(
        &self,
        name: &str,
        path: &path::Path,
        vertex_entry: &str,
        fragment_entry: &str,
        bind_fn: PipelineFn2,
    ) -> GraphicsPipelineBuilder {
        let decl = PipelineDeclaration {
            id: 0,
            entry: PipelineEntry::Graphics {
                vertex: vertex_entry.to_owned(),
                fragment: fragment_entry.to_owned(),
            },
            name: name.to_owned(),
            path: path.to_owned(),
            bind_fn,
            vertex_input: None,
            depth_format: None,
            image_writes: Vec::new(),
            image_reads: Vec::new(),
        };
        GraphicsPipelineBuilder {
            manager: self.inner.clone(),
            pipeline: self.inner.borrow_mut().allocate_new_pipeline(decl),
        }
    }
    pub fn bind_resources(
        &self,
        frame: usize,
        resources: &mut ResourceManager,
        pipeline: Pipeline,
        bindings: &[BindingHandle],
    ) -> (vk::PipelineLayout, Vec<vk::DescriptorSet>) {
        (vk::PipelineLayout::null(), Vec::new())
    }
    pub fn compute_pipeline(
        &self,
        name: &str,
        path: &path::Path,
        entry_point: &str,
        bind_fn: PipelineFn2,
    ) -> ComputePipelineBuilder {
        let decl = PipelineDeclaration {
            id: 0,
            entry: PipelineEntry::Compute(entry_point.to_owned()),
            name: name.to_owned(),
            path: path.to_owned(),
            bind_fn,
            vertex_input: None,
            depth_format: None,
            image_writes: Vec::new(),
            image_reads: Vec::new(),
        };
        ComputePipelineBuilder {
            manager: self.inner.clone(),
            pipeline: self.inner.borrow_mut().allocate_new_pipeline(decl),
        }
    }
    pub fn import_image(&mut self, name: &str, format: vk::Format) -> ImageHandle {
        ImageHandle { idx: 0, uid: 0 }
    }
    pub fn compile(&self) -> CompiledRenderGraph {
        CompiledRenderGraph {
            commands: Vec::new(),
        }
    }
}

enum PipelineEntry {
    Graphics { vertex: String, fragment: String },
    Compute(String),
}
struct PipelineDeclaration {
    id: usize,
    entry: PipelineEntry,
    name: String,
    path: path::PathBuf,
    bind_fn: PipelineFn2,
    vertex_input: Option<VertexInputState>,
    depth_format: Option<vk::Format>,
    image_writes: Vec<ImageHandle>,
    image_reads: Vec<ImageHandle>,
}
pub struct GraphicsPipelineBuilder {
    manager: Rc<RefCell<PipelineManagerInner>>,
    pipeline: Pipeline,
}
pub struct ComputePipelineBuilder {
    manager: Rc<RefCell<PipelineManagerInner>>,
    pipeline: Pipeline,
}
impl GraphicsPipelineBuilder {
    pub fn vertex_input<T: VertexLayout>(mut self) -> Self {
        self
    }
    pub fn depth_new(
        mut self,
        name: &str,
        format: vk::Format,
        depth_state: DepthStencilState,
    ) -> ImageHandle {
        ImageHandle { idx: 0, uid: 0 }
    }
    pub fn depth(mut self, image: ImageHandle) -> ImageHandle {
        ImageHandle { idx: 0, uid: 0 }
    }
    pub fn write_new(&mut self, name: &str, format: vk::Format) -> ImageHandle {
        let mut manager = self.manager.borrow_mut();
        manager.allocate_new_image(name, format);
        ImageHandle { idx: 0, uid: 0 }
    }
    pub fn write(&mut self, image: ImageHandle) -> ImageHandle {
        ImageHandle { idx: 0, uid: 0 }
    }
    pub fn storage_image(&mut self, image: ImageHandle) {}
    pub fn storage_image_new(&mut self, name: &str) {}
    pub fn reads(&mut self, image: ImageHandle) {}
}
impl ComputePipelineBuilder {
    pub fn storage_image_new(&mut self, name: &str) {}
    pub fn storage_image(&mut self, image: ImageHandle) {}
    pub fn custom_image(&mut self, image: ImageHandle) {}
    pub fn reads(&mut self, image: ImageHandle) {}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pipeline {
    idx: usize,
    uid: usize,
}
#[derive(Debug, Clone, Copy)]
pub struct ImageHandle {
    idx: usize,
    uid: usize,
}
struct PipelineManagerInner {
    pub pipelines: Vec<PipelineDeclaration>,
    descriptor_manager: descriptors2::DescriptorManager,
    next_uid: usize,
}
impl PipelineManagerInner {
    fn new(device: Arc<ash::Device>, allocator: SharedAllocator) -> Self {
        Self {
            pipelines: Vec::new(),
            next_uid: 0,
            descriptor_manager: descriptors2::DescriptorManager::new(device, allocator),
        }
    }
    fn allocate_new_pipeline(&mut self, decl: PipelineDeclaration) -> Pipeline {
        let uid = self.allocate_uid();
        self.pipelines.push(decl);
        self.pipelines.last_mut().unwrap().id = uid;
        Pipeline {
            idx: self.pipelines.len() - 1,
            uid,
        }
    }
    fn allocate_new_image(&mut self, name: &str, format: vk::Format) -> ImageHandle {
        let uid = self.allocate_uid();
        ImageHandle {
            idx: self.pipelines.len() - 1,
            uid,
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
                uid: pipeline.id,
            };
            let job_set = (pipeline.bind_fn)(
                world,
                resource_manager,
                &mut self.descriptor_manager,
                handle,
                extent,
            );
            jobs.insert(handle.clone(), job_set);
        }
        jobs
    }
}
enum ResourceAccess {
    Read,
    Write,
    ReadWrite,
}
struct ResourceUse {
    resource: ImageHandle,
    access: ResourceAccess,
}
struct PipelineExecution {
    pipeline: Pipeline,
    uses: Vec<ResourceUse>,
}
pub struct CompiledRenderGraph {
    commands: Vec<PipelineExecution>,
}
impl<'a> CompiledRenderGraph {
    pub fn commands(
        &self,
        frame_in_flight: usize,
        swapchain_image_index: usize,
    ) -> Vec<GraphCommand> {
        Vec::new()
    }
}
impl CompiledRenderGraph {
    pub fn global_sampler(&self) -> vk::Sampler {
        vk::Sampler::null()
    }
    pub fn get_view_from_id(&self, id: ImageHandle) -> vk::ImageView {
        vk::ImageView::null()
    }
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
    BindPipeline(vk::PipelineBindPoint, Pipeline),
}
