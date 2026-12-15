use std::{cell::RefCell, path, rc::Rc};

use ash::vk;

use crate::{
    renderers::world::pipelines::{DepthStencilState, PipelineFn, VertexInputState},
    resources::VertexLayout,
};

pub struct PipelineManager {
    inner: Rc<RefCell<PipelineManagerInner>>,
}
impl PipelineManager {
    pub fn new() -> Self {
        Self {
            inner: Rc::new(RefCell::new(PipelineManagerInner::new())),
        }
    }
    pub fn graphics_pipeline(
        &self,
        name: &str,
        path: &path::Path,
        vertex_entry: &str,
        fragment_entry: &str,
        bind_fn: PipelineFn,
    ) -> PipelineBuilder {
        let decl = PipelineDeclaration {
            id: 0,
            name: name.to_owned(),
            path: path.to_owned(),
            vertex_entry: vertex_entry.to_owned(),
            fragment_entry: fragment_entry.to_owned(),
            bind_fn,
            vertex_input: None,
            depth_format: None,
            image_writes: Vec::new(),
            image_reads: Vec::new(),
        };
        PipelineBuilder {
            manager: self.inner.clone(),
            pipeline: self.inner.borrow_mut().allocate_new_pipeline(decl),
        }
    }
    pub fn compute_pipeline(
        &self,
        name: &str,
        path: &path::Path,
        entry_point: &str,
        bind_fn: PipelineFn,
    ) {
    }
}

struct PipelineBuilder {
    manager: Rc<RefCell<PipelineManagerInner>>,
    pipeline: Pipeline,
}
struct PipelineDeclaration {
    id: usize,
    name: String,
    path: path::PathBuf,
    vertex_entry: String,
    fragment_entry: String,
    bind_fn: PipelineFn,
    vertex_input: Option<VertexInputState>,
    depth_format: Option<vk::Format>,
    image_writes: Vec<ImageHandle>,
    image_reads: Vec<ImageHandle>,
}
impl PipelineBuilder {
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
        let mut manager = self.manager.borow_mut();
        manager.allocate_new_image(name, format);
        ImageHandle { idx: 0, uid: 0 }
    }
    pub fn writes(&mut self, image: ImageHandle) -> ImageHandle {
        ImageHandle { idx: 0, uid: 0 }
    }
    pub fn reads(&mut self, image: ImageHandle) {}
}

#[derive(Debug, Clone, Copy)]
struct Pipeline {
    idx: usize,
    generation: usize,
}
#[derive(Debug, Clone, Copy)]
struct ImageHandle {
    idx: usize,
    uid: usize,
}
struct PipelineManagerInner {
    pipelines: Vec<PipelineDeclaration>,
    next_uid: usize,
}
impl PipelineManagerInner {
    fn new() -> Self {
        Self {
            pipelines: Vec::new(),
            next_uid: 0,
        }
    }
    fn allocate_new_pipeline(&mut self, decl: PipelineDeclaration) -> Pipeline {
        let uid = self.allocate_uid();
        self.pipelines.push(decl);
        self.pipelines.last_mut().unwrap().id = uid;
        Pipeline {
            idx: self.pipelines.len() - 1,
            generation: uid,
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
}
struct RenderPlan {}
