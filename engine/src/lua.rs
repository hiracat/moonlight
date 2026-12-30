use std::{any::TypeId, collections::HashMap, fs, path, sync::Arc};
use tracing::{debug, error, trace};

use mlua::AnyUserData;
use ultraviolet::{self as uv};

use crate::{
    core::{Engine, TerrainMap},
    ecs::{DynamicComponent, EntityId, EntityName, QueryInfo, World},
};

pub struct LuaVM {
    file_path: path::PathBuf,
    lua_vm: mlua::Lua,
}
impl LuaVM {
    pub fn run_script(&mut self, world: &mut World, engine: &mut Engine, entry_point: &str) {
        let _ = world;
        let _ = engine;
    }

    pub fn new(file_path: &path::Path) -> Self {
        let contents = fs::read_to_string(file_path).unwrap_or_default();

        let lua_vm = mlua::Lua::new();
        lua_vm.load(contents).exec();
        Self {
            file_path: file_path.into(),
            lua_vm,
        }
    }
}
