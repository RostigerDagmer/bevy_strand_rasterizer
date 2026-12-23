use bevy::{
    math::{Mat4, Vec4}, shape::Aabb3d,
    prelude::*,
    render::{extract_component::ExtractComponent, render_resource::ShaderType},
};
use bytemuck::{Pod, Zeroable};

use crate::{allocator::VirtualShaderStorageBuffer, strand_cache::StrandCacheAsset};

#[derive(Component, Reflect)]
pub struct StrandList {
    pub vertices: Vec<Vec3>,
    pub strands: Vec<Vec<u32>>,
}

#[derive(Component, Reflect)]
pub struct StrandCache {
    pub handle: Handle<StrandCacheAsset>,
}

#[derive(Component, ExtractComponent, Debug, Clone)]
#[extract_app(bevy::render::RenderApp)]
pub struct StrandGeometry {
    pub vertices: Handle<VirtualShaderStorageBuffer>,
    pub indices: Handle<VirtualShaderStorageBuffer>,
    pub meta: Handle<VirtualShaderStorageBuffer>,
    pub geos: Handle<VirtualShaderStorageBuffer>,
    pub materials: Handle<VirtualShaderStorageBuffer>,
    pub strand_count: u32,
    pub index_count: u32,
    pub max_segments_in_strand: u32,
    pub aabb: Aabb3d,
}

#[derive(Component, ExtractComponent, Debug, Clone, Copy)]
#[extract_app(bevy::render::RenderApp)]
pub struct StrandInstanceTransform {
    pub world_from_local: Mat4,
    pub local_from_world: Mat4,
}

impl Default for StrandInstanceTransform {
    fn default() -> Self {
        Self {
            world_from_local: Mat4::IDENTITY,
            local_from_world: Mat4::IDENTITY,
        }
    }
}

impl From<&GlobalTransform> for StrandInstanceTransform {
    fn from(transform: &GlobalTransform) -> Self {
        let world_from_local = transform.to_matrix();
        Self {
            world_from_local,
            local_from_world: world_from_local.inverse(),
        }
    }
}

#[derive(Component, ExtractComponent, ShaderType, Reflect, Copy, Clone, Pod, Zeroable)]
#[reflect(Component, Default)]
#[extract_app(bevy::render::RenderApp)]
#[repr(C)]
pub struct StrandMaterial {
    pub absorption_color: Vec4,
    pub specular_color: Vec4,
    pub ambient_factor: f32,
    pub ao_factor: f32,
    pub eta: f32,
    pub beta: f32,
    pub alpha: f32,
    pub shift: f32,
    pub min_radius_pixels: f32,
    pub max_radius_pixels: f32,
}

impl Default for StrandMaterial {
    fn default() -> Self {
        Self {
            absorption_color: Vec4::new(0.7, 0.7, 0.7, 0.4),
            specular_color: Vec4::new(1.0, 1.0, 1.0, 1.0),
            ambient_factor: 0.05,
            ao_factor: 0.1,
            eta: 1.55,
            beta: 0.5,
            alpha: 0.3,
            shift: 0.01,
            min_radius_pixels: 0.4,
            max_radius_pixels: 2.0,
        }
    }
}

#[derive(Component, ExtractComponent, Reflect, Copy, Clone, Pod, Zeroable, Debug)]
#[reflect(Component, Default)]
#[extract_app(bevy::render::RenderApp)]
#[repr(C)]
pub struct FroxelConfig {
    pub screen_width: u32,
    pub screen_height: u32,
    pub froxel_size_x: u32,
    pub froxel_size_y: u32,
    pub depth_slices: u32,
}
impl Default for FroxelConfig {
    fn default() -> Self {
        Self {
            screen_width: 1920,
            screen_height: 1080,
            froxel_size_x: 8,
            froxel_size_y: 8,
            depth_slices: 64,
        }
    }
}

impl FroxelConfig {
    pub fn get_num_tiles(&self) -> (u32, u32, u32) {
        let num_tiles_x = (self.screen_width + self.froxel_size_x - 1) / self.froxel_size_x;
        let num_tiles_y = (self.screen_height + self.froxel_size_y - 1) / self.froxel_size_y;

        return (
            num_tiles_x,
            num_tiles_y,
            num_tiles_x * num_tiles_y * self.depth_slices,
        );
    }
}

#[derive(Clone, Copy)]
pub struct FroxelCapacity {
    pub tiles_cap_x: u32,
    pub tiles_cap_y: u32,
    pub depth_cap: u32,
    pub tiles_capacity: u64, // use u64 to be safe
    pub packed_capacity_bytes: u64,
}

#[derive(Component, Reflect, Clone, Copy, Debug, Eq, PartialEq)]
#[reflect(Component)]
pub enum TieFroxelsToView {
    /// Raster at exactly the view resolution (AA handled analytically).
    Native,
    /// Raster at a rational multiple of the view resolution.
    ///
    /// This keeps depth-prepass reductions exactly mappable to froxel bins. For example,
    /// `Scaled { numerator: 1, denominator: 2 }` means half resolution.
    Scaled { numerator: u32, denominator: u32 },
}

#[derive(Component, Clone, Copy)]
pub struct NeedsRealloc;
