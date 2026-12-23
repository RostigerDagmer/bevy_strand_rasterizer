pub mod composite;
pub mod debug;
pub mod prepass;
pub mod raster;
pub mod shading;
pub mod shadows;
pub mod sim;

use bevy::{
    prelude::{Entity, World},
    render::{render_resource::TextureView, view::ViewDepthStencilTexture},
};

fn scene_depth(world: &World, view: Entity) -> Option<&TextureView> {
    world
        .get::<ViewDepthStencilTexture>(view)?
        .attachment
        .depth_stencil_views()
        .depth_only_view()
}
