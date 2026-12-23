use crate::StrandBindings;
use bevy::{
    ecs::world::World,
    log::*,
    pbr::{LightMeta, ViewLightsUniformOffset},
    prelude::Entity,
    render::{
        render_resource::PipelineCache,
        renderer::{RenderContext, RenderDevice, ViewQuery},
        view::{ViewUniformOffset, ViewUniforms},
    },
};
use bevy_vsms::{allocator::VirtualSurfaceRuntime, api::VirtualSurfaceKind};

use crate::pipelines::{
    prepass::StrandPrepassResources,
    raster::{
        StrandRasterizerPipeline, StrandRasterizerResources, create_strand_raster_bind_group,
        run_raster_pass,
    },
    shading::StrandShadingResources,
    shadows::{StrandShadowPipeline, create_vsms_table_bind_group},
};
use crate::resources::ComputeInvocationDims;

pub fn strand_rasterizer_pass(
    world: &World,
    view: ViewQuery<Entity>,
    mut render_context: RenderContext,
) {
    // Check if we have resources
    if !world.contains_resource::<StrandRasterizerResources>() {
        return;
    }
    let view_entity = view.entity(); // Get the entity this pass instance is running for

    let pipeline_cache = world.resource::<PipelineCache>();
    let render_device = world.resource::<RenderDevice>();
    // let shading_pipeline = world.resource::<StrandShadingPipeline>();
    // let shadow_pipeline = world.resource::<StrandShadowPipeline>();
    let raster_pipeline = world.resource::<StrandRasterizerPipeline>();
    let shadow_pipeline = world.resource::<StrandShadowPipeline>();
    let allocator = world.resource::<StrandBindings>();
    let vsms_runtime = world.resource::<VirtualSurfaceRuntime>();
    let prepass_resources = world.resource::<StrandPrepassResources>();
    let shading_resources = world.resource::<StrandShadingResources>();
    let raster_resources = world.resource::<StrandRasterizerResources>();
    if raster_resources.strand_count.is_none() {
        return;
    }
    let invocation_dims = world.resource::<ComputeInvocationDims>();

    // Core3d also invokes this node for shadow-map and other auxiliary views.
    // Only views carrying an extracted FroxelConfig are strand camera targets.
    let Some(frustrum) = raster_resources.frustrum_config.get(&view_entity) else {
        return;
    };

    let view_uniforms = world.resource::<ViewUniforms>(); // Get current view uniforms
    let light_meta = world.resource::<LightMeta>(); // Get light meta
    // let global_clusterable_object_meta = world.resource::<GlobalClusterableObjectMeta>();
    // let shadow_samplers = world.resource::<ShadowSamplers>();

    let Some(view_uniform_offset) = world.get::<ViewUniformOffset>(view_entity) else {
        // This node might run on views without this (e.g. shadow maps). Handle appropriately.
        warn!(
            "Node running on view {:?} without ViewUniformOffset",
            view_entity
        );
        return;
    };

    let Some(view_light_uniform_offset) = world.get::<ViewLightsUniformOffset>(view_entity) else {
        // This node might run on views without this (e.g. shadow maps). Handle appropriately.
        warn!(
            "Node running on view {:?} without ViewLightUniformOffset",
            view_entity
        );
        return;
    };

    // --- Check Prerequisites ---
    let Some(view_binding) = view_uniforms.uniforms.binding() else {
        warn!("ViewUniforms binding not available.");
        return;
    };

    let Some(light_binding) = light_meta.view_gpu_lights.binding() else {
        // This node might run on views without this (e.g. shadow maps). Handle appropriately.
        warn!(
            "Node running on view {:?} without LightBinding",
            view_entity
        );
        return;
    };

    // Get the dimensions to calculate dispatch size
    let Some(&frustum_id) = raster_resources.frustum_ids.get(&view_entity) else {
        warn!("No frustum id defined for view {:?}", view_entity);
        return;
    };

    let Some(scene_depth) = super::scene_depth(world, view_entity) else {
        return;
    };

    // Raster bind group
    let Ok((raster_bind_group, raster_group_offsets)) = create_strand_raster_bind_group(
        render_device,
        &raster_pipeline,
        &raster_resources,
        &shading_resources,
        &prepass_resources,
        scene_depth,
        &view_binding,
        &light_binding,
        &view_uniform_offset,
        &view_light_uniform_offset,
    ) else {
        warn!("Failed to create strand raster bind group.");
        return;
    };
    let Some(opacity_pool_bind_group) = vsms_runtime
        .pool_bindings
        .get(&VirtualSurfaceKind::Opacity3D)
        .map(|b| &b.bind_group)
    else {
        return;
    };
    let Some(depth_pool_bind_group) = vsms_runtime
        .pool_bindings
        .get(&VirtualSurfaceKind::Depth2DArray)
        .map(|b| &b.bind_group)
    else {
        return;
    };
    let Some(opacity_pool) = vsms_runtime.pools.get(&VirtualSurfaceKind::Opacity3D) else {
        return;
    };
    let Some(depth_pool) = vsms_runtime.pools.get(&VirtualSurfaceKind::Depth2DArray) else {
        return;
    };
    let Some(opacity_table_bind_group) = create_vsms_table_bind_group(
        render_device,
        &shadow_pipeline.vsms_table_bind_group_layout,
        opacity_pool,
        "strand_raster_opacity_vsms_table_bind_group",
    ) else {
        return;
    };
    let Some(depth_table_bind_group) = create_vsms_table_bind_group(
        render_device,
        &shadow_pipeline.vsms_table_bind_group_layout,
        depth_pool,
        "strand_raster_depth_vsms_table_bind_group",
    ) else {
        return;
    };
    let Some(raster_tile_run_dispatch_args) = prepass_resources
        .camera_raster_tile_run_dispatch_args
        .as_ref()
    else {
        return;
    };
    trace!("Running raster pass");
    run_raster_pass(
        &mut render_context,
        pipeline_cache,
        raster_pipeline,
        allocator,
        &frustrum,
        frustum_id,
        raster_resources,
        raster_tile_run_dispatch_args,
        &raster_bind_group,
        opacity_pool_bind_group,
        depth_pool_bind_group,
        &opacity_table_bind_group,
        &depth_table_bind_group,
        &raster_group_offsets,
        invocation_dims.dispatch_size,
    );
    trace!("Finished raster pass");
}
