use bevy::{
    pbr::ViewLightsUniformOffset,
    prelude::*,
    render::{
        diagnostic::RecordDiagnostics,
        render_resource::{
            BindGroup, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
            BindGroupLayoutEntry, BindingResource, BindingType, BufferBindingType,
            CachedComputePipelineId, ComputePassDescriptor, ComputePipelineDescriptor, Extent3d,
            ImageSubresourceRange, PipelineCache, ShaderStages, ShaderType, StorageTextureAccess,
            Texture, TextureAspect, TextureDescriptor, TextureDimension, TextureFormat,
            TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension,
        },
        renderer::{RenderContext, RenderDevice},
        view::{ViewUniform, ViewUniformOffset},
    },
    shader::ShaderDefVal,
};
use bevy_gpu_paging_allocator::{PAGING_BUFFER_GROUP, PAGING_TABLE_GROUP, compose_pipeline_layout};
use bevy_vsms::{allocator::VirtualSurfaceRuntime, api::VirtualSurfaceKind};
use std::sync::atomic::{AtomicU32, Ordering};

use crate::{
    pipelines::{
        layouts,
        prepass::StrandPrepassResources,
        shadows::{NUM_DOM_SLICES, StrandShadowPipeline},
    },
    plugin::{MAX_COMPUTE_WORKGROUPS_PER_DIMENSION, MAX_TEXTURE_EXTENT},
    shader_types::PushConstants,
};

pub const SHADING_WORKGROUP_SIZE: u32 = 128;
// Zero denotes a freshly cleared atlas. Keep an even period for ping-pong parity.
const HISTORY_PERIOD: u32 = u16::MAX as u32 - 1;

#[derive(Resource, Default)]
pub struct StrandShadingResources {
    pub output_texture_resource: Option<Texture>,
    pub output_texture: Option<TextureView>,
    pub shadow_history_texture_resources: [Option<Texture>; 2],
    pub shadow_history_textures: [Option<TextureView>; 2],
    // Low bit selects the most recently written texture. Zero invalidates
    // both histories on the next dispatch, including on atlas layout changes.
    history_epoch: AtomicU32,
    ranges: Vec<ShadingRange>,
}

/// The entity generation and asset identity protect against same-sized
/// replacements, even when the allocator reuses a GPU table index.
#[derive(PartialEq, Eq)]
pub struct ShadingRange {
    pub entity: Entity,
    pub geometry: AssetId<crate::allocator::VirtualShaderStorageBuffer>,
    pub len: u32,
}

impl StrandShadingResources {
    pub fn history_index(&self) -> usize {
        (self.history_epoch.load(Ordering::Relaxed) & 1) as usize
    }

    pub fn prepare_atlas(&mut self, device: &RenderDevice, ranges: Vec<ShadingRange>, texels: u32) {
        if self.ranges == ranges {
            return;
        }
        let size = atlas_extent(texels);
        if self
            .output_texture_resource
            .as_ref()
            .is_none_or(|t| t.size() != size)
        {
            let (texture, view) = atlas_texture(
                device,
                size,
                "strand_shading_output",
                TextureFormat::Rgba8Unorm,
            );
            self.output_texture_resource = Some(texture);
            self.output_texture = Some(view);
            for i in 0..2 {
                let (texture, view) = atlas_texture(
                    device,
                    size,
                    "strand_shadow_history",
                    TextureFormat::R32Uint,
                );
                self.shadow_history_texture_resources[i] = Some(texture);
                self.shadow_history_textures[i] = Some(view);
            }
        }
        self.ranges = ranges;
        self.history_epoch.store(0, Ordering::Relaxed);
    }
}

#[derive(Resource)]
pub struct StrandShadingPipeline {
    pub bind_group_layout: BindGroupLayout,
    pub shading_pipeline: Option<CachedComputePipelineId>,
    pub allocator_epoch: u64,
    pub opacity_sample_count: u32,
    pub depth_sample_count: u32,
}

impl StrandShadingPipeline {
    pub fn bind_group_layout_descriptor() -> BindGroupLayoutDescriptor {
        BindGroupLayoutDescriptor::new(
            "strand_shading_bind_group_layout",
            &[
                BindGroupLayoutEntry {
                    binding: layouts::shading::VIEW_UNIFORM,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: Some(ViewUniform::min_size()),
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: layouts::shading::LIGHT_UNIFORM,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: layouts::shading::BINNING_QUEUE,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: layouts::shading::FRUSTUM_TABLE,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: layouts::shading::OUTPUT_TEXTURE,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::StorageTexture {
                        access: StorageTextureAccess::WriteOnly,
                        format: TextureFormat::Rgba8Unorm,
                        view_dimension: TextureViewDimension::D2Array,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: layouts::shading::STRAND_INSTANCES,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: layouts::shading::SHADOW_DOM_SURFACE_IDS,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: layouts::shading::SHADOW_HISTORY_PREV,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Texture {
                        sample_type: bevy::render::render_resource::TextureSampleType::Uint,
                        view_dimension: TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: layouts::shading::SHADOW_HISTORY_NEXT,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::StorageTexture {
                        access: StorageTextureAccess::WriteOnly,
                        format: TextureFormat::R32Uint,
                        view_dimension: TextureViewDimension::D2Array,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: layouts::shading::SHADING_QUEUE,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        )
    }

    pub fn create_bind_group_layout(device: &RenderDevice) -> BindGroupLayout {
        let descriptor = Self::bind_group_layout_descriptor();
        device.create_bind_group_layout(descriptor.label.as_ref(), &descriptor.entries)
    }
}

impl FromWorld for StrandShadingPipeline {
    fn from_world(world: &mut World) -> Self {
        let device = world.resource::<RenderDevice>();
        let bind_group_layout = Self::create_bind_group_layout(device);

        StrandShadingPipeline {
            bind_group_layout,
            shading_pipeline: None,
            allocator_epoch: u64::MAX,
            opacity_sample_count: 0,
            depth_sample_count: 0,
        }
    }
}

pub fn update_strand_shading_pipeline(
    mut pipeline: ResMut<StrandShadingPipeline>,
    allocator: Res<crate::StrandBindings>,
    vsms_runtime: Res<VirtualSurfaceRuntime>,
    shader_loader: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    let current_state = allocator.layout_epoch;
    let Some(opacity_pool_binding) = vsms_runtime
        .pool_bindings
        .get(&VirtualSurfaceKind::Opacity3D)
    else {
        return;
    };
    let Some(depth_pool_binding) = vsms_runtime
        .pool_bindings
        .get(&VirtualSurfaceKind::Depth2DArray)
    else {
        return;
    };
    let opacity_sample_count = opacity_pool_binding.binding_count;
    let depth_sample_count = depth_pool_binding.binding_count;
    if pipeline.shading_pipeline.is_some()
        && pipeline.allocator_epoch == current_state
        && pipeline.opacity_sample_count == opacity_sample_count
        && pipeline.depth_sample_count == depth_sample_count
    {
        return;
    }

    let Some((buffer_layout, table_layout)) = allocator.layouts() else {
        return;
    };
    let opacity_pool_layout = opacity_pool_binding.layout_descriptor.clone();
    let depth_pool_layout = depth_pool_binding.layout_descriptor.clone();

    let cdefs = [
        vec![
            ShaderDefVal::UInt("MAX_TEXTURE_EXTENT".into(), MAX_TEXTURE_EXTENT),
            ShaderDefVal::UInt("WORKGROUP_SIZE".into(), SHADING_WORKGROUP_SIZE),
            ShaderDefVal::UInt(
                "SIZEOF_METADATA".into(),
                std::mem::size_of::<crate::shader_types::StrandMeta>() as u32,
            ),
            ShaderDefVal::UInt(
                "SIZEOF_MATERIAL".into(),
                std::mem::size_of::<crate::components::StrandMaterial>() as u32,
            ),
            ShaderDefVal::UInt(
                "SIZEOF_VERTEX".into(),
                std::mem::size_of::<bevy::math::Vec4>() as u32,
            ),
            ShaderDefVal::UInt("NUM_DOM_SLICES".into(), NUM_DOM_SLICES),
            ShaderDefVal::UInt(
                layouts::shading::VSMS_OPACITY_POOL_TEXTURE_COUNT_DEF.into(),
                opacity_sample_count,
            ),
            ShaderDefVal::UInt(
                layouts::shading::VSMS_DEPTH_POOL_TEXTURE_COUNT_DEF.into(),
                depth_sample_count,
            ),
        ],
        layouts::shading::shader_defs(),
        allocator.shader_defs(),
    ]
    .concat();

    let shading_layout = StrandShadingPipeline::bind_group_layout_descriptor();
    let vsms_table_layout = StrandShadowPipeline::vsms_table_bind_group_layout_descriptor();
    let layout = match compose_pipeline_layout(
        "strand_shading_pipeline",
        [
            (PAGING_BUFFER_GROUP, "paging buffers", buffer_layout),
            (PAGING_TABLE_GROUP, "paging tables", table_layout),
            (
                layouts::shading::SHADING_GROUP,
                "strand shading",
                shading_layout,
            ),
            (
                layouts::shading::VSMS_OPACITY_WRITE_GROUP,
                "VSMS opacity pool",
                opacity_pool_layout,
            ),
            (
                layouts::shading::VSMS_DEPTH_WRITE_GROUP,
                "VSMS depth pool",
                depth_pool_layout,
            ),
            (
                layouts::shading::VSMS_OPACITY_TABLE_GROUP,
                "VSMS opacity table",
                vsms_table_layout.clone(),
            ),
            (
                layouts::shading::VSMS_DEPTH_TABLE_GROUP,
                "VSMS depth table",
                vsms_table_layout,
            ),
        ],
    ) {
        Ok(layout) => layout,
        Err(error) => {
            error!("{error}");
            return;
        }
    };

    let shader = shader_loader.load(crate::plugin::embedded_shader_path("strand_shading.wesl"));
    pipeline.shading_pipeline = Some(pipeline_cache.queue_compute_pipeline(
        ComputePipelineDescriptor {
            constants: Default::default(),
            label: Some("strand_shading_pipeline".into()),
            layout,
            shader,
            shader_defs: cdefs,
            immediate_size: std::mem::size_of::<PushConstants>() as u32,
            entry_point: Some("shade_strands".into()),
            zero_initialize_workgroup_memory: false,
        },
    ));
    pipeline.allocator_epoch = current_state;
    pipeline.opacity_sample_count = opacity_sample_count;
    pipeline.depth_sample_count = depth_sample_count;
}

pub fn create_strand_shading_bind_group(
    device: &RenderDevice,
    pipeline: &StrandShadingPipeline,
    prepass_resources: &StrandPrepassResources,
    shading_resources: &StrandShadingResources,
    view_buffer: &BindingResource,
    light_buffer: &BindingResource,
    view_uniform_offset: &ViewUniformOffset,
    view_light_uniform_offset: &ViewLightsUniformOffset,
) -> Result<(BindGroup, Vec<u32>), ()> {
    let layout = &pipeline.bind_group_layout;
    let output_texture = shading_resources.output_texture.as_ref().ok_or(())?;
    let history_read_idx = shading_resources.history_index();
    let history_write_idx = history_read_idx ^ 1usize;
    let shadow_history_prev = shading_resources.shadow_history_textures[history_read_idx]
        .as_ref()
        .ok_or(())?;
    let shadow_history_next = shading_resources.shadow_history_textures[history_write_idx]
        .as_ref()
        .ok_or(())?;
    let binning_queue = prepass_resources.binning_queue.as_ref().ok_or(())?;
    let shading_queue = prepass_resources.shading_queue.as_ref().ok_or(())?;
    let frustum_table = prepass_resources.frustum_table.as_ref().ok_or(())?;
    let strand_instances = prepass_resources.strand_instances.as_ref().ok_or(())?;
    let shadow_dom_surface_ids = prepass_resources
        .shadow_dom_surface_ids
        .as_ref()
        .ok_or(())?;

    Ok((
        device.create_bind_group(
            Some("strand_shading_bind_group"),
            layout,
            &[
                BindGroupEntry {
                    binding: layouts::shading::VIEW_UNIFORM,
                    resource: view_buffer.clone(),
                },
                BindGroupEntry {
                    binding: layouts::shading::LIGHT_UNIFORM,
                    resource: light_buffer.clone(),
                },
                BindGroupEntry {
                    binding: layouts::shading::BINNING_QUEUE,
                    resource: binning_queue.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: layouts::shading::FRUSTUM_TABLE,
                    resource: frustum_table.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: layouts::shading::OUTPUT_TEXTURE,
                    resource: BindingResource::TextureView(output_texture),
                },
                BindGroupEntry {
                    binding: layouts::shading::STRAND_INSTANCES,
                    resource: strand_instances.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: layouts::shading::SHADOW_DOM_SURFACE_IDS,
                    resource: shadow_dom_surface_ids.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: layouts::shading::SHADOW_HISTORY_PREV,
                    resource: BindingResource::TextureView(shadow_history_prev),
                },
                BindGroupEntry {
                    binding: layouts::shading::SHADOW_HISTORY_NEXT,
                    resource: BindingResource::TextureView(shadow_history_next),
                },
                BindGroupEntry {
                    binding: layouts::shading::SHADING_QUEUE,
                    resource: shading_queue.as_entire_binding(),
                },
            ],
        ),
        vec![view_uniform_offset.offset, view_light_uniform_offset.offset],
    ))
}

// Consecutive linear texels may cross rows and array layers, including
// between the two endpoints of a segment. Only the final row is padded
// until the atlas grows beyond one full layer.
fn atlas_extent(texels: u32) -> Extent3d {
    let side = MAX_TEXTURE_EXTENT;
    let rows = texels.max(1).div_ceil(side);
    Extent3d {
        width: texels.clamp(1, side),
        height: rows.min(side),
        depth_or_array_layers: rows.div_ceil(side),
    }
}

fn atlas_texture(
    device: &RenderDevice,
    size: Extent3d,
    label: &'static str,
    format: TextureFormat,
) -> (Texture, TextureView) {
    let usage = TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING;
    #[cfg(test)]
    let usage = usage | TextureUsages::COPY_SRC | TextureUsages::COPY_DST;
    let texture = device.create_texture(&TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    });
    let view = texture.create_view(&TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..Default::default()
    });
    (texture, view)
}

pub fn run_shading_pass(
    render_context: &mut RenderContext,
    pipeline_cache: &PipelineCache,
    pipeline: &StrandShadingPipeline,
    prepass_resources: &StrandPrepassResources,
    resources: &StrandShadingResources,
    allocator: &crate::StrandBindings,
    bind_group: &BindGroup,
    opacity_pool_bind_group: &BindGroup,
    depth_pool_bind_group: &BindGroup,
    opacity_table_bind_group: &BindGroup,
    depth_table_bind_group: &BindGroup,
    offsets: &[u32],
) {
    let diagnostics = render_context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let Some(shading_pipeline_id) = pipeline.shading_pipeline else {
        warn!("Shading pipeline id not ready");
        return;
    };
    let Some(shading_pipeline) = pipeline_cache.get_compute_pipeline(shading_pipeline_id) else {
        warn!("Shading pipeline not found");
        return;
    };
    let Some(allocator_buffer_bind_group) = allocator.buffer_bind_group.as_ref() else {
        warn!("allocator buffer bind group is not ready yet.");
        return;
    };
    let Some(allocator_pagetable_bind_group) = allocator.pagetable_bind_group.as_ref() else {
        warn!("allocator pagetable bind group is not ready yet.");
        return;
    };

    let Some(shading_indirect_args) = prepass_resources.shading_indirect_args.as_ref() else {
        warn!("Shading indirect arguments are not ready yet");
        return;
    };

    let encoder = render_context.command_encoder();
    let previous_epoch = resources.history_epoch.load(Ordering::Relaxed);
    if previous_epoch == 0 {
        let clear_range = ImageSubresourceRange {
            aspect: TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: None,
            base_array_layer: 0,
            array_layer_count: None,
        };
        for texture in &resources.shadow_history_texture_resources {
            if let Some(texture) = texture.as_ref() {
                encoder.clear_texture(texture, &clear_range);
            }
        }
    }
    let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some("Strand Shading"),
        ..default()
    });
    pass.set_pipeline(shading_pipeline);
    pass.set_bind_group(PAGING_BUFFER_GROUP, allocator_buffer_bind_group, &[]);
    pass.set_bind_group(PAGING_TABLE_GROUP, allocator_pagetable_bind_group, &[]);
    pass.set_bind_group(layouts::shading::SHADING_GROUP, bind_group, offsets);
    pass.set_bind_group(
        layouts::shading::VSMS_OPACITY_WRITE_GROUP,
        opacity_pool_bind_group,
        &[],
    );
    pass.set_bind_group(
        layouts::shading::VSMS_DEPTH_WRITE_GROUP,
        depth_pool_bind_group,
        &[],
    );
    pass.set_bind_group(
        layouts::shading::VSMS_OPACITY_TABLE_GROUP,
        opacity_table_bind_group,
        &[],
    );
    pass.set_bind_group(
        layouts::shading::VSMS_DEPTH_TABLE_GROUP,
        depth_table_bind_group,
        &[],
    );

    let pushconstants = PushConstants {
        // The shading pass uses this word for the previous visibility stamp.
        scan_load_base: previous_epoch,
        workgroup_offset: MAX_COMPUTE_WORKGROUPS_PER_DIMENSION
            .saturating_mul(SHADING_WORKGROUP_SIZE),
        ..Default::default()
    };
    pass.set_immediates(0, bytemuck::bytes_of(&pushconstants));
    let span = diagnostics.time_span(&mut pass, "strand_shading/shade");
    pass.dispatch_workgroups_indirect(shading_indirect_args, 0);
    span.end(&mut pass);
    // Wrap at an even value to preserve ping-pong parity. Clear before
    // reusing stamp 1 so an old, culled segment cannot pass the test.
    resources
        .history_epoch
        .store((previous_epoch + 1) % HISTORY_PERIOD, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlas_packs_across_rows_and_layers() {
        let side = MAX_TEXTURE_EXTENT;
        for (texels, width, height, layers) in [
            (1, 1, 1, 1),
            (side, side, 1, 1),
            (side + 1, side, 2, 1),
            (side * side, side, side, 1),
            (side * side + 1, side, side, 2),
            (6_715_575, side, 820, 1),
        ] {
            assert_eq!(
                atlas_extent(texels),
                Extent3d {
                    width,
                    height,
                    depth_or_array_layers: layers
                }
            );
        }
    }
}
