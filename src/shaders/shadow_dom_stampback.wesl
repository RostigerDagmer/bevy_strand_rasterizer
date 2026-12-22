import bevy_vsms::shaders::virtual_surface_types::{
    VirtualPageTableEntry,
    VirtualPageTableMetaRow,
    vsms_virtual_page_table_address,
};
enable wgpu_binding_array;

const VSMS_DEPTH_POOL_TEXTURE_COUNT: u32 = constants::VSMS_DEPTH_POOL_TEXTURE_COUNT;

struct FrustumDesc {
    screen_width: u32,
    screen_height: u32,
    froxel_size_x: u32,
    froxel_size_y: u32,
    depth_slices: u32,
    bucket_base: u32,
    bucket_count: u32,
    kind: u32,
    coarse_depth_tile_base: u32,
    coarse_depth_tile_count: u32,
    coarse_tiles_x: u32,
    coarse_tiles_y: u32,
    cascade_index: u32,
    fine_depth_tile_base: u32,
    pad1: u32,
    pad2: u32,
}

struct StampParams {
    dom_scale: vec2<f32>,
    dom_offset: vec2<f32>,
    depth_scale: f32,
    depth_offset: f32,
    frustum_id: u32,
    _pad: u32,
}

@group(constants::STAMP_GROUP) @binding(constants::FRUSTUM_TABLE) var<storage, read> frustum_table: array<FrustumDesc>;
@group(constants::STAMP_GROUP) @binding(constants::SHADOW_DOM_SURFACE_IDS) var<storage, read> shadow_dom_surface_ids: array<vec2<u32>>;
@group(constants::STAMP_GROUP) @binding(constants::PARAMS) var<uniform> params: StampParams;

@group(constants::VSMS_DEPTH_READ_GROUP) @binding(constants::VSMS_POOL_TEXTURE_BINDING) var shadow_depth_maps: binding_array<texture_2d_array<f32>>;
@group(constants::VSMS_DEPTH_READ_GROUP) @binding(constants::VSMS_POOL_SAMPLER_BINDING) var shadow_depth_sampler: sampler;

@group(constants::VSMS_DEPTH_TABLE_GROUP) @binding(constants::VSMS_VIRTUAL_META_BINDING) var<storage, read> depth_virtual_meta: array<VirtualPageTableMetaRow>;
@group(constants::VSMS_DEPTH_TABLE_GROUP) @binding(constants::VSMS_VIRTUAL_PAGE_TABLE_BINDING) var<storage, read> depth_virtual_pages: array<VirtualPageTableEntry>;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
}

@vertex
fn vertex(@builtin(vertex_index) vertex_index: u32) -> VertexOut {
    var out: VertexOut;
    let x = f32((vertex_index << 1u) & 2u);
    let y = f32(vertex_index & 2u);
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return out;
}

fn sample_dom_depth(px: vec2<u32>, row: VirtualPageTableMetaRow) -> f32 {
    let page_size = vec2<u32>(max(row.page_size_x, 1u), max(row.page_size_y, 1u));
    let page_tile = vec3<u32>(px.x / page_size.x, px.y / page_size.y, 0u);
    let addr = vsms_virtual_page_table_address(row, page_tile, 0u, 0u);
    if addr.valid == 0u || addr.entry_index >= arrayLength(&depth_virtual_pages) {
        return 0.0;
    }
    let entry = depth_virtual_pages[addr.entry_index];
    if entry.valid == 0u || entry.physical_index >= VSMS_DEPTH_POOL_TEXTURE_COUNT {
        return 0.0;
    }

    let local_px = vec2<i32>(i32(px.x % page_size.x), i32(px.y % page_size.y));
    return textureLoad(shadow_depth_maps[i32(entry.physical_index)], local_px, 0, 0).x;
}

@fragment
fn fragment(@builtin(position) position: vec4<f32>) -> @builtin(frag_depth) f32 {
    let frustum_id = params.frustum_id;
    if frustum_id >= arrayLength(&frustum_table) || frustum_id >= arrayLength(&shadow_dom_surface_ids) {
        discard;
    }
    let frustum = frustum_table[frustum_id];
    if frustum.kind != 1u {
        discard;
    }
    if frustum.screen_width == 0u || frustum.screen_height == 0u {
        discard;
    }

    let depth_surface_id = shadow_dom_surface_ids[frustum_id].y;
    if depth_surface_id == 0xFFFFFFFFu || depth_surface_id >= arrayLength(&depth_virtual_meta) {
        discard;
    }
    let row = depth_virtual_meta[depth_surface_id];
    if row.entry_count == 0u {
        discard;
    }

    // A destination texel can straddle multiple DOM texels and virtual pages.
    // Clip the footprint before conversion to unsigned coordinates.
    let size = vec2<f32>(f32(frustum.screen_width), f32(frustum.screen_height));
    let edge = floor(position.xy);
    let lo = edge * params.dom_scale + params.dom_offset;
    let hi = (edge + 1.0) * params.dom_scale + params.dom_offset;
    let dom_min = vec2<u32>(clamp(floor(lo), vec2<f32>(0.0), size));
    let dom_max = vec2<u32>(clamp(ceil(hi), vec2<f32>(0.0), size));

    // Negative texels represent opaque-only hits, already present in Bevy.
    var z = 0.0;
    for (var y = dom_min.y; y < dom_max.y; y = y + 1u) {
        for (var x = dom_min.x; x < dom_max.x; x = x + 1u) {
            z = max(z, sample_dom_depth(vec2<u32>(x, y), row));
        }
    }
    if z <= 0.0 {
        discard;
    }
    let target_z = z * params.depth_scale + params.depth_offset;
    if target_z <= 0.0 {
        discard;
    }
    // Like directional shadow depth clamping, keep casters in front of the
    // target near plane. They still occlude receivers inside that cascade.
    return min(target_z, 1.0);
}
