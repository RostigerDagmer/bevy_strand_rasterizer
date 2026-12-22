@if((STAGE_SCAN_SUMS || STAGE_SCAN_LAST || STAGE_SCAN_PRFX))
import strand_software_rasterizer::shaders::prefix_sum::{
    get_scan_workgroup_index,
    workgroup_inclusive_scan_blelloch,
    workgroup_exclusive_scan,
    SCAN_THREADS,
    SCAN_SUBGROUP_THREADS,
    SCAN_SUBGROUPS,
    subgroup_partials,
    wg_scan_storage
};
import bevy_render::view::View;

import bevy_pbr::render::mesh_view_types as types;
import strand_software_rasterizer::shaders::common::{ find_clip_bounds, world_to_screen, world_to_screen_aabbnorm, screen_to_world, calculate_froxel_index, wang_hash, hash_to_unit_float, canonical_min, canonical_min_mask};
import strand_software_rasterizer::shaders::spline::{
    solve_cubic_3d,
    catmull_rom_t,
    catmull_rom_T_a,
    catmull_rom_t_l,
    catmull_rom_t_r,
    catmull_rom_A_short,
    catmull_rom_B_short,
    catmull_rom_coefficients_3d,
    catmull_rom_spline_roots_3d,
    spline_derivative_at,
    min_root_above };

import strand_software_rasterizer::shaders::types::{
    Aabb,
    FroxelConfig,
    SegmentRef,
    StrandGeo,
    StrandMeta,
    PushConstants,
};

const LIGHT_INDEX: u32 = 0u; // Example constant for light index TODO: compute prepass -> indirect dispatch -> light index from uniforms
const CULL_MAX_DIST: f32 = 100.0;
const CULL_MIN_DIST: f32 = 12.0;
const SHADOW_MAP_BOOST_FACTOR: f32 = 3.0;
const MODE: u32 = 0u; // 0 = linear, 1 = adaptive tesselation, 3 = analytical splines

// --- Structures ---

var<immediate> pc: PushConstants;

// --- Common Helper Functions ---

fn sgn_i32(f: f32) -> i32 {
    if f > 1e-6 { return 1; }
    if f < -1e-6 { return -1; }
    return 0;
}

fn in_bounds(f: vec3<i32>, max_f: vec3<i32>) -> bool {
    return all(f >= vec3(0)) && all(f < max_f);
}

fn get_num_tiles(config: FroxelConfig) -> u32 {
    let froxels_x = (config.screen_width + config.froxel_size_x - 1u) / config.froxel_size_x;
    let froxels_y = (config.screen_height + config.froxel_size_y - 1u) / config.froxel_size_y;
    return froxels_x * froxels_y * config.depth_slices;
}

fn stochastic_cull_camera(view: View, aabb: Aabb, sample_threshold: f32) -> bool {
    let aabb_center = (aabb.max + aabb.min) / 2.0;
    let distance = length(view.world_position - aabb_center);
    let norm_distance = max((distance - CULL_MIN_DIST), 0.0) / CULL_MAX_DIST;
    if sample_threshold <= pow(norm_distance, 0.15) {
        return true;
    }
    return false;
}

fn stochastic_cull_light(aabb_clip: mat2x3<f32>, sample_threshold: f32) -> bool {
    let coverage = (aabb_clip[1] - aabb_clip[0]) * 0.5; // since NDC is [-1,1]
    let area = coverage.x * coverage.y;
    let lod_threshold = clamp((sqrt(area) * SHADOW_MAP_BOOST_FACTOR), 0.0, 1.0);
    if sample_threshold > lod_threshold { // lod_threshold {
        return false;
    } else {
        return true;
    }
    // return false;
}

@if(STAGE_PLACE)
fn add_segment_ref_to_froxel(froxel_x: u32, froxel_y: u32, froxel_z: u32, segment_ref: SegmentRef, cfg: FroxelConfig) -> bool {
    // Optional AABB Check
    // if (froxel_x < cfg.aabb_min_x || ...) { return false; }

    let froxel_idx = calculate_froxel_index(froxel_x, froxel_y, froxel_z, cfg);
    let num_tiles = arrayLength(&current_tile_write_indices_buffer);

    if froxel_idx < num_tiles {
        // Get the write index for this tile atomically
        let write_index = atomicAdd(&current_tile_write_indices_buffer[froxel_idx], 1u);

        // Write the segment reference to the packed buffer
        // Optional: Add bounds check using tile_offsets_buffer if over-allocation is possible
        // let max_idx_for_tile = tile_offsets_buffer[froxel_idx + 1u];
        // if write_index < max_idx_for_tile && write_index < arrayLength(&packed_segments_buffer) {
        if write_index < arrayLength(&packed_segments_buffer) { // Basic check against buffer end
            packed_segments_buffer[write_index] = segment_ref;
            return true;
        } else {
            // Handle overflow - log error? Skip? Depends on strategy
            return false;
        }
    }
    return false;
}

@if(STAGE_COUNT)
fn add_segment_ref_to_froxel(froxel_x: u32, froxel_y: u32, froxel_z: u32, cfg: FroxelConfig) -> bool {
    // Check AABB (example uses screen coords, adjust if AABB is in froxel coords)
    // if (froxel_x < cfg.aabb_min_x || ... ) { return false; }

    let froxel_idx = calculate_froxel_index(froxel_x, froxel_y, froxel_z, cfg);
    // Bounds check froxel_idx before atomic operation
    if froxel_idx < arrayLength(&tile_counts_buffer) {
        atomicAdd(&tile_counts_buffer[froxel_idx], 1u);
        return true;
    }
    return false;
}


fn emit_xy_dilated(
    f: vec3<i32>,
    r_ix: i32,
    r_iy: i32,
    max_f: vec3<i32>,
    cfg: FroxelConfig,
    @if(STAGE_PLACE) seg_ref: SegmentRef,
) -> bool {
    // Clamp the stamp rectangle to grid bounds.
    let x0 = max(0, f.x - r_ix);
    let x1 = min(max_f.x - 1, f.x + r_ix);
    let y0 = max(0, f.y - r_iy);
    let y1 = min(max_f.y - 1, f.y + r_iy);

    // Optional: make the footprint more “disk-like” than square.
    // If you want strictly conservative coverage with no pruning, delete the 'if' test below.
    let rx2 = f32(r_ix) * f32(r_ix);
    let ry2 = f32(r_iy) * f32(r_iy);

    for (var yy = y0; yy <= y1; yy = yy + 1) {
        for (var xx = x0; xx <= x1; xx = xx + 1) {
            // Elliptical mask in cell space (cheap): (dx/rx)^2 + (dy/ry)^2 <= 1
            // Handle zero radii without division by zero.
            var passing = true;
            if (r_ix > 0 || r_iy > 0) {
                let dx = f32(xx - f.x);
                let dy = f32(yy - f.y);
                let nx = select(0.0, dx * dx / rx2, r_ix > 0);
                let ny = select(0.0, dy * dy / ry2, r_iy > 0);
                passing = (nx + ny) <= 1.0 + 1e-6;
            }
            if (!passing) { continue; }

            @if(STAGE_COUNT)
            if (!add_segment_ref_to_froxel(u32(xx), u32(yy), u32(f.z), cfg)) {
                return false;
            }

            @if(STAGE_PLACE)
            if (!add_segment_ref_to_froxel(u32(xx), u32(yy), u32(f.z), seg_ref, cfg)) {
                return false;
            }
        }
    }
    return true;
}









@if((STAGE_COUNT || STAGE_PLACE))
fn trace_segment_through_froxels_linear(p0: vec3<f32>, p1: vec3<f32>, @if(STAGE_PLACE) seg_ref: SegmentRef, cfg: FroxelConfig) {
    // Input p0, p1 are screen-space coordinates (x, y, depth [0,1])
    if p0.x < 0.0 || p1.x < 0.0 { return; } // Skip off-screen or behind camera
    let r_ix = 0; //i32(ceil(half_thickness_px / f32(cfg.froxel_size_x)));
    let r_iy = 0; //i32(ceil(half_thickness_px / f32(cfg.froxel_size_y)));

    // Use i32 for stepping, but ensure non-negative before passing to add_segment_ref_to_froxel
    // Clamp depth index calculation strictly between 0 and depth_slices-1
    let f0 = vec3<i32>(
        i32(floor(p0.x / f32(cfg.froxel_size_x))),
        i32(floor(p0.y / f32(cfg.froxel_size_y))),
        clamp(i32(floor(p0.z * f32(cfg.depth_slices))), 0, i32(cfg.depth_slices) - 1)
    );

    let f1 = vec3<i32>(
        i32(floor(p1.x / f32(cfg.froxel_size_x))),
        i32(floor(p1.y / f32(cfg.froxel_size_y))),
        clamp(i32(floor(p1.z * f32(cfg.depth_slices))), 0, i32(cfg.depth_slices) - 1)
    );

    var f = f0;

    var dir = p1 - p0;
    // Need step in integer grid space, but derivation needs float dir
    var step = vec3<i32>(sgn_i32(dir.x), sgn_i32(dir.y), sgn_i32(dir.z)); // Integer step

    // Use screen space sizes for calculations
    let froxel_dim = vec3<f32>(
        f32(cfg.froxel_size_x),
        f32(cfg.froxel_size_y),
        1.0 / f32(cfg.depth_slices)
    );

    // Calculate delta distances - how far along the ray (in units of t) we must move
    // for the coord to change by one froxel size.
    // Avoid division by zero. Use a large number if dir component is zero.
    let safe_dir = select(
        dir,
        vec3<f32>(1e-6, 1e-6, 1e-6) * vec3<f32>(step),
        abs(dir) < vec3<f32>(1e-6, 1e-6, 1e-6)
    );

    var delta_dist = abs(froxel_dim / safe_dir);

    // Calculate initial distances (as t values) to the *next* voxel boundary
    let fract_p0 = p0 / froxel_dim;

    // Distance to next boundary = (boundary - current_pos) / direction
    var t_max = select(
        (floor(fract_p0) * froxel_dim - p0) / safe_dir,
        ((floor(fract_p0) + 1.0) * froxel_dim - p0) / safe_dir,
        step > vec3(0)
    );

    // Correct for zero direction components - they should never be the minimum t_max

    t_max = select(
        t_max,
        vec3<f32>(1e38, 1e38, 1e38),
        abs(dir) < vec3<f32>(1e-6, 1e-6, 1e-6)
    );


    // Pre-calculate screen/froxel bounds for loop check

    let max_f = vec3<i32>(
        i32((cfg.screen_width + cfg.froxel_size_x - 1u) / cfg.froxel_size_x),
        i32((cfg.screen_height + cfg.froxel_size_y - 1u) / cfg.froxel_size_y),
        i32(cfg.depth_slices)
    );

    var safety = 0u;
    let max_steps = u32(max_f.x + max_f.y + max_f.z + 3); // Generous upper bound
    let zero_thickness = r_ix == 0 && r_iy == 0;

    loop {
        safety = safety + 1u;
        if safety > max_steps { break; } // Safety break

        // Add segment count to current froxel IF it's within valid bounds
        if in_bounds(f, max_f) {
            if (zero_thickness) {
                @if(STAGE_COUNT)
                if !add_segment_ref_to_froxel(u32(f.x), u32(f.y), u32(f.z), cfg) {
                    // Optional: handle case where buffer is full, though unlikely for count
                    break;
                }
                @if(STAGE_PLACE)
                if !add_segment_ref_to_froxel(u32(f.x), u32(f.y), u32(f.z), seg_ref, cfg) {
                    // Optional: handle case where buffer is full
                    break;
                }
            } else {
                @if(STAGE_COUNT) if (!emit_xy_dilated(f, r_ix, r_iy, max_f, cfg)) { break; }
                @if(STAGE_PLACE) if (!emit_xy_dilated(f, r_ix, r_iy, max_f, cfg, seg_ref)) { break; }
            }

        } else {
            // Stop if we step out of bounds entirely
            break;
        }

        // Check if we've reached the end froxel (Manhattan distance check can be faster)
        if all(f == f1) { break; }

        let a_min = canonical_min_mask(t_max); // TODO: check if we can avoid canonical min
        // in the more than one min case the line segment passes through a corner.

        let fd = select(vec3<i32>(0), step, a_min);
        let dist = select(vec3<f32>(0), delta_dist, a_min);
        f += fd;
        t_max += dist;

         // Check if we have stepped past the target froxel along any axis where movement occurs
         // This prevents infinite loops for axis-aligned lines ending exactly on a boundary
        let pos_step = step > vec3(0);
        let neg_step = step < vec3(0);
        let g_f1 = f > f1;
        let l_f1 = f < f1;

        if any(pos_step & g_f1) || any(neg_step & l_f1) {
             break;
        }
    }
}

//////////// SPLINES ////////////////
///


@if((STAGE_COUNT || STAGE_PLACE))
fn trace_segment_through_froxels_analytical(p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, p3: vec3<f32>, alpha: f32, @if(STAGE_PLACE) seg_ref: SegmentRef, cfg: FroxelConfig) {

    var t_curr = 0.0;
    let ts = catmull_rom_t(p0, p1, p2, p3, alpha);
    let coeff = catmull_rom_coefficients_3d(p0, p1, p2, p3, ts);
    let froxel_dim = vec3<f32>(
        f32(cfg.froxel_size_x),
        f32(cfg.froxel_size_y),
        1.0 / f32(cfg.depth_slices)
    );
    let max_f = vec3<i32>(
        i32((cfg.screen_width + cfg.froxel_size_x - 1u) / cfg.froxel_size_x),
        i32((cfg.screen_height + cfg.froxel_size_y - 1u) / cfg.froxel_size_y),
        i32(cfg.depth_slices)
    );
    let T_a = catmull_rom_T_a(ts);
    let t_l = catmull_rom_t_l(ts, 0.0);
    let t_r = catmull_rom_t_r(ts, 0.0);
    let A = catmull_rom_A_short(p0, p1, p2, p3, T_a, t_l, t_r);
    let B = catmull_rom_B_short(A, ts, t_l, t_r);
    // let C = catmull_rom_C_short(B, t_l, t_r);
    // let start_pt = C;
    // the above is equivalent to:
    // let start_pt = catmull_rom_spline_point3d(p0, p1, p2, p3, ts, 0.0);
    // which can be simplified to:
    let start_pt = p1; // at t=0.0, the spline has to pass through the control point.
    var f = vec3<i32>(
        i32(floor(start_pt.x / f32(cfg.froxel_size_x))),
        i32(floor(start_pt.y / f32(cfg.froxel_size_y))),
        clamp(i32(floor(start_pt.z * f32(cfg.depth_slices))), 0, i32(cfg.depth_slices) - 1)
    );

    // let deriv0 = coeff[2];
    // ^^^^^^^^ this is equivalent to:
    let deriv0 = spline_derivative_at(p0, p1, p2, p3, A, B, ts, 0.0);
    let step = vec3<i32>(sgn_i32(deriv0.x), sgn_i32(deriv0.y), sgn_i32(deriv0.z));
    // let root_eps = 1e-6;

    loop {
        // 3) For each axis, compute the *next* boundary coordinate
        // let next_x_plane = (step.x > 0) ? (f32(fx + 1) * cfg.froxel_size_x)
        //                                 : (f32(fx) * cfg.froxel_size_x);
        let next_plane = select(vec3<f32>(f) * froxel_dim, vec3<f32>(f + 1) * froxel_dim, step > vec3(0));
        // form cubic for x:  A_x t^3 + B_x t^2 + C_x t + D_x = next_x_plane
        let roots_x = solve_cubic_3d(
            coeff[0].x, coeff[1].x, coeff[2].x,
            coeff[3].x - next_plane.x
        );
        let roots_y = solve_cubic_3d(
            coeff[0].x, coeff[1].x, coeff[2].x,
            coeff[3].x - next_plane.x
        );
        let roots_z = solve_cubic_3d(
            coeff[0].x, coeff[1].x, coeff[2].x,
            coeff[3].x - next_plane.x
        );

        let t_root_x = canonical_min(min_root_above(roots_x, t_curr));
        let t_root_y = canonical_min(min_root_above(roots_y, t_curr));
        let t_root_z = canonical_min(min_root_above(roots_z, t_curr));
        let t_roots = vec3<f32>(t_root_x, t_root_y, t_root_z);
        // filter only { r | r > t_curr && r ≤ 1 }, pick min or +∞ if none
        let t_next = canonical_min(t_roots);

        if t_next > 1.0 { break; }            // we’ve reached the spline end
        // 5) Step that axis, record the froxel, update parameter
        let fd = select(step, vec3<i32>(0), t_roots == vec3(t_next));
        f += fd;

        // add into that froxel
        if in_bounds(f, max_f) {
            @if(STAGE_COUNT)
            if !add_segment_ref_to_froxel(u32(f.x), u32(f.y), u32(f.z), cfg) {
                break;
            }
            @if(STAGE_PLACE)
            if !add_segment_ref_to_froxel(u32(f.x), u32(f.y), u32(f.z), seg_ref, cfg) {
                break;
            }
        } else {
            break;  // walked off the grid
        }

        t_curr = t_next;
    }

    return;
}



// --- STAGE_COUNT ---

@if(STAGE_COUNT)
@group(0) @binding(constants::VERTEX_BUFFER) var<storage, read> vertices: array<vec4<f32>>;
@if(STAGE_COUNT)
@group(0) @binding(constants::INDEX_BUFFER) var<storage, read> indices: array<u32>;
@if(STAGE_COUNT)
@group(0) @binding(constants::META_BUFFER) var<storage, read> strand_metadata: array<StrandMeta>; // Use meta buffer
@if(STAGE_COUNT)
@group(0) @binding(constants::TILE_COUNTS_BUFFER) var<storage, read_write> tile_counts_buffer: array<atomic<u32>>;
@if(STAGE_COUNT)
@group(0) @binding(constants::FROXEL_CONFIG) var<uniform> config: FroxelConfig;
@if(STAGE_COUNT)
@group(0) @binding(constants::VIEW_UNIFORM) var<uniform> view: View; // Or ViewUniform
@if(STAGE_COUNT)
@group(0) @binding(constants::LIGHT_UNIFORM) var<uniform> lights: types::Lights;
@if(STAGE_COUNT)
@group(0) @binding(constants::GEO_BUFFER) var<storage, read> geos: array<StrandGeo>; // Has AABB for bounds check

@if(STAGE_COUNT)
@compute @workgroup_size(64, 1, 1) // Match Rust dispatch size if possible
fn count_strands(@builtin(global_invocation_id) id: vec3<u32>) {
    let strand_idx = id.x; // Assuming dispatching per strand
    let num_strands = arrayLength(&strand_metadata);

    if strand_idx >= num_strands {
        return;
    }
    let aabb = geos[0].aabb;
    let aabb_center = aabb.max - aabb.min;
    let strand_hash = wang_hash(strand_idx);
    let sample_threshold = hash_to_unit_float(strand_hash);
    var mode = MODE;

        @if(SHADOWS)
        mode = 0u; // TODO: use analytical splines for shadows
        @if(SHADOWS)
        let light: types::DirectionalLight = lights.directional_lights[LIGHT_INDEX];
        @if(SHADOWS)
        let cascade = light.cascades[0]; // TODO: select cascade based on distance
        @if(SHADOWS)
        let clip_from_world = cascade.clip_from_world;
        @if(SHADOWS)
        let aabb_clip = find_clip_bounds(clip_from_world, aabb.min, aabb.max);
        // culling
        @if(SHADOWS)
        if stochastic_cull_camera(view, aabb, sample_threshold) {
            return;
        }
        @if(SHADOWS)
        let aabb_znear_zfar = vec2<f32>(aabb_clip[0].z, aabb_clip[1].z);
        @if(!SHADOWS)
        let clip_from_world = view.unjittered_clip_from_world;
        // culling
        @if(!SHADOWS)
        if stochastic_cull_camera(view, aabb, sample_threshold) {
            return;
        }
        @if(!SHADOWS)
        let aabb_clip = find_clip_bounds(clip_from_world, aabb.min, aabb.max);
        @if(!SHADOWS)
        let aabb_znear_zfar = vec2<f32>(aabb_clip[0].z, aabb_clip[1].z);

    let strand_meta = strand_metadata[strand_idx];
    let num_vertices_in_strand = strand_meta.count;
    let start_vertex_offset = strand_meta.offset; // Offset into vertices buffer

    if num_vertices_in_strand < 2u {
        return;
    }

    switch mode {
        case 2u: { // Analytical splines
            let p1_world = vertices[indices[start_vertex_offset]];
            let p2_world = vertices[indices[start_vertex_offset + 1]];
                @if(SHADOWS)
                var p1 = world_to_screen_aabbnorm(p1_world, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_clip);
                @if(SHADOWS)
                var p2 = world_to_screen_aabbnorm(p2_world, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_clip);
                @if(!SHADOWS)
                var p1 = world_to_screen(p1_world, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_znear_zfar);
                @if(!SHADOWS)
                var p2 = world_to_screen(p2_world, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_znear_zfar);

            if num_vertices_in_strand == 2 {
                // If there are only two vertices, we can just trace a line segment
                trace_segment_through_froxels_linear(p1, p2, config);
                return;
            }

            let cap_factor = 0.001;
            let alpha = 1.0;

            let N = normalize(p2 - p1);
            var p0 = p1 - N * cap_factor;
            var p3 = p2;

            for (var i = 1u; i < num_vertices_in_strand - 1u; i = i + 1u) {
                let p2_idx = start_vertex_offset + i;
                let p3_world = vertices[indices[p2_idx + 1u]];

                    @if(SHADOWS)
                    var p3 = world_to_screen_aabbnorm(p3_world, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_clip);
                    @if(!SHADOWS)
                    p3 = world_to_screen(p3_world, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_znear_zfar);

                trace_segment_through_froxels_analytical(p0, p1, p2, p3, alpha, config);
                p0 = p1;
                p1 = p2;
                p2 = p3;
            }
            // Handle the last segment
            p3 = p2 + normalize(p2 - p1) * cap_factor;
            trace_segment_through_froxels_analytical(p0, p1, p2, p3, alpha, config);
        }
        default: {
            var prev_vtx = vertices[indices[start_vertex_offset]];

                @if(SHADOWS)
                var prev_screen_pos = world_to_screen_aabbnorm(prev_vtx, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_clip);
                @if(!SHADOWS)
                var prev_screen_pos = world_to_screen(prev_vtx, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_znear_zfar);

            for (var i = 1u; i < num_vertices_in_strand; i = i + 1u) {
                let current_vtx_idx = indices[start_vertex_offset + i];
                if current_vtx_idx >= arrayLength(&vertices) { break; } // Bounds check

                let current_vtx = vertices[current_vtx_idx];

                    @if(SHADOWS)
                    var current_screen_pos = world_to_screen_aabbnorm(current_vtx, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_clip);
                    @if(!SHADOWS)
                    let current_screen_pos = world_to_screen(current_vtx, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_znear_zfar);

                trace_segment_through_froxels_linear(prev_screen_pos, current_screen_pos, config);
                prev_screen_pos = current_screen_pos;
            }
        }
    }
}


// --- STAGE_SCAN_* ---

// Common code for all scan stages





// Helpers

// Common scan bindings
@if((STAGE_SCAN_SUMS || STAGE_SCAN_LAST || STAGE_SCAN_PRFX))
@group(0) @binding(constants::TILE_COUNTS_BUFFER) var<storage, read> input_counts: array<u32>; // tile_counts_buffer (non-atomic read)
@if((STAGE_SCAN_SUMS || STAGE_SCAN_LAST || STAGE_SCAN_PRFX))
@group(0) @binding(constants::TILE_OFFSETS_BUFFER) var<storage, read_write> output_offsets: array<u32>; // tile_offsets_buffer




// --- Scan Stages ---

// Up-Sweep Stage: Calculates block sums and intermediate 'y' values for Blelloch down-sweep.
@if(STAGE_SCAN_SUMS)
@compute @workgroup_size(SCAN_THREADS, 1, 1)
fn scan_sums(
    @builtin(workgroup_id) workgroup_id: vec3u,
    @builtin(num_workgroups) num_workgroups: vec3u,
    @builtin(local_invocation_id) local_id: vec3u,
    @builtin(subgroup_id) subgroup_id: u32,
    @builtin(subgroup_invocation_id) subgroup_local_id: u32
) {
    let wg_idx = get_scan_workgroup_index(workgroup_id, num_workgroups, pc);
    let element_idx_in_pass = wg_idx * SCAN_THREADS + local_id.x; // Index relative to this pass's data block (0-based)
    let num_elements_this_pass = pc.scan_save_base - pc.scan_load_base; // Number of elements for this pass
    // Index to read from global buffer section for this pass's input
    let read_idx = pc.scan_load_base + element_idx_in_pass;

    var value = 0u;
    // Read input value only if within the declared number of elements for this pass
    if element_idx_in_pass < num_elements_this_pass {
        if pc.scan_load_base == 0u { // First pass reads original counts
            value = input_counts[read_idx];
        } else {
            // Subsequent passes read intermediate sums from output buffer
            value = output_offsets[read_idx];
        }
    }

    // wg_scan_storage now holds intermediate 'y' values (last element zeroed)
    let total_wg_sum = workgroup_inclusive_scan_blelloch(
        local_id, subgroup_id, subgroup_local_id, value
    );

    // Write intermediate result 'y_i' back to the *same location* it was read from.
    // Only write if the thread processed valid data for this pass
    if element_idx_in_pass < num_elements_this_pass {
        output_offsets[read_idx] = wg_scan_storage[local_id.x];
    }

    // Last thread writes the total workgroup sum for the *next* level's input
    if local_id.x == SCAN_THREADS - 1u {
       // Only write a sum if the workgroup's *first* element was within bounds.
        let first_element_idx_in_pass = wg_idx * SCAN_THREADS;
        if first_element_idx_in_pass < num_elements_this_pass {
            let sum_write_idx = pc.scan_save_base + wg_idx;
            output_offsets[sum_write_idx] = total_wg_sum;
        }
    }
}

// Top-Level Scan Stage: Performs exclusive scan on the highest level block sums.
@if(STAGE_SCAN_LAST)
@compute @workgroup_size(SCAN_THREADS, 1, 1)
fn scan_last(
    @builtin(local_invocation_id) local_id: vec3u,
    @builtin(subgroup_id) subgroup_id: u32,
    @builtin(subgroup_invocation_id) subgroup_local_id: u32
) {
    let element_idx_in_pass = local_id.x; // Index relative to this pass (0..SCAN_THREADS-1)

    // Number of elements = difference between save/load bases (exclusive end for save_base)
    let num_elements_this_pass = pc.scan_save_base - pc.scan_load_base;

    // Index to read sums from
    let read_idx = pc.scan_load_base + element_idx_in_pass;

    var value = 0u;
    if element_idx_in_pass < num_elements_this_pass {
        value = output_offsets[read_idx];
    }

    // wg_scan_storage now holds final exclusive scan results for the workgroup elements
    let total_sum_from_helper = workgroup_exclusive_scan(
        local_id, subgroup_id, subgroup_local_id, value
    );

    // Write exclusive scan result back to the *same location* it was read from.
    if element_idx_in_pass < num_elements_this_pass {
        output_offsets[read_idx] = wg_scan_storage[local_id.x];
    }

    if (element_idx_in_pass == num_elements_this_pass - 1u) && (num_elements_this_pass > 0u) {
        // This thread processed the last valid element. Calculate total based on its results.
        let last_element_exclusive_sum = wg_scan_storage[element_idx_in_pass];
        let last_element_value = value; // Value read by this thread
        output_offsets[pc.scan_save_base] = last_element_exclusive_sum + last_element_value;
    } else if local_id.x == 0u && num_elements_this_pass == 0u {
         // Handle edge case of zero elements: Write 0 total sum. Thread 0 does this.
        output_offsets[pc.scan_save_base] = 0u;
    }
}

// Down-Sweep Stage: Propagates block prefixes down and combines with intermediate 'y' values.
@if(STAGE_SCAN_PRFX)
@compute @workgroup_size(SCAN_THREADS, 1, 1)
fn scan_prfx(
    @builtin(workgroup_id) workgroup_id: vec3u,
    @builtin(num_workgroups) num_workgroups: vec3u,
    @builtin(local_invocation_id) local_id: vec3u,
    @builtin(subgroup_id) subgroup_id: u32, // Unused but keep signature
    @builtin(subgroup_invocation_id) subgroup_local_id: u32 // Unused
) {
    let wg_idx = get_scan_workgroup_index(workgroup_id, num_workgroups, pc);
    let element_idx_in_pass = wg_idx * SCAN_THREADS + local_id.x; // Index relative to this pass's data block
    let num_elements_this_pass = pc.scan_save_base - pc.scan_load_base; // Number of elements for this pass

    // Read the block prefix sum (exclusive sum of the preceding block)
    // These prefixes were generated by the previous level (SCAN_LAST or SCAN_PRFX)
    // and are stored starting at pc.scan_load_base.
    let prefix_read_idx = pc.scan_load_base + wg_idx;
    let block_prefix_sum = output_offsets[prefix_read_idx];

    if element_idx_in_pass < num_elements_this_pass {
        // Calculate index to read intermediate 'y_i' and write final output value.
        // 'y_i' values reside where the corresponding SCAN_SUMS pass wrote them.
        let data_rw_idx = pc.scan_save_base + element_idx_in_pass;

        // Read the intermediate value y_i stored by the corresponding SCAN_SUMS pass
        let y_i = output_offsets[data_rw_idx];

        // Store y_i in shared memory to efficiently get y_{i-1}
        wg_scan_storage[local_id.x] = y_i;
        workgroupBarrier();

        // Get y_{i-1} (value from previous thread in workgroup's intermediate value)
        // If local_id.x is 0, y_im1 should be 0.
        let y_im1 = select(0u, wg_scan_storage[local_id.x - 1u], local_id.x > 0u);

        // Calculate final exclusive sum: block_prefix + y_{i-1}
        let final_value = block_prefix_sum + y_im1;

        // Write final exclusive prefix sum value back to global memory
        output_offsets[data_rw_idx] = final_value;
    }
}


// --- STAGE_INIT_PLACE ---

@if(STAGE_INIT_PLACE)
@group(0) @binding(constants::TILE_OFFSETS_BUFFER) var<storage, read> tile_offsets_buffer: array<u32>;
@if(STAGE_INIT_PLACE)
@group(0) @binding(constants::CURRENT_TILE_WRITE_INDICES) var<storage, read_write> current_tile_write_indices_buffer: array<atomic<u32>>;

@if(STAGE_INIT_PLACE)
@compute @workgroup_size(256, 1, 1) // Example workgroup size
fn init_placement_idx(@builtin(global_invocation_id) id: vec3<u32>) {
    let tile_idx = id.x;
    let num_tiles = arrayLength(&current_tile_write_indices_buffer); // Assumes buffer is exact size

    if tile_idx >= num_tiles {
        return;
    }

    // Read the starting offset for this tile
    let offset_val = tile_offsets_buffer[tile_idx];

    // Atomically store this offset into the write counter buffer
    atomicStore(&current_tile_write_indices_buffer[tile_idx], offset_val);
}


// --- STAGE_PLACE ---

@if(STAGE_PLACE)
@group(0) @binding(constants::VERTEX_BUFFER) var<storage, read> vertices: array<vec4<f32>>;
@if(STAGE_PLACE)
@group(0) @binding(constants::INDEX_BUFFER) var<storage, read> indices: array<u32>;
@if(STAGE_PLACE)
@group(0) @binding(constants::META_BUFFER) var<storage, read> strand_metadata: array<StrandMeta>;
@if(STAGE_PLACE)
@group(0) @binding(constants::CURRENT_TILE_WRITE_INDICES) var<storage, read_write> current_tile_write_indices_buffer: array<atomic<u32>>;
@if(STAGE_PLACE)
@group(0) @binding(constants::FROXEL_TILE_BUFFER) var<storage, read_write> packed_segments_buffer: array<SegmentRef>; // Write-only effectively
@if(STAGE_PLACE)
@group(0) @binding(constants::FROXEL_CONFIG) var<uniform> config: FroxelConfig;
@if(STAGE_PLACE)
@group(0) @binding(constants::VIEW_UNIFORM) var<uniform> view: View;
@if(STAGE_PLACE)
@group(0) @binding(constants::LIGHT_UNIFORM) var<uniform> lights: types::Lights;
@if(STAGE_PLACE)
@group(0) @binding(constants::GEO_BUFFER) var<storage, read> geos: array<StrandGeo>; // Has AABB for bounds check

@if(STAGE_PLACE)
@compute @workgroup_size(64, 1, 1)
fn place_strands(@builtin(global_invocation_id) id: vec3<u32>) {
    let strand_idx = id.x;
    let num_strands = arrayLength(&strand_metadata);

    if strand_idx >= num_strands {
        return;
    }
    let aabb = geos[0].aabb;
    let strand_hash = wang_hash(strand_idx);
    let sample_threshold = hash_to_unit_float(strand_hash);
    var mode = MODE;

        @if(SHADOWS)
        mode = 0u; // TODO: use analytical splines for shadows
        @if(SHADOWS)
        let light: types::DirectionalLight = lights.directional_lights[LIGHT_INDEX];
        @if(SHADOWS)
        let cascade = light.cascades[0]; // TODO: select cascade based on distance
        @if(SHADOWS)
        let clip_from_world = cascade.clip_from_world;
        @if(SHADOWS)
        let aabb_clip = find_clip_bounds(clip_from_world, aabb.min, aabb.max);
        // culling
        // if stochastic_cull_light(aabb_clip, sample_threshold) {
        //     return;
        // }
        @if(SHADOWS)
        if stochastic_cull_camera(view, aabb, sample_threshold) {
            return;
        }
        @if(SHADOWS)
        let aabb_znear_zfar = vec2<f32>(aabb_clip[0].z, aabb_clip[1].z);
        @if(!SHADOWS)
        let clip_from_world = view.unjittered_clip_from_world;
        // culling
        @if(!SHADOWS)
        if stochastic_cull_camera(view, aabb, sample_threshold) {
            return;
        }
        @if(!SHADOWS)
        let aabb_clip = find_clip_bounds(clip_from_world, aabb.min, aabb.max);
        @if(!SHADOWS)
        let aabb_znear_zfar = vec2<f32>(aabb_clip[0].z, aabb_clip[1].z);

    let strand_meta = strand_metadata[strand_idx];
    let num_vertices_in_strand = strand_meta.count;
    let start_vertex_offset = strand_meta.offset; // Offset into vertices buffer

    if num_vertices_in_strand < 2u {
        return;
    }

    switch mode {
        case 2u: { // Analytical splines
            let p1_world = vertices[indices[start_vertex_offset]];
            let p2_world = vertices[indices[start_vertex_offset + 1]];

                @if(SHADOWS)
                var p1 = world_to_screen_aabbnorm(p1_world, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_clip);
                @if(SHADOWS)
                var p2 = world_to_screen_aabbnorm(p2_world, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_clip);
                @if(!SHADOWS)
                var p1 = world_to_screen(p1_world, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_znear_zfar);
                @if(!SHADOWS)
                var p2 = world_to_screen(p2_world, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_znear_zfar);

            if num_vertices_in_strand == 2 {
                // If there are only two vertices, we can just trace a line segment
                let segment_ref = SegmentRef(strand_idx, start_vertex_offset);
                trace_segment_through_froxels_linear(p1, p2, segment_ref, config);
                return;
            }

            let cap_factor = 0.001;
            let alpha = 1.0;

            let N = normalize(p2 - p1);
            var p0 = p1 - N * cap_factor;
            var p3 = p2;

            for (var i = 1u; i < num_vertices_in_strand - 1u; i = i + 1u) {
                let p2_idx = start_vertex_offset + i;
                let p3_world = vertices[indices[p2_idx + 1u]];

                    @if(SHADOWS)
                    var p3 = world_to_screen_aabbnorm(p3_world, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_clip);
                    @if(!SHADOWS)
                    p3 = world_to_screen(p3_world, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_znear_zfar);

                let segment_ref = SegmentRef(strand_idx, p2_idx - 1u);
                trace_segment_through_froxels_analytical(p0, p1, p2, p3, alpha, segment_ref, config);
                p0 = p1;
                p1 = p2;
                p2 = p3;
            }
            // Handle the last segment
            let segment_ref = SegmentRef(strand_idx, start_vertex_offset + num_vertices_in_strand - 2u);
            p3 = p2 + normalize(p2 - p1) * cap_factor;
            trace_segment_through_froxels_analytical(p0, p1, p2, p3, alpha, segment_ref, config);
        }
        default: {
            var prev_vtx = vertices[indices[start_vertex_offset]];

                @if(SHADOWS)
                var prev_screen_pos = world_to_screen_aabbnorm(prev_vtx, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_clip);
                @if(!SHADOWS)
                var prev_screen_pos = world_to_screen(prev_vtx, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_znear_zfar);

            for (var i = 1u; i < num_vertices_in_strand; i = i + 1u) {
                let current_vtx_idx = indices[start_vertex_offset + i];
                let current_vtx = vertices[current_vtx_idx];

                    @if(SHADOWS)
                    var current_screen_pos = world_to_screen_aabbnorm(current_vtx, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_clip);
                    @if(!SHADOWS)
                    let current_screen_pos = world_to_screen(current_vtx, clip_from_world, f32(config.screen_width), f32(config.screen_height), aabb_znear_zfar);

                // Define SegmentRef - How is segment_start_idx used?
                // Option 1: Index into index buffer
                let segment_start_vtx_idx = start_vertex_offset + i - 1u;
                let segment_ref = SegmentRef(strand_idx, segment_start_vtx_idx);
                trace_segment_through_froxels_linear(prev_screen_pos, current_screen_pos, segment_ref, config);
                prev_screen_pos = current_screen_pos;
            }
        }
    }
}

