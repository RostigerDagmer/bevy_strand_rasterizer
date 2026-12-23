import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_render::view::View;

// Input textures and sampler
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var scene_texture: texture_2d<f32>;
@group(0) @binding(2) var texture_sampler: sampler;
@group(0) @binding(3) var strand_texture: texture_2d<f32>; // Input is rgba8unorm, but sampling as f32 is fine
@group(0) @binding(4) var strand_depth: texture_2d<f32>;
@group(0) @binding(5) var scene_depth: texture_depth_multisampled_2d;

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(in.position.xy);
    let scene = textureLoad(scene_texture, pixel, 0);
    let uv = (in.position.xy - view.viewport.xy) / view.viewport.zw;
    if any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) {
        return scene;
    }

    let strand = textureSampleLevel(strand_texture, texture_sampler, uv, 0.0);
    if strand.a == 0.0 {
        return scene;
    }
    // Never interpolate reverse-Z with cleared cells at a strand silhouette.
    let texel = vec2<i32>(uv * vec2<f32>(textureDimensions(strand_depth)));
    let z = textureLoad(strand_depth, texel, 0).x;
    let samples = textureNumSamples(scene_depth);
    var visible = 0u;
    for (var sample = 0u; sample < samples; sample++) {
        visible += u32(z >= textureLoad(scene_depth, pixel, sample));
    }
    let alpha = strand.a * (f32(visible) / f32(samples));
    return vec4<f32>(mix(scene.rgb, strand.rgb, alpha), scene.a);
}
