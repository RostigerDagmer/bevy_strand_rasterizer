//! Compare the actual pre-composite GPU targets to a scalar rasterizer which
//! visits every line exactly once per pixel, independent of tile or depth bins.
use crate::{
    pipelines::{raster::StrandRasterizerResources, shading::StrandShadingResources},
    prelude::*,
};
use bevy::{
    camera::{Hdr, RenderTarget},
    core_pipeline::prepass::DepthPrepass,
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin},
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        render_resource::{AsBindGroup, Texture},
        renderer::{RenderDevice, RenderQueue},
        settings::{RenderCreation, WgpuFeatures, WgpuSettings},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use std::time::{Duration, Instant};

// Like Callisto, this material writes main-pass depth but skips the prepass.
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone, Default)]
struct ForwardOnly {
    #[uniform(100)]
    unused: u32,
}

impl MaterialExtension for ForwardOnly {
    fn enable_prepass() -> bool {
        false
    }
}

type ForwardMaterial = ExtendedMaterial<StandardMaterial, ForwardOnly>;
const FORWARD_Z: f32 = 0.96;
const SIDE: u32 = 64;
const RADIUS: f32 = 1.25;
const NEAR: f32 = 0.1;
// Pixel coordinates and positive view distance. Include steep depth changes,
// both directions, a coarse boundary, corner crossings and a viewport edge.
// Entirely behind the opaque surface in the first tile. The first line
// below crosses the same surface with its midpoint behind it.
const HIDDEN: [Vec3; 2] = [Vec3::new(1.2, 6.5, 2.0), Vec3::new(6.8, 6.5, 3.0)];
const LINES: [[Vec3; 2]; 8] = [
    [Vec3::new(1.2, 3.5, 0.5), Vec3::new(6.8, 3.5, 5.0)],
    [Vec3::new(42.8, 7.9, 6.0), Vec3::new(12.2, 7.9, 0.6)],
    [Vec3::new(31.8, 11.2, 0.5), Vec3::new(31.8, 29.8, 5.0)],
    [Vec3::new(4.2, 36.2, 1.0), Vec3::new(29.8, 61.8, 7.0)],
    [Vec3::new(-0.2, 10.1, 3.0), Vec3::new(-0.2, 25.9, 2.0)],
    [Vec3::new(40.2, 39.5, 1.0), Vec3::new(53.8, 39.5, 1.0)],
    [Vec3::new(47.5, 33.2, 0.5), Vec3::new(47.5, 45.8, 6.0)],
    [Vec3::new(32.0, 32.0, 0.5), Vec3::new(32.0, 32.0, 2.0)],
];

// A second geometry uses the same local segment index with a different
// material. An atlas alias will corrupt one or both lines.
const SECOND: [Vec3; 2] = [Vec3::new(50.2, 56.5, 1.0), Vec3::new(59.8, 56.5, 1.0)];
const SECOND_ALPHA: f32 = 192.0 / 255.0;

fn reference(pixel: Vec2, opacity: f32) -> (f32, f32) {
    let (mut alpha, mut depth) = (0.0, 0.0_f32);
    for ([a, b], opacity) in LINES
        .into_iter()
        .map(|line| (line, opacity))
        .chain([(SECOND, SECOND_ALPHA)])
    {
        let ab = b.truncate() - a.truncate();
        let delta = pixel - a.truncate();
        let t = delta.dot(ab) / ab.length_squared().max(1e-20);
        let distance = (delta - t * ab).length();
        if (0.0..=1.0).contains(&t) && distance < RADIUS {
            let z = (NEAR / a.z).lerp(NEAR / b.z, t);
            if (pixel.x < 9.0 && pixel.y < 9.0 && z < NEAR / 0.7)
                || ((44.0..52.0).contains(&pixel.x)
                    && (36.0..44.0).contains(&pixel.y)
                    && z < NEAR / FORWARD_Z)
            {
                continue;
            }
            alpha += (1.0 - alpha) * opacity * (1.0 - distance / RADIUS);
            depth = depth.max(z);
        }
    }
    (alpha, depth)
}

fn read_targets(world: &World) -> Option<Vec<u8>> {
    let targets = world.resource::<StrandRasterizerResources>();
    let textures = [
        targets.output_texture_resource.as_ref()?,
        targets.output_depth_resource.as_ref()?,
    ];
    Some(readback(world, &textures))
}

// Each test texture has 4-byte texels and fits in a SIDE × SIDE staging slot.
fn readback(world: &World, textures: &[&Texture]) -> Vec<u8> {
    let device = world.resource::<RenderDevice>();
    let queue = world.resource::<RenderQueue>();
    let bytes = u64::from(SIDE * SIDE * 4);
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("strand ownership readback"),
        size: textures.len() as u64 * bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    for (i, texture) in textures.iter().enumerate() {
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: i as u64 * bytes,
                    bytes_per_row: Some(SIDE * 4),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
    }
    queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let data = slice.get_mapped_range().unwrap().to_vec();
    staging.unmap();
    data
}

fn current_history(world: &World) -> &Texture {
    let atlas = world.resource::<StrandShadingResources>();
    atlas.shadow_history_texture_resources[atlas.history_index()]
        .as_ref()
        .unwrap()
}

fn history_words(app: &App) -> Vec<u32> {
    let world = app.sub_app(RenderApp).world();
    let texture = current_history(world);
    let bytes = readback(world, &[texture]);
    bytes[..texture.width() as usize * 4]
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn check_history(app: &mut App) {
    // Replace the previous frame with valid full occlusion, then repeat
    // with an expired stamp. Only the first sample may influence the filter.
    let stamp = history_words(app).into_iter().max().unwrap() & 0xffff_0000;
    assert_ne!(stamp, 0);
    for valid in [true, false] {
        let world = app.sub_app(RenderApp).world();
        let texture = current_history(world);
        let zeros = vec![stamp; texture.width() as usize];
        world.resource::<RenderQueue>().write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(&zeros),
            wgpu::TexelCopyBufferLayout::default(),
            texture.size(),
        );
        app.update();
        let visibility = history_words(app)
            .into_iter()
            .map(|w| w & 0xffff)
            .max()
            .unwrap();
        // History weight is 0.88, so a valid zero bounds the new sample by 0.12.
        assert_eq!(visibility <= 7865, valid, "maximum visibility {visibility}");
    }
}

fn headless_app() -> App {
    let mut app = App::new();
    // Multiple headless apps share Bevy's process-wide tracing subscriber.
    static LOG: std::sync::Once = std::sync::Once::new();
    LOG.call_once(|| {
        app.add_plugins(bevy::log::LogPlugin::default());
    });
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .set(RenderPlugin {
                synchronous_pipeline_compilation: true,
                render_creation: RenderCreation::Automatic(Box::new(WgpuSettings {
                    backends: Some(wgpu::Backends::VULKAN),
                    features: WgpuFeatures::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
                        | WgpuFeatures::CLEAR_TEXTURE,
                    ..default()
                })),
                ..default()
            })
            .disable::<bevy::log::LogPlugin>()
            .disable::<bevy::gilrs::GilrsPlugin>()
            .disable::<WinitPlugin>()
            .disable::<bevy::audio::AudioPlugin>()
            .disable::<PipelinedRenderingPlugin>(),
    )
    .add_plugins(MaterialPlugin::<ForwardMaterial>::default())
    .add_plugins(StrandRasterizerPlugin)
    .insert_resource(StochasticCullSettings {
        enabled: false,
        ..default()
    });
    app.finish();
    app.cleanup();
    app
}

#[test]
#[ignore = "requires a Vulkan device supporting the strand pipelines"]
fn one_contribution_per_segment_per_pixel() {
    let mut app = headless_app();
    let world = app.world_mut();
    let target = world
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            SIDE,
            SIDE,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    world.spawn((
        Camera3d::default(),
        Hdr,
        DepthPrepass,
        RenderTarget::Image(target.into()),
        Projection::Perspective(PerspectiveProjection {
            near: NEAR,
            fov: std::f32::consts::FRAC_PI_2,
            ..default()
        }),
        FroxelConfig {
            screen_width: SIDE,
            screen_height: SIDE,
            ..default()
        },
    ));
    world.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        FroxelConfig {
            screen_width: 256,
            screen_height: 256,
            ..default()
        },
    ));
    let half = SIDE as f32 * 0.5;
    // Cover tile (0, 0) with a little overdraw for the MSAA samples.
    // Even when a line survives tile rejection, clip its hidden pixels.
    let z = 0.7;
    let size = 10.0 * z / half;
    let center = (1.0 - 4.0 / half) * z;
    let mesh = world
        .resource_mut::<Assets<Mesh>>()
        .add(Rectangle::new(size, size));
    let material = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial::default());
    world.spawn((
        Mesh3d(mesh),
        MeshMaterial3d(material),
        Transform::from_xyz(-center, center, -z),
    ));
    // Two strands cross at (47.5, 39.5). The vertical one is in front
    // of this rectangle there, and the horizontal one is behind it.
    let width = 8.0 * FORWARD_Z / half;
    let mesh = world
        .resource_mut::<Assets<Mesh>>()
        .add(Rectangle::new(width, width));
    let material = world
        .resource_mut::<Assets<ForwardMaterial>>()
        .add(ForwardMaterial::default());
    world.spawn((
        Mesh3d(mesh),
        MeshMaterial3d(material),
        Transform::from_xyz(16.0 * FORWARD_Z / half, -8.0 * FORWARD_Z / half, -FORWARD_Z),
    ));
    let vertices = LINES
        .into_iter()
        .chain([HIDDEN])
        .flatten()
        .map(|p| Vec3::new(p.x / half - 1.0, 1.0 - p.y / half, -1.0) * p.z)
        .collect();
    let hair = world
        .spawn((
            Transform::default(),
            StrandList {
                vertices,
                strands: (0..=LINES.len() as u32)
                    .map(|i| vec![2 * i, 2 * i + 1])
                    .collect(),
            },
            StrandMaterial {
                min_radius_pixels: RADIUS,
                max_radius_pixels: RADIUS,
                absorption_color: Vec4::splat(128.0 / 255.0),
                ..default()
            },
        ))
        .id();

    let second = world
        .spawn((
            Transform::default(),
            StrandList {
                vertices: SECOND
                    .map(|p| Vec3::new(p.x / half - 1.0, 1.0 - p.y / half, -1.0) * p.z)
                    .to_vec(),
                strands: vec![vec![0, 1]],
            },
            StrandMaterial {
                min_radius_pixels: RADIUS,
                max_radius_pixels: RADIUS,
                absorption_color: Vec4::splat(SECOND_ALPHA),
                ..default()
            },
        ))
        .id();

    // Change the opacity so a stale target cannot pass after a backend switch.
    for (backend, alpha_byte) in [
        (FineBinningBackend::SegmentScatter, 128u8),
        (FineBinningBackend::PageCsr, 64u8),
        (FineBinningBackend::SegmentScatter, 96u8),
    ] {
        let opacity = f32::from(alpha_byte) / 255.0;
        app.world_mut()
            .get_mut::<StrandMaterial>(hair)
            .unwrap()
            .absorption_color
            .w = opacity;
        app.insert_resource(backend);
        let start = Instant::now();
        let data = loop {
            assert!(
                start.elapsed() < Duration::from_secs(30),
                "no raster output for {backend:?}"
            );
            app.update();
            if let Some(data) = read_targets(app.sub_app(RenderApp).world())
                && data[((3 * SIDE + 2) * 4 + 3) as usize].abs_diff(alpha_byte) <= 1
                && data[((56 * SIDE + 52) * 4 + 3) as usize].abs_diff(192) <= 1
                && data[((39 * SIDE + 45) * 4 + 3) as usize] == 0
                && data[((6 * SIDE + 3) * 4 + 3) as usize] == 0
            {
                break data;
            }
        };
        let render = app.sub_app(RenderApp).world();
        let atlas = render.resource::<StrandShadingResources>();
        let texture = atlas.output_texture_resource.as_ref().unwrap();
        assert_eq!(
            texture.size(),
            wgpu::Extent3d {
                width: 20,
                height: 1,
                depth_or_array_layers: 1
            }
        );
        for history in &atlas.shadow_history_texture_resources {
            let history = history.as_ref().unwrap();
            assert_eq!(history.size(), texture.size());
            assert_eq!(history.format(), wgpu::TextureFormat::R32Uint);
        }

        let (rgba, z) = data.split_at(data.len() / 2);
        for y in 0..SIDE {
            for x in 0..SIDE {
                let (alpha, depth) = reference(Vec2::new(x as f32 + 0.5, y as f32 + 0.5), opacity);
                let i = ((y * SIDE + x) * 4) as usize;
                let actual = f32::from(rgba[i + 3]) / 255.0;
                let actual_z = f32::from_le_bytes(z[i..i + 4].try_into().unwrap());
                assert!(
                    (actual - alpha).abs() <= 1.0 / 255.0,
                    "{backend:?} ({x},{y}) alpha {actual} expected {alpha}"
                );
                assert!(
                    (actual_z - depth).abs() < 1e-5,
                    "{backend:?} ({x},{y}) depth {actual_z} expected {depth}"
                );
            }
        }

        check_history(&mut app);

        // An empty dispatch must leave no previous-frame work.
        for entity in [hair, second] {
            app.world_mut()
                .get_mut::<Transform>(entity)
                .unwrap()
                .translation
                .x = 1000.0;
        }
        for _ in 0..3 {
            app.update();
        }
        let empty = read_targets(app.sub_app(RenderApp).world()).unwrap();
        assert!(
            empty.iter().all(|&b| b == 0),
            "stale output for {backend:?}"
        );
        for entity in [hair, second] {
            app.world_mut()
                .get_mut::<Transform>(entity)
                .unwrap()
                .translation
                .x = 0.0;
        }
    }
}

#[test]
#[ignore = "requires a Vulkan device supporting the strand pipelines"]
fn strand_and_opaque_shadows_cross_cascade_split() {
    use bevy::{
        core_pipeline::tonemapping::{DebandDither, Tonemapping},
        light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap},
        render::{render_asset::RenderAssets, texture::GpuImage},
    };

    use bevy_vsms::prelude::{VirtualSurfaceGpuRequestStats, VirtualSurfaceResidencyStats};

    let mut app = headless_app();
    app.insert_resource(StrandShadowResidency::FeedbackOnly);
    let world = app.world_mut();
    world.insert_resource(DirectionalLightShadowMap { size: 1024 });
    world.insert_resource(TileDebugSettings {
        enabled: false,
        ..default()
    });
    let mut image =
        Image::new_target_texture(SIDE, SIDE, wgpu::TextureFormat::Rgba8UnormSrgb, None);
    image.texture_descriptor.usage |= wgpu::TextureUsages::COPY_SRC;
    let target = world.resource_mut::<Assets<Image>>().add(image);
    world.spawn((
        Camera3d::default(),
        Hdr,
        DepthPrepass,
        Tonemapping::None,
        DebandDither::Disabled,
        RenderTarget::Image(target.clone().into()),
        FroxelConfig {
            screen_width: SIDE,
            screen_height: SIDE,
            ..default()
        },
        Projection::Perspective(PerspectiveProjection {
            fov: 35.0_f32.to_radians(),
            ..default()
        }),
        Transform::from_xyz(0.0, 5.4, 7.2).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    world.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            illuminance: 10000.,
            ..default()
        },
        Transform::default().looking_to(Vec3::new(-1., -1., 0.), Vec3::Z),
        CascadeShadowConfigBuilder {
            first_cascade_far_bound: 10.,
            overlap_proportion: 0.2,
            ..default()
        }
        .build(),
        FroxelConfig {
            screen_width: 2048,
            screen_height: 2048,
            ..default()
        },
    ));

    // The light projects parallel strips onto the floor at x = -1.5 (opaque)
    // and x = 0 (strands). The groom center chooses C0 at view depth 7.8.
    let floor = world
        .resource_mut::<Assets<Mesh>>()
        .add(Plane3d::default().mesh().size(50., 50.));
    let control = world
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::new(0.9, 0.01, 5.));
    let mat = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial::default());
    world.spawn((Mesh3d(floor), MeshMaterial3d(mat.clone())));
    world.spawn((
        Mesh3d(control),
        MeshMaterial3d(mat),
        Transform::from_xyz(0.8, 2.3, 0.),
    ));
    const N: u32 = 96;
    world.spawn((
        Transform::default(),
        StrandMaterial {
            min_radius_pixels: 2.,
            max_radius_pixels: 2.,
            ..default()
        },
        StrandList {
            vertices: (0..N)
                .flat_map(|i| {
                    let x = 1.5 + i as f32 / N as f32;
                    (0..N).map(move |j| Vec3::new(x, 2., -2.5 + 5. * j as f32 / (N - 1) as f32))
                })
                .collect(),
            strands: (0..N).map(|i| (i * N..i * N + N).collect()).collect(),
        },
    ));

    // A windowless producer can outrun the GPU by dozens of frames. Pace
    // this test until feedback alone has populated both pools.
    let start = Instant::now();
    loop {
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "no GPU page requests"
        );
        app.update();
        let render = app.sub_app(RenderApp).world();
        render
            .resource::<RenderDevice>()
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let feedback = render.resource::<VirtualSurfaceGpuRequestStats>();
        if feedback.decoded_requests > 0 {
            assert_eq!(
                render.resource::<VirtualSurfaceResidencyStats>().requested,
                feedback.decoded_requests
            );
            assert!(feedback.in_flight > 0);
            break;
        }
    }
    for _ in 0..5 {
        app.update();
    }
    let render = app.sub_app(RenderApp).world();
    let gpu = render
        .resource::<RenderAssets<GpuImage>>()
        .get(target.id())
        .unwrap();
    let rgba = readback(render, &[&gpu.texture]);
    // Rows on either side of the split and throughout the 8..10 blend.
    for y in [45, 37, 32, 28, 22] {
        let red = |x: u32| rgba[((y * SIDE + x) * 4) as usize];
        let opaque = red(15);
        let strand = red(32);
        let lit = red(23);
        assert!(
            lit > opaque.saturating_add(100),
            "opaque control at row {y}: {opaque} vs {lit}"
        );
        assert!(
            strand.abs_diff(opaque) < 10,
            "strand at row {y}: {strand} vs {opaque}"
        );
    }

    // Switching back to the default must add CPU requests without replacing
    // the GPU transport.
    app.insert_resource(StrandShadowResidency::BoundsAndFeedback);
    app.update();
    let render = app.sub_app(RenderApp).world();
    let feedback = render.resource::<VirtualSurfaceGpuRequestStats>();
    assert!(feedback.in_flight > 0);
    assert!(
        render.resource::<VirtualSurfaceResidencyStats>().requested > feedback.decoded_requests
    );
}
