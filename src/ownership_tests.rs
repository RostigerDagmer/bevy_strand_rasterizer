//! Compare the actual pre-composite GPU targets to a scalar rasterizer which
//! visits every line exactly once per pixel, independent of tile or depth bins.
use crate::{pipelines::raster::StrandRasterizerResources, prelude::*};
use bevy::{
    camera::{Hdr, RenderTarget},
    core_pipeline::prepass::DepthPrepass,
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        renderer::{RenderDevice, RenderQueue},
        settings::{RenderCreation, WgpuFeatures, WgpuSettings},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use std::time::{Duration, Instant};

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

fn reference(pixel: Vec2, opacity: f32) -> (f32, f32) {
    let (mut alpha, mut depth) = (0.0, 0.0_f32);
    for [a, b] in LINES {
        let ab = b.truncate() - a.truncate();
        let delta = pixel - a.truncate();
        let t = delta.dot(ab) / ab.length_squared().max(1e-20);
        let distance = (delta - t * ab).length();
        if (0.0..=1.0).contains(&t) && distance < RADIUS {
            alpha += (1.0 - alpha) * opacity * (1.0 - distance / RADIUS);
            depth = depth.max((NEAR / a.z).lerp(NEAR / b.z, t));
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
    let device = world.resource::<RenderDevice>();
    let queue = world.resource::<RenderQueue>();
    let bytes = u64::from(SIDE * SIDE * 4);
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("strand ownership readback"),
        size: 2 * bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    for (i, texture) in textures.into_iter().enumerate() {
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
    Some(data)
}

#[test]
#[ignore = "requires a Vulkan device supporting the strand pipelines"]
fn one_contribution_per_segment_per_pixel() {
    let mut app = App::new();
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
            .disable::<WinitPlugin>()
            .disable::<bevy::audio::AudioPlugin>()
            .disable::<PipelinedRenderingPlugin>(),
    )
    .add_plugins(StrandRasterizerPlugin)
    .insert_resource(StochasticCullSettings {
        enabled: false,
        ..default()
    });
    app.finish();
    app.cleanup();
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
    // These are pre-composite targets. A partially occluded reference
    // survives in full, while an entirely occluded one must be absent.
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

    // Change the opacity so a stale target cannot pass after a backend switch.
    for (backend, alpha_byte) in [
        (FineBinningBackend::SegmentScatter, 128u8),
        (FineBinningBackend::PageCsr, 64u8),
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
                && data[((3 * SIDE + 3) * 4 + 3) as usize].abs_diff(alpha_byte) <= 1
                && data[((6 * SIDE + 3) * 4 + 3) as usize] == 0
            {
                break data;
            }
        };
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
    }
}
