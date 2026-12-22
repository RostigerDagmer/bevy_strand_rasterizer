# Strand GPU benchmark

`strand_bench` measures the software-rasterizer prepass stages and raster kernel with WGPU GPU
timestamps. Always use a release build: debug-mode CPU and shader behavior is not representative.

## Running

For an automated real-asset run:

```sh
cargo run --release --example strand_bench -- \
  --case squirrel-body --headless --warmup 120 --samples 300 \
  --output results/squirrel-body.json
```

For the complete split squirrel cache, use `--case squirrel`. An arbitrary cache under this
crate's `assets/` directory can be selected with:

```sh
cargo run --release --example strand_bench -- \
  --case asset --asset path/to/file.strands --headless
```

Use the same workload in an inspectable window with `--display`:

```sh
cargo run --release --example strand_bench -- \
  --case squirrel-body --display --warmup 120 --samples 300
```

Display mode writes and prints the result, then leaves the scene open for inspection. Add
`--exit-after-bench` when a visible run should close automatically.

On Unix, closing a display benchmark uses `_exit` after the report has been written. This avoids
a crash in the current Winit/Vulkan allocator teardown path; benchmark output is flushed before
the process exits. Headless runs use normal Bevy shutdown.

## Workloads

- `squirrel`: every group in the real split squirrel cache, with monolithic-cache fallback.
- `squirrel-body`: the large Body01 group, useful for faster real-asset iteration.
- `asset`: one caller-selected `.strands` cache.
- `clustered-grid`: many entity-local clusters distributed uniformly through a 3D volume. Tune
  it with `--clusters`, `--strands-per-cluster`, and `--points-per-strand`.
- `length-skew`: a deterministic heavy-tailed strand-length distribution.
- `hotspot`: many strands packed into a small world-space area, producing concentrated screen
  occupancy.

Synthetic workloads use `--seed` and are deterministic. Keep the case, seed, resolution, and all
shape arguments fixed when comparing revisions.

## Output

The JSON report records adapter and driver identity, resolution, exact geometry/strand/vertex
counts, workload parameters, and min/mean/median/p90/p95/p99/max GPU milliseconds for every
instrumented dispatch. The measured prepass stages include depth reduction, broad and fine
classification, binning, page allocation/prefixing, segment-reference fill, and raster-work
emission. `render/strand_rasterizer/rasterize/elapsed_gpu` is the indirect raster kernel.

Use a substantial warmup to allow pipeline compilation, allocation, GPU clock ramp, and virtual
surface residency to settle. For tuning, compare medians first and p95/p99 for stability; retain
Nsight Compute for instruction-, occupancy-, cache-, and stall-level diagnosis.

Run `--help` for the complete argument list.

## Camera coverage and light-grid sweep

See the [coverage audit](PERFORMANCE_AUDIT.md) and [measurements](coverage-audit.csv). From this crate, use separate GPU timing and workload runs so counter atomics stay out of the timings.

```bash
cargo build --release --example strand_bench
for distance in 1 2 4 8; do
  for size in 2048 8192; do
    run="results/d${distance}-s${size}"
    args=(--headless --case squirrel --width 3840 --height 2160
          --distance-scale "$distance" --strand-shadow-size "$size")
    target/release/examples/strand_bench "${args[@]}" --warmup 120 --samples 100 --no-telemetry --output "$run.json"
    target/release/examples/strand_bench "${args[@]}" --warmup 35 --samples 20 --output "$run-t.json"
  done
done
```

This Bash loop keeps the Bevy directional shadow target fixed. The strand grid controls the light's froxels. Distance may change which cascade is selected. Use `--case squirrel-monolithic` to force the single cache with the same transform and camera, `--density 0.25` to change both retention targets, or `--fine-binning page-csr` to switch the binning backend.

The report includes `app_update_ms` from Bevy real time. Per-frustum telemetry includes `raster_runs` (nonempty XY tiles), `nonempty_cells` (scheduled depth ranges), `raster_load` (references in the runs), `max_raster_load` (largest run) and `xy_tile_bound` (sum of one plus X and Y grid crossings per projected centerline). The bound covers centerlines only. A nonzero radius can reach additional tiles. These are 32-bit counters.

The CSV uses GPU stage medians in milliseconds. `prepass_sum_ms` sums all measured prepass stage medians and `bin_sum_ms` sums the bin construction stages described in the audit. Blank counters indicate a timing-only run. Rows marked `midpoint` came from the isolated experiment described in the audit. Raw reports for this checkout are in the ignored directory `benchmark-results/coverage-2026-12-22/`, with `-t` marking counter runs.

## Tile ownership

[The prepass](src/shaders/strand_prepass.wesl#L1387) visits each XY tile at most once per projected segment and frustum. It clips the segment against tile pixel centers expanded by the largest radius along the clipped line and projection quantization error. The nearest depth of that span controls conservative opaque rejection. Its midpoint selects a depth cell for ordering. Both segment scatter and page CSR consume the same integer owner records, stored temporarily in the raster work queue. A page candidate now represents a single segment/tile pair. Older candidate histograms used different units.

The camera still evaluates the original line at the pixel. Transparency order is approximate for crossing strands, and the camera retains its opacity cutoff. The shadow pass finds the nearest covered depth across the full list before accumulating opacity. As before, queue and page capacities limit very large workloads.

Run the GPU regression from this crate with a compatible Vulkan device.

```bash
cargo test --release --lib one_contribution_per_segment_per_pixel -- --ignored
```

[The test](src/ownership_tests.rs) reads the camera's pre-composite alpha and depth at every pixel of a 64×64 target. It compares both backends with a scalar reference for steep lines, intersections, a point projection, tile and viewport edges, and partial and full opaque occlusion. It changes opacity between backends to detect stale output. The test does not read back the deep opacity map or check RGB ordering.

### Squirrel measurements on 22 December 2026

The split squirrel used 3840×2160, an 8192² strand light grid, density 2, Vulkan on an RTX 5090 and the release headless harness. The left values are the original `d1-s8192`, `d4-s8192` and `d8-s8192` [audit runs](coverage-audit.csv). The right timings are medians of three run medians with segment scatter, 120 warmup frames and 100 samples each, telemetry off. App time measures the update interval. Camera and shadow times cover the raster kernels alone.

| Distance | Camera refs | Busiest camera tile | Camera ms | Shadow ms | App ms |
|---|---:|---:|---:|---:|---:|
| 1× | 19,907,104 → 14,195,786 | 10,237 → 8,853 | 5.51 → 4.64 | 4.86 → 4.90 | 22.77 → 21.80 |
| 4× | 10,233,711 → 5,749,119 | 48,100 → 27,128 | 5.44 → 3.44 | 2.31 → 2.35 | 16.03 → 12.55 |
| 8× | 4,814,467 → 2,436,979 | 63,545 → 32,361 | 6.80 → 4.23 | 1.06 → 0.98 | 14.04 → 10.21 |

Separate counter runs used 35 warmup frames and 20 samples. Segment scatter and page CSR matched on all per-frustum counter medians. At 8× the camera still assigns 32,361 references to one workgroup, which helps explain why it takes longer than at 4×. Raw JSON is in the ignored directory `benchmark-results/tile-ownership-2026-12-22/` in this checkout. The `t` and `csr` suffixes mark counter runs.

## Shadow binning and packed storage

On 23 December 2026 the split squirrel was measured against the tile ownership renderer at `dfadbb8`. The release headless harness used a 1920×2160 camera, 8192² strand light grid, 4096² Bevy directional map, density 0.25, shadow keep 0.35 and segment scatter. These settings match the interactive example's shadow sizes and the tested slider values. The harness has its own static camera, light and materials. The GPU was an RTX 5090 running Vulkan 620.85.02.

The table reports the median of three run medians in milliseconds, 100 warmup frames and 100 measured frames per run, telemetry disabled. Each pair shows the baseline followed by the updated renderer. Prepass sums the stage medians and includes both clear dispatches.

| Distance | App interval | Camera raster | Shadow raster | Prepass | Prepass clears |
|---|---:|---:|---:|---:|---:|
| 1× | 17.53 → 14.38 | 4.15 → 4.01 | 2.81 → 1.25 | 5.43 → 4.33 | 0.654 → 0.026 |
| 4× | 6.79 → 5.11 | 1.24 → 1.17 | 0.81 → 0.31 | 1.60 → 0.82 | 0.653 → 0.021 |

- **Shadow binning** uses one segment range per nonempty XY tile. The first raster pass finds the nearest covered depth across the whole range. The second pass accumulates transmittance in the deep opacity map (DOM). The camera retains its depth ordering. At 1×, both backends scheduled the same 4,889,289 shadow references in 16,064 ranges, down from 447,693 ranges.
- **Page initialization** clears the allocation counter and uses the existing page prefix dispatch dimensions to initialize the allocated count pages for segment scatter. Page CSR overwrites all counters itself. This saves bandwidth while retaining the existing page capacity.
- **Shading and history** share a linear address space with one texel per index. The layout stays fixed while the ordered geometry set stays fixed. A layout change invalidates both histories, including same-sized replacements. Each history texel packs 16 bits of visibility and a 16-bit dispatch stamp. A skipped dispatch invalidates the segment's history, and both textures are cleared before stamp reuse.
- **Work items** contain only the reference base and count. The run carries the tile and frustum. The 8-byte records reuse the storage previously occupied by 12-byte owners. For this workload the shared queue requests 768 MiB instead of 1,024 MiB. The shading and history textures request 76.875 MiB instead of 944.0625 MiB. These estimates exclude driver padding and physical residency effects.

The GPU regression above now checks two geometries, repeated backend changes and empty views. A separate capture harness copied resident shadow textures after 30 frames with resident opacity pages. For each backend, all 3,997,696 depth samples across 61 pages matched the original renderer exactly. The largest absolute difference across 47,972,352 opacity samples was 1.79 × 10⁻⁷. The comparison used virtual tile coordinates to match pages. The local timing JSON, capture harness patches and summary are in the ignored `benchmark-results/shadow-atlas-2026-12-23/` directory.
