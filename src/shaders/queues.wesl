
import strand_software_rasterizer::shaders::task_contract::{
    FinePrepassTask,
    BinningTask,
};

struct FinePrepassQueue {
    head: atomic<u32>,
    tail: atomic<u32>,
    tasks: array<FinePrepassTask>,
};

struct BinningQueue {
    head: atomic<u32>,
    tail: atomic<u32>,
    tasks: array<BinningTask>,
};

struct ShadingQueue {
    head: atomic<u32>,
    tail: atomic<u32>,
    task_indices: array<u32>,
};
