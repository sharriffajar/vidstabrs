// Pass 1: Parallel local motion SAD grid search compute shader.
// One workgroup evaluates one measurement field across candidate (dx, dy) offsets.

struct MotionParams {
    width: u32,
    height: u32,
    num_fields: u32,
    max_shift: i32,
    step_size: i32,
    field_size: i32,
    init_dx: i32,
    init_dy: i32,
};

struct FieldDesc {
    x: i32,
    y: i32,
    size: i32,
    _pad: i32,
};

struct MotionOut {
    dx: i32,
    dy: i32,
    sad: u32,
    count: u32,
};

@group(0) @binding(0) var<uniform> params: MotionParams;
@group(0) @binding(1) var<storage, read> prev_words: array<u32>;
@group(0) @binding(2) var<storage, read> curr_words: array<u32>;
@group(0) @binding(3) var<storage, read> fields: array<FieldDesc>;
@group(0) @binding(4) var<storage, read_write> results: array<MotionOut>;

fn read_luma(buf_is_curr: bool, x: i32, y: i32) -> i32 {
    let idx = u32(y) * params.width + u32(x);
    var w = 0u;
    if (buf_is_curr) {
        w = curr_words[idx >> 2u];
    } else {
        w = prev_words[idx >> 2u];
    }
    return i32((w >> ((idx & 3u) * 8u)) & 0xFFu);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fi = gid.x;
    if (fi >= params.num_fields) {
        return;
    }
    let f = fields[fi];
    let half = f.size / 2;
    let px0 = f.x - half;
    let py0 = f.y - half;
    let w = i32(params.width);
    let h = i32(params.height);
    let step = max(params.step_size, 1);

    var best_sad = 0xFFFFFFFFu;
    var best_cnt = 0u;
    var best_dx = 0;
    var best_dy = 0;

    for (var dy = -params.max_shift; dy <= params.max_shift; dy = dy + step) {
        for (var dx = -params.max_shift; dx <= params.max_shift; dx = dx + step) {
            let sx = dx + params.init_dx;
            let sy = dy + params.init_dy;
            var sad = 0u;
            var cnt = 0u;
            for (var ry = 0; ry < f.size; ry = ry + 1) {
                let py = py0 + ry;
                let cy = py + sy;
                if (py < 0 || py >= h || cy < 0 || cy >= h) {
                    continue;
                }
                for (var rx = 0; rx < f.size; rx = rx + 1) {
                    let px = px0 + rx;
                    let cx = px + sx;
                    if (px < 0 || px >= w || cx < 0 || cx >= w) {
                        continue;
                    }
                    let a = read_luma(false, px, py);
                    let b = read_luma(true, cx, cy);
                    sad = sad + u32(abs(a - b));
                    cnt = cnt + 1u;
                }
            }
            if (cnt > 0u && sad < best_sad) {
                best_sad = sad;
                best_cnt = cnt;
                best_dx = sx;
                best_dy = sy;
            }
        }
    }

    results[fi] = MotionOut(best_dx, best_dy, best_sad, best_cnt);
}
