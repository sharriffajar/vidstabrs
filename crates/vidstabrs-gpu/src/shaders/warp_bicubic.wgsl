// Pass 2: Affine frame warp compute shader (bilinear + bicubic Catmull-Rom)
// Reads/writes tightly packed 8-bit grayscale planes stored in u32 arrays
// (4 pixels per u32) for broad Vulkan/Metal/DX12/WebGPU compatibility.

struct WarpParams {
    width: u32,
    height: u32,
    ca: f32,
    sa: f32,
    tx: f32,
    ty: f32,
    mode: u32,      // 2 = bilinear, 3 = bicubic
    border_val: u32,
};

@group(0) @binding(0) var<uniform> params: WarpParams;
@group(0) @binding(1) var<storage, read> src_words: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_words: array<u32>;

fn read_px(x: i32, y: i32) -> f32 {
    if (x < 0 || y < 0 || x >= i32(params.width) || y >= i32(params.height)) {
        return f32(params.border_val);
    }
    let idx = u32(y) * params.width + u32(x);
    let w = src_words[idx >> 2u];
    let shift = (idx & 3u) * 8u;
    return f32((w >> shift) & 0xFFu);
}

fn cubic(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
    let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
    let c = -0.5 * p0 + 0.5 * p2;
    let d = p1;
    return ((a * t + b) * t + c) * t + d;
}

fn sample_pixel(x: u32, y: u32) -> u32 {
    let w = f32(params.width);
    let h = f32(params.height);
    let cx = w * 0.5;
    let cy = h * 0.5;
    let dx = f32(x) - cx;
    let dy = f32(y) - cy;
    let sx = cx + params.ca * dx - params.sa * dy - params.tx;
    let sy = cy + params.sa * dx + params.ca * dy - params.ty;

    let x0 = i32(floor(sx));
    let y0 = i32(floor(sy));

    if (x0 < 0 || y0 < 0 || x0 >= i32(params.width) - 1 || y0 >= i32(params.height) - 1) {
        let nx = i32(round(sx));
        let ny = i32(round(sy));
        return u32(clamp(read_px(nx, ny), 0.0, 255.0));
    }

    let fx = sx - floor(sx);
    let fy = sy - floor(sy);

    if (params.mode == 3u && x0 >= 1 && y0 >= 1 && x0 < i32(params.width) - 2 && y0 < i32(params.height) - 2) {
        let r0 = cubic(read_px(x0 - 1, y0 - 1), read_px(x0, y0 - 1), read_px(x0 + 1, y0 - 1), read_px(x0 + 2, y0 - 1), fx);
        let r1 = cubic(read_px(x0 - 1, y0),     read_px(x0, y0),     read_px(x0 + 1, y0),     read_px(x0 + 2, y0),     fx);
        let r2 = cubic(read_px(x0 - 1, y0 + 1), read_px(x0, y0 + 1), read_px(x0 + 1, y0 + 1), read_px(x0 + 2, y0 + 1), fx);
        let r3 = cubic(read_px(x0 - 1, y0 + 2), read_px(x0, y0 + 2), read_px(x0 + 1, y0 + 2), read_px(x0 + 2, y0 + 2), fx);
        let val = cubic(r0, r1, r2, r3, fy);
        return u32(clamp(round(val), 0.0, 255.0));
    }

    let p00 = read_px(x0, y0);
    let p10 = read_px(x0 + 1, y0);
    let p01 = read_px(x0, y0 + 1);
    let p11 = read_px(x0 + 1, y0 + 1);
    let top = mix(p00, p10, fx);
    let bot = mix(p01, p11, fx);
    return u32(clamp(round(mix(top, bot, fy)), 0.0, 255.0));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word_idx = gid.x;
    let total_px = params.width * params.height;
    let base_px = word_idx * 4u;
    if (base_px >= total_px) {
        return;
    }

    var packed = 0u;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let idx = base_px + i;
        if (idx < total_px) {
            let y = idx / params.width;
            let x = idx - y * params.width;
            let px = sample_pixel(x, y);
            packed = packed | ((px & 0xFFu) << (i * 8u));
        }
    }
    dst_words[word_idx] = packed;
}
