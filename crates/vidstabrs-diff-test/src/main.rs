//! Differential parity harness comparing `vidstabrs` against system `libvidstab.so.1.1`
//! via live FFmpeg `LD_PRELOAD` execution.
//!
//! Produces `report.json` and an interactive self-contained `report.html` with
//! trajectory visualizations for `(dx, dy, da)`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use vidstabrs_core::{
    parse_local_motions_file, simple_motions_to_transform, FrameInfo, Transform,
};

struct Scenario {
    name: &'static str,
    width: i32,
    height: i32,
    lavfi: &'static str,
    vf_gen: &'static str,
    smoothing: i32,
    shakiness: i32,
    accuracy: i32,
}

#[derive(Debug)]
struct ScenarioResult {
    name: &'static str,
    frames: usize,
    max_dx_err: f64,
    max_dy_err: f64,
    max_da_err: f64,
    mean_dx_err: f64,
    mean_dy_err: f64,
    jitter_mad: f64,
    sys_stable_mad: f64,
    rs_stable_mad: f64,
    cross_psnr_avg: f64,
    sys_path: Vec<Transform>,
    rs_path: Vec<Transform>,
}

fn run_cmd(cmd: &mut Command) -> Result<String, String> {
    let out = cmd
        .output()
        .map_err(|e| format!("failed to spawn {:?}: {e}", cmd.get_program()))?;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    if !out.status.success() {
        return Err(format!(
            "command {:?} failed ({:?}):\n{stderr}",
            cmd.get_program(),
            out.status.code()
        ));
    }
    Ok(format!("{stdout}\n{stderr}"))
}

fn compute_mad(raw_y_path: &Path, width: usize, height: usize) -> Result<f64, String> {
    let data = fs::read(raw_y_path).map_err(|e| format!("read {}: {e}", raw_y_path.display()))?;
    let fsz = width * height;
    if fsz == 0 || data.len() < fsz * 2 {
        return Ok(0.0);
    }
    let n = data.len() / fsz;
    let mut sum = 0.0f64;
    for i in 1..n {
        let prev = &data[(i - 1) * fsz..i * fsz];
        let curr = &data[i * fsz..(i + 1) * fsz];
        let mut d = 0u64;
        for (&a, &b) in prev.iter().zip(curr.iter()) {
            d += a.abs_diff(b) as u64;
        }
        sum += d as f64 / fsz as f64;
    }
    Ok(sum / (n - 1) as f64)
}

fn parse_psnr_avg(output: &str) -> f64 {
    for line in output.lines() {
        if let Some(pos) = line.find("average:") {
            let rest = &line[pos + "average:".len()..];
            let token = rest.split_whitespace().next().unwrap_or("0");
            if let Ok(v) = token.parse::<f64>() {
                return v;
            }
        }
    }
    0.0
}

fn trf_to_transforms(path: &Path, fi: &FrameInfo) -> Result<Vec<Transform>, String> {
    let content = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let frames = parse_local_motions_file(&content).map_err(|e| format!("parse trf: {e}"))?;
    Ok(frames
        .iter()
        .map(|lms| simple_motions_to_transform(fi, lms))
        .collect())
}

const SYS_SO: &str = "/lib/x86_64-linux-gnu/libvidstab.so.1.1";

fn run_sys_ffmpeg() -> Command {
    let mut c = Command::new("ffmpeg");
    c.env_remove("LD_LIBRARY_PATH");
    c.env("LD_PRELOAD", SYS_SO);
    c
}

fn run_rs_ffmpeg(so_path: &Path) -> Command {
    let mut c = Command::new("ffmpeg");
    c.env_remove("LD_LIBRARY_PATH");
    c.env("LD_PRELOAD", so_path);
    c
}

fn run_scenario(sc: &Scenario, so_path: &Path, work_dir: &Path) -> Result<ScenarioResult, String> {
    let input_mp4 = work_dir.join(format!("{}_in.mp4", sc.name));
    let sys_trf = work_dir.join(format!("{}_sys.trf", sc.name));
    let rs_trf = work_dir.join(format!("{}_rs.trf", sc.name));
    let sys_mp4 = work_dir.join(format!("{}_sys.mp4", sc.name));
    let rs_mp4 = work_dir.join(format!("{}_rs.mp4", sc.name));
    let cross_mp4 = work_dir.join(format!("{}_cross.mp4", sc.name));
    let in_raw = work_dir.join(format!("{}_in.raw", sc.name));
    let sys_raw = work_dir.join(format!("{}_sys.raw", sc.name));
    let rs_raw = work_dir.join(format!("{}_rs.raw", sc.name));

    // 1. Generate synthetic video
    run_cmd(Command::new("ffmpeg").args([
        "-y",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        sc.lavfi,
        "-vf",
        sc.vf_gen,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        input_mp4.to_str().unwrap(),
    ]))?;

    let detect_vf = format!(
        "vidstabdetect=shakiness={}:accuracy={}:result=",
        sc.shakiness, sc.accuracy
    );

    // 2. System Pass 1 & 2
    run_cmd(run_sys_ffmpeg().args([
        "-y",
        "-loglevel",
        "error",
        "-i",
        input_mp4.to_str().unwrap(),
        "-vf",
        &format!("{detect_vf}{}", sys_trf.display()),
        "-f",
        "null",
        "-",
    ]))?;
    run_cmd(run_sys_ffmpeg().args([
        "-y",
        "-loglevel",
        "error",
        "-i",
        input_mp4.to_str().unwrap(),
        "-vf",
        &format!(
            "vidstabtransform=input={}:smoothing={}",
            sys_trf.display(),
            sc.smoothing
        ),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        sys_mp4.to_str().unwrap(),
    ]))?;

    // 3. vidstabrs Pass 1 & 2 (LD_PRELOAD)
    run_cmd(run_rs_ffmpeg(so_path).args([
        "-y",
        "-loglevel",
        "error",
        "-i",
        input_mp4.to_str().unwrap(),
        "-vf",
        &format!("{detect_vf}{}", rs_trf.display()),
        "-f",
        "null",
        "-",
    ]))?;
    run_cmd(run_rs_ffmpeg(so_path).args([
        "-y",
        "-loglevel",
        "error",
        "-i",
        input_mp4.to_str().unwrap(),
        "-vf",
        &format!(
            "vidstabtransform=input={}:smoothing={}",
            rs_trf.display(),
            sc.smoothing
        ),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        rs_mp4.to_str().unwrap(),
    ]))?;

    // 4. Cross-compat: vidstabrs .trf -> system vidstabtransform
    run_cmd(run_sys_ffmpeg().args([
        "-y",
        "-loglevel",
        "error",
        "-i",
        input_mp4.to_str().unwrap(),
        "-vf",
        &format!(
            "vidstabtransform=input={}:smoothing={}",
            rs_trf.display(),
            sc.smoothing
        ),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        cross_mp4.to_str().unwrap(),
    ]))?;

    // 5. Extract grayscale planes for MAD stability metric
    for (mp4, raw) in [(&input_mp4, &in_raw), (&sys_mp4, &sys_raw), (&rs_mp4, &rs_raw)] {
        run_cmd(Command::new("ffmpeg").args([
            "-y",
            "-loglevel",
            "error",
            "-i",
            mp4.to_str().unwrap(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            raw.to_str().unwrap(),
        ]))?;
    }

    let w = sc.width as usize;
    let h = sc.height as usize;
    let jitter_mad = compute_mad(&in_raw, w, h)?;
    let sys_stable_mad = compute_mad(&sys_raw, w, h)?;
    let rs_stable_mad = compute_mad(&rs_raw, w, h)?;

    // 6. Cross-PSNR (Pass 1 detect parity via same system transform)
    let psnr_out = run_cmd(Command::new("ffmpeg").args([
        "-loglevel",
        "info",
        "-i",
        sys_mp4.to_str().unwrap(),
        "-i",
        cross_mp4.to_str().unwrap(),
        "-lavfi",
        "psnr",
        "-f",
        "null",
        "-",
    ]))?;
    let cross_psnr_avg = parse_psnr_avg(&psnr_out);

    // 7. Compare per-frame estimated transforms
    let fi = FrameInfo::init(sc.width, sc.height, 1).unwrap();
    let sys_ts = trf_to_transforms(&sys_trf, &fi)?;
    let rs_ts = trf_to_transforms(&rs_trf, &fi)?;
    let n = sys_ts.len().min(rs_ts.len());

    let mut max_dx_err = 0.0f64;
    let mut max_dy_err = 0.0f64;
    let mut max_da_err = 0.0f64;
    let mut sum_dx_err = 0.0f64;
    let mut sum_dy_err = 0.0f64;

    for i in 0..n {
        let edx = (sys_ts[i].x - rs_ts[i].x).abs();
        let edy = (sys_ts[i].y - rs_ts[i].y).abs();
        let eda = (sys_ts[i].alpha - rs_ts[i].alpha).abs();
        max_dx_err = max_dx_err.max(edx);
        max_dy_err = max_dy_err.max(edy);
        max_da_err = max_da_err.max(eda);
        sum_dx_err += edx;
        sum_dy_err += edy;
    }

    let denom = n.max(1) as f64;
    Ok(ScenarioResult {
        name: sc.name,
        frames: n,
        max_dx_err,
        max_dy_err,
        max_da_err,
        mean_dx_err: sum_dx_err / denom,
        mean_dy_err: sum_dy_err / denom,
        jitter_mad,
        sys_stable_mad,
        rs_stable_mad,
        cross_psnr_avg,
        sys_path: sys_ts,
        rs_path: rs_ts,
    })
}

fn write_json_report(path: &Path, results: &[ScenarioResult]) -> Result<(), String> {
    let mut json = String::from("{\n  \"scenarios\": [\n");
    for (i, r) in results.iter().enumerate() {
        if i > 0 {
            json.push_str(",\n");
        }
        json.push_str(&format!(
            "    {{\n      \"name\": \"{}\",\n      \"frames\": {},\n      \"mean_dx_err\": {:.4},\n      \"mean_dy_err\": {:.4},\n      \"max_dx_err\": {:.4},\n      \"max_dy_err\": {:.4},\n      \"max_da_err\": {:.6},\n      \"jitter_mad\": {:.4},\n      \"sys_stable_mad\": {:.4},\n      \"rs_stable_mad\": {:.4},\n      \"cross_psnr_avg\": {:.4}\n    }}",
            r.name, r.frames, r.mean_dx_err, r.mean_dy_err, r.max_dx_err, r.max_dy_err,
            r.max_da_err, r.jitter_mad, r.sys_stable_mad, r.rs_stable_mad, r.cross_psnr_avg
        ));
    }
    json.push_str("\n  ]\n}\n");
    fs::write(path, json).map_err(|e| format!("write {}: {e}", path.display()))
}

fn svg_polyline(values: &[f64], width: f64, height: f64, min_v: f64, max_v: f64) -> String {
    let n = values.len();
    if n == 0 {
        return String::new();
    }
    let span = (max_v - min_v).max(1e-6);
    let mut pts = String::new();
    for (i, &v) in values.iter().enumerate() {
        let x = if n > 1 {
            (i as f64 / (n - 1) as f64) * width
        } else {
            0.0
        };
        let y = height - ((v - min_v) / span) * height;
        pts.push_str(&format!("{x:.1},{y:.1} "));
    }
    pts
}

fn write_html_report(path: &Path, results: &[ScenarioResult]) -> Result<(), String> {
    let mut html = String::from(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>vidstabrs Differential Parity Report</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0f1115; color: #e6e9ef; }
  h1 { margin: 0 0 8px; }
  .sub { color: #9aa3b2; margin-bottom: 24px; }
  table { border-collapse: collapse; width: 100%; margin-bottom: 28px; background: #161a22; border-radius: 8px; overflow: hidden; }
  th, td { padding: 10px 12px; border-bottom: 1px solid #262c38; text-align: right; font-variant-numeric: tabular-nums; }
  th:first-child, td:first-child { text-align: left; }
  th { background: #1e2430; color: #b7c0d1; font-weight: 600; }
  .card { background: #161a22; border: 1px solid #262c38; border-radius: 10px; padding: 16px; margin-bottom: 20px; }
  .legend { font-size: 12px; color: #9aa3b2; margin-bottom: 8px; }
  .sys { color: #56b6c2; font-weight: 600; }
  .rs { color: #e5c07b; font-weight: 600; }
  svg { width: 100%; height: 180px; background: #0c0e12; border-radius: 6px; }
</style>
</head>
<body>
<h1>vidstabrs Differential Parity Report</h1>
<div class="sub">Oracle: /lib/x86_64-linux-gnu/libvidstab.so.1.1 vs LD_PRELOAD target/release/libvidstab.so.1.1 (no libgomp.so.1)</div>
<table>
  <thead>
    <tr>
      <th>Scenario</th><th>Frames</th><th>Mean dx err (px)</th><th>Mean dy err (px)</th>
      <th>Max da err (rad)</th><th>Jitter MAD</th><th>sys MAD</th><th>rs MAD</th><th>Cross PSNR (dB)</th>
    </tr>
  </thead>
  <tbody>
"#,
    );

    for r in results {
        html.push_str(&format!(
            "    <tr><td>{}</td><td>{}</td><td>{:.3}</td><td>{:.3}</td><td>{:.5}</td><td>{:.2}</td><td>{:.2}</td><td>{:.2}</td><td>{:.2}</td></tr>\n",
            r.name, r.frames, r.mean_dx_err, r.mean_dy_err, r.max_da_err,
            r.jitter_mad, r.sys_stable_mad, r.rs_stable_mad, r.cross_psnr_avg
        ));
    }
    html.push_str("  </tbody>\n</table>\n");

    for r in results {
        let sys_dx: Vec<f64> = r.sys_path.iter().map(|t| t.x).collect();
        let rs_dx: Vec<f64> = r.rs_path.iter().map(|t| t.x).collect();
        let sys_dy: Vec<f64> = r.sys_path.iter().map(|t| t.y).collect();
        let rs_dy: Vec<f64> = r.rs_path.iter().map(|t| t.y).collect();
        let min_x = sys_dx
            .iter()
            .chain(rs_dx.iter())
            .copied()
            .fold(f64::INFINITY, f64::min)
            - 1.0;
        let max_x = sys_dx
            .iter()
            .chain(rs_dx.iter())
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            + 1.0;
        let min_y = sys_dy
            .iter()
            .chain(rs_dy.iter())
            .copied()
            .fold(f64::INFINITY, f64::min)
            - 1.0;
        let max_y = sys_dy
            .iter()
            .chain(rs_dy.iter())
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            + 1.0;

        html.push_str(&format!(
            r##"<div class="card">
  <h3>{} — dx(t) &amp; dy(t)</h3>
  <div class="legend"><span class="sys">■ system libvidstab.so.1.1</span> &nbsp; <span class="rs">■ vidstabrs (LD_PRELOAD)</span></div>
  <svg viewBox="0 0 800 180" preserveAspectRatio="none">
    <polyline fill="none" stroke="#56b6c2" stroke-width="2" points="{}" />
    <polyline fill="none" stroke="#e5c07b" stroke-width="2" stroke-dasharray="4 3" points="{}" />
  </svg>
  <svg viewBox="0 0 800 180" preserveAspectRatio="none" style="margin-top:8px">
    <polyline fill="none" stroke="#56b6c2" stroke-width="2" points="{}" />
    <polyline fill="none" stroke="#e5c07b" stroke-width="2" stroke-dasharray="4 3" points="{}" />
  </svg>
</div>
"##,
            r.name,
            svg_polyline(&sys_dx, 800.0, 180.0, min_x, max_x),
            svg_polyline(&rs_dx, 800.0, 180.0, min_x, max_x),
            svg_polyline(&sys_dy, 800.0, 180.0, min_y, max_y),
            svg_polyline(&rs_dy, 800.0, 180.0, min_y, max_y),
        ));
    }

    html.push_str("</body>\n</html>\n");
    fs::write(path, html).map_err(|e| format!("write {}: {e}", path.display()))
}

fn main() {
    let so_path = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("./target/release/libvidstab.so.1.1"));
    let out_dir = env::args()
        .nth(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/vidstabrs_diff"));

    if !so_path.exists() {
        eprintln!("error: {} not found. Run `cargo build --release -p vidstabrs-capi` first.", so_path.display());
        std::process::exit(1);
    }
    fs::create_dir_all(&out_dir).expect("create output dir");

    let scenarios = [
        Scenario {
            name: "handheld_jitter",
            width: 280,
            height: 200,
            lavfi: "testsrc=duration=1.0:size=320x240:rate=25",
            vf_gen: "crop=280:200:20+10*sin(2*PI*t*3):20+8*cos(2*PI*t*2),format=yuv420p",
            smoothing: 10,
            shakiness: 5,
            accuracy: 10,
        },
        Scenario {
            name: "synthetic_pan",
            width: 256,
            height: 192,
            lavfi: "testsrc=duration=1.0:size=320x240:rate=25",
            vf_gen: "crop=256:192:4+56*t:24,format=yuv420p",
            smoothing: 10,
            shakiness: 5,
            accuracy: 10,
        },
        Scenario {
            name: "rotation_wobble",
            width: 280,
            height: 200,
            lavfi: "testsrc=duration=1.0:size=320x240:rate=25",
            vf_gen: "rotate=0.05*sin(2*PI*t*2),crop=280:200:20:20,format=yuv420p",
            smoothing: 10,
            shakiness: 5,
            accuracy: 10,
        },
        Scenario {
            name: "luminance_flicker",
            width: 280,
            height: 200,
            lavfi: "testsrc=duration=1.0:size=320x240:rate=25",
            vf_gen: "crop=280:200:20+6*sin(2*PI*t*3):20+4*cos(2*PI*t*2),eq=brightness='0.06*sin(2*PI*t*5)',format=yuv420p",
            smoothing: 10,
            shakiness: 5,
            accuracy: 10,
        },
        Scenario {
            name: "low_contrast",
            width: 280,
            height: 200,
            lavfi: "testsrc=duration=0.8:size=320x240:rate=25",
            vf_gen: "eq=contrast=0.2,crop=280:200:20+4*sin(2*PI*t*2):20,format=yuv420p",
            smoothing: 8,
            shakiness: 5,
            accuracy: 10,
        },
    ];

    println!("vidstabrs-diff-test v{} (oracle: libvidstab.so.1.1)", vidstabrs_core::VERSION);
    let mut results = Vec::new();
    for sc in &scenarios {
        match run_scenario(sc, &so_path, &out_dir) {
            Ok(r) => {
                println!(
                    "  [{:<18}] frames={:2}  mean_err=({:.3}, {:.3}) px  max_da={:.5} rad  MAD: {:.2} -> sys {:.2} / rs {:.2}  cross_psnr={:.2} dB",
                    r.name,
                    r.frames,
                    r.mean_dx_err,
                    r.mean_dy_err,
                    r.max_da_err,
                    r.jitter_mad,
                    r.sys_stable_mad,
                    r.rs_stable_mad,
                    r.cross_psnr_avg
                );
                results.push(r);
            }
            Err(e) => {
                eprintln!("  [{:<18}] FAILED: {e}", sc.name);
                std::process::exit(1);
            }
        }
    }

    let json_path = out_dir.join("report.json");
    let html_path = out_dir.join("report.html");
    write_json_report(&json_path, &results).expect("write report.json");
    write_html_report(&html_path, &results).expect("write report.html");
    println!("Reports written: {}, {}", json_path.display(), html_path.display());
}
