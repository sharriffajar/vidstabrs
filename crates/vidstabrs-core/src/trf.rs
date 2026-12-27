//! `.trf` transform file serialization and deserialization (`VID.STAB 1` ASCII and legacy formats).

use std::fmt::Write as _;

use crate::types::{Field, LocalMotion, MotionDetectConfig, Transform, Vec2i, VsError};

/// Safety limit on local motion entries per frame when parsing untrusted `.trf` files.
pub const MAX_MOTIONS_PER_FRAME: usize = 65_536;
/// Safety limit on total frames when parsing untrusted `.trf` files.
pub const MAX_TRF_FRAMES: usize = 10_000_000;

/// Format the `VID.STAB 1` header written by `vsPrepareFile`.
pub fn format_trf_header(conf: &MotionDetectConfig) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "VID.STAB 1");
    let _ = writeln!(s, "#      accuracy = {}", conf.accuracy);
    let _ = writeln!(s, "#     shakiness = {}", conf.shakiness);
    let _ = writeln!(s, "#      stepsize = {}", conf.step_size);
    let _ = writeln!(s, "#   mincontrast = {:.6}", conf.contrast_threshold);
    s
}

/// Format a single `LocalMotion` entry as `(LM vx vy fx fy size contrast match)`.
pub fn format_local_motion(lm: &LocalMotion) -> String {
    format!(
        "(LM {} {} {} {} {} {:.6} {:.6})",
        lm.v.x, lm.v.y, lm.f.x, lm.f.y, lm.f.size, lm.contrast, lm.match_quality
    )
}

/// Format a single frame's local motions line matching `vsWriteToFile` (`VID.STAB 1`).
pub fn format_frame_motions(frame_num: i32, motions: &[LocalMotion]) -> String {
    let mut out = String::new();
    let _ = write!(out, "Frame {} (List {} [", frame_num, motions.len());
    for (i, lm) in motions.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "(LM {} {} {} {} {} {:.6} {:.6})",
            lm.v.x, lm.v.y, lm.f.x, lm.f.y, lm.f.size, lm.contrast, lm.match_quality
        );
    }
    out.push_str("])\n");
    out
}

/// Parse a `VID.STAB <version>` header line, returning the version number if present.
pub fn parse_file_version(content: &str) -> Option<i32> {
    let first = content.lines().next()?.trim();
    let rest = first.strip_prefix("VID.STAB")?.trim();
    rest.parse::<i32>().ok()
}

/// Parse a single `(LM vx vy fx fy size contrast match)` entry.
pub fn parse_local_motion_str(s: &str) -> Result<LocalMotion, VsError> {
    let trimmed = s.trim();
    let inner = trimmed
        .strip_prefix("(LM")
        .and_then(|r| r.strip_suffix(')'))
        .ok_or_else(|| VsError::InvalidTrf(format!("malformed LM entry: {trimmed}")))?;
    let mut it = inner.split_whitespace();
    let vx = parse_next_i32(&mut it, "vx")?;
    let vy = parse_next_i32(&mut it, "vy")?;
    let fx = parse_next_i32(&mut it, "fx")?;
    let fy = parse_next_i32(&mut it, "fy")?;
    let size = parse_next_i32(&mut it, "size")?;
    let contrast = parse_next_f64(&mut it, "contrast")?;
    let match_quality = parse_next_f64(&mut it, "match")?;
    if !contrast.is_finite() || !match_quality.is_finite() {
        return Err(VsError::InvalidTrf("non-finite float in LM entry".into()));
    }
    Ok(LocalMotion {
        v: Vec2i { x: vx, y: vy },
        f: Field {
            x: fx,
            y: fy,
            size,
        },
        contrast,
        match_quality,
    })
}

/// Parse an entire `VID.STAB 1` ASCII `.trf` file into per-frame local motion lists.
///
/// Tolerates comments (`# ...`) and blank lines. Rejects malformed lines, non-finite floats,
/// and excessive counts without panicking or causing unbounded allocations.
pub fn parse_local_motions_file(content: &str) -> Result<Vec<Vec<LocalMotion>>, VsError> {
    let mut frames: Vec<Vec<LocalMotion>> = Vec::new();
    for (line_idx, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("VID.STAB") {
            continue;
        }
        if !line.starts_with("Frame ") {
            continue;
        }
        if frames.len() >= MAX_TRF_FRAMES {
            return Err(VsError::InvalidTrf("too many frames in .trf file".into()));
        }
        let open_bracket = line.find('[').ok_or_else(|| {
            VsError::InvalidTrf(format!("line {}: missing '[' in frame record", line_idx + 1))
        })?;
        let close_bracket = line.rfind(']').ok_or_else(|| {
            VsError::InvalidTrf(format!("line {}: missing ']' in frame record", line_idx + 1))
        })?;
        if close_bracket < open_bracket {
            return Err(VsError::InvalidTrf(format!(
                "line {}: inverted brackets in frame record",
                line_idx + 1
            )));
        }

        let inside = line[open_bracket + 1..close_bracket].trim();
        let mut motions = Vec::new();
        if !inside.is_empty() {
            // Split on "),(" while preserving parentheses.
            let mut start = 0usize;
            let bytes = inside.as_bytes();
            let mut depth = 0i32;
            for (i, &b) in bytes.iter().enumerate() {
                match b {
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth < 0 {
                            return Err(VsError::InvalidTrf(format!(
                                "line {}: unmatched ')' in LM list",
                                line_idx + 1
                            )));
                        }
                    }
                    b',' if depth == 0 => {
                        let chunk = inside[start..i].trim();
                        if !chunk.is_empty() {
                            if motions.len() >= MAX_MOTIONS_PER_FRAME {
                                return Err(VsError::InvalidTrf(
                                    "too many local motions in frame".into(),
                                ));
                            }
                            motions.push(parse_local_motion_str(chunk)?);
                        }
                        start = i + 1;
                    }
                    _ => {}
                }
            }
            if depth != 0 {
                return Err(VsError::InvalidTrf(format!(
                    "line {}: unclosed '(' in LM list",
                    line_idx + 1
                )));
            }
            let tail = inside[start..].trim();
            if !tail.is_empty() {
                if motions.len() >= MAX_MOTIONS_PER_FRAME {
                    return Err(VsError::InvalidTrf("too many local motions in frame".into()));
                }
                motions.push(parse_local_motion_str(tail)?);
            }
        }
        frames.push(motions);
    }
    Ok(frames)
}

/// Parse legacy `libvidstab` old transform format (`frame x y alpha zoom extra` per line).
pub fn parse_old_transforms(content: &str) -> Result<Vec<Transform>, VsError> {
    let mut ts = Vec::new();
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("VID.STAB") {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 4 {
            continue;
        }
        let x = parts
            .get(1)
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .ok_or_else(|| VsError::InvalidTrf("invalid x in old transform".into()))?;
        let y = parts
            .get(2)
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .ok_or_else(|| VsError::InvalidTrf("invalid y in old transform".into()))?;
        let alpha = parts
            .get(3)
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .ok_or_else(|| VsError::InvalidTrf("invalid alpha in old transform".into()))?;
        let zoom = parts
            .get(4)
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);
        let extra = parts
            .get(5)
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        ts.push(Transform {
            x,
            y,
            alpha,
            zoom,
            barrel: 0.0,
            rshutter: 0.0,
            extra,
        });
    }
    Ok(ts)
}

fn parse_next_i32<'a>(it: &mut impl Iterator<Item = &'a str>, name: &str) -> Result<i32, VsError> {
    it.next()
        .ok_or_else(|| VsError::InvalidTrf(format!("missing {name}")))?
        .parse::<i32>()
        .map_err(|_| VsError::InvalidTrf(format!("invalid integer {name}")))
}

fn parse_next_f64<'a>(it: &mut impl Iterator<Item = &'a str>, name: &str) -> Result<f64, VsError> {
    it.next()
        .ok_or_else(|| VsError::InvalidTrf(format!("missing {name}")))?
        .parse::<f64>()
        .map_err(|_| VsError::InvalidTrf(format!("invalid float {name}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_trf_ascii() {
        let conf = MotionDetectConfig::default();
        let mut doc = format_trf_header(&conf);
        let f1: Vec<LocalMotion> = vec![];
        let f2 = vec![
            LocalMotion {
                v: Vec2i { x: -2, y: 3 },
                f: Field {
                    x: 80,
                    y: 60,
                    size: 32,
                },
                contrast: 0.673039,
                match_quality: 1.261719,
            },
            LocalMotion {
                v: Vec2i { x: 0, y: 0 },
                f: Field {
                    x: 121,
                    y: 39,
                    size: 32,
                },
                contrast: 0.800745,
                match_quality: 0.0,
            },
        ];
        doc.push_str(&format_frame_motions(1, &f1));
        doc.push_str(&format_frame_motions(2, &f2));

        assert_eq!(parse_file_version(&doc), Some(1));
        let parsed = parse_local_motions_file(&doc).unwrap();
        assert_eq!(parsed.len(), 2);
        assert!(parsed[0].is_empty());
        assert_eq!(parsed[1].len(), 2);
        assert_eq!(parsed[1][0].v, Vec2i { x: -2, y: 3 });
        assert!((parsed[1][0].contrast - 0.673039).abs() < 1e-6);
    }

    #[test]
    fn reject_corrupt_trf_without_panic() {
        assert!(parse_local_motions_file("Frame 1 (List 1 [(LM 0 0 1 2 3 nan 0.0)])\n").is_err());
        assert!(parse_local_motions_file("Frame 1 (List 1 [(LM 0 0 1 2)])\n").is_err());
        assert!(parse_local_motions_file("Frame 1 ][\n").is_err());
        assert!(parse_local_motions_file("Frame 1 [(LM 0 0 1 2 3 0.5 0.1\n").is_err());
    }
}
