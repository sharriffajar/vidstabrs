//! Hardening & edge-case tests for `vidstabrs-core`.

use vidstabrs_core::*;

#[test]
fn odd_and_tiny_frame_dimensions_never_panic() {
    for (w, h) in [(1, 1), (2, 2), (7, 5), (15, 13), (33, 27), (65, 49)] {
        for pf in [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11] {
            let fi = FrameInfo::init(w, h, pf).expect("valid format");
            let conf = MotionDetectConfig::default();
            let mut det = MotionDetector::new(fi, conf);
            let frame = Frame::allocate(fi);
            let m1 = det.detect_frame(&frame);
            let m2 = det.detect_frame(&frame);
            assert!(m1.is_empty());
            let _ = m2;

            let mut dst = Frame::allocate(fi);
            let t = Transform {
                x: 2.5,
                y: -1.5,
                alpha: 0.05,
                zoom: 3.0,
                ..Transform::null()
            };
            if fi.format.is_packed() {
                warp_packed(
                    &frame.planes[0],
                    frame.linesize[0],
                    &mut dst.planes[0],
                    dst.linesize[0],
                    w,
                    h,
                    fi.bytes_per_pixel as usize,
                    &t,
                    Interpolation::BiLinear,
                    BorderType::CropBorder,
                );
            } else {
                transform_planar(&frame, &mut dst, &t, Interpolation::BiCubic, BorderType::CropBorder);
            }
        }
    }
}

#[test]
fn extreme_or_invalid_stride_and_empty_slices_do_not_panic() {
    let fi = FrameInfo::init(32, 32, 1).unwrap();
    let mut det = MotionDetector::new(fi, MotionDetectConfig::default());
    assert!(det.detect_luma(&[], 0).is_empty());
    assert!(det.detect_luma(&[0u8; 16], 8).is_empty());
    assert!(det.detect_luma(&[0u8; 16], 1024).is_empty());

    let mut dst = vec![0u8; 32 * 32];
    warp_plane(
        &[],
        0,
        &mut dst,
        32,
        32,
        32,
        1.0,
        1.0,
        0.0,
        0.0,
        Interpolation::BiLinear,
        BorderType::CropBorder,
        0,
    );
    warp_plane(
        &[0u8; 32 * 32],
        32,
        &mut [],
        0,
        32,
        32,
        1.0,
        1.0,
        0.0,
        0.0,
        Interpolation::BiCubic,
        BorderType::KeepBorder,
        0,
    );
}

#[test]
fn motion_detector_recovers_exact_synthetic_shift() {
    let (w, h) = (160, 120);
    let fi = FrameInfo::init(w, h, 0).unwrap();
    let conf = MotionDetectConfig {
        shakiness: 5,
        accuracy: 10,
        step_size: 4,
        contrast_threshold: 0.2,
        ..Default::default()
    };
    let mut det = MotionDetector::new(fi, conf);

    let make_frame = |ox: i32, oy: i32| -> Frame {
        let mut f = Frame::allocate(fi);
        for y in 0..h {
            for x in 0..w {
                let px = x - ox;
                let py = y - oy;
                // Non-periodic high-contrast features for unique motion match.
                let mut v = 40u8;
                if (20..50).contains(&px) && (18..48).contains(&py) {
                    v = 230;
                } else if (80..115).contains(&px) && (40..75).contains(&py) {
                    v = 210;
                } else if (50..85).contains(&px) && (78..105).contains(&py) {
                    v = 240;
                } else if (118..145).contains(&px) && (22..60).contains(&py) {
                    v = 195;
                }
                f.planes[0][y as usize * f.linesize[0] + x as usize] = v;
            }
        }
        f
    };

    let f0 = make_frame(0, 0);
    let f1 = make_frame(6, -4);
    assert!(det.detect_frame(&f0).is_empty());
    let lms = det.detect_frame(&f1);
    assert!(!lms.is_empty());
    let tr = simple_motions_to_transform(&fi, &lms);
    // In libvidstab convention, image shifting (+6, -4) produces (-6, +4).
    assert!((tr.x + 6.0).abs() <= 0.5, "expected x≈-6, got {}", tr.x);
    assert!((tr.y - 4.0).abs() <= 0.5, "expected y≈+4, got {}", tr.y);
}

#[test]
fn fuzz_like_corrupt_trf_inputs_never_panic() {
    let samples = [
        "",
        "VID.STAB 999\n",
        "VID.STAB notanumber\n",
        "Frame 1\n",
        "Frame 1 (\n",
        "Frame 1 (List 1000000 [])\n",
        "Frame 1 (List 1 [(LM 1 2 3 4 5 inf -inf)])\n",
        "Frame 1 (List 1 [(LM 9999999999999999999 0 0 0 0 0 0)])\n",
        "Frame 1 (List 2 [),,(LM 0 0 1 1 8 0.5 0.1),(])\n",
        "# just a comment\n1 2 3\n",
    ];
    for s in samples {
        let _ = parse_file_version(s);
        let _ = parse_local_motions_file(s);
        let _ = parse_old_transforms(s);
    }
}

#[test]
fn invalid_frame_formats_and_dimensions_rejected() {
    assert!(FrameInfo::init(0, 100, 1).is_err());
    assert!(FrameInfo::init(100, -1, 1).is_err());
    assert!(FrameInfo::init(100, 100, -1).is_err());
    assert!(FrameInfo::init(100, 100, 8).is_err());
    assert!(FrameInfo::init(100, 100, 99).is_err());
}

#[test]
fn virtual_tripod_and_adaptive_zoom_work() {
    let fi = FrameInfo::init(320, 240, 1).unwrap();
    let conf = TransformConfig {
        relative: 0,
        smoothing: 0,
        opt_zoom: 2,
        zoom_speed: 0.25,
        ..Default::default()
    };
    let mut tr = Transformations::new(vec![
        Transform {
            x: 0.0,
            y: 0.0,
            ..Transform::null()
        },
        Transform {
            x: 10.0,
            y: 5.0,
            ..Transform::null()
        },
        Transform {
            x: 0.0,
            y: 0.0,
            ..Transform::null()
        },
    ]);
    preprocess_transforms(&fi, &conf, &mut tr);
    assert_eq!(tr.ts[1].x, 10.0);
    assert!(tr.ts[1].zoom > 0.0);
    assert!(tr.ts[2].zoom < tr.ts[1].zoom);
}
