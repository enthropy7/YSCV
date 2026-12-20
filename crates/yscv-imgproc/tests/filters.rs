// human9000, 2026-12-20. Reference checks for color conversion, spatial filters and byte-image paths.
use yscv_imgproc::{
    ImageU8, box_blur_3x3, box_blur_3x3_u8, clahe_u8, dilate_3x3, dilate_3x3_u8, erode_3x3,
    erode_3x3_u8, gaussian_blur_3x3, gaussian_blur_3x3_u8, gaussian_blur_5x5, grayscale_u8,
    histogram_u8, hsv_to_rgb, lab_to_rgb, median_blur_3x3, median_blur_3x3_u8, rgb_to_bgr,
    rgb_to_grayscale, rgb_to_hsv, rgb_to_hsv_u8, rgb_to_lab, rgb_to_yuv, sobel_3x3_gradients,
    sobel_3x3_magnitude_u8, yuv_to_rgb,
};
use yscv_tensor::Tensor;

fn tensor(h: usize, w: usize, c: usize, data: Vec<f32>) -> Tensor {
    Tensor::from_vec(vec![h, w, c], data).expect("valid HWC tensor")
}

fn neighborhood_reference(data: &[f32], h: usize, w: usize, c: usize, kind: u8) -> Vec<f32> {
    let mut out = vec![0.0; data.len()];
    for y in 0..h {
        for x in 0..w {
            for ch in 0..c {
                let mut values = Vec::new();
                let mut sum = 0.0;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let sy = y as isize + dy;
                        let sx = x as isize + dx;
                        if sy < 0 || sx < 0 || sy >= h as isize || sx >= w as isize {
                            continue;
                        }
                        let value = data[(sy as usize * w + sx as usize) * c + ch];
                        values.push(value);
                        sum += value;
                    }
                }
                let value = match kind {
                    0 => sum / values.len() as f32,
                    1 => values.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                    2 => values.iter().copied().fold(f32::INFINITY, f32::min),
                    _ => {
                        values.sort_by(f32::total_cmp);
                        values[values.len() / 2]
                    }
                };
                out[(y * w + x) * c + ch] = value;
            }
        }
    }
    out
}

#[test]
fn float_blurs_and_morphology_match_in_bounds_references_on_tails() {
    for (h, w, c) in [(1, 1, 1), (2, 7, 3), (9, 19, 1), (7, 13, 4), (33, 127, 3)] {
        let data: Vec<f32> = (0..h * w * c)
            .map(|i| ((i * 37 % 101) as f32 - 40.0) / 16.0)
            .collect();
        let image = tensor(h, w, c, data.clone());
        for (result, kind) in [
            (box_blur_3x3(&image).expect("box blur"), 0),
            (dilate_3x3(&image).expect("dilation"), 1),
            (erode_3x3(&image).expect("erosion"), 2),
            (median_blur_3x3(&image).expect("median"), 3),
        ] {
            let expected = neighborhood_reference(&data, h, w, c, kind);
            assert_eq!(result.shape(), &[h, w, c]);
            for (i, (&a, &b)) in result.data().iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() < 1e-6,
                    "kind={kind}, shape={h}x{w}x{c}, i={i}, actual={a}, expected={b}"
                );
            }
        }
    }
}

#[test]
fn gaussian_zero_padding_and_sobel_are_checked_at_edges_and_odd_widths() {
    let (h, w, c) = (7, 19, 1);
    let data: Vec<f32> = (0..h * w).map(|i| ((i * 13 % 47) as f32) / 32.0).collect();
    let image = tensor(h, w, c, data.clone());
    let blurred = gaussian_blur_3x3(&image).expect("gaussian blur");
    let kernel = [1.0, 2.0, 1.0];
    let mut expected = vec![0.0; h * w];
    for y in 0..h {
        for x in 0..w {
            for ky in 0..3 {
                for kx in 0..3 {
                    let iy = y as isize + ky as isize - 1;
                    let ix = x as isize + kx as isize - 1;
                    if iy >= 0 && ix >= 0 && iy < h as isize && ix < w as isize {
                        expected[y * w + x] +=
                            data[iy as usize * w + ix as usize] * kernel[ky] * kernel[kx] / 16.0;
                    }
                }
            }
        }
    }
    for (i, (&a, &b)) in blurred.data().iter().zip(&expected).enumerate() {
        assert!((a - b).abs() < 2e-6, "gaussian i={i}: {a} != {b}");
    }
    let (gx, gy) = sobel_3x3_gradients(&image).expect("sobel gradients");
    for y in 0..h {
        for x in 0..w {
            let mut rx = 0.0;
            let mut ry = 0.0;
            for ky in 0..3 {
                for kx in 0..3 {
                    let iy = y as isize + ky as isize - 1;
                    let ix = x as isize + kx as isize - 1;
                    if iy >= 0 && ix >= 0 && iy < h as isize && ix < w as isize {
                        let v = data[iy as usize * w + ix as usize];
                        rx += v * [-1.0, 0.0, 1.0][kx] * [1.0, 2.0, 1.0][ky];
                        ry += v * [-1.0, 0.0, 1.0][ky] * [1.0, 2.0, 1.0][kx];
                    }
                }
            }
            let i = y * w + x;
            assert!((gx.data()[i] - rx).abs() < 1e-6);
            assert!((gy.data()[i] - ry).abs() < 1e-6);
        }
    }
    let wide = tensor(3, 5, 3, vec![0.25; 45]);
    assert_eq!(
        gaussian_blur_5x5(&wide).expect("5x5 gaussian").data(),
        wide.data()
    );
}

#[test]
fn color_conversions_cover_small_parallel_and_simd_tail_shapes() {
    for (h, w) in [(1, 1), (1, 7), (3, 5), (17, 257), (24, 257)] {
        let data: Vec<f32> = (0..h * w * 3)
            .map(|i| (i * 19 % 251) as f32 / 255.0)
            .collect();
        let input = tensor(h, w, 3, data.clone());
        let gray = rgb_to_grayscale(&input).expect("grayscale");
        let yuv = rgb_to_yuv(&input).expect("rgb to yuv");
        let bgr = rgb_to_bgr(&input).expect("channel swap");
        assert_eq!(gray.shape(), &[h, w, 1]);
        assert_eq!(yuv.shape(), &[h, w, 3]);
        for p in 0..h * w {
            let r = data[p * 3];
            let g = data[p * 3 + 1];
            let b = data[p * 3 + 2];
            assert!((gray.data()[p] - (0.299 * r + 0.587 * g + 0.114 * b)).abs() < 2e-5);
            assert!((yuv.data()[p * 3] - (0.299 * r + 0.587 * g + 0.114 * b)).abs() < 2e-5);
            assert_eq!(&bgr.data()[p * 3..p * 3 + 3], &[b, g, r]);
        }
        let back = yuv_to_rgb(&yuv).expect("yuv to rgb");
        for (i, (&a, &b)) in back.data().iter().zip(&data).enumerate() {
            assert!((a - b).abs() < 3e-4, "YUV roundtrip i={i}: {a} != {b}");
        }
        let hsv = rgb_to_hsv(&input).expect("rgb to hsv");
        let roundtrip = hsv_to_rgb(&hsv).expect("hsv to rgb");
        for (i, (&a, &b)) in roundtrip.data().iter().zip(&data).enumerate() {
            assert!((a - b).abs() < 2e-5, "HSV roundtrip i={i}: {a} != {b}");
        }
        let lab = rgb_to_lab(&input).expect("rgb to lab");
        let lab_back = lab_to_rgb(&lab).expect("lab to rgb");
        for (i, (&a, &b)) in lab_back.data().iter().zip(&data).enumerate() {
            assert!((a - b).abs() < 0.025, "Lab roundtrip i={i}: {a} != {b}");
        }
    }
}

fn byte_image(h: usize, w: usize, c: usize) -> ImageU8 {
    ImageU8::new(
        (0..h * w * c).map(|i| (i * 29 % 253) as u8).collect(),
        h,
        w,
        c,
    )
    .expect("valid image")
}

#[test]
fn byte_filters_match_scalar_windows_and_preserve_borders() {
    for (h, w) in [
        (1, 1),
        (3, 7),
        (3, 32),
        (9, 35),
        (9, 64),
        (65, 67),
        (65, 96),
    ] {
        let input = byte_image(h, w, 1);
        let src = input.data();
        let dilated = dilate_3x3_u8(&input).expect("dilation");
        let eroded = erode_3x3_u8(&input).expect("erosion");
        let gaussian = gaussian_blur_3x3_u8(&input).expect("Gaussian");
        let mean = box_blur_3x3_u8(&input).expect("box");
        let median = median_blur_3x3_u8(&input).expect("median");
        let sobel = sobel_3x3_magnitude_u8(&input).expect("Sobel");
        for i in 0..src.len() {
            let (y, x) = (i / w, i % w);
            let mut window = [0i32; 9];
            for (j, p) in window.iter_mut().enumerate() {
                let row = (y + j / 3).saturating_sub(1).min(h - 1);
                let col = (x + j % 3).saturating_sub(1).min(w - 1);
                *p = i32::from(src[row * w + col]);
            }
            let dot =
                |weights: [i32; 9]| window.iter().zip(weights).map(|(a, b)| a * b).sum::<i32>();
            let blurred = (dot([1, 2, 1, 2, 4, 2, 1, 2, 1]) + 8) / 16;
            assert_eq!(
                i32::from(gaussian.data()[i]),
                blurred,
                "Gaussian {h}x{w} at {i}"
            );
            if x > 0 && x + 1 < w && y > 0 && y + 1 < h {
                assert_eq!(i32::from(mean.data()[i]), window.iter().sum::<i32>() / 9);
                let ax = dot([-1, 0, 1, -2, 0, 2, -1, 0, 1]).abs();
                let ay = dot([-1, -2, -1, 0, 0, 0, 1, 2, 1]).abs();
                assert_eq!(
                    i32::from(sobel.data()[i]),
                    (ax.max(ay) + ax.min(ay) / 2).min(255)
                );
                window.sort_unstable();
                assert_eq!(i32::from(median.data()[i]), window[4]);
            } else {
                let edge = if h < 3 || w < 3 { src[i] } else { 0 };
                assert_eq!(median.data()[i], edge);
                assert_eq!(sobel.data()[i], edge);
            }
            assert_eq!(
                i32::from(dilated.data()[i]),
                *window.iter().max().expect("window")
            );
            assert_eq!(
                i32::from(eroded.data()[i]),
                *window.iter().min().expect("window")
            );
        }
    }
}

#[test]
fn byte_grayscale_uses_rounded_fixed_point_luma() {
    for (h, w) in [(1, 7), (3, 9), (9, 35), (501, 1001)] {
        let input = byte_image(h, w, 3);
        let gray = grayscale_u8(&input).expect("RGB");
        for (i, &[r, g, b]) in input.data().as_chunks::<3>().0.iter().enumerate() {
            let expected = (77 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b) + 128) / 256;
            assert_eq!(gray.data()[i], expected as u8, "{h}x{w} at {i}");
        }
        assert!(grayscale_u8(&gray).is_none());
        assert!(median_blur_3x3_u8(&input).is_none());
        assert!(sobel_3x3_magnitude_u8(&input).is_none());
        assert!(gaussian_blur_3x3_u8(&input).is_none());
        assert!(box_blur_3x3_u8(&input).is_none());
        assert!(dilate_3x3_u8(&input).is_none());
    }
}

#[test]
fn small_color_inputs_keep_expected_primary_values() {
    let input = tensor(
        1,
        4,
        3,
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.4, 0.4, 0.4],
    );
    let hsv = rgb_to_hsv(&input).expect("hsv");
    let expected = [
        0.0,
        1.0,
        1.0,
        1.0 / 3.0,
        1.0,
        1.0,
        2.0 / 3.0,
        1.0,
        1.0,
        0.0,
        0.0,
        0.4,
    ];
    for (a, b) in hsv.data().iter().zip(expected) {
        assert!((a - b).abs() < 1e-6);
    }
    assert_eq!(hsv_to_rgb(&hsv).expect("round trip").data(), input.data());
}

#[test]
fn u8_color_histogram_and_clahe_cover_primary_and_large_buffers() {
    let rgb = [255, 0, 0, 0, 255, 0, 0, 0, 255, 127, 127, 127];
    let hsv = rgb_to_hsv_u8(&rgb, 4, 1);
    assert_eq!(&hsv[0..3], &[0, 255, 255]);
    assert_eq!(&hsv[3..6], &[60, 255, 255]);
    assert_eq!(&hsv[6..9], &[120, 255, 255]);
    assert_eq!(&hsv[9..12], &[0, 0, 127]);

    let samples: Vec<u8> = (0..4099).map(|i| (i % 251) as u8).collect();
    let histogram = histogram_u8(&samples, samples.len());
    for (value, &frequency) in histogram.iter().enumerate() {
        let count = samples
            .iter()
            .filter(|&&sample| sample as usize == value)
            .count() as u32;
        assert_eq!(frequency, count, "bin {value}");
    }
    let mapped = clahe_u8(&samples, 73, 56, 4, 5, 2.0);
    assert_eq!(mapped.len(), 73 * 56);
    assert_ne!(mapped, samples[..73 * 56]);
    // All tiles have equal populations of two tones. Without clipping,
    // subtracting the first CDF maps the endpoints to black and white.
    let tones = [40, 100].repeat(2048);
    assert_eq!(clahe_u8(&tones, 64, 64, 4, 4, 256.), [0, 255].repeat(2048));
    // With clip=1, 254 excess counts fill bins 0..253. CDF_min=1.
    assert_eq!(clahe_u8(&tones, 64, 64, 4, 4, 1.), [41, 102].repeat(2048));
    assert_eq!(clahe_u8(&samples[..4], 2, 2, 3, 3, 2.0), samples[..4]);
}

// A horizontal ramp has an exact x derivative of 8 * slope and zero y derivative.
// An isolated impulse in a flat image disappears under a 3x3 median.
#[test]
fn byte_sobel_ramps_and_median_impulses() {
    for (h, w) in [(5, 7), (9, 35), (65, 67)] {
        let ramp =
            ImageU8::new((0..h * w).map(|i| (i % w * 3) as u8).collect(), h, w, 1).expect("ramp");
        let mut pixels = vec![47; h * w];
        pixels[h / 2 * w + w / 2] = 255;
        let impulse = ImageU8::new(pixels, h, w, 1).expect("impulse");
        let sobel = sobel_3x3_magnitude_u8(&ramp).expect("Sobel");
        let median = median_blur_3x3_u8(&impulse).expect("median");
        for i in 0..h * w {
            let interior = (1..w - 1).contains(&(i % w)) && (1..h - 1).contains(&(i / w));
            assert_eq!(sobel.data()[i], if interior { 24 } else { 0 });
            assert_eq!(median.data()[i], if interior { 47 } else { 0 });
        }
    }
}
