// human9000, 2026-12-20. Independent sampling references for tensor, crop and byte-image resizing.
use yscv_imgproc::{
    ImageU8, crop_resize_bilinear, crop_resize_bilinear_border, crop_resize_bilinear_border_raw,
    crop_resize_bilinear_raw, crop_resize_bilinear_raw_u8, harris_corners_u8, resize_bilinear,
    resize_bilinear_half_pixel, resize_bilinear_u8, resize_nearest, resize_nearest_u8,
};
use yscv_tensor::Tensor;

fn make_tensor(h: usize, w: usize, c: usize, data: Vec<f32>) -> Tensor {
    Tensor::from_vec(vec![h, w, c], data).expect("valid HWC input")
}

fn sample_bilinear(data: &[f32], shape: [usize; 3], out: [usize; 2], half_pixel: bool) -> Vec<f32> {
    let [h, w, c] = shape;
    let [oh, ow] = out;
    let mut result = vec![0.0; oh * ow * c];
    for y in 0..oh {
        for x in 0..ow {
            let sy = if half_pixel {
                ((y as f32 + 0.5) * (h as f32 / oh as f32) - 0.5).clamp(0.0, h as f32 - 1.0)
            } else if oh > 1 {
                y as f32 * ((h - 1) as f32 / (oh - 1) as f32)
            } else {
                0.0
            };
            let sx = if half_pixel {
                ((x as f32 + 0.5) * (w as f32 / ow as f32) - 0.5).clamp(0.0, w as f32 - 1.0)
            } else if ow > 1 {
                x as f32 * ((w - 1) as f32 / (ow - 1) as f32)
            } else {
                0.0
            };
            let y0 = sy.floor() as usize;
            let x0 = sx.floor() as usize;
            let y1 = (y0 + 1).min(h - 1);
            let x1 = (x0 + 1).min(w - 1);
            let fy = sy - y0 as f32;
            let fx = sx - x0 as f32;
            for ch in 0..c {
                let a =
                    data[(y0 * w + x0) * c + ch] * (1.0 - fx) + data[(y0 * w + x1) * c + ch] * fx;
                let b =
                    data[(y1 * w + x0) * c + ch] * (1.0 - fx) + data[(y1 * w + x1) * c + ch] * fx;
                result[(y * ow + x) * c + ch] = a * (1.0 - fy) + b * fy;
            }
        }
    }
    result
}

#[test]
fn tensor_resizers_match_coordinate_references_for_channels_and_tails() {
    for (h, w, c, oh, ow) in [
        (2, 3, 1, 7, 5),
        (5, 7, 3, 3, 11),
        (3, 4, 4, 8, 2),
        (17, 19, 1, 11, 13),
    ] {
        let data: Vec<f32> = (0..h * w * c)
            .map(|i| ((i * 31 % 97) as f32 - 25.0) / 13.0)
            .collect();
        let image = make_tensor(h, w, c, data.clone());
        let nearest = resize_nearest(&image, oh, ow).expect("nearest resize");
        for y in 0..oh {
            for x in 0..ow {
                for ch in 0..c {
                    let sy = y * h / oh;
                    let sx = x * w / ow;
                    assert_eq!(
                        nearest.data()[(y * ow + x) * c + ch],
                        data[(sy * w + sx) * c + ch]
                    );
                }
            }
        }
        for half in [false, true] {
            let resized = if half {
                resize_bilinear_half_pixel(&image, oh, ow)
            } else {
                resize_bilinear(&image, oh, ow)
            }
            .expect("bilinear resize");
            let expected = sample_bilinear(&data, [h, w, c], [oh, ow], half);
            for (i, (&a, &b)) in resized.data().iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() < 2e-6,
                    "half={half} shape={h}x{w}x{c} -> {oh}x{ow}, i={i}, {a} != {b}"
                );
            }
        }
    }
}

#[test]
fn u8_resizers_keep_shape_edges_and_fixed_point_interpolation() {
    // Corner coordinates are multiples of 1/2 or 1/4 and the samples
    // are multiples of four, so fixed-point horizontal interpolation is exact.
    for (h, w, c, oh, ow) in [
        (2, 2, 1, 3, 3),
        (3, 3, 1, 5, 9),
        (3, 5, 1, 5, 17),
        (3, 7, 1, 5, 25),
        (9, 65, 1, 5, 33),
        (9, 34, 1, 17, 23),
        (9, 17, 3, 17, 33),
        (17, 9, 4, 9, 17),
        (33, 33, 3, 65, 65),
        (49, 67, 1, 97, 45),
    ] {
        let data: Vec<_> = (0..h * w * c)
            .map(|i| ((i * 13 + i / 11) % 64 * 4) as u8)
            .collect();
        let image = ImageU8::new(data.clone(), h, w, c).expect("HWC");
        let nearest = resize_nearest_u8(&image, oh, ow).expect("nearest");
        let bilinear = resize_bilinear_u8(&image, oh, ow).expect("bilinear");
        let widened: Vec<_> = data.iter().copied().map(f32::from).collect();
        let expected = sample_bilinear(&widened, [h, w, c], [oh, ow], false);
        for (i, v) in expected.iter().enumerate() {
            let x = i / c % ow;
            let y = i / c / ow;
            assert_eq!(
                nearest.data()[i],
                data[((y * h / oh) * w + x * w / ow) * c + i % c]
            );
            assert_eq!(bilinear.data()[i], v.round() as u8, "{h}x{w}x{c} at {i}");
        }
        assert!(resize_bilinear_u8(&image, 0, 2).is_none());
    }
    assert!(resize_nearest_u8(&ImageU8::zeros(0, 3, 1), 2, 2).is_none());
}

#[test]
fn crop_resize_matches_identity_fractional_and_border_sampling() {
    let data: Vec<f32> = (0..4 * 5 * 3).map(|i| i as f32 * 0.25 - 2.0).collect();
    let input = make_tensor(4, 5, 3, data.clone());
    assert!(crop_resize_bilinear(&input, 2., 1.5, 0, 4, 4, 5).is_err());
    assert!(crop_resize_bilinear_border(&input, 2., 1.5, 5, 4, 4, 5, &[0.]).is_err());
    assert!(crop_resize_bilinear_border(&input, 2., 1.5, 5, 4, 0, 5, &[0.; 3]).is_err());
    let identity = crop_resize_bilinear(&input, 2.0, 1.5, 5, 4, 4, 5).expect("identity crop");
    assert_eq!(identity.data(), data);
    let raw = crop_resize_bilinear_raw(&data, 4, 5, 3, 2.0, 1.5, 3, 3, 7, 5);
    let wrapped = crop_resize_bilinear(&input, 2.0, 1.5, 3, 3, 5, 7).expect("crop wrapper");
    assert_eq!(wrapped.data(), raw);

    let tiny = [3.0f32, 7.0, 11.0, 19.0];
    let border = [-5.0];
    let replicated = crop_resize_bilinear_raw(&tiny, 2, 2, 1, -2.0, -2.0, 2, 2, 3, 3);
    assert_eq!(replicated, vec![3.0; 9]);
    let padded = crop_resize_bilinear_border_raw(&tiny, 2, 2, 1, -2.0, -2.0, 2, 2, 3, 3, &border);
    assert_eq!(padded, vec![-5.0; 9]);
    let bordered = make_tensor(2, 2, 1, tiny.to_vec());
    assert_eq!(
        crop_resize_bilinear_border(&bordered, -2.0, -2.0, 2, 2, 3, 3, &border)
            .expect("border crop")
            .data(),
        padded
    );
}

#[test]
fn crop_u8_raw_matches_widened_f32_for_rgb_and_outside_frame() {
    let bytes: Vec<u8> = (0..8 * 9 * 3).map(|i| (i * 17 % 251) as u8).collect();
    let widened: Vec<f32> = bytes.iter().map(|&v| v as f32).collect();
    for (cx, cy, win_w, win_h) in [(4.0, 3.5, 7, 6), (-1.25, 2.5, 5, 4), (8.0, 0.0, 3, 3)] {
        let a = crop_resize_bilinear_raw_u8(&bytes, 8, 9, 3, cx, cy, win_w, win_h, 11, 7);
        let b = crop_resize_bilinear_raw(&widened, 8, 9, 3, cx, cy, win_w, win_h, 11, 7);
        assert_eq!(a, b);
    }
}

fn harris_reference(
    src: &[u8],
    width: usize,
    height: usize,
    block: usize,
    k: f32,
    threshold: f32,
) -> Vec<(usize, usize, f32)> {
    if width < 3 || height < 3 || src.len() != width * height {
        return Vec::new();
    }
    let mut gx = vec![0i32; width * height];
    let mut gy = vec![0i32; width * height];
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let p = (y - 1) * width + x - 1;
            gx[y * width + x] =
                -(src[p] as i32) - 2 * src[p + width] as i32 - src[p + 2 * width] as i32
                    + src[p + 2] as i32
                    + 2 * src[p + width + 2] as i32
                    + src[p + 2 * width + 2] as i32;
            gy[y * width + x] = -(src[p] as i32) - 2 * src[p + 1] as i32 - src[p + 2] as i32
                + src[p + 2 * width] as i32
                + 2 * src[p + 2 * width + 1] as i32
                + src[p + 2 * width + 2] as i32;
        }
    }
    let half = block / 2;
    let margin = half + 1;
    if height <= 2 * margin || width <= 2 * margin {
        return Vec::new();
    }
    let rh = height - 2 * margin;
    let rw = width - 2 * margin;
    let mut response = vec![0.0; rh * rw];
    for ry in 0..rh {
        for rx in 0..rw {
            let (x, y) = (rx + margin, ry + margin);
            let mut xx = 0i32;
            let mut xy = 0i32;
            let mut yy = 0i32;
            for by in y - half..=y + half {
                for bx in x - half..=x + half {
                    let a = gx[by * width + bx];
                    let b = gy[by * width + bx];
                    xx += a * a;
                    xy += a * b;
                    yy += b * b;
                }
            }
            let (xx, xy, yy) = (xx as f32, xy as f32, yy as f32);
            response[ry * rw + rx] = xx * yy - xy * xy - k * (xx + yy) * (xx + yy);
        }
    }
    let mut corners = Vec::new();
    for y in 1..rh.saturating_sub(1) {
        for x in 1..rw.saturating_sub(1) {
            let value = response[y * rw + x];
            if value <= threshold {
                continue;
            }
            if (-1isize..=1).all(|dy| {
                (-1isize..=1).all(|dx| {
                    (dx == 0 && dy == 0)
                        || response[((y as isize + dy) as usize) * rw + (x as isize + dx) as usize]
                            < value
                })
            }) {
                corners.push((x + margin, y + margin, value));
            }
        }
    }
    corners
}

#[test]
fn harris_u8_matches_direct_sobel_structure_tensor_and_nms_reference() {
    for (width, height, block) in [(11, 9, 3), (37, 31, 3), (23, 19, 5), (79, 63, 3)] {
        let src: Vec<u8> = (0..width * height)
            .map(|i| ((i * 73 + i / 7 * 39 + i * i / 13) % 251) as u8)
            .collect();
        let expected = harris_reference(&src, width, height, block, 0.04, 1.0e6);
        let actual = harris_corners_u8(&src, width, height, block, 0.04, 1.0e6);
        assert!(!expected.is_empty());
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(&expected) {
            assert_eq!((a.0, a.1), (b.0, b.1));
            assert_eq!(a.2, b.2);
        }
    }
    assert!(harris_corners_u8(&[0, 1, 2], 3, 3, 3, 0.04, 0.0).is_empty());
    assert!(harris_corners_u8(&[0; 16], 4, 4, 3, 0.04, 0.0).is_empty());
}
