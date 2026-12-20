# yscv-imgproc

Image processing for f32 tensors and u8 images. The `ops` modules expose
183 public functions, including color conversion, resizing and filtering.

```rust
use yscv_imgproc::{resize_bilinear, rgb_to_grayscale};
use yscv_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = Tensor::from_vec(vec![1, 2, 3], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0])?;
    let gray = rgb_to_grayscale(&image)?;
    let scaled = resize_bilinear(&gray, 2, 4)?;
    assert_eq!(scaled.shape(), &[2, 4, 1]);
    Ok(())
}
```

## Operations

| Category | Functions |
|----------|-----------|
| **Color** | rgb_to_grayscale, rgb_to_hsv, rgb_to_lab, rgb_to_yuv, bgr_to_rgb |
| **Filter** | box_blur, gaussian_blur, median_blur, bilateral_filter, sobel |
| **Morphology** | dilate, erode, opening, closing, gradient, tophat, blackhat, skeletonize |
| **Edge** | canny, sobel_3x3_gradients, sobel_3x3_magnitude |
| **Features** | fast9, harris_corners, sift, surf, orb, brief, template_match |
| **Geometry** | resize (nearest/bilinear), crop_resize (fused crop+resize, replicate or constant border), flip, rotate90, warp_affine, warp_perspective |
| **Threshold** | binary, binary_inv, truncate, adaptive, otsu |
| **Contour** | find_contours, contour_area, bounding_rect, convex_hull, approx_poly, trace_pixel_polygons (pixel-edge polygons with holes, area = pixel count) |
| **Drawing** | draw_rect, draw_circle, draw_line, draw_text, fill_poly |
| **Histogram** | equalize_hist, clahe, calc_hist |
| **Integral** | integral_image (f32, SIMD), IntegralImage (f64 table, clipped window sums for variance and correlation windows) |
| **Stereo** | disparity_map, optical_flow (Farneback) |
| **I/O** | imread, imwrite (PNG, JPEG, BMP) |

`warp_affine` and `warp_perspective` sample through the last row and column, including single-pixel images. Coordinates outside the source pixel centers use the requested border value.

## Image borders

<!-- Updated by @enthropy7, 2026-12-16. -->

Rotation and elastic resampling include the final row and column of the
source image. Zero rotation or displacement preserves every channel.
The 3×3 box filter averages the available neighbors at an edge.
The 3×3 Gaussian, gradient and Laplacian filters use zero padding.
The separable 5×5 Gaussian filter replicates the edge pixels.

## Checks

```sh
cargo test -p yscv-imgproc
cargo bench -p yscv-imgproc --bench imgproc_ops
```

Byte grayscale rounds the Q8 sum with RGB weights 77, 150 and 29.
The 3×3 median takes the fifth sorted sample. Sobel magnitude uses the
larger absolute derivative plus half the smaller one, saturated at 255.
These formulas also apply to vector blocks and partial rows.
