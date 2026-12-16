// Fused conv2d with f16 I/O: implicit im2col + tiled GEMM + bias + activation.
// Input/Weight/Output are f16 storage buffers. Bias is f32.
// Halves global memory bandwidth vs f32 I/O variant.
// @enthropy7, 2026-12-16: store tiles in f16 and accumulate in f32.
// Rounding each partial sum to f16 loses small terms in long reductions.
enable f16;

struct Params {
    m: u32, n_out: u32, k: u32, act: u32,
    ih: u32, iw: u32, ic: u32, oh: u32,
    ow: u32, kh: u32, kw: u32, sh: u32,
    sw: u32, pad_h: u32, pad_w: u32, batch: u32,
}
@group(0) @binding(0) var<storage, read> inp: array<f16>;
@group(0) @binding(1) var<storage, read> weight: array<f16>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f16>;
@group(0) @binding(4) var<uniform> p: Params;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;
const TM: u32 = 4u;
const TN: u32 = 4u;
const SA_STRIDE: u32 = 17u;   // BK + 1
const SB_STRIDE: u32 = 66u;   // BN + 2 (gcd(33,32)=1 for f16 bank avoidance)
var<workgroup> sa: array<f16, 1088>;  // BM * SA_STRIDE
var<workgroup> sb: array<f16, 1056>;  // BK * SB_STRIDE

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;

    let row0 = wid.y * BM;
    let col0 = wid.x * BN;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let tiles = (p.k + BK - 1u) / BK;
    for (var t = 0u; t < tiles; t++) {
        let k0 = t * BK;

        // Load A tile — direct f16 read (no conversion needed).
        if (p.kh == 1u && p.kw == 1u && p.sh == 1u && p.sw == 1u
            && p.pad_h == 0u && p.pad_w == 0u) {
            for (var i = 0u; i < 4u; i++) {
                let idx = tid + i * 256u;
                let r = idx / BK;
                let c = idx % BK;
                let gr = row0 + r;
                let gk = k0 + c;
                if (gr < p.m && gk < p.k) {
                    sa[r * SA_STRIDE + c] = inp[gr * p.ic + gk];
                } else {
                    sa[r * SA_STRIDE + c] = 0.0h;
                }
            }
        } else {
            for (var i = 0u; i < 4u; i++) {
                let idx = tid + i * 256u;
                let r = idx / BK;
                let c = idx % BK;
                let gr = row0 + r;
                let gk = k0 + c;
                if (gr < p.m && gk < p.k) {
                    let ow_idx = gr % p.ow;
                    let oh_idx = (gr / p.ow) % p.oh;
                    let b = gr / (p.oh * p.ow);
                    let ci = gk % p.ic;
                    let kx_idx = (gk / p.ic) % p.kw;
                    let ky_idx = gk / (p.ic * p.kw);
                    let iy = i32(oh_idx * p.sh + ky_idx) - i32(p.pad_h);
                    let ix = i32(ow_idx * p.sw + kx_idx) - i32(p.pad_w);
                    if (iy >= 0 && u32(iy) < p.ih && ix >= 0 && u32(ix) < p.iw) {
                        sa[r * SA_STRIDE + c] = inp[((b * p.ih + u32(iy)) * p.iw + u32(ix)) * p.ic + ci];
                    } else {
                        sa[r * SA_STRIDE + c] = 0.0h;
                    }
                } else {
                    sa[r * SA_STRIDE + c] = 0.0h;
                }
            }
        }

        // Load B tile — direct f16 read.
        for (var i = 0u; i < 4u; i++) {
            let idx = tid + i * 256u;
            let r = idx / BN;
            let c = idx % BN;
            let gr = k0 + r;
            let gc_val = col0 + c;
            if (gr < p.k && gc_val < p.n_out) {
                sb[r * SB_STRIDE + c] = weight[gr * p.n_out + gc_val];
            } else {
                sb[r * SB_STRIDE + c] = 0.0h;
            }
        }

        workgroupBarrier();

        // GEMM inner loop — f32 FMA, 2x unrolled.
        let b_base = tx * TN;
        let a_base0 = (ty * TM + 0u) * SA_STRIDE;
        let a_base1 = (ty * TM + 1u) * SA_STRIDE;
        let a_base2 = (ty * TM + 2u) * SA_STRIDE;
        let a_base3 = (ty * TM + 3u) * SA_STRIDE;
        for (var kk = 0u; kk < BK; kk += 2u) {
            var bv = vec4<f16>(
                sb[kk * SB_STRIDE + b_base],
                sb[kk * SB_STRIDE + b_base + 1u],
                sb[kk * SB_STRIDE + b_base + 2u],
                sb[kk * SB_STRIDE + b_base + 3u],
            );
            acc0 = fma(vec4<f32>(f32(sa[a_base0 + kk])), vec4<f32>(bv), acc0);
            acc1 = fma(vec4<f32>(f32(sa[a_base1 + kk])), vec4<f32>(bv), acc1);
            acc2 = fma(vec4<f32>(f32(sa[a_base2 + kk])), vec4<f32>(bv), acc2);
            acc3 = fma(vec4<f32>(f32(sa[a_base3 + kk])), vec4<f32>(bv), acc3);
            let kk1 = kk + 1u;
            bv = vec4<f16>(
                sb[kk1 * SB_STRIDE + b_base],
                sb[kk1 * SB_STRIDE + b_base + 1u],
                sb[kk1 * SB_STRIDE + b_base + 2u],
                sb[kk1 * SB_STRIDE + b_base + 3u],
            );
            acc0 = fma(vec4<f32>(f32(sa[a_base0 + kk1])), vec4<f32>(bv), acc0);
            acc1 = fma(vec4<f32>(f32(sa[a_base1 + kk1])), vec4<f32>(bv), acc1);
            acc2 = fma(vec4<f32>(f32(sa[a_base2 + kk1])), vec4<f32>(bv), acc2);
            acc3 = fma(vec4<f32>(f32(sa[a_base3 + kk1])), vec4<f32>(bv), acc3);
        }

        workgroupBarrier();
    }

    let c = col0 + tx * TN;
    if (c + 3u < p.n_out) {
        let bv = vec4<f32>(bias[c], bias[c + 1u], bias[c + 2u], bias[c + 3u]);
        var r0 = acc0 + bv;
        var r1 = acc1 + bv;
        var r2 = acc2 + bv;
        var r3 = acc3 + bv;
        var results = array<vec4<f32>, 4>(r0, r1, r2, r3);
        for (var ri = 0u; ri < TM; ri++) {
            let r = row0 + ty * TM + ri;
            if (r >= p.m) { continue; }
            var v = results[ri];
            if (p.act == 1u) {
                v = max(v, vec4<f32>(0.0));
            } else if (p.act == 2u) {
                v = v / (vec4<f32>(1.0) + exp(-v));
            }
            let base = r * p.n_out + c;
            out[base]      = f16(v.x);
            out[base + 1u] = f16(v.y);
            out[base + 2u] = f16(v.z);
            out[base + 3u] = f16(v.w);
        }
    } else {
        for (var ri = 0u; ri < TM; ri++) {
            let r = row0 + ty * TM + ri;
            if (r >= p.m) { continue; }
            var acc_r: vec4<f32>;
            switch ri {
                case 0u: { acc_r = acc0; }
                case 1u: { acc_r = acc1; }
                case 2u: { acc_r = acc2; }
                default: { acc_r = acc3; }
            }
            for (var ci = 0u; ci < TN; ci++) {
                let col = c + ci;
                if (col < p.n_out) {
                    var val = acc_r[ci] + bias[col];
                    if (p.act == 1u) { val = max(val, 0.0); }
                    else if (p.act == 2u) { val = val / (1.0 + exp(-val)); }
                    out[r * p.n_out + col] = f16(val);
                }
            }
        }
    }
}
