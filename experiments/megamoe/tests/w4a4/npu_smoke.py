"""Single-device MXFP4 checks for both Flash projections, without EP communication."""

import argparse
import json

import numpy as np
import torch
import torch_npu

from deep_ep_experimental.megamoe import golden, reference


def quantize(x):
    data, scale = torch_npu.npu_dynamic_mx_quant(
        x, dst_type=torch_npu.float4_e2m1fn_x2, block_size=32, scale_alg=2, dst_type_max=7.25
    )
    expected, sf = reference.quantize_deepgemm(x.float().cpu().numpy(), fp4=True)
    np.testing.assert_array_equal(scale.cpu().numpy().reshape(sf.shape), sf)
    actual = data.cpu().numpy()
    # Either sign of zero represents the same E2M1 value.
    for shift in (0, 4):
        a, b = (actual >> shift) & 15, (expected >> shift) & 15
        np.testing.assert_array_equal(np.where(a == 8, 0, a), np.where(b == 8, 0, b))
    return data, scale


def matmul(activation, weight):
    data, scale = activation
    w, sf = weight
    return torch_npu.npu_quant_matmul(
        data,
        w.T,
        sf.transpose(0, 1),
        pertoken_scale=scale,
        group_sizes=[1, 1, 32],
        output_dtype=torch.bfloat16,
        x1_dtype=torch_npu.float4_e2m1fn_x2,
        x2_dtype=torch_npu.float4_e2m1fn_x2,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
    )


def check(name, actual, expected):
    report = golden.compare(actual.float().cpu().numpy(), expected)
    if not report["passed"]:
        raise AssertionError(f"{name} failed: {report}")
    return report["max_mixed_error"]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bs-values", default="32,64,128,256,512,1024")
    args = parser.parse_args()
    batches = [int(v) for v in args.bs_values.split(",")]
    if any(not 1 <= bs <= 1025 for bs in batches):
        parser.error("Use 1 to 1025 rows per projection")
    if torch.npu.device_count() != 1:
        parser.error("Select one idle NPU with ASCEND_RT_VISIBLE_DEVICES")
    torch.npu.set_device(0)
    hidden, intermediate = 5120, 2304
    raw = reference.make_weights(1, hidden, intermediate, 1234)
    w1, w2 = [tuple(torch.from_numpy(t[0]).npu() for t in pair) for pair in raw]
    ref1, ref2 = [reference.unpack_weight(pair)[0] for pair in raw]
    for bs in batches:
        rng = np.random.default_rng(1234 + bs)
        rows = reference.bf16(rng.normal(0, 0.2, (bs, hidden)))
        weights = rng.uniform(-1, 1, size=bs).astype(np.float32)
        if bs > 1:
            weights[0] = 0
        x = torch.from_numpy(rows).bfloat16().npu()
        first = matmul(quantize(x), w1)
        gate, up = first.float().chunk(2, dim=-1)
        gate = gate.clamp(max=10)
        activated = gate / (1 + torch.exp(-gate)) * up.clamp(-10, 10)
        activated *= torch.from_numpy(weights).npu()[:, None]
        result = matmul(quantize(activated), w2)

        # Recompute the entire routed expert independently from the original CPU inputs.
        routed = reference.unpack_weight(reference.quantize_deepgemm(rows, fp4=True))
        error1 = check("GMM1", first, reference.bf16(routed @ ref1.T))
        expected = reference.expert_forward(
            routed, ref1, ref2, route_weight=weights, route_weight_before_quant=True,
            routed_mode="a4w4", activation_clamp=10.0,
        )
        error2 = check("GMM2", result, expected)
        print(json.dumps(dict(bs=bs, gmm1_max_mixed=error1, output_max_mixed=error2, passed=True)), flush=True)


if __name__ == "__main__":
    main()
