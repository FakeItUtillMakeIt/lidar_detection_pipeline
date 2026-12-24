#!/usr/bin/env python3
"""Verify the exported SSC-RS DenseHead ONNX model contract.

Run with the reference venv:
    external/sscrs_ref/venv/bin/python tools/sscrs_reference/verify_onnx.py

Checks:
  - file exists and loads
  - onnx.checker.check_model passes
  - default-domain opset is 17
  - inputs/outputs have the exact contract names, float32 dtype and fixed shapes
  - every graph node uses only standard ONNX domains ("", "ai.onnx")
Returns 0 on success, 1 on any failure.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ONNX = REPO_ROOT / "assets" / "sscrs_assets" / "export" / "dense_head.onnx"

EXPECTED_OPSET = 17
ALLOWED_DOMAINS = {"", "ai.onnx"}
EXPECTED_INPUTS = {
    "occupancy": [1, 1, 32, 256, 256],
    "bev_dense": [1, 32, 256, 256],
    "sem_bev_0": [1, 64, 128, 128],
    "sem_bev_1": [1, 128, 64, 64],
    "sem_bev_2": [1, 256, 32, 32],
}
EXPECTED_OUTPUTS = {
    "logits": [1, 20, 256, 256, 32],
}


class Checker:
    def __init__(self):
        self.failures = []

    def check(self, name, ok, detail=""):
        if ok:
            print(f"PASS: {name}")
        else:
            self.failures.append(name if not detail else f"{name}: {detail}")
            print(f"FAIL: {name}" + (f" ({detail})" if detail else ""))


def value_info_shape(value_info, onnx):
    dims = []
    shape = value_info.type.tensor_type.shape
    for dim in shape.dim:
        if dim.HasField("dim_value"):
            dims.append(int(dim.dim_value))
        elif dim.HasField("dim_param"):
            dims.append(dim.dim_param)
        else:
            dims.append(None)
    return dims


def check_value_infos(checker, label, graph_values, expected, onnx):
    actual = {}
    for value_info in graph_values:
        dtype = value_info.type.tensor_type.elem_type
        actual[value_info.name] = {
            "dims": value_info_shape(value_info, onnx),
            "dtype": dtype,
            "is_tensor": value_info.type.HasField("tensor_type"),
        }

    checker.check(
        f"{label} names match contract",
        set(actual.keys()) == set(expected.keys()),
        f"got {sorted(actual.keys())}, expected {sorted(expected.keys())}",
    )
    for name, expected_dims in expected.items():
        info = actual.get(name)
        if info is None:
            checker.check(f"{label} {name} present", False, "missing")
            continue
        checker.check(
            f"{label} {name} is float32 tensor",
            info["is_tensor"] and info["dtype"] == onnx.TensorProto.FLOAT,
            f"elem_type={info['dtype']}",
        )
        checker.check(
            f"{label} {name} fixed shape {expected_dims}",
            info["dims"] == expected_dims
            and all(isinstance(d, int) for d in info["dims"]),
            f"got {info['dims']}, expected {expected_dims}",
        )


def verify(path: Path) -> int:
    checker = Checker()

    if not path.is_file():
        checker.check("ONNX file exists", False, f"missing {path}")
        print(f"\nSSC-RS DenseHead ONNX check FAILED ({len(checker.failures)} failures):")
        for item in checker.failures:
            print(f"  - {item}")
        return 1
    checker.check("ONNX file exists", True)
    checker.check("ONNX file non-empty", path.stat().st_size > 0, "file is empty")
    if path.stat().st_size == 0:
        print(f"\nSSC-RS DenseHead ONNX check FAILED ({len(checker.failures)} failures):")
        for item in checker.failures:
            print(f"  - {item}")
        return 1

    try:
        import onnx

        model = onnx.load(str(path))
    except Exception as exc:  # noqa: BLE001
        checker.check("ONNX model loads", False, f"{type(exc).__name__}: {exc}")
        print(f"\nSSC-RS DenseHead ONNX check FAILED ({len(checker.failures)} failures):")
        for item in checker.failures:
            print(f"  - {item}")
        return 1
    checker.check("ONNX model loads", True)

    try:
        onnx.checker.check_model(model)
        checker.check("onnx.checker.check_model passes", True)
    except Exception as exc:  # noqa: BLE001
        checker.check(
            "onnx.checker.check_model passes", False, f"{type(exc).__name__}: {exc}"
        )

    default_opset = None
    opset_domains = {}
    for opset in model.opset_import:
        opset_domains[opset.domain] = int(opset.version)
        if opset.domain in ("", "ai.onnx"):
            default_opset = int(opset.version)
    checker.check(
        f"default opset version is {EXPECTED_OPSET}",
        default_opset == EXPECTED_OPSET,
        f"got {default_opset}",
    )
    unexpected_opset_domains = sorted(
        d for d in opset_domains if d not in ALLOWED_DOMAINS
    )
    checker.check(
        "opset_import uses only standard domains",
        not unexpected_opset_domains,
        f"found {unexpected_opset_domains}",
    )

    check_value_infos(checker, "input", model.graph.input, EXPECTED_INPUTS, onnx)
    check_value_infos(checker, "output", model.graph.output, EXPECTED_OUTPUTS, onnx)

    bad_domains = {}
    for node in model.graph.node:
        if node.domain not in ALLOWED_DOMAINS:
            bad_domains.setdefault(node.domain, set()).add(node.op_type)
    checker.check(
        "no custom/non-standard node domains",
        not bad_domains,
        f"found {sorted((d, sorted(ops)) for d, ops in bad_domains.items())}",
    )

    checker.check(
        "no local functions with custom nodes",
        len(model.functions) == 0,
        f"found {len(model.functions)} local functions",
    )

    op_types = {}
    for node in model.graph.node:
        op_types[node.op_type] = op_types.get(node.op_type, 0) + 1

    print(
        f"INFO: {path} size={path.stat().st_size} bytes "
        f"nodes={len(model.graph.node)} initializers={len(model.graph.initializer)} "
        f"opset={opset_domains}"
    )
    print(f"INFO: outputs: { {k: v for k, v in EXPECTED_OUTPUTS.items()} }")
    print(
        "INFO: op types: "
        + ", ".join(f"{op}={count}" for op, count in sorted(op_types.items()))
    )

    if checker.failures:
        print(f"\nSSC-RS DenseHead ONNX check FAILED ({len(checker.failures)} failures):")
        for item in checker.failures:
            print(f"  - {item}")
        return 1

    print("\nSSC-RS DenseHead ONNX check PASSED")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify the exported SSC-RS DenseHead ONNX model."
    )
    parser.add_argument(
        "--onnx",
        type=Path,
        default=DEFAULT_ONNX,
        help=f"Path to dense_head.onnx (default: {DEFAULT_ONNX})",
    )
    args = parser.parse_args(argv)
    return verify(args.onnx)


if __name__ == "__main__":
    sys.exit(main())
