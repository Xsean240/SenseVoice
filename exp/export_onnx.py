"""Export SenseVoice-Small to FP32 ONNX and INT8 dynamically quantized ONNX."""

import argparse
import inspect
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AUX_FILES = ("config.yaml", "am.mvn", "chn_jpn_yue_eng_ko_spectok.bpe.model")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="iic/SenseVoiceSmall")
    parser.add_argument("--output-dir", type=Path, required=True, help="Self-contained ONNX output directory")
    parser.add_argument("--opset", type=int, default=14)
    parser.add_argument("--no-quantize", action="store_true", help="Skip INT8 dynamic quantization")
    parser.add_argument("--overwrite", action="store_true", help="Re-export even if files exist")
    return parser.parse_args()


def _copy_aux_files(src_dir: Path, dst_dir: Path) -> None:
    for name in AUX_FILES:
        src = src_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Required runtime asset missing: {src}")
        shutil.copy2(src, dst_dir / name)


def export_fp32(model_id: str, output_dir: Path, opset: int, overwrite: bool) -> Path:
    import torch
    from model import SenseVoiceSmall

    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "model.onnx"
    model, kwargs = SenseVoiceSmall.from_pretrained(model=model_id, device="cpu")
    src_dir = Path(kwargs.get("model_path") or Path(kwargs["init_param"]).parent)
    _copy_aux_files(src_dir, output_dir)

    if onnx_path.is_file() and not overwrite:
        print(f"Keep existing FP32 graph: {onnx_path}")
        return onnx_path

    rebuilt = model.export(type="onnx", quantize=False)
    kwargs.pop("model", None)
    export_mod = rebuilt.export(**kwargs)
    export_mod.eval()
    dummy = export_mod.export_dummy_inputs()

    export_kwargs = dict(
        opset_version=opset,
        input_names=export_mod.export_input_names(),
        output_names=export_mod.export_output_names(),
        dynamic_axes=export_mod.export_dynamic_axes(),
    )
    # Use the legacy TorchScript exporter on PyTorch 2.x to preserve dynamic_axes.
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(export_mod, dummy, str(onnx_path), **export_kwargs)
    return onnx_path


def quantize_int8(fp32_path: Path, overwrite: bool) -> Path:
    import os
    import tempfile
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quant_path = fp32_path.with_name("model_quant.onnx")
    if quant_path.is_file() and not overwrite:
        print(f"Keep existing INT8 graph: {quant_path}")
        return quant_path

    graph = onnx.load(str(fp32_path))
    # Keep CTC projection and bias nodes in FP32 to avoid CER degradation.
    exclude = [
        node.name
        for node in graph.graph.node
        if any(tag in node.name for tag in ("output", "bias_encoder", "bias_decoder"))
    ]
    # Keep quantization scratch files beside the output path so Windows non-ASCII TEMP dirs do not break C++ shape inference.
    tmp_root = fp32_path.parent / ".quant_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    old_tempdir = tempfile.tempdir
    old_tmp = os.environ.get("TMP")
    old_temp = os.environ.get("TEMP")
    try:
        tempfile.tempdir = str(tmp_root)
        os.environ["TMP"] = str(tmp_root)
        os.environ["TEMP"] = str(tmp_root)
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(quant_path),
            op_types_to_quantize=["MatMul"],
            per_channel=True,
            reduce_range=False,
            weight_type=QuantType.QUInt8,
            nodes_to_exclude=exclude,
        )
    finally:
        tempfile.tempdir = old_tempdir
        if old_tmp is None:
            os.environ.pop("TMP", None)
        else:
            os.environ["TMP"] = old_tmp
        if old_temp is None:
            os.environ.pop("TEMP", None)
        else:
            os.environ["TEMP"] = old_temp
        shutil.rmtree(tmp_root, ignore_errors=True)
    return quant_path


def main() -> None:
    args = parse_args()
    fp32_path = export_fp32(args.model_id, args.output_dir, args.opset, args.overwrite)
    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    print(f"FP32 ONNX: {fp32_path} ({fp32_mb:.1f} MiB)")

    if not args.no_quantize:
        quant_path = quantize_int8(fp32_path, args.overwrite)
        quant_mb = quant_path.stat().st_size / (1024 * 1024)
        ratio = fp32_mb / quant_mb if quant_mb > 0 else 0.0
        print(f"INT8 ONNX: {quant_path} ({quant_mb:.1f} MiB, {ratio:.2f}x smaller)")


if __name__ == "__main__":
    main()
