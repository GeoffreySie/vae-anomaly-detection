import os
import copy
import time
import glob

from sklearn.metrics import roc_auc_score
import numpy as np

import onnx
import torch
import torch.nn as nn
from PIL import Image

from skimage.metrics import structural_similarity as sk_ssim

from onnxruntime.quantization import quant_pre_process
import onnxruntime as ort


def load_image(path, img_size, in_channels):
    """Load a single image as a numpy array [C, H, W] float32 in [0, 1]."""
    mode = "RGB" if in_channels == 3 else "L"
    img = Image.open(path).convert(mode).resize((img_size, img_size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if in_channels == 1:
        arr = arr[np.newaxis, :, :]
    else:
        arr = arr.transpose(2, 0, 1)
    return arr


def load_dataset(root, img_size, in_channels):
    """Load all images from an ImageFolder-style directory.
    Returns (images [N,C,H,W], labels [N], class_names)."""
    class_names = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    images, labels = [], []
    for idx, cls in enumerate(class_names):
        for p in sorted(glob.glob(os.path.join(root, cls, "*"))):
            images.append(load_image(p, img_size, in_channels))
            labels.append(idx)
    return np.stack(images), np.array(labels), class_names


def onnx_model_size_mb(onnx_path):
    """Return ONNX file size in MB."""
    return os.path.getsize(onnx_path) / (1024 * 1024)


def onnx_anomaly_scores(session, input_name, images, batch_size=8, percentile=99.5):
    """Compute per-image SSIM-based anomaly scores via ONNX session.
    Returns [N] float32 array of per-image anomaly scores.
    """

    scores = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        recon = session.run(None, {input_name: batch})[0]
        for img, rec in zip(batch, recon):
            # img, rec: [C, H, W] float32 in [0, 1]
            # sk_ssim expects [H, W, C] for multichannel images
            _, ssim_map = sk_ssim(
                img.transpose(1, 2, 0),
                rec.transpose(1, 2, 0),
                data_range=1.0,
                full=True,
                channel_axis=-1,
            )
            anomaly_map = 1.0 - ssim_map          # [H, W], higher = more anomalous
            threshold = np.percentile(anomaly_map, percentile)
            score = float(anomaly_map[anomaly_map >= threshold].mean())
            scores.append(score)
    return np.array(scores, dtype=np.float32)


def onnx_eval_auroc(onnx_path, images, labels, class_names,
                    batch_size=8, percentile=99.5, good_label="good"):
    """One-call ONNX evaluation: load model → anomaly scores → AUROC.

    Args:
        onnx_path: Path to the ``.onnx`` file.
        images: NumPy array ``[N, C, H, W]`` float32 in ``[0, 1]``.
        labels: Integer label array ``[N]``.
        class_names: List of class name strings (matching label indices).
        batch_size: Inference batch size.
        percentile: Top-k anomaly-score percentile.
        good_label: Name of the normal/good class.

    Returns:
        AUROC as a float.
    """

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    scores = onnx_anomaly_scores(sess, input_name, images,
                                 batch_size=batch_size, percentile=percentile)
    good_idx = class_names.index(good_label)
    binary = np.ones_like(labels)
    binary[labels == good_idx] = 0
    return float(roc_auc_score(binary, scores))

#  ONNX EXPORT HELPERS

class InferenceWrapper(nn.Module):
    """Wraps any VAE ModelWrapper so forward(x) returns the reconstruction only.

    Makes sampling deterministic (z = μ) so the exported graph is stable.
    Compatible with both reparameterize-style and sampling-style VAEs.
    """

    def __init__(self, vae):
        super().__init__()
        self.vae = vae
        if hasattr(self.vae, "reparameterize"):
            self.vae.reparameterize = lambda mu, logvar: mu
        if hasattr(self.vae, "sampling"):
            self.vae.sampling = lambda mu, log_var: mu

    def forward(self, x):
        recon, _mu, _logvar = self.vae(x)
        return recon


def export_to_onnx(model, out_path, img_size, in_channels, opset=18, preprocess=True):
    """Export a VAE ModelWrapper to ONNX
    Args:
        model: A ``ModelWrapper`` instance with a ``.vae`` attribute.
        out_path: Destination ``.onnx`` file path (directories created automatically).
        img_size: Spatial size of the (square) input image.
        in_channels: Number of input channels (1 or 3).
        opset: ONNX opset version (default 18, minimum for dynamo exporter).
        preprocess: If ``True``, also write a ``_prep.onnx`` via
            ``onnxruntime.quantization.quant_pre_process`` for quantisation.

    Returns:
        ``out_path`` for chaining.
    """

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    wrapper = InferenceWrapper(copy.deepcopy(model.vae).cpu().eval())
    dummy = torch.randn(2, in_channels, img_size, img_size)
    batch_dim = torch.export.Dim("batch_size", min=2)
    torch.onnx.export(
        wrapper, (dummy,), out_path,
        opset_version=opset,
        input_names=["input"],
        output_names=["reconstruction"],
        dynamic_shapes={"x": {0: batch_dim}},
        external_data=False,
    )

    model_proto = onnx.load(out_path)
    del model_proto.graph.value_info[:]
    onnx.save(model_proto, out_path)
    if preprocess:
        stem, ext = os.path.splitext(out_path)
        prep_path = f"{stem}_prep{ext}"
        try:
            quant_pre_process(out_path, prep_path, skip_symbolic_shape_infer=True)
        except Exception as e:
            import shutil
            print(f"  quant_pre_process failed ({e}), using raw export for quantisation")
            shutil.copy2(out_path, prep_path)
    return out_path


class NumpyCalibrationReader:
    """Feeds the first ``n_samples`` images to ORT's static-quant calibration pass.

    Implements the ``CalibrationDataReader`` interface expected by
    ``onnxruntime.quantization.quantize_static``.
    """

    def __init__(self, images_np, input_name, n_samples=128):
        self.data = [
            {input_name: images_np[i : i + 1]}
            for i in range(min(n_samples, len(images_np)))
        ]
        self._iter = iter(self.data)

    def get_next(self):
        return next(self._iter, None)
