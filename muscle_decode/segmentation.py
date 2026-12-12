"""Memory-only adapter for the MuscleMap whole-body MONAI UNet."""

import json

import numpy as np

from .dicom import DecodeError


MUSCLES = {
    7131: ("Recto femoral", "izquierdo", "#5eead4"),
    7132: ("Recto femoral", "derecho", "#7dd3fc"),
    7101: ("Vasto lateral", "izquierdo", "#fde047"),
    7102: ("Vasto lateral", "derecho", "#fb923c"),
    7151: ("Grácil", "izquierdo", "#f0abfc"),
    7152: ("Grácil", "derecho", "#fda4af"),
}
REVIEW_STATES = ("Pendiente", "Evaluable", "No evaluable: fuera de campo",
                 "No evaluable: borde dudoso")


def channel_codes(config):
    # MuscleMap assigns contiguous network channels by sorted anatomical code.
    foreground = sorted({entry["value"] for entry in config["labels"]})
    if (any(type(code) is not int or code <= 0 for code in foreground)
            or not set(MUSCLES).issubset(foreground)
            or len(foreground) + 1 != config["model"]["out_channels"]):
        raise ValueError("Invalid MuscleMap label map")
    return np.asarray([0, *foreground], dtype=int)


def lateral_conflicts(slc, masks):
    conflicts = set()
    for left, right in ((7131, 7132), (7101, 7102), (7151, 7152)):
        if (masks[left].any() and masks[right].any()
                and slc.left_coordinate(masks[left]) <= slc.left_coordinate(masks[right])):
            conflicts.update((left, right))
    return conflicts


def slice_transforms(spacing):
    from monai.transforms import (
        Compose, CropForegroundd, Invertd, NormalizeIntensityd,
        Orientationd, Spacingd, SpatialPadd,
    )

    prepare = Compose([
        Orientationd("image", axcodes="RAS", labels=(("L", "R"), ("P", "A"), ("I", "S"))),
        Spacingd("image", pixdim=(*spacing, -1), mode="bilinear"),
        NormalizeIntensityd("image", nonzero=True),
        CropForegroundd("image", source_key="image", margin=(20, 20, 0)),
        SpatialPadd("image", spatial_size=(256, 256, 1), method="end", mode="constant"),
    ])
    restore = Invertd(
        "scores", transform=prepare, orig_keys="image",
        nearest_interp=False, to_tensor=True, device="cpu",
    )
    return prepare, restore


def masks_on_original_grid(restored, codes, shape, affine_ras):
    rows, cols = shape
    if (tuple(restored.shape) != (len(codes), cols, rows, 1)
            or not np.allclose(restored.affine.numpy(), affine_ras, atol=1e-3, rtol=0)):
        raise DecodeError("La predicción no coincide con la geometría del corte original.")
    labels = codes[restored.argmax(dim=0).numpy()[..., 0].T]
    return {code: labels == code for code in MUSCLES}


class MuscleMap:
    def __init__(self, weights, config_path):
        import torch
        from monai.inferers import SliceInferer
        from monai.networks.nets import UNet

        if not torch.cuda.is_available():
            raise DecodeError("CUDA no está disponible en este trabajo. Comprobad la GPU y PyTorch.")
        if not weights.is_file() or not config_path.is_file():
            raise DecodeError("Faltan los pesos locales de MuscleMap o su JSON asociado.")
        self.device = torch.device("cuda:0")
        try:
            with config_path.open("r", encoding="utf-8") as source:
                config = json.load(source)
            self.codes = channel_codes(config)
            model = config["model"]
            if model["spatial_dims"] != 2 or model["in_channels"] != 1 or model["norm"] != "instance":
                raise ValueError("Unsupported MuscleMap model")
            parameters = config["parameters"]
            roi = tuple(parameters["roi_size"])
            spacing = tuple(parameters["pix_dim"][:2])
            if len(roi) != 2 or len(spacing) != 2 or not np.isfinite(spacing).all() or min(spacing) <= 0:
                raise ValueError("Unsupported MuscleMap preprocessing")
            architecture = (
                "spatial_dims", "in_channels", "out_channels", "channels",
                "strides", "num_res_units", "act", "norm",
            )
            self.network = UNet(**{key: model[key] for key in architecture})
            with weights.open("rb") as source:
                state = torch.load(source, map_location="cpu", weights_only=True)
            self.network.load_state_dict(state, strict=True)
        except (KeyError, OSError, TypeError, ValueError, RuntimeError) as error:
            raise DecodeError("Los pesos o el JSON no corresponden al modelo whole-body compatible.") from error

        self.network.to(self.device).eval()
        self.inferer = SliceInferer(
            roi_size=roi, sw_batch_size=parameters["spatial_window_batch_size"],
            spatial_dim=2, overlap=0.90, mode="gaussian",
        )
        self.prepare, self.restore = slice_transforms(spacing)

    def predict(self, pixels, affine_ras):
        """Return six boolean masks on the input DICOM (row, column) grid."""
        import torch
        from monai.data import MetaTensor

        if pixels.max() == pixels.min():
            raise DecodeError("El corte no tiene contraste suficiente para segmentarlo.")
        tensor = MetaTensor(np.ascontiguousarray(pixels.T[None, ..., None]), affine=affine_ras)
        data = self.prepare({"image": tensor})
        with torch.inference_mode(), torch.autocast(device_type="cuda"):
            scores = self.inferer(data["image"][None].to(self.device), self.network)[0]
        data["scores"] = scores.detach().to(device="cpu", dtype=torch.float32)
        return masks_on_original_grid(self.restore(data)["scores"], self.codes, pixels.shape, affine_ras)
