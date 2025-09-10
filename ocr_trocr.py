from typing import List
from PIL import Image

from config import logger, TROCR_MODEL, TROCR_DEVICE

try:
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
except Exception as exc:
    torch = None
    TrOCRProcessor = None
    VisionEncoderDecoderModel = None
    logger.info("TrOCR dependencies not available: %s", exc)


class TrOCRWrapper:
    def __init__(self, model_name: str, device: str):
        if torch is None or TrOCRProcessor is None or VisionEncoderDecoderModel is None:
            raise RuntimeError("TrOCR is not available. Install transformers and torch.")
        self.device = device
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()

    @torch.inference_mode()
    def ocr_batch(self, images: List[Image.Image], batch_size: int = 32) -> List[str]:
        texts: List[str] = []
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            generated = self.model.generate(**inputs, max_new_tokens=64)
            decoded = self.processor.batch_decode(generated, skip_special_tokens=True)
            texts.extend([t.strip() for t in decoded])
        return texts


_singleton: TrOCRWrapper | None = None


def get_trocr_instance(model_name: str | None = None, device: str | None = None) -> TrOCRWrapper:
    global _singleton
    if _singleton is not None:
        return _singleton
    name = model_name or TROCR_MODEL
    dev = device or TROCR_DEVICE
    # Auto-detect CUDA if requested
    if dev == "cuda" and (torch is None or not torch.cuda.is_available()):
        dev = "cpu"
        logger.info("CUDA not available; falling back to CPU for TrOCR")
    _singleton = TrOCRWrapper(name, dev)
    # Warmup with a tiny blank image to avoid first-call latency
    try:
        img = Image.new("RGB", (16, 16), color=(255, 255, 255))
        _ = _singleton.ocr_batch([img], batch_size=1)
    except Exception:
        pass
    return _singleton


