"""Research-only chest X-ray classification inference."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.models import MODEL_FACTORIES, create_model


CLASS_NAMES = ("NORMAL", "PNEUMONIA")
IMAGE_SIZE = 128

PREPROCESS = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def load_model(name, checkpoint_path):
    checkpoint = torch.load(
        Path(checkpoint_path),
        map_location="cpu",
        weights_only=True,
    )

    model = create_model(name)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    return model.eval()


@torch.inference_mode()
def predict(model, image):
    x = PREPROCESS(
        image.convert("RGB")
    ).unsqueeze(0)

    logits = model(x)

    if logits.shape != (1, 2):
        raise RuntimeError("Unexpected output shape")

    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite model output")

    scores = torch.softmax(logits, dim=1)[0]

    index = int(scores.argmax())

    return {
        "predicted_class": CLASS_NAMES[index],
        "model_scores": {
            label: float(scores[i])
            for i, label in enumerate(CLASS_NAMES)
        },
        "disclaimer": (
            "Research demonstration only. "
            "Not clinically validated or intended for diagnosis."
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Research-only CNN inference"
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=MODEL_FACTORIES,
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--image",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    model = load_model(
        args.model,
        args.checkpoint,
    )

    with Image.open(args.image) as image:
        result = predict(model, image)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
