import json

import torch

from training import CLASSES_PATH, MODEL_PATH, build_model, get_transforms


def model_exists():
    return MODEL_PATH.exists() and CLASSES_PATH.exists()


def load_model():
    classes = json.loads(CLASSES_PATH.read_text())
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model, classes


def predict(model, classes, pil_image, top_k=3):
    """Return a list of (disease_name, probability) for the top matches."""
    _, val_tf = get_transforms()
    x = val_tf(pil_image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    top = torch.topk(probs, min(top_k, len(classes)))
    return [(classes[i], float(p)) for p, i in zip(top.values, top.indices)]