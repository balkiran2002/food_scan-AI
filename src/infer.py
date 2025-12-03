# src/infer.py
"""
Run inference on a single image:
python src/infer.py --image_path /path/to/img.jpg --model_path ./models/best_classifier.pt --device cuda
"""

import os
import argparse
import json
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
import timm
import torch.nn as nn

def load_model(model_path, device):
    ckpt = torch.load(model_path, map_location='cpu')
    classes = ckpt.get('classes')
    model = timm.create_model('efficientnet_b0', pretrained=False)
    if hasattr(model, 'classifier'):
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, len(classes))
    else:
        model.reset_classifier(len(classes))
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    model.eval()
    return model, classes

def predict(model, classes, img_path, img_size=224, device='cpu'):
    tfm = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    img = Image.open(img_path).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
        probs = F.softmax(out, dim=1).cpu().numpy()[0]
        idx = int(probs.argmax())
        return {"label": classes[idx], "confidence": float(probs[idx])}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--model_path", default="./models/best_classifier.pt")
    parser.add_argument("--device", default="cuda", help="'cuda' or 'cpu'")
    parser.add_argument("--img_size", type=int, default=224)
    args = parser.parse_args()

    device = args.device if (args.device=='cpu' or torch.cuda.is_available()) else 'cpu'
    model, classes = load_model(args.model_path, device)
    res = predict(model, classes, args.image_path, img_size=args.img_size, device=device)
    print(json.dumps(res, indent=2))
