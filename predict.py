import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import torch
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from PIL import Image
import timm

MODEL_PATH = "rabbit_hare_classifier.pth"

# Автоматически берём порядок классов из датасета — как при обучении
CLASSES = ImageFolder("dataset/train").classes
print(f"Классы модели: {CLASSES}")

device = torch.device("cpu")
model = timm.create_model("resnet18", pretrained=False, num_classes=len(CLASSES))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
model.to(device)

tf = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def predict(image_path):
    img = Image.open(image_path).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
        idx = probs.argmax().item()
    return CLASSES[idx], probs[idx].item(), probs.tolist()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python predict.py путь_к_картинке.jpg")
        sys.exit(1)
    for path in sys.argv[1:]:
        label, conf, all_probs = predict(path)
        print(f"\n{path}")
        print(f"  → {label}  (уверенность {conf*100:.1f}%)")
        for i, c in enumerate(CLASSES):
            print(f"  {c}: {all_probs[i]*100:.1f}%")
