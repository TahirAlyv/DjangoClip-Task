import torch
import clip
from PIL import Image
import json
from torchvision import models, transforms
import torch.nn.functional as F

class CombinedClassifier:
    def __init__(self):

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
        self.clip_model.eval()

        import urllib.request
        url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
        with urllib.request.urlopen(url) as f:
            self.clip_labels = json.load(f)
        self.clip_prompts = [f"a photo of {label}" for label in self.clip_labels]
        with torch.no_grad():
            self.clip_text_tokens = clip.tokenize(self.clip_prompts).to(self.device)

        self.resnet_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = models.ResNet18_Weights.DEFAULT
        self.resnet_model = models.resnet18(weights=weights).to(self.resnet_device)
        self.resnet_model.eval()
        self.resnet_transform = weights.transforms()
        self.resnet_labels = weights.meta["categories"]

    def predict_clip(self, image_path, topk=5):
        image = Image.open(image_path).convert("RGB")
        image_input = self.clip_preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            image_features = self.clip_model.encode_image(image_input)
            text_features = self.clip_model.encode_text(self.clip_text_tokens)
            logits = (image_features @ text_features.T).softmax(dim=-1)

        values, indices = logits[0].topk(topk)
        results = [(self.clip_labels[i], float(v*100)) for v, i in zip(values, indices)]
        return results


    def predict_resnet(self, image_path, topk=5):
        img = Image.open(image_path).convert("RGB")
        img_t = self.resnet_transform(img).unsqueeze(0).to(self.resnet_device)

        with torch.no_grad():
            output = self.resnet_model(img_t)
            probs = F.softmax(output, dim=1)[0]

        top_probs, top_idxs = torch.topk(probs, topk)
        results = [(self.resnet_labels[i], float(p*100)) for p, i in zip(top_probs, top_idxs)]
        return results
