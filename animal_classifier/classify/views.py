from django.shortcuts import render
from .forms import ImageUploadForm
from .ml.model_loader import CombinedClassifier
import os
from django.conf import settings

classifier = CombinedClassifier()

def upload_view(request):
    form = ImageUploadForm()
    clip_results = []
    resnet_results = []
    image_url = None

    if request.method == "POST":
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            image = form.cleaned_data["image"]
            save_path = os.path.join(settings.MEDIA_ROOT, image.name)
            os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
            with open(save_path, "wb+") as f:
                for chunk in image.chunks():
                    f.write(chunk)
            image_url = settings.MEDIA_URL + image.name

            # Hər iki modeldən proqnoz al
            clip_results = classifier.predict_clip(save_path, topk=5)
            resnet_results = classifier.predict_resnet(save_path, topk=5)

    context = {
        "form": form,
        "image_url": image_url,
        "clip_results": clip_results,
        "resnet_results": resnet_results,
    }
    return render(request, "classify/upload.html", context)

