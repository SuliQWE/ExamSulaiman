from fastapi import APIRouter, UploadFile,File,HTTPException
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image
import io

check_image = APIRouter()

class Model(nn.Module):
    def __init__(self):
      super().__init__()

      self.first = nn.Sequential(
          nn.Conv2d(3,16,kernel_size=3, padding=1),
          nn.ReLU(),
          nn.MaxPool2d(2)
      )
      self.second = nn.Sequential(
          nn.Flatten(),
          nn.Linear(16*14*14, 64),
          nn.ReLU(),
          nn.Linear(64,10)
      )
    def forward(self, x):
      x = self.first(x)
      x = self.second(x)
      return x

transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Model()
model.load_state_dict(torch.load("model.pth", map_location=device))
model.to(device)
model.eval()
classes = ['AnnualCrop','Forest','HerbaceousVegetation','Highway','Industrial','Pasture','PermanentCrop','Residential','River','SeaLake']

@check_image.post('/predict/')
async def predict_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code=400, detail="Нету фото")

        img = Image.open(io.BytesIO(image_data)).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            probabilities = torch.nn.functional.softmax(y_pred, dim=1)
            confidence, pred_idx = torch.max(probabilities, 1)

            pred = y_pred.argmax(dim=1).item()
        return {
            'Answer': classes[pred],
            'confidence': f'{round((confidence.item()) * 100, 2)}'
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
