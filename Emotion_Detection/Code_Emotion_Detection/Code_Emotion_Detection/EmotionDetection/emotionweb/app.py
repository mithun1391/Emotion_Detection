from flask import Flask, request, render_template, jsonify
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

app = Flask(__name__)

# ✅ Load Model
model_path = "emotion_model.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Define CNN Model
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(128 * 6 * 6, 128)
        self.fc2 = nn.Linear(128, 7)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# ✅ Load Model Correctly
model = CNN().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# ✅ Image Transformations
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# ✅ Emotion Labels
class_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    image = Image.open(file).convert('L')

    img = transform(image).unsqueeze(0).to(device)
    output = model(img)
    probabilities = torch.nn.functional.softmax(output, dim=1).cpu().detach().numpy()[0]
    emotion_scores = {class_names[i]: float(probabilities[i]) for i in range(len(class_names))}
    predicted_emotion = class_names[np.argmax(probabilities)]

    return jsonify({'predicted_emotion': predicted_emotion, 'scores': emotion_scores})

if __name__ == '__main__':
    app.run(debug=True)
