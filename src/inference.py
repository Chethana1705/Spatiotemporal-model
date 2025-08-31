import sys
import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models

# ------------------------------
# Load Pretrained ResNet50
# ------------------------------
model = models.resnet50(weights=None)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)

# Load trained weights
model.load_state_dict(torch.load("models/resnet50_videosham.pth", map_location="cpu"))
model.eval()

# ------------------------------
# Image Transform
# ------------------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ------------------------------
# Predict Video Function
# ------------------------------
def predict_video(video_path, batch_size=16, frame_skip=5):
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        # Skip frames to reduce memory usage
        if frame_count % frame_skip != 0:
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = transform(frame)
        frames.append(frame)

    cap.release()

    if len(frames) == 0:
        print("⚠️ No frames read from video.")
        return

    all_probs = []

    with torch.no_grad():
        for i in range(0, len(frames), batch_size):
            batch = torch.stack(frames[i:i + batch_size])  # process in mini-batches
            outputs = model(batch)
            probs = torch.softmax(outputs, dim=1)
            all_probs.append(probs)

    all_probs = torch.cat(all_probs, dim=0)
    avg_probs = all_probs.mean(dim=0)

    print(f"\nPrediction for {video_path}:")
    print(f"   REAL probability: {avg_probs[0].item():.4f}")
    print(f"   FAKE probability: {avg_probs[1].item():.4f}")
    print("   Final Label:", "FAKE" if avg_probs[1] > avg_probs[0] else "REAL")


# ------------------------------
# Main Entry
# ------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inference.py <video_path>")
        sys.exit(1)

    video_path = sys.argv[1]
    predict_video(video_path)
