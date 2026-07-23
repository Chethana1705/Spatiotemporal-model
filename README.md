# Spatiotemporal Deepfake Detection

A deep learning-based Deepfake Detection System that combines spatial and temporal feature extraction to accurately classify videos as real or fake. The model leverages CNNs for spatial feature learning and temporal modeling to detect inconsistencies across video frames.

---

## Overview

Deepfake videos generated using modern GANs and face manipulation techniques are becoming increasingly difficult to detect. This project uses a spatiotemporal approach to analyze both individual frames and frame sequences, improving detection accuracy over frame-based methods.

The system extracts faces from video frames, preprocesses the data, performs feature extraction, and predicts whether the uploaded media is authentic or manipulated.

---

## Features

- Deepfake video detection
- Spatial feature extraction using CNN
- Temporal feature learning across video frames
- Face extraction and preprocessing
- Real-time prediction on uploaded videos
- Confidence score for each prediction
- Modular and scalable architecture

---

## Tech Stack

- Python
- PyTorch
- OpenCV
- NumPy
- Pandas
- Torchvision
- Scikit-learn
- Matplotlib

---

## Project Structure

```text
Spatiotemporal-model/
│
├── dataset/                 # Training dataset
├── models/                  # Saved trained models
├── preprocessing/           # Face extraction and preprocessing
├── training/                # Model training scripts
├── inference/               # Prediction scripts
├── utils/                   # Utility functions
├── requirements.txt
├── README.md
└── app.py (if applicable)
```

---

## Installation

### Clone the repository

```bash
git clone https://github.com/Chethana1705/Spatiotemporal-model.git
```

### Navigate to the project

```bash
cd Spatiotemporal-model
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## Dataset

The project can be trained using publicly available deepfake datasets such as:

- FaceForensics++
- Celeb-DF
- DFDC
- DeepFakeDetection Dataset

Download the dataset and organize it according to the training script requirements.

---

## Model Architecture

The detection pipeline consists of the following stages:

1. Video Input
2. Frame Extraction
3. Face Detection
4. Image Preprocessing
5. Spatial Feature Extraction using CNN
6. Temporal Feature Learning
7. Binary Classification (Real or Fake)

---

## Training

Run the training script:

```bash
python train.py
```

---

## Inference

To test a video:

```bash
python predict.py --video path/to/video.mp4
```

The output includes:

- Prediction (Real/Fake)
- Confidence Score

---

## Results

The model analyzes both spatial artifacts and temporal inconsistencies to improve deepfake detection performance. Using sequential frame information enables better generalization on manipulated videos compared to frame-only approaches.

---

## Future Improvements

- Support live webcam detection
- Deploy using Streamlit
- Add Grad-CAM visualizations
- Detect multiple manipulation techniques
- Improve performance using Vision Transformers
- Mobile deployment
- Cloud deployment

---

## Applications

- Social media content verification
- Digital media forensics
- News authenticity verification
- Cybersecurity
- Law enforcement
- Video authentication

---

## Contributing

Contributions are welcome.

1. Fork the repository.
2. Create a feature branch.

```bash
git checkout -b feature-name
```

3. Commit your changes.

```bash
git commit -m "Added new feature"
```

4. Push to GitHub.

```bash
git push origin feature-name
```

5. Open a Pull Request.

---

## License

This project is intended for educational and research purposes.

---

## Author

**Chethana R**

GitHub: https://github.com/Chethana1705

---

If you found this project useful, consider giving it a star on GitHub.
