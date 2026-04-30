# Deep Learning Object Detection for Wildlife Monitoring

This project develops an end-to-end object detection pipeline for identifying wildlife species in camera trap images using the TensorFlow Object Detection API. The system includes data preprocessing, manual image annotation, model training, evaluation, and inference, and is designed to handle real-world ecological data with high variability in scale, lighting, and background.

---

## Dataset

- 6,336 camera trap images of Sub-Saharan wildlife
- 3 species:
  - OryxGazella
  - PhacochoerusAfricanus
  - StruthioCamelus
- Annotation format: Pascal VOC (XML)
- Each class contains over 1,000 bounding box annotations

The dataset reflects real-world conditions, including varying illumination, complex backgrounds, different object scales, and different animal orientations.

---

## Image Annotation

Images were manually annotated using **ReNom Tag**. Bounding boxes were drawn around each animal instance and assigned the correct class label. The annotations were exported in Pascal VOC XML format, which is compatible with the TensorFlow Object Detection API.

---

## Data Preprocessing

- XML cleaning to ensure annotation compatibility
- 90/10 train-test split
- Label mapping for class IDs
- Conversion to TFRecord format for efficient training

### Key Insights from EDA

- Balanced class distribution
- Most images contain a single object, with some multi-object cases
- Bounding boxes are often small relative to image size
- Image resolutions vary but cluster around common sizes

---

## Models

### Faster R-CNN (ResNet-101)

- Two-stage detector
- Higher accuracy, slower inference
- Input resolution: 1024 × 1024
- Pre-trained on COCO dataset

**Training configuration:**

- Batch size: 2
- Steps: 12,000
- Cosine decay learning rate with warm-up
- Data augmentation:
  - horizontal flipping
  - contrast adjustment

### SSD (ResNet-50 FPN)

- One-stage detector
- Faster and more efficient
- Input resolution: 640 × 640
- Pre-trained on COCO dataset

**Training configuration:**

- Batch size: 8
- Steps: 12,000
- Cosine decay learning rate
- Same augmentation as Faster R-CNN

---

## Training

- Transfer learning from COCO pre-trained models
- TensorFlow Object Detection API
- GPU-accelerated training
- TensorBoard used to monitor:
  - loss convergence
  - learning rate behaviour
  - training stability

Loss curves showed rapid initial convergence followed by stabilisation.

---

## Evaluation

Models were evaluated using COCO detection metrics.

### Faster R-CNN Results

- mAP ≈ 0.84
- AP@0.5 ≈ 0.99
- AP@0.75 ≈ 0.96

Faster R-CNN achieved strong performance on medium and large objects, with high localisation accuracy and stable recall across thresholds.

### SSD Results

- mAP ≈ 0.81
- AP@0.5 ≈ 0.99
- AP@0.75 ≈ 0.91

SSD achieved faster inference but showed slightly lower precision on medium objects and struggled more with complex multi-object scenes.

---

## Model Comparison

| Model | Strengths | Weaknesses |
|---|---|---|
| Faster R-CNN | High accuracy, precise bounding boxes | Slower and more computationally expensive |
| SSD | Faster and more efficient | Lower precision in complex scenes |

---

## Inference

- Models exported as TensorFlow SavedModels
- Inference performed on unseen images
- Outputs include:
  - bounding boxes
  - class labels
  - confidence scores

### Observations

- Both models correctly identified all three species
- Faster R-CNN produced tighter bounding boxes
- SSD occasionally missed objects or produced less precise boxes
- Multi-object scenes remained more challenging

---

## Technologies Used

- Python
- TensorFlow Object Detection API
- TensorFlow
- NumPy
- Matplotlib
- TensorBoard
- ReNom Tag

---

## Project Structure

```text
preprocessing.ipynb   # Data preparation, annotation handling and EDA
training.ipynb        # Model training
evaluation.ipynb      # Model evaluation using COCO metrics
inference.ipynb       # Predictions on unseen images
tensorboard.ipynb     # Training visualisation
```
## Key Insights
- Manual annotation quality is important for reliable object detection performance
- Transfer learning improves performance on relatively small domain-specific datasets
- Faster R-CNN provided better localisation accuracy than SSD
- SSD offered a better speed-efficiency trade-off
- Small object detection remains a key challenge in camera trap imagery
## Conclusion
This project demonstrates a complete object detection pipeline for wildlife monitoring, combining manual data annotation, preprocessing, deep learning model training, evaluation, and inference. It highlights the trade-off between accuracy and efficiency in modern object detection architectures and provides a foundation for real-world ecological monitoring systems.
