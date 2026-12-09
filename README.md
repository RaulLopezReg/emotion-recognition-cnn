# Real-Time Emotion Recognition — CNN + OpenCV

Webcam application that detects faces and recognizes the expressed **emotion** in real time, using a convolutional neural network trained on the **FER-2013** dataset (~28,700 grayscale 48×48 face images, 7 emotion classes).

## How it works

1. A Haar cascade (bundled with OpenCV) detects the face in each webcam frame.
2. The face crop is converted to grayscale and resized to 48×48.
3. A Keras CNN predicts one of 7 emotions: `angry, disgust, fear, happy, neutral, sad, surprise`.
4. The predicted label is drawn over the face on the live video feed.

## Model

- Trained on **FER-2013** (48×48 grayscale, 7 classes).
- Architecture: stacked `Conv2D → MaxPooling → Dropout(0.4)` blocks → `Flatten` → `Dense` → softmax (~15.5M parameters).
- Training and evaluation: `entrenamiento.ipynb` (27 code cells — data loading, normalization, training, saving).

## Files

| File | Purpose |
|---|---|
| `detector_de_emociones.py` | Real-time webcam demo (OpenCV + Keras) |
| `entrenamiento.ipynb` | Training notebook for the CNN |
| `emotiondetector.json` | Model architecture (Keras JSON) |
| `requirements.txt` | Dependencies |

The trained weights (`emotiondetector.h5`, ~130 MB) are **not committed** to the repository by design — the dataset and weights are excluded via `.gitignore`. Run the notebook to train and generate the weights, or place your own.

## Getting started

```bash
pip install -r requirements.txt
python detector_de_emociones.py   # requires a webcam
```

## Notes on accuracy (honest expectations)

FER-2013 is a known-hard dataset: the `disgust` class is severely under-represented (~600 images vs ~8,900 for `happy`), and public benchmarks for CNNs of this size land around **60–65% test accuracy**. This project uses a standard, fully reproducible architecture — worth keeping in mind when comparing it to state-of-the-art results.

Ideas for improvement: class weighting for the `disgust` imbalance, data augmentation (rotation/shift/zoom), per-class evaluation with a confusion matrix.

## License

MIT — see [LICENSE](LICENSE).
