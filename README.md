# Final Project — Transfer Learning for Image Classification

DSCI-552 (Machine Learning for Data Science) — Final Project.

## Structure

```
.
├── README.md
├── requirements.txt
├── Final Project.pdf
├── seg_train/            (dataset, not required in the submission)
│   └── seg_train/<7 scene folders>
├── seg_test/             (dataset, not required in the submission)
├── Shelar_Kartik_Final_Project.ipynb
└── Shelar_Kartik_Final_Project.pdf
```

## Contents

- `Shelar_Kartik_Final_Project.ipynb` — the executed notebook with all results,
  plots, and outputs:
  - **(b) Data exploration and pre-processing**: images of the seven scenes
    (buildings, desert, forest, glacier, mountain, sea, street) are read with
    OpenCV, resized to 224 × 224, and their labels one-hot encoded. A
    stratified 20% of each class in the training set is held out for
    validation (12,827 training, 3,207 validation, and 3,400 test images).
  - **(c) Transfer learning** with ResNet50, ResNet101 (for the assignment's
    ResNet100, which Keras does not provide), EfficientNetB0, and VGG16. The
    ImageNet networks are frozen, and their penultimate-layer outputs are the
    features. Only a new head is trained: a dense layer with L2
    regularization, batch normalization, ReLU, 20% dropout, and softmax, with
    the ADAM optimizer and categorical cross entropy.
  - Training images are augmented by random crop, zoom, rotation, flip,
    contrast, and translation. Each model trains for up to 50 epochs, with
    early stopping on validation accuracy from epoch 20 (patience 10). The
    weights with the lowest validation error are kept, and training and
    validation error are plotted against epochs.
  - Training, validation, and test Precision, Recall, AUC (one-vs-rest), and
    F1 (macro averages and per class), with a comparison of the models.
    ResNet101 scores highest (test macro F1 = 0.941), slightly ahead of
    ResNet50 and EfficientNetB0, while VGG16 is clearly the weakest.
- `Shelar_Kartik_Final_Project.pdf` — the notebook printed to PDF (20 pages).
- `Final Project.pdf` — assignment.

## Setup

```bash
pip install -r requirements.txt
```

Set `DATA_DIR` in the first code cell to the folder that contains the
dataset's `seg_train/` and `seg_test/` folders (it defaults to the notebook's
folder). The original folder structure and names are used unchanged.

Trained weights are saved to `results/`, and finished models are reloaded from
there. Without `results/`, the notebook trains all four models from scratch,
which takes several hours (on a GPU, a ResNet101 epoch took about 2.5 minutes).
