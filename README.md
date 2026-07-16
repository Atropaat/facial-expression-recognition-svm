# Facial Expression Recognition (Local–Global SVM)

Implementation accompanying the paper **"Mobile-Optimized Facial Expression Recognition Techniques."**
The method extracts geometric features from 68 facial landmarks, splits the face into 8 regions
(jawline, eyebrows, eyes, outer/inner mouth, all-points), trains a **local SVM per region**, and
combines the local predictions into a **global SVM** for the final emotion label — a lightweight,
CNN-free pipeline suitable for resource-constrained (mobile) settings.

## Method overview

1. **Face & landmark detection** — `dlib` frontal face detector + 68-point shape predictor.
2. **Region-based geometric descriptors** — for each of 8 facial regions, normalized/log-scaled
   distances from the region centroid (scale-normalized by face width, with asymmetry corrections).
3. **Local SVMs** — one RBF-SVM per region, hyperparameters tuned via `GridSearchCV`.
4. **Global SVM** — trained on the concatenated class-probability outputs of the 8 local SVMs.
5. **Evaluation** — accuracy, classification report, confusion matrix.

## Dataset

Trained on **KDEF (Karolinska Directed Emotional Faces)**, 7 emotion classes:
`afraid, angry, disgusted, happy, neutral, sad, surprised`.

> [kaggle](https://www.kaggle.com/datasets/chenrich/kdef-database)


## Results

| Metric | Value |
|---|---|
| **Accuracy** | **75.73%** |

Full per-class precision/recall/F1 and the confusion matrix are generated at the end of the notebook
(`results/confusion_matrix.png` — add the exported image here after running it).

## Project structure

```
.
├── notebook/
│   └── facial_expression_recognition.ipynb
├── results/
│   └── confusion_matrix.png        # exported from the notebook
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup & usage

```bash
git clone https://github.com/Atropaat/facial-expression-recognition-svm.git
cd facial-expression-recognition-svm
pip install -r requirements.txt

# 68-point landmark model (not included, downloaded automatically by the notebook)
wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
bzip2 -d shape_predictor_68_face_landmarks.dat.bz2
```

Then open `notebook/facial_expression_recognition.ipynb` and run it end to end
(replace the Colab/Google Drive-specific paths with your local dataset path — see the
notes inside the notebook).

## Citation

```bibtex
@article{your_citation_key,
  title   = {Mobile-Optimized Facial Expression Recognition Techniques},
  year    = {2021},
  journal = {IEEE}
}
```

This project uses the KDEF dataset and dlib's facial landmark model. All rights belong to their respective owners. This code is for educational purposes only.

---
