# IDL Project combined audio + image website

This version requires **both an audio file and an image file** in the same form submission.
Clicking the single **Analyze audio + image** button runs both models, then displays both
predictions and their individual confidence values.

## Expected layout
Place these files in the root of your existing IDL_Project folder, next to `audio_model/`
and `image_model/`:

```text
IDL_Project/
├── app.py
├── requirements.txt
├── templates/index.html
├── static/style.css
├── audio_model/saved_model/best_lstm_mwp2.keras
├── audio_model/processed_data/scaler.pkl
└── image_model/saved_model/best_image_texture_mobilenetv2.keras
```

If your saved audio model has a different filename, update `AUDIO_MODEL_PATH` in `app.py`.
The image path must point to the texture-aware MobileNetV2 model you evaluated.

## Run
From your activated virtual environment and the project root:

```bash
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`.

The default threshold is 80%. For local configuration, set `CONFIDENCE_THRESHOLD` before
starting the server. A result below that threshold is labelled `Uncertain`. This does not
calibrate the model's confidence or guarantee correctness.

## Workflow
1. Browser submits both files to `/predict`.
2. Flask validates that both files are present and their extensions are allowed.
3. Files are temporarily saved in `uploads/`.
4. Audio is decoded to mono 16 kHz, cropped/padded to 8 seconds, converted to 64-bin
   log-Mel features, and transformed with the saved scaler.
5. Image is decoded, contrast/edge enhanced, resized to 224x224, and normalized with
   MobileNetV2 preprocessing.
6. The saved audio LSTM and image MobileNetV2 model each produce a sigmoid probability
   for class 1. Each output is mapped to class 0 or 1 at 0.5; confidence is the probability
   of the selected class.
7. The website applies the 80% display threshold independently to each result.
8. Both temporary uploads are deleted after processing.

Important: verify audio inference preprocessing against your original audio prediction script.
Training-time and inference-time preprocessing must match exactly. This website does not
modify audio training or evaluation scripts.

## Safety and privacy
This is an experimental demo, not a medical, emergency, or child-care decision system.
An infant's facial expression alone cannot establish whether the infant needs care. Do not
use predictions to make real childcare decisions. The app binds to localhost and should not
be exposed publicly without production-grade security.


## Latest reproducible training run

The repository's automated training workflow completed both training and holdout evaluation successfully on 7 December 2026 (GitHub Actions run [47794633142](https://github.com/Fire557/IDL_Project_2/actions/runs/47794633142)). The run retrained both models from the prepared dataset and saved the best-validation-loss checkpoints.

| Model | Internal holdout size | Accuracy | Precision* | Recall* | F1* | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Audio BiLSTM | 108 | 97.22% | 0.9697 | 0.9412 | 0.9552 | 0.9976 |
| Image MobileNetV2 | 97 | 91.75% | 0.9315 | 0.9577 | 0.9444 | 0.9317 |

*Precision, recall and F1 in the summary above are for label 1 (Not_Need_to_Attend), because the sigmoid output represents the probability of class 1. Class-wise results and confusion matrices are printed in the evaluation logs. For the audio model, the holdout confusion matrix (true rows, predicted columns; labels 0,1) was [[73, 1], [2, 32]]. For the image model it was [[21, 5], [3, 68]]; notably, 5 of 26 Need_to_attend images were predicted as label 1 in this small holdout. Do not interpret these as clinical performance estimates.

The run prepared 720 unique audio files (504/108/108 train/validation/test source files; audio training includes training-only augmentation) and 644 unique images (450/97/97). Exact-content duplicates with conflicting labels were excluded for review. The preparation summary and evaluation/training logs are retained in the workflow artifact. The artifact includes the trained .keras checkpoints and the audio scaler.pkl required by the Flask demo.

### Evaluation limitations

- These are file-level internal holdout results from the repository's own dataset, not an independent external, infant-independent, hospital, or clinical validation. Infant/session identifiers were not available for grouped splitting.
- The image model's label mapping is based on sad versus happy/normal expression labels. Facial expression alone does not establish an infant's actual care needs.
- The audio and image models are evaluated independently. Showing both outputs on one page is not multimodal fusion.
- A confidence threshold is not calibration and does not guarantee correctness. The app's Uncertain display is a threshold-based abstention only.
- MIND is an experimental research prototype, not a medical device or substitute for certified monitors, clinical assessment, or nurse judgement. Do not use these models to make real-world infant-care decisions.
- Before any clinical use, the system would require appropriately consented and representative data, infant/session-level and external validation, prospective clinical evaluation, subgroup and site robustness testing, calibration, privacy/security review, regulatory assessment, and hospital approval.
