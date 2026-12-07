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
