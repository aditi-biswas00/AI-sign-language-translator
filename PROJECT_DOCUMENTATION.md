# SignAI Project Documentation

## 1. Project overview

SignAI is a sign-language AI prototype that combines a browser-based interface, MediaPipe hand tracking, and machine-learning models for gesture recognition and sentence generation. The current repository contains a front-end demo app for home, learning, practice, dataset collection, and translator pages, plus a Flask backend that stores hand landmarks in the project dataset folders. The ML side is more advanced than the plain alphabet classifier: the project includes a sentence-level model based on a video encoder, pose encoder, gated fusion, and a T5-style text decoder.

The codebase is best understood as an active prototype rather than a finished product. The front-end UI and supporting scripts are in place, the dataset API is working, and there is a pretrained checkpoint at ml/pretrained/model_best.pth, but some full end-to-end flows still require wiring, dataset collection, and model integration.

## 2. Current status in plain terms

At the moment, the project has:
- a working web app shell with multiple pages;
- MediaPipe-based webcam hand detection in JavaScript;
- a Flask dataset-saving endpoint;
- a sentence-generation model checkpoint and training code;
- a dataset-collection workflow for ISL/ASL labels;
- no complete production live prediction pipeline connected from browser to model output.

The project is therefore in an experimental/portfolio stage: the core components exist, but the full product flow is not yet closed end-to-end.

## 3. Architecture at a glance

**Frontend:** `frontend/` contains HTML pages and JavaScript logic for camera access, learning content, and dataset collection.

**Backend:** `backend/server.py` exposes dataset APIs and stores samples under `ml/dataset`.

**Machine learning:** ml/ contains training and inspection scripts plus a sentence model in sentence_model.py and a pretrained checkpoint.

**Data folders:** ml/dataset/ is the working dataset folder, while ml/pretrained/ holds the model file.

## 4. Frontend and product UX

The browser app includes pages for:
- Home (`frontend/index.html`)
- Translator (`frontend/translator.html`)
- Learning (`frontend/learning.html`)
- Practice (`frontend/practice.html`)
- AI Teacher (`frontend/ai-teacher.html`)
- Dataset collection (`frontend/dataset.html`)

The frontend uses MediaPipe Hands to draw hand landmarks on a canvas. `frontend/js/camera.js` handles general camera + landmark processing; `frontend/js/dataset.js` handles sample capture and saving; `frontend/js/practice.js` contains a demo prediction flow with a fixed confidence score. This means the product UI exists, but some of the demonstration logic is still mock or placeholder behavior rather than model-driven output.

## 5. Backend dataset server

backend/server.py creates project dataset folders and exposes a POST endpoint at /api/dataset/save. The backend validates JSON payloads, checks that each sample contains 21 MediaPipe hand landmarks, and saves them as timestamped JSON files under a label directory such as ml/dataset/ISL/A/. It also exposes a home/status route.

This is a functional dataset collection layer. It is not yet a complete inference API because no /api/predict route is implemented in the file that is currently checked in.

## 6. Machine learning pipeline

The project contains two types of ML work in the current repository:

### 6.1 Alphabet classifier (older baseline)

ml/train.py loads a CSV dataset named landmarks.csv, drops empty rows, splits data with train_test_split, and trains a RandomForestClassifier with 
n_estimators=300 and class balancing. This is a conventional landmark-classification prototype for alphabet labels.

The model is saved under ml/models/ and ml/predict.py is designed to load it and predict from landmark vectors. The repository does not currently show a populated model folder or a complete dataset stack for this path, so it should be treated as a baseline pipeline rather than the final production model.

### 6.2 Sentence model (current advanced model)

The more advanced model lives in ml/sentence_model.py. It defines:
- VideoSelfAttention and TemporalSelfAttention
- VideoTransformerLayer
- VideoEmbeddings
- VideoEncoder
- PoseEncoder
- GatedFusion
- SentenceModel

This model combines a video encoder (12 layers, hidden size 768) with a pose encoder (2 transformer layers), then fuses the two streams with gated attention and passes the result through a T5-based decoder (T5ForConditionalGeneration). The model configuration includes:
- POSE_FEATURES = 195
- VIDEO_FRAMES = 8
- HIDDEN_SIZE = 768
- T5_VOCAB_SIZE = 32128
- T5_LAYERS = 12

The checkpoint ml/pretrained/model_best.pth is the repository's current trained/best model artifact.

## 7. Dataset and data sources

The project includes reference assets for ISL and ASL, although the quality and completeness vary by folder. The root folder contains official poster PDFs from ISLRTC. The project also includes placeholder dataset directories under ml/dataset/ASL/ and ml/dataset/ISL/, but the actual captured JSON samples are not populated in the checked-in repo state.

This means the project has the structure and collection pipeline, but it does not yet contain a complete training dataset for production-class recognition.

## 8. Real workflow

A realistic end-to-end workflow in the current code is:

1. Browser requests webcam access via MediaPipe.
2. Hand landmarks are drawn on canvas and exposed to JS logic.
3. dataset.js sends landmark data to the Flask API.
4. backend/server.py validates and stores them under ml/dataset.
5. ml/train.py or the sentence model pipeline can be used to train on collected data.
6. A pretrained checkpoint can be loaded using ml/inspect_model.py or ml/sentence_model.py.

This is a proper prototype flow, but a full browser-to-model prediction loop is not yet complete.

## 9. Technical stack

The codebase uses these major technologies:

| Technology | Role | Evidence in repo |
| --- | --- | --- |
| HTML/CSS/JS | Front-end Web UI | frontend/*.html, frontend/js/*.js, frontend/css/style.css |
| MediaPipe Hands | Real-time hand detection | camera.js, dataset.js, practice.js |
| Flask | Backend API | backend/server.py |
| Python | ML training and model logic | ml/*.py |
| PyTorch | Sentence model and transformer blocks | ml/sentence_model.py |
| Transformers | T5 decoder | from transformers import T5Config, T5ForConditionalGeneration |
| scikit-learn | Random Forest baseline | ml/train.py |
| joblib / pandas | Model persistence and CSV training | ml/train.py, ml/predict.py |

## 10. Setup and running

The repo is structured for a local prototype setup:

1. Open the frontend pages in a browser.
2. Start the Flask backend from backend/server.py or the project environment.
3. Use the dataset page to collect gesture samples.
4. Train models with scripts in ml/ as needed.
5. Load the checkpoint in ml/pretrained/model_best.pth for sentence-model inspection or experimentation.

The exact commands depend on the environment, but the repository clearly supports a local Python + browser workflow rather than a cloud deployment.

## 11. Current limitations

The main limitations in the current repo are:
- no complete end-to-end live translation from frontend to trained model;
- practice.js still contains a demo confidence value instead of true model output;
- the app does not yet expose a real prediction API in the checked-in backend;
- dataset folders are not fully populated with captured samples;
- the browser app appears to be a UI prototype rather than a fully connected product;
- some older baseline scripts still describe a simpler Random Forest flow while the newer model is transformer-based.

## 12. Recommended next steps

The most valuable next steps are:

1. Populate and audit a real dataset with consistent labels and signer diversity.
2. Build a proper /api/predict endpoint and connect it to the frontend translator.
3. Validate the sentence model using real data and report actual metrics.
4. Replace placeholder demo confidence scores in the practice flow with real model predictions.
5. Clean up the older Random Forest baselines so the documentation and code reflect the same active architecture.

## 13. Bottom line

SignAI is a promising sign-language AI prototype with a strong front-end foundation, a working dataset collection flow, and a modern transformer-based sentence model in the ML layer. It is not yet a complete end-to-end deployed translator, but it has the core pieces and architecture needed for further development.
