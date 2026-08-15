# Product Documentation

## 1. Product summary

SignAI is a web-based sign language learning and recognition platform that aims to help users understand and practice Indian and American Sign Language. The current codebase includes a browser interface, webcam-based hand detection, and a machine-learning pipeline that is more advanced than a basic alphabet classifier. The app is designed to support both learning and data collection, with a clear road toward real-time recognition.

## 2. Who it is for

The product targets:
- deaf or hard-of-hearing users who need sign-language support;
- hearing users who want to learn sign language;
- teachers and students using visual practice tools;
- developers building a dataset and training pipeline for ISL/ASL recognition.

## 3. Current product status

| Area | Status | Notes |
| --- | --- | --- |
| Front-end pages | Working | Multiple pages exist in frontend/ |
| Webcam hand detection | Working | MediaPipe Hands is used in JS scripts |
| Dataset collection API | Working | backend/server.py saves landmark JSON files |
| Sentence model checkpoint | Present | ml/pretrained/model_best.pth exists |
| Real browser-to-model translation | Not fully connected | Model output is not yet wired to the UI |
| Full production dataset | Not complete | Data folders are not fully populated |
| Practice confidence scoring | Demo only | practice.js uses a static score |

## 4. Features already in the repo

### Core app pages
- Home page with platform overview
- Translator page
- Learning page
- Practice page
- AI Teacher page
- Dataset page

### Vision features
- MediaPipe hand tracking
- 21-landmark detection
- Hand visual overlays on canvas
- Webcam permission and camera start/stop flow

### Data features
- JSON landmark payloads
- Automatic dataset storage by language/label
- Timestamped files in label folders

### ML features
- Random Forest baseline pipeline
- Advanced sentence model using video + pose fusion
- T5-style decoder for text generation

## 5. Features not yet complete

- End-to-end translator output from live webcam to model prediction
- Deployment-ready ML API
- Real user authentication or product accounts
- Full sign sentence recognition with validated metrics
- A complete, balanced dataset for production quality

## 6. Product architecture

The product architecture is split into three layers:

1. Front-end app (HTML/CSS/JS)
2. Flask dataset backend
3. Python ML training and inference layer

## 7. What the recent work added

Recent repository work clearly advances the project beyond a basic demo:
- transformer-based sentence model implementation;
- T5 decoder integration;
- gated visual + pose fusion architecture;
- a pretrained checkpoint file;
- cleaner module separation for model inspection and experiments.

This means the project is now more aligned with research-style recognition work than a simple static gesture gallery.

## 8. Practical interpretation

The app is currently best described as a prototype system with the right architecture for a sign-language AI product. It has the interface, dataset tooling, and ML experimentation foundation, but the last mile—fully connected, tested, and production-ready recognition—is still in progress.

## 9. Recommended next product milestones

1. Connect live webcam prediction to the real model API.
2. Replace the practice page demo score with true inference.
3. Collect a real labeled dataset across signers and gestures.
4. Measure model performance with clear validation metrics.
5. Move from prototype to user-facing product flow.
