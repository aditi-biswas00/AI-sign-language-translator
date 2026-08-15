# Recent work update

This folder was updated to reflect the current repository state, not the earlier baseline assumptions.

## Current code reality
- The frontend contains a multi-page sign-language web app.
- MediaPipe-based webcam hand tracking is active in JS.
- The Flask backend stores hand landmark JSON samples under ml/dataset/.
- The ML side includes both a Random Forest baseline and a more advanced transformer-style sentence model.
- The project has a pretrained checkpoint at ml/pretrained/model_best.pth.
- The product is still a strong prototype, not a fully connected production translator.

## Key point
The recent work is real and more advanced than the older docs. The project now contains a research-style sentence-generation stack, but the end-to-end app flow still needs data completion and live prediction integration.
