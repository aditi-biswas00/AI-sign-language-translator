/* =========================================================
   SIGN AI - REAL ML TRANSLATOR

   Camera
      ↓
   MediaPipe Hand Detection
      ↓
   8 Frames
      ↓
   Flask ML Backend
      ↓
   Prediction + Confidence
      ↓
   Text / Voice
========================================================= */


/* =========================================================
   CONFIG
========================================================= */

const ML_API_URL =
    "http://127.0.0.1:5000/api/predict";

const REQUIRED_FRAMES = 8;

const FRAME_INTERVAL = 120;


/* =========================================================
   STATE
========================================================= */

let latestLandmarks = null;

let frameBuffer = [];

let captureTimer = null;

let isPredicting = false;

let lastPrediction = "";

let lastConfidence = null;

let predictionRequestId = 0;


/* =========================================================
   VIDEO
========================================================= */

const mlVideo =
    document.getElementById("inputVideo");


/* =========================================================
   DOM
========================================================= */

const predictionElement =
    document.getElementById("prediction");

const predictionHint =
    document.getElementById("predictionHint");

const confidenceValue =
    document.getElementById("confidenceValue");

const confidenceProgress =
    document.getElementById("confidenceProgress");

const textOutput =
    document.getElementById("textOutput");

const speakBtn =
    document.getElementById("speakBtn");

const signLanguage =
    document.getElementById("signLanguage");

const translationMode =
    document.getElementById("translationMode");


/* =========================================================
   CAMERA CHECK
========================================================= */

function isCameraActuallyRunning() {

    if (!mlVideo) {
        return false;
    }


    if (
        mlVideo.readyState < 2 ||
        mlVideo.videoWidth === 0 ||
        mlVideo.videoHeight === 0
    ) {

        return false;

    }


    const stream =
        mlVideo.srcObject;


    if (!stream) {
        return false;
    }


    if (
        typeof stream.getVideoTracks !==
        "function"
    ) {

        return true;

    }


    const tracks =
        stream.getVideoTracks();


    if (
        !tracks ||
        tracks.length === 0
    ) {

        return false;

    }


    return tracks.some(
        function (track) {

            return (
                track.readyState === "live" &&
                track.enabled !== false
            );

        }
    );

}


/* =========================================================
   PREDICTION MESSAGE
========================================================= */

function setPredictionHint(message) {

    if (predictionHint) {

        predictionHint.textContent =
            message;

    }

}


/* =========================================================
   RECEIVE LANDMARKS FROM camera.js
========================================================= */

window.processHandLandmarks =
    function (landmarks) {

        latestLandmarks =
            landmarks;


        if (
            !Array.isArray(landmarks) ||
            landmarks.length !== 21
        ) {

            return;

        }


        if (!isPredicting) {

            setPredictionHint(
                "Hand detected — collecting sign frames..."
            );

        }


        /*
         * Automatically start collecting
         * when MediaPipe detects a valid hand.
         */

        if (
            !captureTimer &&
            !isPredicting
        ) {

            startFrameCollection();

        }

    };


/* =========================================================
   CAPTURE CURRENT VIDEO FRAME
========================================================= */

function captureCurrentFrame() {

    if (!mlVideo) {
        return null;
    }


    if (
        mlVideo.readyState < 2 ||
        !mlVideo.videoWidth ||
        !mlVideo.videoHeight
    ) {

        return null;

    }


    const canvas =
        document.createElement(
            "canvas"
        );


    canvas.width =
        mlVideo.videoWidth;


    canvas.height =
        mlVideo.videoHeight;


    const context =
        canvas.getContext(
            "2d"
        );


    if (!context) {
        return null;
    }


    context.drawImage(
        mlVideo,
        0,
        0,
        canvas.width,
        canvas.height
    );


    return canvas.toDataURL(
        "image/jpeg",
        0.75
    );

}


/* =========================================================
   START FRAME COLLECTION
========================================================= */

function startFrameCollection() {

    if (
        captureTimer ||
        isPredicting
    ) {

        return;

    }


    if (
        !mlVideo ||
        mlVideo.readyState < 2 ||
        !mlVideo.videoWidth ||
        !mlVideo.videoHeight
    ) {

        return;

    }


    frameBuffer = [];


    setPredictionHint(
        `Collecting sign frames... 0/${REQUIRED_FRAMES}`
    );


    console.log(
        "Starting ML frame collection..."
    );


    captureTimer =
        setInterval(
            collectFrame,
            FRAME_INTERVAL
        );

}


/* =========================================================
   COLLECT FRAME
========================================================= */

function collectFrame() {

    if (isPredicting) {
        return;
    }


    /*
     * Camera must still be running.
     */

    if (
        !isCameraActuallyRunning()
    ) {

        stopFrameCollection();

        frameBuffer = [];

        latestLandmarks = null;


        setPredictionHint(
            "Camera is off."
        );


        return;

    }


    /*
     * Require a valid hand.
     */

    if (
        !Array.isArray(
            latestLandmarks
        ) ||
        latestLandmarks.length !== 21
    ) {

        return;

    }


    const frame =
        captureCurrentFrame();


    if (!frame) {
        return;
    }


    frameBuffer.push(
        frame
    );


    const currentCount =
        frameBuffer.length;


    console.log(
        `Captured frame ${currentCount}/${REQUIRED_FRAMES}`
    );


    setPredictionHint(
        `Collecting sign frames... ${currentCount}/${REQUIRED_FRAMES}`
    );


    if (
        currentCount >=
        REQUIRED_FRAMES
    ) {

        stopFrameCollection();


        const frames =
            frameBuffer.slice(
                0,
                REQUIRED_FRAMES
            );


        frameBuffer = [];


        predictFrames(
            frames
        );

    }

}


/* =========================================================
   STOP FRAME COLLECTION
========================================================= */

function stopFrameCollection() {

    if (captureTimer) {

        clearInterval(
            captureTimer
        );

        captureTimer = null;

    }

}


/* =========================================================
   SEND FRAMES TO BACKEND
========================================================= */

async function predictFrames(frames) {

    if (
        !Array.isArray(frames) ||
        frames.length !== REQUIRED_FRAMES
    ) {

        return;

    }


    if (isPredicting) {
        return;
    }


    isPredicting = true;


    const requestId =
        ++predictionRequestId;


    setPredictionHint(
        "🧠 AI is processing the sign..."
    );


    try {

        const response =
            await fetch(
                ML_API_URL,
                {

                    method: "POST",

                    headers: {
                        "Content-Type":
                            "application/json"
                    },

                    body:
                        JSON.stringify({
                            frames: frames
                        })

                }
            );


        const data =
            await response.json();


        if (!response.ok) {

            throw new Error(
                data.message ||
                `HTTP Error ${response.status}`
            );

        }


        if (
            data.success === false
        ) {

            throw new Error(
                data.message ||
                "Prediction failed."
            );

        }


        const predicted =
            String(
                data.prediction ||
                data.label ||
                data.result ||
                ""
            ).trim();


        if (!predicted) {

            throw new Error(
                "Backend returned no prediction."
            );

        }


        /*
         * Ignore an old response.
         */

        if (
            requestId !==
            predictionRequestId
        ) {

            return;

        }


        updatePrediction(
            predicted,
            data.confidence
        );


        setPredictionHint(
            "✓ Prediction complete — show the next sign."
        );


        console.log(
            "ML Prediction:",
            predicted
        );


        console.log(
            "Confidence:",
            data.confidence
        );


    } catch (error) {

        console.error(
            "ML Prediction Error:",
            error
        );


        setPredictionHint(
            "ML prediction failed: " +
            error.message
        );


    } finally {

        isPredicting = false;

        latestLandmarks = null;


        /*
         * Wait a little before allowing
         * the next automatic collection.
         */

        setTimeout(
            function () {

                if (
                    isCameraActuallyRunning() &&
                    !isPredicting &&
                    !captureTimer
                ) {

                    setPredictionHint(
                        "Show the next sign..."
                    );

                }

            },
            700
        );

    }

}


/* =========================================================
   UPDATE PREDICTION UI
========================================================= */

function updatePrediction(
    sign,
    confidence
) {

    lastPrediction =
        sign;


    lastConfidence =
        confidence;


    /* -----------------------------------------------------
       PREDICTION
    ----------------------------------------------------- */

    if (predictionElement) {

        predictionElement.textContent =
            sign;

    }


    /* -----------------------------------------------------
       CONFIDENCE
    ----------------------------------------------------- */

    let percent = null;


    if (
        confidence !== null &&
        confidence !== undefined &&
        confidence !== ""
    ) {

        let numeric =
            Number(confidence);


        if (!Number.isNaN(numeric)) {

            if (numeric <= 1) {
                numeric *= 100;
            }


            numeric =
                Math.max(
                    0,
                    Math.min(
                        100,
                        numeric
                    )
                );


            percent =
                Math.round(
                    numeric
                );

        }

    }


    if (confidenceValue) {

        confidenceValue.textContent =
            percent === null
                ? "—"
                : `${percent}%`;

    }


    if (confidenceProgress) {

        confidenceProgress.style.width =
            percent === null
                ? "0%"
                : `${percent}%`;

    }


    /* -----------------------------------------------------
       TEXT OUTPUT
    ----------------------------------------------------- */

    if (textOutput) {

        /*
         * If the text area already contains
         * previous translated text, append the
         * new sign instead of destroying it.
         */

        const current =
            textOutput.textContent.trim();


        const emptyMessages = [

            "—",

            "Your translated text will appear here.",

            "Start camera to begin translation."

        ];


        if (
            !current ||
            emptyMessages.includes(current)
        ) {

            textOutput.textContent =
                sign;

        } else {

            /*
             * Avoid duplicate consecutive signs.
             */

            const words =
                current.split(/\s+/);


            if (
                words[words.length - 1] !==
                sign
            ) {

                textOutput.textContent =
                    `${current} ${sign}`;

            }

        }

    }


    /* -----------------------------------------------------
       VOICE
    ----------------------------------------------------- */

    if (
        translationMode &&
        translationMode.value ===
        "sign-voice"
    ) {

        speakPrediction(
            sign
        );

    }

}


/* =========================================================
   SPEECH
========================================================= */

function speakPrediction(text) {

    if (
        !text ||
        !("speechSynthesis" in window)
    ) {

        return;

    }


    window.speechSynthesis.cancel();


    const speech =
        new SpeechSynthesisUtterance(
            text
        );


    speech.lang =
        "en-IN";


    speech.rate =
        0.9;


    window.speechSynthesis.speak(
        speech
    );

}


/* =========================================================
   SPEAK BUTTON
========================================================= */

if (speakBtn) {

    speakBtn.addEventListener(
        "click",
        function () {

            if (lastPrediction) {

                speakPrediction(
                    lastPrediction
                );

                return;

            }


            if (
                textOutput &&
                textOutput.textContent &&
                textOutput.textContent !== "—"
            ) {

                speakPrediction(
                    textOutput.textContent
                );

            }

        }
    );

}


/* =========================================================
   LANGUAGE CHANGE
========================================================= */

if (signLanguage) {

    signLanguage.addEventListener(
        "change",
        function () {

            const language =
                this.value;


            setPredictionHint(
                `${language} selected — show a sign to the camera.`
            );

        }
    );

}


/* =========================================================
   TRANSLATION MODE
========================================================= */

if (translationMode) {

    translationMode.addEventListener(
        "change",
        function () {

            if (
                this.value ===
                "sign-voice"
            ) {

                setPredictionHint(
                    "🔊 Sign → Voice mode active."
                );

            }

            else if (
                this.value ===
                "sign-text"
            ) {

                setPredictionHint(
                    "📝 Sign → Text mode active."
                );

            }

            else {

                setPredictionHint(
                    "Text → Sign mode selected."
                );

            }

        }
    );

}


/* =========================================================
   INITIALIZE
========================================================= */

function initializeMLCapture() {

    if (!mlVideo) {

        console.warn(
            "ML: inputVideo element not found."
        );

        return;

    }


    setPredictionHint(
        "Camera ready — show a sign."
    );


    console.log(
        "✓ SIGN AI ML translator initialized"
    );

}


/* =========================================================
   CLEANUP
========================================================= */

function cleanupMLCapture() {

    predictionRequestId++;


    stopFrameCollection();


    frameBuffer = [];


    latestLandmarks = null;


    isPredicting = false;


    setPredictionHint(
        "Camera is off."
    );

}


/* =========================================================
   GLOBAL STOP FUNCTION
========================================================= */

window.stopSignAIMLCapture =
    function () {

        cleanupMLCapture();

    };


/* =========================================================
   CAMERA STOP CALLBACK
========================================================= */

window.onSignAICameraStopped =
    function () {

        cleanupMLCapture();

    };


/* =========================================================
   PAGE EXIT
========================================================= */

window.addEventListener(
    "beforeunload",
    function () {

        cleanupMLCapture();

    }
);


/* =========================================================
   INITIAL UI
========================================================= */

if (predictionElement) {

    predictionElement.textContent =
        "—";

}


if (confidenceValue) {

    confidenceValue.textContent =
        "—";

}


if (confidenceProgress) {

    confidenceProgress.style.width =
        "0%";

}


if (predictionHint) {

    predictionHint.textContent =
        "Camera ready — show a sign.";

}


/* =========================================================
   PAGE LOAD
========================================================= */

window.addEventListener(
    "load",
    function () {

        initializeMLCapture();

    }
);


/* =========================================================
   READY
========================================================= */

console.log(
    "========================================"
);

console.log(
    "SIGN AI TRANSLATOR READY"
);

console.log(
    "8 FRAME ML PIPELINE READY"
);

console.log(
    "API:",
    ML_API_URL
);

console.log(
    "========================================"
);