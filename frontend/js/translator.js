/* =========================================================
   SIGN AI - REAL ML TRANSLATOR
   Camera -> 8 Frames -> Flask -> SentenceModel -> T5
========================================================= */

const ML_API_URL =
    "http://127.0.0.1:5000/api/predict";

const REQUIRED_FRAMES = 8;
const FRAME_INTERVAL = 120;

let latestLandmarks = null;
let frameBuffer = [];
let captureTimer = null;
let isPredicting = false;

let lastPrediction = "";
let lastConfidence = null;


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
   CHECK REAL CAMERA STATUS
========================================================= */

function isCameraActuallyRunning() {

    if (!mlVideo) {
        return false;
    }

    const stream =
        mlVideo.srcObject;

    if (!stream) {
        return false;
    }

    const videoTracks =
        stream.getVideoTracks();

    if (!videoTracks.length) {
        return false;
    }

    return videoTracks.some(
        track =>
            track.readyState === "live" &&
            track.enabled !== false
    );
}


/* =========================================================
   STATUS
========================================================= */

function setPredictionHint(message) {

    if (predictionHint) {
        predictionHint.textContent =
            message;
    }

}


/* =========================================================
   RECEIVE HAND LANDMARKS
========================================================= */

window.processHandLandmarks =
    function (landmarks) {

        if (!isCameraActuallyRunning()) {

            latestLandmarks = null;

            return;
        }


        latestLandmarks =
            landmarks;


        if (
            Array.isArray(landmarks) &&
            landmarks.length === 21
        ) {

            if (!isPredicting) {

                setPredictionHint(
                    "Hand detected — collecting sign frames..."
                );

            }

        }

    };


/* =========================================================
   CAPTURE FRAME
========================================================= */

function captureCurrentFrame() {

    if (!isCameraActuallyRunning()) {

        console.log(
            "Camera is OFF — frame capture stopped."
        );

        return null;
    }


    if (
        mlVideo.videoWidth <= 0 ||
        mlVideo.videoHeight <= 0
    ) {

        return null;
    }


    const canvas =
        document.createElement("canvas");

    canvas.width =
        mlVideo.videoWidth;

    canvas.height =
        mlVideo.videoHeight;


    const context =
        canvas.getContext("2d");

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
   START COLLECTION
========================================================= */

function startFrameCollection() {

    if (!isCameraActuallyRunning()) {

        console.log(
            "Camera OFF — ML collection not started."
        );

        setPredictionHint(
            "Camera is off."
        );

        return;
    }


    if (captureTimer || isPredicting) {
        return;
    }


    frameBuffer = [];


    console.log(
        "Starting 8-frame collection..."
    );


    setPredictionHint(
        "Show a sign — collecting 8 frames..."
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

    /* IMPORTANT: camera check */
    if (!isCameraActuallyRunning()) {

        stopFrameCollection();

        frameBuffer = [];

        latestLandmarks = null;

        console.log(
            "Camera OFF — stopped frame collection."
        );

        setPredictionHint(
            "Camera is off."
        );

        return;
    }


    if (isPredicting) {
        return;
    }


    /*
     * Do not send random frames.
     * A hand must actually be detected.
     */

    if (
        !Array.isArray(latestLandmarks) ||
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


    console.log(
        `Captured frame: ${frameBuffer.length}/${REQUIRED_FRAMES}`
    );


    setPredictionHint(
        `Collecting sign frames... ${frameBuffer.length}/${REQUIRED_FRAMES}`
    );


    if (
        frameBuffer.length >=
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
   STOP COLLECTION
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
   PREDICT
========================================================= */

async function predictFrames(frames) {

    /*
     * Camera may have been switched off
     * while the request was being prepared.
     */

    if (!isCameraActuallyRunning()) {

        console.log(
            "Camera OFF — prediction cancelled."
        );

        return;
    }


    if (isPredicting) {
        return;
    }


    if (
        !Array.isArray(frames) ||
        frames.length !== REQUIRED_FRAMES
    ) {

        console.error(
            "Invalid frame count:",
            frames.length
        );

        return;
    }


    isPredicting = true;


    setPredictionHint(
        "AI is processing the sign..."
    );


    console.log(
        "Sending 8 frames to ML backend..."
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

                    body: JSON.stringify({
                        frames: frames
                    })

                }
            );


        const data =
            await response.json();


        console.log(
            "ML Backend Response:",
            data
        );


        if (!response.ok) {

            throw new Error(
                data.message ||
                `HTTP Error ${response.status}`
            );

        }


        if (!data.success) {

            throw new Error(
                data.message ||
                "Prediction failed."
            );

        }


        const prediction =
            String(
                data.prediction ||
                ""
            ).trim();


        if (!prediction) {

            setPredictionHint(
                "No prediction generated."
            );

            return;
        }


        /*
         * If camera was switched off
         * during model processing,
         * don't update UI with stale result.
         */

        if (!isCameraActuallyRunning()) {

            console.log(
                "Camera OFF — ignoring stale prediction."
            );

            return;
        }


        updatePrediction(
            prediction,
            data.confidence
        );


        console.log(
            "FINAL PREDICTION:",
            prediction
        );


        setPredictionHint(
            "Prediction complete — show next sign."
        );


    } catch (error) {

        console.error(
            "ML Prediction Error:",
            error
        );


        /*
         * Don't show an error if camera
         * was intentionally switched off.
         */

        if (isCameraActuallyRunning()) {

            setPredictionHint(
                "ML prediction failed: " +
                error.message
            );

        }

    } finally {

        isPredicting = false;


        /*
         * VERY IMPORTANT:
         * Only restart collection if
         * camera is ACTUALLY LIVE.
         */

        if (isCameraActuallyRunning()) {

            setTimeout(
                function () {

                    if (
                        isCameraActuallyRunning() &&
                        !isPredicting
                    ) {

                        startFrameCollection();

                    }

                },
                500
            );

        }

    }

}


/* =========================================================
   UPDATE UI
========================================================= */

function updatePrediction(
    sign,
    confidence
) {

    lastPrediction =
        sign;

    lastConfidence =
        confidence;


    if (predictionElement) {

        predictionElement.textContent =
            sign;

    }


    if (
        confidence === null ||
        confidence === undefined
    ) {

        if (confidenceValue) {

            confidenceValue.textContent =
                "—";

        }


        if (confidenceProgress) {

            confidenceProgress.style.width =
                "0%";

        }

    } else {

        const numericConfidence =
            Number(confidence);


        if (!Number.isNaN(numericConfidence)) {

            const percent =
                Math.round(
                    numericConfidence * 100
                );


            if (confidenceValue) {

                confidenceValue.textContent =
                    `${percent}%`;

            }


            if (confidenceProgress) {

                confidenceProgress.style.width =
                    `${percent}%`;

            }

        }

    }


    if (textOutput) {

        textOutput.textContent =
            sign;

    }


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
   LANGUAGE
========================================================= */

if (signLanguage) {

    signLanguage.addEventListener(
        "change",
        function () {

            const language =
                this.value;


            console.log(
                "Selected language:",
                language
            );


            setPredictionHint(
                `${language} selected — show a sign to the camera`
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

            console.log(
                "Translation mode:",
                this.value
            );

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


    console.log(
        "SIGN AI ML capture initializing..."
    );


    /*
     * Wait for REAL camera stream,
     * not just video dimensions.
     */

    const waitForCamera =
        setInterval(
            function () {

                if (
                    isCameraActuallyRunning() &&
                    mlVideo.videoWidth > 0 &&
                    mlVideo.videoHeight > 0
                ) {

                    clearInterval(
                        waitForCamera
                    );


                    console.log(
                        "SIGN AI ML capture ready."
                    );


                    setPredictionHint(
                        "Camera ready — show a sign."
                    );


                    startFrameCollection();

                }

            },
            500
        );

}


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


window.addEventListener(
    "load",
    function () {

        console.log(
            "Sign AI Translator loaded."
        );


        initializeMLCapture();

    }
);