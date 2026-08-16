/* =========================================================
   SIGN AI - CAMERA CONTROLLER
   ---------------------------------------------------------
   ✓ Normal selfie camera preview
   ✓ Correct Left / Right hand labels
   ✓ No neon detection glow
   ✓ Simple readable AI Vision status
   ✓ Lightweight MediaPipe processing
   ✓ ML hand landmark bridge
   ✓ Smooth camera preview
========================================================= */


/* =========================================================
   DOM ELEMENTS
========================================================= */

const videoElement = document.getElementById("inputVideo");
const canvasElement = document.getElementById("outputCanvas");

const canvasCtx = canvasElement
    ? canvasElement.getContext("2d")
    : null;

const startCameraBtn =
    document.getElementById("startCameraBtn");

const cameraStatus =
    document.getElementById("cameraStatus");

const cameraPlaceholder =
    document.getElementById("cameraPlaceholder");

const detectionBadge =
    document.getElementById("detectionBadge");

const handCount =
    document.getElementById("handCount");


/* =========================================================
   STATE
========================================================= */

let holistic = null;
let cameraStream = null;

let cameraRunning = false;
let animationFrameId = null;
let processingFrame = false;

let lastProcessedTime = 0;

const PROCESS_INTERVAL = 100;

let currentCanvasWidth = 0;
let currentCanvasHeight = 0;


/* =========================================================
   CAMERA PREVIEW
   ---------------------------------------------------------
   Keep video and overlay in the SAME mirrored direction.
========================================================= */

function applyCameraMirror() {

    if (videoElement) {

        videoElement.style.transform =
            "scaleX(-1)";

        videoElement.style.transformOrigin =
            "center center";

    }

    if (canvasElement) {

        canvasElement.style.transform =
            "scaleX(-1)";

        canvasElement.style.transformOrigin =
            "center center";

    }
}


/* =========================================================
   CAMERA STATUS
========================================================= */

window.isSignAICameraRunning = function () {

    if (!cameraRunning || !cameraStream) {
        return false;
    }

    const tracks =
        cameraStream.getVideoTracks();

    if (!tracks || tracks.length === 0) {
        return false;
    }

    return tracks.some(track =>
        track.readyState === "live" &&
        track.enabled !== false
    );
};


/* =========================================================
   MEDIAPIPE INITIALIZATION
========================================================= */

function initializeHolistic() {

    if (holistic) {
        return true;
    }

    if (typeof Holistic === "undefined") {

        console.error(
            "MediaPipe Holistic library not loaded."
        );

        alert(
            "MediaPipe Holistic load nahi hua. Internet connection check karo."
        );

        return false;
    }

    holistic = new Holistic({

        locateFile: function (file) {

            return (
                "https://cdn.jsdelivr.net/npm/@mediapipe/holistic/" +
                file
            );

        }

    });


    holistic.setOptions({

        modelComplexity: 0,

        smoothLandmarks: true,

        enableSegmentation: false,

        smoothSegmentation: false,

        refineFaceLandmarks: false,

        minDetectionConfidence: 0.55,

        minTrackingConfidence: 0.55

    });


    holistic.onResults(onHolisticResults);

    console.log(
        "✓ Lightweight MediaPipe Holistic initialized"
    );

    return true;
}


/* =========================================================
   CANVAS SIZE
========================================================= */

function updateCanvasSize() {

    if (!canvasElement || !videoElement) {
        return;
    }

    const width =
        videoElement.videoWidth;

    const height =
        videoElement.videoHeight;

    if (width <= 0 || height <= 0) {
        return;
    }

    if (
        currentCanvasWidth === width &&
        currentCanvasHeight === height
    ) {
        return;
    }

    canvasElement.width = width;
    canvasElement.height = height;

    currentCanvasWidth = width;
    currentCanvasHeight = height;

    applyCameraMirror();
}


/* =========================================================
   SIMPLE DETECTION STATUS
   ---------------------------------------------------------
   IMPORTANT:
   No neon glow.
   No large green background.
   Only readable text + check mark.
========================================================= */

function updateDetectionStatus(
    faceDetected,
    bodyDetected,
    leftHandDetected,
    rightHandDetected
) {

    if (!detectionBadge) {
        return;
    }

    detectionBadge.classList.remove("hidden");

    detectionBadge.innerHTML = `

        <div class="ai-detection-status">

            <div class="ai-status-title">
                AI VISION
            </div>

            <div class="ai-status-items">

                <span class="${faceDetected ? "detected" : ""}">
                    ${faceDetected ? "✓" : "○"} Face
                </span>

                <span class="${bodyDetected ? "detected" : ""}">
                    ${bodyDetected ? "✓" : "○"} Body
                </span>

                <span class="${leftHandDetected ? "detected" : ""}">
                    ${leftHandDetected ? "✓" : "○"} Left Hand
                </span>

                <span class="${rightHandDetected ? "detected" : ""}">
                    ${rightHandDetected ? "✓" : "○"} Right Hand
                </span>

            </div>

        </div>

    `;
}


/* =========================================================
   HOLISTIC RESULTS
========================================================= */

function onHolisticResults(results) {

    if (!cameraRunning) {
        return;
    }

    if (
        !canvasElement ||
        !canvasCtx ||
        !videoElement
    ) {
        return;
    }

    if (
        videoElement.videoWidth <= 0 ||
        videoElement.videoHeight <= 0
    ) {
        return;
    }


    /* =====================================================
       CANVAS
    ===================================================== */

    updateCanvasSize();

    canvasCtx.clearRect(
        0,
        0,
        canvasElement.width,
        canvasElement.height
    );


    /* =====================================================
       IMPORTANT HAND MAPPING
       
       Webcam image is mirrored for the user.
       
       MediaPipe's raw webcam result can therefore appear
       opposite to the user's actual hand.
       
       Swap the semantic labels here so:
       
       User's LEFT  -> Left Hand
       User's RIGHT -> Right Hand
    ===================================================== */

    const personLeftHand =
        results.rightHandLandmarks || [];

    const personRightHand =
        results.leftHandLandmarks || [];


    const face =
        results.faceLandmarks || [];

    const pose =
        results.poseLandmarks || [];


    /* =====================================================
       DETECTION FLAGS
    ===================================================== */

    const leftHandDetected =
        personLeftHand.length === 21;

    const rightHandDetected =
        personRightHand.length === 21;

    const faceDetected =
        face.length > 0;

    const bodyDetected =
        pose.length > 0;


    /* =====================================================
       HAND COUNT
    ===================================================== */

    const totalHands =
        (leftHandDetected ? 1 : 0) +
        (rightHandDetected ? 1 : 0);


    /* =====================================================
       FULL HOLISTIC BRIDGE
    ===================================================== */

    if (
        typeof window.processHolisticResults ===
        "function"
    ) {

        try {

            window.processHolisticResults(
                results
            );

        } catch (error) {

            console.error(
                "processHolisticResults error:",
                error
            );

        }

    }


    /* =====================================================
       ML HAND BRIDGE
       
       Right hand gets priority.
       Left hand is fallback.
    ===================================================== */

    if (
        typeof window.processHandLandmarks ===
        "function"
    ) {

        let mlHand = null;


        if (rightHandDetected) {

            mlHand =
                personRightHand;

        } else if (leftHandDetected) {

            mlHand =
                personLeftHand;

        }


        if (
            mlHand &&
            mlHand.length === 21
        ) {

            try {

                window.processHandLandmarks(
                    mlHand
                );

            } catch (error) {

                console.error(
                    "processHandLandmarks error:",
                    error
                );

            }

        }

    }


    /* =====================================================
       DRAW HAND LANDMARKS
       
       Thin cyan/purple lines.
       NO neon green.
       NO glow.
    ===================================================== */

    if (
        typeof drawConnectors === "function" &&
        typeof HAND_CONNECTIONS !== "undefined"
    ) {


        /* ---------------- LEFT HAND ---------------- */

        if (leftHandDetected) {

            drawConnectors(
                canvasCtx,
                personLeftHand,
                HAND_CONNECTIONS,
                {
                    color: "#67e8f9",
                    lineWidth: 1.5
                }
            );

        }


        /* ---------------- RIGHT HAND ---------------- */

        if (rightHandDetected) {

            drawConnectors(
                canvasCtx,
                personRightHand,
                HAND_CONNECTIONS,
                {
                    color: "#a78bfa",
                    lineWidth: 1.5
                }
            );

        }

    }


    /* =====================================================
       HAND COUNT
    ===================================================== */

    if (handCount) {

        handCount.innerText =
            `Hands: ${totalHands}`;

    }


    /* =====================================================
       SIMPLE AI VISION UI
    ===================================================== */

    updateDetectionStatus(
        faceDetected,
        bodyDetected,
        leftHandDetected,
        rightHandDetected
    );

}


/* =========================================================
   CAMERA FRAME LOOP
========================================================= */

async function processCameraFrame() {

    if (!cameraRunning) {
        return;
    }

    if (!videoElement || !holistic) {
        return;
    }

    if (
        videoElement.readyState <
        HTMLMediaElement.HAVE_CURRENT_DATA
    ) {

        animationFrameId =
            requestAnimationFrame(
                processCameraFrame
            );

        return;
    }


    const now =
        performance.now();


    if (
        !processingFrame &&
        (
            now -
            lastProcessedTime
        ) >= PROCESS_INTERVAL
    ) {

        processingFrame = true;

        lastProcessedTime = now;


        try {

            await holistic.send({
                image: videoElement
            });

        } catch (error) {

            console.error(
                "Holistic frame error:",
                error
            );

        } finally {

            processingFrame = false;

        }

    }


    if (cameraRunning) {

        animationFrameId =
            requestAnimationFrame(
                processCameraFrame
            );

    }

}


/* =========================================================
   START CAMERA
========================================================= */

async function startCamera() {

    if (!videoElement) {

        console.error(
            "inputVideo element not found."
        );

        return;
    }


    if (window.isSignAICameraRunning()) {

        console.log(
            "Camera already running."
        );

        return;
    }


    try {

        /* =================================================
           MEDIAPIPE
        ================================================= */

        if (!initializeHolistic()) {
            return;
        }


        /* =================================================
           CAMERA API
        ================================================= */

        if (
            !navigator.mediaDevices ||
            !navigator.mediaDevices.getUserMedia
        ) {

            throw new Error(
                "Browser camera API is not available."
            );

        }


        /* =================================================
           CAMERA
        ================================================= */

        cameraStream =
            await navigator.mediaDevices.getUserMedia({

                video: {

                    width: {
                        ideal: 960
                    },

                    height: {
                        ideal: 540
                    },

                    facingMode: "user"

                },

                audio: false

            });


        /* =================================================
           VIDEO
        ================================================= */

        videoElement.srcObject =
            cameraStream;

        videoElement.muted =
            true;

        videoElement.playsInline =
            true;


        /* =================================================
           SELFIE VIEW
        ================================================= */

        applyCameraMirror();


        await videoElement.play();


        /* =================================================
           STATE
        ================================================= */

        cameraRunning = true;

        processingFrame = false;

        lastProcessedTime = 0;

        currentCanvasWidth = 0;
        currentCanvasHeight = 0;


        /* =================================================
           UI
        ================================================= */

        if (cameraStatus) {

            cameraStatus.innerText =
                "Camera Active";

        }


        if (cameraPlaceholder) {

            cameraPlaceholder.style.display =
                "none";

        }


        if (startCameraBtn) {

            startCameraBtn.innerHTML =
                "🔴 Stop Camera";

        }


        if (handCount) {

            handCount.innerText =
                "Hands: 0";

        }


        /* =================================================
           CANVAS
        ================================================= */

        updateCanvasSize();


        /* =================================================
           FRAME LOOP
        ================================================= */

        if (animationFrameId) {

            cancelAnimationFrame(
                animationFrameId
            );

        }


        animationFrameId =
            requestAnimationFrame(
                processCameraFrame
            );


        console.log(
            "✓ SIGN AI CAMERA STARTED"
        );

    } catch (error) {

        console.error(
            "Camera Error:",
            error
        );


        cameraRunning = false;
        processingFrame = false;


        if (cameraStream) {

            cameraStream
                .getTracks()
                .forEach(track =>
                    track.stop()
                );

            cameraStream = null;

        }


        if (videoElement) {

            videoElement.srcObject =
                null;

        }


        if (cameraStatus) {

            cameraStatus.innerText =
                "Camera Error";

        }


        if (
            error.name ===
            "NotAllowedError"
        ) {

            alert(
                "Camera permission denied hai. Browser settings me camera Allow karo."
            );

        } else {

            alert(
                "Camera start nahi ho pa raha: " +
                error.message
            );

        }

    }

}


/* =========================================================
   STOP CAMERA
========================================================= */

function stopCamera() {

    console.log(
        "Stopping SIGN AI camera..."
    );


    cameraRunning = false;

    processingFrame = false;

    lastProcessedTime = 0;


    /* =====================================================
       STOP ANIMATION
    ===================================================== */

    if (animationFrameId) {

        cancelAnimationFrame(
            animationFrameId
        );

        animationFrameId = null;

    }


    /* =====================================================
       STOP STREAM
    ===================================================== */

    if (cameraStream) {

        cameraStream
            .getTracks()
            .forEach(track =>
                track.stop()
            );

        cameraStream = null;

    }


    /* =====================================================
       VIDEO
    ===================================================== */

    if (videoElement) {

        try {

            videoElement.pause();

        } catch (error) {

            console.debug(
                "Video pause error:",
                error
            );

        }

        videoElement.srcObject = null;

    }


    /* =====================================================
       CANVAS
    ===================================================== */

    if (
        canvasElement &&
        canvasCtx
    ) {

        canvasCtx.clearRect(
            0,
            0,
            canvasElement.width,
            canvasElement.height
        );

    }


    currentCanvasWidth = 0;
    currentCanvasHeight = 0;


    /* =====================================================
       UI RESET
    ===================================================== */

    if (handCount) {

        handCount.innerText =
            "Hands: 0";

    }


    if (detectionBadge) {

        detectionBadge.classList.add(
            "hidden"
        );

    }


    if (cameraStatus) {

        cameraStatus.innerText =
            "Camera Off";

    }


    if (cameraPlaceholder) {

        cameraPlaceholder.style.display =
            "flex";

    }


    if (startCameraBtn) {

        startCameraBtn.innerHTML =
            "🟢 Start Camera";

    }


    /* =====================================================
       CALLBACKS
    ===================================================== */

    if (
        typeof window.onSignAICameraStopped ===
        "function"
    ) {

        try {

            window.onSignAICameraStopped();

        } catch (error) {

            console.error(
                "Translator stop callback error:",
                error
            );

        }

    }


    if (
        typeof window.stopSignAIMLCapture ===
        "function"
    ) {

        try {

            window.stopSignAIMLCapture();

        } catch (error) {

            console.error(
                "ML cleanup error:",
                error
            );

        }

    }


    console.log(
        "✓ SIGN AI CAMERA STOPPED"
    );

}


/* =========================================================
   CAMERA BUTTON
========================================================= */

if (startCameraBtn) {

    startCameraBtn.addEventListener(
        "click",
        function () {

            if (
                window.isSignAICameraRunning()
            ) {

                stopCamera();

            } else {

                startCamera();

            }

        }
    );

}


/* =========================================================
   PAGE CLOSE
========================================================= */

window.addEventListener(
    "beforeunload",
    function () {

        stopCamera();

    }
);


/* =========================================================
   GLOBAL EXPORTS
========================================================= */

window.startSignAICamera =
    startCamera;

window.stopSignAICamera =
    stopCamera;


/* =========================================================
   READY
========================================================= */

console.log(
    "✓ SIGN AI camera.js loaded"
);