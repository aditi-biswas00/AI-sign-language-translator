/* =========================================================
   SIGN AI - PERFORMANCE OPTIMIZED CAMERA CONTROLLER
   ---------------------------------------------------------
   ✓ Left Hand
   ✓ Right Hand
   ✓ Face
   ✓ Upper Body / Pose
   ✓ ML hand landmark bridge
   ✓ Mirrored landmark overlay
   ✓ Lightweight MediaPipe processing
   ✓ Smooth camera preview
   ========================================================= */


/* =========================================================
   DOM ELEMENTS
========================================================= */

const videoElement =
    document.getElementById("inputVideo");

const canvasElement =
    document.getElementById("outputCanvas");

const canvasCtx =
    canvasElement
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


/*
 * IMPORTANT:
 * Camera preview can run at 30/60 FPS.
 *
 * MediaPipe does NOT need to process every frame.
 *
 * 100ms = approximately 10 AI detection frames/second.
 *
 * This dramatically reduces CPU usage while keeping
 * hand recognition responsive.
 */
const PROCESS_INTERVAL = 100;


/*
 * Prevent repeated canvas resize.
 *
 * Resizing canvas every MediaPipe result is expensive.
 */
let currentCanvasWidth = 0;
let currentCanvasHeight = 0;


/* =========================================================
   GLOBAL CAMERA STATUS
========================================================= */

window.isSignAICameraRunning = function () {

    if (!cameraRunning) {
        return false;
    }


    if (!cameraStream) {
        return false;
    }


    const tracks =
        cameraStream.getVideoTracks();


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

};


/* =========================================================
   INITIALIZE MEDIAPIPE HOLISTIC
========================================================= */

function initializeHolistic() {

    if (holistic) {
        return true;
    }


    if (
        typeof Holistic === "undefined"
    ) {

        console.error(
            "MediaPipe Holistic library not loaded."
        );


        alert(
            "MediaPipe Holistic load nahi hua. Internet connection check karo."
        );


        return false;

    }


    holistic =
        new Holistic({

            locateFile: function (file) {

                return (
                    "https://cdn.jsdelivr.net/npm/@mediapipe/holistic/" +
                    file
                );

            }

        });


    /*
     * PERFORMANCE SETTINGS
     *
     * modelComplexity: 0
     * ------------------
     * Fastest Holistic model.
     *
     * refineFaceLandmarks: false
     * ------------------
     * We are not drawing face landmarks.
     * So don't spend CPU on refined face mesh.
     */

    holistic.setOptions({

        modelComplexity: 0,

        smoothLandmarks: true,

        enableSegmentation: false,

        smoothSegmentation: false,

        refineFaceLandmarks: false,

        minDetectionConfidence: 0.55,

        minTrackingConfidence: 0.55

    });


    holistic.onResults(
        onHolisticResults
    );


    console.log(
        "✓ Lightweight MediaPipe Holistic initialized"
    );


    return true;

}


/* =========================================================
   SET CANVAS SIZE
========================================================= */

function updateCanvasSize() {

    if (
        !canvasElement ||
        !videoElement
    ) {

        return;

    }


    const width =
        videoElement.videoWidth;

    const height =
        videoElement.videoHeight;


    if (
        width <= 0 ||
        height <= 0
    ) {

        return;

    }


    /*
     * Don't resize canvas repeatedly.
     */

    if (
        currentCanvasWidth === width &&
        currentCanvasHeight === height
    ) {

        return;

    }


    canvasElement.width =
        width;

    canvasElement.height =
        height;


    currentCanvasWidth =
        width;

    currentCanvasHeight =
        height;


    /*
     * Camera preview is mirrored.
     *
     * Mirror the landmark canvas as well.
     */

    canvasElement.style.transform =
        "scaleX(-1)";

    canvasElement.style.transformOrigin =
        "center center";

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
       DETECTION DATA
    ===================================================== */

    const leftHand =
        results.leftHandLandmarks || [];

    const rightHand =
        results.rightHandLandmarks || [];

    const face =
        results.faceLandmarks || [];

    const pose =
        results.poseLandmarks || [];


    /* =====================================================
       DETECTION FLAGS
    ===================================================== */

    const leftHandDetected =
        leftHand.length === 21;

    const rightHandDetected =
        rightHand.length === 21;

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
       COMPLETE HOLISTIC DATA BRIDGE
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
       HAND → ML BRIDGE
       
       Right hand has priority.
       Left hand is fallback.
    ===================================================== */

    if (
        typeof window.processHandLandmarks ===
        "function"
    ) {

        let mlHand = null;


        if (rightHandDetected) {

            mlHand =
                rightHand;

        } else if (leftHandDetected) {

            mlHand =
                leftHand;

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
       
       IMPORTANT:
       Only hands are drawn.
       Face/body are NOT drawn.
       
       Thin lines = better readability
       No artificial glow.
    ===================================================== */

    if (
        typeof drawConnectors ===
        "function" &&
        typeof HAND_CONNECTIONS !==
        "undefined"
    ) {


        if (leftHandDetected) {

            drawConnectors(
                canvasCtx,
                leftHand,
                HAND_CONNECTIONS,
                {
                    color: "#67e8f9",
                    lineWidth: 1.5
                }
            );

        }


        if (rightHandDetected) {

            drawConnectors(
                canvasCtx,
                rightHand,
                HAND_CONNECTIONS,
                {
                    color: "#a78bfa",
                    lineWidth: 1.5
                }
            );

        }

    }


    /* =====================================================
       HAND COUNT UI
    ===================================================== */

    if (handCount) {

        handCount.innerText =
            `Hands: ${totalHands}`;

    }


    /* =====================================================
       AI VISION STATUS
    ===================================================== */

    if (detectionBadge) {

        detectionBadge.classList.remove(
            "hidden"
        );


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

}


/* =========================================================
   CAMERA FRAME LOOP
   ---------------------------------------------------------
   THIS IS THE MAIN PERFORMANCE FIX.
   
   requestAnimationFrame continues smoothly,
   BUT MediaPipe only runs every PROCESS_INTERVAL ms.
========================================================= */

async function processCameraFrame() {

    if (!cameraRunning) {
        return;
    }


    if (
        !videoElement ||
        !holistic
    ) {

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


    /*
     * Don't send another frame while MediaPipe
     * is still processing the previous one.
     */

    if (
        !processingFrame &&
        (
            now -
            lastProcessedTime
        ) >= PROCESS_INTERVAL
    ) {

        processingFrame =
            true;

        lastProcessedTime =
            now;


        try {

            await holistic.send({

                image:
                    videoElement

            });

        } catch (error) {

            console.error(
                "Holistic frame error:",
                error
            );

        } finally {

            processingFrame =
                false;

        }

    }


    /*
     * Keep browser loop alive.
     */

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


    if (
        window.isSignAICameraRunning()
    ) {

        console.log(
            "Camera already running."
        );

        return;

    }


    try {

        /* =================================================
           INITIALIZE HOLISTIC
        ================================================= */

        if (
            !initializeHolistic()
        ) {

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
           CAMERA STREAM
           
           1280x720 can be expensive.
           
           960x540 gives enough quality for hand detection
           while reducing processing load.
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
           CONNECT VIDEO
        ================================================= */

        videoElement.srcObject =
            cameraStream;

        videoElement.muted =
            true;

        videoElement.playsInline =
            true;


        await videoElement.play();


        /* =================================================
           CAMERA STATE
        ================================================= */

        cameraRunning =
            true;

        processingFrame =
            false;

        lastProcessedTime =
            0;


        currentCanvasWidth =
            0;

        currentCanvasHeight =
            0;


        /* =================================================
           UI
        ================================================= */

        if (cameraStatus) {

            cameraStatus.innerText =
                "Camera Active";

            cameraStatus.style.color =
                "#22d3ee";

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
           CANVAS INITIALIZATION
        ================================================= */

        updateCanvasSize();


        /* =================================================
           START FRAME LOOP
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
            "======================================"
        );

        console.log(
            "SIGN AI LIGHTWEIGHT CAMERA STARTED"
        );

        console.log(
            "✓ Camera: 960x540 target"
        );

        console.log(
            "✓ MediaPipe complexity: 0"
        );

        console.log(
            "✓ Detection: ~10 FPS"
        );

        console.log(
            "✓ Hand detection"
        );

        console.log(
            "✓ Face detection"
        );

        console.log(
            "✓ Body detection"
        );

        console.log(
            "✓ ML hand bridge"
        );

        console.log(
            "======================================"

        );

    } catch (error) {

        console.error(
            "Camera Error:",
            error
        );


        cameraRunning =
            false;

        processingFrame =
            false;


        /* =================================================
           CLEAN STREAM
        ================================================= */

        if (cameraStream) {

            cameraStream
                .getTracks()
                .forEach(
                    function (track) {

                        track.stop();

                    }
                );

            cameraStream =
                null;

        }


        if (videoElement) {

            videoElement.srcObject =
                null;

        }


        /* =================================================
           ERROR UI
        ================================================= */

        if (cameraStatus) {

            cameraStatus.innerText =
                "Camera Error";

            cameraStatus.style.color =
                "#fb7185";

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


    /* =====================================================
       STATE
    ===================================================== */

    cameraRunning =
        false;

    processingFrame =
        false;

    lastProcessedTime =
        0;


    /* =====================================================
       STOP FRAME LOOP
    ===================================================== */

    if (animationFrameId) {

        cancelAnimationFrame(
            animationFrameId
        );

        animationFrameId =
            null;

    }


    /* =====================================================
       STOP MEDIA STREAM
    ===================================================== */

    if (cameraStream) {

        cameraStream
            .getTracks()
            .forEach(
                function (track) {

                    track.stop();

                }
            );

        cameraStream =
            null;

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


        videoElement.srcObject =
            null;

    }


    /* =====================================================
       CLEAR CANVAS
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


    /* =====================================================
       RESET CANVAS STATE
    ===================================================== */

    currentCanvasWidth =
        0;

    currentCanvasHeight =
        0;


    /* =====================================================
       RESET UI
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

        cameraStatus.style.color =
            "";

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
       NOTIFY TRANSLATOR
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
    "✓ SIGN AI optimized camera.js loaded"
);