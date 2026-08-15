/* =========================================================
   SIGN AI - CAMERA + MEDIAPIPE HAND DETECTION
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
   CAMERA STATE
========================================================= */

let camera = null;
let hands = null;
let cameraStream = null;
let cameraRunning = false;


/* =========================================================
   CAMERA STATUS
========================================================= */

function isCameraRunning() {
    return cameraRunning;
}


/* Make available to translator.js */

window.isSignAICameraRunning =
    function () {

        if (!cameraRunning) {
            return false;
        }

        if (!cameraStream) {
            return false;
        }

        const tracks =
            cameraStream.getVideoTracks();

        if (!tracks.length) {
            return false;
        }

        return tracks.some(
            track =>
                track.readyState === "live" &&
                track.enabled
        );
    };


/* =========================================================
   MEDIAPIPE RESULTS
========================================================= */

function onResults(results) {

    if (!canvasElement || !canvasCtx) {
        return;
    }

    if (!cameraRunning) {
        return;
    }


    canvasElement.width =
        videoElement.videoWidth;

    canvasElement.height =
        videoElement.videoHeight;


    canvasCtx.save();

    canvasCtx.clearRect(
        0,
        0,
        canvasElement.width,
        canvasElement.height
    );


    const detectedHands =
        results.multiHandLandmarks || [];


    /* =====================================================
       HAND COUNT
    ===================================================== */

    if (handCount) {

        handCount.innerText =
            `Hands: ${detectedHands.length}`;

    }


    /* =====================================================
       DETECTION BADGE
    ===================================================== */

    if (detectionBadge) {

        if (detectedHands.length > 0) {

            detectionBadge.classList.remove(
                "hidden"
            );

        } else {

            detectionBadge.classList.add(
                "hidden"
            );

        }

    }


    /* =====================================================
       DRAW HANDS
    ===================================================== */

    detectedHands.forEach(
        function (landmarks) {

            drawConnectors(
                canvasCtx,
                landmarks,
                HAND_CONNECTIONS,
                {
                    color: "#20bfff",
                    lineWidth: 4
                }
            );


            drawLandmarks(
                canvasCtx,
                landmarks,
                {
                    color: "#20bfff",
                    lineWidth: 2,
                    radius: 4
                }
            );


            /* =============================================
               SEND LANDMARKS TO TRANSLATOR
            ============================================= */

            if (
                typeof window.processHandLandmarks ===
                "function"
            ) {

                window.processHandLandmarks(
                    landmarks
                );

            }

        }
    );


    canvasCtx.restore();
}


/* =========================================================
   INITIALIZE MEDIAPIPE
========================================================= */

function initializeHands() {

    if (hands) {
        return;
    }


    hands =
        new Hands({

            locateFile:
                function (file) {

                    return (
                        `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
                    );

                }

        });


    hands.setOptions({

        maxNumHands: 2,

        modelComplexity: 1,

        minDetectionConfidence: 0.6,

        minTrackingConfidence: 0.6

    });


    hands.onResults(
        onResults
    );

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
        window.isSignAICameraRunning &&
        window.isSignAICameraRunning()
    ) {

        console.log(
            "Camera is already running."
        );

        return;

    }


    try {

        if (!hands) {

            initializeHands();

        }


        /* =============================================
           GET REAL CAMERA STREAM
        ============================================= */

        cameraStream =
            await navigator.mediaDevices.getUserMedia({

                video: {

                    width: 1280,

                    height: 720,

                    facingMode: "user"

                },

                audio: false

            });


        videoElement.srcObject =
            cameraStream;


        await videoElement.play();


        cameraRunning =
            true;


        /* =============================================
           MEDIAPIPE CAMERA LOOP
        ============================================= */

        camera =
            new Camera(

                videoElement,

                {

                    onFrame:
                        async function () {

                            if (!cameraRunning) {
                                return;
                            }


                            await hands.send({

                                image:
                                    videoElement

                            });

                        },

                    width: 1280,

                    height: 720

                }

            );


        /*
         * We already have the stream.
         * Camera utility is used only for
         * MediaPipe frame processing.
         */

        await camera.start();


        /* =============================================
           UI
        ============================================= */

        if (cameraStatus) {

            cameraStatus.innerText =
                "Camera Active";

            cameraStatus.style.color =
                "#20bfff";

        }


        if (cameraPlaceholder) {

            cameraPlaceholder.style.display =
                "none";

        }


        if (startCameraBtn) {

            startCameraBtn.innerHTML =
                "🔴 Stop Camera";

            startCameraBtn.disabled =
                false;

        }


        console.log(
            "SIGN AI CAMERA STARTED."
        );

    } catch (error) {

        console.error(
            "Camera Error:",
            error
        );


        cameraRunning =
            false;


        if (cameraStream) {

            cameraStream
                .getTracks()
                .forEach(
                    track => track.stop()
                );

            cameraStream =
                null;

        }


        if (cameraStatus) {

            cameraStatus.innerText =
                "Camera Error";

            cameraStatus.style.color =
                "#ff6262";

        }


        alert(
            "Camera access nahi mil pa raha. Browser me camera permission Allow karo."
        );

    }

}


/* =========================================================
   STOP CAMERA
========================================================= */

function stopCamera() {

    console.log(
        "Stopping SIGN AI camera..."
    );


    /* =============================================
       STOP FRAME LOOP
    ============================================= */

    cameraRunning =
        false;


    /* =============================================
       STOP CAMERA UTILITY
    ============================================= */

    if (camera) {

        try {

            camera.stop();

        } catch (error) {

            console.warn(
                "Camera utility stop warning:",
                error
            );

        }

        camera =
            null;

    }


    /* =============================================
       STOP REAL MEDIA STREAM
    ============================================= */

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


    /* =============================================
       CLEAR VIDEO
    ============================================= */

    if (videoElement) {

        videoElement.pause();

        videoElement.srcObject =
            null;

    }


    /* =============================================
       CLEAR CANVAS
    ============================================= */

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


    /* =============================================
       CLEAR DETECTION
    ============================================= */

    if (handCount) {

        handCount.innerText =
            "Hands: 0";

    }


    if (detectionBadge) {

        detectionBadge.classList.add(
            "hidden"
        );

    }


    /* =============================================
       UI
    ============================================= */

    if (cameraStatus) {

        cameraStatus.innerText =
            "Camera Off";

        cameraStatus.style.color =
            "#ff6262";

    }


    if (cameraPlaceholder) {

        cameraPlaceholder.style.display =
            "flex";

    }


    if (startCameraBtn) {

        startCameraBtn.innerHTML =
            "🟢 Start Camera";

        startCameraBtn.disabled =
            false;

    }


    /* Tell translator to stop */
    if (
        typeof window.onSignAICameraStopped ===
        "function"
    ) {

        window.onSignAICameraStopped();

    }


    console.log(
        "SIGN AI CAMERA STOPPED."
    );

}


/* =========================================================
   START / STOP BUTTON
========================================================= */

if (startCameraBtn) {

    startCameraBtn.addEventListener(
        "click",
        function () {

            if (cameraRunning) {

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