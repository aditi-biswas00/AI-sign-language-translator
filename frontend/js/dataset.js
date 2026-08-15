/* =========================================================
   SIGN AI - GESTURE LAB
   Camera + MediaPipe + Dataset API
   ========================================================= */


/* =========================
   DOM ELEMENTS
========================= */

const video =
    document.getElementById("datasetVideo");

const canvas =
    document.getElementById("datasetCanvas");

const ctx =
    canvas.getContext("2d");


const languageSelect =
    document.getElementById("datasetLanguage");

const categorySelect =
    document.getElementById("datasetCategory");

const gestureSelect =
    document.getElementById("gestureLabel");

const sampleTarget =
    document.getElementById("sampleTarget");


const startCameraBtn =
    document.getElementById("startDatasetBtn");

const captureBtn =
    document.getElementById("captureDatasetBtn");

const stopBtn =
    document.getElementById("stopCaptureBtn");


const datasetStatus =
    document.getElementById("datasetStatus");

const captureStatus =
    document.getElementById("captureStatus");

const placeholder =
    document.getElementById("datasetPlaceholder");

const handBadge =
    document.getElementById("datasetHandBadge");

const handCount =
    document.getElementById("datasetHandCount");


const selectedGesture =
    document.getElementById("selectedGesture");

const selectedLanguage =
    document.getElementById("selectedLanguage");


const capturedCount =
    document.getElementById("capturedCount");

const targetCount =
    document.getElementById("targetCount");

const progressBar =
    document.getElementById("captureProgressBar");


/* =========================
   CONFIG
========================= */

const API_URL =
    "http://127.0.0.1:5000";


/* =========================
   VARIABLES
========================= */

let hands = null;

let camera = null;

let cameraRunning = false;

let capturing = false;

let captureTimer = null;

let currentLandmarks = [];

let capturedSamples = 0;

let saveInProgress = false;


/* =========================
   GESTURE LISTS
========================= */

const alphabetGestures = [

    "A", "B", "C", "D", "E", "F",
    "G", "H", "I", "J", "K", "L",
    "M", "N", "O", "P", "Q", "R",
    "S", "T", "U", "V", "W", "X",
    "Y", "Z"

];


const numberGestures = [

    "0", "1", "2", "3", "4",
    "5", "6", "7", "8", "9"

];


const commonWords = [

    "HELLO",
    "THANK_YOU",
    "PLEASE",
    "YES",
    "NO",
    "HELP"

];


/* =========================
   UPDATE GESTURE LIST
========================= */

function updateGestureList() {

    const category =
        categorySelect.value;

    let gestures =
        alphabetGestures;


    if (category === "number") {

        gestures =
            numberGestures;

    }


    if (category === "word") {

        gestures =
            commonWords;

    }


    gestureSelect.innerHTML = "";


    gestures.forEach(
        function (gesture) {

            const option =
                document.createElement(
                    "option"
                );

            option.value =
                gesture;

            option.textContent =
                gesture;

            gestureSelect.appendChild(
                option
            );

        }
    );


    updateSelectedInfo();

}


/* =========================
   UPDATE INFO
========================= */

function updateSelectedInfo() {

    selectedGesture.textContent =
        gestureSelect.value;


    if (
        languageSelect.value === "ISL"
    ) {

        selectedLanguage.textContent =
            "Indian Sign Language";

    } else {

        selectedLanguage.textContent =
            "American Sign Language";

    }

}


/* =========================
   MEDIAPIPE INITIALIZATION
========================= */

function initializeHands() {

    hands = new Hands({

        locateFile: function (file) {

            return (
                "https://cdn.jsdelivr.net/npm/" +
                "@mediapipe/hands/" +
                file
            );

        }

    });


    hands.setOptions({

        maxNumHands: 1,

        modelComplexity: 1,

        minDetectionConfidence: 0.6,

        minTrackingConfidence: 0.6

    });


    hands.onResults(
        handleHandResults
    );

}


/* =========================
   HAND RESULTS
========================= */

function handleHandResults(results) {

    if (
        !video.videoWidth ||
        !video.videoHeight
    ) {

        return;

    }


    canvas.width =
        video.videoWidth;

    canvas.height =
        video.videoHeight;


    ctx.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
    );


    const detectedHands =
        results.multiHandLandmarks || [];


    handCount.textContent =
        `Hands: ${detectedHands.length}`;


    currentLandmarks = [];


    if (
        detectedHands.length > 0
    ) {

        const landmarks =
            detectedHands[0];


        currentLandmarks =
            landmarks.map(
                function (point) {

                    return {

                        x: Number(
                            point.x
                        ),

                        y: Number(
                            point.y
                        ),

                        z: Number(
                            point.z
                        )

                    };

                }
            );


        handBadge.classList.remove(
            "hidden"
        );


        /*
         * BLUE HAND LANDMARKS
         */

        drawConnectors(
            ctx,
            landmarks,
            HAND_CONNECTIONS,
            {
                color: "#20bfff",
                lineWidth: 4
            }
        );


        drawLandmarks(
            ctx,
            landmarks,
            {
                color: "#20bfff",
                lineWidth: 2,
                radius: 4
            }
        );


    } else {

        handBadge.classList.add(
            "hidden"
        );

    }

}


/* =========================
   START CAMERA
========================= */

async function startCamera() {

    if (cameraRunning) {

        return;

    }


    try {

        initializeHands();


        camera =
            new Camera(
                video,
                {

                    width: 1280,

                    height: 720,

                    onFrame:
                        async function () {

                            if (hands) {

                                await hands.send({
                                    image: video
                                });

                            }

                        }

                }
            );


        await camera.start();


        cameraRunning = true;


        placeholder.style.display =
            "none";


        datasetStatus.textContent =
            "Camera Active";


        startCameraBtn.textContent =
            "🟢 Camera Running";


        startCameraBtn.disabled =
            true;


        captureBtn.disabled =
            false;


    } catch (error) {

        console.error(
            "Camera Error:",
            error
        );


        alert(
            "Camera start nahi ho paya. " +
            "Browser camera permission check karo."
        );

    }

}


/* =========================
   START AUTO CAPTURE
========================= */

function startAutoCapture() {

    if (!cameraRunning) {

        alert(
            "Pehle Start Camera karo."
        );

        return;

    }


    if (
        currentLandmarks.length !== 21
    ) {

        alert(
            "Hand camera ke saamne clearly rakho."
        );

        return;

    }


    capturedSamples = 0;

    capturing = true;

    saveInProgress = false;


    const target =
        parseInt(
            sampleTarget.value
        );


    capturedCount.textContent =
        "0";


    targetCount.textContent =
        target;


    progressBar.style.width =
        "0%";


    captureBtn.disabled =
        true;

    stopBtn.disabled =
        false;


    captureStatus.textContent =
        "Capturing...";


    /*
     * Capture every 500 ms
     */

    captureTimer =
        setInterval(
            captureOneSample,
            500
        );

}


/* =========================
   CAPTURE ONE SAMPLE
========================= */

async function captureOneSample() {

    if (!capturing) {

        return;

    }


    if (
        saveInProgress
    ) {

        return;

    }


    if (
        currentLandmarks.length !== 21
    ) {

        return;

    }


    const target =
        parseInt(
            sampleTarget.value
        );


    const sample = {

        language:
            languageSelect.value,

        category:
            categorySelect.value,

        label:
            gestureSelect.value,

        landmarks:
            currentLandmarks.map(
                function (point) {

                    return {

                        x: point.x,

                        y: point.y,

                        z: point.z

                    };

                }
            )

    };


    saveInProgress = true;


    try {

        const response =
            await fetch(
                `${API_URL}/api/dataset/save`,
                {

                    method: "POST",

                    headers: {

                        "Content-Type":
                            "application/json"

                    },

                    body:
                        JSON.stringify(
                            sample
                        )

                }
            );


        const result =
            await response.json();


        if (!response.ok) {

            throw new Error(
                result.message ||
                "Dataset save failed"
            );

        }


        capturedSamples++;


        capturedCount.textContent =
            capturedSamples;


        const percentage =
            (
                capturedSamples /
                target
            ) * 100;


        progressBar.style.width =
            `${percentage}%`;


        captureStatus.textContent =
            `Saved ${capturedSamples}/${target}`;


        if (
            capturedSamples >= target
        ) {

            finishCapture();

        }


    } catch (error) {

        console.error(
            "Dataset API Error:",
            error
        );


        stopCapture();


        alert(
            "Dataset save nahi hua.\n\n" +
            "Backend server check karo:\n" +
            "http://127.0.0.1:5000"
        );

    }


    saveInProgress = false;

}


/* =========================
   STOP CAPTURE
========================= */

function stopCapture() {

    capturing = false;


    if (captureTimer) {

        clearInterval(
            captureTimer
        );

        captureTimer = null;

    }


    captureBtn.disabled =
        false;

    stopBtn.disabled =
        true;


    captureStatus.textContent =
        "Stopped";

}


/* =========================
   FINISH CAPTURE
========================= */

function finishCapture() {

    capturing = false;


    if (captureTimer) {

        clearInterval(
            captureTimer
        );

        captureTimer = null;

    }


    captureBtn.disabled =
        false;

    stopBtn.disabled =
        true;


    captureStatus.textContent =
        "Completed ✓";


    alert(
        `${capturedSamples} samples saved successfully!`
    );


    console.log(
        "Dataset capture completed."
    );

}


/* =========================
   EVENT LISTENERS
========================= */

startCameraBtn.addEventListener(
    "click",
    startCamera
);


captureBtn.addEventListener(
    "click",
    startAutoCapture
);


stopBtn.addEventListener(
    "click",
    stopCapture
);


categorySelect.addEventListener(
    "change",
    updateGestureList
);


gestureSelect.addEventListener(
    "change",
    updateSelectedInfo
);


languageSelect.addEventListener(
    "change",
    updateSelectedInfo
);


sampleTarget.addEventListener(
    "change",
    function () {

        targetCount.textContent =
            sampleTarget.value;

    }
);


/* =========================
   INITIAL SETUP
========================= */

updateGestureList();


targetCount.textContent =
    sampleTarget.value;