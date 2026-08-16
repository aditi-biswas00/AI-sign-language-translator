/* =========================================================
   SIGN AI - PRACTICE CAMERA
   ---------------------------------------------------------
   ✓ Correct selfie camera orientation
   ✓ Correct Left / Right hand detection
   ✓ Handedness from MediaPipe
   ✓ No neon glow
   ✓ Stable ML prediction
   ✓ Practice score
   ✓ Start / Stop
   ✓ Try Again
   ✓ Next Sign
========================================================= */


/* =========================================================
   DOM
========================================================= */

const video = document.getElementById("practiceVideo");
const canvas = document.getElementById("practiceCanvas");
const ctx = canvas ? canvas.getContext("2d") : null;

const startBtn =
    document.getElementById("practiceStartBtn");

const statusText =
    document.getElementById("practiceCameraStatus");

const placeholder =
    document.getElementById("practicePlaceholder");

const handBadge =
    document.getElementById("practiceHandBadge");

const handCount =
    document.getElementById("practiceHandCount");

const targetSign =
    document.getElementById("targetSign");

const targetDisplay =
    document.getElementById("targetDisplay");

const prediction =
    document.getElementById("practicePrediction");

const confidence =
    document.getElementById("practiceConfidence");

const progress =
    document.getElementById("practiceProgress");

const score =
    document.getElementById("practiceScore");

const feedback =
    document.getElementById("practiceFeedback");

const tryAgainBtn =
    document.getElementById("tryAgainBtn");

const nextSignBtn =
    document.getElementById("nextSignBtn");

const signsPracticed =
    document.getElementById("signsPracticed");

const bestScore =
    document.getElementById("bestScore");

const currentStreak =
    document.getElementById("currentStreak");


/* =========================================================
   STATE
========================================================= */

let hands = null;
let camera = null;

let cameraRunning = false;

let detectedLandmarks = [];

let predictionRequestRunning = false;

let lastPrediction = null;
let stablePredictionCount = 0;

const REQUIRED_STABLE_FRAMES = 5;

const PREDICTION_INTERVAL = 500;

let lastPredictionTime = 0;


/* =========================================================
   STATS
========================================================= */

let practicedCount = 0;
let bestScoreValue = 0;
let streakValue = 0;

let lastRegisteredPrediction = null;


/* =========================================================
   API
========================================================= */

const ALPHABET_API =
    "http://127.0.0.1:5000/api/predict-alphabet";


/* =========================================================
   CAMERA ORIENTATION
   ---------------------------------------------------------
   Selfie preview should be mirrored.
   Canvas overlay must use exactly the same orientation.
========================================================= */

function applyPracticeMirror() {

    if (video) {

        video.style.transform =
            "scaleX(-1)";

        video.style.transformOrigin =
            "center center";

    }


    if (canvas) {

        canvas.style.transform =
            "scaleX(-1)";

        canvas.style.transformOrigin =
            "center center";

    }

}


/* =========================================================
   UI HELPERS
========================================================= */

function setPrediction(value) {

    if (prediction) {
        prediction.innerText = value;
    }

}


function setConfidence(value) {

    if (confidence) {
        confidence.innerText = `${value}%`;
    }

}


function setProgress(value) {

    if (progress) {
        progress.style.width = `${value}%`;
    }

}


function setScore(value) {

    if (score) {
        score.innerText = value;
    }

}


function setFeedback(value) {

    if (feedback) {
        feedback.innerText = value;
    }

}


/* =========================================================
   RESET PREDICTION
========================================================= */

function resetPrediction() {

    lastPrediction = null;

    stablePredictionCount = 0;

    setPrediction("—");

    setConfidence(0);

    setProgress(0);

    setScore(0);

}


/* =========================================================
   STATS
========================================================= */

function loadPracticeStats() {

    practicedCount =
        Number(
            localStorage.getItem(
                "signAI_practicedCount"
            ) || 0
        );

    bestScoreValue =
        Number(
            localStorage.getItem(
                "signAI_bestScore"
            ) || 0
        );

    streakValue =
        Number(
            localStorage.getItem(
                "signAI_streak"
            ) || 0
        );

    updateStatsUI();

}


function savePracticeStats() {

    localStorage.setItem(
        "signAI_practicedCount",
        practicedCount
    );

    localStorage.setItem(
        "signAI_bestScore",
        bestScoreValue
    );

    localStorage.setItem(
        "signAI_streak",
        streakValue
    );

}


function updateStatsUI() {

    if (signsPracticed) {
        signsPracticed.innerText =
            practicedCount;
    }

    if (bestScore) {
        bestScore.innerText =
            `${bestScoreValue}%`;
    }

    if (currentStreak) {
        currentStreak.innerText =
            streakValue;
    }

}


/* =========================================================
   MEDIAPIPE INITIALIZATION
========================================================= */

function initializeHands() {

    if (hands) {
        return;
    }


    if (typeof Hands === "undefined") {

        console.error(
            "MediaPipe Hands library not loaded."
        );

        setFeedback(
            "MediaPipe Hands load nahi hua."
        );

        return;
    }


    hands =
        new Hands({

            locateFile: function(file) {

                return (
                    "https://cdn.jsdelivr.net/npm/" +
                    "@mediapipe/hands/" +
                    file
                );

            }

        });


    hands.setOptions({

        maxNumHands: 2,

        modelComplexity: 1,

        minDetectionConfidence: 0.55,

        minTrackingConfidence: 0.55

    });


    hands.onResults(onResults);

}


/* =========================================================
   DRAW HAND
   ---------------------------------------------------------
   Simple lines only.
   No glow / no neon effect.
========================================================= */

function drawHand(
    landmarks,
    handLabel
) {

    if (!ctx || !landmarks) {
        return;
    }


    if (
        typeof drawConnectors ===
        "function" &&
        typeof HAND_CONNECTIONS !==
        "undefined"
    ) {

        drawConnectors(
            ctx,
            landmarks,
            HAND_CONNECTIONS,
            {

                color:
                    handLabel === "Left"
                        ? "#67e8f9"
                        : "#a78bfa",

                lineWidth: 2

            }
        );

    }


    if (
        typeof drawLandmarks ===
        "function"
    ) {

        drawLandmarks(
            ctx,
            landmarks,
            {

                color:
                    handLabel === "Left"
                        ? "#67e8f9"
                        : "#a78bfa",

                lineWidth: 1,

                radius: 2

            }
        );

    }

}


/* =========================================================
   HAND LABEL HELPER
   ---------------------------------------------------------
   MediaPipe Hands provides:
   
   multiHandedness[i].label
   
   With selfie/mirrored camera, the semantic side needs
   to be interpreted consistently for the user.
========================================================= */

function getHandLabel(
    results,
    index
) {

    if (
        !results.multiHandedness ||
        !results.multiHandedness[index]
    ) {

        return "Hand";

    }


    const rawLabel =
        results
            .multiHandedness[index]
            .label;


    /*
     * MediaPipe handedness is based on the input image.
     * Because our UI is a mirrored selfie view, swap the
     * displayed semantic side.
     */

    if (rawLabel === "Left") {
        return "Right";
    }


    if (rawLabel === "Right") {
        return "Left";
    }


    return "Hand";

}


/* =========================================================
   DETECTION BADGE
   ---------------------------------------------------------
   Only readable text + check.
   No green neon pills.
========================================================= */

function updateHandBadge(
    handLabels
) {

    if (!handBadge) {
        return;
    }


    handBadge.classList.remove(
        "hidden"
    );


    const hasLeft =
        handLabels.includes("Left");

    const hasRight =
        handLabels.includes("Right");


    handBadge.innerHTML = `

        <div class="practice-detection-status">

            ${
                hasLeft
                    ? `<span class="practice-detected">
                         ✓ Left Hand
                       </span>`
                    : ""
            }

            ${
                hasRight
                    ? `<span class="practice-detected">
                         ✓ Right Hand
                       </span>`
                    : ""
            }

        </div>

    `;

}


/* =========================================================
   MEDIAPIPE RESULTS
========================================================= */

function onResults(results) {

    if (
        !cameraRunning ||
        !ctx ||
        !video
    ) {

        return;
    }


    if (
        video.videoWidth <= 0 ||
        video.videoHeight <= 0
    ) {

        return;
    }


    /* =====================================================
       CANVAS
    ===================================================== */

    if (
        canvas.width !== video.videoWidth ||
        canvas.height !== video.videoHeight
    ) {

        canvas.width =
            video.videoWidth;

        canvas.height =
            video.videoHeight;

    }


    ctx.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
    );


    applyPracticeMirror();


    /* =====================================================
       DETECTED HANDS
    ===================================================== */

    const detected =
        results.multiHandLandmarks || [];


    /* =====================================================
       NO HAND
    ===================================================== */

    if (detected.length === 0) {

        detectedLandmarks = [];


        if (handCount) {

            handCount.innerText =
                "Hands: 0";

        }


        if (handBadge) {

            handBadge.classList.add(
                "hidden"
            );

        }


        resetPrediction();


        setFeedback(
            "Show your hand clearly inside the camera area."
        );


        return;

    }


    /* =====================================================
       HAND LABELS
    ===================================================== */

    const handLabels =
        detected.map(
            function(_, index) {

                return getHandLabel(
                    results,
                    index
                );

            }
        );


    /* =====================================================
       DRAW HANDS
    ===================================================== */

    detected.forEach(
        function(
            landmarks,
            index
        ) {

            drawHand(
                landmarks,
                handLabels[index]
            );

        }
    );


    /* =====================================================
       HAND COUNT
    ===================================================== */

    if (handCount) {

        handCount.innerText =
            `Hands: ${detected.length}`;

    }


    /* =====================================================
       HAND BADGE
    ===================================================== */

    updateHandBadge(
        handLabels
    );


    detectedLandmarks =
        detected;


    /* =====================================================
       FEEDBACK
    ===================================================== */

    if (detected.length >= 2) {

        setFeedback(
            "Both hands detected. Hold your gesture steady."
        );

    } else {

        setFeedback(
            `${handLabels[0]} hand detected. Hold your gesture steady.`
        );

    }


    /* =====================================================
       ML REQUEST THROTTLE
    ===================================================== */

    const now =
        performance.now();


    if (
        now -
        lastPredictionTime <
        PREDICTION_INTERVAL
    ) {

        return;

    }


    lastPredictionTime =
        now;


    requestAlphabetPrediction(
        detected
    );

}


/* =========================================================
   PREPARE LANDMARKS
   ---------------------------------------------------------
   IMPORTANT:
   Keep original MediaPipe landmark ordering for ML.
   Do NOT reorder based on Left/Right label because the
   existing trained model may expect this exact structure.
========================================================= */

function prepareLandmarks(
    handsData
) {

    if (
        !handsData ||
        handsData.length === 0
    ) {

        return null;

    }


    const output = [];


    for (
        let handIndex = 0;
        handIndex < 2;
        handIndex++
    ) {

        const landmarks =
            handsData[handIndex];


        if (
            landmarks &&
            landmarks.length === 21
        ) {

            landmarks.forEach(
                function(point) {

                    output.push(
                        Number(point.x)
                    );

                    output.push(
                        Number(point.y)
                    );

                    output.push(
                        Number(point.z)
                    );

                }
            );

        } else {

            for (
                let i = 0;
                i < 63;
                i++
            ) {

                output.push(0);

            }

        }

    }


    return output;

}


/* =========================================================
   REQUEST ML PREDICTION
========================================================= */

async function requestAlphabetPrediction(
    handsData
) {

    if (predictionRequestRunning) {
        return;
    }


    const landmarks =
        prepareLandmarks(
            handsData
        );


    if (!landmarks) {
        return;
    }


    predictionRequestRunning =
        true;


    try {

        const response =
            await fetch(
                ALPHABET_API,
                {

                    method: "POST",

                    headers: {
                        "Content-Type":
                            "application/json"
                    },

                    body:
                        JSON.stringify({

                            landmarks:
                                landmarks,

                            hand_count:
                                handsData.length,

                            target:
                                targetSign
                                    ? targetSign.value
                                    : null

                        })

                }
            );


        if (!response.ok) {

            throw new Error(
                `API returned ${response.status}`
            );

        }


        const data =
            await response.json();


        if (
            !data ||
            !data.success
        ) {

            throw new Error(
                data?.message ||
                "Prediction failed"
            );

        }


        const predicted =
            String(
                data.prediction || ""
            )
            .trim()
            .toUpperCase();


        const confidenceValue =
            Number(
                data.confidence || 0
            );


        if (
            !/^[A-Z]$/.test(
                predicted
            )
        ) {

            throw new Error(
                "Invalid alphabet prediction"
            );

        }


        updateStablePrediction(
            predicted,
            confidenceValue
        );


    } catch (error) {

        console.debug(
            "Alphabet ML error:",
            error.message
        );


        setPrediction("—");

        setConfidence(0);

        setProgress(0);

        setScore(0);


        if (cameraRunning) {

            setFeedback(
                "Hand detected. Waiting for alphabet ML prediction..."
            );

        }

    } finally {

        predictionRequestRunning =
            false;

    }

}


/* =========================================================
   STABLE PREDICTION
========================================================= */

function updateStablePrediction(
    predicted,
    confidenceValue
) {

    if (
        predicted ===
        lastPrediction
    ) {

        stablePredictionCount++;

    } else {

        lastPrediction =
            predicted;

        stablePredictionCount =
            1;

    }


    setPrediction(
        predicted
    );


    const confidencePercent =
        Math.max(
            0,
            Math.min(
                100,
                Math.round(
                    confidenceValue
                )
            )
        );


    setConfidence(
        confidencePercent
    );


    const stability =
        Math.min(
            100,
            (
                stablePredictionCount /
                REQUIRED_STABLE_FRAMES
            ) * 100
        );


    setProgress(
        stability
    );


    setScore(
        confidencePercent
    );


    if (
        stablePredictionCount <
        REQUIRED_STABLE_FRAMES
    ) {

        setFeedback(
            "Hold the gesture steady..."
        );

        return;

    }


    const target =
        targetSign
            ? targetSign.value
                .trim()
                .toUpperCase()
            : "";


    if (
        predicted ===
        target
    ) {

        setFeedback(
            `✓ Correct! ${predicted} detected.`
        );


        registerSuccessfulPractice(
            confidencePercent
        );

    } else {

        setFeedback(
            `${predicted} detected. Target is ${target}. Try again.`
        );

    }

}


/* =========================================================
   SUCCESSFUL PRACTICE
========================================================= */

function registerSuccessfulPractice(
    confidenceValue
) {

    const currentKey =
        `${targetSign?.value || ""}_${lastPrediction}`;


    if (
        currentKey ===
        lastRegisteredPrediction
    ) {

        return;

    }


    lastRegisteredPrediction =
        currentKey;


    practicedCount++;


    if (
        confidenceValue >
        bestScoreValue
    ) {

        bestScoreValue =
            confidenceValue;

    }


    streakValue++;


    savePracticeStats();

    updateStatsUI();

}


/* =========================================================
   START CAMERA
========================================================= */

async function startPractice() {

    if (cameraRunning) {
        return;
    }


    try {

        initializeHands();


        if (!hands) {

            throw new Error(
                "MediaPipe Hands unavailable."
            );

        }


        if (!video) {

            throw new Error(
                "practiceVideo element not found."
            );

        }


        /* =================================================
           MIRRORED SELFIE VIEW
        ================================================= */

        applyPracticeMirror();


        /* =================================================
           CAMERA
        ================================================= */

        camera =
            new Camera(
                video,
                {

                    onFrame:
                        async function() {

                            if (
                                hands &&
                                cameraRunning
                            ) {

                                await hands.send({
                                    image: video
                                });

                            }

                        },

                    width: 1280,

                    height: 720

                }
            );


        cameraRunning =
            true;


        lastPredictionTime =
            0;


        resetPrediction();


        await camera.start();


        applyPracticeMirror();


        /* =================================================
           UI
        ================================================= */

        if (placeholder) {

            placeholder.style.display =
                "none";

        }


        if (statusText) {

            statusText.innerText =
                "Camera Active";

            statusText.style.color =
                "";

        }


        if (startBtn) {

            startBtn.innerText =
                "⏹ Stop Practice";

        }


        setFeedback(
            "Camera ready. Show your sign."
        );


        console.log(
            "✓ Practice camera started"
        );


    } catch (error) {

        console.error(
            "Practice camera error:",
            error
        );


        cameraRunning =
            false;


        if (statusText) {

            statusText.innerText =
                "Camera Error";

        }


        if (startBtn) {

            startBtn.innerText =
                "📷 Start Practice";

        }


        setFeedback(
            "Camera start nahi ho paya. Camera permission check karo."
        );

    }

}


/* =========================================================
   STOP CAMERA
========================================================= */

function stopPractice() {

    cameraRunning =
        false;


    if (camera) {

        try {

            camera.stop();

        } catch (error) {

            console.debug(error);

        }

        camera = null;

    }


    if (
        video &&
        video.srcObject
    ) {

        video.srcObject
            .getTracks()
            .forEach(
                function(track) {

                    track.stop();

                }
            );


        video.srcObject =
            null;

    }


    if (ctx && canvas) {

        ctx.clearRect(
            0,
            0,
            canvas.width,
            canvas.height
        );

    }


    detectedLandmarks = [];

    predictionRequestRunning =
        false;

    lastPredictionTime =
        0;

    lastPrediction =
        null;

    stablePredictionCount =
        0;

    lastRegisteredPrediction =
        null;


    resetPrediction();


    if (placeholder) {

        placeholder.style.display =
            "flex";

    }


    if (statusText) {

        statusText.innerText =
            "Camera Off";

        statusText.style.color =
            "";

    }


    if (handBadge) {

        handBadge.classList.add(
            "hidden"
        );

    }


    if (handCount) {

        handCount.innerText =
            "Hands: 0";

    }


    if (startBtn) {

        startBtn.innerText =
            "📷 Start Practice";

    }


    setFeedback(
        "Camera stopped. Click Start Practice to continue."
    );


    console.log(
        "✓ Practice camera stopped"
    );

}


/* =========================================================
   START / STOP BUTTON
========================================================= */

if (startBtn) {

    startBtn.addEventListener(
        "click",
        function() {

            if (cameraRunning) {

                stopPractice();

            } else {

                startPractice();

            }

        }
    );

}


/* =========================================================
   TARGET CHANGE
========================================================= */

if (targetSign) {

    targetSign.addEventListener(
        "change",
        function() {

            const value =
                targetSign.value;


            if (targetDisplay) {

                targetDisplay.innerText =
                    value;

            }


            resetPrediction();

            lastRegisteredPrediction =
                null;


            setFeedback(
                `Target changed to ${value}. Show the gesture.`
            );

        }
    );

}


/* =========================================================
   TRY AGAIN
========================================================= */

if (tryAgainBtn) {

    tryAgainBtn.addEventListener(
        "click",
        function() {

            resetPrediction();

            lastRegisteredPrediction =
                null;


            setFeedback(
                "Try again. Hold the gesture steady."
            );

        }
    );

}


/* =========================================================
   NEXT SIGN
========================================================= */

if (nextSignBtn) {

    nextSignBtn.addEventListener(
        "click",
        function() {

            if (!targetSign) {
                return;
            }


            const options =
                Array.from(
                    targetSign.options
                );


            if (options.length === 0) {
                return;
            }


            const nextIndex =
                (
                    targetSign.selectedIndex +
                    1
                ) % options.length;


            targetSign.selectedIndex =
                nextIndex;


            const value =
                targetSign.value;


            if (targetDisplay) {

                targetDisplay.innerText =
                    value;

            }


            resetPrediction();

            lastRegisteredPrediction =
                null;


            setFeedback(
                `Next target: ${value}. Show the gesture.`
            );

        }
    );

}


/* =========================================================
   INITIALIZATION
========================================================= */

loadPracticeStats();

resetPrediction();


if (
    targetSign &&
    targetDisplay
) {

    targetDisplay.innerText =
        targetSign.value;

}


if (handBadge) {

    handBadge.classList.add(
        "hidden"
    );

}


if (statusText) {

    statusText.innerText =
        "Camera Off";

}


if (startBtn) {

    startBtn.innerText =
        "📷 Start Practice";

}


/* =========================================================
   READY
========================================================= */

console.log(
    "✓ SIGN AI practice.js loaded"
);