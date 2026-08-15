/* =========================================================
   SIGN AI - PRACTICE CAMERA
   ========================================================= */

const video =
    document.getElementById("practiceVideo");

const canvas =
    document.getElementById("practiceCanvas");

const ctx =
    canvas.getContext("2d");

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


let hands;
let camera;

let detectedLandmarks = [];


/* =========================================
   MEDIAPIPE
   ========================================= */

function initializeHands() {

    hands = new Hands({

        locateFile: (file) => {

            return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;

        }

    });


    hands.setOptions({

        maxNumHands: 1,

        modelComplexity: 1,

        minDetectionConfidence: 0.6,

        minTrackingConfidence: 0.6

    });


    hands.onResults(onResults);
}


/* =========================================
   RESULTS
   ========================================= */

function onResults(results) {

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


    const detected =
        results.multiHandLandmarks || [];


    handCount.innerText =
        `Hands: ${detected.length}`;


    detectedLandmarks = [];


    if (detected.length > 0) {

        detectedLandmarks =
            detected[0];


        handBadge.classList.remove(
            "hidden"
        );


        /* Blue hand structure */

        drawConnectors(
            ctx,
            detected[0],
            HAND_CONNECTIONS,
            {
                color: "#20bfff",
                lineWidth: 4
            }
        );


        drawLandmarks(
            ctx,
            detected[0],
            {
                color: "#20bfff",
                lineWidth: 2,
                radius: 4
            }
        );


        /*
         * Temporary demo prediction.
         *
         * Later this will be replaced
         * by our trained ML model.
         */

        const target =
            targetSign.value;

        prediction.innerText =
            target;

        const demoConfidence = 92;

        confidence.innerText =
            `${demoConfidence}%`;

        progress.style.width =
            `${demoConfidence}%`;

        score.innerText =
            demoConfidence;

        feedback.innerText =
            "Good hand position! Keep your fingers steady and maintain the same gesture.";


    } else {

        handBadge.classList.add(
            "hidden"
        );

        prediction.innerText =
            "—";

        confidence.innerText =
            "0%";

        progress.style.width =
            "0%";

        score.innerText =
            "0";

        feedback.innerText =
            "Show your hand clearly inside the camera area.";

    }

}


/* =========================================
   START CAMERA
   ========================================= */

async function startPractice() {

    try {

        initializeHands();


        camera =
            new Camera(
                video,
                {

                    onFrame:
                        async () => {

                            await hands.send({
                                image: video
                            });

                        },

                    width: 1280,

                    height: 720

                }
            );


        await camera.start();


        placeholder.style.display =
            "none";


        statusText.innerText =
            "Camera Active";

        statusText.style.color =
            "#20bfff";


        startBtn.innerText =
            "🟢 Practice Running";

        startBtn.disabled =
            true;


    } catch (error) {

        console.error(error);

        alert(
            "Camera access allow karo."
        );

    }

}


/* =========================================
   TARGET CHANGE
   ========================================= */

targetSign.addEventListener(
    "change",
    () => {

        targetDisplay.innerText =
            targetSign.value;

    }
);


/* =========================================
   START
   ========================================= */

startBtn.addEventListener(
    "click",
    startPractice
);