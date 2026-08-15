/* =========================================================
   SIGN AI - LEARNING SYSTEM
   ISL + ASL
   Alphabet + Numbers
   Images based learning
   Common Words + Sentences -> AI LATER
   ========================================================= */


/* =========================================================
   CURRENT STATE
========================================================= */

let currentLanguage = "ISL";
let currentCategory = "alphabet";
let currentSignIndex = 0;


/* =========================================================
   SIGN DATA
========================================================= */

const signData = {

    alphabet: [
        "A", "B", "C", "D", "E", "F",
        "G", "H", "I", "J", "K", "L",
        "M", "N", "O", "P", "Q", "R",
        "S", "T", "U", "V", "W", "X",
        "Y", "Z"
    ],

    numbers: [
        "0", "1", "2", "3", "4",
        "5", "6", "7", "8", "9"
    ]

};


/* =========================================================
   DESCRIPTIONS
========================================================= */

const descriptions = {

    alphabet:
        "Learn the correct hand gesture for this sign language letter.",

    numbers:
        "Learn the correct hand gesture for this number."

};


/* =========================================================
   DOM ELEMENTS
========================================================= */

const languageButtons =
    document.querySelectorAll(".language-option");

const categoryButtons =
    document.querySelectorAll(".category-btn");

const gestureGrid =
    document.getElementById("gestureGrid");

const lessonTitle =
    document.getElementById("lessonTitle");

const gestureName =
    document.getElementById("gestureName");

const gestureDescription =
    document.getElementById("gestureDescription");

const courseTitle =
    document.getElementById("courseTitle");

const courseCount =
    document.getElementById("courseCount");

const progressPercent =
    document.getElementById("progressPercent");

const progressText =
    document.getElementById("progressText");

const learningProgress =
    document.getElementById("learningProgress");

const gestureImage =
    document.getElementById("gestureImage");


/* =========================================================
   LANGUAGE SELECTION
========================================================= */

languageButtons.forEach(button => {

    button.addEventListener("click", () => {

        currentLanguage =
            button.dataset.language;

        languageButtons.forEach(item => {

            item.classList.remove("active");

        });

        button.classList.add("active");

        currentSignIndex = 0;

        renderSigns();

        updateLesson();

    });

});


/* =========================================================
   CATEGORY SELECTION
========================================================= */

categoryButtons.forEach(button => {

    button.addEventListener("click", () => {

        const selectedCategory =
            button.dataset.category;


        /*
         * Common Words and Sentences
         * will be powered by AI later.
         */

        if (
            selectedCategory === "words" ||
            selectedCategory === "sentences"
        ) {

            alert(
                "Common Words and Sentences will be powered by AI Teacher."
            );

            return;

        }


        currentCategory =
            selectedCategory;

        currentSignIndex = 0;


        categoryButtons.forEach(item => {

            item.classList.remove("active");

        });


        button.classList.add("active");


        renderSigns();

        updateLesson();

    });

});


/* =========================================================
   CREATE A-Z / NUMBER BUTTONS
========================================================= */

function renderSigns() {

    if (!gestureGrid) {
        return;
    }


    gestureGrid.innerHTML = "";


    const signs =
        signData[currentCategory];


    if (!signs) {
        return;
    }


    signs.forEach((sign, index) => {

        const button =
            document.createElement("button");


        button.type = "button";

        button.textContent = sign;

        button.dataset.index = index;


        if (
            index === currentSignIndex
        ) {

            button.classList.add("active");

        }


        button.addEventListener("click", () => {

            currentSignIndex = index;


            document
                .querySelectorAll(
                    "#gestureGrid button"
                )
                .forEach(item => {

                    item.classList.remove(
                        "active"
                    );

                });


            button.classList.add("active");


            updateLesson();

        });


        gestureGrid.appendChild(button);

    });


    /* =====================================================
       COURSE TITLE
    ===================================================== */

    if (courseTitle) {

        if (
            currentCategory === "alphabet"
        ) {

            courseTitle.textContent =
                "A to Z";

        } else {

            courseTitle.textContent =
                "Numbers";

        }

    }


    /* =====================================================
       COURSE COUNT
    ===================================================== */

    if (courseCount) {

        courseCount.textContent =
            `${signs.length} Lessons`;

    }

}


/* =========================================================
   UPDATE CURRENT LESSON
========================================================= */

function updateLesson() {

    const signs =
        signData[currentCategory];


    if (
        !signs ||
        signs.length === 0
    ) {

        return;

    }


    const sign =
        signs[currentSignIndex];


    if (!sign) {
        return;
    }


    /* =====================================================
       LESSON TITLE
    ===================================================== */

    if (lessonTitle) {

        if (
            currentCategory === "alphabet"
        ) {

            lessonTitle.textContent =
                `Letter ${sign}`;

        } else {

            lessonTitle.textContent =
                `Number ${sign}`;

        }

    }


    /* =====================================================
       GESTURE NAME
    ===================================================== */

    if (gestureName) {

        gestureName.textContent =
            sign;

    }


    /* =====================================================
       DESCRIPTION
    ===================================================== */

    if (gestureDescription) {

        gestureDescription.textContent =
            descriptions[currentCategory];

    }


    /* =====================================================
       LESSON NUMBER
    ===================================================== */

    const lessonLabel =
        document.querySelector(".lesson-label");


    if (lessonLabel) {

        lessonLabel.textContent =
            `LESSON ${String(
                currentSignIndex + 1
            ).padStart(2, "0")}`;

    }


    /* =====================================================
       LOAD IMAGE
    ===================================================== */

    loadGestureImage(
        currentLanguage,
        currentCategory,
        sign
    );


    /* =====================================================
       UPDATE PROGRESS
    ===================================================== */

    updateProgress();

}


/* =========================================================
   IMAGE LOADER
========================================================= */

function loadGestureImage(
    language,
    category,
    sign
) {

    if (!gestureImage) {
        return;
    }

    let imagePath;

    if (category === "alphabet") {

        imagePath =
            `../ml/dataset/${language}/${sign}.png`;

    } else if (category === "numbers") {

        imagePath =
            `../ml/dataset/${language}/numbers/${sign}.png`;

    } else {

        return;

    }

    console.log("Loading image:", imagePath);

    gestureImage.src = imagePath;

    gestureImage.alt =
        `${language} Sign Language - ${sign}`;

    gestureImage.style.display = "block";

    gestureImage.onload = function () {

        console.log(
            "IMAGE LOADED:",
            imagePath
        );

    };

    gestureImage.onerror = function () {

        console.error(
            "IMAGE NOT FOUND:",
            imagePath
        );

        gestureImage.style.display = "none";

    };

}


/* =========================================================
   PROGRESS
========================================================= */

function updateProgress() {

    const signs =
        signData[currentCategory];


    if (
        !signs ||
        signs.length === 0
    ) {

        return;

    }


    /*
     * First lesson = 0%
     * Last lesson = 100%
     */

    let progress = 0;


    if (signs.length > 1) {

        progress =
            Math.round(
                (
                    currentSignIndex /
                    (signs.length - 1)
                ) * 100
            );

    }


    if (progressPercent) {

        progressPercent.textContent =
            `${progress}%`;

    }


    if (learningProgress) {

        learningProgress.style.width =
            `${progress}%`;

    }


    if (progressText) {

        progressText.textContent =
            `${currentSignIndex + 1} of ${signs.length} lessons`;

    }

}


/* =========================================================
   INITIALIZE
========================================================= */

renderSigns();

updateLesson();