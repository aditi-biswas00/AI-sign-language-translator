/* =========================================================
   SIGN AI - LEARNING PAGE
   ISL / ASL LESSON SYSTEM
   ========================================================= */

document.addEventListener("DOMContentLoaded", () => {

    /* =====================================================
       ELEMENTS
       ===================================================== */

    const gestureImage =
        document.getElementById("gestureImage");

    const gestureName =
        document.getElementById("gestureName");

    const gestureDescription =
        document.getElementById("gestureDescription");

    const lessonTitle =
        document.getElementById("lessonTitle");

    const levelBadge =
        document.getElementById("levelBadge");

    const progressPercent =
        document.getElementById("progressPercent");

    const learningProgress =
        document.getElementById("learningProgress");

    const progressText =
        document.getElementById("progressText");

    const gestureGrid =
        document.getElementById("gestureGrid");

    const courseTitle =
        document.getElementById("courseTitle");

    const courseCount =
        document.getElementById("courseCount");

    const prevBtn =
        document.getElementById("prevBtn");

    const nextBtn =
        document.getElementById("nextBtn");

    const learnedBtn =
        document.getElementById("learnedBtn");

    const islBtn =
        document.getElementById("islBtn");

    const aslBtn =
        document.getElementById("aslBtn");

    const categoryButtons =
        document.querySelectorAll(".category-btn");


    /* =====================================================
       DATA
       ===================================================== */

    const alphabetLetters = [
        "A", "B", "C", "D", "E", "F",
        "G", "H", "I", "J", "K", "L",
        "M", "N", "O", "P", "Q", "R",
        "S", "T", "U", "V", "W", "X",
        "Y", "Z"
    ];


    const numberSigns = [
        "0", "1", "2", "3", "4",
        "5", "6", "7", "8", "9"
    ];


    const commonWords = [
        "Hello",
        "Thank You",
        "Please",
        "Sorry",
        "Yes",
        "No",
        "Help",
        "Good",
        "Bad",
        "Welcome"
    ];


    const sentences = [
        "How are you?",
        "What is your name?",
        "My name is",
        "Thank you",
        "Good morning",
        "Good evening",
        "I need help",
        "Nice to meet you"
    ];


    /* =====================================================
       STATE
       ===================================================== */

    let currentLanguage = "ISL";

    let currentCategory = "alphabet";

    let currentIndex = 0;

    let learnedLessons = new Set();


    /* =====================================================
       GET CURRENT LESSON LIST
       ===================================================== */

    function getLessons() {

        if (currentCategory === "alphabet") {
            return alphabetLetters;
        }

        if (currentCategory === "numbers") {
            return numberSigns;
        }

        if (currentCategory === "words") {
            return commonWords;
        }

        if (currentCategory === "sentences") {
            return sentences;
        }

        return alphabetLetters;
    }


    /* =====================================================
       IMAGE PATH
       ===================================================== */

    function getImagePath(sign) {

        /*
         * ISL alphabet images are stored at:
         *
         * frontend/
         * └── assets/
         *     └── isl/
         *         └── alphabets/
         *             ├── A.png
         *             ├── B.png
         *             └── ...
         */

        if (
            currentLanguage === "ISL" &&
            currentCategory === "alphabet"
        ) {

            return (
                `assets/isl/alphabets/${sign}.png`
            );
        }


        /*
         * Numbers can be connected later.
         */

        if (
            currentLanguage === "ISL" &&
            currentCategory === "numbers"
        ) {

            return (
                `assets/isl/numbers/${sign}.png`
            );
        }


        /*
         * For words/sentences we currently
         * use placeholder state.
         */

        return "";
    }


    /* =====================================================
       LESSON DESCRIPTION
       ===================================================== */

    function getDescription(sign) {

        if (currentCategory === "alphabet") {

            return (
                `Learn the correct hand position ` +
                `for the ISL letter ${sign}. ` +
                `Keep your hand clearly visible ` +
                `while practicing.`
            );
        }


        if (currentCategory === "numbers") {

            return (
                `Learn the correct hand gesture ` +
                `for number ${sign}.`
            );
        }


        if (currentCategory === "words") {

            return (
                `Learn the sign for "${sign}" ` +
                `and practice it using the camera.`
            );
        }


        if (currentCategory === "sentences") {

            return (
                `Practice this sentence using ` +
                `the corresponding sign gestures.`
            );
        }


        return (
            "Learn the correct hand position " +
            "and movement for this sign."
        );
    }


    /* =====================================================
       UPDATE PROGRESS
       ===================================================== */

    function updateProgress() {

        const lessons =
            getLessons();

        const total =
            lessons.length;

        let learnedCount = 0;


        lessons.forEach((lesson) => {

            const key =
                `${currentLanguage}-${currentCategory}-${lesson}`;

            if (learnedLessons.has(key)) {

                learnedCount++;
            }

        });


        const percentage =
            total > 0
                ? Math.round(
                    (learnedCount / total) * 100
                )
                : 0;


        if (progressPercent) {

            progressPercent.textContent =
                `${percentage}%`;
        }


        if (learningProgress) {

            learningProgress.style.width =
                `${percentage}%`;
        }


        if (progressText) {

            if (percentage === 0) {

                progressText.textContent =
                    "Start your first lesson";

            } else if (percentage === 100) {

                progressText.textContent =
                    "Course completed! 🎉";

            } else {

                progressText.textContent =
                    `${learnedCount} of ${total} lessons completed`;
            }
        }
    }


    /* =====================================================
       UPDATE LEARNED BUTTON
       ===================================================== */

    function updateLearnedButton() {

        if (!learnedBtn) {
            return;
        }


        const lessons =
            getLessons();

        const currentSign =
            lessons[currentIndex];


        const key =
            `${currentLanguage}-${currentCategory}-${currentSign}`;


        if (learnedLessons.has(key)) {

            learnedBtn.innerHTML =
                "✓ Learned";

            learnedBtn.classList.add(
                "learned"
            );

        } else {

            learnedBtn.innerHTML =
                "✓ Mark as Learned";

            learnedBtn.classList.remove(
                "learned"
            );
        }
    }


    /* =====================================================
       SHOW LESSON
       ===================================================== */

    function showLesson() {

        const lessons =
            getLessons();


        if (!lessons.length) {
            return;
        }


        if (
            currentIndex < 0
        ) {

            currentIndex = 0;
        }


        if (
            currentIndex >= lessons.length
        ) {

            currentIndex =
                lessons.length - 1;
        }


        const sign =
            lessons[currentIndex];


        /* -----------------------------------------------
           TITLE
           ----------------------------------------------- */

        if (lessonTitle) {

            if (
                currentCategory === "alphabet"
            ) {

                lessonTitle.textContent =
                    `Letter ${sign}`;

            } else {

                lessonTitle.textContent =
                    sign;
            }
        }


        /* -----------------------------------------------
           SIGN NAME
           ----------------------------------------------- */

        if (gestureName) {

            gestureName.textContent =
                sign;
        }


        /* -----------------------------------------------
           DESCRIPTION
           ----------------------------------------------- */

        if (gestureDescription) {

            gestureDescription.textContent =
                getDescription(sign);
        }


        /* -----------------------------------------------
           LEVEL
           ----------------------------------------------- */

        if (levelBadge) {

            if (
                currentCategory === "alphabet" ||
                currentCategory === "numbers"
            ) {

                levelBadge.textContent =
                    "Beginner";

            } else {

                levelBadge.textContent =
                    "Intermediate";
            }
        }


        /* -----------------------------------------------
           IMAGE
           ----------------------------------------------- */

        const imagePath =
            getImagePath(sign);


        if (
            gestureImage &&
            imagePath
        ) {

            gestureImage.style.display =
                "block";

            gestureImage.src =
                imagePath;

            gestureImage.alt =
                `ISL sign for ${sign}`;


            gestureImage.onerror =
                () => {

                    gestureImage.style.display =
                        "none";

                    showImageFallback();
                };

        } else {

            if (gestureImage) {

                gestureImage.style.display =
                    "none";
            }

            showImageFallback();
        }


        /* -----------------------------------------------
           BUTTON STATES
           ----------------------------------------------- */

        if (prevBtn) {

            prevBtn.disabled =
                currentIndex === 0;
        }


        if (nextBtn) {

            nextBtn.disabled =
                currentIndex ===
                lessons.length - 1;
        }


        /* -----------------------------------------------
           COURSE TITLE
           ----------------------------------------------- */

        if (courseTitle) {

            if (
                currentCategory === "alphabet"
            ) {

                courseTitle.textContent =
                    "A to Z";

            } else if (
                currentCategory === "numbers"
            ) {

                courseTitle.textContent =
                    "0 to 9";

            } else if (
                currentCategory === "words"
            ) {

                courseTitle.textContent =
                    "Common Words";

            } else {

                courseTitle.textContent =
                    "Useful Sentences";
            }
        }


        /* -----------------------------------------------
           COURSE COUNT
           ----------------------------------------------- */

        if (courseCount) {

            courseCount.textContent =
                `${lessons.length} Lessons`;
        }


        updateLearnedButton();

        updateProgress();

        renderGrid();
    }


    /* =====================================================
       IMAGE FALLBACK
       ===================================================== */

    function showImageFallback() {

        if (!gestureImage) {
            return;
        }


        /*
         * Don't show a broken image icon.
         * The CSS creates the visual fallback.
         */

        gestureImage.alt =
            "Gesture image unavailable";
    }


    /* =====================================================
       RENDER LESSON GRID
       ===================================================== */

    function renderGrid() {

        if (!gestureGrid) {
            return;
        }


        const lessons =
            getLessons();


        gestureGrid.innerHTML =
            "";


        lessons.forEach(
            (lesson, index) => {

                const button =
                    document.createElement(
                        "button"
                    );


                button.type =
                    "button";


                button.className =
                    "gesture-item";


                if (
                    index === currentIndex
                ) {

                    button.classList.add(
                        "active"
                    );
                }


                const key =
                    `${currentLanguage}-${currentCategory}-${lesson}`;


                if (
                    learnedLessons.has(key)
                ) {

                    button.classList.add(
                        "learned"
                    );
                }


                button.innerHTML = `

                    <span class="gesture-number">
                        ${String(index + 1).padStart(2, "0")}
                    </span>

                    <strong>
                        ${lesson}
                    </strong>

                    ${
                        learnedLessons.has(key)
                        ? `<small>✓</small>`
                        : ""
                    }

                `;


                button.addEventListener(
                    "click",
                    () => {

                        currentIndex =
                            index;

                        showLesson();

                        window.scrollTo({

                            top: 0,

                            behavior: "smooth"

                        });
                    }
                );


                gestureGrid.appendChild(
                    button
                );
            }
        );
    }


    /* =====================================================
       NEXT
       ===================================================== */

    if (nextBtn) {

        nextBtn.addEventListener(
            "click",
            () => {

                const lessons =
                    getLessons();


                if (
                    currentIndex <
                    lessons.length - 1
                ) {

                    currentIndex++;

                    showLesson();
                }
            }
        );
    }


    /* =====================================================
       PREVIOUS
       ===================================================== */

    if (prevBtn) {

        prevBtn.addEventListener(
            "click",
            () => {

                if (
                    currentIndex > 0
                ) {

                    currentIndex--;

                    showLesson();
                }
            }
        );
    }


    /* =====================================================
       MARK AS LEARNED
       ===================================================== */

    if (learnedBtn) {

        learnedBtn.addEventListener(
            "click",
            () => {

                const lessons =
                    getLessons();


                const sign =
                    lessons[currentIndex];


                const key =
                    `${currentLanguage}-${currentCategory}-${sign}`;


                if (
                    learnedLessons.has(key)
                ) {

                    learnedLessons.delete(
                        key
                    );

                } else {

                    learnedLessons.add(
                        key
                    );
                }


                updateLearnedButton();

                updateProgress();

                renderGrid();
            }
        );
    }


    /* =====================================================
       LANGUAGE SWITCH
       ===================================================== */

    if (islBtn) {

        islBtn.addEventListener(
            "click",
            () => {

                currentLanguage =
                    "ISL";

                currentIndex =
                    0;


                islBtn.classList.add(
                    "active"
                );


                if (aslBtn) {

                    aslBtn.classList.remove(
                        "active"
                    );
                }


                showLesson();
            }
        );
    }


    if (aslBtn) {

        aslBtn.addEventListener(
            "click",
            () => {

                currentLanguage =
                    "ASL";

                currentIndex =
                    0;


                aslBtn.classList.add(
                    "active"
                );


                if (islBtn) {

                    islBtn.classList.remove(
                        "active"
                    );
                }


                showLesson();
            }
        );
    }


    /* =====================================================
       CATEGORY SWITCH
       ===================================================== */

    categoryButtons.forEach(
        (button) => {

            button.addEventListener(
                "click",
                () => {

                    categoryButtons.forEach(
                        (item) => {

                            item.classList.remove(
                                "active"
                            );
                        }
                    );


                    button.classList.add(
                        "active"
                    );


                    currentCategory =
                        button.dataset.category;


                    currentIndex =
                        0;


                    showLesson();
                }
            );
        }
    );


    /* =====================================================
       KEYBOARD NAVIGATION
       ===================================================== */

    document.addEventListener(
        "keydown",
        (event) => {

            if (
                event.key === "ArrowRight"
            ) {

                if (nextBtn) {

                    nextBtn.click();
                }
            }


            if (
                event.key === "ArrowLeft"
            ) {

                if (prevBtn) {

                    prevBtn.click();
                }
            }
        }
    );


    /* =====================================================
       SAVE PROGRESS LOCALLY
       ===================================================== */

    function saveProgress() {

        try {

            localStorage.setItem(

                "signAI_learning_progress",

                JSON.stringify(
                    Array.from(
                        learnedLessons
                    )
                )

            );

        } catch (error) {

            console.warn(
                "Could not save learning progress.",
                error
            );
        }
    }


    /* =====================================================
       LOAD PROGRESS
       ===================================================== */

    function loadProgress() {

        try {

            const saved =
                localStorage.getItem(
                    "signAI_learning_progress"
                );


            if (!saved) {
                return;
            }


            const data =
                JSON.parse(saved);


            if (
                Array.isArray(data)
            ) {

                learnedLessons =
                    new Set(data);
            }

        } catch (error) {

            console.warn(
                "Could not load learning progress.",
                error
            );
        }
    }


    /* =====================================================
       SAVE WHEN LEARNED CHANGES
       ===================================================== */

    if (learnedBtn) {

        learnedBtn.addEventListener(
            "click",
            saveProgress
        );
    }


    /* =====================================================
       INITIALIZE
       ===================================================== */

    loadProgress();

    showLesson();

});