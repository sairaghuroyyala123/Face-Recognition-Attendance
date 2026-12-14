let cameraStream = null;


// Start webcam
async function startCamera() {

    try {

        const video = document.getElementById("video");

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: true,
            audio: false
        });

        video.srcObject = cameraStream;

        document.getElementById("message").innerText =
            "Camera started successfully";

    } catch (error) {

        document.getElementById("message").innerText =
            "Camera access failed: " + error.message;

    }
}


// Capture image from webcam
function captureImage() {

    const video = document.getElementById("video");
    const canvas = document.getElementById("canvas");

    if (!cameraStream || video.readyState < 2) {
        throw new Error("Start the camera and wait for the video.");
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const context = canvas.getContext("2d");

    context.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
    );

    return canvas.toDataURL("image/jpeg");
}


// Register student
async function registerStudent() {

    try {

        const student_id =
            document.getElementById("student_id").value.trim();

        const name =
            document.getElementById("name").value.trim();

        if (!student_id || !name) {
            alert("Enter Student ID and Name");
            return;
        }

        const image = captureImage();

        const response = await fetch("/api/register", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                student_id: student_id,
                name: name,
                image: image
            })

        });

        const result = await response.json();

        document.getElementById("message").innerText =
            result.message;

    } catch (error) {

        document.getElementById("message").innerText =
            error.message;

    }
}


// Recognise face and mark attendance
async function markAttendance() {

    try {

        const image = captureImage();

        const response = await fetch("/api/recognize", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                image: image
            })

        });

        const result = await response.json();

        document.getElementById("message").innerText =
            result.message +
            (result.name ? " - " + result.name : "");

        loadAttendance();

    } catch (error) {

        document.getElementById("message").innerText =
            error.message;

    }
}


// Display attendance records
async function loadAttendance() {

    try {

        const response = await fetch("/api/attendance");

        const records = await response.json();

        const table =
            document.getElementById("attendanceTable");

        if (!table) return;

        table.innerHTML = "";

        records.forEach(record => {

            const row = document.createElement("tr");

            [
                record.student_id,
                record.name,
                record.date,
                record.time
            ].forEach(value => {

                const cell = document.createElement("td");

                cell.textContent = value;

                row.appendChild(cell);

            });

            table.appendChild(row);

        });

    } catch (error) {

        console.error(error);

    }
}