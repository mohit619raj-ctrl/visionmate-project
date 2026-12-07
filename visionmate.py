import gradio as gr
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import time
import speech_recognition as sr

from PIL import Image
from collections import Counter

# ==========================================
# GLOBAL VARIABLES
# ==========================================

latest_counts = Counter()
latest_distances = []
voice_enabled = False


# ==========================================
# 1. METRIC DEPTH ESTIMATION
# ==========================================

def estimate_depth(frame):

    height, width = frame.shape[:2]

    image = Image.fromarray(frame.astype("uint8"))

    inputs = depth_estimator.image_processor(
        images=image,
        return_tensors="pt"
    )

    device = depth_estimator.model.device

    inputs = {
        k: v.to(device)
        for k, v in inputs.items()
    }

    with torch.no_grad():

        outputs = depth_estimator.model(**inputs)

    predicted_depth = outputs.predicted_depth

    depth_map = F.interpolate(
        predicted_depth.unsqueeze(1),
        size=(height, width),
        mode="bicubic",
        align_corners=False
    ).squeeze().cpu().numpy()

    return depth_map


# ==========================================
# 2. LIVE OBJECT DETECTION
# ==========================================

def visionmate_detect(frame):

    global latest_counts, latest_distances

    if frame is None:

        return None, "Waiting for camera..."

    try:

        # YOLO detection
        results = model.predict(
            source=frame,
            conf=0.40,
            device=0,
            verbose=False
        )

        result = results[0]

        annotated = result.plot()

        height, width = frame.shape[:2]

        # Depth estimation
        depth_map = estimate_depth(frame)

        latest_counts = Counter()
        latest_distances = []

        # Process every detection
        for box in result.boxes:

            class_id = int(box.cls[0])

            name = result.names[class_id]

            latest_counts[name] += 1

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].cpu().numpy()
            )

            x1 = max(0, min(x1, width - 1))
            x2 = max(0, min(x2, width))

            y1 = max(0, min(y1, height - 1))
            y2 = max(0, min(y2, height))

            # Central object region
            cx1 = x1 + int((x2-x1)*0.25)
            cx2 = x1 + int((x2-x1)*0.75)

            cy1 = y1 + int((y2-y1)*0.25)
            cy2 = y1 + int((y2-y1)*0.75)

            region = depth_map[cy1:cy2, cx1:cx2]

            valid = region[
                np.isfinite(region) & (region > 0)
            ]

            if len(valid) > 0:

                distance = float(np.median(valid))

                latest_distances.append(
                    (name, distance)
                )

                cv2.putText(
                    annotated,
                    f"{name}: {distance:.2f} m",
                    (x1, max(y1-10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2
                )

        # Dashboard
        total = sum(latest_counts.values())

        dashboard = f"""
# 👁️ VisionMate Live Dashboard

**Status:** 🟢 Active

**Total Objects:** {total}

## Detected Objects
"""

        if latest_counts:

            for name, count in latest_counts.items():

                dashboard += f"\n- {name.title()}: {count}"

        else:

            dashboard += "\nNo objects detected."

        dashboard += "\n\n## 📏 Approximate Distances"

        if latest_distances:

            for name, distance in latest_distances:

                dashboard += (
                    f"\n- **{name.title()}**: "
                    f"{distance:.2f} metres"
                )

        else:

            dashboard += "\nNo distance available."

        dashboard += (
            "\n\n*Experimental camera-to-object depth estimates. "
            "Not certified measurements.*"
        )

        # Convert BGR to RGB
        annotated = cv2.cvtColor(
            annotated,
            cv2.COLOR_BGR2RGB
        )

        return annotated, dashboard

    except Exception as e:

        print("Detection error:", e)

        return frame, f"Error: {str(e)}"


# ==========================================
# 3. VOICE ASSISTANT
# ==========================================

def toggle_voice(enabled):

    global voice_enabled

    voice_enabled = enabled

    if enabled:

        return "🟢 Voice Assistant Enabled"

    return "🔴 Voice Assistant Disabled"


def answer_voice_question(audio):

    global latest_counts, latest_distances, voice_enabled

    if not voice_enabled:

        return "Please switch ON the Voice Assistant first.", ""

    if audio is None:

        return "Please record your question.", ""

    recognizer = sr.Recognizer()

    try:

        with sr.AudioFile(audio) as source:

            recorded = recognizer.record(source)

        question = recognizer.recognize_google(
            recorded
        ).lower()

        print("Question:", question)

        if "distance" in question or "how far" in question:

            if latest_distances:

                answer = "Approximate distances are: "

                answer += ", ".join(
                    f"{name} {distance:.1f} metres"
                    for name, distance in latest_distances
                )

            else:

                answer = "No object distances are available."

        elif "how many" in question:

            answer = (
                f"I can detect "
                f"{sum(latest_counts.values())} objects."
            )

        elif "person" in question or "people" in question:

            answer = (
                f"I can detect "
                f"{latest_counts.get('person', 0)} people."
            )

        elif latest_counts:

            answer = "I can see " + ", ".join(
                f"{count} {name}"
                for name, count in latest_counts.items()
            )

        else:

            answer = "I cannot detect objects right now."

        return answer, answer

    except Exception as e:

        return f"Voice error: {str(e)}", ""


# ==========================================
# 4. FEMALE-SOUNDING BROWSER VOICE
# ==========================================

voice_js = """
(text) => {

    if (!text || !text.trim()) return;

    if (!window.speechSynthesis) {
        console.error("Speech synthesis unavailable");
        return;
    }

    window.speechSynthesis.cancel();

    const speak = () => {

        const voices = window.speechSynthesis.getVoices();

        const preferred = voices.find(v =>
            /zira|samantha|karen|susan|heera|aria|jenny/i.test(v.name)
        ) || voices.find(v =>
            /female/i.test(v.name)
        ) || voices.find(v =>
            /en-IN|en-US|en-GB/i.test(v.lang)
        );

        const msg = new SpeechSynthesisUtterance(text);

        if (preferred) {
            msg.voice = preferred;
            msg.lang = preferred.lang;
        } else {
            msg.lang = "en-IN";
        }

        msg.rate = 0.95;
        msg.pitch = 1.15;
        msg.volume = 1;

        window.speechSynthesis.speak(msg);
    };

    speak();
}
"""


# ==========================================
# 5. NEW GRADIO INTERFACE
# ==========================================

with gr.Blocks(
    theme=gr.themes.Soft(),
    title="VisionMate AI Assistant"
) as demo:

    gr.Markdown("""
    # 👁️ VisionMate
    ### AI-Powered Assistive Vision System

    Live object detection, counting and indoor distance estimation.
    """)

    with gr.Row():

        camera = gr.Image(
            sources=["webcam"],
            type="numpy",
            streaming=True,
            label="Live Camera"
        )

        output_image = gr.Image(
            label="Detection with Distances"
        )

    dashboard = gr.Markdown(
        "Waiting for camera..."
    )

    camera.stream(
        fn=visionmate_detect,
        inputs=camera,
        outputs=[output_image, dashboard]
    )

    gr.Markdown("## 🎙️ Voice Assistant")

    voice_switch = gr.Checkbox(
        label="Enable / Disable Voice Assistant",
        value=False
    )

    voice_status = gr.Markdown(
        "🔴 Voice Assistant Disabled"
    )

    voice_switch.change(
        fn=toggle_voice,
        inputs=voice_switch,
        outputs=voice_status
    )

    microphone = gr.Audio(
        sources=["microphone"],
        type="filepath",
        label="Ask your question"
    )

    ask_button = gr.Button(
        "Ask VisionMate",
        variant="primary"
    )

    answer_display = gr.Textbox(
        label="VisionMate Answer",
        interactive=False
    )

    spoken_answer = gr.Textbox(
        visible=False
    )

    ask_button.click(
        fn=answer_voice_question,
        inputs=microphone,
        outputs=[answer_display, spoken_answer]
    )

    spoken_answer.change(
        fn=None,
        inputs=spoken_answer,
        outputs=None,
        js=voice_js
    )

    gr.Markdown("""
    ---
    Experimental assistive technology.
    Not a replacement for a white cane or guide dog.
    """)

demo.queue().launch(
    share=True,
    debug=True
)