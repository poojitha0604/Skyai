import gradio as gr
import cv2
import numpy as np
from ultralytics import YOLO

# Load both models
det_model = YOLO(r"C:\Users\hpdre\Desktop\MYOLO\skyai\best.pt")
cls_model = YOLO(r"C:\Users\hpdre\Desktop\MYOLO\skyai\classification.pt")


def run_models(image):
    # Convert PIL image to OpenCV format
    image = np.array(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Run Detection Model
    det_results = det_model(image)[0]

    # Run Classification Model
    cls_results = cls_model(image)[0]

    # Draw Detection Results
    annotated_image = image.copy()

    for box in det_results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = det_model.names[cls_id]

        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            annotated_image,
            f"{label} {conf:.2f}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    # Get Classification Result
    cls_probs = cls_results.probs
    top1_id = int(cls_probs.top1)
    top1_conf = float(cls_probs.top1conf)
    cls_label = cls_model.names[top1_id]

    # Merge detection + classification info
    cv2.putText(
        annotated_image,
        f"Classification: {cls_label} ({top1_conf:.2f})",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        3,
    )

    # Convert back to RGB for Gradio
    annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)

    return annotated_image


# Create Gradio Interface
iface = gr.Interface(
    fn=run_models,
    inputs=gr.Image(type="pil"),
    outputs=gr.Image(type="numpy"),
    title="YOLO Detection + Classification",
    description="Upload an image to run Detection and Classification models and merge results.",
)

iface.launch()