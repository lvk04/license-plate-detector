import gradio as gr
from ultralytics import YOLO
import cv2
import numpy as np

# Load models 
plate_model = YOLO("plate_detector.pt")
char_model  = YOLO("char_detector.pt")

char_names = ['0','1','2','3','4','5','6','7','8','9',
              'A','B','C','D','E','F','G','H','I','J','K','L','M',
              'N','O','P','Q','R','S','T','U','V','W','X','Y','Z']

def predict(image, conf_plate=0.5, conf_char=0.5):
    if image is None:
        return None, "No image uploaded"

    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    plate_res = plate_model(img, conf=conf_plate, verbose=False)

    annotated = img.copy()
    texts = []

    for r in plate_res:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = img[y1:y2, x1:x2]

            char_res = char_model(crop, conf=conf_char, verbose=False, rect=False)

            detections = []
            for cr in char_res:
                for cls, xyxy, c in zip(cr.boxes.cls, cr.boxes.xyxy, cr.boxes.conf):
                    cx = (xyxy[0] + xyxy[2]) / 2
                    cy = (xyxy[1] + xyxy[3]) / 2
                    detections.append((cx, cy, char_names[int(cls)], c.item()))

            # Default
            display_text = "No characters detected"

            if detections:
                # Group lines using median y-center
                detections.sort(key=lambda x: x[1])
                y_centers = [d[1] for d in detections]
                split_y = sorted(y_centers)[len(y_centers) // 2]

                top = [d for d in detections if d[1] < split_y]
                bottom = [d for d in detections if d[1] >= split_y]

                top.sort(key=lambda x: x[0])
                bottom.sort(key=lambda x: x[0])

                top_text = ''.join([d[2] for d in top])
                bottom_text = ''.join([d[2] for d in bottom])

                full_text = top_text + bottom_text

                display_text = full_text.strip() or "No characters detected"

            texts.append(display_text)

            # Draw box + single-line text above
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, display_text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), "\n".join(texts) or "No plate found"

demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="pil", label="Upload image (car/motorcycle with plate)"),
        gr.Slider(0.1, 0.95, value=0.5, step=0.05, label="Plate detection confidence"),
        gr.Slider(0.1, 0.95, value=0.4, step=0.05, label="Character confidence")
    ],
    outputs=[
        gr.Image(type="pil", label="Result with boxes & text"),
        gr.Textbox(label="Recognized plate text")
    ],
    title="Vietnamese License Plate Recognition (YOLOv11n + YOLOv26s Two-Stage)",
    description="Detects plate → reads characters",
    examples=[["bienso1.png"], ["bienso2.png"]]  
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",      
        server_port=7860,
        debug=False,                
        share=False                 
    )