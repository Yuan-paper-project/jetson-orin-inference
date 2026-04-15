import time
import os
import requests
import cv2
import base64
from PIL import Image
import io
import threading


prompt = "Describe this image in one sentence."
vllm_url = 'http://localhost:8000/v1/chat/completions'

latest_frame = None
frame_lock = threading.Lock()
running = True

def capture_loop():
    global latest_frame
    cap = cv2.VideoCapture(0)

    while running:
        ret, frame = cap.read()
        if not ret:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)

        with frame_lock:
            latest_frame = pil_img  # overwrite

    cap.release()

capture_thread = threading.Thread(target=capture_loop, daemon=True)
capture_thread.start()

while True:
    with frame_lock:
        if latest_frame is None:
            continue
        image = latest_frame
        #latest_frame = None  
    
    buffer = image.resize((512, 512))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=70)
    image_bytes = buffer.getvalue()
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")
    # data_url = f"data:image/jpeg;base64,{image_b64}"


    payload = {
        "model": "cpatonn/Qwen3-VL-4B-Instruct-AWQ-4bit",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}
                ]
            }
        ]
        }

    start_time = time.time()
    response = requests.post(vllm_url, json=payload, timeout=60)
    response.raise_for_status()
    output_text = response.json()['choices'][0]['message']['content']
    
    end_time = time.time()
    
    print(f"Inference Time: {end_time-start_time}")
    print(f"Response: {output_text}")
    

    # try:
    #     while True:
    #         ret, frame = cap.read()
    #         if not ret:
    #             break

    #         # OpenCV gives BGR → convert to RGB
    #         frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    #         # Convert to PIL.Image
    #         image = Image.fromarray(frame_rgb)
    #         buffer = image.resize((512, 512))
    #         buffer = io.BytesIO()
    #         image.save(buffer, format="JPEG", quality=70)
    #         image_bytes = buffer.getvalue()
    #         image_b64 = base64.b64encode(image_bytes).decode("utf-8")
    #         # data_url = f"data:image/jpeg;base64,{image_b64}"


    #         payload = {
    #             "model": "cpatonn/Qwen3-VL-4B-Instruct-AWQ-4bit",
    #             "messages": [
    #                 {
    #                     "role": "user",
    #                     "content": [
    #                         {"type": "text", "text": prompt},
    #                         {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}
    #                     ]
    #                 }
    #             ]
    #             }

    #         start_time = time.time()
    #         response = requests.post(vllm_url, json=payload, timeout=60)
    #         response.raise_for_status()
    #         output_text = response.json()['choices'][0]['message']['content']
            
    #         end_time = time.time()
            
    #         print(f"Inference Time: {end_time-start_time}")

    #         # Throttle inference (VERY important)
    #         #time.sleep(0.5)  # 2 FPS inference
    # except KeyboardInterrupt:
    #     pass
    # finally:
    #     cap.release()
