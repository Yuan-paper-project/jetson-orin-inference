import time
import os
from datasets import Dataset, concatenate_datasets
import requests
import cv2
import base64
from PIL import Image
import matplotlib.pyplot as plt
import io

def main():

    input_dir_test = "anomaly_truly_balanced-test.arrow"
    input_dir_train = "anomaly_truly_balanced-train.arrow"
    ds_1 = Dataset.from_file(input_dir_test)
    ds_2 = Dataset.from_file(input_dir_train)
    dataset = concatenate_datasets([ds_1, ds_2])
    dataset = dataset.shuffle()
    prompt = 'You are a vehicle that is currently driving. Based on what you see, is there an anomaly on the street? If yes output 1. If no output 0.'
    vllm_url = 'http://localhost:8000/v1/chat/completions'
    print(prompt)

    output = []
    for item in dataset:
        img = item["image"]
        label = item["classification"]


        buffer = img.convert("RGB")
        buffer = img.resize((512, 512))
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=70)
        image_bytes = buffer.getvalue()
        image_b64 = base64.b64encode(image_bytes).decode("utf-8")

        data_url = f"data:image/jpeg;base64,{image_b64}"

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
        
        output.append(output_text + "," + str(label) + "," + str(end_time-start_time) + "\n")
        print(f"output: {output_text}, Ground Truth: {label}, Inference Time:{end_time-start_time}")

    return output

if __name__ == "__main__":
    output = main()
    print("Writing results to output text ------------------------------------------------------------------------------")
    output_dir = '/home/orin-vlm/VLM/output/'
    output_file = output_dir + 'output_image_SAVANT_Qwen3-VL.txt'
    with open(output_file, 'w') as f:
        for output_generated in output:
            f.write(output_generated)
