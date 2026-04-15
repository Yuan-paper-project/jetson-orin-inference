import time
import os
from datasets import Dataset, concatenate_datasets
import requests
import cv2
import base64
from PIL import Image
import io
from vllm import LLM, SamplingParams

def main():

    llm = LLM(model="cpatonn/Qwen3-VL-4B-Instruct-AWQ-4bit", gpu_memory_utilization = 0.75)
    tokenizer = llm.get_tokenizer()
    messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text",
             "text": "You are a vehicle that is currently driving. Based on what you see, is there an anomaly on the street? If yes output 1. If no output 0."}
        ]
    }
    ]

    prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
    )

    input_dir_test = "anomaly_truly_balanced-test.arrow"
    input_dir_train = "anomaly_truly_balanced-train.arrow"
    ds_1 = Dataset.from_file(input_dir_test)
    ds_2 = Dataset.from_file(input_dir_train)
    dataset_complete = concatenate_datasets([ds_1, ds_2])
    dataset_complete = dataset_complete.shuffle()
    #dataset = dataset_complete[0:99]

    output = []
    for item in dataset_complete:
        img = item["image"]
        label = item["classification"]

        
        start_time = time.time()
        outputs = llm.generate({
                "prompt": prompt,
                "multi_modal_data": {"image": img},
            })
        end_time = time.time()
        
        for o in outputs:
            generated_text = o.outputs[0].text
            print(generated_text)
        
            output.append(generated_text + "," + str(label) + "," + str(end_time-start_time) + "\n")
            print(f"output: {generated_text}, Ground Truth: {label}, Inference Time:{end_time-start_time}")

    return output

if __name__ == "__main__":
    output = main()
    print("Writing results to output text ------------------------------------------------------------------------------")
    output_dir = '/home/orin-vlm/VLM/output/'
    output_file = output_dir + 'output_image_SAVANT_Qwen3-VL_vLLM_offline.txt'
    with open(output_file, 'w') as f:
        for output_generated in output:
            f.write(output_generated)
