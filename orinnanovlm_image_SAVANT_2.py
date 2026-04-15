from nano_llm import NanoLLM, ChatHistory
from nano_llm.utils import ArgParser, load_prompts, print_table
from nano_llm.plugins import VideoSource
from jetson_utils import cudaMemcpy, cudaToNumpy


import time
import os
from datasets import Dataset, concatenate_datasets
from PIL import Image
import matplotlib.pyplot as plt

model_name = "liuhaotian/llava-v1.6-vicuna-7b"
quantization = 'q0f16'

input_dir = "balanced.arrow"
ds = Dataset.from_file(input_dir)

prompt = 'You are a vehicle that is currently driving. Based on what you see, is there an anomaly on the street? If yes output 1. If no output 0.'
print(prompt)


model = NanoLLM.from_pretrained(
    model = model_name, 
    api= "hf",
    #quantization= quantization, 
    max_context_len= '4096',                                                                             # Define context length 
    vision_api= '',                                                                                      # Use default vision api
    vision_model= '',                                                                                    # Use default vision model
    vision_scaling='',                                                                                   # Use default scaling
)

assert(model.has_vision)

chat_history = ChatHistory(model)

output = []
for item in ds:
    img = item["image"]
    label = item["classification"]
    # print(label)
    # plt.imshow(img)
    # plt.axis("off")
    # plt.title(f"Label: {label}")
    # plt.show()


    start_time = time.time()

    chat_history.append('user', image=img)
    chat_history.append('user', prompt, use_cache=True)
    
    embedding, _ = chat_history.embed_chat()
    reply = model.generate(
        embedding,
        kv_cache=chat_history.kv_cache,
        max_new_tokens= 256,
    )

    end_time = time.time()

    output_text = ''
    for token in reply:
            if token != '</s>':
                output_text = output_text + token

            else:
                output_text = output_text
    
    output.append(output_text + "," + str(label) + "," + str(end_time-start_time) + "\n")
    print(f"output: {output_text}, Ground Truth: {label} Inference Time: {end_time-start_time}")

    chat_history.reset()

print("Writing results to output text ------------------------------------------------------------------------------")
output_dir = '/VLM/output/'
output_file = output_dir + "vicuna"+ "_" + "hf" + ".txt"
with open(output_file, 'w') as f:
    for output_generated in output:
        f.write(output_generated)


