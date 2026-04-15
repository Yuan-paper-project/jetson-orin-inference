from nano_llm import NanoLLM, ChatHistory
from nano_llm.utils import ArgParser, load_prompts, print_table
from nano_llm.plugins import VideoSource

from jetson_utils import cudaMemcpy, cudaToNumpy
import time
import os
from datasets import Dataset, concatenate_datasets
from PIL import Image
import matplotlib.pyplot as plt



input_dir_test = "anomaly_truly_balanced-test.arrow"
input_dir_train = "anomaly_truly_balanced-train.arrow"
ds_1 = Dataset.from_file(input_dir_test)
ds_2 = Dataset.from_file(input_dir_train)
dataset = concatenate_datasets([ds_1, ds_2])
dataset = dataset.shuffle()
prompt = 'You are a vehicle that is currently driving. Based on what you see, is there an anomaly on the street? If yes output 1. If no output 0.'
print(prompt)


model = NanoLLM.from_pretrained(
    model = "liuhaotian/llava-v1.6-vicuna-7b", 
    api= "mlc",
    quantization= 'q4f16_ft', 
    max_context_len= '4096',                                                                             # Define context length 
    vision_api= '',                                                                                      # Use default vision api
    vision_model= '',                                                                                    # Use default vision model
    vision_scaling='',                                                                                   # Use default scaling
)

assert(model.has_vision)

chat_history = ChatHistory(model)

output = []
for item in dataset:
    img = item["image"]
    label = item["classification"]
    # print(label)
    # plt.imshow(img)
    # plt.axis("off")
    # plt.title(f"Label: {label}")
    # plt.show()
    
    chat_history.append('user', image=img)
    chat_history.append('user', prompt, use_cache=True)
    embedding, _ = chat_history.embed_chat()
    start_time = time.time()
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
    print(f"output: {output_text}, Ground Truth: {label}")
    chat_history.reset()

print("Writing results to output text ------------------------------------------------------------------------------")
output_dir = '/VLM/output/'
output_file = output_dir + 'output_image_SAVANT_LLaVA_q4f16_ctx4096.txt'
with open(output_file, 'w') as f:
    for output_generated in output:
        f.write(output_generated)


