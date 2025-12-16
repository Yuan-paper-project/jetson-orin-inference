from nano_llm import NanoLLM, ChatHistory
from nano_llm.utils import ArgParser, load_prompts, print_table
from nano_llm.plugins import VideoSource

from jetson_utils import cudaMemcpy, cudaToNumpy
import time
import os


input_dir = '/VLM/images'
prompt = 'What do you see in the image? Do not list. Be fluid in your answer'
print(prompt)


model = NanoLLM.from_pretrained(
    model = "Efficient-Large-Model/VILA1.5-3b", 
    api= "mlc",
    quantization= 'q4f16_ft', 
    max_context_len= '256',                                                                              # Define context length 
    vision_api= '',                                                                                      # Use default vision api
    vision_model= '',                                                                                    # Use default vision model
    vision_scaling='',                                                                                   # Use default scaling
)

assert(model.has_vision)

chat_history = ChatHistory(model)

# video_input: str= 'images/*.jpg'                                                                         #'/dev/video0'
# video_source = VideoSource(video_input, cuda_stream=0, return_copy=False)

 
output = []
for root, dirs, files in os.walk(input_dir):
    for filename in files:
        img = os.path.join(root, filename)
        chat_history.append('user', image=img)
        chat_history.append('user', prompt, use_cache=True)
        embedding, _ = chat_history.embed_chat()

        reply = model.generate(
            embedding,
            kv_cache=chat_history.kv_cache,
            max_new_tokens=256,
        )

        output_text = ''
        for token in reply:
            if token != '</s>':
                output_text = output_text + token

            else:
                output_text = output_text + '\n'
        
        output.append(output_text)
        print(output_text)
        chat_history.reset()
        
output_dir = '/VLM/output/'
output_file = output_dir + 'output.txt'
with open(output_file, 'w') as f:
    for output_generated in output:
        f.write(output_generated)


