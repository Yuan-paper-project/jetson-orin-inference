import time
import logging
import os
from nano_llm import NanoLLM, ChatHistory, remove_special_tokens
from nano_llm.utils import ArgParser, load_prompts, wrap_text
from nano_llm.plugins import VideoSource, VideoOutput

from termcolor import cprint
from jetson_utils import cudaMemcpy, cudaToNumpy, cudaFont, cudaDeviceSynchronize


prompts = ['Describe what is happening in the video. Dont list your answers']


model = NanoLLM.from_pretrained(
    model = "Efficient-Large-Model/VILA-2.7b" # or use "Efficient-Large-Model/VILA1.5-3b"
)

assert(model.has_vision)
chat_history = ChatHistory(model, system_prompt = "Do not answer by listing")
chat_history.append(role='user', text='What is 2+2?')
logging.info(f"Warmup response:  '{model.generate(chat_history.embed_chat()[0], streaming=False)}'".replace('\n','\\n'))
chat_history.reset()



chat_history = ChatHistory(model, system_prompt = "Do not answer by listing")

num_images = 0
last_image = None
last_text = ''

def on_video(image):
    try:
        global last_image
        last_image = cudaMemcpy(image)
          
    except:
        print("End of stream")       


video_source = VideoSource("/dev/video0")
video_source.add(on_video, threaded=False)
video_source.start()

output = []
starttime = time.time()
while True:
    #image = video_source.capture()
    #last_image = cudaMemcpy(image)
    # numpyimage = cudaToNumpy(last_image)
    if last_image == None:
        continue
    chat_history.append('user', text=f'Image {num_images + 1}:')
    chat_history.append('user', image=last_image)
    
    last_image = None
    num_images += 1

    for prompt in prompts:
        chat_history.append('user', prompt)
        embedding, _ = chat_history.embed_chat()
        
        print('>>', prompt)
        
        start_time = time.time()
        reply = model.generate(
            embedding,
            kv_cache=chat_history.kv_cache,
            max_new_tokens=1024,
            # repetition_penalty=10.0,
            temperature=0.7,
            top_p=0.95,
        )
        end_time = time.time()
        inference_time = end_time - start_time
        #print(f"Time for inference: {time.time() - startime}")
        output_text = ''
        for token in reply:
            if token != '</s>':
                output_text = output_text + token

            else:
                output_text = output_text + '\n'
        
        output.append(output_text)
        print(output_text)


        chat_history.append('bot', reply)
        chat_history.pop(2)
    print(num_images)
    if num_images >= 8:
        chat_history.reset()
        num_images = 0
        
    if video_source.eos or (time.time() - starttime) > 30:
        video_source.stream.Close()
        break

print("Writing results to output text ------------------------------------------------------------------------------")
output_dir = '/VLM/output/'
output_file = output_dir + 'output_livefeed.txt'
with open(output_file, 'w') as f:
    for output_generated in output:
        f.write(f"Inference time (s): {inference_time} \n")
        f.write(output_generated + "\n")
