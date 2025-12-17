import time
import logging
import os
from nano_llm import NanoLLM, ChatHistory, remove_special_tokens
from nano_llm.utils import ArgParser, load_prompts, wrap_text
from nano_llm.plugins import VideoSource, VideoOutput

from termcolor import cprint
from jetson_utils import cudaMemcpy, cudaToNumpy, cudaFont


prompts = ['Describe what is happening in the video.']



model = NanoLLM.from_pretrained(
    model = "Efficient-Large-Model/VILA-2.7b" # or use "Efficient-Large-Model/VILA1.5-3b"
)

assert(model.has_vision)
chat_history = ChatHistory(model, system_prompt = "Do not answer by listing")
chat_history.append(role='user', text='What is 2+2?')
logging.info(f"Warmup response:  '{model.generate(chat_history.embed_chat()[0], streaming=False)}'".replace('\n','\\n'))
chat_history.reset()


input_dir = '/VLM/videos'

output = []
for root, dirs, files in os.walk(input_dir):
    for filename in files:
        video_input = os.path.join(root, filename)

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
            
        video_source = VideoSource(video_input, cuda_stream = 0)
        video_source.add(on_video, threaded=False)
        video_source.start()

        while True:
            if last_image is None:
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
                    max_new_tokens=128,
                    # repetition_penalty=50.0,
                    temperature=0.7,
                    top_p=0.95,
                )

                end_time = time.time()
                inference_time = end_time - start_time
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
                
            if num_images >= 8:
                chat_history.reset()
                num_images = 0
                
            if video_source.eos:
                video_source.stream.Close()
                print("Writing results to output text ------------------------------------------------------------------------------")
                output_dir = '/VLM/output/'
                output_file = output_dir + 'output_video.txt'
                with open(output_file, 'a') as f:
                    for output_generated in output:
                        f.write(f"Output for video {filename} \n")
                        f.write(output_generated + "\n")
                        f.write(f"Inference time (s): {inference_time} \n")
                output = []
                break


