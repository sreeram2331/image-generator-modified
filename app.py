from flask import Flask, render_template, request, jsonify
from diffusers import StableDiffusionPipeline
import torch
import base64
from io import BytesIO
import time

app = Flask(__name__)

# Using a more reliable model that doesn't need special revisions
model_id = "runwayml/stable-diffusion-v1-5"
pipe = None

def load_model():
    global pipe
    if pipe is None:
        print("Loading model... (this may take several minutes and require ~5GB RAM)")
        start_time = time.time()
        
        # Simplified loading without fp16 specification
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float32,  # Changed from float16 to float32
            use_auth_token=False
        )
        
        # Enable memory optimizations
        try:
            pipe.enable_attention_slicing()
            pipe.enable_xformers_memory_efficient_attention()
        except:
            pass
        
        # Move to GPU if available, otherwise CPU
        device = "cuda" if torch.cuda.is_available() else "cpu"
        pipe = pipe.to(device)
        
        print(f"Model loaded in {time.time() - start_time:.2f} seconds on {device}")
    
    return pipe

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    try:
        prompt = request.form.get('prompt', '')
        steps = int(request.form.get('steps', 30))
        
        if not prompt:
            return jsonify({"error": "Please enter a prompt"}), 400
        
        if steps < 10 or steps > 50:
            return jsonify({"error": "Steps must be between 10 and 50"}), 400
        
        pipe = load_model()
        
        print(f"Generating image for prompt: {prompt}")
        start_time = time.time()
        
        # Generate image with negative prompts for better quality
        negative_prompt = "blurry, low quality, distorted, deformed, extra limbs"
        image = pipe(
            prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=steps,
            guidance_scale=7.5
        ).images[0]
        
        print(f"Image generated in {time.time() - start_time:.2f} seconds")
        
        # Convert image to base64
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        return jsonify({"image": img_str})
    
    except Exception as e:
        print(f"Error generating image: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Pre-load the model when starting the server
    load_model()
    app.run(debug=True)