import gradio as gr
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from deep_translator import GoogleTranslator
from gtts import gTTS
import tempfile
from datetime import datetime
from PIL import Image
import os
import warnings

# Suppress warnings and errors to prevent banners
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# Global storage
caption_history = []
processor = None
model = None

def load_models():
    """Load models with proper error handling"""
    global processor, model
    
    if processor is not None and model is not None:
        return True
    
    try:
        print("Loading BLIP model...")
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base", use_fast=False)
        model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base", dtype=torch.float32)
        print("✅ Models loaded successfully!")
        return True
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False

def generate_caption_batch(files, language, length="Medium"):
    """Process multiple images or single image"""
    if not load_models():
        return "Model loading failed. Please refresh the page.", None, "Model error"
    
    if not files:
        return "Please upload images", None, "No history yet"
    
    if isinstance(files, list):
        images = []
        for file in files:
            try:
                img = Image.open(file.name).convert('RGB')
                images.append(img)
            except Exception as e:
                print(f"Error loading image: {e}")
                continue
    else:
        images = [files.convert('RGB')] if files else []
    
    if not images:
        return "No valid images found", None, "No history yet"
    
    all_captions = []
    all_caption_texts = []
    
    for i, image in enumerate(images):
        try:
            caption, audio = process_single_image(image, language, i+1, length)
            all_captions.append(caption)
            caption_text = caption.split(':\n', 1)[1] if ':\n' in caption else caption
            all_caption_texts.append(f"Image {i+1}. {caption_text}")
        except Exception as e:
            print(f"Error processing image {i+1}: {e}")
            all_captions.append(f"Image {i+1}:\nError processing this image")
    
    combined_captions = "\n\n".join(all_captions)
    
    combined_audio = None
    if len(images) > 1 and all_caption_texts:
        try:
            full_text = ". ".join(all_caption_texts)
            audio_codes = {"English": "en", "Hindi": "hi", "Marathi": "mr"}
            tts = gTTS(text=full_text, lang=audio_codes[language], slow=False)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                tts.save(tmp.name)
                combined_audio = tmp.name
        except Exception as e:
            print(f"Audio generation error: {e}")
    elif len(images) == 1:
        try:
            _, combined_audio = process_single_image(images[0], language, 1, length)
        except:
            pass
    
    history_text = "\n\n".join([f"[{item['timestamp']}] {item['language']}:\n{item['caption'][:100]}..." for item in caption_history[-5:]])
    
    return combined_captions, combined_audio, history_text

def process_single_image(image, language, image_num, length="Medium"):
    """Process single image and return caption with audio"""
    try:
        inputs = processor(image, return_tensors="pt")
        
        length_map = {"Short": 50, "Medium": 100, "Detailed": 150}
        max_len = length_map.get(length, 100)
        
        with torch.no_grad():
            out = model.generate(**inputs, max_length=max_len, num_beams=5, do_sample=False, early_stopping=True)
        
        english_caption = processor.decode(out[0], skip_special_tokens=True)
        
        final_caption = english_caption
        if language != "English":
            lang_codes = {"Hindi": "hi", "Marathi": "mr"}
            try:
                translator = GoogleTranslator(source='en', target=lang_codes[language])
                final_caption = translator.translate(english_caption)
            except Exception as e:
                print(f"Translation error: {e}")
                final_caption = english_caption
        
        audio_codes = {"English": "en", "Hindi": "hi", "Marathi": "mr"}
        audio_file = None
        try:
            tts = gTTS(text=final_caption, lang=audio_codes[language], slow=False)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                tts.save(tmp.name)
                audio_file = tmp.name
        except Exception as e:
            print(f"TTS error: {e}")
        
        caption_history.append({
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "caption": final_caption,
            "language": language
        })
        
        return f"Image {image_num}:\n{final_caption}", audio_file
        
    except Exception as e:
        print(f"Caption generation error: {e}")
        return f"Image {image_num}:\nError generating caption", None

def clear_history():
    global caption_history
    caption_history = []
    return "No captions yet"

def download_captions():
    if not caption_history:
        return None
    content = "\n\n".join([f"[{item['timestamp']}] {item['language']}:\n{item['caption']}" for item in caption_history])
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt', encoding='utf-8') as f:
        f.write(f"Caption History - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n{content}")
        return f.name

# CSS with sidebar styling
css = """
.gradio-container {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%) !important;
    color: #f1f5f9 !important;
}
.gr-button-primary {
    background: linear-gradient(45deg, #3b82f6, #1d4ed8) !important;
    border: none !important;
    box-shadow: 0 4px 15px rgba(59, 130, 246, 0.3) !important;
}
.gr-button-secondary {
    background: rgba(71, 85, 105, 0.8) !important;
    border: 1px solid #475569 !important;
}
.sidebar {
    background: rgba(15, 23, 42, 0.9) !important;
    border-radius: 12px !important;
    padding: 20px !important;
}
"""

# Pre-load models
print("🚀 Initializing Multilingual Description AI...")
load_models()

# Create interface
with gr.Blocks(css=css, title="🌍 Multilingual Description AI") as iface:
    
    # Header
    gr.HTML("""
    <script>
    (function() {
        const url = new URL(window.location);
        if (url.search) {
            url.search = '';
            window.history.replaceState({}, document.title, url.toString());
        }
    })();
    </script>
    <div style="text-align: center; padding: 30px; background: rgba(15, 23, 42, 0.8); border-radius: 15px; margin-bottom: 20px;">
        <h1 style="font-size: 3em; margin-bottom: 15px; background: linear-gradient(45deg, #3b82f6, #8b5cf6); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
            🌍 Multilingual Description AI
        </h1>
        <p style="font-size: 1.3em; color: #94a3b8; margin: 0;">
            Upload an image and get captions in multiple languages with audio output
        </p>
    </div>
    """)
    
    # Main layout with sidebar
    with gr.Row():
        # Sidebar
        with gr.Column(scale=1, min_width=300, elem_classes="sidebar"):
            gr.Markdown("### ⚙️ Settings")
            
            language = gr.Dropdown(
                choices=["English", "Hindi", "Marathi"],
                value="English",
                label="🌍 Caption Language"
            )
            
            caption_length = gr.Dropdown(
                choices=["Short", "Medium", "Detailed"],
                value="Medium",
                label="📏 Caption Length"
            )
            
            gr.Markdown("### 📚 Caption History")
            history_display = gr.Textbox(
                label="Recent Captions",
                lines=8,
                value="No captions yet",
                interactive=False
            )
            
            with gr.Row():
                download_btn = gr.File(label="📥 Download History", visible=False)
                download_trigger = gr.Button("📥 Download", variant="secondary", size="sm")
                clear_btn = gr.Button("🗑️ Clear", variant="secondary", size="sm")
        
        # Main content area
        with gr.Column(scale=2):
            gr.Markdown("### 📸 Image Upload")
            
            with gr.Tabs():
                with gr.Tab("Single Image"):
                    single_image = gr.Image(
                        label="Drop your image here",
                        type="pil",
                        height=300
                    )
                
                with gr.Tab("Multiple Images"):
                    multi_images = gr.File(
                        label="Upload multiple images",
                        file_count="multiple",
                        file_types=["image"],
                        height=300
                    )
            
            submit_btn = gr.Button("✨ Generate Caption", variant="primary", size="lg")
            
            caption_output = gr.Textbox(
                label="📝 Generated Caption",
                lines=6,
                interactive=False
            )
            
            audio_output = gr.Audio(
                label="🎤 Audio Output",
                interactive=False
            )
    
    # Event handlers
    def update_history():
        if not caption_history:
            return "No captions yet"
        return "\n\n".join([f"[{item['timestamp']}] {item['language']}:\n{item['caption'][:100]}..." for item in caption_history[-5:]])
    
    submit_btn.click(
        fn=lambda s, m, l, cl: generate_caption_batch(s or m, l, cl),
        inputs=[single_image, multi_images, language, caption_length],
        outputs=[caption_output, audio_output, history_display]
    ).then(fn=update_history, outputs=[history_display])
    
    single_image.change(
        fn=lambda s, l, cl: generate_caption_batch(s, l, cl),
        inputs=[single_image, language, caption_length],
        outputs=[caption_output, audio_output, history_display]
    ).then(fn=update_history, outputs=[history_display])
    
    multi_images.change(
        fn=lambda m, l, cl: generate_caption_batch(m, l, cl),
        inputs=[multi_images, language, caption_length],
        outputs=[caption_output, audio_output, history_display]
    ).then(fn=update_history, outputs=[history_display])
    
    clear_btn.click(fn=clear_history, outputs=[history_display])
    download_trigger.click(fn=download_captions, outputs=[download_btn])

if __name__ == "__main__":
    iface.launch(
        server_name="0.0.0.0", 
        server_port=7860,
        show_error=False,
        quiet=True,
        share=False,
        show_api=False
    )
