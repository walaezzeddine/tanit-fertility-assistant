"""
TANIT: Multimodal Fertility Assistant - Lightweight Version
Gradio chatbot with graceful fallbacks
"""

import gradio as gr
import logging
import os
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create voice_recordings directory if it doesn't exist
VOICE_DIR = Path("voice_recordings")
VOICE_DIR.mkdir(exist_ok=True)

# Global state
conversation_history = []


def process_message(user_message: str) -> str:
    """Process user message and generate response."""
    if not user_message.strip():
        return "Please enter a message."
    
    # Add to history
    conversation_history.append({"role": "user", "content": user_message})
    
    # Simple fertility assistant responses (placeholder until models load)
    responses = {
        "fertility": "Fertility concerns are personal. Key factors include age, hormonal balance, lifestyle, and medical history. Consult a fertility specialist for personalized guidance.",
        "period": "Menstrual cycles typically last 21-35 days. Tracking your cycle helps identify patterns and optimal fertility windows.",
        "ovulation": "Ovulation typically occurs 14 days before your next period. Tracking signs like basal body temperature and cervical mucus helps identify your fertile window.",
        "pregnancy": "If trying to conceive, focus on: regular intercourse during fertile days (5 days before ovulation), healthy lifestyle, folic acid supplementation, and regular checkups.",
        "hormone": "Hormones like FSH, LH, and progesterone play crucial roles in fertility. Blood tests during specific cycle phases help evaluate hormonal balance.",
        "treatment": "Fertility treatments range from lifestyle changes and monitoring to medications (Clomid, FSH) and procedures (IUI, IVF). Consult a specialist to choose the right option.",
        "iui": "IUI (Intrauterine Insemination) places prepared sperm directly in the uterus during ovulation. Success rates depend on age, egg quality, and sperm parameters.",
        "ivf": "IVF (In Vitro Fertilization) involves egg retrieval, fertilization in lab, and embryo transfer. Typically 3-5 cycles may be needed. Consult clinics for success rates.",
        "pcos": "PCOS (Polycystic Ovary Syndrome) affects hormones and fertility. Management includes lifestyle changes, medications (Metformin), and monitoring. Many PCOS patients successfully conceive with treatment.",
        "endometriosis": "Endometriosis (tissue growth outside uterus) can affect fertility. Treatments include pain management, surgery, and assisted reproduction. Consult a specialist.",
    }
    
    # Simple keyword matching
    user_lower = user_message.lower()
    response = None
    
    for keyword, resp in responses.items():
        if keyword in user_lower:
            response = resp
            break
    
    # Default response
    if not response:
        response = """I'm here to provide fertility guidance. You can ask about:
• Ovulation and cycle tracking
• Fertility tests and hormone levels
• PCOS, endometriosis, and other conditions
• IUI, IVF, and fertility treatments
• Pregnancy planning and lifestyle tips

How can I help you today?"""
    
    conversation_history.append({"role": "assistant", "content": response})
    return response


# ============================================================================
# VOICE INPUT HANDLER
# ============================================================================


# ============================================================================
# GRADIO INTERFACE
# ============================================================================

def create_ui():
    """Create Gradio interface with gr.Interface - more stable."""
    
    def process_all_inputs(text_input, audio_input, image_input):
        """Process all multimodal inputs and return response."""
        status_list = []
        user_message = text_input if text_input else ""
        
        # Handle audio
        if audio_input is not None:
            try:
                # audio_input is a dict with 'data' key in Gradio 6
                if isinstance(audio_input, dict) and "data" in audio_input:
                    import numpy as np
                    sample_rate = audio_input.get("sample_rate", 16000)
                    audio_data = audio_input["data"]
                    # Save audio file
                    try:
                        import soundfile as sf
                    except:
                        import scipy.io.wavfile as wav
                        sf = None
                    
                    audio_file = VOICE_DIR / f"recording_{len(list(VOICE_DIR.glob('*')))+1}.wav"
                    if sf:
                        sf.write(str(audio_file), audio_data, sample_rate)
                    else:
                        wav.write(str(audio_file), sample_rate, audio_data.astype(np.int16))
                    status_list.append(f"🎤 Audio saved: {audio_file.name}")
                    user_message = user_message or "Audio input received"
                else:
                    status_list.append("🎤 Audio received")
                    user_message = user_message or "Audio input received"
            except Exception as e:
                logger.error(f"Audio error: {e}")
                status_list.append(f"⚠️ Audio error: {str(e)[:30]}")
        
        # Handle image
        image_note = ""
        if image_input is not None:
            status_list.append("📊 Image received")
            image_note = "\n\n[Medical image uploaded - ready for analysis]"
        
        # Get response
        response = process_message(user_message) if user_message else "Please enter a message or upload an image."
        
        # Add image note if present
        final_response = response + image_note
        
        # Status message
        status = " | ".join(status_list) if status_list else "✅ Complete"
        
        return final_response, status
    
    # Create interface with simple layout
    with gr.Blocks(title="TANIT Fertility Assistant") as demo:
        gr.Markdown("# 🌸 TANIT: Multimodal Fertility Assistant\n\n**Your personal fertility companion - Text, Voice, and Images**")
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📥 Input")
                text_in = gr.Textbox(
                    label="💬 Your Question",
                    placeholder="Ask about ovulation, fertility treatments, PCOS, etc.",
                    lines=3
                )
                audio_in = gr.Audio(
                    label="🎤 Voice Input",
                    sources=["microphone", "upload"],
                    type="numpy"
                )
                image_in = gr.Image(
                    label="📊 Medical Image",
                    type="pil",
                    sources=["upload"]
                )
            
            with gr.Column(scale=1):
                gr.Markdown("### 💬 Output")
                response_out = gr.Textbox(
                    label="Response",
                    interactive=False,
                    lines=8
                )
                status_out = gr.Textbox(
                    label="Status",
                    interactive=False,
                    lines=1,
                    value="Ready"
                )
        
        # Button row
        with gr.Row():
            submit_btn = gr.Button("✨ Get Guidance", variant="primary", size="lg")
            clear_btn = gr.Button("🔄 Clear", size="lg")
        
        # Click handlers - using direct function call, no complex routing
        submit_btn.click(
            process_all_inputs,
            inputs=[text_in, audio_in, image_in],
            outputs=[response_out, status_out],
            queue=False
        )
        
        # Simple clear function
        def clear_all():
            return "", None, None, "", "Ready"
        
        clear_btn.click(
            clear_all,
            outputs=[text_in, audio_in, image_in, response_out, status_out],
            queue=False
        )
        
        # Allow enter key
        text_in.submit(
            process_all_inputs,
            inputs=[text_in, audio_in, image_in],
            outputs=[response_out, status_out],
            queue=False
        )
    
    return demo
if __name__ == "__main__":
    logger.info("🚀 Starting TANIT Fertility Assistant...")
    logger.info("📍 Server running at http://127.0.0.1:7860")
    
    app = create_ui()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft()
    )
