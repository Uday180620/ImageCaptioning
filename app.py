import streamlit as st
import torch
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration

st.set_page_config(page_title="Multimodal GenAI", layout="centered")

st.title("🧠 Multimodal GenAI: Caption + Reasoning")

@st.cache_resource
def load_model():
    processor = Blip2Processor.from_pretrained("Salesforce/blip2-flan-t5-xl")
    model = Blip2ForConditionalGeneration.from_pretrained("Salesforce/blip2-flan-t5-xl")
    return processor, model

processor, model = load_model()

def caption_and_reason(image):
    prompt = "Describe this image."
    inputs = processor(images=image, text=prompt, return_tensors="pt")

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=40)

    caption = processor.decode(out[0], skip_special_tokens=True)

    q1 = "What objects are visible in this image?"
    inp1 = processor(images=image, text=q1, return_tensors="pt")
    o1 = model.generate(**inp1, max_new_tokens=40)
    objects = processor.decode(o1[0], skip_special_tokens=True)

    q2 = "What is happening in this image?"
    inp2 = processor(images=image, text=q2, return_tensors="pt")
    o2 = model.generate(**inp2, max_new_tokens=40)
    scene = processor.decode(o2[0], skip_special_tokens=True)

    reasoning = f"The image shows {objects}. It depicts {scene}. This supports the caption: '{caption}'."

    return caption, reasoning

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("Generate Caption and Reasoning"):
        caption, reasoning = caption_and_reason(image)
        st.subheader("Caption")
        st.write(caption)
        st.subheader("Reasoning")
        st.write(reasoning)
