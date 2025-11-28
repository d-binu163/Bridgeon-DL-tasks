import streamlit as st
import torch
from torchvision import transforms, models
from PIL import Image

@st.cache_resource
def load_model():
    model = models.resnet18(pretrained=True)
    model.eval()
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@st.cache_data
def load_classes():
    return ['tench', 'goldfish', 'great white shark', 'tiger shark', 'hammerhead',
            'electric ray', 'stingray', 'cock', 'hen', 'ostrich']

CLASSES = load_classes()

st.title("Image Classification")
st.write("Upload an image of any of the following animals to classify them: Tench, Goldfish, Great White Shark, Tiger Shark, Hammerhead, Electric Ray, Stringray, Cock, Hen, Ostrich")

uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_container_width=True)
    
    if st.button('Classify Image'):
        with st.spinner('Classifying...'):
            img_tensor = transform(image).unsqueeze(0)
            
            with torch.no_grad():
                output = model(img_tensor)
                probabilities = torch.nn.functional.softmax(output[0], dim=0)
                top5_prob, top5_idx = torch.topk(probabilities, 5)
            
            st.success('Process Complete')
            st.subheader("Top 5 Predictions:")
            
            for i, (idx, prob) in enumerate(zip(top5_idx, top5_prob), 1):
                class_name = CLASSES[idx] if idx < len(CLASSES) else f'Class {idx}'
                confidence = prob.item() * 100
                st.write(f"{i}. **{class_name}** - {confidence:.2f}%")
                st.progress(prob.item())

st.sidebar.title("About")
st.sidebar.info("This app uses a pretrained ResNet18 model to classify certain animal images, purely fo educational purposes.")
st.sidebar.write("**Model:** ResNet18")
st.sidebar.write("**Framework:** PyTorch")