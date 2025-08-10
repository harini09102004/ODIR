#AIzaSyC6fg4FYsMD0cwgAnOy3eYqcoBrx1p93bE
import streamlit as st
from PIL import Image
import pandas as pd
import google.generativeai as genai


genai.configure(api_key="AIzaSyC6fg4FYsMD0cwgAnOy3eYqcoBrx1p93bE")  
model = genai.GenerativeModel("gemini-2.5-flash")


st.set_page_config(page_title="Ocular Disease VQA App", layout="centered")

CSV_PATH = "archive/full_df.csv"

@st.cache_data
def load_csv():
    return pd.read_csv(CSV_PATH)

df = load_csv()

st.title("🧠 Vision-Language Diagnostic Support")

st.markdown("""
Upload a **fundus image** and type your question.
The AI will:
- Answer your question
- Provide a detailed diagnostic report
""")

uploaded_file = st.file_uploader("📤 Upload fundus image", type=["jpg", "jpeg", "png"])
image = None
csv_diag = None

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    selected_image = uploaded_file.name
    st.image(image, caption="Uploaded Fundus Image", use_column_width=True)

    matched_row = df[df['filename'].str.endswith(selected_image)]
    if not matched_row.empty:
        diag_info = matched_row.iloc[0].to_dict()
        left_diag = diag_info.get('Left-Diagnostic Keywords', '')
        right_diag = diag_info.get('Right-Diagnostic Keywords', '')

        if "right" in selected_image.lower():
            csv_diag = right_diag
        elif "left" in selected_image.lower():
            csv_diag = left_diag
        else:
            csv_diag = f"{left_diag}, {right_diag}"


    st.subheader("Ask a Question about the Image")
    user_question = st.text_input("Type your question here")

    if user_question:
        if csv_diag:
            prompt = f"""
            You are a retinal disease detection assistant.
            Analyze the uploaded fundus image.
            Dataset diagnostic: {csv_diag}

            User Question: {user_question}

            Provide:
            - A **direct answer** to the question
            - A **detailed report** containing:
                1. Observed features in the image
                2. Possible diseases
                3. Confidence level (low, medium, high)
                4. Suggested further diagnostic tests
            """
        else:
            prompt = f"""
            You are a retinal disease detection assistant.
            Analyze the uploaded fundus image.

            User Question: {user_question}

            Provide:
            - A **direct answer** to the question
            - A **detailed report** containing:
                1. Observed features in the image
                2. Possible diseases
                3. Confidence level (low, medium, high)
                4. Suggested further diagnostic tests
            """

        try:
            response = model.generate_content([prompt, image])
            st.markdown("### Answer to Your Question + Report")
            st.write(response.text)
        except Exception as e:
            st.error(f"Error from AI model: {e}")