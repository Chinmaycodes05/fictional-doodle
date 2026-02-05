import streamlit as st
import os
from PyPDF2 import PdfReader
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Question Generator",
    page_icon="📚",
    layout="wide"
)

# Custom CSS for dark mode styling
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    .main {
        background-color: #262730;
        padding: 2rem;
        border-radius: 0.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    h1, h2, h3 {
        color: #fafafa;
    }
    .stButton>button {
        background-color: #3b82f6;
        color: white;
        border-radius: 0.375rem;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: 500;
        transition: background-color 0.2s;
    }
    .stButton>button:hover {
        background-color: #2563eb;
    }
    .stSelectbox>div>div {
        background-color: #262730;
        color: #fafafa;
    }
    .stTextInput>div>div>input {
        background-color: #262730;
        color: #fafafa;
        border: 1px solid #4a5568;
    }
    .stFileUploader>div>div {
        background-color: #262730;
        border: 2px dashed #4a5568;
    }
    .stExpander {
        background-color: #262730;
        border: 1px solid #4a5568;
    }
    .stSidebar {
        background-color: #1a1d29;
    }
    .stMarkdown {
        color: #fafafa;
    }
    .stAlert {
        background-color: #262730;
        color: #fafafa;
    }
</style>
""", unsafe_allow_html=True)

def extract_text_from_pdf(uploaded_file):
    """Extracts text from a PDF file."""
    try:
        pdf_reader = PdfReader(uploaded_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return None

def generate_questions(client: Groq, text: str, num_questions: int, difficulty: str, question_type: str):
    """Generates questions using Groq API."""
    
    prompt = f"""
    Create {num_questions} {difficulty} level {question_type} questions based on the following text:
    
    "{text[:15000]}"  # Limit text to avoid token limits for now
    
    Format the output clearly. If asking for MCQs, provide the question, options, and the correct answer.
    """
    
    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful study assistant that generates exam questions from study material."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            # Using a versatile model
            model="llama-3.3-70b-versatile", 
            temperature=0.7,
            max_tokens=2048,
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Error generating questions: {e}"

def main():
    st.title("📚 AI Question Generator")
    st.write("Upload your study material (PDF) and let AI generate practice questions for you!")

    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")
        
        # API Key handling
        api_key = st.text_input("Enter Groq API Key", type="password", help="Get your key from console.groq.com")
        if not api_key:
            # Try to load from secrets or env
            try:
                if "GROQ_API_KEY" in st.secrets:
                    api_key = st.secrets["GROQ_API_KEY"]
            except (FileNotFoundError, Exception):
                pass

            if not api_key and os.getenv("GROQ_API_KEY"):
                api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            st.warning("Please provide a Groq API Key to proceed.")
            st.stop()
            
        st.divider()
        
        question_type = st.selectbox(
            "Question Type",
            ["Multiple Choice (MCQ)", "Short Answer", "True/False", "Mix"]
        )
        
        difficulty = st.select_slider(
            "Difficulty Level",
            options=["Easy", "Medium", "Hard"]
        )
        
        num_questions = st.slider(
            "Number of Questions",
            min_value=1,
            max_value=20,
            value=5
        )

    # Main content area
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file is not None:
        with st.spinner("Extracting text from PDF..."):
            text = extract_text_from_pdf(uploaded_file)
            
        if text:
            st.success("Text extracted successfully!")
            
            with st.expander("View extracted text (preview)"):
                st.write(text[:1000] + "..." if len(text) > 1000 else text)
            
            if st.button("Generate Questions", type="primary"):
                client = Groq(api_key=api_key)
                
                with st.spinner("Generating questions... This may take a moment."):
                    questions = generate_questions(client, text, num_questions, difficulty, question_type)
                    
                st.markdown("### Generated Questions")
                st.markdown(questions)
                
                # Optional: Add download button for results
                st.download_button(
                    label="Download Questions",
                    data=questions,
                    file_name="study_questions.txt",
                    mime="text/plain"
                )

if __name__ == "__main__":
    main()
