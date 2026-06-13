import streamlit as st
from dotenv import load_dotenv
import tempfile
from pathlib import Path
from docling.document_converter import DocumentConverter


def get_pdf_text(pdf_docs):
    #text = ""
    documents = []
    converter = DocumentConverter()
    for pdf in pdf_docs:
        st.write(f"Processing {pdf.name}")

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp_file:

            tmp_file.write(pdf.getvalue())

            tmp_pdf_path = Path(tmp_file.name)
        st.write("Before Docling conversion")
        result = converter.convert(tmp_pdf_path)
        st.write("After Docling conversion")
        markdown_content = result.document.export_to_markdown()
        documents.append({
            "content": markdown_content,
            "metadata": {
                    "source": pdf.name,
                    "file_name": pdf.name,
                }
        })
        st.write(f"Finished processing {pdf.name}")
    return documents

# def get_pdf_text(pdf_docs):
#     text =""
#     for pdf in pdf_docs:
#         pdf_reader = PdfReader(pdf)
#         for page in pdf_reader.pages:
#             text += page.extract_text() 
#     return text


def get_text_chunks(raw_text):
    y

def main():
    load_dotenv()
    st.set_page_config(page_title = "Multimodal RAG PDF", page_icon=":books:")
    
    st.header("Multimodal RAG PDF :books:")
    st.text_input("Ask any Question about the PDF", placeholder="Type your question here...")  
    
    with st.sidebar:
        st.subheader("Upload PDF")
        pdf_docs = st.file_uploader("Choose a PDF file",accept_multiple_files=True)
        if st.button("Process"):
            with st.spinner("Processing..."):
               # get the text
                raw_text = get_pdf_text(pdf_docs)
                for doc in raw_text:
                    st.markdown(doc["content"][:5000])
                
               #get the text chunks
                #pdf_chunks = get_text_chunks(raw_text)
                    
               #create a vector store
               
               
if __name__ == '__main__':
    main()