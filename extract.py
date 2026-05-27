from pypdf import PdfReader
reader = PdfReader('Evaluation-1.pptx.pdf')
for page in reader.pages:
    print(page.extract_text())
