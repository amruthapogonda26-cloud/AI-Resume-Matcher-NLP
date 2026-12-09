from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pypdf import PdfReader
from docx import Document
from io import BytesIO

app = Flask(__name__)


@app.route('/')
def home():
    return render_template('index.html', score=None, feedback=None)


def get_match_meaning(score):

    if score <= 30:
        return "Very Low - Resume does not match the job."

    elif score <= 50:
        return "Low / Below Average - Needs improvement."

    elif score <= 70:
        return "Medium / Average - Decent match."

    elif score <= 85:
        return "Good - Strong match."

    else:
        return "Excellent / Best - Highly optimized resume."


def extract_resume_text(file):

    filename = file.filename.lower()
    file_content = file.read()

    if filename.endswith('.pdf'):
        pdf = PdfReader(BytesIO(file_content))
        text = ""

        for page in pdf.pages:
            text += page.extract_text() or ""

        return text

    elif filename.endswith('.docx'):
        document = Document(BytesIO(file_content))

        text = "\n".join(
            paragraph.text for paragraph in document.paragraphs
        )

        return text

    return ""


@app.route('/match', methods=['POST'])
def match():

    job_description = request.form.get(
        'job_description', ''
    ).strip()

    resume_text = request.form.get(
        'resume', ''
    ).strip()

    resume_file = request.files.get('resume_file')

    if resume_file and resume_file.filename:

        if not resume_file.filename.lower().endswith(
            ('.pdf', '.docx')
        ):
            return "Please upload a PDF or DOCX file."

        try:
            resume_text = extract_resume_text(resume_file).strip()
            print("\n--- EXTRACTED RESUME TEXT ---")
            print(resume_text)
            print("--- END OF RESUME TEXT ---\n")

        except Exception:
            return "Unable to read this file. Please upload a valid PDF or DOCX."

    if not job_description or not resume_text:
        return "Please provide both a resume and job description."

    documents = [job_description, resume_text]

    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(documents)

    similarity = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:2]
    )

    match_score = similarity[0][0] * 100

    rounded_score = round(match_score, 2)

    feedback = get_match_meaning(rounded_score)

    return render_template(
        'index.html',
        score=rounded_score,
        feedback=feedback
    )


if __name__ == '__main__':
    app.run(debug=True)