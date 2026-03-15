import os
import re
import urllib
import base64
import pandas as pd
import pdfplumber
import streamlit as st
from sqlalchemy import create_engine, text
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
import hashlib
from pdf2image import convert_from_path
import pytesseract
import docx
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import matplotlib.pyplot as plt
from collections import Counter

nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)

st.set_page_config(
    page_title="Skill Gap Analysis Portal",
    layout="wide"
)

BASE_DIR = r"C:\Users\DELL\Desktop\main_internship_project"
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
OTHER_FOLDER = os.path.join(BASE_DIR, "other")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OTHER_FOLDER, exist_ok=True)
POPPLER_PATH = r"C:\Program Files\poppler-24.02.0\Library\bin"

connection_string = (
    "DRIVER={ODBC Driver 18 for SQL Server};"
    "SERVER=KAJU\\SQLEXPRESS;"
    "DATABASE=jd_user;"
    "Trusted_Connection=yes;"
    "Encrypt=no;"
    "TrustServerCertificate=yes;"
)
params = urllib.parse.quote_plus(connection_string)
engine = create_engine(f"mssql+pyodbc:///?odbc_connect={params}")


@st.cache_resource
def load_model():
    try:
        return SentenceTransformer("multi-qa-mpnet-base-dot-v1")
    except Exception:
        return None

model = load_model()

USE_SPACY = True
try:
    import spacy
    try:
        nlp_spacy = spacy.load("en_core_web_sm")
    except OSError:
        spacy.cli.download("en_core_web_sm")
        nlp_spacy = spacy.load("en_core_web_sm")
except Exception:
    USE_SPACY = False
    nlp_spacy = None


JOB_KEYWORDS = [
    "developer", "engineer", "manager", "analyst", "consultant", "specialist", "lead", "qa", "intern",
    "architect", "scientist", "full stack", "full-stack", "sde", "software", "data scientist",
    "data engineer", "data analyst", "product manager", "program manager"
]

TECH_KEYWORDS = [
    "python", "java", "c++", "c#", "sql", "postgres", "postgresql", "mysql", "sqlite", "mongodb", "nosql",
    "javascript", "typescript", "html", "css", "php", "ruby", "go", "rust", "scala", "perl", "swift", "kotlin",
    "r", "matlab", "sas", "machine learning", "deep learning", "nlp", "natural language processing", "tensorflow",
    "pytorch", "keras", "scikit-learn", "sklearn", "pandas", "numpy", "spark", "spark sql", "hadoop", "hive",
    "aws", "azure", "gcp", "google cloud", "git", "docker", "kubernetes", "kubectl", "helm", "ansible", "terraform",
    "flask", "fastapi", "django", "spring", "springboot", "node.js", "nodejs", "express", "react", "reactjs",
    "angular", "vue", "svelte", "graphql", "rest api", "restful", "microservices", "ci/cd", "jenkins",
    "gitlab", "github actions", "devops", "linux", "unix", "bash", "shell", "powershell",
    "webpack", "babel", "parcel", "maven", "gradle", "cargo", "composer",
    "pytest", "jest", "mocha", "selenium", "automation testing", "junit",
    "rabbitmq", "kafka", "redis", "memcached", "elasticsearch", "elastic", "logstash",
    "airflow", "mlops", "onnx", "openai", "gpt", "huggingface", "transformers",
    "rest", "soap", "oauth", "jwt", "ssl", "tls",
    "ci/cd", "monitoring", "prometheus", "grafana",
    "pip", "conda", "virtualenv", "apt", "yum"
]

SOFT_SKILLS = [
    "communication", "leadership", "teamwork", "problem solving", "adaptability", "time management",
    "creativity", "critical thinking", "collaboration", "negotiation", "interpersonal", "analytical"
]

JOB_TYPES = ["full-time", "part-time", "internship", "contract", "temporary", "freelance", "remote", "hybrid"]


def normalize_text(text):
    if text is None:
        return ""
    replacements = {"â€¢": " ", "â€“": "-", "â€”": "-", "â€˜": "'", "â€™": "'", "â€œ": '"', "Â": " "}

    for bad, good in replacements.items():
        text = text.replace(bad, good)

    text = re.sub(r"[\x00-\x1F\x7F-\x9F]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def remove_boilerplate(text):
    if not text:
        return ""
    patterns = [
        r"asks you to pay any kind of fee.*?Unstop does not charge any fee.*?(?=Additional Information|Important|$)",
        r"Additional Information Job Location.*?(?=of|$)",
        r"Important dates & deadlines",
    ]
    for p in patterns:
        text = re.sub(p, "", text, flags=re.DOTALL | re.IGNORECASE)
    return text


def clean_ocr_text(text):
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = text.replace("-\n", "")
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text


def extract_text_from_pdf(filepath):
    jd_text = ""
    try:
        with pdfplumber.open(filepath) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    jd_text += page_text + "\n"
    except Exception:
        pass

    if len(jd_text.strip()) < 100:
        try:
            images = convert_from_path(filepath, poppler_path=POPPLER_PATH, dpi=300)
            ocr_pages = []
            for img in images:
                ocr = pytesseract.image_to_string(img)
                ocr_pages.append(ocr)
            ocr_text = "\n".join(ocr_pages)
            ocr_text = clean_ocr_text(ocr_text)
            if ocr_text.strip():
                jd_text = ocr_text
        except Exception:
            pass

    jd_text = re.sub(r"(?<!\n)\n(?!\n)", " ", jd_text)
    jd_text = normalize_text(remove_boilerplate(jd_text))
    return jd_text


def extract_text_from_docx(filepath):
    try:
        doc = docx.Document(filepath)
        content = "\n".join(para.text for para in doc.paragraphs)
        return normalize_text(remove_boilerplate(content))
    except Exception:
        return ""


def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    words = nltk.word_tokenize(text)
    words = [w for w in words if w.isalpha()]
    words = [w.lower() for w in words if w.lower() not in stopwords.words("english")]
    lemmatizer = WordNetLemmatizer()
    return " ".join([lemmatizer.lemmatize(w) for w in words])


def extract_section(text, section_headings, max_chars=500):
    for h in section_headings:
        pattern = rf"({h})\s*[:\-\n]\s*(.+?)\n\s*\n"
        m = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if m:
            s = m.group(2).strip()
            return s[:max_chars]

        pattern2 = rf"{h}\s*[:\-\n]\s*(.+)"
        m2 = re.search(pattern2, text, flags=re.IGNORECASE | re.DOTALL)
        if m2:
            return m2.group(1)[:max_chars]
    return ""


def extract_job_company_location(text):
    job, company, location = "", "", ""
    try:
        if USE_SPACY and nlp_spacy:
            doc = nlp_spacy(text[:4000])
            for ent in doc.ents:
                if ent.label_ == "ORG" and not company:
                    company = ent.text.strip()

                if ent.label_ in ("GPE", "LOC") and not location:
                    location = ent.text.strip()
    except Exception:
        pass

    lines = [l.strip() for l in text.split("\n") if l.strip()]
    for line in lines[:40]:
        if any(kw in line.lower() for kw in JOB_KEYWORDS) and len(line) < 120:
            job = line.strip()

            break
    return job or "Not Found", company or "Not Found", location or "Not Found"


def extract_experience(text):
    matches = re.findall(r"\d+\+?\s*years?\s+(?:of\s+)?experience", text, re.IGNORECASE)

    if not matches:
        matches = re.findall(r"\d+\s*-\s*\d+\s*years|\d+\s*years?", text, re.IGNORECASE)

    return ", ".join(sorted(set(matches))) if matches else "Not specified"


def extract_education(text):
    section = extract_section(
        text,
        ["Education", "Qualifications", "Minimum Qualifications", "Academic Qualifications"],
        max_chars=800
    )
    candidates = []
    pattern_degrees = re.compile(
        r"\b(Bachelor(?:'s)?|Master(?:'s)?|B\.?Tech|M\.?Tech|MBA|B\.?Sc|M\.?Sc|Ph\.?D|BE|ME|BCA|MCA)\b",
        re.IGNORECASE
    )
    if section:
        for m in pattern_degrees.finditer(section):
            candidates.append(m.group(0))

    else:
        for m in pattern_degrees.finditer(text):
            start = max(0, m.start() - 100)
            context = text[start:m.end()+100]
            if re.search(
                r"\b(degree|education|qualification|required|graduate|graduates)\b",
                context,
                re.IGNORECASE
            ):
                candidates.append(m.group(0))
    return ", ".join(sorted(set(candidates), key=str.lower)) if candidates else "Not specified"


def extract_skills(text):
    skills_section = extract_section(
        text,
        ["Skills", "Technical Skills", "Requirements", "Key Skills", "Required Skills",
         "Responsibilities", "What you'll do"],
        max_chars=3000
    )
    found = set()
    search_texts = []
    if skills_section:
        search_texts.append(skills_section)
    search_texts.append(text[:40000])

    token_patterns = []
    for kw in TECH_KEYWORDS + SOFT_SKILLS:
        token_patterns.append((kw, re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE)))

    for txt in search_texts:
        for kw, pat in token_patterns:
            m = pat.search(txt)
            if m:
                if txt is search_texts[-1] and not skills_section:
                    start = max(0, m.start() - 80)
                    end = m.end() + 80
                    context = txt[start:end]

                    if not re.search(
                        r"\b(skill|skills|experience|knowledge|familiar|proficient|required|preferred|must have|responsible|responsibility)\b",
                        context, re.IGNORECASE
                    ):
                        continue

                start = max(0, m.start() - 80)
                end = m.end() + 80
                context = txt[start:end]

                if re.search(r"\b(cert|certificate|certified|certification|licensed)\b", context, re.IGNORECASE) \
                        and kw.lower() not in ["aws", "gcp", "azure", "openai", "gpt", "docker", "kubernetes"]:
                    continue

                found.add(kw.lower())

        if skills_section and found:
            break

    normalized = set()
    for token in found:
        t = token.strip()
        normalized.add(t)

    if not normalized:
        lower_text = text.lower()
        for kw in TECH_KEYWORDS + SOFT_SKILLS:
            if kw.lower() in lower_text:
                normalized.add(kw.lower())

    return ", ".join(sorted(normalized)) if normalized else ""


def extract_soft_skills(text):
    found = [
        kw for kw in SOFT_SKILLS
        if re.search(rf"\b{re.escape(kw)}\b", text, re.IGNORECASE)
    ]
    return ", ".join(sorted(set(found))) if found else ""


def extract_job_type(text):
    found = [
        jt for jt in JOB_TYPES
        if re.search(rf"\b{re.escape(jt)}\b", text, re.IGNORECASE)
    ]
    return ", ".join(sorted(set(found))) if found else "Not specified"


def extract_salary_range(text):
    matches = re.findall(
        r"(?:₹|\$|Rs\.? )\s?[\d,]+(?:\s*(?:LPA|per\s*annum|/year|/month|k|K))?",
        text,
        re.IGNORECASE
    )
    if not matches:
        return "Not specified"

    nums = []
    for m in matches:
        cleaned = re.sub(r"[^\d]", "", m)
        if cleaned:
            try:
                nums.append(int(cleaned))
            except ValueError:
                pass

    return f"{min(nums)} - {max(nums)}" if nums else "Not specified"


def preprocess_skills(skill_str):
    if not skill_str:
        return []

    raw_skills = re.split(r"[;,]", str(skill_str))
    normalized = [s.strip().lower() for s in raw_skills if s and s.strip()]
    filtered = [
        s for s in normalized
        if not re.search(
            r"\b(cert|certificate|certified|certification|licensed)\b",
            s,
            re.IGNORECASE
        )
    ]
    return list(dict.fromkeys(filtered))


def get_weight(skill, weights):
    return weights.get(skill.lower(), 0.0)


@st.cache_data
def load_jd_data():
    try:
        df = pd.read_sql("SELECT * FROM jd_data", con=engine)
        return df
    except Exception:
        return pd.DataFrame()


def process_jd_files(jd_files, overwrite=False):
    messages = []
    try:
        existing = pd.read_sql("SELECT Filename FROM jd_data", con=engine)["Filename"].tolist()
    except Exception:
        existing = []

    records = []
    for jd_file in jd_files:
        dest_path = os.path.join(OTHER_FOLDER, jd_file.name)
        with open(dest_path, "wb") as f:
            f.write(jd_file.getbuffer())

        if jd_file.name in existing and not overwrite:
            messages.append((jd_file.name, "exists"))
            continue

        if jd_file.name in existing and overwrite:
            try:
                with engine.begin() as conn:
                    conn.execute(text("DELETE FROM jd_data WHERE Filename = :fn"), {"fn": jd_file.name})
                messages.append((jd_file.name, "overwritten"))
            except Exception as e:
                messages.append((jd_file.name, f"error_deleting_existing: {repr(e)}"))

        if jd_file.name.lower().endswith(".pdf"):
            jd_text = extract_text_from_pdf(dest_path)
        else:
            jd_text = extract_text_from_docx(dest_path)

        if not jd_text.strip():
            messages.append((jd_file.name, "no_text"))
            continue

        job_role, company, location = extract_job_company_location(jd_text)
        experience = extract_experience(jd_text)
        tech_sk = extract_skills(jd_text)
        soft_sk = extract_soft_skills(jd_text)
        education = extract_education(jd_text)
        job_type = extract_job_type(jd_text)
        salary_range = extract_salary_range(jd_text)

        combined = []
        if tech_sk:
            combined.extend([s.strip() for s in re.split(r"[,;]", tech_sk) if s.strip()])
        if soft_sk:
            combined.extend([s.strip() for s in re.split(r"[,;]", soft_sk) if s.strip()])

        combined = [
            c for c in combined
            if not re.search(
                r"\b(cert|certificate|certified|certification|licensed)\b",
                c,
                re.IGNORECASE
            )
        ]

        combined_skills_str = "; ".join(sorted(set(combined))) if combined else ""
        description = " ".join(jd_text.split("\n")[:8])

        rec = {
            "Filename": jd_file.name,
            "Company": company or "Not Found",
            "Job Title": job_role or "Not Found",
            "Location": location or "Not Found",
            "Experience": experience or "Not specified",
            "Skills": combined_skills_str,
            "Education": education or "Not specified",
            "Job Type": job_type or "Not specified",
            "Salary Range": salary_range or "Not specified",
            "Description": description,
        }

        records.append(rec)
        messages.append((jd_file.name, "processed"))

    if records:
        df = pd.DataFrame(records)[[
            "Filename", "Company", "Job Title", "Location", "Experience",
            "Skills", "Education", "Job Type", "Salary Range", "Description"
        ]]

        try:
            df.to_sql("jd_data", con=engine, if_exists="append", index=False)
            messages.append(("bulk_insert", f"{len(df)} inserted"))
        except Exception as e:
            messages.append(("bulk_insert_error", str(e)))

    return messages


def save_analysis_to_sql(user_name, user_skills, match_df):
    try:
        conn = engine.raw_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("DELETE FROM user_skill_gap_analysis WHERE user_name = ?", (user_name,))
        except Exception:
            pass

        insert_query = """
        INSERT INTO user_skill_gap_analysis (
            user_name, user_skills, filename, jd_skills,
            matched_skills, missing_skills, improvement_suggestions
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """

        for _, row in match_df.iterrows():
            filename = row.get("Filename", "") or row.get("File", "")
            jd_skills_val = row.get("JD Skills", "") or row.get("JD_Skills", "") or row.get("Skills", "") or row.get("jd_skills", "")
            matched_skills = row.get("Matched Skills", "")
            missing_skills = row.get("Missing Skills", "")
            suggestions = row.get("Improvement Suggestions", "") or row.get("improvement_suggestions", "")

            cursor.execute(
                insert_query,
                (user_name, user_skills, filename, jd_skills_val, matched_skills, missing_skills, suggestions)
            )

        conn.commit()
        cursor.close()
        conn.close()
        st.success("Analysis saved successfully to SQL Server (previous entries for this user were replaced).")

    except Exception as e:
        st.error(f"Error saving analysis to SQL: {e}")


st.markdown("<h1 style='text-align:center;'>Skill Gap Analysis Portal</h1>", unsafe_allow_html=True)

page = st.sidebar.selectbox(
    "Navigate to",
    options=["Home", "Upload JD", "User Skill Analysis"],
    index=0
)

if page == "Home":
    st.markdown("<br><br><br><br>", unsafe_allow_html=True)

    st.markdown("""
    The Skill Gap Analysis Portal helps users identify the difference between their current skill set and the skills required for desired job roles. <br>
    It analyzes uploaded resumes or job descriptions using advanced NLP and machine learning models, 
    providing actionable insights and personalized recommendations to bridge the gap.
    """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)

    st.markdown("""
    The main purpose of this system is to analyze skills gap for users and trending jobs for users based on aspect such as job role, experience, etc.<br>
    It extracts data from job descriptions and compare user’s skills, find gaps where learning is needed and suggest improvement based on trending jobs. <br>
    The system also checks similarity and how accurately it matches skills using a confusion matrix and popular skills in job market.<br>
    Finally, it helps to visualize job trends so student can plan their careers based on skills and other related data.
    """, unsafe_allow_html=True)

elif page == "Upload JD":
    st.header("Upload Job Descriptions")
    st.info("Upload JD PDFs/DOCX. Processed JDs will be stored in the database and are used for skill analysis.")

    jd_files = st.file_uploader(
        "Upload JD PDFs/DOCX (Multiple allowed)", type=["pdf", "docx"], accept_multiple_files=True, key="uploader"
    )

    overlap_count, overlap_names = 0, []
    try:
        existing_names = pd.read_sql("SELECT Filename FROM jd_data", con=engine)["Filename"].tolist()
    except Exception:
        existing_names = []

    overwrite = False

    if jd_files:
        for f in jd_files:
            if f.name in existing_names:
                overlap_count += 1
                overlap_names.append(f.name)
            overwrite = False

            if overlap_count:
                st.warning(f"{overlap_count} uploaded file(s) already exist: {', '.join(overlap_names)}")

                overwrite_choice = st.selectbox(
                    "Select an action for existing files:",
                    ["Keep existing (default)", "Overwrite existing"],
                    index=0
                )

                overwrite = (overwrite_choice == "Overwrite existing")

    if st.button("Save & Extract Job Descriptions", type="primary"):
        if not jd_files:
            st.warning("Please upload at least one JD file.")

        else:
            with st.spinner("Processing files... Please wait."):
                messages = process_jd_files(jd_files, overwrite=overwrite)

            for fn, status in messages:
                st.info(f"{fn}: {status}")


    st.subheader("Top 10 Trending Skills")
    jd_df = load_jd_data()
    try:
        if jd_df is not None and not jd_df.empty and "Skills" in jd_df.columns:
            all_skills_raw = ";".join(jd_df["Skills"].dropna().astype(str))
            skills_tokens = [s.strip().lower() for s in re.split(r"[;,]", all_skills_raw) if s and s.strip()]
            tech_counts = Counter([s for s in skills_tokens if s in TECH_KEYWORDS])
            soft_counts = Counter([s for s in skills_tokens if s in SOFT_SKILLS])
            combined_scores = {}

            for skill, count in tech_counts.items():
                combined_scores[skill] = combined_scores.get(skill, 0) + count * 0.7
            for skill, count in soft_counts.items():
                combined_scores[skill] = combined_scores.get(skill, 0) + count * 0.3

            other_skills = [s for s in skills_tokens if s not in TECH_KEYWORDS and s not in SOFT_SKILLS]
            for s in other_skills:
                combined_scores[s] = combined_scores.get(s, 0) + 0.5

            top10 = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:10]

            if top10:
                skill_names, skill_scores = zip(*top10)
                total_score = sum(skill_scores) if sum(skill_scores) > 0 else 1.0
                skill_percentages = [round((score / total_score) * 100, 2) for score in skill_scores]

                fig, ax = plt.subplots(figsize=(12, 5))
                bars = ax.bar(skill_names, skill_percentages)

                for bar, pct in zip(bars, skill_percentages):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.6,
                        f"{pct}%",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        fontweight="bold"
                    )

                ax.set_title("Trending Skills (Weighted %)", fontsize=16, weight="bold")
                ax.set_ylabel("Skill Popularity (%)", fontsize=14)
                plt.xticks(rotation=45, ha="right", fontsize=12)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            else:
                st.info("No trending skills to show.")

        else:
            st.info("No JD data available for visualization.")

    except Exception as e:
        st.warning(f"Visualization error: {e}")

else:
    jd_df = load_jd_data()

    st.markdown('<h2 style="font-weight:bold; font-size:1.8rem; margin-bottom: 25px;">Enter Your Basic Details</h2>',
                unsafe_allow_html=True)

    with st.container():
        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown('<h4 style="color:#0b3a67; font-weight:600;">Enter Your Name</h4>', unsafe_allow_html=True)
            user_name = st.text_input(
                "Enter your name",
                key="name_input",
                placeholder="Enter your name (eg Kia Patel)",
                label_visibility="collapsed"
            )

        with col2:
            st.markdown('<h4 style="color:#0b3a67; font-weight:600;">Enter Your Skills</h4>',
                        unsafe_allow_html=True)
            user_skills_input = st.text_input(
                "Enter your skills",
                key="skills_input",
                placeholder="Enter skills (eg Python, SQL, Deep Learning,etc)",
                label_visibility="collapsed"
            )

    st.markdown('<h2 style="font-weight:bold; font-size:1.8rem; margin-top: 45px; margin-bottom: 25px;">'
                'Filter Job Descriptions</h2>', unsafe_allow_html=True)
    st.markdown('<p style="color:#445c72;">Select criteria to find the most relevant job descriptions for your skills.</p>',
                unsafe_allow_html=True)

    locs = jd_df["Location"].dropna().unique().tolist() if (jd_df is not None and "Location" in jd_df.columns) else []
    jtypes = jd_df["Job Type"].dropna().unique().tolist() if (jd_df is not None and "Job Type" in jd_df.columns) else []
    exps = jd_df["Experience"].dropna().unique().tolist() if (jd_df is not None and "Experience" in jd_df.columns) else []

    col3, col4, col5 = st.columns(3)
    with col3:
        st.markdown('<h4 style="color:#0b3a67; font-weight:600;">Select Location</h4>', unsafe_allow_html=True)
        selected_locs = st.multiselect("Choose locations", options=sorted(locs), default=[], key="loc_select",
                                       label_visibility="collapsed")

    with col4:
        st.markdown('<h4 style="color:#0b3a67; font-weight:600;">Select Job Type</h4>', unsafe_allow_html=True)
        selected_jtypes = st.multiselect("Choose job types", options=sorted(jtypes), default=[], key="jobtype_select",
                                         label_visibility="collapsed")

    with col5:
        st.markdown('<h4 style="color:#0b3a67; font-weight:600;">Select Experience</h4>', unsafe_allow_html=True)
        selected_exps = st.multiselect("Choose experience levels", options=sorted(exps), default=[], key="exp_select",
                                       label_visibility="collapsed")

    st.markdown('<div style="text-align:center; margin-top:30px;">', unsafe_allow_html=True)
    analyze_button = st.button(" Analyze My Skills", type="primary")
    st.markdown('</div>', unsafe_allow_html=True)

    if analyze_button:
        if not user_name or not user_skills_input:
            st.warning("Please enter both your name and skills to continue.")

        else:
            user_skills = [s.strip().lower() for s in re.split(r"[;,]\s*", user_skills_input) if s.strip()]
            user_skills = list(dict.fromkeys(user_skills))

            filtered = jd_df.copy() if jd_df is not None else pd.DataFrame()

            if selected_locs:
                if "Location" in filtered.columns:
                    filtered = filtered[filtered["Location"].isin(selected_locs)]

            if selected_jtypes:
                if "Job Type" in filtered.columns:
                    filtered = filtered[filtered["Job Type"].isin(selected_jtypes)]

            if selected_exps:
                if "Experience" in filtered.columns:
                    mask = filtered["Experience"].apply(
                        lambda x: any(sel.lower() in str(x).lower() for sel in selected_exps)
                    )
                    filtered = filtered[mask]

            try:
                corpus = jd_df["Skills"].fillna("").astype(str)
                vectorizer = TfidfVectorizer(tokenizer=lambda x: re.split(r"[;,]\s*", x), lowercase=True)
                tfidf_matrix = vectorizer.fit_transform(corpus)
                feature_names = vectorizer.get_feature_names_out()
                global_scores = tfidf_matrix.toarray().sum(axis=0)
                global_weights = dict(zip(feature_names, global_scores))

            except Exception:
                global_weights = {}

            reports = []

            for _, jd_row in filtered.iterrows():
                jd_filename = jd_row.get("Filename", "")
                jd_skills_list = preprocess_skills(jd_row.get("Skills", ""))

                if not jd_skills_list:
                    continue

                matched = set([s for s in jd_skills_list if s in user_skills])

                if not matched:
                    continue

                missing = [s for s in jd_skills_list if s not in matched]

                if global_weights:
                    missing_scored = []
                    for s in missing:
                        key = s.lower()
                        val = global_weights.get(key, 0.0)
                        missing_scored.append((s, val))

                    missing_scored.sort(key=lambda x: x[1], reverse=True)
                    improvement_suggestions = [s for s, _ in missing_scored[:3]]

                else:
                    improvement_suggestions = missing[:3]

                reports.append({
                    "Filename": jd_filename,
                    "JD Skills": "; ".join(jd_skills_list),
                    "Matched Skills": "; ".join(sorted(matched)) if matched else "",
                    "Missing Skills": "; ".join(sorted(missing)) if missing else "",
                    "Improvement Suggestions": "; ".join(improvement_suggestions) if improvement_suggestions else "",
                    "Description": jd_row.get("Description", ""),
                })

            match_count = len(reports)
            st.markdown(f'<h3 style="margin-top:30px;">Matched JDs : {match_count}</h3>', unsafe_allow_html=True)

            if match_count == 0:
                st.info("No matching JDs for your skills and filters!")

            else:
                for r in reports:
                    filename = r["Filename"]
                    desc_text = r.get("Description", "") or ""
                    desc_preview = "\n".join(desc_text.splitlines()[:3])

                    if len(desc_text.splitlines()) > 3:
                        desc_preview += "\n... (View full JD below)"

                    with st.expander(filename):

                        st.markdown(f'<p style="color:#7DF9FF; font-weight:600; margin-bottom:6px;">Matching Skills:</p>', unsafe_allow_html=True)
                        st.markdown(f'<p style="color:#000000; margin-top:0.1rem;">{r["Matched Skills"] or "None"}</p>', unsafe_allow_html=True)

                        st.markdown(f'<p style="color:#7DF9FF; font-weight:600; margin-bottom:6px;">Missing Skills:</p>', unsafe_allow_html=True)
                        st.markdown(f'<p style="color:#000000;">{r["Missing Skills"] or "None"}</p>', unsafe_allow_html=True)

                        jd_skill_list = [s.strip() for s in r["JD Skills"].split(";") if s.strip()]
                        matched_list = [s.strip() for s in r["Matched Skills"].split(";") if s.strip()]
                        match_pct = (len(matched_list) / len(jd_skill_list) * 100) if jd_skill_list else 0.0

                        st.markdown(f'<p style="color:#7DF9FF; font-weight:600; margin-bottom:6px;">Match Percent:</p>', unsafe_allow_html=True)
                        st.markdown(f'<p style="color:#000000;">{round(match_pct,2)}%</p>', unsafe_allow_html=True)

                        st.markdown(f'<p style="color:#7DF9FF; font-weight:600; margin-bottom:6px;">Description (Preview):</p>', unsafe_allow_html=True)
                        st.markdown(f'<div style="color:#000000; white-space:pre-wrap; max-height:220px; overflow:auto;">{desc_preview}</div>', unsafe_allow_html=True)
                        
                        path = os.path.join(OTHER_FOLDER, filename)
                        if os.path.exists(path):
                            try:
                                with open(path, "rb") as f:
                                    file_bytes = f.read()

                                ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

                                if ext == "pdf":
                                    base64_pdf = base64.b64encode(file_bytes).decode('utf-8')
                                    pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="500" type="application/pdf"></iframe>'
                                    st.markdown(pdf_display, unsafe_allow_html=True)

                                    st.download_button(
                                        f"Download JD — {filename}",
                                        data=file_bytes,
                                        file_name=filename,
                                        mime="application/pdf",
                                        key=f"download_{filename}"
                                    )

                                else:
                                    st.download_button(
                                        f"Download JD — {filename}",
                                        data=file_bytes,
                                        file_name=filename,
                                        mime="application/octet-stream",
                                        key=f"download_{filename}"
                                    )

                            except Exception as e:
                                st.warning(f"Could not render or provide download: {e}")

                        else:
                            st.warning("Original JD file not found.")

                try:
                    user_skills_str = "; ".join(user_skills)
                    save_df = pd.DataFrame(reports)[[
                        "Filename", "JD Skills", "Matched Skills", "Missing Skills", "Improvement Suggestions"
                    ]]

                    save_analysis_to_sql(user_name, user_skills_str, save_df)

                except Exception as e:
                    st.error(f"Error saving analysis to SQL: {e}")


                all_missing = []
                for r in reports:
                    mlist = [s.strip() for s in r["Missing Skills"].split(";") if s.strip()]
                    all_missing.extend(mlist)

                if all_missing:
                    counter = Counter(all_missing)
                    weighted_map = {}

                    try:
                        all_skills_raw = ";".join(jd_df["Skills"].dropna().astype(str))
                        skills_tokens = [s.strip().lower() for s in re.split(r"[;,]", all_skills_raw) if s and s.strip()]

                        tech_counts = Counter([s for s in skills_tokens if s in TECH_KEYWORDS])
                        soft_counts = Counter([s for s in skills_tokens if s in SOFT_SKILLS])

                        combined_scores = {}

                        for skill, count in tech_counts.items():
                            combined_scores[skill] = combined_scores.get(skill, 0) + count * 0.7

                        for skill, count in soft_counts.items():
                            combined_scores[skill] = combined_scores.get(skill, 0) + count * 0.3

                        other_skills = [
                            s for s in skills_tokens
                            if s not in TECH_KEYWORDS and s not in SOFT_SKILLS
                        ]
                        for s in other_skills:
                            combined_scores[s] = combined_scores.get(s, 0) + 0.5

                    except Exception:
                        combined_scores = {}

                    for skill, freq in counter.items():
                        base_score = combined_scores.get(skill, None)
                        if base_score is None:
                            base_score = global_weights.get(skill, 0.0) if 'global_weights' in locals() else float(freq)

                        relatedness = 0
                        for us in user_skills:
                            if us in skill or skill in us:
                                relatedness = 1
                                break

                        if skill in TECH_KEYWORDS:
                            score = base_score * 0.7
                        elif skill in SOFT_SKILLS:
                            score = base_score * 0.3
                        else:
                            score = base_score * 0.5

                        if relatedness:
                            score = score * 1.5

                        score = score * (1 + freq / len(all_missing))
                        weighted_map[skill] = score

                    top5_improve = sorted(weighted_map.items(), key=lambda x: x[1], reverse=True)[:5]

                    if top5_improve:
                        skill_names, skill_scores = zip(*top5_improve)
                        total_score = sum(skill_scores) if sum(skill_scores) > 0 else 1.0
                        skill_percentages = [round((score / total_score) * 100, 2) for score in skill_scores]

                        fig2, ax2 = plt.subplots(figsize=(10, 4))
                        bars2 = ax2.bar(skill_names, skill_percentages)

                        for bar, pct in zip(bars2, skill_percentages):
                            ax2.text(
                                bar.get_x() + bar.get_width() / 2,
                                bar.get_height() + 0.6,
                                f"{pct}%",
                                ha="center",
                                va="bottom",
                                fontsize=9,
                                fontweight="bold"
                            )

                        ax2.set_title("Top 5 Skills to Improve", fontsize=15, weight="bold")
                        ax2.set_ylabel("Improvement Priority (%)", fontsize=12)
                        plt.xticks(rotation=45, ha="right", fontsize=11)
                        plt.tight_layout()
                        st.pyplot(fig2)
                        plt.close(fig2)

                    else:
                        st.info("No improvement suggestions found.")

                else:
                    st.success("No missing skills for matched JDs. Great alignment!")
