import json
import csv
import logging
from pathlib import Path
import fitz  # PyMuPDF
from docx import Document

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
DATA_DIR = Path("data")
RESUMES_DIR = DATA_DIR / "resumes"
JOB_DESC_FILE = DATA_DIR / "job_description.txt"
LABELS_FILE = DATA_DIR / "labels.csv"

# Target Job Description Text
JOB_DESCRIPTION_TEXT = """Job Title: Senior Machine Learning Engineer
Department: Artificial Intelligence & Data Science
Location: Remote / Hybrid

Role Summary:
We are looking for an experienced and highly skilled Senior Machine Learning Engineer to design, build, deploy, and scale machine learning and deep learning models in production. You will work on cutting-edge natural language processing (NLP) and computer vision systems, collaborate with cross-functional teams of software engineers and data scientists, and mentor junior engineers.

Required Experience & Education:
- Master's or Ph.D. in Computer Science, Data Science, Statistics, or related quantitative field (Bachelor's with equivalent experience will be considered).
- 5+ years of hands-on experience in training, tuning, and deploying machine learning models in a production environment.

Required Technical Skills:
- Programming Languages: Python, SQL, Bash
- Frameworks & Libraries: PyTorch, TensorFlow, Scikit-Learn, Pandas, NumPy
- Databases: PostgreSQL, MongoDB, Redis
- Tools & DevOps: Git, Docker, Kubernetes, AWS, CI/CD
- Methodologies: Machine Learning, Deep Learning, Natural Language Processing, System Design, REST API

Key Responsibilities:
- Design and implement state-of-the-art NLP and ML pipelines.
- Build microservices with REST APIs to serve models with low latency.
- Set up automated ML training, testing, and deployment (MLOps) on AWS.
- Keep abreast of the latest research in deep learning, LLMs, and transformer models.
"""

# Resumes Data for 10 Candidates
CANDIDATES = [
    {
        "filename": "alice_smith_resume.pdf",
        "name": "Alice Smith",
        "email": "alice.smith@email.com",
        "phone": "+1-555-0101",
        "education": "Master of Science in Computer Science, Stanford University (Graduated 2019)",
        "experience_years": 6,
        "history": [
            "Senior ML Engineer at TechCorp (2022 - Present):\nDesigned and deployed multi-class NLP classification models using PyTorch and Scikit-Learn. Built robust REST APIs using FastAPI and deployed them in Docker containers on AWS ECS. Managed CI/CD pipelines using Git and Jenkins. Mentored 3 junior developers.",
            "Machine Learning Engineer at DevSystems (2019 - 2022):\nBuilt data pipelines with Pandas, NumPy, and SQL. Implemented predictive maintenance systems using Random Forest and Gradient Boosting. Collaborated with DevOps to migrate models to Kubernetes."
        ],
        "skills": "Python, SQL, PyTorch, Scikit-Learn, Pandas, NumPy, Git, Docker, AWS, Jenkins, REST API, Machine Learning, Natural Language Processing",
        "projects": [
            "NLP Semantic Search Engine: Built a sentence-transformers search system on AWS Elasticsearch.",
            "Predictive Scaling API: Developed a REST API to predict system loads, saving 15% infrastructure costs."
        ],
        "certifications": "AWS Certified Machine Learning - Specialty, TensorFlow Developer Certificate",
        "relevance": 4.8
    },
    {
        "filename": "bob_jones_resume.docx",
        "name": "Bob Jones",
        "email": "bob.jones@email.com",
        "phone": "+1-555-0102",
        "education": "Ph.D. in Data Science, University of California, Berkeley (Graduated 2020)",
        "experience_years": 5,
        "history": [
            "Lead Data Scientist at AI Solutions (2023 - Present):\nArchitected end-to-end deep learning pipelines using TensorFlow and Keras. Developed NLP text categorization systems using transformer models. Deployed microservices using Docker on GCP.",
            "Senior Data Scientist at DataInc (2020 - 2023):\nUtilized Python, SQL, and Pandas for processing big datasets. Trained Gradient Boosting Regressors for customer churn prediction. Designed systems for model monitoring."
        ],
        "skills": "Python, SQL, TensorFlow, Keras, Pandas, NumPy, Git, Docker, GCP, Deep Learning, REST API, MongoDB, Redis, PostgreSQL",
        "projects": [
            "Chatbot Orchestrator: Created a customized NLP chatbot interface integrated with MongoDB database backend.",
            "Large-Scale Recommender System: Designed a hybrid collaborative filtering system deployed via REST APIs."
        ],
        "certifications": "Google Professional Data Engineer",
        "relevance": 4.6
    },
    {
        "filename": "charlie_brown_resume.pdf",
        "name": "Charlie Brown",
        "email": "charlie.b@email.com",
        "phone": "+1-555-0103",
        "education": "Bachelor of Science in Statistics, University of Michigan (Graduated 2021)",
        "experience_years": 4,
        "history": [
            "Data Analyst / Scientist at InsightMetrics (2022 - Present):\nAnalyzed business data using Python, SQL, and Pandas. Built predictive models using Scikit-Learn (Random Forest, Logistic Regression). Created interactive dashboards in Tableau.",
            "Junior Data Analyst at FinanceCorp (2020 - 2022):\nExtracted data from PostgreSQL databases. Used NumPy and Scipy for statistical tests and exploratory data analysis."
        ],
        "skills": "Python, SQL, Scikit-Learn, Pandas, NumPy, Git, Tableau, PostgreSQL, Machine Learning, Agile",
        "projects": [
            "Sales Forecasting Pipeline: Built a time-series model in Python that improved prediction accuracy by 10%.",
            "Customer Segmentation Study: Applied K-Means clustering using Scikit-Learn to segment 100k users."
        ],
        "certifications": "Tableau Desktop Specialist",
        "relevance": 3.8
    },
    {
        "filename": "diana_prince_resume.docx",
        "name": "Diana Prince",
        "email": "diana.prince@email.com",
        "phone": "+1-555-0104",
        "education": "Bachelor of Science in Computer Science, Boston University (Graduated 2022)",
        "experience_years": 3,
        "history": [
            "Frontend Engineer at WebCraft (2023 - Present):\nDeveloped responsive, highly interactive web applications using React, HTML, CSS, JavaScript, and TypeScript. Styled UI components with modern CSS grid layouts.",
            "Junior Software Developer at AppWorks (2022 - 2023):\nMaintained JavaScript and NodeJS backend services. Integrated REST APIs and worked in an Agile environment using Git."
        ],
        "skills": "JavaScript, TypeScript, React, HTML, CSS, NodeJS, Express, SQL, Git, REST API, Agile, Scrum",
        "projects": [
            "E-commerce Frontend Portal: Designed and built a modular responsive online shopping cart in React.",
            "Weather Dashboard App: Created a web app calling open APIs to show real-time weather details."
        ],
        "certifications": "Certified ScrumMaster (CSM)",
        "relevance": 2.2
    },
    {
        "filename": "evan_wright_resume.pdf",
        "name": "Evan Wright",
        "email": "evan.w@email.com",
        "phone": "+1-555-0105",
        "education": "Bachelor of Engineering in Information Technology, Texas A&M (Graduated 2018)",
        "experience_years": 7,
        "history": [
            "Senior Backend Engineer at CoreSystems (2021 - Present):\nDesigned enterprise-level web architectures in Java and Spring Boot. Managed relational databases with PostgreSQL and Oracle. Used Docker and Kubernetes for container orchestration. Built RESTful microservices.",
            "Software Developer at TechWorks (2018 - 2021):\nMaintained legacy Java applications, optimized SQL queries, and implemented Git flow conventions."
        ],
        "skills": "Java, Spring Boot, PostgreSQL, Oracle, Docker, Kubernetes, Git, REST API, Microservices, System Design, Linux, Bash",
        "projects": [
            "Transactional Ledger Service: Designed a high-throughput financial microservice handling 10k requests per second.",
            "Cloud Infrastructure Automation: Configured Terraform scripts to provision resources in AWS."
        ],
        "certifications": "Oracle Certified Professional: Java SE Developer",
        "relevance": 1.8
    },
    {
        "filename": "fiona_gallagher_resume.docx",
        "name": "Fiona Gallagher",
        "email": "fiona.g@email.com",
        "phone": "+1-555-0106",
        "education": "Master of Science in Machine Learning, Carnegie Mellon University (Graduated 2017)",
        "experience_years": 8,
        "history": [
            "Senior ML Infrastructure Engineer at CloudScale (2021 - Present):\nDesigned and deployed deep learning training jobs in PyTorch on AWS cluster instances. Built distributed processing steps using Spark and Hadoop. Configured Kubernetes clusters for model auto-scaling. Setup MLOps pipelines using CI/CD tools.",
            "Machine Learning Engineer at BrainTech (2017 - 2021):\nResearched and trained NLP transformers and CNN models using PyTorch and TensorFlow. Optimized Python scripts for CPU/GPU efficiency. Deployed Flask-based REST APIs."
        ],
        "skills": "Python, Bash, PyTorch, TensorFlow, Scikit-Learn, Pandas, Spark, Hadoop, Git, Docker, Kubernetes, AWS, CI/CD, Machine Learning, Deep Learning, Natural Language Processing, System Design, REST API",
        "projects": [
            "Distributed Transformer Training: Fine-tuned large NLP models across multi-GPU setups on AWS.",
            "Real-time Video Analytics Pipeline: Deployed computer vision models scaled via Kubernetes."
        ],
        "certifications": "AWS Certified Solutions Architect",
        "relevance": 4.9
    },
    {
        "filename": "george_green_resume.pdf",
        "name": "George Green",
        "email": "george.green@email.com",
        "phone": "+1-555-0107",
        "education": "Associate of Applied Science in Network Systems, ITT Tech (Graduated 2023)",
        "experience_years": 2,
        "history": [
            "IT Support Specialist at LocalBank (2024 - Present):\nMaintained system health, troubleshot local network failures, configured active directories, and wrote bash scripting for automation.",
            "IT Helpdesk Assistant at City School District (2023 - 2024):\nProvided technical assistance for desktop hardware, network printers, and operating system updates."
        ],
        "skills": "Linux, Bash, Active Directory, Network Administration, Troubleshooting, SQL, Git",
        "projects": [
            "Home Lab Server: Configured a personal Linux server hosting a secure file share.",
            "IP Address Scraper: Wrote a bash script to parse logs and flag unauthorized IP addresses."
        ],
        "certifications": "CompTIA Network+, CompTIA Security+",
        "relevance": 0.8
    },
    {
        "filename": "hannah_abbott_resume.docx",
        "name": "Hannah Abbott",
        "email": "hannah.a@email.com",
        "phone": "+1-555-0108",
        "education": "Master of Science in Data Science, Columbia University (Graduated 2025)",
        "experience_years": 1,
        "history": [
            "Data Science Intern at BioAI (Summer 2024):\nImplemented PyTorch deep learning models to predict molecular features. Wrote cleaning scripts with Pandas and NumPy. Maintained version control with Git.",
            "Graduate Research Assistant at Columbia (2024 - 2025):\nAssisted in computer vision research using OpenCV and Scikit-Learn. Cleaned text corpora for NLP research."
        ],
        "skills": "Python, SQL, PyTorch, Scikit-Learn, Pandas, NumPy, Git, Deep Learning, Machine Learning, Computer Vision, OpenCV, Natural Language Processing, REST API",
        "projects": [
            "Semantic Image Segmenter: Trained a UNet model in PyTorch on a custom medical image dataset.",
            "Twitter Sentiment Classifier: Developed a TF-IDF and Logistic Regression pipeline scoring tweet polarity."
        ],
        "certifications": "NVIDIA DLI Certificate in Deep Learning",
        "relevance": 3.0
    },
    {
        "filename": "ian_malcolm_resume.pdf",
        "name": "Ian Malcolm",
        "email": "ian.chaos@email.com",
        "phone": "+1-555-0109",
        "education": "Bachelor of Science in Computer Science, University of Washington (Graduated 2021)",
        "experience_years": 5,
        "history": [
            "QA Automation Engineer at QualityFirst (2022 - Present):\nDesigned and implemented test suites using Selenium WebDriver with Python. Built automated test runs into CI/CD pipelines in Jenkins. Identified regressions, managed JIRA boards, and collaborated with Agile developers.",
            "Junior QA Engineer at SoftwareCraft (2021 - 2022):\nPerformed manual and automated functional testing. Written SQL queries to verify database states."
        ],
        "skills": "Python, SQL, Selenium, Jenkins, CI/CD, Git, JIRA, Bash, Agile, Scrum",
        "projects": [
            "Regression Test Framework: Built a modular Python-based automation framework covering 500+ test scenarios.",
            "Performance Testing Suite: Configured Locust load testing files for checking API response times."
        ],
        "certifications": "ISTQB Certified Tester",
        "relevance": 1.5
    },
    {
        "filename": "julia_roberts_resume.docx",
        "name": "Julia Roberts",
        "email": "julia.r@email.com",
        "phone": "+1-555-0110",
        "education": "Bachelor of Science in Computer Science, Georgia Tech (Graduated 2023)",
        "experience_years": 3,
        "history": [
            "Machine Learning Engineer at CloudNet (2024 - Present):\nBuilt and deployed predictive machine learning models in production using Scikit-Learn, Pandas, and Git. Created REST APIs in Flask. Setup Docker containers and migrated services to AWS ECS.",
            "Associate Software Engineer at SysCorp (2023 - 2024):\nWrote database access layers with SQL and PostgreSQL. Developed backend services and configured unit tests."
        ],
        "skills": "Python, SQL, Scikit-Learn, Pandas, NumPy, Git, Docker, AWS, PostgreSQL, REST API, Machine Learning, System Design, Agile",
        "projects": [
            "Fraud Detection Engine: Engineered tabular features and trained XGBoost models to predict payment fraud.",
            "API Service Containerization: Wrapped ML services in Docker containers deployed to AWS."
        ],
        "certifications": "AWS Certified Cloud Practitioner",
        "relevance": 3.7
    }
]

def format_resume_text(candidate: dict) -> str:
    """Formats candidate data into a readable plain-text resume."""
    text_blocks = []
    text_blocks.append(f"CANDIDATE NAME: {candidate['name']}")
    text_blocks.append(f"Contact Info: Email: {candidate['email']} | Phone: {candidate['phone']}")
    text_blocks.append(f"\nEDUCATION:")
    text_blocks.append(candidate['education'])
    text_blocks.append(f"\nSKILLS:")
    text_blocks.append(candidate['skills'])
    text_blocks.append(f"\nPROFESSIONAL EXPERIENCE: (Estimated {candidate['experience_years']} years)")
    for exp in candidate['history']:
        text_blocks.append(exp)
        text_blocks.append("")
    text_blocks.append(f"ACADEMIC & PERSONAL PROJECTS:")
    for proj in candidate['projects']:
        text_blocks.append(f"- {proj}")
    text_blocks.append(f"\nCERTIFICATIONS:")
    text_blocks.append(candidate['certifications'])
    return "\n".join(text_blocks)

def generate_pdf(filename: Path, text: str):
    """Creates a PDF file from text using PyMuPDF (fitz)."""
    doc = fitz.open()
    page = doc.new_page()
    rect = fitz.Rect(50, 50, 550, 750)
    # Write text to the page. If it overflows, insert text box.
    # Note: 750px is large enough to contain our synthetic text profiles at font size 9.
    page.insert_textbox(rect, text, fontsize=10, fontname="helv", align=0)
    doc.save(str(filename))
    doc.close()
    logger.info(f"Successfully generated PDF resume: {filename}")

def generate_docx(filename: Path, candidate: dict):
    """Creates a DOCX file from candidate data using python-docx."""
    doc = Document()
    doc.add_heading(candidate['name'], level=0)
    doc.add_paragraph(f"Email: {candidate['email']} | Phone: {candidate['phone']}")
    
    doc.add_heading("Education", level=1)
    doc.add_paragraph(candidate['education'])
    
    doc.add_heading("Skills", level=1)
    doc.add_paragraph(candidate['skills'])
    
    doc.add_heading("Professional Experience", level=1)
    doc.add_paragraph(f"Total Experience: {candidate['experience_years']} Years")
    for exp in candidate['history']:
        doc.add_paragraph(exp)
        
    doc.add_heading("Projects", level=1)
    for proj in candidate['projects']:
        doc.add_paragraph(proj, style='List Bullet')
        
    doc.add_heading("Certifications", level=1)
    doc.add_paragraph(candidate['certifications'])
    
    doc.save(str(filename))
    logger.info(f"Successfully generated DOCX resume: {filename}")

def main():
    """Generates job description, resume directory, candidate files, and labels.csv."""
    # Ensure directories exist
    RESUMES_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Creating sample data directories inside {DATA_DIR}")
    
    # Save Job Description
    with open(JOB_DESC_FILE, "w", encoding="utf-8") as f:
        f.write(JOB_DESCRIPTION_TEXT)
    logger.info(f"Successfully generated job description: {JOB_DESC_FILE}")
    
    # Save labels.csv
    labels_path = LABELS_FILE
    with open(labels_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "relevance_score"])
        for cand in CANDIDATES:
            writer.writerow([cand["filename"], cand["relevance"]])
    logger.info(f"Successfully generated labels CSV: {labels_path}")
    
    # Generate individual candidate resume documents
    for cand in CANDIDATES:
        file_path = RESUMES_DIR / cand["filename"]
        if file_path.suffix.lower() == ".pdf":
            # PDF Generation via fitz
            plain_text = format_resume_text(cand)
            generate_pdf(file_path, plain_text)
        elif file_path.suffix.lower() == ".docx":
            # DOCX Generation via python-docx
            generate_docx(file_path, cand)
        else:
            logger.warning(f"Unsupported format for candidate file: {cand['filename']}")
            
    logger.info("Sample dataset generation completed successfully!")

if __name__ == "__main__":
    main()
