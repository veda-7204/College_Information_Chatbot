"""
scripts/build_index.py — Data Pipeline: Scrape → Chunk → Embed → Index
=======================================================================
Run this script to (re)build the FAISS index from scratch.

Steps:
    1. Load existing college_data.json  (or scrape fresh data)
    2. Chunk documents into embedable segments
    3. Embed all chunks using SentenceTransformer
    4. Normalize embeddings (required for cosine similarity via L2)
    5. Build FAISS IndexFlatL2 and save to data/index.faiss
    6. Save the parallel document store to data/college_data.json

Usage:
    cd PROJECT/backend
    python scripts/build_index.py
    python scripts/build_index.py --scrape   # also re-scrape the website
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Make sure we can import from the backend package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logger import get_logger

logger = get_logger("build_index")

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
DOCS_PATH  = os.path.join(DATA_DIR, "college_data.json")
INDEX_PATH = os.path.join(DATA_DIR, "index.faiss")

MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 32


# ── Sample college data (fallback when scraping is not run) ───────────────────
SAMPLE_DATA = [
    {
        "id": "portal_001",
        "category": "portals",
        "title": "Student Portal",
        "content": "The KMIT student portal is available at portal.kmit.in. Students can access attendance records, internal marks, fee payment, exam schedules, and hall tickets through the portal. Login with your roll number and date of birth."
    },
    {
        "id": "portal_002",
        "category": "portals",
        "title": "Attendance Portal",
        "content": "KMIT attendance is tracked on the student portal. Minimum attendance requirement is 75% to be eligible for semester examinations. Students with attendance below 75% will be detained. Attendance is updated daily by faculty."
    },
    {
        "id": "exam_001",
        "category": "exams",
        "title": "Mid-Term Examinations",
        "content": "KMIT conducts two mid-term examinations per semester. Mid-1 is held approximately 6 weeks after the semester begins and Mid-2 is held around the 12th week. Each mid-term is 2 hours long and covers the syllabus up to that point. Results are available on the student portal within one week."
    },
    {
        "id": "exam_002",
        "category": "exams",
        "title": "End Semester Examinations",
        "content": "End semester examinations are conducted by JNTUH. They are held at the end of each semester. Hall tickets must be downloaded from the student portal. Students must carry their hall ticket and college ID to the examination hall."
    },
    {
        "id": "event_001",
        "category": "events",
        "title": "Aaghaz Cultural Festival",
        "content": "Aaghaz is KMIT's annual cultural festival. It features music, dance, drama, art, and literary events. Students from colleges across Hyderabad participate. The festival is typically held in February or March every year at the KMIT auditorium and grounds."
    },
    {
        "id": "event_002",
        "category": "events",
        "title": "Kshitij Technical Symposium",
        "content": "Kshitij is KMIT's annual technical symposium featuring hackathons, coding contests, paper presentations, project exhibitions, and quizzes. It is organized by the student technical clubs and is held annually in February."
    },
    {
        "id": "dept_001",
        "category": "departments",
        "title": "Department of Computer Science and Engineering",
        "content": "KMIT's CSE department offers B.Tech in Computer Science and Engineering with specializations in AI/ML and Data Science. The department has highly qualified faculty and state-of-the-art labs. Programs affiliated to JNTUH."
    },
    {
        "id": "dept_002",
        "category": "departments",
        "title": "Department of Information Technology",
        "content": "KMIT's IT department offers B.Tech in Information Technology. Focus areas include software development, networking, and information systems. Strong industry connections with regular guest lectures and internship programs."
    },
    {
        "id": "facility_001",
        "category": "facilities",
        "title": "Library",
        "content": "KMIT library is open from 9:00 AM to 6:00 PM on working days. It has over 50,000 books, journals, and digital resources. Students can borrow up to 3 books for 14 days. Library cards are issued at the beginning of each academic year."
    },
    {
        "id": "facility_002",
        "category": "facilities",
        "title": "Cafeteria",
        "content": "KMIT cafeteria (canteen) is open from 8:00 AM to 5:00 PM. It serves breakfast, lunch, and snacks. The menu is vegetarian and non-vegetarian. Located on the ground floor near the main entrance."
    },
    {
        "id": "contact_001",
        "category": "contact",
        "title": "College Contact Information",
        "content": "KMIT (Keshav Memorial Institute of Technology) is located at Narayanaguda, Hyderabad, Telangana - 500029. Phone: 040-23222666. Email: principal@kmit.in. Website: www.kmit.in. Working hours: Monday to Saturday, 9:00 AM to 5:00 PM."
    },
    {
        "id": "academics_001",
        "category": "academics",
        "title": "Academic Calendar",
        "content": "The KMIT academic year is divided into two semesters. Odd semester runs from July to November, and even semester runs from December to April. The academic calendar including important dates is published on the KMIT website at the beginning of each academic year."
    },
    {
        "id": "placement_001",
        "category": "placements",
        "title": "Placement Cell",
        "content": "KMIT Training and Placement Cell facilitates campus recruitment. Companies visiting KMIT include TCS, Infosys, Wipro, Accenture, Deloitte, Amazon, and many more. Students in their final year are eligible for placement drives. The placement cell also conducts mock interviews, aptitude training, and resume building workshops."
    },
    {
        "id": "clubs_001",
        "category": "clubs",
        "title": "Student Clubs and Associations",
        "content": "KMIT has various student clubs including CodeChef Campus Chapter, GDSC (Google Developer Student Club), IEEE Student Branch, NSS (National Service Scheme), Sports Club, Literary Club, and Drama Club. Each club conducts regular workshops, hackathons, and events."
    },
    {
        "id": "fee_001",
        "category": "fee",
        "title": "Fee Payment",
        "content": "Tuition fee and other dues can be paid online through the KMIT student portal. Fee payment deadlines are announced at the beginning of each semester. Late fee payment attracts a penalty. Students can also pay at the college accounts section in person."
    },
    {
        "id": "transport_001",
        "category": "transport",
        "title": "College Transport",
        "content": "KMIT provides bus facility for students from various locations in Hyderabad and Secunderabad. Bus routes and timings are announced at the beginning of each academic year. Students must register for bus facility at the beginning of the year."
    },
    {
        "id": "wifi_001",
        "category": "facilities",
        "title": "Wi-Fi and Internet",
        "content": "KMIT campus has high-speed Wi-Fi coverage across all academic buildings. Students can connect using their college credentials (roll number and password). Internet is available during college hours. Contact the IT department for connectivity issues."
    },
    {
        "id": "grievance_001",
        "category": "administration",
        "title": "Student Grievance",
        "content": "Students with grievances can approach their class counselor, HOD, or the student grievance cell. KMIT has a formal grievance redressal mechanism. Anti-ragging committee and internal complaints committee are also active. Students can submit grievances online through the portal."
    },
]


def load_or_create_data() -> list[dict]:
    """Load existing data or return sample data."""
    if os.path.exists(DOCS_PATH):
        with open(DOCS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info("Loaded existing data", extra={"count": len(data)})
        return data
    else:
        logger.info("No existing data found — using sample data", extra={"count": len(SAMPLE_DATA)})
        return SAMPLE_DATA


def scrape_kmit_website() -> list[dict]:
    """
    Scrape KMIT website using Selenium.
    Returns list of document dicts with id, category, title, content.
    Falls back to sample data if scraping fails.
    """
    logger.info("Starting web scrape...")
    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
        from selenium.webdriver.common.by import By
        from selenium.webdriver.support.ui import WebDriverWait
        from selenium.webdriver.support import expected_conditions as EC
        from selenium.common.exceptions import TimeoutException

        options = Options()
        options.add_argument("--headless")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--disable-gpu")
        options.add_argument("--window-size=1920,1080")
        options.add_argument("user-agent=Mozilla/5.0 (compatible; KMIT-Scraper/2.0)")

        driver = webdriver.Chrome(options=options)
        scraped = []

        urls_to_scrape = [
            ("https://www.kmit.in", "home"),
            ("https://www.kmit.in/events.php", "events"),
            ("https://www.kmit.in/placements.php", "placements"),
            ("https://www.kmit.in/departments.php", "departments"),
        ]

        for url, category in urls_to_scrape:
            try:
                logger.info("Scraping", extra={"url": url})
                driver.get(url)
                WebDriverWait(driver, 15).until(
                    EC.presence_of_element_located((By.TAG_NAME, "body"))
                )
                time.sleep(2)

                # Extract visible text blocks
                elements = driver.find_elements(By.CSS_SELECTOR, "p, h1, h2, h3, li, td")
                texts = []
                for el in elements:
                    text = el.text.strip()
                    if len(text) > 50:  # skip short fragments
                        texts.append(text)

                # Chunk into entries of ~200 words
                for i, text in enumerate(texts[:20]):
                    scraped.append({
                        "id": f"scraped_{category}_{i:03d}",
                        "category": category,
                        "title": f"{category.capitalize()} — section {i+1}",
                        "content": text,
                    })

            except TimeoutException:
                logger.warning("Timeout scraping", extra={"url": url})
            except Exception as exc:
                logger.warning("Error scraping", extra={"url": url, "error": str(exc)})

        driver.quit()

        if scraped:
            logger.info("Scraping complete", extra={"scraped": len(scraped)})
            return scraped + SAMPLE_DATA   # combine scraped + curated sample

    except ImportError:
        logger.warning("Selenium not available — falling back to sample data")
    except Exception as exc:
        logger.warning("Scraping failed", extra={"error": str(exc)})

    return SAMPLE_DATA


def build_faiss_index(documents: list[dict]) -> faiss.Index:
    """Embed all documents and build FAISS IndexFlatL2."""
    logger.info("Loading embedding model", extra={"model": MODEL_NAME})
    model = SentenceTransformer(MODEL_NAME)

    texts = [
        (doc.get("content") or doc.get("text") or "").strip()
        for doc in documents
    ]
    texts = [t if t else "empty" for t in texts]

    logger.info("Embedding documents", extra={"count": len(texts), "batch_size": BATCH_SIZE})
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
    )
    embeddings = np.array(embeddings, dtype=np.float32)

    dimension = embeddings.shape[1]
    logger.info("Building FAISS index", extra={"dimension": dimension})
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    logger.info("Index built", extra={"total_vectors": index.ntotal})
    return index


def save_artifacts(index: faiss.Index, documents: list[dict]) -> None:
    """Save FAISS index and document store to disk."""
    os.makedirs(DATA_DIR, exist_ok=True)

    faiss.write_index(index, INDEX_PATH)
    logger.info("FAISS index saved", extra={"path": INDEX_PATH})

    with open(DOCS_PATH, "w", encoding="utf-8") as f:
        json.dump(documents, f, indent=2, ensure_ascii=False)
    logger.info("Documents saved", extra={"path": DOCS_PATH, "count": len(documents)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS index for KMIT Chatbot RAG V2")
    parser.add_argument(
        "--scrape",
        action="store_true",
        help="Re-scrape the KMIT website before building the index",
    )
    args = parser.parse_args()

    start = time.time()

    if args.scrape:
        documents = scrape_kmit_website()
    else:
        documents = load_or_create_data()

    # Remove duplicates by id
    seen = set()
    unique_docs = []
    for doc in documents:
        doc_id = doc.get("id", str(hash(doc.get("content", ""))))
        if doc_id not in seen:
            seen.add(doc_id)
            unique_docs.append(doc)

    logger.info("Unique documents", extra={"count": len(unique_docs)})

    index = build_faiss_index(unique_docs)
    save_artifacts(index, unique_docs)

    elapsed = round(time.time() - start, 2)
    logger.info("Pipeline complete", extra={"elapsed_seconds": elapsed})
    print(f"\n✅ Index built successfully in {elapsed}s")
    print(f"   Documents : {len(unique_docs)}")
    print(f"   Vectors   : {index.ntotal}")
    print(f"   Index     : {INDEX_PATH}")
    print(f"   Docs      : {DOCS_PATH}")


if __name__ == "__main__":
    main()
