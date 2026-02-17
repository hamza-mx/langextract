import json
from dotenv import load_dotenv
import langextract as lx

print("\n🚀 Resume Parser + Structured Aggregator\n")

# Load environment variables (LANGEXTRACT_API_KEY must be in .env)
load_dotenv()

# Read resume
with open("resume.txt", "r", encoding="utf-8") as f:
    text = f.read()

# -----------------------------
# Prompt Instructions
# -----------------------------
prompt_description = """
Extract structured information from the resume.

IMPORTANT RULES:
1. extraction_text MUST be copied EXACTLY from the resume.
2. Do NOT paraphrase.
3. Only extract text that actually exists in the document.
4. Use the correct extraction_class.

Extraction classes allowed:
- person
- email
- phone
- skill
- education
- organization
- project
"""

# -----------------------------
# Few-shot Example
# -----------------------------
examples = [
    lx.data.ExampleData(
        text="""
        Rahul Sharma
        Email: rahul@gmail.com
        Phone: 8888888888
        Skills: Python, ML
        B.Tech IIT Delhi
        """,
        extractions=[
            lx.data.Extraction(
                extraction_class="person",
                extraction_text="Rahul Sharma",
                attributes={}
            ),
            lx.data.Extraction(
                extraction_class="email",
                extraction_text="rahul@gmail.com",
                attributes={}
            ),
            lx.data.Extraction(
                extraction_class="phone",
                extraction_text="8888888888",
                attributes={}
            ),
            lx.data.Extraction(
                extraction_class="skill",
                extraction_text="Python",
                attributes={}
            ),
            lx.data.Extraction(
                extraction_class="skill",
                extraction_text="ML",
                attributes={}
            ),
            lx.data.Extraction(
                extraction_class="education",
                extraction_text="B.Tech IIT Delhi",
                attributes={}
            ),
        ],
    )
]

print("🤖 Extracting spans using LangExtract...\n")

# -----------------------------
# Run LangExtract
# -----------------------------
result = lx.extract(
    text_or_documents=text,
    prompt_description=prompt_description,
    examples=examples,
    model_id="gemini-2.5-flash",
)

print("✅ Extraction complete.\n")

# -----------------------------
# Aggregator Layer
# -----------------------------
def build_profile(extractions):
    profile = {
        "name": None,
        "email": None,
        "phone": None,
        "skills": [],
        "education": [],
        "organizations": [],
        "projects": []
    }

    for e in extractions:
        if e.extraction_class == "person" and profile["name"] is None:
            profile["name"] = e.extraction_text

        elif e.extraction_class == "email" and profile["email"] is None:
            profile["email"] = e.extraction_text

        elif e.extraction_class == "phone" and profile["phone"] is None:
            profile["phone"] = e.extraction_text

        elif e.extraction_class == "skill":
            if e.extraction_text not in profile["skills"]:
                profile["skills"].append(e.extraction_text)

        elif e.extraction_class == "education":
            profile["education"].append(e.extraction_text)

        elif e.extraction_class == "organization":
            profile["organizations"].append(e.extraction_text)

        elif e.extraction_class == "project":
            profile["projects"].append(e.extraction_text)

    return profile


# Build structured profile
profile = build_profile(result.extractions)

# -----------------------------
# Save Final Output
# -----------------------------
with open("candidate_profile.json", "w", encoding="utf-8") as f:
    json.dump(profile, f, indent=2)

print("🎉 SUCCESS!")
print("Structured profile saved to candidate_profile.json\n")
print(json.dumps(profile, indent=2))
