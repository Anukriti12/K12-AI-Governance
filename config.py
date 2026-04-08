"""
config.py — Project-wide constants, paths, and thresholds.
Edit PATHS to match your local setup. Everything else has sensible defaults.
"""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
DATA_RAW        = ROOT / "data" / "raw"
DATA_PROCESSED  = ROOT / "data" / "processed"
TEXTS_DIR       = DATA_PROCESSED / "texts"
OUTPUTS         = ROOT / "outputs"
FIGURES_DIR     = OUTPUTS / "figures"
TABLES_DIR      = OUTPUTS / "tables"
NETWORKS_DIR    = OUTPUTS / "networks"

# Input files
STATE_METADATA  = DATA_RAW / "state_metadata.csv"      # State name, URL, date, version
EDUCATION_DATA  = DATA_RAW / "urban_data_catalog.csv"  # Urban Institute variables

# Output files
CITATIONS_CSV       = DATA_PROCESSED / "citations.csv"
SIMILARITY_CSV      = DATA_PROCESSED / "similarity_matrix.csv"
CODED_FEATURES_CSV  = DATA_PROCESSED / "coded_features.csv"
NETWORK_GEXF        = NETWORKS_DIR / "diffusion_network.gexf"

# Create directories if they don't exist
for d in [DATA_RAW, DATA_PROCESSED, TEXTS_DIR, FIGURES_DIR, TABLES_DIR, NETWORKS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Policy Diffusion Parameters ────────────────────────────────────────────────
SHINGLE_SIZE        = 5      # n-gram size for text comparison (Linder et al. recommend 5)
MINHASH_PERMS       = 128    # MinHash permutations (higher = more accurate, slower)
SIMILARITY_WEAK     = 0.20   # Threshold: possible borrowing
SIMILARITY_MODERATE = 0.30   # Threshold: meaningful borrowing (use for network edges)
SIMILARITY_STRONG   = 0.50   # Threshold: extensive text reuse
MIN_DATE_GAP_DAYS   = 30     # Minimum days between docs to infer temporal direction

# ── Citation Classification ────────────────────────────────────────────────────
# Actor type categories for citation classification
CITATION_TYPES = [
    "federal_agency",        # US Dept of Education, NSF, White House OSTP, etc.
    "industry",              # OpenAI, Google, Microsoft, Anthropic, etc.
    "nonprofit_professional",# ISTE, CSTA, Digital Promise, CoSN, etc.
    "academic_research",     # Peer-reviewed papers, university publications
    "other_state",           # Other state DoE guidelines
    "international_org",     # UNESCO, OECD, EU AI Act, etc.
    "legal_framework",       # FERPA, COPPA, state laws, court decisions
    "think_tank_ngo",        # Brookings, RAND, advocacy orgs
    "media_general",         # News articles, general web
    "unclear",               # Cannot be classified
]

# Known actor name → type mappings 
ACTOR_KEYWORDS = {
    "federal_agency": [
        "department of education", "u.s. department", "white house",
        "national science foundation", "nsf", "ostp", "institute of education sciences",
        "ies", "department of labor", "federal trade commission", "ftc",
    ],
    "industry": [
        "openai", "google", "microsoft", "anthropic", "meta", "apple",
        "amazon", "chatgpt", "gemini", "copilot", "khan academy",
        "common sense media", "canvas", "schoology",
    ],
    "nonprofit_professional": [
        "iste", "csta", "cosn", "digital promise", "all4ed", "aasa",
        "national education association", "nea", "american federation",
        "aft", "ascd", "future of privacy forum",
    ],
    "academic_research": [
        "journal", "proceedings", "university", "college", "phd",
        "research", "doi", "arxiv", "pubmed",
    ],
    "international_org": [
        "unesco", "oecd", "eu ai act", "european", "united nations",
        "world economic forum", "wef",
    ],
    "legal_framework": [
        "ferpa", "coppa", "idea", "title", "ada", "section 504",
        "u.s.c.", "c.f.r.", "state law", "statute", "act of",
    ],
}

# ── Qualitative Coding ─────────────────────────────────────────────────────────
# Stakeholder types to track
STAKEHOLDERS = [
    "student_general",
    "student_disability",          # IEP, 504
    "student_ell",                 # English language learners
    "teacher_educator",
    "school_administrator",        # Principals
    "district_administrator",      # Superintendents, tech directors
    "state_education_agency",      # State DoE staff
    "parent_family",
    "school_board",
    "teacher_union",
    "technology_vendor",
    "community_member",
    "higher_education",
    "researcher",
]

# Decision domains for RQ2 governance matrix
DECISION_DOMAINS = [
    "ai_tool_procurement",
    "curriculum_integration",
    "assessment_policy",
    "data_privacy",
    "professional_development",
    "acceptable_use_policy",
    "parent_notification",
    "plagiarism_academic_integrity",
]

# Agency levels for governance coding
AGENCY_LEVELS = {
    "DECIDES":     3,   # Explicit authority to make decision
    "GUIDES":      2,   # Given recommendations, retains discretion
    "IMPLEMENTS":  1,   # Carries out decision made elsewhere
    "SILENT":      0,   # Not mentioned as decision-maker
}

# ── IRR Settings ───────────────────────────────────────────────────────────────
IRR_KAPPA_TARGET    = 0.70   # Minimum acceptable Cohen's kappa
IRR_ALPHA_TARGET    = 0.67   # Minimum acceptable Krippendorff's alpha

# ── Education Data Variables ───────────────────────────────────────────────────
# Columns expected from Urban Data Catalog CSV
EDUCATION_VARS = [
    "state",
    "per_pupil_expenditure",
    "student_teacher_ratio",
    "reading_proficiency_pct",
    "math_proficiency_pct",
    "graduation_rate_pct",
    "pct_students_poverty",
    "pct_rural",
    "pct_urban",
]

# ── Visualization ──────────────────────────────────────────────────────────────
FIG_DPI     = 300
FIG_FORMAT  = "pdf"     # "pdf" for paper, "png" for slides
PALETTE     = {
    "federal_agency":         "#2166ac",
    "industry":               "#d73027",
    "nonprofit_professional": "#4dac26",
    "academic_research":      "#7b2d8b",
    "other_state":            "#e08214",
    "international_org":      "#01665e",
    "legal_framework":        "#8c510a",
    "unclear":                "#999999",
}
