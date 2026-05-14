"""
src/analysis/rq1_full.py
═════════════════════════
RQ1: How do states construct epistemic legitimacy for K-12 AI guidance?

  Dimension 1: Who produced the document (process legitimacy)
  Dimension 2: Which other states are cited (peer diffusion)
  Dimension 3: Which laws are cited (legal authority)
  Dimension 4: Which industry/technical sources are cited
  Dimension 5: Which governance mechanisms are referenced
  Dimension 6: Which external frameworks/orgs are cited (epistemic community)


PyMuPDF gives clean page-by-page text and embedded hyperlinks.

Usage:
    python src/analysis/rq1_full.py

    Optional flags:
      --pdf-dir  /path/to/pdfs     (default: data/raw/)
      --out-dir  /path/to/outputs  (default: outputs/)
      --state AK                   (single-state test run)
"""

from __future__ import annotations
import re, json, argparse
from pathlib import Path
from collections import Counter, defaultdict

import fitz  # PyMuPDF
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import (
    DATA_RAW, STATE_METADATA, TABLES_DIR, FIGURES_DIR,
    FIG_DPI, FIG_FORMAT,
)


def _save(fig, name):
    p = FIGURES_DIR / f"{name}.{FIG_FORMAT}"
    fig.savefig(p, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {p}")


# ══════════════════════════════════════════════════════════════════════════════
# PDF READING LAYER
# ══════════════════════════════════════════════════════════════════════════════

def read_pdf(pdf_path: Path) -> dict:
    """
    Read a PDF and return structured content.

    Returns dict with:
        full_text:    str  (all pages concatenated)
        pages:        list[str]  (text per page)
        n_pages:      int
        word_count:   int
        hyperlinks:   list[dict]  (url, domain, link_text, page)
        front_matter: str  (first 20% of pages)
        back_matter:  str  (last 20% of pages)
    """
    doc = fitz.open(pdf_path)
    n_pages = len(doc)

    pages = []
    hyperlinks = []

    for page_num, page in enumerate(doc):
        text = page.get_text("text")
        pages.append(text)

        for link in page.get_links():
            if link.get("kind") == fitz.LINK_URI:
                url = link.get("uri", "")
                if not url or url.startswith("mailto:"):
                    continue
                rect = link.get("from")
                link_text = page.get_text("text", clip=rect).strip() if rect else ""
                from urllib.parse import urlparse
                try:
                    domain = urlparse(url).netloc.lstrip("www.").lower()
                except Exception:
                    domain = ""
                hyperlinks.append({
                    "url": url,
                    "domain": domain,
                    "link_text": link_text or url,
                    "page": page_num + 1,
                })

    doc.close()

    full_text = "\n\n".join(pages)
    front_cutoff = max(1, n_pages // 5)
    back_cutoff = max(1, n_pages - n_pages // 5)

    return {
        "full_text":    full_text,
        "pages":        pages,
        "n_pages":      n_pages,
        "word_count":   len(full_text.split()),
        "hyperlinks":   hyperlinks,
        "front_matter": "\n\n".join(pages[:front_cutoff]),
        "back_matter":  "\n\n".join(pages[back_cutoff:]),
    }


def read_all_pdfs(pdf_dir: Path, state_filter: str | None = None) -> dict[str, dict]:
    """Read all PDFs and return {state_abbr: pdf_content_dict}."""
    meta = pd.read_csv(STATE_METADATA)
    if state_filter:
        meta = meta[meta["abbreviation"] == state_filter]

    pdfs = {}
    for _, row in meta.iterrows():
        abbr = row["abbreviation"]
        pdf_path = pdf_dir / f"{abbr}.pdf"
        if not pdf_path.exists():
            print(f"  [SKIP] {abbr}: PDF not found at {pdf_path}")
            continue
        try:
            content = read_pdf(pdf_path)
            pdfs[abbr] = content
            print(f"  [OK]   {abbr}: {content['n_pages']} pages, "
                  f"{content['word_count']} words, "
                  f"{len(content['hyperlinks'])} hyperlinks")
        except Exception as e:
            print(f"  [ERR]  {abbr}: {e}")

    return pdfs


# ══════════════════════════════════════════════════════════════════════════════
# DIMENSION 1: WHO PRODUCED THE DOCUMENT
# ══════════════════════════════════════════════════════════════════════════════

def extract_dim1(state: str, content: dict) -> dict:
    """Extract production metadata from a single PDF."""
    full = content["full_text"].lower()
    front = content["front_matter"].lower()
    front_orig = content["front_matter"]

    row = {"state": state, "word_count": content["word_count"]}

    # --- Issuing body type ---
    # Codes: 1=State DOE, 2=Governor/executive, 3=External org,
    #        4=Territory, 5=Multi-agency partnership
    if re.search(r"governor|lieutenant governor|executive office|innovateohio|"
                 r"secretary of education", full):
        row["issuing_body_type"] = 2
    elif re.search(r"michigan virtual|education initiative|improve llc|"
                   r"friday institute|contracted by|colorado education initiative",
                   full):
        row["issuing_body_type"] = 3
    elif re.search(r"puerto rico|departamento de educaci", full):
        row["issuing_body_type"] = 4
    elif re.search(r"in partnership with|collaboration between|"
                   r"jointly\s+(?:developed|produced)|"
                   r"commission for educational technology",
                   full):
        row["issuing_body_type"] = 5
    else:
        row["issuing_body_type"] = 1

    # --- Advisory group ---
    advisory_patterns = [
        r"advisory (?:group|committee|council|board|panel|team)",
        r"work(?:ing)?\s*group",
        r"steering committee",
        r"task\s*force",
        r"development (?:team|committee)",
        r"acknowledgements?\s*\n",
        r"contributors?\s*\n",
        r"developed (?:by|with|in collaboration)",
        r"work\s+team",
        r"computer science advisory council",
    ]
    row["has_advisory_group"] = int(any(
        re.search(pat, full) for pat in advisory_patterns
    ))

    # Count named members
    name_lines = re.findall(
        r"([A-Z][a-z]+ [A-Z][a-z]+(?:[-'][A-Z][a-z]+)?)\s*(?:,|–|-|\n)",
        front_orig
    )
    row["advisory_group_size"] = len(name_lines) if 3 <= len(name_lines) <= 200 else 0

    # Advisory group composition
    row["advisory_includes_industry"] = int(bool(re.search(
        r"(?:ceo|cto|founder|director).*(?:inc|llc|corp|tech)|"
        r"(?:google|microsoft|ibm|cisco|openai|amazon|meta|magicschool|sparkfun|"
        r"code\.org|aiEDU|bast ai|anthropic|canva)|"
        r"industry|business|corporate|private sector|venture|startup",
        front
    )))
    row["advisory_includes_educators"] = int(bool(re.search(
        r"teacher|educator|principal|superintendent|school district|"
        r"instructional|curriculum specialist|classroom|"
        r"librarian|media specialist|school counselor|"
        r"instructional technolog|technology\s+(?:coach|coordinator|specialist|director|supervisor)",
        front
    )))
    row["advisory_includes_community"] = int(bool(re.search(
        r"parent|family|community (?:member|leader|representative)|"
        r"pta|ptsa|civic|advocacy|"
        r"public\s+librar|civil\s+rights|"
        r"tribal|indigenous|native",
        front
    )))
    row["advisory_includes_higher_ed"] = int(bool(re.search(
        r"university|college|professor|ph\.?d|dean|faculty|"
        r"higher education|postsecondary|"
        r"assistant professor|associate professor|"
        r"research(?:er)?|fellow(?:ship)?|institute|"
        r"(?:uaa|unc|ncsu|nccu|eku|duke|stanford|mit|harvard|carnegie)",
        front
    )))

    # --- Student contributors ---
    named_student = re.search(
        r"student(?:s)?\s*(?:advisory|panel|group|members?)\s*[:.\n]"
        r"((?:\s*[A-Z][a-z]+ [A-Z][a-z]+[,\n]){2,})",
        front_orig
    )
    if named_student:
        row["student_contributors"] = 2
        row["student_contributor_detail"] = named_student.group(0)[:200]
    elif re.search(r"student (?:focus group|survey|feedback|consultation|"
                   r"engagement|input|voice|perspective|representative|ambassador)|"
                   r"(?:focus group|survey)s? (?:with|of|involving) student|"
                   r"student advisory|"
                   r"students? (?:contributed|participated|were (?:consulted|involved|engaged))|"
                   r"student voice|student survey|student input",
                   full):
        row["student_contributors"] = 1
        row["student_contributor_detail"] = "Group/anonymous student input detected"
    else:
        row["student_contributors"] = 0
        row["student_contributor_detail"] = ""

    # --- Higher education production role ---
    if re.search(r"(?:developed|created|produced|written|authored|prepared)\s+"
                 r"(?:by|in partnership with|in collaboration with).*"
                 r"(?:university|college|institute|friday institute)",
                 full):
        row["higher_ed_production_role"] = 1
    elif re.search(r"(?:university|college|professor|ph\.?d|faculty).*"
                   r"(?:advisory|committee|workgroup|steering|task\s*force)",
                   front):
        row["higher_ed_production_role"] = 1
    else:
        row["higher_ed_production_role"] = 0

    # --- Original empirical research ---
    research_patterns = [
        r"(\d[\d,]*)\s*(?:survey\s*)?respondent",
        r"(?:conducted|held|facilitated)\s*(\d+)\s*(?:focus group|interview|"
        r"town hall|listening session|roundtable|stakeholder session)",
        r"survey (?:of|with)\s*(\d[\d,]*)",
        r"(\d[\d,]*)\s*(?:educator|teacher|administrator|parent)s?\s*"
        r"(?:responded|surveyed|participated)",
        r"original (?:data|research|survey|study)",
        r"our\s+(?:survey|research|study|findings|data)\s+(?:show|indicate|reveal|found|suggest)",
        r"we\s+(?:surveyed|interviewed|conducted|collected|gathered|analyzed)",
        r"statewide\s+survey",
    ]
    row["has_original_research"] = int(any(
        re.search(pat, full) for pat in research_patterns
    ))

    # --- AI disclosure ---
    ai_patterns = [
        r"(?:this document|this guidance|this report|this framework)\s+"
        r"(?:was|has been)\s+(?:drafted|created|developed|written).*"
        r"(?:with|using).*(?:ai|artificial intelligence|chatgpt|claude|gemini|gpt)",
        r"(?:chatgpt|claude|gemini|gpt|ai tools?)\s*"
        r"(?:was|were)\s*(?:used|utilized|employed).*"
        r"(?:creation|drafting|development|writing|feedback|refinement)",
        r"ai (?:use\s*)?disclaimer",
        r"drafted with the assistance of artificial intelligence",
        r"ai.generated\s+(?:image|cover|art|illustration)",
        r"ai image generated",
        r"image generated (?:by|using|with|in)\s*(?:ai|dall|midjourney|adobe|firefly)",
    ]
    row["ai_creation_disclosed"] = int(any(
        re.search(pat, full) for pat in ai_patterns
    ))

    # --- Production breadth composite (0-4) ---
    row["dim1_production_breadth"] = (
        row["has_advisory_group"] +
        int(row["student_contributors"] > 0) +
        row["higher_ed_production_role"] +
        row["has_original_research"]
    )

    return row


# ══════════════════════════════════════════════════════════════════════════════
# DIMENSION 2: PEER STATE CITATIONS
# Expanded list covering all 33 states in corpus + known influential states
# ══════════════════════════════════════════════════════════════════════════════

PEER_STATE_SIGNALS = {
    "AK": {"text": [r"alaska\s+(?:strategic|framework|department|deed)"],
           "domains": ["education.alaska.gov"]},
    "CA": {"text": [r"california\s+(?:department|doe|framework|guidance|cde)",
                     r"\bcde\b.*california",
                     r"ca\s+(?:department|doe)\s+(?:of\s+)?education"],
           "domains": ["cde.ca.gov"]},
    "CO": {"text": [r"colorado\s+(?:roadmap|education initiative|guidance|dei|"
                     r"department|cde)",
                     r"colorado education initiative"],
           "domains": ["coloradoedinitiative.org", "cde.state.co.us"]},
    "CT": {"text": [r"connecticut\s+(?:commission|guidance|department)",
                     r"commission for educational technology"],
           "domains": ["ct.gov", "portal.ct.gov"]},
    "DE": {"text": [r"delaware\s+(?:department|guidance|doe)"],
           "domains": ["doe.k12.de.us", "education.delaware.gov"]},
    "GA": {"text": [r"georgia\s+(?:department|doe|guidance)"],
           "domains": ["gadoe.org"]},
    "HI": {"text": [r"hawai.?i\s+(?:state|department|doe)"],
           "domains": ["hawaiipublicschools.org", "help.hidoe.org"]},
    "KY": {"text": [r"kentucky\s+(?:department|doe|guidance|kde|framework)",
                     r"\bkde\b"],
           "domains": ["education.ky.gov"]},
    "LA": {"text": [r"louisiana\s+(?:department|doe|believes|guidance)"],
           "domains": ["louisianabelieves.com"]},
    "MA": {"text": [r"massachusetts\s+(?:department|guidance|doe|dese)",
                     r"\bdese\b.*massachusetts"],
           "domains": ["doe.mass.edu"]},
    "ME": {"text": [r"maine\s+(?:department|doe|guidance)"],
           "domains": ["maine.gov"]},
    "MI": {"text": [r"michigan\s+(?:virtual|department|guidance)",
                     r"michigan virtual"],
           "domains": ["michiganvirtual.org", "michigan.gov"]},
    "MN": {"text": [r"minnesota\s+(?:department|doe|guidance)"],
           "domains": ["education.mn.gov"]},
    "MO": {"text": [r"missouri\s+(?:department|dese|guidance)"],
           "domains": ["dese.mo.gov"]},
    "MS": {"text": [r"mississippi\s+(?:department|doe|guidance)"],
           "domains": ["mdek12.org"]},
    "MT": {"text": [r"montana\s+(?:office|opi|guidance|artificial)"],
           "domains": ["opi.mt.gov"]},
    "NC": {"text": [r"north carolina\s*(?:department|ncdpi|guidance|dpi)",
                     r"\bncdpi\b",
                     r"craft\s*(?:framework|2\.0|prompting)",
                     r"0 to infinity",
                     r"stellar pathway"],
           "domains": ["ncdpi.gov", "go.ncdpi.gov", "dpi.nc.gov"]},
    "ND": {"text": [r"north dakota\s+(?:department|guidance|framework)"],
           "domains": ["nd.gov"]},
    "NJ": {"text": [r"new jersey\s+(?:department|guidance|doe)"],
           "domains": ["nj.gov"]},
    "NM": {"text": [r"new mexico\s+(?:public|department|guidance|ped)"],
           "domains": ["webnew.ped.state.nm.us"]},
    "NV": {"text": [r"nevada\s+(?:department|doe|guidance|stellar)",
                     r"stellar\s+pathway"],
           "domains": ["doe.nv.gov"]},
    "OH": {"text": [r"ohio\s+(?:department|innovate|guidance|toolkit)",
                     r"innovateohio"],
           "domains": ["innovateohio.gov", "education.ohio.gov"]},
    "OK": {"text": [r"oklahoma\s+(?:state|department|sde|guidance)"],
           "domains": ["sde.ok.gov"]},
    "OR": {"text": [r"oregon\s+(?:department|ode|guidance|doe)",
                     r"\bode\b.*oregon",
                     r"developing policy and protocols.*generative ai.*k.12.*classrooms"],
           "domains": ["oregon.gov", "ode.state.or.us"]},
    "PR": {"text": [r"puerto rico\s+(?:department|departamento|guidance)"],
           "domains": ["de.pr.gov"]},
    "RI": {"text": [r"rhode island\s+(?:department|ride|guidance)",
                     r"\bride\b"],
           "domains": ["ride.ri.gov"]},
    "UT": {"text": [r"utah\s+(?:state|board|guidance|framework|usbe)"],
           "domains": ["schools.utah.gov"]},
    "VA": {"text": [r"virginia\s+(?:department|doe|guidance|vdoe)",
                     r"\bvdoe\b"],
           "domains": ["doe.virginia.gov"]},
    "WA": {"text": [r"washington\s+(?:state|ospi|office of superintendent|guidance)",
                     r"\bospi\b",
                     r"h[\s.-]*ai[\s.-]*h",
                     r"human[\s.-]*ai[\s.-]*human"],
           "domains": ["ospi.k12.wa.us", "k12.wa.us"]},
    "WI": {"text": [r"wisconsin\s+(?:department|dpi|guidance)"],
           "domains": ["dpi.wi.gov"]},
    "WV": {"text": [r"west virginia\s+(?:board|department|guidance)"],
           "domains": ["wvde.us"]},
    "WY": {"text": [r"wyoming\s+(?:department|wde|guidance)"],
           "domains": ["edu.wyoming.gov"]},
}


def extract_dim2(state: str, content: dict) -> dict:
    """Detect which other states' documents are explicitly referenced."""
    full_lower = content["full_text"].lower()
    link_domains = {h["domain"] for h in content["hyperlinks"]}

    cited_states = []
    for target, signals in PEER_STATE_SIGNALS.items():
        if target == state:
            continue

        text_hit = any(re.search(pat, full_lower) for pat in signals["text"])
        domain_hit = any(d in link_domains for d in signals["domains"])

        if text_hit or domain_hit:
            cited_states.append(target)

    return {
        "state": state,
        "peer_states_cited": ",".join(cited_states) if cited_states else "none",
        "dim2_peer_citation_count": len(cited_states),
    }


# ══════════════════════════════════════════════════════════════════════════════
# DIMENSION 3: LEGAL AUTHORITY CITATIONS
# Expanded with state-specific statutes and more federal laws
# ══════════════════════════════════════════════════════════════════════════════

LEGAL_SIGNALS = {
    # Federal education privacy laws
    "FERPA":          r"\bferpa\b|family educational rights and privacy",
    "COPPA":          r"\bcoppa\b|children.s online privacy protection",
    "CIPA":           r"\bcipa\b|children.s internet protection act",
    "PPRA":           r"\bppra\b|protection of pupil rights",
    # State-level statutes
    "state_statute":  (r"§\s*\d|revised statut|general statut|public act\s+\d|"
                       r"senate bill|house bill|[sh]\.?b\.?\s*\d|"
                       r"\b[A-Z]{2,3}\s+\d{2,}[.-]\d|"
                       r"r\.s\.\s*\d|ors\s+\d|osipa|sopipa|ccpa|"
                       r"student online personal information protection|"
                       r"student data transparency|"
                       r"(?:utah|california|oregon|kentucky|connecticut|west virginia|"
                       r"delaware|georgia|north carolina|new mexico|missouri|montana|"
                       r"mississippi|wisconsin|oklahoma|rhode island|ohio|virginia)\s+"
                       r"(?:code|statute|law|act|regulation)|"
                       r"(?:administrative\s+code|administrative\s+rule)|"
                       r"(?:kets|krs)\s+\d|"
                       r"u\.?s\.?c\.?\s+§|c\.f\.r\.\s+§|"
                       r"public law\s+\d"),
    # Executive orders
    "exec_order":     (r"executive order\s+\d|presidential (?:order|directive)|"
                       r"gubernatorial (?:order|directive)|"
                       r"executive order on (?:ai|artificial|safe)"),
    # ADA / Section 508 / accessibility law
    "ADA_508":        (r"\bada\b.*(?:compliance|accessible|disability)|"
                       r"section 508|americans with disabilities act|"
                       r"rehabilitation act.*section 504|"
                       r"section 504|"
                       r"individuals with disabilities education act|\bidea\b.*(?:compliance|special)"),
    # FTC regulations
    "FTC":            (r"\bftc\b|federal trade commission|"
                       r"ftc.*(?:rule|regulation|enforcement|guidance|children)"),
}


def extract_dim3(state: str, content: dict) -> dict:
    full_lower = content["full_text"].lower()
    row = {"state": state}

    for law, pattern in LEGAL_SIGNALS.items():
        row[f"cites_{law}"] = int(bool(re.search(pattern, full_lower)))

    row["dim3_federal_law_count"] = (
        row["cites_FERPA"] + row["cites_COPPA"] +
        row["cites_CIPA"] + row["cites_PPRA"] +
        row.get("cites_ADA_508", 0) + row.get("cites_FTC", 0)
    )
    row["dim3_legal_grounding"] = (
        row["dim3_federal_law_count"] +
        row["cites_state_statute"] + row["cites_exec_order"]
    )
    return row


# ══════════════════════════════════════════════════════════════════════════════
# DIMENSION 4: TECHNICAL / INDUSTRY CITATIONS
# Expanded commercial tool categories and technical framework detection
# ══════════════════════════════════════════════════════════════════════════════

INDUSTRY_DOMAINS = {
    "openai.com", "chatgpt.com", "chat.openai.com",
    "google.com", "blog.google", "cloud.google.com",
    "microsoft.com", "edudownloads.azureedge.net",
    "anthropic.com", "claude.ai",
    "meta.com", "ibm.com", "cisco.com", "nvidia.com", "apple.com",
    "magicschool.ai", "app.magicschool.ai",
    "khanacademy.org", "khanmigo.ai",
    "turnitin.com",
    "briskteaching.com",
    "canva.com",
    "coursera.org",
    "amiralearning.com",
    "dreambox.com",
    "autodraw.com",
    "cloudskillsboost.google",
    "applieddigitalskills.withgoogle.com",
}

# Tool categorization for epistemic analysis
COMMERCIAL_TOOLS = {
    # General-purpose LLMs
    "general_llm": {
        "ChatGPT":     r"\bchatgpt\b",
        "Copilot":     r"\bcopilot\b|microsoft copilot",
        "Gemini":      r"\bgemini\b|google gemini|bard",
        "Claude":      r"\bclaude\b(?:\s+(?:by\s+)?anthropic)?",
        "Perplexity":  r"\bperplexity\b",
        "Meta AI":     r"\bmeta\s+ai\b|llama\s+\d",
        "Grok":        r"\bgrok\b",
    },
    # Education-specific AI tools
    "education_ai": {
        "MagicSchool":   r"\bmagicschool\b",
        "Diffit":        r"\bdiffit\b",
        "Curipod":       r"\bcuripod\b",
        "Brisk":         r"\bbrisk\b",
        "SchoolAI":      r"\bschoolai\b",
        "Khanmigo":      r"\bkhanmigo\b",
        "Khan Academy":  r"khan\s*academy",
        "Turnitin":      r"\bturnitin\b",
        "QuestionWell":  r"\bquestion\s*well\b",
        "Almanack":      r"\balmanack\b",
        "EduCopilot":    r"\beducation\s*copilot\b|app\.educationcopilot",
        "Amira":         r"\bamira\b.*learning",
        "DreamBox":      r"\bdreambox\b",
    },
    # Creative / multimodal AI tools
    "creative_ai": {
        "DALL-E":      r"\bdall.e\b",
        "Midjourney":  r"\bmidjourney\b",
        "Adobe Firefly": r"adobe\s*firefly|firefly\b",
        "Stable Diffusion": r"stable\s*diffusion",
        "Sora":        r"\bsora\b.*(?:openai|video|ai)",
        "Runway":      r"\brunway\b.*(?:ml|ai|video)",
    },
}

TECH_FRAMEWORKS = {
    "cites_cybersecurity_framework":
        (r"\bnist\b.*(?:cybersecurity|csf)|"
         r"cis\s+(?:critical\s+)?controls|"
         r"cisecurity|center for internet security"),
    "cites_nist_ai_rmf":
        (r"nist\s+ai\s+(?:risk|rmf)|"
         r"ai\s+risk\s+management\s+framework|"
         r"nist\s+600"),
    "cites_bias_framework":
        (r"bias\s+(?:mitigation|detection|framework|audit)|"
         r"algorithmic\s+(?:audit|fairness|impact\s+assessment|accountability)|"
         r"ai\s+(?:ethics|fairness)\s+(?:framework|assessment|audit)"),
    "cites_ai_literacy_framework":
        (r"ai\s+literacy\s+framework|"
         r"ailiteracyframework|"
         r"long\s+and\s+magerko|"
         r"(?:ai|artificial intelligence)\s+literacy\s+(?:competenc|standard|progression)"),
    "cites_tpack":
        (r"\btpack\b|technological pedagogical content knowledge"),
    "cites_samr":
        (r"\bsamr\b|substitution.*augmentation.*modification.*redefinition"),
    "cites_udl":
        (r"\budl\b|universal design for learning|udlguidelines"),
    "cites_bloom":
        (r"bloom.s\s+(?:taxonomy|digital|revised)|"
         r"bloom.s\s+(?:and|with)\s+ai"),
}


def extract_dim4(state: str, content: dict) -> dict:
    full_lower = content["full_text"].lower()
    link_domains = {h["domain"] for h in content["hyperlinks"]}

    row = {"state": state}

    # --- Commercial tool detection by category ---
    all_tools_found = []
    for category, tools in COMMERCIAL_TOOLS.items():
        found_in_cat = []
        for tool_name, pattern in tools.items():
            if re.search(pattern, full_lower):
                found_in_cat.append(tool_name)
                all_tools_found.append(tool_name)
        row[f"tools_{category}"] = ",".join(found_in_cat) if found_in_cat else ""
        row[f"n_tools_{category}"] = len(found_in_cat)

    row["all_tools_named"] = ",".join(all_tools_found) if all_tools_found else ""
    row["n_tools_total"] = len(all_tools_found)
    row["names_commercial_tools"] = int(len(all_tools_found) > 0)

    # --- Technical framework detection ---
    for key, pattern in TECH_FRAMEWORKS.items():
        row[key] = int(bool(re.search(pattern, full_lower)))

    # --- Industry hyperlinks ---
    industry_link_count = sum(1 for d in link_domains if d in INDUSTRY_DOMAINS)
    row["industry_hyperlink_count"] = industry_link_count
    row["has_industry_links"] = int(industry_link_count > 0)

    # --- Composite ---
    row["dim4_technical_grounding"] = (
        row["names_commercial_tools"] +
        row["cites_cybersecurity_framework"] +
        row["cites_nist_ai_rmf"] +
        row["cites_bias_framework"] +
        row["has_industry_links"]
    )
    return row


# ══════════════════════════════════════════════════════════════════════════════
# DIMENSION 5: GOVERNANCE INFRASTRUCTURE REFERENCES
# Expanded with procurement, DPA, data classification, incident response
# ══════════════════════════════════════════════════════════════════════════════

GOVERNANCE_PATTERNS = {
    "references_AUP":
        (r"acceptable use polic|"
         r"responsible use polic|"
         r"technology use polic|"
         r"digital citizenship polic"),
    "has_vendor_evaluation":
        (r"vendor (?:evaluation|review|vetting|assessment|approval)|"
         r"procurement (?:checklist|process|criteria|tool)|"
         r"(?:privacy|data) (?:review|assessment|agreement)\s+"
         r"(?:required|process|before)|"
         r"app\s+(?:vetting|review|approval)|"
         r"software\s+(?:approval|vetting|review)\s+process|"
         r"(?:1edtech|student\s+data\s+privacy)\s+consortium|"
         r"data\s+privacy\s+agreement|dpa\b"),
    "has_data_governance":
        (r"data governance|data steward|data classification|"
         r"data retention|data minimiz|"
         r"personally identifiable information|\bpii\b|"
         r"data\s+(?:breach|incident)\s+(?:response|notification|protocol)|"
         r"data\s+(?:inventory|mapping|catalog)"),
    "has_incident_response":
        (r"incident\s+(?:response|reporting|management)\s+(?:plan|protocol|procedure)|"
         r"data\s+breach\s+(?:notification|response)|"
         r"security\s+incident"),
    "has_ai_specific_policy":
        (r"ai\s+(?:addendum|supplement)\s+(?:to|for)\s+(?:aup|acceptable use)|"
         r"ai\s+use\s+(?:policy|agreement|guidelines)\b|"
         r"generative\s+ai\s+(?:policy|agreement|guidelines)\b|"
         r"ai\s+acceptable\s+use|"
         r"ai\s+governance\s+(?:policy|framework|committee)"),
    "has_human_oversight":
        (r"human\s+(?:oversight|in\s+the\s+loop|review|judgment|decision\s*-?\s*making)|"
         r"ai\s+(?:should|must)\s+not\s+(?:make|replace|substitute)|"
         r"human\s+(?:must|should)\s+(?:review|verify|approve|validate)|"
         r"final\s+(?:decision|judgment)\s+(?:must|should)\s+(?:be\s+made\s+by|rest\s+with)\s+(?:a\s+)?human"),
}


def extract_dim5(state: str, content: dict) -> dict:
    full_lower = content["full_text"].lower()
    row = {"state": state}

    for key, pattern in GOVERNANCE_PATTERNS.items():
        row[key] = int(bool(re.search(pattern, full_lower)))

    row["dim5_governance_infra"] = sum(row[k] for k in GOVERNANCE_PATTERNS)
    return row


# ══════════════════════════════════════════════════════════════════════════════
# DIMENSION 6: EXTERNAL FRAMEWORK CITATIONS
# Comprehensive list of organizations and frameworks cited across states
# ══════════════════════════════════════════════════════════════════════════════

FRAMEWORK_SIGNALS = {
    # --- Professional / practitioner communities ---
    "cites_TeachAI":        {"text": r"\bteachai\b|teach\s*ai(?:\.org)?",
                             "domains": ["teachai.org"]},
    "cites_ISTE":           {"text": r"\biste\b|international society for "
                                      r"technology in education",
                             "domains": ["iste.org", "cdn.iste.org",
                                         "cms-live-media.iste.org"]},
    "cites_CodeOrg":        {"text": r"\bcode\.org\b",
                             "domains": ["code.org"]},
    "cites_AI4K12":         {"text": r"\bai4k12\b|five big ideas(?:\s+(?:in|of)\s+ai)?",
                             "domains": ["ai4k12.org"]},
    "cites_AIEDU":          {"text": r"\baiedu\b|ai education project",
                             "domains": ["aiedu.org"]},
    "cites_AIforEd":        {"text": r"ai\s*for\s*education|aiforeducation",
                             "domains": ["aiforeducation.io"]},
    "cites_CoSN":           {"text": r"\bcosn\b|consortium for school networking",
                             "domains": ["cosn.org"]},
    "cites_CGCS":           {"text": r"\bcgcs\b|council of the great city schools",
                             "domains": ["cgcs.org"]},
    "cites_CSTAchers":      {"text": r"\bcsta\b|csteachers|"
                                      r"computer science teachers association",
                             "domains": ["csteachers.org"]},
    # --- Digital safety / media literacy ---
    "cites_CommonSense":    {"text": r"common\s+sense\s+(?:media|education)",
                             "domains": ["commonsensemedia.org", "commonsense.org"]},
    "cites_DigitalPromise": {"text": r"digital\s+promise",
                             "domains": ["digitalpromise.org",
                                         "digitalpromise.dspacedirect.org"]},
    # --- Federal agencies ---
    "cites_US_DOE_AI":      {"text": (r"(?:u\.?s\.?\s+)?(?:department|dept)\.?\s+"
                                       r"of\s+education.*(?:artificial intelligence|"
                                       r"ai|future of teaching)|"
                                       r"office of educational technology.*ai|"
                                       r"ed\.?tech.*(?:ai|artificial)"),
                             "domains": ["ed.gov", "tech.ed.gov", "2.ed.gov"]},
    "cites_FTC_guidance":   {"text": r"federal trade commission|ftc.*(?:children|coppa|rule)",
                             "domains": ["ftc.gov"]},
    "cites_CISA":           {"text": r"\bcisa\b|cybersecurity and infrastructure security",
                             "domains": ["cisa.gov"]},
    "cites_NSF":            {"text": r"national science foundation|\bnsf\b.*(?:ai|fund|grant)",
                             "domains": ["nsf.gov"]},
    # --- International organizations ---
    "cites_UNESCO":         {"text": r"\bunesco\b",
                             "domains": ["unesco.org"]},
    "cites_WEF":            {"text": r"world economic forum|\bwef\b|future of jobs",
                             "domains": ["weforum.org", "3.weforum.org",
                                         "reports.weforum.org"]},
    "cites_OECD":           {"text": r"\boecd\b|organisation for economic co-?operation",
                             "domains": ["oecd.org", "oecd.ai"]},
    "cites_EU_AI_Act":      {"text": r"eu\s+ai\s+act|european\s+(?:union|commission).*ai|"
                                      r"artificial\s+intelligence\s+act.*europe",
                             "domains": ["commission.europa.eu", "europa.eu"]},
    # --- Think tanks / research orgs ---
    "cites_Brookings":      {"text": r"\bbrookings\b",
                             "domains": ["brookings.edu"]},
    "cites_RAND":           {"text": r"\brand\b.*(?:corporation|research|report)",
                             "domains": ["rand.org"]},
    "cites_NewAmerica":     {"text": r"new america",
                             "domains": ["newamerica.org"]},
    "cites_NCEE":           {"text": r"\bncee\b|national center on education and the economy",
                             "domains": ["ncee.org"]},
    # --- Teachers unions ---
    "cites_NEA":            {"text": r"\bnea\b|national education association",
                             "domains": ["nea.org"]},
    "cites_AFT":            {"text": r"\baft\b|american federation of teachers",
                             "domains": ["aft.org"]},
    # --- Academic publishers / research repositories ---
    "cites_academic":       {"text": r"\bdoi\.org\b|arxiv\.org|peer.reviewed|"
                                      r"(?:journal|proceedings)\s+of|"
                                      r"(?:published|appeared)\s+in",
                             "domains": ["doi.org", "arxiv.org", "eric.ed.gov",
                                         "jstor.org", "journals.sagepub.com",
                                         "tandfonline.com"]},
    # --- Pedagogical frameworks (already in Dim 4 but tracked here for breadth) ---
    "cites_CRAFT":          {"text": r"\bcraft\b.*(?:framework|prompt|2\.0)",
                             "domains": []},
    "cites_AILiteracy":     {"text": r"ai\s+literacy\s+framework|ailiteracyframework",
                             "domains": ["ailiteracyframework.org"]},
    # --- Accessibility / equity frameworks ---
    "cites_CAST_UDL":       {"text": r"\bcast\b.*(?:udl|universal design)|udlguidelines",
                             "domains": ["cast.org", "udlguidelines.cast.org"]},
    "cites_EdSafe":         {"text": r"\bedsafe\b",
                             "domains": ["edsafe.ai"]},
    # --- Partnership on AI ---
    "cites_PAI":            {"text": r"partnership on ai|synthetic media framework",
                             "domains": ["partnershiponai.org",
                                         "syntheticmedia.partnershiponai.org"]},
    # --- All4Ed ---
    "cites_All4Ed":         {"text": r"alliance for excellent education|\ball4ed\b",
                             "domains": ["all4ed.org"]},
    # --- CIRCLS ---
    "cites_CIRCLS":         {"text": r"\bcircls\b|center for integrative research",
                             "domains": ["circls.org"]},
}


def extract_dim6(state: str, content: dict) -> dict:
    full_lower = content["full_text"].lower()
    link_domains = {h["domain"] for h in content["hyperlinks"]}

    row = {"state": state}

    for key, signals in FRAMEWORK_SIGNALS.items():
        text_hit = bool(re.search(signals["text"], full_lower))
        domain_hit = any(d in link_domains for d in signals["domains"])
        row[key] = int(text_hit or domain_hit)

    # Sub-indices for epistemic community analysis
    row["idx_economic"]      = (row.get("cites_WEF", 0) +
                                row.get("cites_OECD", 0))
    row["idx_federal"]       = (row.get("cites_US_DOE_AI", 0) +
                                row.get("cites_FTC_guidance", 0) +
                                row.get("cites_CISA", 0) +
                                row.get("cites_NSF", 0))
    row["idx_professional"]  = (row.get("cites_TeachAI", 0) +
                                row.get("cites_ISTE", 0) +
                                row.get("cites_CommonSense", 0) +
                                row.get("cites_AI4K12", 0) +
                                row.get("cites_CodeOrg", 0) +
                                row.get("cites_AIEDU", 0) +
                                row.get("cites_AIforEd", 0) +
                                row.get("cites_CoSN", 0) +
                                row.get("cites_CSTAchers", 0) +
                                row.get("cites_CGCS", 0))
    row["idx_international"] = (row.get("cites_UNESCO", 0) +
                                row.get("cites_DigitalPromise", 0) +
                                row.get("cites_OECD", 0) +
                                row.get("cites_EU_AI_Act", 0))
    row["idx_think_tank"]    = (row.get("cites_Brookings", 0) +
                                row.get("cites_RAND", 0) +
                                row.get("cites_NewAmerica", 0) +
                                row.get("cites_NCEE", 0))
    row["idx_labor"]         = (row.get("cites_NEA", 0) +
                                row.get("cites_AFT", 0))
    row["idx_academic"]      = row.get("cites_academic", 0)

    # Total framework breadth (count of unique orgs/frameworks cited)
    core_frameworks = [
        "cites_TeachAI", "cites_ISTE", "cites_CodeOrg", "cites_AI4K12",
        "cites_AIEDU", "cites_AIforEd", "cites_CoSN", "cites_CGCS",
        "cites_CSTAchers", "cites_CommonSense", "cites_DigitalPromise",
        "cites_US_DOE_AI", "cites_FTC_guidance", "cites_CISA", "cites_NSF",
        "cites_UNESCO", "cites_WEF", "cites_OECD", "cites_EU_AI_Act",
        "cites_Brookings", "cites_RAND", "cites_NewAmerica", "cites_NCEE",
        "cites_NEA", "cites_AFT", "cites_academic",
        "cites_CRAFT", "cites_AILiteracy", "cites_CAST_UDL",
        "cites_EdSafe", "cites_PAI", "cites_All4Ed", "cites_CIRCLS",
    ]
    row["dim6_framework_breadth"] = sum(row.get(k, 0) for k in core_frameworks)

    return row


# ══════════════════════════════════════════════════════════════════════════════
# HYPERLINK CATEGORY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

DOMAIN_CATEGORY_RULES: dict[str, str] = {
    # Federal agencies
    "ed.gov": "federal_agency", "tech.ed.gov": "federal_agency",
    "2.ed.gov": "federal_agency",
    "whitehouse.gov": "federal_agency", "nsf.gov": "federal_agency",
    "nist.gov": "federal_agency", "gao.gov": "federal_agency",
    "ftc.gov": "federal_agency", "fcc.gov": "federal_agency",
    "cisa.gov": "federal_agency", "cdc.gov": "federal_agency",
    "ada.gov": "federal_agency", "justice.gov": "federal_agency",
    "congress.gov": "legal_framework", "ecfr.gov": "legal_framework",
    "law.cornell.edu": "legal_framework",
    # Industry / commercial
    "openai.com": "industry", "chatgpt.com": "industry",
    "chat.openai.com": "industry",
    "google.com": "industry", "blog.google": "industry",
    "cloud.google.com": "industry",
    "microsoft.com": "industry", "edudownloads.azureedge.net": "industry",
    "anthropic.com": "industry", "claude.ai": "industry",
    "meta.com": "industry", "ibm.com": "industry",
    "cisco.com": "industry", "nvidia.com": "industry",
    "magicschool.ai": "industry", "app.magicschool.ai": "industry",
    "khanacademy.org": "industry", "khanmigo.ai": "industry",
    "canva.com": "industry", "turnitin.com": "industry",
    "briskteaching.com": "industry", "coursera.org": "industry",
    "amiralearning.com": "industry", "dreambox.com": "industry",
    # Nonprofit / professional orgs
    "iste.org": "nonprofit_professional",
    "cdn.iste.org": "nonprofit_professional",
    "cms-live-media.iste.org": "nonprofit_professional",
    "teachai.org": "nonprofit_professional",
    "csteachers.org": "nonprofit_professional",
    "digitalpromise.org": "nonprofit_professional",
    "digitalpromise.dspacedirect.org": "nonprofit_professional",
    "code.org": "nonprofit_professional",
    "commonsensemedia.org": "nonprofit_professional",
    "commonsense.org": "nonprofit_professional",
    "ai4k12.org": "nonprofit_professional",
    "aiedu.org": "nonprofit_professional",
    "aiforeducation.io": "nonprofit_professional",
    "edsafe.ai": "nonprofit_professional",
    "cosn.org": "nonprofit_professional",
    "all4ed.org": "nonprofit_professional",
    "cgcs.org": "nonprofit_professional",
    "nea.org": "nonprofit_professional",
    "aft.org": "nonprofit_professional",
    "circls.org": "nonprofit_professional",
    "1edtech.org": "nonprofit_professional",
    "cast.org": "nonprofit_professional",
    "ailiteracyframework.org": "nonprofit_professional",
    "partnershiponai.org": "nonprofit_professional",
    "academicintegrity.org": "nonprofit_professional",
    "creativecommons.org": "nonprofit_professional",
    # Academic / research
    "doi.org": "academic_research", "arxiv.org": "academic_research",
    "eric.ed.gov": "academic_research", "jstor.org": "academic_research",
    "journals.sagepub.com": "academic_research",
    "tandfonline.com": "academic_research",
    "springer.com": "academic_research",
    "apastyle.apa.org": "academic_research",
    "chicagomanualofstyle.org": "academic_research",
    # International
    "unesco.org": "international_org", "oecd.org": "international_org",
    "europa.eu": "international_org",
    "commission.europa.eu": "international_org",
    # Think tanks / policy research
    "brookings.edu": "think_tank", "rand.org": "think_tank",
    "newamerica.org": "think_tank", "weforum.org": "think_tank",
    "3.weforum.org": "think_tank", "reports.weforum.org": "think_tank",
    "fas.org": "think_tank", "ncee.org": "think_tank",
    "edweek.org": "think_tank", "ascd.org": "think_tank",
    # News / media (not a source of authority but tracks information sources)
    "apnews.com": "news_media", "arstechnica.com": "news_media",
    "nytimes.com": "news_media", "washingtonpost.com": "news_media",
}


def classify_hyperlink_domain(domain: str) -> str:
    d = domain.lower().lstrip("www.")
    for frag in sorted(DOMAIN_CATEGORY_RULES, key=len, reverse=True):
        if frag in d:
            return DOMAIN_CATEGORY_RULES[frag]
    if d.endswith(".gov"):
        return "state_government"
    if d.endswith(".edu"):
        return "academic_research"
    if d.endswith(".int"):
        return "international_org"
    if d.endswith(".org"):
        return "nonprofit_other"
    return "unclear"


def analyze_hyperlinks(pdfs: dict[str, dict]) -> pd.DataFrame:
    all_links = []
    for state, content in pdfs.items():
        for h in content["hyperlinks"]:
            cat = classify_hyperlink_domain(h["domain"])
            all_links.append({
                "state": state,
                "domain": h["domain"],
                "url": h["url"][:150],
                "link_text": h["link_text"][:80],
                "category": cat,
            })

    if not all_links:
        return pd.DataFrame()

    df = pd.DataFrame(all_links)
    df.to_csv(TABLES_DIR / "rq1_all_hyperlinks.csv", index=False)

    counts = df.groupby(["state", "category"]).size().unstack(fill_value=0)
    counts["total"] = counts.sum(axis=1)

    return counts


# ══════════════════════════════════════════════════════════════════════════════
# AGGREGATE: BUILD DIMENSION SCORES, CLUSTER, TEST
# ══════════════════════════════════════════════════════════════════════════════

def build_all_dimensions(pdfs: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for state, content in pdfs.items():
        row = {}
        row.update(extract_dim1(state, content))
        row.update(extract_dim2(state, content))
        row.update(extract_dim3(state, content))
        row.update(extract_dim4(state, content))
        row.update(extract_dim5(state, content))
        row.update(extract_dim6(state, content))
        rows.append(row)

    return pd.DataFrame(rows).set_index("state")


def cluster_strategies(scores: pd.DataFrame, n_clusters: int = 4):
    from sklearn.preprocessing import StandardScaler

    # Use only the 6 core composite dimensions (exclude sub-components)
    dim_cols = [
        "dim1_production_breadth", "dim2_peer_citation_count",
        "dim3_legal_grounding", "dim4_technical_grounding",
        "dim5_governance_infra", "dim6_framework_breadth",
    ]
    dim_cols = [c for c in dim_cols if c in scores.columns]

    if len(scores) < n_clusters:
        scores["cluster"] = 0
        scores["legitimation_strategy"] = "Insufficient states"
        return scores, None

    scaler = StandardScaler()
    scaled = scaler.fit_transform(scores[dim_cols].values)
    dist = pdist(scaled, metric="euclidean")
    Z = linkage(dist, method="ward")
    k = min(n_clusters, len(scores))
    labels = fcluster(Z, t=k, criterion="maxclust")

    result = scores.copy()
    result["cluster"] = labels

    NAMES = {
        "dim1_production_breadth":  "Participatory process",
        "dim2_peer_citation_count": "Peer emulation",
        "dim3_legal_grounding":     "Legal mandate",
        "dim4_technical_grounding": "Technical/industry",
        "dim5_governance_infra":    "Governance infrastructure",
        "dim6_framework_breadth":   "Epistemic community",
    }

    # Use z-scored relative dominance so clusters aren't all named
    # after the dimension with the highest raw scale
    global_means = scores[dim_cols].mean()
    global_stds = scores[dim_cols].std().replace(0, 1)

    cluster_labels = {}
    used_names = set()
    for c in sorted(result["cluster"].unique()):
        subset = result[result["cluster"] == c][dim_cols]
        z_profile = (subset.mean() - global_means) / global_stds
        # Pick the most distinctive dimension not yet used
        for dim in z_profile.sort_values(ascending=False).index:
            name = NAMES.get(dim, dim)
            if name not in used_names:
                cluster_labels[c] = name
                used_names.add(name)
                break
        else:
            cluster_labels[c] = NAMES.get(z_profile.idxmax(), z_profile.idxmax())

    result["legitimation_strategy"] = result["cluster"].map(cluster_labels)
    return result, Z


def run_stat_tests(scores: pd.DataFrame, meta: pd.DataFrame,
                   link_counts: pd.DataFrame) -> str:
    results = {}
    dim_cols = [c for c in scores.columns if c.startswith("dim")]

    # H1: citation categories not uniform
    if not link_counts.empty:
        cats = [c for c in link_counts.columns
                if c not in {"total", "unclear", "state_government", "nonprofit_other"}]
        cats = [c for c in cats if c in link_counts.columns and link_counts[c].sum() > 0]
        if cats:
            observed = link_counts[cats].sum()
            n = observed.sum()
            if n > 0:
                expected = [n / len(cats)] * len(cats)
                chi2, p = stats.chisquare(observed.values, expected)
                results["H1_hyperlink_distribution"] = {
                    "test": "Chi-square GOF",
                    "chi2": round(float(chi2), 2),
                    "p": round(float(p), 4),
                    "dominant": observed.idxmax(),
                    "dominant_share": round(float(observed.max() / n), 3),
                }

    # H2: production breadth ~ framework breadth
    if all(c in scores.columns for c in ["dim1_production_breadth", "dim6_framework_breadth"]):
        d1, d6 = scores["dim1_production_breadth"], scores["dim6_framework_breadth"]
        if len(d1.dropna()) >= 5:
            corr, p = stats.spearmanr(d1, d6)
            results["H2_production_vs_framework"] = {
                "test": "Spearman",
                "r": round(float(corr), 3),
                "p": round(float(p), 4),
                "n": int(len(d1)),
            }

    # H3: legal grounding by region
    if "dim3_legal_grounding" in scores.columns and "region" in meta.columns:
        merged = scores.reset_index().merge(
            meta[["abbreviation", "region"]],
            left_on="state", right_on="abbreviation", how="left"
        )
        groups = [g["dim3_legal_grounding"].values
                  for _, g in merged.groupby("region") if len(g) >= 2]
        if len(groups) >= 2:
            stat, p = stats.kruskal(*groups)
            results["H3_legal_by_region"] = {
                "test": "Kruskal-Wallis",
                "H": round(float(stat), 2),
                "p": round(float(p), 4),
            }

    # H4: later documents have broader production
    if "dim1_production_breadth" in scores.columns and "publication_date" in meta.columns:
        merged = scores.reset_index().merge(
            meta[["abbreviation", "publication_date"]],
            left_on="state", right_on="abbreviation", how="left"
        )
        merged["publication_date"] = pd.to_datetime(merged["publication_date"],
                                                     errors="coerce")
        merged = merged.dropna(subset=["publication_date"])
        if len(merged) >= 5:
            days = (merged["publication_date"] - merged["publication_date"].min()).dt.days
            corr, p = stats.spearmanr(days, merged["dim1_production_breadth"])
            results["H4_production_over_time"] = {
                "test": "Spearman",
                "r": round(float(corr), 3),
                "p": round(float(p), 4),
            }

    # H5: production breadth ~ governance infrastructure
    if all(c in scores.columns for c in ["dim1_production_breadth", "dim5_governance_infra"]):
        d1, d5 = scores["dim1_production_breadth"], scores["dim5_governance_infra"]
        corr, p = stats.spearmanr(d1, d5)
        results["H5_production_vs_governance"] = {
            "test": "Spearman",
            "r": round(float(corr), 3),
            "p": round(float(p), 4),
        }

    # H6: document length ~ framework breadth
    if all(c in scores.columns for c in ["word_count", "dim6_framework_breadth"]):
        wc, d6 = scores["word_count"], scores["dim6_framework_breadth"]
        corr, p = stats.spearmanr(wc, d6)
        results["H6_length_vs_framework"] = {
            "test": "Spearman",
            "r": round(float(corr), 3),
            "p": round(float(p), 4),
        }

    report = "RQ1 STATISTICAL TESTS\n" + "=" * 60
    for name, result in results.items():
        report += f"\n\n{name}:\n{json.dumps(result, indent=2)}"
    return report


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════════════

def plot_production(scores: pd.DataFrame):
    cols = ["has_advisory_group", "student_contributors",
            "higher_ed_production_role", "has_original_research"]
    cols = [c for c in cols if c in scores.columns]
    if not cols:
        return

    df = scores[cols].copy()
    if "student_contributors" in df.columns:
        df["student_contributors"] = (df["student_contributors"] > 0).astype(int)
    df["total"] = df.sum(axis=1)
    df = df.sort_values("total", ascending=True).drop("total", axis=1)

    labels = {
        "has_advisory_group": "Advisory group",
        "student_contributors": "Student contributors",
        "higher_ed_production_role": "Higher ed involved",
        "has_original_research": "Original research",
    }
    colours = ["#378ADD", "#1D9E75", "#7F77DD", "#D85A30"]

    fig, ax = plt.subplots(figsize=(10, max(5, len(df) * 0.38)))
    bottom = np.zeros(len(df))
    for i, col in enumerate(cols):
        vals = df[col].values.astype(float)
        ax.barh(range(len(df)), vals, left=bottom,
                color=colours[i], label=labels.get(col, col),
                edgecolor="white", linewidth=0.3)
        bottom += vals

    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df.index, fontsize=8)
    ax.set_xlabel("Production legitimacy dimensions (0-4)")
    ax.set_title("RQ1 Dim 1: Who produced the document?",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "rq1_production_breadth")


def plot_legal(scores: pd.DataFrame):
    law_cols = [c for c in scores.columns if c.startswith("cites_") and
                c in ["cites_FERPA", "cites_COPPA", "cites_CIPA", "cites_PPRA",
                       "cites_state_statute", "cites_exec_order",
                       "cites_ADA_508", "cites_FTC"]]
    if not law_cols:
        return
    heat = scores[law_cols].copy()
    heat = heat.loc[heat.sum(axis=1).sort_values(ascending=False).index]
    heat = heat.rename(columns=lambda c: c.replace("cites_", "").replace("_", " "))

    fig, ax = plt.subplots(figsize=(9, max(5, len(heat) * 0.38)))
    sns.heatmap(heat, ax=ax, cmap="Blues", vmin=0, vmax=1,
                linewidths=0.4, linecolor="#f0f0f0",
                cbar=False, annot=True, fmt=".0f")
    ax.set_title("RQ1 Dim 3: Legal authority citations",
                 fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=30, labelsize=9)
    _save(fig, "rq1_legal_grounding")


def plot_frameworks(scores: pd.DataFrame, meta: pd.DataFrame):
    # Select the most informative framework columns
    fw_cols = [k for k in FRAMEWORK_SIGNALS if k in scores.columns]
    if not fw_cols:
        return

    # Filter to those with at least 2 citations
    fw_cols = [c for c in fw_cols if scores[c].sum() >= 2]
    if not fw_cols:
        return

    heat = scores[fw_cols].copy()
    heat = heat.loc[heat.sum(axis=1).sort_values(ascending=False).index]
    heat = heat.rename(columns=lambda c: c.replace("cites_", "").replace("_", " "))

    fig, ax = plt.subplots(figsize=(14, max(5, len(heat) * 0.42)))
    sns.heatmap(heat, ax=ax, cmap="Blues", vmin=0, vmax=1,
                linewidths=0.4, linecolor="#f0f0f0",
                cbar=False, annot=True, fmt=".0f")
    ax.set_title("RQ1 Dim 6: External framework / epistemic community citations",
                 fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    _save(fig, "rq1_framework_citations")


def plot_tools_by_category(scores: pd.DataFrame):
    """Stacked bar chart of commercial tools named, by category."""
    cat_cols = [c for c in scores.columns if c.startswith("n_tools_")]
    if not cat_cols:
        return

    df = scores[cat_cols].copy()
    df["total"] = df.sum(axis=1)
    df = df[df["total"] > 0].sort_values("total", ascending=True).drop("total", axis=1)
    if df.empty:
        return

    labels = {
        "n_tools_general_llm": "General LLMs",
        "n_tools_education_ai": "Education-specific AI",
        "n_tools_creative_ai": "Creative/Multimodal AI",
    }
    colours = ["#4C72B0", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(10, max(5, len(df) * 0.38)))
    bottom = np.zeros(len(df))
    for i, col in enumerate(cat_cols):
        if col not in df.columns:
            continue
        vals = df[col].values.astype(float)
        ax.barh(range(len(df)), vals, left=bottom,
                color=colours[i % len(colours)],
                label=labels.get(col, col),
                edgecolor="white", linewidth=0.3)
        bottom += vals

    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df.index, fontsize=8)
    ax.set_xlabel("Number of commercial AI tools named")
    ax.set_title("RQ1 Dim 4: Commercial AI tools named by category",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "rq1_tools_by_category")


def plot_dimension_heatmap(scores: pd.DataFrame, meta: pd.DataFrame):
    dim_cols = [c for c in scores.columns if c.startswith("dim")]
    if not dim_cols:
        return

    heat = scores[dim_cols].copy()
    heat = heat.loc[heat.sum(axis=1).sort_values(ascending=False).index]

    labels = {
        "dim1_production_breadth":  "Production\nbreadth",
        "dim2_peer_citation_count": "Peer state\ncitations",
        "dim3_legal_grounding":     "Legal\ngrounding",
        "dim4_technical_grounding": "Technical\ngrounding",
        "dim5_governance_infra":    "Governance\ninfra",
        "dim6_framework_breadth":   "Framework\nbreadth",
    }
    heat = heat.rename(columns=labels)

    fig, ax = plt.subplots(figsize=(10, max(6, len(heat) * 0.48)))
    sns.heatmap(heat, ax=ax, cmap="YlOrRd",
                linewidths=0.4, linecolor="#f0f0f0",
                annot=True, fmt=".0f",
                cbar_kws={"label": "Score"})
    ax.set_title("RQ1: Six dimensions of epistemic legitimacy",
                 fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=30, labelsize=9)
    _save(fig, "rq1_dimension_heatmap")


def plot_dendrogram(Z, scores: pd.DataFrame):
    if Z is None:
        return
    fig, ax = plt.subplots(figsize=(14, 5))
    dendrogram(Z, labels=scores.index.tolist(), ax=ax,
               leaf_rotation=45,
               color_threshold=0.6 * max(Z[:, 2]))
    ax.set_title("RQ1: States clustered by legitimation strategy",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Distance")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "rq1_legitimation_clusters")


def plot_epistemic_community_radar(scores: pd.DataFrame):
    """Radar/spider chart of epistemic community sub-indices by cluster."""
    idx_cols = [c for c in scores.columns if c.startswith("idx_")]
    if not idx_cols or "cluster" not in scores.columns:
        return

    cluster_means = scores.groupby("cluster")[idx_cols].mean()
    if len(cluster_means) < 2:
        return

    labels = [c.replace("idx_", "").replace("_", " ").title() for c in idx_cols]
    N = len(idx_cols)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

    for i, (cluster, vals) in enumerate(cluster_means.iterrows()):
        values = vals.values.tolist()
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2,
                color=colors[i % len(colors)],
                label=f"Cluster {cluster}")
        ax.fill(angles, values, alpha=0.15, color=colors[i % len(colors)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("RQ1: Epistemic community profiles by cluster",
                 fontsize=12, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0), fontsize=8)
    _save(fig, "rq1_epistemic_community_radar")


def plot_hyperlink_categories(link_counts: pd.DataFrame):
    if link_counts.empty:
        return

    cats = [c for c in link_counts.columns
            if c not in {"total"} and link_counts[c].sum() > 0]
    if not cats:
        return

    totals = link_counts[cats].sum(axis=1)
    totals = totals.replace(0, 1)
    props = link_counts[cats].div(totals, axis=0).fillna(0)
    props = props.loc[totals.sort_values(ascending=True).index]

    LINK_PALETTE = {
        "federal_agency": "#2166ac", "industry": "#d73027",
        "nonprofit_professional": "#4dac26", "academic_research": "#7b3294",
        "international_org": "#1a9641", "legal_framework": "#fdae61",
        "think_tank": "#abd9e9", "state_government": "#2166ac",
        "nonprofit_other": "#a6d96a", "news_media": "#fee08b",
        "unclear": "#cccccc",
    }

    fig, ax = plt.subplots(figsize=(12, max(5, len(props) * 0.42)))
    bottom = np.zeros(len(props))
    for cat in cats:
        colour = LINK_PALETTE.get(cat, "#cccccc")
        vals = props[cat].values
        ax.barh(range(len(props)), vals, left=bottom,
                color=colour, label=cat.replace("_", " ").title(),
                edgecolor="white", linewidth=0.3)
        bottom += vals

    ax.set_yticks(range(len(props)))
    ax.set_yticklabels(props.index, fontsize=8)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set_xlabel("Proportion of hyperlinks")
    ax.set_title("RQ1: Hyperlink destinations by actor type\n"
                 "(classified by domain, directly from PDFs)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=7, loc="lower right", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "rq1_hyperlink_categories")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def run_rq1(pdf_dir: Path = DATA_RAW, state_filter: str | None = None):
    print("\n" + "=" * 60)
    print("RQ1: EPISTEMIC LEGITIMACY  (reading PDFs directly)")
    print("=" * 60)

    meta = pd.read_csv(STATE_METADATA)
    if "publication_date" in meta.columns:
        meta["publication_date"] = pd.to_datetime(meta["publication_date"],
                                                   errors="coerce")

    # ── Read all PDFs ──────────────────────────────────────────────────────
    print("\n[1] Reading PDFs...")
    pdfs = read_all_pdfs(pdf_dir, state_filter)
    if not pdfs:
        print("[ERROR] No PDFs found")
        return
    print(f"\n  Read {len(pdfs)} PDFs")

    # ── Build all dimension scores ─────────────────────────────────────────
    print("\n[2] Extracting all six dimensions...")
    scores = build_all_dimensions(pdfs)
    scores.to_csv(TABLES_DIR / "rq1_dimension_scores.csv")

    dim_cols = [c for c in scores.columns if c.startswith("dim")]
    print("\n  Dimension summary:")
    print(scores[dim_cols].describe().round(2).to_string())

    # Print key findings per dimension
    print("\n  --- Dim 1: Production ---")
    print(f"  Advisory groups: {scores['has_advisory_group'].sum()} states")
    print(f"  Student contributors: {(scores['student_contributors'] > 0).sum()} states")
    print(f"  Higher ed involved: {scores['higher_ed_production_role'].sum()} states")
    print(f"  Original research: {scores['has_original_research'].sum()} states")
    print(f"  AI creation disclosed: {scores['ai_creation_disclosed'].sum()} states")

    print("\n  --- Dim 2: Peer citations ---")
    cited_any = (scores["dim2_peer_citation_count"] > 0).sum()
    print(f"  States citing another state: {cited_any}")
    for state in scores.index:
        d2 = extract_dim2(state, pdfs[state])
        if d2["dim2_peer_citation_count"] > 0:
            print(f"    {state} cites: {d2['peer_states_cited']}")

    print("\n  --- Dim 3: Legal ---")
    for law in LEGAL_SIGNALS:
        col = f"cites_{law}"
        if col in scores.columns:
            print(f"  {law}: {scores[col].sum()} states")

    print("\n  --- Dim 4: Tools ---")
    for cat in ["general_llm", "education_ai", "creative_ai"]:
        col = f"n_tools_{cat}"
        if col in scores.columns:
            total = scores[col].sum()
            n_states = (scores[col] > 0).sum()
            print(f"  {cat}: {total} mentions across {n_states} states")
    for fw in TECH_FRAMEWORKS:
        if fw in scores.columns:
            print(f"  {fw.replace('cites_', '')}: {scores[fw].sum()} states")

    print("\n  --- Dim 5: Governance ---")
    for key in GOVERNANCE_PATTERNS:
        if key in scores.columns:
            print(f"  {key}: {scores[key].sum()} states")

    print("\n  --- Dim 6: Frameworks ---")
    for fw in FRAMEWORK_SIGNALS:
        if fw in scores.columns and scores[fw].sum() > 0:
            print(f"  {fw.replace('cites_', '')}: {scores[fw].sum()} states")

    # ── Hyperlink analysis ─────────────────────────────────────────────────
    print("\n[3] Classifying hyperlinks by domain...")
    link_counts = analyze_hyperlinks(pdfs)
    if not link_counts.empty:
        link_counts.to_csv(TABLES_DIR / "rq1_hyperlink_category_counts.csv")
        total_links = link_counts["total"].sum()
        print(f"\n  Hyperlinks classified: {total_links}")
        cats = [c for c in link_counts.columns if c != "total"]
        totals = link_counts[cats].sum().sort_values(ascending=False)
        for cat, n in totals.items():
            pct = n / total_links * 100
            print(f"    {cat}: {n} ({pct:.1f}%)")

    # ── Clustering ─────────────────────────────────────────────────────────
    print("\n[4] Clustering legitimation strategies...")
    clustered, Z = cluster_strategies(scores, n_clusters=4)
    clustered.to_csv(TABLES_DIR / "rq1_legitimation_clusters.csv")

    for strategy in sorted(clustered["legitimation_strategy"].unique()):
        subset = clustered[clustered["legitimation_strategy"] == strategy]
        print(f"\n  {strategy} ({len(subset)} states):")
        print(f"    {subset.index.tolist()}")
        print(f"    Profile: {subset[dim_cols].mean().round(1).to_dict()}")

    # ── Statistical tests ──────────────────────────────────────────────────
    print("\n[5] Statistical tests...")
    report = run_stat_tests(scores, meta, link_counts)
    (TABLES_DIR / "rq1_stat_tests.txt").write_text(report)
    print(report)

    # ── Figures ────────────────────────────────────────────────────────────
    print("\n[6] Generating figures...")
    plot_production(scores)
    plot_legal(scores)
    plot_frameworks(scores, meta)
    plot_tools_by_category(scores)
    plot_dimension_heatmap(scores, meta)
    if Z is not None:
        plot_dendrogram(Z, clustered)
        plot_epistemic_community_radar(clustered)
    plot_hyperlink_categories(link_counts)

    print("\n" + "=" * 60)
    print("RQ1 COMPLETE")
    print("=" * 60)

    return {"scores": scores, "clusters": clustered, "links": link_counts}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", default=None)
    ap.add_argument("--state", default=None)
    args = ap.parse_args()

    pdf_dir = Path(args.pdf_dir) if args.pdf_dir else DATA_RAW
    run_rq1(pdf_dir=pdf_dir, state_filter=args.state)
