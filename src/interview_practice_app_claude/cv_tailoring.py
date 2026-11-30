"""Tailored CV and motivation letter (tab 4): LLM rewrite from tab 1's information only, ATS check, DOCX/PDF export.

The LLM returns structured JSON (schemas.TailoredCV / TailoredLetter); the app renders the documents itself, so the
layout is always ATS-friendly: one column, real text, standard headings and fonts, no tables, images, text boxes or
headers/footers. The ATS check is deterministic (no extra API call).
"""
import datetime
import hashlib
import io
import re
import unicodedata
from xml.sax.saxutils import escape

import streamlit as st

import info_acquisition as info
import llm_api
import schemas
from cost_tokens import AppError

# ---------------------------------------------------------------- prompts
SOURCE_RULES = (
    "\n- Use only facts stated in the candidate's documents above (CV, motivation letter and 'Topics Not an Exact "
    "Match'). Never invent employers, job titles, dates, degrees, certificates, numbers, tools, skills or contact "
    "details.\n"
    "- Use the job description only to select, order and word the candidate's real experience: reuse its exact terms "
    "where the documents show that experience. A requirement the documents do not support is never claimed.\n"
    "- 'Topics Not an Exact Match' lists topics where the candidate has limited experience: never present them as "
    "strengths or as experience.\n"
    "- Plain text only: no Markdown, tables, icons, emojis or decorative symbols.")
TAILOR_CV_TASK = (
    "{ctx}\n\nTask: Rewrite the candidate's CV for the job above so that it passes applicant tracking systems (ATS) "
    "and convinces a recruiter." + SOURCE_RULES +
    "\n- Keep every position and degree, newest first; shorten roles that are not relevant to this job instead of "
    "dropping them. Keep results and numbers exactly as stated.")
TAILOR_LETTER_TASK = (
    "{ctx}\n\nToday's date: {today}.\n\nTask: Rewrite the candidate's motivation letter for the job above (if no "
    "motivation letter is provided, write one from the CV). Name the company and the position as written in the job "
    "description." + SOURCE_RULES +
    "\n- Be concrete and personal: link two or three of the candidate's real achievements to the main requirements; "
    "no clichés or generic phrases.")
OUTPUT_LANGUAGE = "the language of the job description"

# ---------------------------------------------------------------- ATS check configuration
STANDARD_HEADINGS = {  # common section headings ATS parsers recognise (English, German, Spanish, French)
    "summary", "professional summary", "profile", "professional profile", "career summary", "about me", "profil",
    "kurzprofil", "berufliches profil", "zusammenfassung", "perfil", "perfil profesional", "resumen",
    "resumen profesional", "profil professionnel", "résumé",
    "skills", "key skills", "core skills", "technical skills", "core competencies", "competencies", "kenntnisse",
    "fähigkeiten", "kompetenzen", "fachkenntnisse", "fachkompetenzen", "it-kenntnisse", "habilidades",
    "competencias", "conocimientos", "compétences",
    "experience", "work experience", "professional experience", "employment history", "work history",
    "berufserfahrung", "beruflicher werdegang", "berufspraxis", "experiencia", "experiencia profesional",
    "experiencia laboral", "expérience", "expérience professionnelle",
    "education", "academic background", "ausbildung", "bildung", "bildungsweg", "studium", "akademischer werdegang",
    "educación", "formación", "formación académica", "formation",
}
KEYWORD_PASS, KEYWORD_WARN = 70, 50          # % of the job description's ATS keywords found in the CV
WORDS_MIN, WORDS_MAX = 350, 1100             # about one to two pages
MAX_BULLET_WORDS = 30
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"\+?\d[\d\s()/.-]{6,}\d")
NUMBER = re.compile(r"(?<!\w)\d+(?:[.,]\d+)*")       # not C1, EC2 or Python3 (levels and names)
DATE_MONTH = re.compile(r"\b\d{1,2}[./](?=\d{4}\b)")   # the month in 03/2021 or 03.2021
POINTS = {"Pass": 1.0, "Warning": 0.5, "Fail": 0.0}


# ================================================================ LLM calls
def fingerprint() -> str:
    """Changes whenever the information in tab 1 changes, so stale results can be flagged."""
    ss = st.session_state
    parts = [info.doc(k) for k in info.DOC_FIELDS] + [str(ss.get("job_role"))]
    return hashlib.sha256("\x00".join(parts).encode()).hexdigest()


def tailor_cv(ctx: str) -> dict:
    return llm_api.ask_json(TAILOR_CV_TASK.format(ctx=ctx), schemas.TailoredCV, 6000,
                            language=OUTPUT_LANGUAGE).model_dump()


def tailor_letter(ctx: str) -> dict:
    return llm_api.ask_json(TAILOR_LETTER_TASK.format(ctx=ctx, today=f"{datetime.date.today():%Y-%m-%d}"),
                            schemas.TailoredLetter, 2500, language=OUTPUT_LANGUAGE).model_dump()


def run_tailoring():
    R = st.session_state.results
    if not info.doc("jd") or not info.doc("cv"):
        st.warning("A job description and a CV are required (tab 'Information Required').")
        return
    ctx, fp = info.context(), fingerprint()
    with st.status("Tailoring your documents...", expanded=True) as status:
        for key, label, build in (("tailored_cv", "CV", tailor_cv), ("tailored_letter", "Motivation letter",
                                                                      tailor_letter)):
            status.write(f"{label}...")
            try:
                R[key] = build(ctx)
                R[f"{key}_inputs"] = fp
            except AppError as e:  # keep the other document and earlier results
                st.error(f"{label}: {e}")
                if "limit reached" in str(e):
                    break
        status.update(label="Tailoring finished", state="complete")


# ================================================================ document blocks (shared by preview and exports)
def cv_blocks(cv: dict) -> list[tuple[str, str]]:
    """The CV as (kind, text) blocks; kinds: name, line, heading, entry, meta, bullet, para."""
    b, h = [], cv["headings"]
    if cv["name"]:
        b.append(("name", cv["name"]))
    if cv["headline"]:
        b.append(("line", cv["headline"]))
    if cv["contact"]:
        b.append(("line", " | ".join(cv["contact"])))
    if cv["summary"]:
        b += [("heading", h["summary"]), ("para", cv["summary"])]
    if cv["skills"]:
        b += [("heading", h["skills"]), ("para", ", ".join(cv["skills"]))]
    for key in ("experience", "education"):
        if cv[key]:
            b.append(("heading", h[key]))
            for e in cv[key]:
                b.append(("entry", ", ".join(x for x in (e["title"], e["organisation"]) if x)))
                if meta := " | ".join(x for x in (e["location"], e["dates"]) if x):
                    b.append(("meta", meta))
                b += [("bullet", x) for x in e["bullets"]]
    for s in cv["other_sections"]:
        b.append(("heading", s["heading"]))
        b += [("bullet", x) for x in s["items"]]
    return b


def letter_blocks(letter: dict, cv: dict | None) -> list[tuple[str, str]]:
    """Sender (from the tailored CV), recipient, date, subject, body and signature."""
    cv = cv or {}
    b = [("line", x) for x in [cv.get("name", "")] + cv.get("contact", []) if x]
    if b:
        b.append(("gap", ""))
    if letter["recipient"]:
        b += [("line", x) for x in letter["recipient"]] + [("gap", "")]
    if letter["date_line"]:
        b += [("line", letter["date_line"]), ("gap", "")]
    if letter["subject"]:
        b.append(("entry", letter["subject"]))
    b += [("para", x) for x in [letter["salutation"], *letter["paragraphs"], letter["closing"]] if x]
    if cv.get("name"):
        b.append(("line", cv["name"]))
    return b


def plain_text(blocks) -> str:
    return "\n".join(text for _, text in blocks)


def _md_escape(text: str) -> str:  # `$` would start LaTeX in st.markdown, `*`/`_`/`#` formatting
    return re.sub(r"([\\`*_\[\]#$<>~|])", r"\\\1", text)


def to_markdown(blocks) -> str:
    out, prev = [], None
    for kind, text in blocks:
        t = _md_escape(text)
        piece = {"name": f"#### {t}", "heading": f"##### {t}", "entry": f"**{t}**", "meta": f"*{t}*",
                 "bullet": f"- {t}", "gap": ""}.get(kind, t)
        same_group = prev == kind and kind in ("line", "bullet")
        out.append(("  \n" if kind == "line" else "\n") if same_group else "\n\n")
        out.append(piece)
        prev = kind
    return "".join(out).strip()


def to_docx(blocks, title: str) -> bytes:
    """Single-column Word document with real heading and list styles (what ATS parsers read best)."""
    import docx
    from docx.shared import Cm, Pt
    d = docx.Document()
    d.core_properties.title = title
    for section in d.sections:
        section.left_margin = section.right_margin = section.top_margin = section.bottom_margin = Cm(2)
    normal = d.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(11)
    for kind, text in blocks:
        if kind == "heading":
            d.add_heading(text, level=1)
            continue
        if kind == "bullet":
            p = d.add_paragraph(text, style="List Bullet")
        else:
            p = d.add_paragraph()
            run = p.add_run(text)
            run.bold = kind in ("name", "entry")
            run.italic = kind == "meta"
            if kind == "name":
                run.font.size = Pt(18)
        p.paragraph_format.space_after = Pt(6 if kind in ("para", "name") else 0)
        if kind == "entry":
            p.paragraph_format.space_before = Pt(6)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def to_pdf(blocks, title: str) -> bytes:
    """Text-based single-column PDF in a standard font (selectable text, no images or tables)."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    base = ParagraphStyle("base", fontName="Helvetica", fontSize=10.5, leading=14)
    styles = {
        "name": ParagraphStyle("name", base, fontName="Helvetica-Bold", fontSize=18, leading=22, spaceAfter=4),
        "line": base,
        "para": ParagraphStyle("para", base, spaceAfter=7),
        "heading": ParagraphStyle("heading", base, fontName="Helvetica-Bold", fontSize=12.5, leading=16,
                                  spaceBefore=10, spaceAfter=4),
        "entry": ParagraphStyle("entry", base, fontName="Helvetica-Bold", spaceBefore=5),
        "meta": ParagraphStyle("meta", base, fontName="Helvetica-Oblique", fontSize=10, spaceAfter=2),
        "bullet": ParagraphStyle("bullet", base, leftIndent=12, bulletIndent=2, spaceAfter=1),
    }
    story = []
    for kind, text in blocks:
        if kind == "gap":
            story.append(Spacer(1, 10))
        else:
            story.append(Paragraph(escape(text), styles.get(kind, base), bulletText="•" if kind == "bullet" else None))
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                      bottomMargin=2 * cm, title=title).build(story)
    return buf.getvalue()


# ================================================================ ATS check (deterministic, no API call)
def _norm(text: str) -> str:
    return re.sub(r"[\s\-‐–—/]+", " ", text.lower())


def keyword_coverage(keywords, text: str) -> tuple[list, list]:
    """(found, missing) keywords; whole-word, case-insensitive, hyphen/space/slash-insensitive."""
    t = _norm(text)
    found = [k for k in keywords if re.search(r"(?<!\w)" + re.escape(_norm(k).strip()) + r"(?!\w)", t)]
    return found, [k for k in keywords if k not in found]


def unsupported_numbers(text: str, source: str) -> list[str]:
    """Numbers in the generated text that don't occur in the source documents (possible invented facts)."""
    def nums(s):
        return {re.sub(r"\D", "", n).lstrip("0") or "0" for n in NUMBER.findall(DATE_MONTH.sub("", s))}
    src = nums(source)
    return sorted(n for n in nums(text) if n not in src)


def _pct(part: int, whole: int) -> int:
    return round(100 * part / whole) if whole else 0


def ats_check(cv: dict, original_cv: str, source: str) -> dict:
    """Rule-based ATS check of the tailored CV; source = the candidate's own documents (CV, letter, gaps)."""
    rows, text = [], plain_text(cv_blocks(cv))

    def add(check, ok, warn, detail):
        rows.append({"Check": check, "Result": "Pass" if ok else "Warning" if warn else "Fail", "Details": detail})

    contact = " ".join(cv["contact"])
    has_mail, has_phone = bool(EMAIL.search(contact)), bool(PHONE.search(contact))
    add("Contact details", has_mail and has_phone, has_mail or has_phone,
        "Email and phone found." if has_mail and has_phone else
        "Missing: " + ", ".join(x for x, ok in (("email", has_mail), ("phone", has_phone)) if not ok)
        + " - add it to your CV in tab 1.")

    headings = list(cv["headings"].values())
    odd = [h for h in headings if h.strip().lower() not in STANDARD_HEADINGS]
    add("Standard section headings", not odd, True,
        "All main headings are standard." if not odd else
        "Uncommon heading(s): " + ", ".join(f"'{h}'" for h in odd) + " - ATS may not map them to a section.")

    empty = [cv["headings"][k] for k in ("summary", "skills", "experience", "education") if not cv[k]]
    add("Main sections filled", not empty, len(empty) == 1,
        "Summary, skills, experience and education are present." if not empty else "Empty: " + ", ".join(empty))

    found, missing = keyword_coverage(cv["ats_keywords"], text)
    orig_found, _ = keyword_coverage(cv["ats_keywords"], original_cv)
    cov, orig = _pct(len(found), len(cv["ats_keywords"])), _pct(len(orig_found), len(cv["ats_keywords"]))
    add("Job description keywords", cov >= KEYWORD_PASS, cov >= KEYWORD_WARN,
        f"{len(found)} of {len(cv['ats_keywords'])} keywords ({cov}%, original CV {orig}%). Target: "
        f"{KEYWORD_PASS}%+. Add missing ones only if they are true.")

    entries = cv["experience"] + cv["education"]
    undated = [e["title"] for e in entries if not re.search(r"\d{4}", e["dates"])]
    add("Dates for every entry", not undated, True,
        "Every position and degree has a year." if not undated else
        "No year: " + ", ".join(undated[:5]) + " - ATS calculate experience from dates.")

    long_bullets = [b for e in entries for b in e["bullets"] if len(b.split()) > MAX_BULLET_WORDS]
    add("Concise bullet points", not long_bullets, True,
        f"All bullets have at most {MAX_BULLET_WORDS} words." if not long_bullets else
        f"{len(long_bullets)} bullet(s) longer than {MAX_BULLET_WORDS} words.")

    words = len(text.split())
    add("Length", WORDS_MIN <= words <= WORDS_MAX, True,
        f"{words} words (about one to two pages: {WORDS_MIN}-{WORDS_MAX}).")

    symbols = sorted({c for c in text if unicodedata.category(c) in ("So", "Co", "Cs")})
    add("No icons or special symbols", not symbols, True,
        "Plain text only." if not symbols else "Found: " + " ".join(symbols) + " - ATS may misread them.")

    invented = unsupported_numbers(text, source)
    add("Numbers traceable to your documents", not invented, True,
        "Every number appears in your documents." if not invented else
        "Not found in your documents: " + ", ".join(invented[:10]) + " - check these facts before sending.")

    add("ATS-friendly layout", True, True, "Single column, real text, standard fonts and headings; no tables, "
        "images, text boxes or headers/footers (DOCX and PDF export).")

    score = round(100 * sum(POINTS[r["Result"]] for r in rows) / len(rows))
    return {"rows": rows, "score": score, "found": found, "missing": missing, "coverage": cov, "original": orig}


# ================================================================ tab UI
def _file_stem(cv: dict | None, kind: str) -> str:
    name = re.sub(r"\W+", "_", (cv or {}).get("name", "")).strip("_")
    return f"{kind}_{name}" if name else kind


def _badges(items, color: str) -> str:
    return " ".join(f":{color}-badge[{re.sub(r'[\[\]]', '', k)}]" for k in items)


def render_downloads(blocks, title: str, stem: str, key: str):
    with st.container(horizontal=True):
        st.download_button("Download DOCX", lambda: to_docx(blocks, title), f"{stem}.docx", key=f"{key}_docx",
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                           icon=":material/download:", type="primary", on_click="ignore")
        st.download_button("Download PDF", lambda: to_pdf(blocks, title), f"{stem}.pdf", "application/pdf",
                           key=f"{key}_pdf", icon=":material/picture_as_pdf:", on_click="ignore")
        st.download_button("Download TXT", plain_text(blocks), f"{stem}.txt", "text/plain", key=f"{key}_txt",
                           icon=":material/description:", on_click="ignore")


def render_cv(cv: dict):
    source = "\n".join(info.doc(k) for k in ("cv", "motivation", "gaps"))
    ats = ats_check(cv, info.doc("cv"), source)
    with st.container(border=True):
        st.markdown("**ATS check**")
        c = st.columns(3)
        c[0].metric("ATS score", f"{ats['score']}/100", help="Pass = 1, warning = 0.5, fail = 0 point per check.",
                    border=True)
        c[1].metric("Keyword coverage", f"{ats['coverage']}%", f"{ats['coverage'] - ats['original']:+d} pts vs. "
                    "original CV", border=True)
        c[2].metric("Checks passed", f"{sum(r['Result'] == 'Pass' for r in ats['rows'])} of {len(ats['rows'])}",
                    border=True)
        st.dataframe(ats["rows"], hide_index=True, alt="ATS check results per rule",
                     column_config={"Details": st.column_config.TextColumn(width="large")})
        if ats["found"]:
            st.markdown("**Keywords found:** " + _badges(ats["found"], "green"))
        if ats["missing"]:
            st.markdown("**Keywords missing:** " + _badges(ats["missing"], "orange"))
            st.caption("Add a missing keyword to your CV in tab 1 only if you really have that experience, then tailor "
                       "again.")
    if cv["not_supported"]:
        st.warning("\n".join(f"- {x}" for x in cv["not_supported"]), title="Not added - your documents don't show "
                   "these requirements", icon=":material/info:")
    blocks = cv_blocks(cv)
    render_downloads(blocks, f"CV {cv['name']}".strip(), _file_stem(cv, "CV"), "cv")
    with st.container(border=True):
        st.markdown(to_markdown(blocks))
    with st.expander("What was changed"):
        st.markdown("\n".join(f"- {_md_escape(x)}" for x in cv["changes"]) or "-")


def render_letter(letter: dict, cv: dict | None):
    blocks = letter_blocks(letter, cv)
    text = plain_text(blocks)
    source = "\n".join(info.doc(k) for k in info.DOC_FIELDS)  # the letter may cite the job ad (e.g. a reference no.)
    words = sum(len(p.split()) for p in letter["paragraphs"])
    st.caption(f"{words} words in the body (recommended: 250-400).")
    if invented := unsupported_numbers(text, source + "\n" + letter["date_line"]):
        st.warning("Not found in your documents: " + ", ".join(invented[:10]) + ". Check these facts before sending.",
                   title="Numbers to check", icon=":material/fact_check:")
    if not cv:
        st.info("Tailor the CV as well to add your name and contact details to the letter.")
    render_downloads(blocks, "Motivation letter", _file_stem(cv, "Motivation_letter"), "letter")
    with st.container(border=True):
        st.markdown(to_markdown(blocks))
    with st.expander("What was changed"):
        st.markdown("\n".join(f"- {_md_escape(x)}" for x in letter["changes"]) or "-")


def render_tailoring_tab():
    R = st.session_state.results
    st.caption("Rewrites your CV and motivation letter for this job, using only the information in tab "
               "'Information Required' (job description, CV, motivation letter, topics not an exact match and the "
               "job position type). Nothing is invented: requirements your documents don't support are listed instead "
               "of added. The CV is checked against common ATS rules; both documents can be downloaded as DOCX, PDF "
               "or TXT. The documents are written in the language of the job description.")
    cv, letter = R.get("tailored_cv"), R.get("tailored_letter")
    if st.button("Tailor again" if cv or letter else "Tailor CV and motivation letter", type="primary",
                 icon=":material/edit_document:"):
        run_tailoring()
        cv, letter = R.get("tailored_cv"), R.get("tailored_letter")
    if not (cv or letter):
        return
    fp = fingerprint()
    if any(R.get(f"{k}_inputs") != fp for k in ("tailored_cv", "tailored_letter") if R.get(k)):
        st.warning("The information in tab 'Information Required' changed since the documents were tailored. "
                   "Tailor again to use it.", icon=":material/sync_problem:")
    cv_tab, letter_tab = st.tabs(["Tailored CV", "Motivation letter"])
    with cv_tab:
        render_cv(cv) if cv else st.info("The CV could not be tailored - try again.")
    with letter_tab:
        render_letter(letter, cv) if letter else st.info("The motivation letter could not be tailored - try again.")
