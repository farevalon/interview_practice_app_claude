"""PDF report: export the whole session (ReportLab Platypus)."""
import datetime
import io
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from cost_tokens import usage_rows
from info_acquisition import DOC_FIELDS
from llm_api import OVERALL_SECTIONS, roadmap_md


def save_pdf(data: bytes, folder) -> "Path":
    """Write the PDF to <folder>/interview_session_YYYY-MM-DD_HH-MM-SS.pdf (folder is created if missing)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"interview_session_{datetime.datetime.now():%Y-%m-%d_%H-%M-%S}.pdf"
    path.write_bytes(data)
    return path


def _md(line: str) -> str:
    """Escape for ReportLab and convert minimal Markdown (**bold**, `code`)."""
    line = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    line = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
    return re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", line)


def build_pdf(ss, questions) -> bytes:
    """ss = st.session_state, questions = [(question_id, question_text), ...]."""
    sty = getSampleStyleSheet()
    body, small = sty["BodyText"], sty["BodyText"].clone("small", fontSize=7.5, leading=9)
    story, R = [], ss.get("results", {})

    def h(t, s="Heading2"):
        story.append(Paragraph(_md(t), sty[s]))

    def p(text):
        for raw in str(text or "").splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                story.append(Paragraph(_md(line.lstrip("# ")), sty["Heading4"]))
            elif line[:2] in ("- ", "* "):
                story.append(Paragraph("&bull; " + _md(line[2:]), body))
            else:
                story.append(Paragraph(_md(line), body))

    def img(data, width=14 * cm):
        w, hgt = ImageReader(io.BytesIO(data)).getSize()
        story.append(Image(io.BytesIO(data), width=width, height=width * hgt / w))

    h("Interview Preparation Session", "Title")
    p(f"Created {datetime.datetime.now():%Y-%m-%d %H:%M} - LLM: {ss.get('llm_model')}, embeddings: "
      f"{ss.get('embed_model')}, image: {ss.get('image_model')}, reasoning: {ss.get('reasoning_effort')}, "
      f"prompt: {ss.get('system_prompt') or 'default'}")

    if R.get("completeness"):
        h("Information completeness check")
        p(R["completeness"])

    h("Interview preparation")
    for qid, q in questions:
        h(q, "Heading3")
        p("**Answer:** " + (ss.get(f"ans_{qid}", "").strip() or "(no answer)"))
        if R.get(f"assess_{qid}"):
            p(R[f"assess_{qid}"]["text"])

    if R.get("overall"):
        o = R["overall"]
        h("Overall assessment")
        h("Summary", "Heading3")
        p(o["summary"])
        for k, title in OVERALL_SECTIONS:
            h(title, "Heading3")
            p("\n".join(f"- {x}" for x in o[k]))

    if R.get("competencies"):
        h("Role alignment")
        if R.get("radar_png"):
            img(R["radar_png"], 10 * cm)
        data = [[Paragraph(f"<b>{c}</b>", small) for c in ("Task", "Competency", "Score", "Level", "Evidence", "Action")]]
        for r in R["competencies"]:
            data.append([Paragraph(_md(str(v)), small) for v in (
                r["Task"], f"{r['Competency']}: {r['Description']}", r["Score"], r["Evidence level"],
                r["Supporting evidence"], r["Preparation action"])])
        t = Table(data, colWidths=[1.4 * cm, 3.6 * cm, 1.2 * cm, 1.5 * cm, 4.6 * cm, 4.7 * cm], repeatRows=1)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb"))]))
        story.append(t)

    if R.get("roadmap"):
        h("Technical development roadmap")
        p(roadmap_md(R["roadmap"]))
        if R.get("roadmap_img"):
            story.append(Spacer(1, 8))
            img(R["roadmap_img"], 16 * cm)

    if ss.get("chat"):
        h("Chatbot conversation")
        for m in ss["chat"]:
            p(f"**{m['role'].capitalize()}:** {m['content']}")

    h("Token usage and session cost")
    for label, val in usage_rows():
        p(f"**{label}:** {val}")

    story.append(PageBreak())
    h("Appendix: candidate information")
    for k, label in DOC_FIELDS.items():
        h(label, "Heading3")
        p(ss.get(f"{k}_text", "") or "(not provided)")

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                      title="Interview Preparation Session").build(story)
    return buf.getvalue()
