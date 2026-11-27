"""PDF report: export the whole session (ReportLab Platypus)."""
import datetime
import io
import re

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from cost_tokens import usage_rows
from info_acquisition import DOC_FIELDS
from llm_api import OVERALL_SECTIONS, ROADMAP_LISTS


def build_pdf(ss, questions) -> bytes:
    """ss = st.session_state, questions = [(question_id, question_text), ...]."""
    sty = getSampleStyleSheet()
    small = sty["BodyText"].clone("small", fontSize=7.5, leading=9)
    story, R = [], ss.get("results", {})

    def md(line: str) -> str:  # escape for ReportLab and convert minimal Markdown (**bold**, `code`)
        line = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line))

    def h(text, style="Heading2"):
        story.append(Paragraph(md(text), sty[style]))

    def p(text):
        for line in filter(None, map(str.strip, str(text or "").splitlines())):
            if line.startswith("#"):
                h(line.lstrip("# "), "Heading4")
            else:
                bullet = line[:2] in ("- ", "* ")
                story.append(Paragraph("&bull; " + md(line[2:]) if bullet else md(line), sty["BodyText"]))

    def img(data, width):
        w, hgt = ImageReader(io.BytesIO(data)).getSize()
        story.append(Image(io.BytesIO(data), width=width, height=width * hgt / w))

    h("Interview Preparation Session", "Title")
    p(f"Created {datetime.datetime.now():%Y-%m-%d %H:%M} - LLM: {ss.get('llm_model')}, embeddings: "
      f"{ss.get('embed_model')}, image: {ss.get('image_model')}, reasoning: {ss.get('reasoning_effort')}, "
      f"prompt: {ss.get('system_prompt') or 'default'}. Job position type: {ss.get('job_role')}. Practice options:{ss.get('difficulty')} difficulty, "
      f"{ss.get('persona')} interviewer, {ss.get('detail')} feedback")

    if R.get("completeness"):
        h("Information completeness check")
        p(R["completeness"])

    h("Interview preparation")
    for qid, q in questions:
        h(q, "Heading3")
        p("**Answer:** " + (ss.get(f"ans_{qid}", "").strip() or "(no answer)"))
        p(R.get(f"assess_{qid}", {}).get("text"))

    if o := R.get("overall"):
        h("Overall assessment")
        h("Summary", "Heading3")
        p(o["summary"])
        for k, title in OVERALL_SECTIONS:
            h(title, "Heading3")
            p("\n".join(f"- {x}" for x in o[k]))

    if rows := R.get("competencies"):
        h("Role alignment")
        if R.get("radar_png"):
            img(R["radar_png"], 10 * cm)
        data = [[Paragraph(f"<b>{c}</b>", small) for c in ("Task", "Competency", "Score", "Level", "Evidence", "Action")]]
        data += [[Paragraph(md(str(v)), small) for v in (
            r["Task"], f"{r['Competency']}: {r['Description']}", r["Score"], r["Evidence level"],
            r["Supporting evidence"], r["Preparation action"])] for r in rows]
        t = Table(data, colWidths=[1.4 * cm, 3.6 * cm, 1.2 * cm, 1.5 * cm, 4.6 * cm, 4.7 * cm], repeatRows=1)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb"))]))
        story.append(t)

    if rm := R.get("roadmap"):
        h("Technical development roadmap")
        for i, s in enumerate(rm["stages"], 1):
            p(f"**{i}. {s['stage']}** - priority {s.get('priority', '-')}"
              + (f", {s['duration']}" if s.get("duration") else ""))
            p("\n".join(f"- {label}: {', '.join(s[k])}" for k, label in ROADMAP_LISTS.items() if s[k]))
        if rm.get("sequence_notes"):
            p(f"**Learning sequence:** {rm['sequence_notes']}")
        if R.get("roadmap_img"):
            story.append(Spacer(1, 8))
            img(R["roadmap_img"], 16 * cm)

    if g := R.get("guidelines"):
        h("Interviewer guidelines")
        for part, title in (("technical", "Technical interview"), ("behavioural", "Behavioural interview")):
            h(title, "Heading3")
            for c in g[part]:
                p(f"**{c['competency']}** - {c['what_to_look_for']}")
                p(f"- Strong answer: {'; '.join(c['strong_answer_signals'])}\n"
                  f"- Weak answer / red flags: {'; '.join(c['weak_answer_signals'])}\n"
                  f"- Sample question: {c['sample_question']}")
        p(f"**Scoring scale:** {g['scoring_scale']}")

    if iv := ss.get("interview"):
        h("AI interviewer")
        p("\n".join(f"- {c['name']}: {'not asked' if c['score'] is None else str(c['score']) + '/100'} ({c['status']})"
                    for c in iv["competencies"]))
        for e in iv["transcript"]:
            who = "Candidate" if e["role"] == "candidate" else "Interviewer"
            tag = f" ({e['kind'].replace('_', '-')}, {e['competency']})" if e.get("competency") else ""
            p(f"**{who}{tag}:** {e['content']}")
            if e.get("feedback"):
                p(f"Feedback (evidence score {e['score']}/100): {e['feedback']}")

    h("Token usage and session cost")
    p("\n".join(f"**{label}:** {val}" for label, val in usage_rows()))

    story.append(PageBreak())
    h("Appendix: candidate information")
    for k, label in DOC_FIELDS.items():
        h(label, "Heading3")
        p(ss.get(f"{k}_text", "") or "(not provided)")

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                      title="Interview Preparation Session").build(story)
    return buf.getvalue()
