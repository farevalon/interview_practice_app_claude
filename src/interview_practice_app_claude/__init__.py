"""Interview Practice App. `main()` is the `interview-practice-app` console script (see pyproject.toml)."""
import sys
from pathlib import Path


def main() -> None:
    """Start the Streamlit app, same as `streamlit run src/interview_practice_app_claude/app.py`.

    Extra command-line arguments are passed on to Streamlit, e.g. `interview-practice-app --server.port 8502`.
    app.py is not imported here: it renders the page at import time and only works inside a Streamlit run.
    """
    from streamlit.web import cli as stcli

    app = Path(__file__).resolve().parent / "app.py"
    sys.argv = ["streamlit", "run", str(app), *sys.argv[1:]]
    sys.exit(stcli.main())
