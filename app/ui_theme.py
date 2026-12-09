"""AGORA-style dark glass theme for the Streamlit entry points.

Shared design tokens with the epf-plotter redesign: #05070d backdrop with
radial glows, glass panels, Space Grotesk display type, JetBrains Mono
figures, and the blue→violet→pink→peach gradient reserved for primary
actions. Dependency-free (string + one st.markdown call) so dashboard.py
keeps its cloud-safe dependency set.
"""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

.stApp {
  background-color: #05070d;
  background-image:
    radial-gradient(900px 520px at 18% -10%, rgba(122,162,247,.14), transparent 60%),
    radial-gradient(820px 500px at 88% 0%, rgba(247,118,142,.10), transparent 60%),
    radial-gradient(720px 620px at 50% 115%, rgba(187,154,247,.10), transparent 60%);
  color: #e8ecf5;
  font-family: Inter, system-ui, sans-serif;
}
.stApp h1 {
  font-family: "Space Grotesk", sans-serif;
  font-weight: 700; letter-spacing: -.02em;
  background: linear-gradient(92deg,#7aa2f7,#bb9af7 38%,#f7768e 72%,#e8a87c);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.stApp h2, .stApp h3 { font-family: "Space Grotesk", sans-serif; color: #e8ecf5; }
.stApp [data-testid="stCaptionContainer"] p { color: #9aa3b8; }

/* glass metric cards */
.stApp [data-testid="stMetric"] {
  background: rgba(255,255,255,.035);
  border: 1px solid rgba(255,255,255,.09);
  border-radius: 18px; padding: 14px 18px;
}
.stApp [data-testid="stMetricLabel"] p { color: #626b82; letter-spacing: .06em; text-transform: uppercase; font-size: 11px; }
.stApp [data-testid="stMetricValue"] { font-family: "JetBrains Mono", monospace; color: #e8ecf5; }

/* sidebar as a frosted rail */
.stApp [data-testid="stSidebar"] {
  background: rgba(13,17,29,.92);
  border-right: 1px solid rgba(255,255,255,.09);
}

/* gradient pill buttons */
.stApp .stButton > button {
  background: linear-gradient(92deg,#7aa2f7,#bb9af7 38%,#f7768e 72%,#e8a87c);
  color: #0a0614; font-weight: 600; border: none; border-radius: 999px;
  padding: .45rem 1.4rem; box-shadow: 0 4px 24px rgba(187,154,247,.35);
}
.stApp .stButton > button:hover { box-shadow: 0 6px 32px rgba(247,118,142,.45); color: #0a0614; }

/* inputs */
.stApp .stTextInput input, .stApp .stTextArea textarea, .stApp .stSelectbox > div > div {
  background: rgba(5,7,13,.6); border: 1px solid rgba(255,255,255,.09);
  border-radius: 12px; color: #e8ecf5;
}
.stApp .stTextInput input:focus, .stApp .stTextArea textarea:focus {
  border-color: rgba(187,154,247,.6); box-shadow: 0 0 0 3px rgba(187,154,247,.18);
}

/* expanders + dataframe panels */
.stApp [data-testid="stExpander"] {
  background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.09); border-radius: 14px;
}

/* hide the Streamlit Cloud deploy button (branded app chrome) */
.stApp [data-testid="stAppDeployButton"] { display: none; }
</style>
"""


def apply_theme() -> None:
    """Inject the AGORA theme CSS. Call once, right after st.set_page_config."""
    import streamlit as st

    st.markdown(CSS, unsafe_allow_html=True)
