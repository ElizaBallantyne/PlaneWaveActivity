"""
Plane-wave in-class challenge (Streamlit version of planewave_challenge_v5)
Packages: streamlit, numpy, matplotlib
Run locally with:  python -m streamlit run planewave_challenge_app.py
"""
import datetime
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

# ---------------- settings ----------------
VERSION = "v5"
HELP_TEXT = "Email Eliza at elizab7@arizona.edu if you get stuck."
AI_TEXT = ("This tool was developed using Claude Sonnet 5.5. Email Eliza for a full "
           "disclosure and access to development log.")
LIM = 10.0
DURATION_S = 8.0        # seconds for one full period T when Play is pressed
FRAME_S = 0.1           # pause between redraws while playing
MAX_CHARS = 3000
SKIPPED = "(skipped)"
C_K, C_R1, C_MOVE = "#D55E00", "#0072B2", "#E69F00"

# ---------------- fixed geometry (first quadrant) ----------------
THETA = np.radians(40.0)
KHAT = np.array([np.cos(THETA), np.sin(THETA)])
WHAT = np.array([-KHAT[1], KHAT[0]])
KMAG = 1.8
K = KMAG * KHAT
LAM = 2 * np.pi / KMAG
D1 = 3.0
DIST = 3 * np.pi / (2 * KMAG)
FOOT = D1 * KHAT
R1 = FOOT + 1.0 * WHAT
CLINES = (("c1", D1), ("c2", D1 + DIST))
ARROW_SIDE = -2.0
LABEL_SIDE = 3.0

INTRO = ("So far, time has been frozen. A real wave moves: its phase depends on both position and "
         "time, phase = k\u00b7r \u2212 \u03c9t, where \u03c9 is the angular frequency (rad/time). "
         "The wavefront that sat on the c1 line at t = 0 is the set of points that keep phase c1, so "
         "it satisfies k\u00b7r \u2212 \u03c9t = c1. Press Play (or drag the slider) to watch this "
         "wavefront move as t runs from 0 to one period T = 2\u03c0/\u03c9.")
Q1 = ("The wavefront starts on the c1 line and travels a distance of 3\u03c0/(2|k|) along k to "
      "reach the c2 line. How much time passes, in units of the period T?")
Q1_SHOWN = "Predict before you run the simulation. " + Q1
Q1B = "Did you get your prediction right?"
Q2 = ("If we wanted the wavefront to propagate in the other direction (toward the origin instead "
      "of toward the upper right), what would we change in the expression "
      "k\u00b7r \u2212 \u03c9t = phase?")
Q3 = ("We\u2019ve worked with plane waves today. How can you generalize what you have learned "
      "to spherical waves?")
OPTIONS = ["0.25 T", "0.375 T", "0.5 T", "0.75 T", "1.5 T", "Not sure"]
CTRL_LOCKED_NOTE = "Time controls unlock after you lock your prediction."
CTRL_OPEN_NOTE = "Prediction locked. Controls are on. A black dot now rides the \u03bb arrow."

st.set_page_config(page_title="Plane-wave in-class challenge", layout="wide")
ss = st.session_state

# ---------------- session setup ----------------
if "page" not in ss:
    ss.page = 1
    ss.unlocked = False
    ss.choice = None
    ss.raw = {}              # typed answers, by key
    ss.tslider = 0.0

# A finished animation asks for the slider to move to T. This must happen
# BEFORE the slider is created, because Streamlit won't let you change a slider
# after it has been drawn in the same run.
if "pending_t" in ss:
    ss["tslider"] = ss["pending_t"]
    del ss["pending_t"]


# ---------------- slider tick marks ----------------
TICK_INSET_PX = 10
st.markdown(
    """
    <style>
    [data-testid="stSliderTickBarMin"],
    [data-testid="stSliderTickBarMax"] { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)


def slider_ticks(values, labels, vmin, vmax):
    parts = []
    for v, text in zip(values, labels):
        pct = 100.0 * (v - vmin) / (vmax - vmin)
        parts.append(
            '<div style="position:absolute;left:%.2f%%;transform:translateX(-50%%);'
            'text-align:center;font-size:0.8rem;line-height:1;opacity:0.75;">'
            '<div style="width:1px;height:7px;background:currentColor;margin:0 auto 3px;"></div>'
            '%s</div>' % (pct, text)
        )
    st.markdown(
        '<div style="position:relative;height:1.9rem;margin:0 %dpx 0.5rem %dpx;">%s</div>'
        % (TICK_INSET_PX, TICK_INSET_PX, "".join(parts)),
        unsafe_allow_html=True,
    )


# ---------------- drawing ----------------
def draw_main(frac, unlocked):
    fig, ax = plt.subplots(figsize=(6.5, 6.5), layout="constrained")
    ax.set_xlim(0, LIM)
    ax.set_ylim(0, LIM)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="0.9")
    ax.set_xlabel("x (distance units)", fontsize=11)
    ax.set_ylabel("y (distance units)", fontsize=11)

    # projection of r1 onto k, and the line from r1 down to it
    ax.plot([0, FOOT[0]], [0, FOOT[1]], color="0.3", alpha=0.3, lw=12,
            solid_capstyle="butt", label="projection of r1 on k")
    ax.plot([R1[0], FOOT[0]], [R1[1], FOOT[1]], color="0.4", lw=1, ls="-.", zorder=3)
    # k
    ax.annotate("", xy=tuple(K), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=C_K, lw=2.5, shrinkA=0, shrinkB=0))
    ax.plot(K[0], K[1], "o", color=C_K, ms=9, mec="black", label="k (wave vector)", clip_on=False)
    ax.annotate("k", xy=tuple(K), xytext=(7, 7), textcoords="offset points",
                fontsize=12, weight="bold")
    # r1
    ax.annotate("", xy=tuple(R1), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=C_R1, lw=2.5, shrinkA=0, shrinkB=0))
    ax.plot(R1[0], R1[1], "s", color=C_R1, ms=9, mec="black", label="r1 (position on c1)",
            clip_on=False)
    ax.annotate("r1", xy=tuple(R1), xytext=(7, 7), textcoords="offset points",
                fontsize=12, weight="bold")
    # c1 and c2 lines
    for n, (name, d) in enumerate(CLINES):
        a, b = d * KHAT - 30 * WHAT, d * KHAT + 30 * WHAT
        ax.plot([a[0], b[0]], [a[1], b[1]], color="black", ls=":", lw=2.2,
                label="wavefronts c1, c2" if n == 0 else None)
        p = d * KHAT + LABEL_SIDE * WHAT
        ax.text(p[0], p[1], name, fontsize=12, weight="bold", ha="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    # moving wavefront
    d_now = D1 + LAM * frac
    a, b = d_now * KHAT - 30 * WHAT, d_now * KHAT + 30 * WHAT
    ax.plot([a[0], b[0]], [a[1], b[1]], color=C_MOVE, ls="--", lw=2.8,
            label="moving wavefront (starts on c1)")
    # wavelength arrow and riding dot (only after the prediction is locked)
    if unlocked:
        s0 = D1 * KHAT + ARROW_SIDE * WHAT
        s1 = (D1 + LAM) * KHAT + ARROW_SIDE * WHAT
        ax.annotate("", xy=tuple(s1), xytext=tuple(s0),
                    arrowprops=dict(arrowstyle="<|-|>", color="black", lw=2, shrinkA=0, shrinkB=0))
        m = (s0 + s1) / 2
        ax.text(m[0], m[1], "  \u03bb", fontsize=13, weight="bold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
        dot = d_now * KHAT + ARROW_SIDE * WHAT
        ax.plot(dot[0], dot[1], "o", color="black", ms=11, label="black dot on the \u03bb arrow")
    ax.set_title("Time t = %.2f T" % frac, fontsize=12)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.85)
    return fig


def description(frac, unlocked):
    text = ("First quadrant only. Arrows k and r1 start at the origin; r1 ends on the dotted "
            "line c1. A wide translucent band along k is the projection of r1 onto k. A second "
            "dotted line, c2, marks where the wavefront should be after traveling the distance "
            "in the question. A dashed line is the moving wavefront, starting on c1. ")
    if unlocked:
        text += ("A double-headed \u03bb arrow runs along k, with a black dot showing how far "
                 "the wavefront has traveled. ")
    return text + "Now t = %.2f T." % frac


# ---------------- report for download ----------------
def build_report():
    def a(key):
        return " ".join(ss.raw.get(key, "").split()) or SKIPPED
    lines = ["Plane-wave in-class challenge, " + VERSION,
             "Saved: " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
             "Prediction locked before the simulation was run: " +
             ("yes" if ss.unlocked else "no"), "",
             "[Q1, prediction] " + Q1, "ANSWER: " + (ss.choice or SKIPPED), "",
             "[Q1 follow-up] " + Q1B, "ANSWER: " + a("q1b"), "",
             "[Q2] " + Q2, "ANSWER: " + a("q2"), "",
             "[Q3] " + Q3, "ANSWER: " + a("q3"), ""]
    return "\n".join(lines)


# ---------------- button callbacks ----------------
def go_next():
    ss.page = 2


def go_back():
    ss.page = 1


def do_play():
    if ss.tslider >= 1.0:
        ss.tslider = 0.0
    ss.play = True


def do_reset():
    ss.tslider = 0.0


def answer_box(question, key):
    st.write(question)
    val = st.text_area("Your answer", value=ss.raw.get(key, ""), key="ta_" + key,
                       max_chars=MAX_CHARS, height=110)
    ss.raw[key] = val


# ---------------- page layout ----------------
left, right = st.columns([1.1, 1])

# The right-hand column is written first so it appears right away,
# even while the animation below is running.
with right:
    st.subheader("In-class challenge (page %d of 2)" % ss.page)

    if ss.page == 1:
        st.write(INTRO)
        st.write(Q1_SHOWN)
        idx = OPTIONS.index(ss.choice) if ss.choice in OPTIONS else None
        pick = st.radio("Your prediction (locked)" if ss.unlocked else "Your prediction",
                        OPTIONS, index=idx, key="choice_w", disabled=ss.unlocked)
        ss.choice = pick
        if not ss.unlocked:
            if st.button("Lock prediction"):
                if ss.choice is None:
                    st.warning("Choose one answer first. \u201cNot sure\u201d is an option.")
                else:
                    ss.unlocked = True
                    st.rerun()
        else:
            st.success("Prediction locked.")
        st.button("Next page", on_click=go_next, type="primary")
    else:
        if ss.unlocked:
            st.write("Your locked prediction: **" + str(ss.choice) + "**")
        else:
            st.write("You have not locked a prediction yet. The time controls stay off until "
                     "you do (go back to page 1).")
        answer_box(Q1B, "q1b")
        answer_box(Q2, "q2")
        answer_box(Q3, "q3")
        st.caption("Click outside a box (or press Ctrl+Enter) after typing, so your last "
                   "answer is included in the download at the bottom of the page.")
        st.button("Back", on_click=go_back)

with left:
    plot_ph = st.empty()
    t = st.slider("Time t (in periods T)", min_value=0.0, max_value=1.0, step=0.01,
                  key="tslider", disabled=not ss.unlocked, format="%.2f")
    slider_ticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "T/4", "T/2", "3T/4", "T"], 0, 1)
    c1, c2, c3 = st.columns([1, 1, 3])
    c1.button("Play", on_click=do_play, disabled=not ss.unlocked)
    c2.button("Reset", on_click=do_reset, disabled=not ss.unlocked)
    c3.caption(CTRL_OPEN_NOTE if ss.unlocked else CTRL_LOCKED_NOTE)
    with st.expander("Description of the plot"):
        st.write(description(float(t), ss.unlocked))

# ---------------- footer: download, help, and AI-use disclosure ----------------
# This must come BEFORE the animation loop below, or it won't appear until Play finishes.
st.divider()
st.download_button("Download my answers", build_report(),
                   file_name="planewave_challenge_answers_" + VERSION + ".txt",
                   type="primary")
st.markdown(
    '<div style="font-size:0.75rem;line-height:1.4;opacity:0.8;">'
    '<div>Help: %s &nbsp;|&nbsp; AI use: %s</div>'
    '<div>No right or wrong answer is shown here; we will discuss in class. '
    'Your answers are not stored on the server, so download them before closing the page '
    '(a new attempt starts fresh).</div>'
    '</div>' % (HELP_TEXT, AI_TEXT),
    unsafe_allow_html=True,
)

# ---------------- draw the plot (and animate if Play was pressed) ----------------
play_now = ss.pop("play", False)
frac = float(t)

fig = draw_main(frac, ss.unlocked)
plot_ph.pyplot(fig)
plt.close(fig)

if play_now and ss.unlocked:
    f0, t0 = frac, time.monotonic()
    while True:
        cur = min(1.0, f0 + (time.monotonic() - t0) / DURATION_S)
        fig = draw_main(cur, True)
        plot_ph.pyplot(fig)
        plt.close(fig)
        if cur >= 1.0:
            break
        time.sleep(FRAME_S)
    ss["pending_t"] = 1.0       # slider jumps to T on the next run
    st.rerun()
