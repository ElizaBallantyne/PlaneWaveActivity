"""
Plane-wave wavefront activity (Streamlit version of planewave_wavefront_v7)
Packages: streamlit, numpy, matplotlib
Run locally with:  python -m streamlit run PreClassWorkV6_PrepForGoogleSite.py
"""
import datetime
from types import SimpleNamespace

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

# ---------------- settings ----------------
VERSION = "v7"
TIME_TEXT = "20-30 minutes"
HELP_TEXT = "[instructor to complete]"
AI_TEXT = "[instructor to complete]"
TOLERANCE = 0.08
LIM = 10.0
MAX_CHARS = 3000
SKIPPED = "(skipped)"
NO_ANSWER = "(no answer recorded)"
C_K, C_R1, C_R2, C_R3 = "#D55E00", "#0072B2", "#009E73", "#CC79A7"
C_MOVE, C_HIT = "#E69F00", "#009E73"
OPENING_Q = "When we refer to a wavefront, what does that mean?"

st.set_page_config(page_title="Plane-wave wavefront activity", layout="wide")
ss = st.session_state


# ---------------- slider tick marks ----------------
# Streamlit sliders only show min/max labels, so we hide those and draw our own ticks.
# If the ticks look slightly off from the handle's travel, adjust TICK_INSET_PX.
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
    """Draw a row of tick marks and labels under a slider that runs from vmin to vmax."""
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


# ---------------- random setup (once per visitor) ----------------
def make_setup():
    rng = np.random.default_rng()
    theta = np.radians(rng.uniform(25, 65))
    khat = np.array([np.cos(theta), np.sin(theta)])
    what = np.array([-khat[1], khat[0]])
    kmag = float(rng.uniform(1.6, 2.2))
    K = kmag * khat
    d1 = float(rng.uniform(2.8, 3.4))
    s_lo = (1 - d1 * khat[1]) / khat[0]
    s_hi = (d1 * khat[0] - 1) / khat[1]
    w = s_hi - s_lo
    s1 = float(rng.uniform(s_lo + 0.2 * w, s_hi - 0.2 * w))
    r1 = d1 * khat + s1 * what
    lam = 2 * np.pi / kmag

    best_s, best_margin = 0.0, -1e9
    for s in np.linspace(-12, 12, 481):
        if abs(s) < 1.0 or abs(s - s1) < 1.2:
            continue
        pts = np.array([d1 * khat + s * what, (d1 + lam) * khat + s * what])
        margin = min(pts.min(), (LIM - pts).min())
        if margin > best_margin:
            best_s, best_margin = s, margin

    return SimpleNamespace(khat=khat, what=what, kmag=kmag, K=K, d1=d1, S1=s1,
                           R1=r1, C1=float(K @ r1), lam=lam, offset=best_s)


if "setup" not in ss:
    ss.setup = make_setup()
    ss.i = 0
    ss.phase = "idle"
    ss.r2 = None
    ss.r3 = None
    ss.dphi_pi = 0.0
    ss.msg = ""
    ss.answers = {}      # screen id -> list of (question, answer)
G = ss.setup


# ---------------- helpers ----------------
def quote(text, limit=250):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "..."


def got(sid, n=0):
    items = ss.answers.get(sid, [])
    return items[n][1] if len(items) > n else NO_ANSWER


def shown(sid, n=0, limit=250):
    ans = got(sid, n)
    if ans in (SKIPPED, NO_ANSWER):
        return "(you skipped this question)"
    return "\u201c" + quote(ans, limit) + "\u201d"


def save_notice():
    return ("Time: about " + TIME_TEXT + ". Your answers are kept only in this browser tab. "
            "Use the **Download my answers** button at the bottom of the page at any time to "
            "save what you have submitted so far. If you refresh or close the page, anything "
            "you have not downloaded is lost.")


def s1_obs_body():
    if ss.phase == "r2":
        return ("Here r2 is held on the x axis, and r3 will be held on the y axis, so the vectors "
                "stay distinct.\n\nHow far along the x axis must r2 reach to have the same k\u00b7r "
                "as r1, and why? The picture and readout update when you let go of the slider. "
                "The slider locks once k\u00b7r2 is within %g of k\u00b7r1." % TOLERANCE)
    if ss.phase == "r3":
        return ("r2 is locked. Now r3 is held on the y axis. How far up the y axis must r3 reach "
                "to have the same k\u00b7r? What do r1, r2 and r3 have in common?\n\n"
                "The slider locks once k\u00b7r3 is within %g of k\u00b7r1." % TOLERANCE)
    return ("All three vectors share one k\u00b7r. The dotted line marks every position with that "
            "same k\u00b7r. What does this line tell you about which directions leave k\u00b7r "
            "unchanged? Press Next when you are ready to explain.")


SCREENS = [
    dict(id="pre", title="Opening question", button="Submit",
         parts=[(lambda: (save_notice() + "\n\nGive your best answer before you start. "
                          "A guess is fine.\n\n" + OPENING_Q),
                 "Opening question: " + OPENING_Q)]),
    dict(id="s1_pred", title="Step 1 - Predict", button="Submit",
         parts=[("The graph shows a wave vector k and a position vector r1. The wide translucent "
                 "band along k marks the projection of r1 onto k.\n\n"
                 "In words only, with no equations, what is a dot product?",
                 "Define the dot product in words (no equations)."),
                ("Next you will look for another position vector, r2, with k\u00b7r2 = k\u00b7r1. "
                 "r2 must lie on the x axis, so its y component is zero.\n\n"
                 "Make a numerical guess for the x component of r2 (for example, 2), and explain "
                 "why you chose it.",
                 "Numerical guess for the x component of r2 (on the x axis) so that "
                 "k.r2 = k.r1, and why?")]),
    dict(id="s1_obs", title="Step 1 - Observe", button="Next",
         parts=[(s1_obs_body, None)]),
    dict(id="s1_exp", title="Step 1 - Explain", button="Submit",
         parts=[(lambda: ("Your prediction was: " + shown("s1_pred", 1) + "\n\n"
                          "Did what you saw match your prediction?"),
                 "Did the observation match your prediction?"),
                ("If k\u00b7r = constant maps out a line in 2D space, what would it map out in "
                 "3D space? Why?",
                 "If k.r = constant is a line in 2D, what is it in 3D?")]),
    dict(id="s2_pred", title="Step 2 - Predict", button="Submit",
         parts=[("In Step 1, we found a constant dot product k\u00b7r maps out a line in 2D space. "
                 "k\u00b7r is the phase of a wave, and has units of radians. So, along this line, "
                 "all points have the same phase.\n\n"
                 "In units of radians, how much will we have to change the phase k\u00b7r to "
                 "travel through a full cycle?",
                 "In units of radians, how much will we have to change the phase k.r to "
                 "travel through a full cycle?")]),
    dict(id="s2_obs", title="Step 2 - Observe", button="Next", parts=[]),
    dict(id="s2_exp", title="Step 2 - Explain", button="Submit",
         parts=[(lambda: ("Your prediction was: " + shown("s2_pred") + "\n\n"
                          "A step of 2\u03c0 in k\u00b7r takes the wave through one full cycle. "
                          "The arrow on the axis spans the distance from the starting wavefront to "
                          "the next one with the same phase, which is one wavelength. Search online "
                          "for the relationship between k and wavelength. Does that equation match "
                          "the intuition you built here? Why or why not?"),
                 "Does the k-wavelength relationship match your intuition? Why/why not?")]),
    dict(id="reflect", title="Reflection", button="Submit",
         parts=[("In this activity we showed that a plane wave's wavefront is defined by the dot "
                 "product k\u00b7r. All r vectors with the same k\u00b7r are at the same point in "
                 "the cycle of their wave. When k\u00b7r increases or decreases by 2\u03c0, we cycle "
                 "through the entire wave and travel one wavelength.\n\n"
                 "If you were to write a conceptual exam question targeting what we have just "
                 "learned, what would it be? What would a good answer look like?",
                 "Your conceptual exam question and what a good answer looks like."),
                ("Challenge: here k and r are plotted on the same axes, which is a simplification "
                 "because they have different units. The axes are in units of distance.\n\n"
                 "Which vector, k or r, is plotted with the wrong units?",
                 "Which of k or r is plotted with the wrong units?")]),
    dict(id="done", title="All done", button=None,
         parts=[("You have finished. **Download your answers with the button at the bottom of "
                 "the page** and turn the file in as your instructor directs. (Completion only, "
                 "not graded.) Nothing is stored on the server.", None)]),
]


# ---------------- report for download ----------------
def build_report(finished):
    def fmt(v):
        return "not yet placed" if v is None else "(%.2f, %.2f)" % (v[0], v[1])
    lines = ["Plane-wave wavefront activity, " + VERSION,
             "Saved: " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
             "Status: " + ("COMPLETE" if finished else "INCOMPLETE (downloaded before finishing)"),
             "k = %s   r1 = %s   r2 = %s   r3 = %s" % (fmt(G.K), fmt(G.R1), fmt(ss.r2), fmt(ss.r3)),
             ""]
    for sid, qa in ss.answers.items():
        for q, a in qa:
            lines += ["[" + sid + "] " + q, "ANSWER: " + a, ""]
    return "\n".join(lines)


# ---------------- drawing ----------------
def show_lambda(sid, dphi):
    return sid == "s2_exp" or (sid == "s2_obs" and dphi >= 2)


def draw_vec(ax, v, color, marker, name, label):
    if np.hypot(v[0], v[1]) < 1e-9:
        return
    ax.annotate("", xy=tuple(v), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2.5, shrinkA=0, shrinkB=0))
    ax.plot(v[0], v[1], marker, color=color, ms=9, mec="black", label=label, clip_on=False)
    ax.annotate(name, xy=tuple(v), xytext=(7, 7), textcoords="offset points",
                fontsize=12, weight="bold")


def wavefront(ax, d, **kw):
    p = d * G.khat
    a, b = p - 30 * G.what, p + 30 * G.what
    ax.plot([a[0], b[0]], [a[1], b[1]], **kw)


def draw_sine(ax, dphi):
    x = np.linspace(0, 4, 400)
    ax.plot(x, np.cos(np.pi * x), color="black", lw=1.8)
    hit = dphi > 0 and abs(dphi / 2 - round(dphi / 2)) < 1e-9
    if hit:
        ax.plot(dphi, 1, "*", ms=18, color=C_HIT, mec="black")
        state = "Same point in the cycle as the start line"
    else:
        ax.plot(dphi, np.cos(np.pi * dphi), "o", ms=10, color=C_MOVE, mec="black")
        state = "At the start line" if dphi == 0 else "Different point in the cycle"
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels(["0", "\u03c0", "2\u03c0", "3\u03c0", "4\u03c0"])
    ax.set_yticks([-1, 0, 1])
    ax.set_ylim(-1.4, 1.4)
    ax.set_xlabel("Phase added to k\u00b7r (\u0394\u03c6):  " + state, fontsize=10)
    ax.set_ylabel("Wave", fontsize=10)


def draw(sid, r2, r3, dphi):
    two = sid in ("s2_obs", "s2_exp")
    if two:
        fig, (ax, ax_s) = plt.subplots(2, 1, figsize=(6.5, 8),
                                       gridspec_kw={"height_ratios": [5, 1.3]},
                                       layout="constrained")
    else:
        fig, ax = plt.subplots(figsize=(6.5, 6.5), layout="constrained")
    ax.set_xlim(0, LIM)
    ax.set_ylim(0, LIM)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="0.9")
    ax.set_xlabel("x (distance units)")
    ax.set_ylabel("y (distance units)")

    proj = (G.R1 @ G.khat) * G.khat
    ax.plot([0, proj[0]], [0, proj[1]], color="0.3", alpha=0.3, lw=12,
            solid_capstyle="butt", label="projection of r1 on k")
    ax.plot([G.R1[0], proj[0]], [G.R1[1], proj[1]], color="0.4", lw=1, ls="-.")
    draw_vec(ax, G.K, C_K, "o", "k", "k (wave vector)")
    draw_vec(ax, G.R1, C_R1, "s", "r1", "r1 (position 1)")
    if r2 is not None:
        draw_vec(ax, r2, C_R2, "^", "r2", "r2 (on x axis)")
    if r3 is not None:
        draw_vec(ax, r3, C_R3, "D", "r3", "r3 (on y axis)")
    if ss.phase == "done":
        wavefront(ax, G.d1, color="black", ls=":", lw=2.5, label="same k\u00b7r as r1 (wavefront)")
    if two and dphi > 0:
        wavefront(ax, (G.C1 + dphi * np.pi) / G.kmag, color=C_MOVE, ls="--", lw=2.5,
                  label="k\u00b7r increased by \u0394\u03c6")
    if show_lambda(sid, dphi):
        a = G.d1 * G.khat + G.offset * G.what
        b = (G.d1 + G.lam) * G.khat + G.offset * G.what
        ax.annotate("", xy=tuple(b), xytext=tuple(a),
                    arrowprops=dict(arrowstyle="<|-|>", color="black", lw=2, shrinkA=0, shrinkB=0))
        mid = (a + b) / 2
        ax.text(mid[0], mid[1], "  \u03bb = %.2f" % G.lam, fontsize=11, weight="bold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    ax.legend(loc="upper right", fontsize=9, framealpha=0.85)
    if two:
        draw_sine(ax_s, dphi)
    return fig


def description(sid, r2, r3, dphi):
    desc = ["First quadrant only. Arrows k and r1 start at the origin; a wide translucent band "
            "along k is the projection of r1 onto k."]
    if r2 is not None and np.hypot(*r2) > 1e-9:
        desc.append("r2 lies along the x axis.")
    if r3 is not None and np.hypot(*r3) > 1e-9:
        desc.append("r3 lies along the y axis.")
    if ss.phase == "done":
        desc.append("A dotted line through r1, r2 and r3, perpendicular to k, marks every "
                    "position with the same k\u00b7r.")
    if sid in ("s2_obs", "s2_exp"):
        desc.append("A dashed line parallel to it shows where k\u00b7r has grown by \u0394\u03c6. "
                    "A wave curve below the plot has a marker for the point in the cycle.")
        if show_lambda(sid, dphi):
            desc.append("A double-headed arrow along k spans one wavelength.")
    return " ".join(desc)


def readout(sid, r2, r3, dphi):
    def vec(v):
        return "(%.2f, %.2f)" % (v[0], v[1])

    def row(label, v, kr=""):
        return ("%-4s = %-15s %s" % (label, v, kr)).rstrip()

    if sid == "s1_obs":
        rows = ["%-4s   %-15s %s" % ("", "vector", "k\u00b7r"),
                row("k", vec(G.K)), row("r1", vec(G.R1), "%.2f" % G.C1)]
        if r2 is not None:
            rows.append(row("r2", vec(r2), "%.2f" % (G.K @ r2)))
        if r3 is not None:
            rows.append(row("r3", vec(r3), "%.2f" % (G.K @ r3)))
    else:
        d = dphi * np.pi
        rows = ["%-4s   %-15s %s" % ("", "vector / shift", "k\u00b7r"),
                row("k", vec(G.K)), row("r1", vec(G.R1), "%.2f" % G.C1),
                row("\u0394\u03c6", "%g\u03c0" % dphi, "%.2f" % (G.C1 + d))]
        if (G.C1 + d) / G.kmag > LIM * (G.khat[0] + G.khat[1]):
            rows.append("(The moving line is off the plot.)")
    return "\n".join(rows)


# ---------------- page ----------------
sc = SCREENS[ss.i]
sid = sc["id"]

left, right = st.columns([1.1, 1])
r2, r3, dphi = ss.r2, ss.r3, ss.dphi_pi
new_answers = []

with right:
    st.subheader(sc["title"])
    for n, (text, question) in enumerate(sc["parts"]):
        st.write(text() if callable(text) else text)
        if question is not None:
            val = st.text_area("Your answer", key=sid + "_" + str(n),
                               max_chars=MAX_CHARS, height=110)
            new_answers.append((question, " ".join(val.split()) or SKIPPED))

    if sid == "s1_obs":
        if ss.phase == "idle":
            ss.phase = "r2"
            st.rerun()
        if ss.phase == "r2":
            x = st.slider("r2 x (r2 stays on the x axis)", 0.0, LIM, 0.0, 0.01, key="r2x")
            slider_ticks([0, 2, 4, 6, 8, 10], ["0", "2", "4", "6", "8", "10"], 0, LIM)
            r2 = np.array([x, 0.0])
            if abs(G.K @ r2 - G.C1) <= TOLERANCE:
                ss.r2, ss.phase = r2, "r3"
                ss.msg = "r2 is locked. r3 is now available."
                st.rerun()
        elif ss.phase == "r3":
            y = st.slider("r3 y (r3 stays on the y axis)", 0.0, LIM, 0.0, 0.01, key="r3y")
            slider_ticks([0, 2, 4, 6, 8, 10], ["0", "2", "4", "6", "8", "10"], 0, LIM)
            r3 = np.array([0.0, y])
            if abs(G.K @ r3 - G.C1) <= TOLERANCE:
                ss.r3, ss.phase = r3, "done"
                ss.msg = "r3 is locked. Press Next when you are ready."
                st.rerun()
        if ss.msg:
            st.info(ss.msg)
        st.code(readout(sid, r2, r3, dphi))

    if sid == "s2_obs":
        dphi = st.slider("Phase added to k\u00b7r, in units of \u03c0 (so 2 means 2\u03c0)",
                         0.0, 4.0, float(ss.dphi_pi), 0.25)
        slider_ticks([0, 1, 2, 3, 4], ["0", "\u03c0", "2\u03c0", "3\u03c0", "4\u03c0"], 0, 4)
        ss.dphi_pi = dphi
        st.code(readout(sid, r2, r3, dphi))

    if sid == "s2_exp":
        st.code(readout(sid, r2, r3, dphi))

    if sid != "pre":
        with st.expander("Description of the plot"):
            st.write(description(sid, r2, r3, dphi))

    if sc["button"]:
        if new_answers:
            st.caption("Click the Submit button below to save this page's answers. "
                       "Only submitted answers are included in the download.")
        if st.button(sc["button"], type="primary"):
            if sid == "s1_obs" and ss.phase != "done":
                st.warning("Place both r2 and r3 first. Each one locks when its k\u00b7r "
                           "matches k\u00b7r1.")
            else:
                if new_answers:
                    ss.answers[sid] = new_answers
                ss.i += 1
                ss.msg = ""
                st.rerun()
    else:
        if st.button("Start over (new random vectors)"):
            ss.clear()
            st.rerun()

with left:
    if sid == "pre":
        st.info("The simulation appears after the opening question.")
    else:
        fig = draw(sid, r2, r3, dphi)
        st.pyplot(fig)
        plt.close(fig)

# ---------------- footer: download, time, help, and AI-use disclosure ----------------
st.divider()
st.download_button("Download my answers", build_report(sid == "done"),
                   file_name="planewave_answers_" + VERSION + ".txt",
                   type="primary")
st.markdown(
    '<div style="font-size:0.75rem;line-height:1.4;opacity:0.8;">'
    '<div>Time: %s &nbsp;|&nbsp; Help: %s &nbsp;|&nbsp; AI use: %s</div>'
    '<div>Your answers are not stored on the server. Download them before closing the page '
    '(a new attempt starts fresh).</div>'
    '</div>' % (TIME_TEXT, HELP_TEXT, AI_TEXT),
    unsafe_allow_html=True,
)
