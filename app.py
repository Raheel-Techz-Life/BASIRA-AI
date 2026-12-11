"""Basira AI — Streamlit research prototype.

Two clearly separated things happen on this page:
1. The real pipeline: MRI upload -> validation -> preprocessing -> feature
   extraction. This is built to eventually feed the future-tumor-risk model,
   which is NOT YET TRAINED (see docs/dataset_feasibility.md — no accessible
   longitudinal dataset currently supports it).
2. An explicitly labeled "Educational Baseline Demo" that classifies a
   *currently visible* tumor type from the image. This proves the ML
   methodology works end-to-end on real data, but it is a different task
   from future-risk prediction and the UI never blurs that line.

Everything shown is real: trained-model metrics, confusion matrices and
feature importances come from the actual last training run
(experiments/results/*.json), and the "quick sample" gallery on the Try it
tab loads real images from the held-out Testing split — nothing on this
page is fabricated or placeholder data.
"""
import base64
import io
import json
import os

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from src.data.feature_extraction import extract_features
from src.data.preprocessing import preprocess_image
from src.models.predict import (
    ModelCompatibilityError,
    TumorClassifierUnavailable,
    load_model,
    predict_image,
)
from src.models.predict_anomaly import (
    AnomalyDetectorUnavailable,
    load_anomaly_model,
    predict_anomaly,
)
from src.utils.config import (
    BRAIN_TUMOR_CLASSES,
    BRAIN_TUMOR_MRI_DIR,
    EXPERIMENTS_RESULTS,
    MODELS_DIR,
    PROJECT_ROOT,
)

st.set_page_config(
    page_title="Basira AI", page_icon="🧠", layout="wide",
    initial_sidebar_state="collapsed",
)

ADMIN_PASSWORD_ENV = "BASIRA_ADMIN_PASSWORD"

DISCLAIMER = (
    "Basira AI is an experimental research prototype. Its outputs are "
    "not a medical diagnosis, do not establish that a tumor will develop, "
    "and must not be used as the sole basis for clinical decisions. "
    "Independent clinical validation is required."
)

ACCENT = "#2FD9FF"          # electric cyan-blue
ACCENT_SOFT = "rgba(47,217,255,0.14)"
ACCENT_BORDER = "rgba(47,217,255,0.35)"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {{ font-family: 'Space Grotesk', sans-serif; }}

    .stApp {{
        background:
            radial-gradient(ellipse 900px 500px at 15% -10%, rgba(47,217,255,0.09), transparent),
            radial-gradient(ellipse 700px 500px at 100% 0%, rgba(47,111,255,0.10), transparent),
            #04070D;
        overflow-x: hidden;
    }}

    /* Clear Streamlit's own fixed top header (~60px) so our navbar brand
       isn't clipped underneath it. */
    .block-container {{ padding-top: 4.2rem; max-width: 1180px; }}

    /* Full-bleed the brain story: the only components.html iframe on this
       page is the brain visual, so target its element-container directly
       rather than a fragile nth-child index — it alone escapes the
       1180px max-width / side padding to span true edge-to-edge.
       !important because Streamlit's own emotion-generated class
       (.st-emotion-cache-xxxxx {{ width: 100%; }}) ties this rule on
       specificity and wins on source order otherwise — confirmed by
       inspecting computed styles directly, not guessed. Height is also
       forced close to full-viewport here (this component only exists on
       the brain/"Home" view, so nothing else shares this rule). */
    div[data-testid="stElementContainer"]:has(> iframe),
    .element-container:has(> iframe) {{
        width: 100vw !important;
        max-width: 100vw !important;
        margin-left: calc(-50vw + 50%) !important;
        margin-right: calc(-50vw + 50%) !important;
        height: calc(100vh - 160px) !important;
    }}
    .element-container:has(> iframe) > iframe {{
        width: 100% !important;
        height: 100% !important;
    }}

    /* Top navbar: a solid dark bar behind brand + nav pills, so it reads as
       distinct chrome rather than blending into the bright electric-blue
       hero below it. .st-key-navbar is the stable class Streamlit
       generates for st.container(key="navbar") — not a guessed selector. */
    .st-key-navbar {{
        background: rgba(2,6,14,0.94);
        border: 1px solid rgba(47,217,255,0.16);
        border-radius: 16px;
        padding: 0.55rem 1rem 0.8rem 1rem;
        margin-bottom: 0.4rem;
        position: relative;
    }}
    /* A right-edge fade so a scrollable nav doesn't just look cut off
       mid-pill with no hint that more links are reachable by swiping. */
    .st-key-navbar::after {{
        content: ""; position: absolute; top: 0; right: 0; bottom: 0; width: 28px;
        background: linear-gradient(90deg, transparent, rgba(2,6,14,0.94));
        border-radius: 0 16px 16px 0; pointer-events: none;
    }}
    div[data-testid="stColumn"] div.stButton > button {{
        border-radius: 999px !important;
    }}

    /* Mobile: stack the brand + 4 nav links into one link per row
       instead of Streamlit's own default of wrapping each column onto
       its own row at an inconsistent width (or the squeezed horizontal
       strip tried before) — a plain vertical list is the most reliably
       readable option on a narrow screen, full-width tap targets and
       all link text always fully visible, no scrolling required. */
    @media (max-width: 900px) {{
        .st-key-navbar::after {{ display: none; }}
        .st-key-navbar div[data-testid="stHorizontalBlock"] {{
            flex-direction: column !important;
            flex-wrap: nowrap !important;
            gap: 0.4rem !important;
        }}
        .st-key-navbar div[data-testid="stColumn"] {{
            width: 100% !important;
            min-width: 0 !important;
            flex: 1 1 auto !important;
        }}
        .st-key-navbar div.stButton > button {{
            width: 100% !important;
        }}
    }}

    .basira-hero {{
        padding: 1.8rem 2.1rem;
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(47,217,255,0.10), rgba(4,7,13,0.2));
        border: 1px solid {ACCENT_BORDER};
        box-shadow: 0 0 60px -20px rgba(47,217,255,0.35);
        margin-bottom: 0.9rem;
    }}
    .basira-eyebrow {{
        text-transform: uppercase;
        letter-spacing: 0.14em;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 500;
        color: {ACCENT};
        margin-bottom: 0.5rem;
    }}
    .basira-hero h1 {{
        margin: 0 0 0.5rem 0; font-size: 2rem; line-height: 1.2; font-weight: 700;
        background: linear-gradient(90deg, #EAFBFF, {ACCENT} 85%);
        -webkit-background-clip: text; background-clip: text; color: transparent;
    }}
    .basira-tag {{ color: #9FB4C7; font-size: 0.95rem; max-width: 620px; line-height: 1.55; margin-bottom: 1rem; }}

    .basira-pills {{ display: flex; gap: 0.5rem; flex-wrap: wrap; }}
    .basira-pill {{
        display: inline-flex; align-items: center; gap: 0.3rem;
        padding: 0.25rem 0.7rem; border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem; font-weight: 500;
        border: 1px solid rgba(255,255,255,0.12);
        background: rgba(255,255,255,0.04);
        white-space: nowrap;
    }}
    .basira-pill.ok {{ color: #4FE8A4; border-color: rgba(79,232,164,0.4); background: rgba(79,232,164,0.08); }}
    .basira-pill.warn {{ color: #FF8B7A; border-color: rgba(255,139,122,0.35); background: rgba(255,139,122,0.07); }}

    /* A status pill's text is long enough on its own (e.g. "IXI anomaly
       detector: trained (1392 normal-brain slices)") that nowrap makes
       it run off a narrow screen instead of wrapping to the next line
       within the pill, the one thing nowrap can't do across flex items. */
    @media (max-width: 900px) {{
        .basira-pill {{ white-space: normal !important; }}
    }}
    .basira-pill.info {{ color: {ACCENT}; border-color: {ACCENT_BORDER}; background: {ACCENT_SOFT}; }}

    .basira-disclaimer {{
        font-size: 0.8rem;
        color: #C9B98A;
        padding: 0.5rem 0.85rem;
        border-left: 3px solid #8A7A2E;
        background: rgba(138,122,46,0.08);
        border-radius: 4px;
        margin-bottom: 1rem;
        line-height: 1.45;
    }}

    .pipeline-wrap {{
        display: flex; align-items: center; gap: 0.35rem; flex-wrap: wrap;
        margin: 0.4rem 0 1rem 0;
    }}
    .pipeline-step {{
        flex: 1; min-width: 95px; padding: 0.6rem 0.5rem; border-radius: 10px;
        background: {ACCENT_SOFT}; border: 1px solid {ACCENT_BORDER};
        text-align: center; font-size: 0.76rem; line-height: 1.3; color: #CFEFFF;
    }}
    .pipeline-step .num {{
        display: inline-block; width: 18px; height: 18px; border-radius: 50%;
        background: {ACCENT}; color: #04070D; font-weight: 700;
        font-size: 0.68rem; line-height: 18px; margin-bottom: 0.25rem;
    }}
    .pipeline-arrow {{ color: {ACCENT}; font-size: 1rem; }}

    .sample-card {{
        text-align: center; padding: 0.5rem; border-radius: 10px;
        border: 1px solid rgba(255,255,255,0.08); background: rgba(255,255,255,0.02);
    }}

    .chip-row {{ display: flex; gap: 0.5rem; flex-wrap: wrap; margin: 0.4rem 0 0.2rem 0; }}
    .chip {{
        padding: 0.28rem 0.75rem; border-radius: 999px; font-size: 0.76rem;
        background: {ACCENT_SOFT}; border: 1px solid {ACCENT_BORDER}; color: #CFEFFF;
    }}

    div.stButton > button {{
        border-radius: 999px !important;
        border: 1px solid rgba(47,217,255,0.45) !important;
        font-weight: 600 !important;
        padding: 0.3rem 1rem !important;
        background: rgba(47,217,255,0.05) !important;
    }}
    div.stButton > button:hover {{
        border-color: {ACCENT} !important;
        color: {ACCENT} !important;
    }}

    /* Brainwave band strip */
    .wave-strip {{ display: flex; gap: 0.6rem; flex-wrap: wrap; margin-top: 0.3rem; }}
    .wave-card {{
        flex: 1; min-width: 150px; padding: 0.7rem 0.85rem; border-radius: 12px;
        background: linear-gradient(160deg, rgba(47,217,255,0.08), rgba(4,7,13,0.1));
        border: 1px solid rgba(47,217,255,0.22);
    }}
    .wave-card .wave-name {{
        font-family: 'JetBrains Mono', monospace; font-weight: 600; font-size: 0.85rem;
        color: {ACCENT}; display:flex; justify-content: space-between;
    }}
    .wave-card .wave-hz {{ color: #7FA8BF; font-size: 0.72rem; font-family: 'JetBrains Mono', monospace; }}
    .wave-card .wave-desc {{ color: #B9CCDA; font-size: 0.74rem; margin-top: 0.3rem; line-height: 1.35; }}
    </style>
    """,
    unsafe_allow_html=True,
)

BRAINWAVE_BANDS = [
    ("Delta", "0.5–4 Hz", "Deep, dreamless sleep; dominant in infants and during restorative healing."),
    ("Theta", "4–8 Hz", "Light sleep, deep meditation, and memory consolidation."),
    ("Alpha", "8–13 Hz", "Relaxed wakefulness — calm, eyes-closed resting focus."),
    ("Beta", "13–30 Hz", "Active thinking, alert problem-solving, normal waking consciousness."),
    ("Gamma", "30–100 Hz", "High-level cognitive processing, sensory binding, peak concentration."),
]


# Shared Three.js geometry builder used by the scrollytelling brain. The
# default/primary visual is now one of two GLB brain scans the user
# generated with Meshy AI (static/models/brain_detailed.glb and
# brain_transparent.glb, switchable in the UI) — both ship as raw geometry
# with no material/normals/colors of their own, so the same electric-blue,
# semi-transparent material defined below is applied to whichever is
# loaded. buildProceduralBrainMeshes() below (no external asset) is kept
# only as the fallback shown instantly while a GLB is still downloading,
# or if loading one fails. Rendered as a shaded solid with
# a soft outer glow instead of a raw wireframe, because drawing every edge
# of a low-poly icosahedron (the earlier approach) reads as a faceted
# "geodesic dome," not a brain, however it's deformed. Shape choices:
# elongated front-to-back, narrowed side-to-side (very roughly matching a
# human brain's actual proportions), a carved central longitudinal fissure
# splitting the upper surface into two hemispheres, higher-frequency noise
# for small gyrus/sulcus-like bumps, and a flattened underside for the
# brainstem/cerebellum region. Still explicitly schematic/stylized, not an
# anatomically precise reconstruction — said plainly in every caption that
# uses it.
BRAIN_GROUP_JS = r"""
    function addBrainLights(scene) {
        scene.add(new THREE.AmbientLight(0x3a6a88, 0.9));
        const key = new THREE.DirectionalLight(0x9ff2ff, 1.1);
        key.position.set(3, 4, 5);
        scene.add(key);
    }

    // Shared "electric blue, semi-transparent" look applied to any brain
    // geometry — the procedural fallback and both uploaded GLB models all
    // go through this so they read as one consistent visual style, not
    // three different-looking objects.
    function brainMeshesFromGeometry(geo) {
        const solid = new THREE.Mesh(geo, new THREE.MeshPhongMaterial({
            color: 0x0c3a52, emissive: 0x0a2d44, specular: 0x8fe9ff,
            shininess: 48, transparent: true, opacity: 0.55, side: THREE.DoubleSide,
        }));
        const glow = new THREE.Mesh(geo.clone(), new THREE.MeshBasicMaterial({
            color: 0x2fd9ff, transparent: true, opacity: 0.12,
            side: THREE.BackSide, blending: THREE.AdditiveBlending,
        }));
        glow.scale.set(1.045, 1.045, 1.045);
        const points = new THREE.Points(geo, new THREE.PointsMaterial({
            color: 0x9ff2ff, size: 0.02, transparent: true, opacity: 0.4,
        }));
        return [solid, glow, points];
    }

    // Procedural, organic brain-like form (no external 3D asset) — the
    // always-available fallback, and the default before a GLB model
    // finishes loading. Rendered as a shaded solid with a soft outer glow
    // instead of a raw wireframe, because drawing every edge of a low-poly
    // icosahedron (the earlier approach) reads as a faceted "geodesic
    // dome," not a brain, however it's deformed. Shape choices: elongated
    // front-to-back, narrowed side-to-side (very roughly matching a human
    // brain's actual proportions), a carved central longitudinal fissure
    // splitting the upper surface into two hemispheres, higher-frequency
    // noise for small gyrus/sulcus-like bumps, and a flattened underside
    // for the brainstem/cerebellum region. Still explicitly schematic, not
    // an anatomically precise reconstruction.
    function buildProceduralBrainMeshes() {
        const geo = new THREE.IcosahedronGeometry(2.3, 6);
        const posAttr = geo.attributes.position;
        const v = new THREE.Vector3();
        for (let i = 0; i < posAttr.count; i++) {
            v.fromBufferAttribute(posAttr, i);
            const n = v.clone().normalize();
            const bump = Math.sin(n.x * 9.1 + n.y * 7.3) * 0.05
                       + Math.sin(n.y * 8.4 + n.z * 6.1) * 0.045
                       + Math.sin(n.z * 10.2 + n.x * 5.5) * 0.04;
            let d = v.clone().addScaledVector(n, bump);
            d.x *= 0.80; d.y *= 0.95; d.z *= 1.22;
            if (d.y > -0.1) {
                const fissure = Math.exp(-(d.x * d.x) / (2 * 0.16 * 0.16)) * 0.42;
                d.y -= fissure * Math.max(0, d.y + 0.1);
                d.x += Math.sign(d.x) * fissure * 0.18;
            }
            if (d.y < -1.3) { d.y = -1.3 - (-1.3 - d.y) * 0.4; }
            posAttr.setXYZ(i, d.x, d.y, d.z);
        }
        geo.computeVertexNormals();
        return { meshes: brainMeshesFromGeometry(geo), pointCount: posAttr.count };
    }

    // Loads one of the user-provided Meshy AI GLB brain scans, re-centers
    // and uniformly scales it to match this scene (the source files have
    // no materials/normals of their own — just raw geometry — so the same
    // electric-blue, semi-transparent material above is applied here too,
    // via computeVertexNormals() since the GLB ships position data only).
    //
    // base64Data is parsed directly in-memory (GLTFLoader.parse), not
    // fetched by URL (GLTFLoader.load) — Streamlit's static-file route
    // (server.enableStaticServing) worked on localhost but came back 404
    // on the deployed Streamlit Community Cloud instance (verified by
    // hitting the URL directly), silently dropping back to the low-poly
    // procedural placeholder there. Embedding the model's bytes in the
    // page itself has no dependency on that route at all.
    function loadGlbBrainMeshes(base64Data) {
        return new Promise((resolve, reject) => {
            const binary = atob(base64Data);
            const bytes = new Uint8Array(binary.length);
            for (let i = 0; i < binary.length; i++) { bytes[i] = binary.charCodeAt(i); }
            const loader = new THREE.GLTFLoader();
            loader.parse(bytes.buffer, '', (gltf) => {
                let geo = null;
                gltf.scene.traverse((child) => {
                    if (child.isMesh && !geo) geo = child.geometry;
                });
                if (!geo) { reject(new Error('No mesh found in GLB')); return; }
                geo.computeVertexNormals();
                geo.center();
                geo.computeBoundingSphere();
                const scale = 2.3 / (geo.boundingSphere ? geo.boundingSphere.radius : 1);
                geo.scale(scale, scale, scale);
                let pointCount = geo.attributes.position.count;
                resolve({ meshes: brainMeshesFromGeometry(geo), pointCount });
            }, (err) => reject(err));
        });
    }
"""


# Scroll-driven "explore the brain" story. Each entry: schematic anchor
# point (hand-placed, not from any atlas), a one-line function blurb, and
# which of this project's ACTUAL 4 trained
# classes (BRAIN_TUMOR_CLASSES) is most associated with that region, so the
# story connects back to the real classifier rather than being pure
# decoration. Brainstem/cerebellum tumors are real and serious (including
# pediatric brainstem glioma) — described factually, not dramatized.
BRAIN_STORY_SECTIONS = [
    {
        "name": "Cerebrum",
        "anchor": (0.24, 1.9, 1.098),
        "function": "The outer, folded cortex — reasoning, movement, sensation, language.",
        "tumor_class": "glioma",
        "tumor_note": "The single most common site for gliomas and meningiomas in adults — "
                       "most of this project's training images come from this region.",
    },
    {
        "name": "Thalamus",
        "anchor": (0.08, 0.095, 0.488),
        "function": "A deep relay station — routes almost all sensory signals to the cortex.",
        "tumor_class": "glioma",
        "tumor_note": "Thalamic gliomas sit deep in the brain, often in children, and are "
                       "notoriously hard to reach surgically because of what surrounds them.",
    },
    {
        "name": "Hippocampus",
        "anchor": (1.36, -0.38, 0.61),
        "function": "Part of the temporal lobe — forms new long-term memories.",
        "tumor_class": "glioma",
        "tumor_note": "Temporal-lobe gliomas near here often first show up as seizures, "
                       "before any memory symptom appears.",
    },
    {
        "name": "Amygdala",
        "anchor": (-1.28, -0.475, 0.732),
        "function": "Also temporal lobe — processes fear and emotional response.",
        "tumor_class": "meningioma",
        "tumor_note": "Meningiomas grow from the meninges (the brain's outer membrane), so "
                       "they commonly press in on temporal-lobe structures like this from outside.",
    },
    {
        "name": "Pituitary gland",
        "anchor": (0.0, -0.855, 1.952),
        "function": "A pea-sized gland at the base of the brain — controls hormone release.",
        "tumor_class": "pituitary",
        "tumor_note": "Pituitary adenomas are usually benign and grow slowly, but can disrupt "
                       "hormones or press on the nearby optic nerves. This is the third of the "
                       "project's four trained classes.",
    },
    {
        "name": "Brainstem",
        "anchor": (0.0, -1.995, 0.122),
        "function": "Controls breathing, heart rate, and consciousness itself.",
        "tumor_class": "glioma",
        "tumor_note": "Brainstem gliomas are a well-known pediatric case: because of their "
                       "location, they're treated very differently from a cortical glioma — "
                       "location, not just tumor type, changes everything about prognosis.",
    },
    {
        "name": "Cerebellum",
        "anchor": (-0.16, -1.235, -2.074),
        "function": "Coordinates balance, posture, and fine motor movement.",
        "tumor_class": "glioma",
        "tumor_note": "Medulloblastoma, the most common childhood brain tumor, typically "
                       "starts here — a reminder that tumor type distribution shifts a lot "
                       "between pediatric and adult patients.",
    },
]


# Two distinct scroll passes over the same 7 regions, per the user's
# explicit request that anatomy and tumor-site info NOT be shown merged
# into one single panel: pass 1 tours the anatomy (function only), pass 2
# re-visits the same regions to show which trained tumor class is
# associated with each (tumor class + note only). Doubling the stop list
# is what drives this — the camera/marker code below is generic over
# however many stops there are.
BRAIN_STORY_STOPS = (
    [{**s, "mode": "anatomy", "phase": "Part 1 — Explore the anatomy"} for s in BRAIN_STORY_SECTIONS]
    + [{**s, "mode": "tumor", "phase": "Part 2 — Where tumors form"} for s in BRAIN_STORY_SECTIONS]
)


@st.cache_resource
def _load_glb_base64(filename: str) -> str:
    """Base64 of a GLB model, embedded directly in the page rather than
    fetched by URL — see the long comment on loadGlbBrainMeshes in
    BRAIN_GROUP_JS for why: Streamlit's static-file-serving route 404s
    on the deployed Streamlit Community Cloud instance even though it
    works on localhost, so the brain silently fell back to the low-poly
    procedural placeholder there. Cached so the ~4MB read+encode happens
    once per process, not on every rerun/model switch.
    """
    path = PROJECT_ROOT / "static" / "models" / filename
    return base64.b64encode(path.read_bytes()).decode("ascii")


def render_brain_story(height: int = 720) -> None:
    """A self-contained scroll-driven story through schematic brain regions.

    The 3D centerpiece is one of two GLB brain models (user-generated with
    Meshy AI; see static/models/) tinted electric-blue and semi-transparent
    via a shared Three.js material, switchable live with the two buttons in
    the top-right. A procedurally generated placeholder shows instantly
    while a model is still downloading (~4MB each). Region anchor points
    are still hand-placed/schematic (neither GLB ships labeled sub-parts —
    checked directly in their glTF JSON, each is a single unnamed mesh), so
    this is a stylized visualization, not an anatomical atlas.

    Deliberately scrolls WITHIN its own internal container (not the outer
    Streamlit page) — a Streamlit component lives in a sandboxed iframe, so
    syncing to the real page scroll is unreliable across browsers. Scrolling
    inside this box instead sidesteps that entirely while still giving the
    "unrolling story" feel: scroll down, the camera glides to the next
    brain region, with real anatomy/tumor-type notes crossfading in.
    Ambient tone is a procedurally generated Web Audio hum (no external
    audio file), off by default, toggled by the listener themselves.
    """
    sections_js = json.dumps(BRAIN_STORY_STOPS)
    waves_js = json.dumps(BRAINWAVE_BANDS)
    n = len(BRAIN_STORY_STOPS)
    html = """
    <style>
      html, body { margin:0; padding:0; height:100%; overflow:hidden; }

      /* Mobile: every control below is absolutely positioned for the
         desktop layout (status text left, phase banner centered, model
         buttons top-right, legend a wide box on the right) — all of
         which collide into an unreadable pile-up once the iframe itself
         is only ~375px wide, since nothing was shrinking or moving out
         of each other's way. Reflow into non-overlapping bands instead:
         model-switch + sound buttons own the very top strip, the phase
         banner sits in its own row below them, the legend becomes a
         slim strip pinned high enough to clear the bottom info panel. */
      /* All of these elements set their default position/size inline
         (style="..."), which otherwise always beats a stylesheet rule
         regardless of selector — !important is required here to
         actually override them, not stylistic preference. */
      @media (max-width: 900px) {
        #story-model-status { display: none !important; }
        #story-phase-banner { top: 58px !important; font-size: 9px !important; padding: 4px 10px !important; }
        .story-model-btn { font-size: 9px !important; padding: 4px 7px !important; }
        #story-sound-btn { font-size: 9px !important; padding: 4px 8px !important; }
        #story-legend-panel {
          top: 96px !important; bottom: auto !important; max-height: 150px !important;
          min-width: 0 !important; width: 116px !important; max-width: 116px !important;
          padding: 7px 8px !important; font-size: 9px !important;
        }
        #story-legend-panel div { font-size: 9px !important; }
        #story-panel { left: 10px !important; right: 10px !important; max-width: none !important; bottom: 10px !important; padding: 12px 14px !important; }
        #story-name { font-size: 1.1rem !important; }
      }
    </style>
    <div id="story-wrap" style="width:100%; height:100%; position:relative; border-radius:0;
         overflow:hidden; font-family:'Space Grotesk',sans-serif;">

      <div id="story-wordmark" style="position:absolute; left:0; right:0; top:25%; bottom:25%; z-index:0;
           display:flex; align-items:center; justify-content:center; pointer-events:none; overflow:hidden;">
        <div style="font-weight:800; letter-spacing:-0.02em; white-space:nowrap;
             font-size:clamp(48px, 13vw, 240px); line-height:1;
             background:linear-gradient(90deg, rgba(79,232,255,0.5), rgba(143,233,255,0.26));
             -webkit-background-clip:text; background-clip:text; color:transparent;
             filter:drop-shadow(0 0 28px rgba(47,217,255,0.22));">BASIRA AI</div>
      </div>

      <canvas id="story-canvas" style="position:absolute; inset:0; width:100%; height:100%; z-index:1; pointer-events:auto; cursor:grab;"></canvas>

      <div id="story-phase-banner" style="position:absolute; top:18px; left:50%; transform:translateX(-50%); z-index:3;
           font-family:'JetBrains Mono',monospace; font-size:11px; letter-spacing:0.12em; text-transform:uppercase;
           color:#9ff2ff; background:rgba(4,7,13,0.6); border:1px solid rgba(47,217,255,0.35); border-radius:999px;
           padding:5px 16px; pointer-events:none;"></div>

      <div id="story-panel" style="position:absolute; left:24px; bottom:28px; max-width:360px; z-index:3;
           background:rgba(4,7,13,0.68); border:1px solid rgba(47,217,255,0.3); border-radius:14px;
           padding:16px 18px; pointer-events:auto; backdrop-filter:blur(2px);">
        <div id="story-index" style="font-family:'JetBrains Mono',monospace; font-size:10px; color:#6fe0ff; letter-spacing:0.1em;"></div>
        <div id="story-name" style="font-size:1.4rem; font-weight:700; color:#eafbff; margin:2px 0 8px 0;"></div>
        <div id="story-fn" style="font-size:0.82rem; color:#b9ccda; margin-bottom:8px; line-height:1.4;"></div>
        <div id="story-class-wrap">
          <div style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.08em; color:#6fe0ff; margin-bottom:3px;">associated class in this project</div>
          <div id="story-class" style="font-family:'JetBrains Mono',monospace; font-size:0.85rem; color:#4FE8A4; margin-bottom:6px;"></div>
          <div id="story-note" style="font-size:0.78rem; color:#9fb4c7; line-height:1.45;"></div>
        </div>
        <div style="display:flex; gap:8px; margin-top:12px;">
          <button id="story-prev-btn" style="flex:1; background:rgba(47,217,255,0.1); border:1px solid rgba(47,217,255,0.35);
               color:#cfefff; border-radius:999px; padding:6px 10px; font-size:12px; font-family:'JetBrains Mono',monospace;
               cursor:pointer; pointer-events:auto;">‹ Prev</button>
          <button id="story-next-btn" style="flex:1; background:rgba(47,217,255,0.18); border:1px solid rgba(47,217,255,0.5);
               color:#eafbff; border-radius:999px; padding:6px 10px; font-size:12px; font-family:'JetBrains Mono',monospace;
               cursor:pointer; pointer-events:auto;">Next ›</button>
        </div>
      </div>

      <div style="position:absolute; top:10px; right:12px; z-index:3; display:flex; flex-direction:column; align-items:flex-end; gap:8px;">
        <div style="display:flex; gap:6px;">
          <button id="story-model-detailed" class="story-model-btn" style="background:rgba(47,217,255,0.18); border:1px solid rgba(47,217,255,0.5);
               color:#eafbff; border-radius:999px; padding:5px 10px; font-size:10.5px; font-family:'JetBrains Mono',monospace;
               cursor:pointer; pointer-events:auto;">Detailed model</button>
          <button id="story-model-transparent" class="story-model-btn" style="background:rgba(4,7,13,0.6); border:1px solid rgba(47,217,255,0.3);
               color:#9ff2ff; border-radius:999px; padding:5px 10px; font-size:10.5px; font-family:'JetBrains Mono',monospace;
               cursor:pointer; pointer-events:auto;">Transparent model</button>
        </div>
        <button id="story-sound-btn" style="background:rgba(4,7,13,0.6); border:1px solid rgba(47,217,255,0.3);
             color:#9ff2ff; border-radius:999px; padding:5px 12px; font-size:11px; font-family:'JetBrains Mono',monospace;
             cursor:pointer; pointer-events:auto;">🔈 ambient tone: off</button>
      </div>

      <div id="story-legend-panel" style="position:absolute; right:12px; bottom:20px; top:220px; z-index:3; background:rgba(4,7,13,0.62);
           border:1px solid rgba(47,217,255,0.25); border-radius:10px; padding:10px 12px 10px 12px; pointer-events:auto;
           min-width:168px; max-width:200px; overflow-y:auto;">
        <div style="font-family:'JetBrains Mono',monospace; font-size:9px; letter-spacing:0.1em;
             color:#6fe0ff; text-transform:uppercase; margin-bottom:5px; position:sticky; top:0;">legend</div>
        <div id="story-legend"></div>
        <div style="font-family:'JetBrains Mono',monospace; font-size:9px; letter-spacing:0.1em;
             color:#6fe0ff; text-transform:uppercase; margin:9px 0 5px 0;">eeg brainwave bands (context only)</div>
        <div id="story-waves"></div>
      </div>

      <div id="story-model-status" style="position:absolute; top:10px; left:14px; z-index:3; font-family:'JetBrains Mono',monospace; font-size:10px;
           color:rgba(160,220,255,0.55); letter-spacing:0.08em; text-transform:uppercase; pointer-events:none;">
        use ‹ Prev / Next › to explore · loading detailed brain model…
      </div>
    </div>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script src="https://unpkg.com/three@0.128.0/examples/js/loaders/GLTFLoader.js"></script>
    <script src="https://unpkg.com/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
    <script>
    (function() {
        const SECTIONS = __SECTIONS__;
        const WAVES = __WAVES__;
        const N = SECTIONS.length;
        const wrap = document.getElementById('story-wrap');
        const canvas = document.getElementById('story-canvas');
        // Streamlit sizes this component's enclosing <iframe> itself on a
        // short delay after the srcdoc first loads, so wrap.clientWidth/
        // Height can briefly read 0 on first execution. Fall back to the
        // declared __HEIGHT__ px immediately, then re-measure once layout
        // settles.
        const fallbackHeight = __HEIGHT__;
        let width = wrap.clientWidth || 640, height = wrap.clientHeight || fallbackHeight;

        function resizeRenderer() {
            width = wrap.clientWidth || width;
            height = wrap.clientHeight || height;
            renderer.setSize(width, height);
            camera.aspect = width / height; camera.updateProjectionMatrix();
        }

        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
        camera.position.set(0, 1.2, 7);
        // powerPreference asks for the discrete GPU where one exists
        // (laptops commonly default WebGL to the integrated chip, which
        // struggles most with this scene's overlapping transparent
        // meshes). Pixel ratio capped at 1.5 rather than 2 — on a 2x/3x
        // display that's still well above 1x, visually indistinguishable
        // at normal viewing distance, but meaningfully fewer fragments
        // for the GPU to shade every frame. Neither touches the model's
        // own geometry/point density — nothing about the brain itself is
        // reduced, only how many screen pixels it's rasterized into.
        const renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
        renderer.setSize(width, height);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));

        // The camera stays fixed/centered; the viewer drags to orbit it
        // themselves (click + hold + move). enableZoom is off so the wheel
        // is left entirely to the scroll-progress listener below, not
        // fought over between dolly-zoom and story advancement.
        const controls = new THREE.OrbitControls(camera, canvas);
        controls.target.set(0, 0, 0);
        controls.enableZoom = false;
        controls.enablePan = false;
        controls.enableDamping = true;
        controls.dampingFactor = 0.08;
        controls.rotateSpeed = 0.6;

        // Auto-rotate the MODEL ITSELF (not the camera) slowly around its
        // own fixed center when the viewer isn't touching it, so it never
        // drifts off-center — just spins in place. Dragging pauses it;
        // it resumes a moment after release, not instantly (less jarring).
        let autoRotate = true, resumeTimer = null;
        controls.addEventListener('start', () => {
            autoRotate = false;
            canvas.style.cursor = 'grabbing';
            if (resumeTimer) clearTimeout(resumeTimer);
        });
        controls.addEventListener('end', () => {
            canvas.style.cursor = 'grab';
            resumeTimer = setTimeout(() => { autoRotate = true; }, 1500);
        });

        __BUILD_BRAIN_GROUP_FN__

        addBrainLights(scene);
        const group = new THREE.Group();
        scene.add(group);

        const GLB_MODELS = {
            detailed: { data: '__GLB_DETAILED_B64__', label: 'Detailed brain model (Meshy AI)' },
            transparent: { data: '__GLB_TRANSPARENT_B64__', label: 'Transparent brain model (Meshy AI)' },
        };
        let currentMeshes = [];
        const statusEl = document.getElementById('story-model-status');
        const btnDetailed = document.getElementById('story-model-detailed');
        const btnTransparent = document.getElementById('story-model-transparent');

        function swapMeshes(newMeshes) {
            currentMeshes.forEach((m) => group.remove(m));
            currentMeshes = newMeshes;
            newMeshes.forEach((m) => group.add(m));
        }

        // Show the procedural brain immediately (no load time), then
        // replace it with the real Meshy AI scan once it finishes loading
        // — so the page never shows an empty box while a 4MB+ GLB fetches.
        swapMeshes(buildProceduralBrainMeshes().meshes);

        function loadModel(key, btnActive, btnInactive) {
            statusEl.textContent = 'use ‹ Prev / Next › to explore · loading ' + GLB_MODELS[key].label + '…';
            btnActive.style.background = 'rgba(47,217,255,0.18)'; btnActive.style.color = '#eafbff'; btnActive.style.borderColor = 'rgba(47,217,255,0.5)';
            btnInactive.style.background = 'rgba(4,7,13,0.6)'; btnInactive.style.color = '#9ff2ff'; btnInactive.style.borderColor = 'rgba(47,217,255,0.3)';
            loadGlbBrainMeshes(GLB_MODELS[key].data).then(({ meshes }) => {
                swapMeshes(meshes);
                statusEl.textContent = 'use ‹ Prev / Next › to explore · ' + GLB_MODELS[key].label + ' (not a real scan)';
            }).catch((err) => {
                console.error('GLB load failed, keeping procedural fallback:', err);
                statusEl.textContent = 'use ‹ Prev / Next › to explore · model failed to load, showing fallback visualization';
            });
        }
        btnDetailed.addEventListener('click', () => loadModel('detailed', btnDetailed, btnTransparent));
        btnTransparent.addEventListener('click', () => loadModel('transparent', btnTransparent, btnDetailed));
        loadModel('detailed', btnDetailed, btnTransparent);

        // SECTIONS holds TWO passes over the same regions (anatomy, then
        // tumor sites — see BRAIN_STORY_STOPS in app.py) so the two kinds
        // of information are never shown merged in one panel. Markers only
        // need one set per unique region, reused by both passes.
        const REGION_COUNT = N / 2;
        const REGIONS = SECTIONS.slice(0, REGION_COUNT);

        // Glowing marker dots at each region anchor; the active one pulses
        // bigger/brighter. depthTest:false keeps them visible even when
        // they'd otherwise sit behind the now-solid, shaded brain mesh.
        // ANCHOR_SHRINK: the schematic anchors were hand-placed against the
        // old procedural blob's specific deformed shape. The real GLB scans
        // have a completely different (and non-spherical) surface, so those
        // same coordinates land outside the actual mesh in many directions.
        // Shrinking them toward the center keeps every marker visibly
        // embedded in the model instead of floating past its surface —
        // still schematic, now at least visually inside the brain.
        const ANCHOR_SHRINK = 0.45;
        const markers = REGIONS.map((s) => {
            const m = new THREE.Mesh(
                new THREE.SphereGeometry(0.07, 12, 12),
                new THREE.MeshBasicMaterial({
                    color: 0x4fe8ff, transparent: true, opacity: 0.9, depthTest: false,
                })
            );
            m.renderOrder = 10;
            m.position.set(s.anchor[0] * ANCHOR_SHRINK, s.anchor[1] * ANCHOR_SHRINK, s.anchor[2] * ANCHOR_SHRINK);
            group.add(m);
            return m;
        });

        const panelEls = {
            index: document.getElementById('story-index'),
            name: document.getElementById('story-name'),
            fn: document.getElementById('story-fn'),
            classWrap: document.getElementById('story-class-wrap'),
            cls: document.getElementById('story-class'),
            note: document.getElementById('story-note'),
        };
        const phaseBannerEl = document.getElementById('story-phase-banner');

        const legendEl = document.getElementById('story-legend');
        const legendRows = REGIONS.map((s, j) => {
            const row = document.createElement('div');
            row.style.cssText = "font-size:10.5px; padding:2px 0; white-space:nowrap; transition:opacity 0.15s; cursor:pointer;";
            row.innerHTML = '<span style="color:#2fd9ff;">●</span> <span style="color:#dcefff;">' + s.name +
                '</span> <span style="color:#6fa0b8; font-family:JetBrains Mono,monospace;">' + s.tumor_class + '</span>';
            row.addEventListener('click', () => { goTo(currentIndex < REGION_COUNT ? j : j + REGION_COUNT); });
            legendEl.appendChild(row);
            return row;
        });

        const wavesEl = document.getElementById('story-waves');
        WAVES.forEach(([name, hz]) => {
            const row = document.createElement('div');
            row.style.cssText = "font-size:10.5px; padding:2px 0; white-space:nowrap;";
            row.innerHTML = '<span style="color:#dcefff;">' + name + '</span> ' +
                '<span style="color:#6fa0b8; font-family:JetBrains Mono,monospace;">' + hz + '</span>';
            wavesEl.appendChild(row);
        });

        function setPanel(i) {
            const s = SECTIONS[i];
            const regionIdx = i % REGION_COUNT;
            panelEls.index.textContent = 'REGION ' + (regionIdx + 1) + ' / ' + REGION_COUNT;
            panelEls.name.textContent = s.name;
            phaseBannerEl.textContent = s.phase;
            if (s.mode === 'anatomy') {
                panelEls.fn.style.display = '';
                panelEls.classWrap.style.display = 'none';
                panelEls.fn.textContent = s.function;
            } else {
                panelEls.fn.style.display = 'none';
                panelEls.classWrap.style.display = '';
                panelEls.cls.textContent = s.tumor_class;
                panelEls.note.textContent = s.tumor_note;
            }
            legendRows.forEach((row, j) => { row.style.opacity = j === regionIdx ? '1' : '0.45'; });
        }

        // Explicit Prev/Next (and clicking a legend row) drive the story
        // instead of capturing the mouse wheel — wheel-capture repeatedly
        // caused real problems (fighting OrbitControls for the pointer,
        // and trapping normal page scroll so content below the fold
        // couldn't be reached), so the wheel is now left alone entirely:
        // it always scrolls the actual Streamlit page, never this
        // component. currentIndex is a plain integer; marker scale still
        // animates smoothly frame-to-frame via a simple lerp in animate().
        let currentIndex = 0;
        function goTo(i) {
            currentIndex = Math.max(0, Math.min(N - 1, i));
            setPanel(currentIndex);
        }
        setPanel(0);
        document.getElementById('story-prev-btn').addEventListener('click', () => goTo(currentIndex - 1));
        document.getElementById('story-next-btn').addEventListener('click', () => goTo(currentIndex + 1));

        // This component lives in an iframe whose own document has nothing
        // to scroll (html/body are overflow:hidden), so a wheel event over
        // it just gets swallowed by default — the real Streamlit page
        // behind it never moves without this. Streamlit's real scroll
        // container is a specific element ([data-testid="stMain"]), not
        // window/body/documentElement, found once (walking up through
        // Streamlit Cloud's extra wrapping iframe if needed) and cached.
        //
        // The wheel handler itself only accumulates a number — no DOM
        // access at all — and the actual scrollTop write happens once per
        // animation frame inside animate() below, not once per wheel tick
        // (which can fire far faster than the screen can redraw). Writing
        // scrollTop forces the browser to recompute layout, and doing that
        // dozens of times within a single frame, on top of this component's
        // own WebGL rendering, is what was making scrolling visibly stutter.
        let cachedMainEl = null;
        function getMainEl() {
            if (cachedMainEl && cachedMainEl.isConnected) return cachedMainEl;
            try {
                let win = window.parent;
                for (let i = 0; i < 5 && win; i++) {
                    const main = win.document.querySelector('[data-testid="stMain"]');
                    if (main) { cachedMainEl = main; return main; }
                    if (win === win.parent) break;
                    win = win.parent;
                }
            } catch (err) { /* cross-origin: nothing we can do */ }
            return null;
        }
        // Hovering the legend/EEG panel should scroll that panel's own
        // overflow-y:auto content, not the outer page — dropped by
        // mistake when the wheel handler below was batched for
        // performance; restored here without re-introducing the per-tick
        // scrollTop writes that caused the original stutter.
        const legendPanelEl = document.getElementById('story-legend-panel');
        let pendingScrollDelta = 0;
        wrap.addEventListener('wheel', (e) => {
            if (legendPanelEl.contains(e.target)) return;
            pendingScrollDelta += e.deltaY;
        }, { passive: true });

        // Ambient tone: a soft Web Audio pad, no external audio file. Off
        // by default; only starts after the listener explicitly clicks,
        // consistent with browser autoplay rules and good manners.
        let audioCtx = null, oscA = null, oscB = null, gainNode = null, soundOn = false;
        const soundBtn = document.getElementById('story-sound-btn');
        soundBtn.addEventListener('click', () => {
            if (!audioCtx) {
                audioCtx = new (window.AudioContext || window.webkitAudioContext)();
                gainNode = audioCtx.createGain();
                gainNode.gain.value = 0.0;
                gainNode.connect(audioCtx.destination);
                oscA = audioCtx.createOscillator(); oscA.type = 'sine'; oscA.frequency.value = 110;
                oscB = audioCtx.createOscillator(); oscB.type = 'sine'; oscB.frequency.value = 164.8;
                oscA.connect(gainNode); oscB.connect(gainNode);
                oscA.start(); oscB.start();
            }
            soundOn = !soundOn;
            gainNode.gain.linearRampToValueAtTime(soundOn ? 0.035 : 0.0, audioCtx.currentTime + 0.6);
            soundBtn.textContent = soundOn ? '🔊 ambient tone: on' : '🔈 ambient tone: off';
        });

        markers.forEach((m) => { m.userData.scale = 1; });
        function animate() {
            requestAnimationFrame(animate);

            // One scrollTop write per frame, not per wheel tick — see the
            // long comment by pendingScrollDelta above for why.
            if (pendingScrollDelta !== 0) {
                const main = getMainEl();
                if (main) { main.scrollTop += pendingScrollDelta; }
                pendingScrollDelta = 0;
            }

            // Prev/Next/legend-click set currentIndex directly (no more
            // scroll-driven progress); the model keeps a slow, gentle spin
            // around its own fixed center unless the viewer is dragging it.
            if (autoRotate) { group.rotation.y += 0.0015; }
            controls.update();

            const activeRegion = currentIndex % REGION_COUNT;
            markers.forEach((m, i) => {
                m.userData.scale += ((i === activeRegion ? 3.2 : 1) - m.userData.scale) * 0.15;
                m.scale.setScalar(m.userData.scale);
                m.material.opacity = 0.35 + (i === activeRegion ? 0.65 : 0);
            });

            renderer.render(scene, camera);
        }
        animate();

        // Re-measure a few times shortly after load, since Streamlit
        // resizes the enclosing iframe asynchronously.
        [50, 250, 800].forEach(ms => setTimeout(resizeRenderer, ms));
        window.addEventListener('resize', resizeRenderer);
    })();
    </script>
    """.replace("__HEIGHT__", str(height)).replace("__SECTIONS__", sections_js).replace("__WAVES__", waves_js)
    html = html.replace("__GLB_DETAILED_B64__", _load_glb_base64("brain_detailed.glb"))
    html = html.replace("__GLB_TRANSPARENT_B64__", _load_glb_base64("brain_transparent.glb"))
    html = html.replace("__BUILD_BRAIN_GROUP_FN__", BRAIN_GROUP_JS)
    components.html(html, height=height + 10)


if "admin_authenticated" not in st.session_state:
    st.session_state.admin_authenticated = False
if "active_image_bytes" not in st.session_state:
    st.session_state.active_image_bytes = None
if "active_image_source" not in st.session_state:
    st.session_state.active_image_source = None

with st.sidebar:
    st.markdown("### 🧠 Basira AI")
    st.caption("Illuminating hidden patterns in brain MRI")
    st.markdown("---")
    st.subheader("Administrator")
    configured_password = os.environ.get(ADMIN_PASSWORD_ENV)
    if not configured_password:
        st.caption(
            f"Set the `{ADMIN_PASSWORD_ENV}` environment variable before "
            "launch to enable admin-only exports."
        )
    elif st.session_state.admin_authenticated:
        st.success("Admin unlocked")
    else:
        entered = st.text_input("Admin password", type="password")
        if st.button("Unlock"):
            if entered == configured_password:
                st.session_state.admin_authenticated = True
                st.rerun()
            else:
                st.error("Incorrect password")

try:
    _, _, app_metadata = load_model()
    model_available = True
    model_compatibility_error = None
except TumorClassifierUnavailable:
    model_available = False
    app_metadata = None
    model_compatibility_error = None
except ModelCompatibilityError as exc:
    model_available = False
    app_metadata = None
    model_compatibility_error = str(exc)

model_pill = (
    f'<span class="basira-pill ok">✅ Classifier: {app_metadata["model_name"]} (Kaggle)</span>'
    if model_available
    else (
        '<span class="basira-pill warn">⚠️ Classifier: incompatible</span>'
        if model_compatibility_error
        else '<span class="basira-pill warn">⚠️ Classifier: not trained</span>'
    )
)
if model_compatibility_error:
    st.warning(model_compatibility_error)

try:
    _, _ = load_anomaly_model()
    with open(MODELS_DIR / "anomaly_model_metadata.json") as f:
        anomaly_metadata = json.load(f)
    anomaly_pill = (
        f'<span class="basira-pill ok">✅ IXI anomaly detector: trained '
        f'({anomaly_metadata["n_training_slices"]} normal-brain slices)</span>'
    )
except (AnomalyDetectorUnavailable, FileNotFoundError):
    anomaly_pill = '<span class="basira-pill warn">⚠️ IXI anomaly detector: not trained</span>'

# ------------------------------------------------------------------- Navbar
# Brand left (itself a button — click it to return to the full-page brain
# view), four nav links right. Clicking any of them switches which page's
# content renders below (session_state-driven) — only the active page's
# Python block actually runs, so this is a real page switch, not several
# tabs' content all sitting hidden in one page's DOM at once. "Home" (the
# brain) and the 4 content pages are mutually exclusive by design: the
# brain never appears alongside page content, and no page content appears
# on the brain view — exactly one or the other renders below the navbar.
PAGES = ["Overview", "Try it", "Results & evaluation", "Documentation"]
if "active_page" not in st.session_state:
    st.session_state.active_page = "Home"

with st.container(key="navbar"):
    nav_brand_col, *nav_link_cols = st.columns([2.4, 1, 0.8, 1.7, 1.3])
    with nav_brand_col:
        if st.button("🧠 Basira AI.", key="nav_home", type="tertiary"):
            st.session_state.active_page = "Home"
            st.rerun()
    for col, page in zip(nav_link_cols, PAGES):
        with col:
            is_active = st.session_state.active_page == page
            if st.button(("● " if is_active else "") + page, key=f"nav_{page}", use_container_width=True):
                st.session_state.active_page = page
                st.rerun()

active_page = st.session_state.active_page

if active_page == "Home":
    # The brain IS the entire page here — no status pills, no disclaimer,
    # no other page's content mixed in, per explicit instruction.
    render_brain_story(height=760)
    st.stop()

# Every other page gets the same small status header (dataset/model status
# + disclaimer) above its own content — intentionally absent from the
# brain-only Home view above.
st.markdown(
    f"""
    <div class="basira-pills" style="margin:0.8rem 0;">
        {anomaly_pill}
        {model_pill}
        <span class="basira-pill info">🔵 Future scope: more problems, next semester</span>
    </div>
    <div class="basira-disclaimer">⚠️ {DISCLAIMER}</div>
    """,
    unsafe_allow_html=True,
)

# Shared across multiple pages below (and the admin export section at the
# bottom) — now that each page is a real conditional (only the active one
# runs), this can no longer be defined inside a single page's block the
# way it could when all tabs executed unconditionally every run.
test_results_path = EXPERIMENTS_RESULTS / "test_results.json"

# ---------------------------------------------------------------- Overview
if active_page == "Overview":
    if model_available and test_results_path.exists():
        with open(test_results_path) as f:
            tr = json.load(f)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Held-out accuracy", f"{tr['accuracy']*100:.1f}%")
        m2.metric("Macro F1", f"{tr['macro_f1']:.3f}")
        with m3:
            st.caption("Model")
            model_label = app_metadata["model_name"].replace("_", " ").title()
            st.markdown(
                f'<div style="font-size:1.3rem; font-weight:600;">{model_label}</div>',
                unsafe_allow_html=True,
            )
        m4.metric("Test images", sum(tr["confusion_matrix"][0]) * len(tr["labels"]))

    st.markdown(
        "This project investigates whether an **initially tumor-free** brain "
        "MRI can help estimate the risk of a **future** tumor diagnosis — "
        "that exact model isn't built, because no public dataset links a "
        "tumor-free baseline to a verified future diagnosis "
        "(see **Documentation → Dataset feasibility**). What *is* built and "
        "trained is an **anomaly detector trained only on normal, "
        "non-tumor brain scans** (IXI dataset) — it learns what a healthy "
        "brain looks like and flags scans that deviate from that baseline, "
        "in the same spirit as the original tumor-free framing, without "
        "needing tumor-labeled data. A supplementary **Educational Baseline "
        "Demo** (a classifier trained on labeled tumor images) is also "
        "included below to demonstrate the full feature-extraction + "
        "classification pipeline end-to-end, but it isn't the project's "
        "main model. For the future, we plan to keep extending this "
        "anomaly-detection approach to tackle further open problems in "
        "the upcoming semester."
    )

    st.markdown("**Pipeline**")
    st.markdown(
        """
        <div class="pipeline-wrap">
          <div class="pipeline-step"><div class="num">1</div><br/>Upload</div>
          <div class="pipeline-arrow">→</div>
          <div class="pipeline-step"><div class="num">2</div><br/>Validate</div>
          <div class="pipeline-arrow">→</div>
          <div class="pipeline-step"><div class="num">3</div><br/>Preprocess</div>
          <div class="pipeline-arrow">→</div>
          <div class="pipeline-step"><div class="num">4</div><br/>Extract features</div>
          <div class="pipeline-arrow">→</div>
          <div class="pipeline-step"><div class="num">5</div><br/>Classify</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="chip-row">
          <span class="chip">5 intensity features</span>
          <span class="chip">4 GLCM texture features</span>
          <span class="chip">3 shape / morphology features</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "👉 **Try it** for a live prediction, or **Results & evaluation** "
        "for the full numbers."
    )

# -------------------------------------------------------------------- Try it
if active_page == "Try it":
    st.subheader("Quick samples")
    st.caption(
        "Real images from the held-out Testing split (never used in "
        "training) — click one to run it through the pipeline instantly."
    )

    sample_cols = st.columns(len(BRAIN_TUMOR_CLASSES))
    for col, cls in zip(sample_cols, BRAIN_TUMOR_CLASSES):
        # One real image per class is bundled directly in the repo
        # (assets/samples/) so this always works — including on a
        # deployment where the full Kaggle dataset (gitignored, ~165MB)
        # was never present in the first place. Falls back to the full
        # local Testing split, if present, only for incidental variety.
        bundled_path = PROJECT_ROOT / "assets" / "samples" / f"{cls}.jpg"
        sample_dir = BRAIN_TUMOR_MRI_DIR / "Testing" / cls
        sample_path = bundled_path if bundled_path.exists() else None
        if sample_path is None and sample_dir.exists():
            sample_files = sorted(sample_dir.iterdir())
            sample_path = sample_files[0] if sample_files else None
        with col:
            if sample_path is not None:
                st.markdown(f'<div class="sample-card">', unsafe_allow_html=True)
                st.image(str(sample_path), caption=cls, use_container_width=True)
                if st.button(f"Use this", key=f"sample_{cls}"):
                    st.session_state.active_image_bytes = sample_path.read_bytes()
                    st.session_state.active_image_source = f"sample ({cls})"
                st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.caption("Sample not found")

    st.markdown("---")
    st.subheader("Or upload your own")
    st.caption(
        "Supported formats: JPG, JPEG, PNG. This demo accepts 2D slice "
        "images (not raw DICOM/NIfTI volumes)."
    )
    uploaded = st.file_uploader("Choose an MRI image", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        st.session_state.active_image_bytes = uploaded.getvalue()
        st.session_state.active_image_source = f"upload ({uploaded.name})"

    raw_bytes = st.session_state.active_image_bytes

    if raw_bytes is None:
        st.info("Pick a quick sample above or upload your own MRI slice to begin.")
    else:
        st.caption(f"Active image: {st.session_state.active_image_source}")

        tmp_check = io.BytesIO(raw_bytes)
        try:
            img = Image.open(tmp_check)
            img.verify()
            tmp_check.seek(0)
            img = Image.open(tmp_check)
            width, height = img.size
            valid = width >= 16 and height >= 16
            reason = "" if valid else "image too small"
        except Exception as exc:  # noqa: BLE001 - surface any PIL decode error to the user
            valid = False
            reason = str(exc)

        if not valid:
            st.error(f"Invalid image: {reason}")
        else:
            img = Image.open(io.BytesIO(raw_bytes)).convert("L")

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Uploaded image**")
                st.image(img, width=280)
            with col_b:
                st.markdown("**Preprocessed (128x128, normalized)**")
                processed = preprocess_image(img)
                st.image(processed, width=280, clamp=True)

            st.markdown("---")
            st.subheader("Extracted quantitative features")
            feats = extract_features(processed)
            feat_df = pd.DataFrame([feats]).T.rename(columns={0: "value"})
            st.dataframe(feat_df, use_container_width=True)

            st.download_button(
                "Download extracted features (JSON)",
                data=json.dumps(feats, indent=2),
                file_name="extracted_features.json",
                mime="application/json",
            )

            st.markdown("---")
            st.subheader("Educational Baseline Demo — existing-tumor classification")
            st.info(
                "This classifier detects a tumor type that is already "
                "visible in the uploaded image. It is a separate "
                "demonstration of the ML pipeline mechanics and is **not** "
                "a future-risk prediction."
            )
            try:
                model, scaler, metadata = load_model()
                tmp_path = MODELS_DIR / "_tmp_upload.png"
                img.save(tmp_path)
                result = predict_image(tmp_path, model, scaler, metadata)
                tmp_path.unlink(missing_ok=True)

                pred_col, chart_col = st.columns([1, 2])
                with pred_col:
                    st.metric("Predicted class", result["predicted_label"])
                with chart_col:
                    if result["class_probabilities"]:
                        proba_df = pd.DataFrame(
                            sorted(
                                result["class_probabilities"].items(),
                                key=lambda kv: -kv[1],
                            ),
                            columns=["class", "probability"],
                        )
                        st.bar_chart(proba_df.set_index("class"))
                st.caption(
                    "This score reflects model confidence on the "
                    "educational classification task only — it is not a "
                    "calibrated probability of future tumor development."
                )
            except TumorClassifierUnavailable as exc:
                st.warning(str(exc))
            except ModelCompatibilityError as exc:
                st.error(str(exc))

            st.markdown("---")
            st.subheader("Anomaly Detection (IXI normal-only) — separate experiment")
            st.info(
                "A second, independent model, trained **only** on normal "
                "brain scans from the public IXI dataset — it has never "
                "been shown a tumor image. It can only say whether this "
                "scan's features look unlike the normal brains it learned "
                "from; it cannot and does not identify a tumor type. This "
                "is a one-class anomaly detector (IsolationForest), not a "
                "classifier, and its output has not been validated against "
                "labeled tumor data in this environment — see "
                "`src/models/train_anomaly.py` for the full caveat."
            )
            try:
                anomaly_model, anomaly_scaler = load_anomaly_model()
                tmp_path2 = MODELS_DIR / "_tmp_upload_anomaly.png"
                img.save(tmp_path2)
                anomaly_result = predict_anomaly(tmp_path2, anomaly_model, anomaly_scaler)
                tmp_path2.unlink(missing_ok=True)

                a_col1, a_col2 = st.columns(2)
                with a_col1:
                    st.metric(
                        "Verdict",
                        "⚠️ Unlike normal brains" if anomaly_result["is_anomalous"] else "✅ Looks normal-like",
                    )
                with a_col2:
                    st.metric("Normality score", f"{anomaly_result['normality_score']:.3f}")
                st.caption(
                    "Higher normality score = more similar to the IXI "
                    "normal-brain feature distribution the model was "
                    "trained on."
                )
            except AnomalyDetectorUnavailable as exc:
                st.warning(str(exc))

# ------------------------------------------------------------ Results tab
if active_page == "Results & evaluation":
    st.subheader("Real results from the last training run")
    val_results_path = EXPERIMENTS_RESULTS / "validation_results.json"

    if not test_results_path.exists():
        st.info("No results yet. Run `python -m src.models.train` first.")
    else:
        with open(test_results_path) as f:
            tr = json.load(f)

        st.markdown("**Held-out Testing split — per class**")
        report_df = pd.DataFrame(tr["per_class_report"]).T
        report_df = report_df.loc[tr["labels"]]
        st.dataframe(
            report_df[["precision", "recall", "f1-score", "support"]].round(3),
            use_container_width=True,
        )

        col_cm, col_fi = st.columns(2)

        with col_cm:
            st.markdown("**Confusion matrix** (rows = true, cols = predicted)")
            cm = np.array(tr["confusion_matrix"])
            cm_df = pd.DataFrame(cm, index=tr["labels"], columns=tr["labels"])
            st.dataframe(
                cm_df.style.background_gradient(cmap="Purples", axis=None),
                use_container_width=True,
            )
            st.caption(
                "Glioma and meningioma are the most mutually confused "
                "classes — see docs/evaluation.md for the full breakdown."
            )

        with col_fi:
            st.markdown("**Feature importance** (trained model)")
            if model_available:
                model, _, metadata = load_model()
                if hasattr(model, "feature_importances_"):
                    fi_df = pd.DataFrame(
                        {
                            "feature": metadata["feature_names"],
                            "importance": model.feature_importances_,
                        }
                    ).sort_values("importance", ascending=True)
                    st.bar_chart(fi_df.set_index("feature"))
                else:
                    st.caption(
                        f"The selected model (`{metadata['model_name']}`) "
                        "does not expose per-feature importances directly."
                    )
            else:
                st.caption("Train a model first to see feature importance.")

        if val_results_path.exists():
            with open(val_results_path) as f:
                vr = json.load(f)
            st.markdown("---")
            st.markdown("**Model comparison (validation split)**")
            comp_df = pd.DataFrame(
                {
                    name: {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}
                    for name, m in vr.items()
                }
            ).T.round(3)
            st.bar_chart(comp_df)
            st.dataframe(comp_df, use_container_width=True)

        cnn_results_path = EXPERIMENTS_RESULTS / "cnn_test_results.json"
        if cnn_results_path.exists():
            with open(cnn_results_path) as f:
                cnn_tr = json.load(f)
            st.markdown("---")
            st.markdown("**Traditional ML vs. CNN — held-out Testing split**")
            st.caption(
                "Added as a separate comparison per the master prompt's own "
                "phasing: a neural network is only introduced after a "
                "traditional-ML baseline exists and is evaluated. The "
                "live 'Try it' demo still uses the Random Forest unless "
                "the CNN clearly and consistently outperforms it — see "
                "docs/evaluation.md for the full, honest comparison."
            )
            cnn_vs_rf = pd.DataFrame(
                {
                    "random_forest (baseline)": {
                        "accuracy": tr["accuracy"],
                        "macro_f1": tr["macro_f1"],
                    },
                    "simple_cnn (comparison)": {
                        "accuracy": cnn_tr["accuracy"],
                        "macro_f1": cnn_tr["macro_f1"],
                    },
                }
            ).T.round(3)
            st.dataframe(cnn_vs_rf, use_container_width=True)
        else:
            st.caption(
                "No CNN comparison yet — run `python -m src.models.train_cnn` "
                "to add one."
            )

# -------------------------------------------------------------- Docs tab
if active_page == "Documentation":
    st.subheader("Project documentation")
    st.caption(
        "These are real, version-controlled documents in `docs/` — not "
        "generated for this view."
    )
    doc_files = [
        ("📋 Dataset feasibility report", "dataset_feasibility.md"),
        ("❓ Research question & target definition", "research_question.md"),
        ("🧪 Methodology", "methodology.md"),
        ("📈 Evaluation results", "evaluation.md"),
        ("🏗️ Architecture", "architecture.md"),
        ("⚠️ Limitations", "limitations.md"),
        ("📚 References", "references.md"),
        ("🎤 Demo script", "demo_script.md"),
        ("✅ Project status", "project_status.md"),
    ]
    for title, filename in doc_files:
        path = PROJECT_ROOT / "docs" / filename
        with st.expander(title):
            if path.exists():
                st.markdown(path.read_text(encoding="utf-8"))
            else:
                st.caption("Not found.")

# ------------------------------------------------------ Admin-only export
if st.session_state.admin_authenticated:
    st.markdown("---")
    st.subheader("Administrator — export experiment summary")
    meta_path = MODELS_DIR / "model_metadata.json"
    if test_results_path.exists() and meta_path.exists():
        with open(test_results_path) as f:
            test_results = json.load(f)
        with open(meta_path) as f:
            run_metadata = json.load(f)
        summary = {"model_metadata": run_metadata, "held_out_test_results": test_results}
        st.json(summary, expanded=False)
        st.download_button(
            "Download experiment summary (JSON)",
            data=json.dumps(summary, indent=2),
            file_name="basira_ai_experiment_summary.json",
            mime="application/json",
        )
        st.caption(
            "This is the real output of the last `python -m src.models.train` "
            "run — not a fabricated or placeholder report."
        )
    else:
        st.info("No experiment results found yet. Run `python -m src.models.train` first.")

st.markdown("---")
st.caption("Basira AI — academic research prototype. Not for clinical use.")
