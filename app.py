"""
VisionAI Pro — Hackathon-grade image intelligence powered by GPT-4o Vision.
Single-file Streamlit app with summary, tags, sentiment, confidence,
reasoning, object localization (bounding boxes), and use-case suggestions.
"""

import streamlit as st
from openai import OpenAI
import base64
from PIL import Image, ImageDraw, ImageFont
import io
import json
import os
import plotly.graph_objects as go
from datetime import datetime

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="VisionAI Pro",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== CUSTOM CSS ====================
st.markdown(
    """
<style>
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }
    #MainMenu, footer {visibility: hidden;}

    .hero-title {
        font-size: 3.5rem;
        font-weight: 900;
        background: linear-gradient(90deg, #ff6ec4, #7873f5, #00d4ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin: 0;
        letter-spacing: -2px;
    }
    .hero-subtitle {
        text-align: center;
        color: #a0a0c0;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .glass-card {
        background: rgba(255,255,255,0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 20px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    .tag {
        display: inline-block;
        padding: 0.4rem 0.9rem;
        margin: 0.25rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        color: white;
    }
    .tag-0 {background: linear-gradient(135deg,#667eea,#764ba2);}
    .tag-1 {background: linear-gradient(135deg,#f093fb,#f5576c);}
    .tag-2 {background: linear-gradient(135deg,#4facfe,#00f2fe);}
    .tag-3 {background: linear-gradient(135deg,#43e97b,#38f9d7);}
    .tag-4 {background: linear-gradient(135deg,#fa709a,#fee140);}

    .alert-high {
        background: linear-gradient(135deg, rgba(67,233,123,0.15), rgba(56,249,215,0.15));
        border-left: 4px solid #43e97b;
        padding: 1rem; border-radius: 8px;
        color: #43e97b; font-weight: 600;
    }
    .alert-low {
        background: linear-gradient(135deg, rgba(250,112,154,0.15), rgba(254,225,64,0.15));
        border-left: 4px solid #fa709a;
        padding: 1rem; border-radius: 8px;
        color: #fa709a; font-weight: 600;
    }
    .alert-mid {
        background: linear-gradient(135deg, rgba(79,172,254,0.15), rgba(0,242,254,0.15));
        border-left: 4px solid #4facfe;
        padding: 1rem; border-radius: 8px;
        color: #4facfe; font-weight: 600;
    }
    .usecase-card {
        background: rgba(120,115,245,0.1);
        border: 1px solid rgba(120,115,245,0.3);
        border-radius: 12px;
        padding: 1rem;
        height: 100%;
    }
    .usecase-title {color:#7873f5; font-weight:700; font-size:1rem; margin:0.3rem 0;}
    .usecase-desc {color:#d0d0e0; font-size:0.9rem;}

    [data-testid="stSidebar"] {background: rgba(15,12,41,0.95);}
    .stButton > button {
        background: linear-gradient(90deg,#7873f5,#ff6ec4);
        color:white; border:none; border-radius:12px;
        padding:0.75rem 2rem; font-weight:700;
        transition: transform 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(120,115,245,0.4);
    }
</style>
""",
    unsafe_allow_html=True,
)

# ==================== GPT-4o PROMPT ====================
ANALYSIS_PROMPT = """You are VisionAI Pro, an expert computer-vision analyst. Analyze the provided image with meticulous detail.

Return ONLY valid JSON with this EXACT structure:
{
  "summary": "2-3 sentence description",
  "tags": ["tag1","tag2","tag3","tag4","tag5"],
  "sentiment": "positive" | "neutral" | "negative",
  "sentiment_score": <float -1.0 to 1.0>,
  "sentiment_reasoning": "brief why",
  "confidence": <float 0.0 to 1.0 — your overall certainty>,
  "reasoning": "Detailed explanation of WHY you reached this analysis. Cite specific visual cues: colors, composition, lighting, objects, context.",
  "detected_objects": [
    {"label":"object name","bbox":[x1,y1,x2,y2],"confidence":<0-1>,"description":"brief note"}
  ],
  "use_cases": [
    {"title":"Use-case name","description":"1 sentence","industry":"Industry"}
  ],
  "dominant_colors": ["#hex1","#hex2","#hex3"],
  "scene_type": "indoor" | "outdoor" | "abstract" | "mixed"
}

Rules:
- bbox values MUST be NORMALIZED to [0,1] relative to image size (x1<x2, y1<y2)
- Detect 3-8 key objects
- Exactly 5 tags (short, lowercase, descriptive)
- Exactly 3 use-cases across different industries (e.g. Surveillance, Marketing, Healthcare, Retail, Accessibility)
- Base confidence on image clarity, ambiguity, certainty
- Return ONLY the JSON — no markdown fences, no preamble"""


# ==================== HELPERS ====================
def encode_image(image: Image.Image) -> str:
    buf = io.BytesIO()
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def analyze_image(client: OpenAI, image: Image.Image, model: str = "gpt-4o") -> dict:
    b64 = encode_image(image)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": ANALYSIS_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ],
        response_format={"type": "json_object"},
        max_tokens=2000,
        temperature=0.3,
    )
    return json.loads(resp.choices[0].message.content)


def _load_font(size: int):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:\\Windows\\Fonts\\arialbd.ttf",
    ]:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_bounding_boxes(image: Image.Image, objects: list) -> Image.Image:
    img = image.copy()
    if img.mode != "RGB":
        img = img.convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    colors = [
        (255, 110, 196), (120, 115, 245), (0, 212, 255),
        (67, 233, 123), (250, 112, 154), (255, 193, 7),
        (156, 39, 176), (76, 175, 80),
    ]
    font = _load_font(max(14, int(w / 50)))

    for i, obj in enumerate(objects):
        bbox = obj.get("bbox", [0, 0, 0, 0])
        if len(bbox) != 4:
            continue
        x1 = int(max(0, min(1, bbox[0])) * w)
        y1 = int(max(0, min(1, bbox[1])) * h)
        x2 = int(max(0, min(1, bbox[2])) * w)
        y2 = int(max(0, min(1, bbox[3])) * h)
        if x2 <= x1 or y2 <= y1:
            continue

        color = colors[i % len(colors)]
        for t in range(4):
            draw.rectangle([x1 - t, y1 - t, x2 + t, y2 + t], outline=color)

        text = f"{obj.get('label','object')} {obj.get('confidence',0):.0%}"
        try:
            tb = draw.textbbox((0, 0), text, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
        except Exception:
            tw, th = len(text) * 8, 14
        ly = max(0, y1 - th - 8)
        draw.rectangle([x1, ly, x1 + tw + 12, ly + th + 8], fill=color + (230,))
        draw.text((x1 + 6, ly + 2), text, fill=(255, 255, 255), font=font)
    return img


def confidence_gauge(conf: float) -> go.Figure:
    color = "#43e97b" if conf >= 0.8 else "#4facfe" if conf >= 0.6 else "#fa709a"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=conf * 100,
            number={"suffix": "%", "font": {"size": 48, "color": "white"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "white",
                         "tickfont": {"color": "white"}},
                "bar": {"color": color, "thickness": 0.35},
                "bgcolor": "rgba(255,255,255,0.05)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 60], "color": "rgba(250,112,154,0.2)"},
                    {"range": [60, 80], "color": "rgba(79,172,254,0.2)"},
                    {"range": [80, 100], "color": "rgba(67,233,123,0.2)"},
                ],
                "threshold": {
                    "line": {"color": "white", "width": 3},
                    "thickness": 0.8,
                    "value": conf * 100,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=280,
        margin=dict(l=20, r=20, t=20, b=20),
        font={"color": "white"},
    )
    return fig


def sentiment_display(sentiment: str):
    s = (sentiment or "neutral").lower()
    if s == "positive":
        return "😊", "#43e97b", "Positive"
    if s == "negative":
        return "😟", "#fa709a", "Negative"
    return "😐", "#4facfe", "Neutral"


# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown(
        """
    <div style='text-align:center; padding:1rem 0;'>
        <h1 style='font-size:2rem; margin:0;
                   background:linear-gradient(90deg,#ff6ec4,#7873f5);
                   -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
            🔮 VisionAI
        </h1>
        <p style='color:#a0a0c0; margin-top:0;'>Pro Image Intelligence</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("### ⚙️ Configuration")
    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        value=os.getenv("OPENAI_API_KEY", ""),
        help="Never stored. Get one at platform.openai.com",
    )
    model = st.selectbox(
        "Vision Model",
        ["gpt-4o", "gpt-4o-mini"],
        help="gpt-4o = highest accuracy; gpt-4o-mini = cheaper & faster",
    )

    st.markdown("---")
    st.markdown("### 📊 Session Stats")
    if "analysis_count" not in st.session_state:
        st.session_state.analysis_count = 0
    st.metric("Images Analyzed", st.session_state.analysis_count)

    st.markdown("---")
    st.markdown(
        """
### 🎯 Features
- 🔍 Deep image analysis
- 🏷️ Smart auto-tagging
- 💭 Sentiment detection
- 📦 Object localization
- 🧠 Reasoning explanations
- 💡 Use-case suggestions
- 📈 Confidence scoring
"""
    )
    st.caption("GPT-4o Vision • Streamlit • ❤️")


# ==================== HEADER ====================
st.markdown("<h1 class='hero-title'>VisionAI Pro</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='hero-subtitle'>Enterprise-grade image intelligence powered by GPT-4o Vision ⚡</p>",
    unsafe_allow_html=True,
)

# ==================== UPLOAD ====================
st.markdown("### 📤 Upload Image")
up_col1, up_col2 = st.columns([2, 1])
with up_col1:
    uploaded_file = st.file_uploader(
        "Drag and drop or click to browse",
        type=["png", "jpg", "jpeg", "webp", "gif"],
        label_visibility="collapsed",
    )
with up_col2:
    st.markdown(
        """
    <div style='padding:0.5rem; color:#a0a0c0; font-size:0.85rem;'>
        <strong>Supported:</strong> PNG · JPG · WEBP · GIF<br>
        <strong>Max:</strong> 20 MB recommended<br>
        <strong>Best:</strong> high-quality, well-lit images
    </div>
    """,
        unsafe_allow_html=True,
    )

# ==================== ANALYSIS ====================
if uploaded_file is not None:
    image = Image.open(uploaded_file)

    pv1, pv2 = st.columns([3, 2])
    with pv1:
        st.markdown("#### Preview")
        st.image(image, use_container_width=True)
    with pv2:
        st.markdown("#### Image Info")
        st.markdown(
            f"""
        <div class='glass-card'>
            <p><strong>📐 Dimensions:</strong> {image.size[0]} × {image.size[1]} px</p>
            <p><strong>🎨 Mode:</strong> {image.mode}</p>
            <p><strong>📦 Format:</strong> {image.format or 'Unknown'}</p>
            <p><strong>📄 Filename:</strong> {uploaded_file.name}</p>
        </div>
        """,
            unsafe_allow_html=True,
        )
        analyze_btn = st.button(
            "🚀 Analyze with GPT-4o Vision",
            use_container_width=True,
            type="primary",
        )

    if analyze_btn:
        if not api_key:
            st.error("⚠️ Please enter your OpenAI API key in the sidebar.")
        else:
            try:
                client = OpenAI(api_key=api_key)
                with st.spinner("🧠 GPT-4o Vision is analyzing your image…"):
                    result = analyze_image(client, image, model=model)
                st.session_state.analysis_count += 1
                st.session_state.last_result = result
                st.session_state.last_image = image
            except json.JSONDecodeError:
                st.error("❌ AI response wasn't valid JSON. Try again.")
            except Exception as e:
                st.error(f"❌ Analysis failed: {e}")


# ==================== RESULTS DASHBOARD ====================
if "last_result" in st.session_state and "last_image" in st.session_state:
    result = st.session_state.last_result
    image = st.session_state.last_image

    st.markdown("---")
    st.markdown("## 🎯 AI Analysis Dashboard")

    confidence = float(result.get("confidence", 0.0))
    if confidence >= 0.8:
        st.markdown(
            "<div class='alert-high'>✅ HIGH CONFIDENCE RESULT — AI is certain about this analysis</div>",
            unsafe_allow_html=True,
        )
    elif confidence < 0.6:
        st.markdown(
            "<div class='alert-low'>⚠️ AI IS UNSURE — Human review suggested for this result</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='alert-mid'>ℹ️ MODERATE CONFIDENCE — Results are reasonable but not definitive</div>",
            unsafe_allow_html=True,
        )
    st.markdown("")

    # ----- Row 1: Summary + Sentiment -----
    r1c1, r1c2 = st.columns([2, 1])
    with r1c1:
        st.markdown("### 📝 Summary")
        st.markdown(
            f"""
        <div class='glass-card'>
            <p style='font-size:1.05rem; line-height:1.7; color:#e0e0f0;'>
                {result.get('summary','No summary.')}
            </p>
        </div>
        """,
            unsafe_allow_html=True,
        )

        st.markdown("### 🏷️ Tags")
        tags = result.get("tags", [])
        tags_html = "".join(
            [f"<span class='tag tag-{i%5}'>#{t}</span>" for i, t in enumerate(tags)]
        )
        st.markdown(f"<div class='glass-card'>{tags_html}</div>", unsafe_allow_html=True)

    with r1c2:
        emoji, color, label = sentiment_display(result.get("sentiment"))
        st.markdown("### 💭 Sentiment")
        st.markdown(
            f"""
        <div class='glass-card' style='text-align:center;'>
            <div style='font-size:4rem;'>{emoji}</div>
            <div style='font-size:1.5rem; font-weight:700; color:{color};'>{label}</div>
            <div style='color:#a0a0c0; margin-top:0.5rem;'>Score: {result.get('sentiment_score',0):.2f}</div>
            <div style='color:#d0d0e0; margin-top:0.5rem; font-size:0.85rem;'>{result.get('sentiment_reasoning','')}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    # ----- Row 2: Confidence gauge + Meta -----
    st.markdown("### 📊 Confidence Indicator")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.plotly_chart(confidence_gauge(confidence), use_container_width=True)
    with c2:
        colors = result.get("dominant_colors", [])
        color_swatches = "".join(
            [
                f"<div style='width:40px;height:40px;background:{c};border-radius:8px;"
                f"border:2px solid rgba(255,255,255,0.2);' title='{c}'></div>"
                for c in colors[:5]
            ]
        )
        st.markdown(
            f"""
        <div class='glass-card'>
            <p style='color:#a0a0c0; margin:0; font-size:0.85rem;'>SCENE TYPE</p>
            <p style='font-size:1.3rem; font-weight:700; margin:0.2rem 0 1rem 0;'>
                {result.get('scene_type','unknown').title()}
            </p>
            <p style='color:#a0a0c0; margin:0; font-size:0.85rem;'>OBJECTS DETECTED</p>
            <p style='font-size:1.3rem; font-weight:700; margin:0.2rem 0 1rem 0;'>
                {len(result.get('detected_objects',[]))}
            </p>
            <p style='color:#a0a0c0; margin:0; font-size:0.85rem;'>DOMINANT COLORS</p>
            <div style='display:flex; gap:0.3rem; margin-top:0.4rem;'>{color_swatches}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    # ----- Row 3: Detected objects with boxes -----
    st.markdown("### 🎯 Detected Objects")
    o1, o2 = st.columns([3, 2])
    boxed = draw_bounding_boxes(image, result.get("detected_objects", []))
    with o1:
        st.image(boxed, caption="Detected objects highlighted", use_container_width=True)
    with o2:
        palette = ["#ff6ec4", "#7873f5", "#00d4ff", "#43e97b",
                   "#fa709a", "#ffc107", "#9c27b0", "#4caf50"]
        rows_html = ""
        for i, obj in enumerate(result.get("detected_objects", [])):
            c = palette[i % len(palette)]
            rows_html += f"""
            <div style='display:flex; align-items:center; padding:0.5rem 0;
                        border-bottom:1px solid rgba(255,255,255,0.08);'>
                <div style='width:16px;height:16px;background:{c};
                            border-radius:4px; margin-right:0.75rem;'></div>
                <div style='flex:1;'>
                    <div style='font-weight:700; color:white;'>{obj.get('label','object').title()}</div>
                    <div style='font-size:0.8rem; color:#a0a0c0;'>{obj.get('description','')}</div>
                </div>
                <div style='font-weight:600; color:{c};'>{obj.get('confidence',0):.0%}</div>
            </div>
            """
        st.markdown(f"<div class='glass-card'>{rows_html}</div>", unsafe_allow_html=True)

    # ----- Row 4: Reasoning -----
    st.markdown("### 🧠 Why This Result? (AI Reasoning)")
    st.markdown(
        f"""
    <div class='glass-card' style='border-left:4px solid #7873f5;'>
        <p style='font-size:1rem; line-height:1.7; color:#e0e0f0;'>
            {result.get('reasoning','No reasoning provided.')}
        </p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # ----- Row 5: Use cases -----
    st.markdown("### 💡 Suggested Use Cases")
    use_cases = result.get("use_cases", [])
    if use_cases:
        cols = st.columns(len(use_cases))
        for i, uc in enumerate(use_cases):
            with cols[i]:
                st.markdown(
                    f"""
                <div class='usecase-card'>
                    <div style='font-size:0.75rem; color:#7873f5; font-weight:700;
                                text-transform:uppercase; letter-spacing:1px;'>
                        {uc.get('industry','General')}
                    </div>
                    <div class='usecase-title'>{uc.get('title','Use case')}</div>
                    <div class='usecase-desc'>{uc.get('description','')}</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

    # ----- Export -----
    st.markdown("---")
    st.markdown("### 📥 Export Results")
    e1, e2 = st.columns(2)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with e1:
        st.download_button(
            "⬇️ Download JSON Report",
            json.dumps(result, indent=2),
            file_name=f"vision_analysis_{ts}.json",
            mime="application/json",
            use_container_width=True,
        )
    with e2:
        buf = io.BytesIO()
        boxed.save(buf, format="PNG")
        st.download_button(
            "🖼️ Download Annotated Image",
            buf.getvalue(),
            file_name=f"annotated_{ts}.png",
            mime="image/png",
            use_container_width=True,
        )

elif uploaded_file is None:
    # Empty state
    st.markdown(
        """
    <div class='glass-card' style='text-align:center; padding:3rem;'>
        <div style='font-size:4rem;'>🔮</div>
        <h3 style='color:white; margin-top:1rem;'>Ready to analyze your first image</h3>
        <p style='color:#a0a0c0;'>Upload an image above to see GPT-4o's advanced vision capabilities in action.</p>
        <div style='display:flex; justify-content:center; gap:0.75rem; margin-top:2rem; flex-wrap:wrap;'>
            <div style='padding:0.5rem 1rem; background:rgba(120,115,245,0.2); border-radius:20px;'>📝 Summaries</div>
            <div style='padding:0.5rem 1rem; background:rgba(255,110,196,0.2); border-radius:20px;'>🏷️ Auto-tagging</div>
            <div style='padding:0.5rem 1rem; background:rgba(0,212,255,0.2); border-radius:20px;'>📦 Object detection</div>
            <div style='padding:0.5rem 1rem; background:rgba(67,233,123,0.2); border-radius:20px;'>🧠 Reasoning</div>
            <div style='padding:0.5rem 1rem; background:rgba(250,112,154,0.2); border-radius:20px;'>💡 Use cases</div>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )
