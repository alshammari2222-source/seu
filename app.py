import re
import math
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

PROJECT_NAME = "فحص النصوص"
CREDITS = "إعداد: أخوكم أحمد الشمري | الجامعة السعودية الإلكترونية"

# =========================
# أدوات مساعدة للنص العربي
# =========================
AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
WS_RE = re.compile(r"\s+")

AR_STOPWORDS = set("""
في على إلى عن من مع لدى حيث إذ إذا إن أن أو ثم قد لقد ما لا لم لن كان كانت يكون تكون تكونون هذا هذه ذلك تلك هنا هناك نحن أنا هو هي هم هن
كما أيضا كذلك لذلك لذا وبالتالي وبناء عليه بناءً عليه بناء على بناءً على
الذي التي الذين اللاتي اللواتي
بين ضمن أثناء بعد قبل فوق تحت حول دون
حتى سواء بينما عندما لأن ولكن بل ثم
""".split())

def normalize_text(text: str) -> str:
    text = text.strip()
    text = URL_RE.sub(" ", text)
    text = AR_DIACRITICS.sub("", text)
    text = text.replace("ـ", "")
    text = WS_RE.sub(" ", text)
    return text

def split_sentences(text: str):
    parts = re.split(r"[\.!\?\n\r\u061B\u061F]+", text)
    return [p.strip() for p in parts if p.strip()]

def tokenize_words(text: str):
    return re.findall(r"[\u0600-\u06FF]+|\d+", text)

def char_ngrams(text: str, n: int = 4):
    t = re.sub(r"\s+", " ", text.strip())
    if len(t) < n:
        return []
    return [t[i:i+n] for i in range(len(t)-n+1)]

def shannon_entropy(tokens):
    if not tokens:
        return 0.0
    from collections import Counter
    c = Counter(tokens)
    n = sum(c.values())
    ent = 0.0
    for _, v in c.items():
        p = v / n
        ent -= p * math.log2(p)
    return ent

def type_token_ratio(tokens):
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)

def repetition_score(sentences):
    """
    تكرار بدايات الجمل + تكرار ثلاثيات الكلمات.
    """
    if len(sentences) < 3:
        return 0.0

    starts = []
    for s in sentences:
        w = tokenize_words(s)
        starts.append(" ".join(w[:3]))

    from collections import Counter
    c = Counter(starts)
    repeated_starts = sum(v for v in c.values() if v >= 2)

    all_words = []
    for s in sentences:
        all_words.extend(tokenize_words(s))
    trigrams = [" ".join(all_words[i:i+3]) for i in range(max(0, len(all_words)-2))]
    c3 = Counter(trigrams)
    rep_tris = sum(v for v in c3.values() if v >= 3)

    rs = (repeated_starts / max(1, len(sentences))) * 0.55 + (rep_tris / max(1, len(trigrams))) * 0.45
    return float(min(1.0, rs))

def semantic_redundancy(sentences):
    """
    تشابه الجمل (Jaccard) كإشارة لإعادة نفس الفكرة بصيغ مختلفة.
    """
    if len(sentences) < 4:
        return 0.0
    sets = []
    for s in sentences:
        w = [x for x in tokenize_words(s) if x not in AR_STOPWORDS and len(x) > 2]
        sets.append(set(w))
    sims = []
    for i in range(len(sets)-1):
        a, b = sets[i], sets[i+1]
        if not a or not b:
            continue
        sims.append(len(a & b) / max(1, len(a | b)))
    if not sims:
        return 0.0
    # كلما زاد التشابه زادت الرتابة/التكرار الدلالي
    return float(np.clip(np.mean(sims) / 0.35, 0.0, 1.0))

def burstiness(sent_lengths):
    """
    انخفاض تذبذب طول الجمل = رتابة أعلى
    """
    if len(sent_lengths) < 2:
        return 0.0
    mean = np.mean(sent_lengths)
    std = np.std(sent_lengths)
    if mean <= 1e-6:
        return 0.0
    cv = std / mean
    return float(np.clip(1.0 - min(1.0, cv / 0.8), 0.0, 1.0))

def template_markers_ar(text):
    markers = [
        "في الختام", "ختامًا", "علاوة على ذلك", "من ناحية أخرى", "بشكل عام",
        "من المهم", "يجدر بالذكر", "لا شك", "وبالتالي", "لذلك", "عليه",
        "وبناء على ما سبق", "وبناءً على ما سبق", "وفي هذا السياق", "ومن ثم"
    ]
    count = sum(text.count(m) for m in markers)
    norm = count / max(1, len(text) / 600)
    return float(np.clip(norm / 6.0, 0.0, 1.0))

def stopword_ratio(tokens):
    if not tokens:
        return 0.0
    sw = sum(1 for t in tokens if t in AR_STOPWORDS)
    return sw / len(tokens)

def ngram_reuse(text):
    """
    تكرار 4-gram حروفي: نصوص مولدة أو منسوخة قد تُظهر أنماط تكرار أعلى
    """
    grams = char_ngrams(text, 4)
    if len(grams) < 50:
        return 0.0
    from collections import Counter
    c = Counter(grams)
    # نسبة الأكثر تكرارًا ضمن 4-grams
    top = max(c.values())
    return float(np.clip((top / len(grams)) / 0.06, 0.0, 1.0))

def compute_signals(text):
    norm = normalize_text(text)
    sents = split_sentences(norm)
    tokens = tokenize_words(norm)

    sent_lengths = [len(tokenize_words(s)) for s in sents]
    avg_sent_len = float(np.mean(sent_lengths)) if sent_lengths else 0.0

    ent = shannon_entropy(tokens)
    ttr = type_token_ratio(tokens)
    rep = repetition_score(sents)
    sem_rep = semantic_redundancy(sents)
    low_burst = burstiness(sent_lengths)
    templ = template_markers_ar(norm)
    swr = stopword_ratio(tokens)
    ngramrep = ngram_reuse(norm)

    punct = len(re.findall(r"[،؛:\-\(\)\[\]\{\}]", text))
    punct_density = float(np.clip(punct / max(1, len(text)) * 90, 0.0, 1.0))

    return {
        "num_chars": len(text),
        "num_words": len(tokens),
        "num_sentences": len(sents),
        "avg_sentence_len": avg_sent_len,
        "entropy": ent,
        "ttr": ttr,
        "repetition": rep,
        "semantic_redundancy": sem_rep,
        "low_burstiness": low_burst,
        "template_markers": templ,
        "stopword_ratio": swr,
        "ngram_reuse": ngramrep,
        "punct_density": punct_density,
    }

def score_with_sensitivity(signals, sensitivity: str):
    """
    الحساسية تؤثر على الأوزان والعتبات:
    - عالي: يميل لعدم تفويت النصوص المولدة (يرفع احتمالات AI)
    - متوازن: وسط
    - منخفض: متساهل
    """
    ent_norm = float(np.clip(1.0 - (signals["entropy"] / 9.0), 0.0, 1.0))
    ttr_norm = float(np.clip(1.0 - (signals["ttr"] / 0.55), 0.0, 1.0))

    rep = signals["repetition"]
    sem = signals["semantic_redundancy"]
    burst = signals["low_burstiness"]
    templ = signals["template_markers"]
    swr = signals["stopword_ratio"]
    ngramrep = signals["ngram_reuse"]
    punct = signals["punct_density"]

    # بعض النصوص "المنسقة" جدًا قد تكون آلية
    sw_norm = float(np.clip(abs(swr - 0.22) / 0.22, 0.0, 1.0))  # ابتعاد عن نطاق شائع
    # متوسط طول الجملة: "منتصف مثالي" قد يبدو قالبياً
    asl = signals["avg_sentence_len"]
    asl_norm = 0.0
    if asl > 0:
        asl_norm = float(np.clip(1.0 - (abs(asl - 14.0) / 14.0), 0.0, 1.0)) * 0.35

    if sensitivity == "عالي":
        w = dict(ent=0.20, ttr=0.16, rep=0.18, sem=0.14, burst=0.14, templ=0.10, ngram=0.05, sw=0.02, punct=0.01, asl=0.00)
        bias = 0.05
    elif sensitivity == "منخفض":
        w = dict(ent=0.22, ttr=0.18, rep=0.18, sem=0.10, burst=0.16, templ=0.10, ngram=0.03, sw=0.02, punct=0.01, asl=0.00)
        bias = -0.03
    else:  # متوازن
        w = dict(ent=0.21, ttr=0.17, rep=0.18, sem=0.12, burst=0.15, templ=0.10, ngram=0.04, sw=0.02, punct=0.01, asl=0.00)
        bias = 0.00

    score = (
        w["ent"]*ent_norm +
        w["ttr"]*ttr_norm +
        w["rep"]*rep +
        w["sem"]*sem +
        w["burst"]*burst +
        w["templ"]*templ +
        w["ngram"]*ngramrep +
        w["sw"]*sw_norm +
        w["punct"]*punct +
        w["asl"]*asl_norm
    ) + bias

    return float(np.clip(score, 0.0, 1.0))

def band(score01):
    if score01 < 0.33:
        return "منخفض"
    if score01 < 0.66:
        return "متوسط"
    return "مرتفع"

def reliability_note(signals):
    # استقرار أقل مع النصوص القصيرة أو قليلة الجمل
    if signals["num_chars"] < 250 or signals["num_sentences"] < 3:
        return "الثقة منخفضة لأن النص قصير/قليل الجمل. زِد طول النص للحصول على مؤشرات أكثر استقرارًا."
    if signals["num_chars"] < 600:
        return "الثقة متوسطة لأن النص متوسط الطول. النتائج إرشادية وقد تتأثر بنوع الموضوع والأسلوب."
    return "الثقة أفضل نسبيًا بسبب طول النص، لكن تبقى النتائج إرشادية وليست حكمًا قطعيًا."

def editorial_suggestions(signals):
    tips = []
    if signals["repetition"] > 0.30:
        tips.append("يوجد تكرار ملحوظ في بدايات الجمل أو العبارات. نوّع افتتاح الجمل واحذف العبارات المتشابهة.")
    if signals["semantic_redundancy"] > 0.45:
        tips.append("هناك تشابه دلالي بين الجمل المتجاورة (إعادة نفس الفكرة). اختصر وادمج الجمل المتقاربة.")
    if signals["low_burstiness"] > 0.6:
        tips.append("طول الجمل متقارب جدًا (رتابة). امزج بين جمل قصيرة وأخرى أطول لتصبح القراءة أكثر طبيعية.")
    if signals["template_markers"] > 0.5:
        tips.append("توجد عبارات قالبية شائعة بكثرة. استخدم الروابط المنطقية عند الحاجة فقط وبدّل الصياغة لتكون أدق.")
    if signals["ttr"] < 0.38:
        tips.append("تنوع المفردات منخفض نسبيًا. أعد صياغة بعض الجمل بمفردات أدق أو مرادفات مناسبة دون تكلف.")
    if signals["avg_sentence_len"] > 24:
        tips.append("الجمل طويلة. قسّم بعض الجمل إلى جملتين مع الحفاظ على المعنى لتقليل الإجهاد القرائي.")
    if signals["avg_sentence_len"] < 9 and signals["num_sentences"] > 6:
        tips.append("الجمل قصيرة جدًا وقد تبدو متقطعة. اربط الأفكار بجملة انتقالية خفيفة عند الحاجة.")
    if signals["ngram_reuse"] > 0.55:
        tips.append("توجد أنماط تكرار حروفية/صياغية. راجع المواضع التي تتكرر فيها صيغ متشابهة واستبدلها بصياغة أدق.")
    if not tips:
        tips.append("المؤشرات متوازنة. ركّز على وضوح الفكرة وإضافة أمثلة محددة عند الحاجة.")
    return tips

def build_report(signals, score01, sensitivity):
    lines = []
    lines.append(f"{PROJECT_NAME}")
    lines.append(CREDITS)
    lines.append("")
    lines.append("النتيجة (إرشادية)")
    lines.append(f"- الحساسية: {sensitivity}")
    lines.append(f"- مؤشر AI-likeness: {score01*100:.0f}%")
    lines.append(f"- المستوى: {band(score01)}")
    lines.append(f"- ملاحظة الثقة: {reliability_note(signals)}")
    lines.append("")
    lines.append("ملخص سريع")
    lines.append(f"- عدد الكلمات: {signals['num_words']}")
    lines.append(f"- عدد الجمل: {signals['num_sentences']}")
    lines.append(f"- متوسط طول الجملة: {signals['avg_sentence_len']:.1f}")
    lines.append(f"- تنوع المفردات (TTR): {signals['ttr']:.2f}")
    lines.append("")
    lines.append("تفاصيل المؤشرات")
    lines.append(f"- Entropy (تقريبًا): {signals['entropy']:.2f}")
    lines.append(f"- التكرار: {signals['repetition']:.2f}")
    lines.append(f"- التكرار الدلالي: {signals['semantic_redundancy']:.2f}")
    lines.append(f"- الرتابة (انخفاض التذبذب): {signals['low_burstiness']:.2f}")
    lines.append(f"- عبارات قالبية: {signals['template_markers']:.2f}")
    lines.append(f"- كثافة الفواصل: {signals['punct_density']:.2f}")
    lines.append(f"- تكرار 4-gram حروفي: {signals['ngram_reuse']:.2f}")
    lines.append("")
    lines.append("ملاحظات تحريرية")
    for t in editorial_suggestions(signals):
        lines.append(f"- {t}")
    lines.append("")
    lines.append("تنبيه: لا توجد أداة يمكنها الجزم 100% بمصدر النص. هذه نتائج إرشادية لتحسين جودة الكتابة والوضوح.")
    return "\n".join(lines)

# =========================
# تحسين/أنسنة النص (تحريرية)
# =========================
REPL_LIGHT = {
    "بشكل عام": "عادةً",
    "من ناحية أخرى": "في المقابل",
    "علاوة على ذلك": "إضافةً إلى ذلك",
    "يجدر بالذكر": "ومن المفيد الإشارة",
    "لا شك": "من الواضح",
    "وبالتالي": "لذلك",
    "ومن ثم": "وبذلك",
    "في الختام": "ختامًا",
}
REPL_MEDIUM = {
    **REPL_LIGHT,
    "من المهم": "الأهم",
    "وفي هذا السياق": "ضمن هذا الإطار",
    "وبناء على ما سبق": "وبناءً على ذلك",
    "وبناءً على ما سبق": "وبناءً على ذلك",
    "عليه": "وبناءً عليه",
}

def tidy_punctuation(text: str) -> str:
    text = re.sub(r"\s*،\s*", "، ", text)
    text = re.sub(r"\s*؛\s*", "؛ ", text)
    text = re.sub(r"\s*:\s*", ": ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def replace_phrases(text: str, level: str) -> str:
    repl = REPL_LIGHT if level == "خفيف" else REPL_MEDIUM
    out = text
    for a, b in repl.items():
        out = out.replace(a, b)
    return out

def split_long_sentences(text: str, target_max_words: int) -> str:
    sents = split_sentences(text)
    new_sents = []
    for s in sents:
        words = tokenize_words(s)
        if len(words) <= target_max_words:
            new_sents.append(s.strip())
            continue

        parts = [p.strip() for p in re.split(r"،", s) if p.strip()]
        if len(parts) > 1:
            buf = ""
            for p in parts:
                if not buf:
                    buf = p
                else:
                    candidate = buf + "، " + p
                    if len(tokenize_words(candidate)) > target_max_words:
                        new_sents.append(buf.strip())
                        buf = p
                    else:
                        buf = candidate
            if buf:
                new_sents.append(buf.strip())
        else:
            new_sents.append(s.strip())

    out = " . ".join([x for x in new_sents if x])
    out = out.replace(" .", ".")
    return out

def humanize(text: str, level: str) -> tuple[str, list[str], list[str]]:
    changes = []
    tips = []
    t = text.strip()

    t2 = tidy_punctuation(t)
    if t2 != t:
        changes.append("تنسيق المسافات وعلامات الترقيم.")
    t = t2

    t2 = replace_phrases(t, level)
    if t2 != t:
        changes.append("تنويع بعض العبارات الشائعة بروابط لغوية أقرب للطبيعي.")
    t = t2

    maxw = 26 if level == "خفيف" else 20 if level == "متوسط" else 16
    t2 = split_long_sentences(t, target_max_words=maxw)
    if t2 != t:
        changes.append("تقسيم بعض الجمل الطويلة لتحسين الوضوح وسلاسة القراءة.")
    t = t2

    t2 = re.sub(r"\n{3,}", "\n\n", t)
    t2 = re.sub(r"[ ]{2,}", " ", t2)
    if t2 != t:
        changes.append("تنظيف فراغات زائدة.")
    t = t2.strip()

    # نصائح عامة لتحسين "الإنسانية" بمعنى الجودة والوضوح
    tips.append("أضف مثالًا محددًا أو رقمًا واحدًا عند الحديث عن فكرة عامة لزيادة المصداقية.")
    tips.append("استخدم جملة واحدة بصيغة شخصية (مثل: أرى/أعتقد/أقترح) إذا كان السياق يسمح.")
    tips.append("قلّل العبارات العامة جدًا واستبدلها بتفصيل: (ما المقصود؟ كيف؟ لماذا؟).")
    tips.append("إن كانت الفقرة طويلة، قسّمها إلى فقرتين: فكرة واحدة في كل فقرة.")

    if not changes:
        changes.append("لم تُكتشف مشكلات شكلية واضحة. النص جيد ويمكن الاكتفاء بمراجعة لغوية بسيطة.")

    return t, changes, tips

# =========================
# زر نسخ (Clipboard)
# =========================
def copy_button(text: str, label: str, key: str):
    safe = text.replace("\\", "\\\\").replace("`", "\\`")
    button_id = f"btn_{key}"
    area_id = f"ta_{key}"
    components.html(
        f"""
        <div style="display:flex; gap:10px; align-items:center; margin: 6px 0 12px 0;">
            <textarea id="{area_id}" style="position:absolute; left:-9999px; top:-9999px;">{safe}</textarea>
            <button id="{button_id}" style="
                padding:8px 12px; border-radius:10px; border:1px solid #ddd; background:#fff; cursor:pointer;
            ">{label}</button>
            <span id="{button_id}_msg" style="font-size:13px; color:#555;"></span>
        </div>
        <script>
            const btn = document.getElementById("{button_id}");
            const ta = document.getElementById("{area_id}");
            const msg = document.getElementById("{button_id}_msg");
            btn.addEventListener("click", async () => {{
                try {{
                    await navigator.clipboard.writeText(ta.value);
                    msg.textContent = "تم النسخ ✅";
                    setTimeout(() => msg.textContent = "", 2000);
                }} catch(e) {{
                    msg.textContent = "تعذر النسخ (قد يتطلب إذن المتصفح).";
                    setTimeout(() => msg.textContent = "", 2500);
                }}
            }});
        </script>
        """,
        height=60
    )

# =========================
# واجهة التطبيق
# =========================
st.set_page_config(page_title=PROJECT_NAME, page_icon="🧪", layout="wide")

st.title(f"🧪 {PROJECT_NAME}")
st.caption(CREDITS)

with st.expander("لماذا قد يخطئ الفحص؟", expanded=False):
    st.write(
        "الكتابة المولدة قد تبدو بشرية جدًا خصوصًا إذا كانت: موضوعية، متوازنة، قليلة العبارات القالبية، أو تم تحريرها يدويًا. "
        "لذلك أضفنا خيار **الحساسية** وتقرير **ملاحظة الثقة**."
    )

tab1, tab2 = st.tabs(["🔍 فحص النص", "✨ تحسين/أنسنة النص"])

# ---- تبويب 1: فحص ----
with tab1:
    sensitivity = st.selectbox("حساسية الفحص", ["متوازن", "عالي", "منخفض"], index=0, help="اختر (عالي) إذا لاحظت أن الأداة تُصنّف نصوصًا مولدة على أنها بشرية.")

    text = st.text_area("الصق النص هنا للفحص", height=240, placeholder="اكتب أو الصق النص المراد فحصه...")

    c1, c2 = st.columns([1, 1])
    analyze = c1.button("فحص متقدم", use_container_width=True)
    clear = c2.button("مسح", use_container_width=True)

    if clear:
        st.session_state.pop("report", None)
        st.session_state.pop("score", None)
        st.experimental_rerun()

    if analyze:
        if len(text.strip()) < 120:
            st.warning("يفضل إدخال نص أطول (على الأقل 120 حرف) للحصول على مؤشرات أكثر استقرارًا.")
        signals = compute_signals(text)
        score01 = score_with_sensitivity(signals, sensitivity=sensitivity)
        st.session_state["report"] = build_report(signals, score01, sensitivity)
        st.session_state["score"] = score01

    if "report" in st.session_state:
        st.subheader("التقرير")
        st.code(st.session_state["report"], language="text")
        copy_button(st.session_state["report"], "📋 نسخ التقرير", key="report")

# ---- تبويب 2: تحسين/أنسنة ----
with tab2:
    st.write("أدخل النص ثم اختر مستوى التحسين (تحرير أسلوبي لزيادة الوضوح وسلاسة القراءة).")

    level = st.radio("مستوى التحسين", ["خفيف", "متوسط", "قوي"], horizontal=True)
    original = st.text_area("النص المراد تحسينه", height=240, placeholder="الصق النص هنا...")

    c3, c4 = st.columns([1, 1])
    do_fix = c3.button("تحسين النص", use_container_width=True)
    clear2 = c4.button("مسح", use_container_width=True)

    if clear2:
        st.session_state.pop("improved", None)
        st.session_state.pop("changes", None)
        st.session_state.pop("htips", None)
        st.experimental_rerun()

    if do_fix:
        if len(original.strip()) < 40:
            st.warning("أدخل نصًا أطول قليلًا للحصول على تحسين ملحوظ.")
        improved, changes, htips = humanize(original, level=level)
        st.session_state["improved"] = improved
        st.session_state["changes"] = changes
        st.session_state["htips"] = htips

    if "improved" in st.session_state:
        st.subheader("النص المحسن (للاستخدام بالنسخ)")
        st.text_area("انسخ النص المحسن من هنا", value=st.session_state["improved"], height=240)
        copy_button(st.session_state["improved"], "📋 نسخ النص المحسن", key="improved")

        st.subheader("ما الذي تغيّر؟")
        for ch in st.session_state.get("changes", []):
            st.write("• " + ch)

        st.subheader("نصائح تحسين إضافية")
        for t in st.session_state.get("htips", []):
            st.write("• " + t)
