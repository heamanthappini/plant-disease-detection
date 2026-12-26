"""Curated multilingual agricultural Q&A assistant (no paid external LLM API required)."""

from __future__ import annotations

import re
from typing import Dict, List

from sqlalchemy.orm import Session

from backend.app.models.db_models import DiseaseInfo

GENERAL_FAQS: Dict[str, Dict[str, str]] = {
    "low_confidence": {
        "keywords": "low confidence uncertain why unclear confidence score threshold",
        "en": (
            "Prediction confidence can be low when: (1) the image is blurry, too dark, or overexposed, "
            "(2) the background dominates the frame or no plant leaf is visible, (3) multiple overlapping "
            "diseases appear on one leaf, or (4) the image comes from real-world field lighting that differs "
            "from the laboratory PlantVillage dataset. Retake a sharp, centered photo of a single leaf in "
            "soft daylight — or consult a local agricultural expert."
        ),
        "te": (
            "చిత్రం మసకగా, చీకటిగా ఉన్నా, ఆకు స్పష్టంగా కనిపించకపోయినా లేదా ఒకే ఆకుపై అనేక తెగుళ్లు ఉన్నా "
            "అంచనా నమ్మకం (Confidence) తక్కువగా ఉండవచ్చు. సహజ పగటి వెలుతురులో ఒకే ఆకు యొక్క స్పష్టమైన ఫోటో తీయండి "
            "లేదా వ్యవసాయ నిపుణుడిని సంప్రదించండి."
        ),
        "hi": (
            "जब फ़ोटो धुंधली हो, कम रोशनी हो, पत्ती साफ़ न दिख रही हो, या एक ही पत्ती पर कई रोग हों, "
            "तो मॉडल का विश्वास स्तर (Confidence) कम हो सकता है। सामान्य दिन के उजाले में एक पत्ती की "
            "साफ़ तस्वीर लें या कृषि विशेषज्ञ से सलाह लें।"
        ),
    },
    "gradcam": {
        "keywords": "gradcam grad-cam heatmap explain explanation red area highlighted",
        "en": (
            "Grad-CAM highlights the spatial regions in the leaf image that most strongly influenced "
            "MobileNetV2's classification score. Warm colors (red/yellow) indicate stronger positive influence. "
            "It is an interpretability aid — NOT a validated pixel-level segmentation of infected tissue."
        ),
        "te": (
            "Grad-CAM ఆకు చిత్రంలో మోడల్ అంచనాను ఎక్కువగా ప్రభావితం చేసిన భాగాలను చూపుతుంది. ఎరుపు/పసుపు ప్రాంతాలు "
            "ఎక్కువ ప్రభావాన్ని సూచిస్తాయి. ఇది వివరణాత్మక సహాయకం మాత్రమే, ఖచ్చితమైన వ్యాధి కొలత కాదు."
        ),
        "hi": (
            "Grad-CAM पत्ती के उन हिस्सों को दिखाता है जिन्होंने MobileNetV2 के निर्णय को सबसे अधिक प्रभावित किया। "
            "गर्म रंग (लाल/पीला) अधिक प्रभाव दर्शाते हैं। यह केवल व्याख्यात्मक सहायता है, प्रमाणित संक्रमण मापन नहीं।"
        ),
    },
    "federated": {
        "keywords": "federated learning fedavg privacy clients simulation rounds",
        "en": (
            "FloraGuard AI includes an optional local multi-client Federated Learning simulation using "
            "weighted Federated Averaging (FedAvg) across 4 simulated agricultural clients and 10 rounds. "
            "Raw images remain inside each client partition, though weight updates alone do not guarantee "
            "complete privacy without secure aggregation and formally accounted differential privacy."
        ),
        "te": (
            "FloraGuard AI ఐచ్ఛికంగా 4 అనుకరణ క్లయింట్లతో Weighted FedAvg ఫెడరేటెడ్ లెర్నింగ్‌ను అందిస్తుంది. "
            "ఇందులో రా చిత్రాలు స్థానికంగానే ఉంటాయి, కానీ పూర్తి గోప్యతకు సెక్యూర్ అగ్రిగేషన్ అవసరం."
        ),
        "hi": (
            "FloraGuard AI वैकल्पिक रूप से 4 सिमुलेटेड क्लाइंट्स के साथ Weighted FedAvg फेडरेटेड लर्निंग प्रदान करता है। "
            "यहाँ कच्ची छवियाँ लोकल रहती हैं, परंतु पूर्ण गोपनीयता के लिए सिक्योर एग्रीगेशन आवश्यक है।"
        ),
    },
}


def answer_question(db: Session, query: str, language: str = "en") -> Dict[str, object]:
    """Answer agricultural questions strictly from curated DiseaseInfo and verified FAQs."""
    lang = language if language in ("en", "te", "hi") else "en"
    q_norm = re.sub(r"[^a-z0-9\s]", " ", query.lower()).strip()
    tokens = {t for t in q_norm.split() if len(t) >= 2}

    # Check curated general FAQs first
    for faq_key, faq in GENERAL_FAQS.items():
        kw = set(faq["keywords"].split())
        if len(tokens & kw) >= 2 or faq_key.replace("_", " ") in q_norm:
            return {
                "answer": faq[lang],
                "source_type": "faq",
                "matched_diseases": [],
                "references": [],
                "disclaimer": (
                    "Educational guidance grounded in curated FloraGuard AI documentation. "
                    "Never substitute for licensed local agronomic diagnosis."
                ),
            }

    # Match against DiseaseInfo table
    diseases: List[DiseaseInfo] = db.query(DiseaseInfo).all()
    scored = []
    for d in diseases:
        haystack = f"{d.crop_name} {d.disease_name} {d.pathogen_name or ''}".lower()
        hay_tokens = set(re.findall(r"[a-z0-9]+", haystack))
        overlap = len(tokens & hay_tokens)
        # Boost exact crop + disease phrase match
        if d.disease_name.lower() in q_norm and len(d.disease_name) > 4:
            overlap += 5
        if d.crop_name.lower().split()[0] in tokens:
            overlap += 2
        if "healthy" in d.disease_name.lower() and "healthy" not in tokens:
            overlap -= 2
        if overlap > 0:
            scored.append((overlap, d))

    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        fallback = {
            "en": (
                "I couldn't find an exact match in the curated FloraGuard AI knowledge base. "
                "Try asking about a specific supported crop/disease (e.g., 'tomato early blight', "
                "'potato late blight', 'apple scab', 'how to prevent corn common rust', or "
                "'why is my prediction confidence low?')."
            ),
            "te": (
                "ఈ ప్రశ్నకు ఖచ్చితమైన సమాచారం దొరకలేదు. దయచేసి 'tomato early blight', "
                "'potato late blight', 'apple scab' లేదా 'low confidence' గురించి అడగండి."
            ),
            "hi": (
                "क्यूरेटेड ज्ञानकोश में सटीक उत्तर नहीं मिला। कृपया 'tomato early blight', "
                "'potato late blight', 'apple scab' या 'low confidence' के बारे में पूछें।"
            ),
        }
        return {
            "answer": fallback[lang],
            "source_type": "fallback",
            "matched_diseases": [],
            "references": [],
            "disclaimer": "Answers are restricted to the verified local disease encyclopedia.",
        }

    top = scored[0][1]
    want_prevent = any(w in tokens for w in ("prevent", "prevention", "stop", "avoid", "control", "manage", "treatment"))
    want_symptoms = any(w in tokens for w in ("symptom", "symptoms", "sign", "signs", "look", "looks"))
    want_causes = any(w in tokens for w in ("cause", "causes", "why", "pathogen", "spread"))

    tr = (top.translations or {}).get(lang, {})
    title_crop = tr.get("crop", top.crop_name)
    title_dis = tr.get("disease", top.disease_name)
    base_desc = tr.get("description", top.description)

    lines = [f"**{title_crop} — {title_dis}**"]
    if top.pathogen_name:
        lines.append(f"Pathogen: *{top.pathogen_name}* ({top.pathogen_type})")
    lines.append(base_desc)

    if want_symptoms or (not want_prevent and not want_causes):
        if top.symptoms:
            lines.append("\n**Common Symptoms:**\n" + "\n".join(f"- {s}" for s in top.symptoms))
    if want_causes:
        if top.causes:
            lines.append("\n**Likely Causes:**\n" + "\n".join(f"- {c}" for c in top.causes))
    if want_prevent or (not want_symptoms and not want_causes):
        if top.prevention:
            lines.append("\n**Prevention Methods:**\n" + "\n".join(f"- {p}" for p in top.prevention))
        if top.management:
            lines.append("\n**General Management:**\n" + "\n".join(f"- {m}" for m in top.management))

    return {
        "answer": "\n".join(lines),
        "source_type": "knowledge_base",
        "matched_diseases": [
            {"id": d.id, "crop": d.crop_name, "disease": d.disease_name, "class_label": d.class_label}
            for _, d in scored[:3]
        ],
        "references": top.references or [],
        "disclaimer": (
            "Grounded in curated university extension references. Does not provide pesticide dosages "
            "or guaranteed treatment outcomes; consult a local agricultural officer for field decisions."
        ),
    }
