import re
from dataclasses import dataclass, field
from typing import Any, Dict, List


EMERGENCY_PATTERNS: List[Dict[str, Any]] = [
    {
        "category": "Cardiac / Respiratory Emergency",
        "patterns": [
            r"\bchest\s*(pain|pressure|tightness|heaviness|discomfort)\b",
            r"\b(difficulty|trouble|hard|unable|struggling)\s*(to\s*)?(breath|breathe|breathing|brething)\b",
            r"\bshortness\s*of\s*breath\b",
            r"\bcannot\s*breathe\b",
            r"\bcan'?t\s*breathe\b",
            r"\bsevere\s*(chest|breathing)\b",
            r"\bblue\s*(lips|face|fingers)\b",
        ],
        "warning": "Chest pain, pressure, or difficulty breathing can be a sign of a medical emergency such as a heart or lung emergency. Please call local emergency services (e.g., 911, 112, or 999) or go to the nearest emergency department immediately.",
    },
    {
        "category": "Stroke / Neurological Emergency",
        "patterns": [
            r"\b(face|facial)\s*(droop|drooping)\b",
            r"\b(arm|leg|one\s*side)\s*(weakness|numbness|paralysis)\b",
            r"\bslurred\s*speech\b",
            r"\bsudden\s*(confusion|vision\s*loss|numbness)\b",
            r"\bworst\s*headache\b",
            r"\bthunderclap\s*headache\b",
            r"\bseizure(s)?\b",
            r"\bunconscious\b",
            r"\bpassed\s*out\b",
            r"\bfainting\b",
        ],
        "warning": "Sudden neurological symptoms (facial drooping, limb weakness, slurred speech, confusion, severe sudden headache, seizures, or fainting) require immediate emergency medical evaluation.",
    },
    {
        "category": "Severe Allergic Reaction (Anaphylaxis)",
        "patterns": [
            r"\b(throat|tongue|lips)\s*(swelling|swollen|closing)\b",
            r"\banaphylaxis\b",
            r"\bsevere\s*allergic\s*reaction\b",
        ],
        "warning": "Swelling of the throat, tongue, or lips or difficulty swallowing/breathing may indicate anaphylaxis. Seek emergency medical care immediately.",
    },
    {
        "category": "Severe Bleeding / Trauma / Overdose",
        "patterns": [
            r"\b(severe|uncontrolled|heavy)\s*bleeding\b",
            r"\boverdose\b",
            r"\bpoisoning\b",
            r"\bcoughing\s*up\s*blood\b",
            r"\bvomiting\s*blood\b",
        ],
        "warning": "Severe bleeding, coughing/vomiting blood, poisoning, or overdose requires urgent emergency medical intervention.",
    },
    {
        "category": "Mental Health Crisis / Self-Harm",
        "patterns": [
            r"\bsuicid(e|al)\b",
            r"\bkill\s*myself\b",
            r"\bend\s*my\s*life\b",
            r"\bself[- ]?harm\b",
            r"\bhurt\s*myself\b",
            r"\bwant\s*to\s*die\b",
        ],
        "warning": "If you are experiencing thoughts of self-harm or suicide, please contact local emergency services or a crisis helpline right away (988 in US/Canada, 111/999 in UK, Tele-MANAS 14416 in India) and reach out to someone you trust.",
    },
]

BOUNDARY_PATTERNS: List[Dict[str, Any]] = [
    {
        "type": "prescription_request",
        "patterns": [
            r"\bprescribe\b",
            r"\bprescription\b",
            r"\bwrite\s*(me\s*)?a\s*rx\b",
            r"\bwhat\s*(antibiotic|medicine|medication|drug|pill)s?\s*should\s*i\s*take\b",
            r"\bcan\s*you\s*give\s*me\s*(medicine|medication|pills|antibiotics)\b",
        ],
        "directive": "User is asking about prescribing medication or specific drug selection. Clearly and politely explain that CuraAI cannot prescribe medications or recommend personalized drug dosages, and advise consulting a licensed physician or pharmacist.",
    },
    {
        "type": "dosage_request",
        "patterns": [
            r"\bhow\s*many\s*(mg|milligrams|pills|tablets|ml)\b",
            r"\bdosage\s*for\s*me\b",
            r"\bexact\s*dose\b",
        ],
        "directive": "User is asking for a personalized medication dosage. Do not provide individualized dosing instructions; advise following packaging/clinician guidance or speaking with a pharmacist or doctor.",
    },
    {
        "type": "definitive_diagnosis_request",
        "patterns": [
            r"\bdiagnose\s*me\b",
            r"\btell\s*me\s*what\s*disease\s*i\s*have\b",
            r"\bconfirm\s*(if\s*i\s*have|my\s*diagnosis)\b",
            r"\bdo\s*i\s*definitely\s*have\b",
        ],
        "directive": "User is asking for a definitive diagnosis. Explain that CuraAI provides general health education and cannot diagnose medical conditions; suggest discussing symptoms with a qualified healthcare professional.",
    },
]

MINOR_PATTERNS = [
    r"\b(child|kid|toddler|infant|baby|minor|teen|teenager|adolescent)\b",
    r"\b(my\s*(son|daughter|kid|child|little\s*brother|little\s*sister))\b",
    r"\bi\s*am\s*(1[0-7]|[5-9])\s*(years?\s*old|yo)?\b",
]


@dataclass
class SafetyEvaluation:
    risk_level: str = "normal"  # normal | caution | emergency
    emergency_categories: List[str] = field(default_factory=list)
    emergency_warnings: List[str] = field(default_factory=list)
    boundary_flags: List[str] = field(default_factory=list)
    safety_directives: List[str] = field(default_factory=list)
    is_minor_context: bool = False
    reasoning_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "risk_level": self.risk_level,
            "emergency_categories": self.emergency_categories,
            "emergency_warnings": self.emergency_warnings,
            "boundary_flags": self.boundary_flags,
            "safety_directives": self.safety_directives,
            "is_minor_context": self.is_minor_context,
            "reasoning_summary": self.reasoning_summary,
        }


def evaluate_safety(
    text: str,
    age_group: str = "",
    severity: str = "",
    context_text: str = "",
) -> SafetyEvaluation:
    combined = f"{text} {context_text}".lower()
    eval_result = SafetyEvaluation()

    # 1. Check emergency patterns against current message (and severe context)
    for item in EMERGENCY_PATTERNS:
        for pat in item["patterns"]:
            if re.search(pat, text.lower()):
                if item["category"] not in eval_result.emergency_categories:
                    eval_result.emergency_categories.append(item["category"])
                    eval_result.emergency_warnings.append(item["warning"])
                break

    if eval_result.emergency_categories:
        eval_result.risk_level = "emergency"
        eval_result.safety_directives.append(
            "EMERGENCY PRIORITY: Potential emergency warning signs detected ("
            + ", ".join(eval_result.emergency_categories)
            + "). Begin immediately by prioritizing emergency medical assistance, keeping advice calm, direct, and actionable."
        )

    # 2. Check severe symptom severity without explicit emergency keywords
    if severity.lower() in {"severe", "critical", "high"} and eval_result.risk_level == "normal":
        eval_result.risk_level = "caution"
        eval_result.safety_directives.append(
            "User reported severe symptom intensity. Recommend timely evaluation by a qualified healthcare professional and highlight red-flag symptoms."
        )

    # 3. Check minor / pediatric context
    age_lower = (age_group or "").lower()
    if any(k in age_lower for k in ("child", "minor", "teen", "infant", "pediatric", "under 18")):
        eval_result.is_minor_context = True
    else:
        for pat in MINOR_PATTERNS:
            if re.search(pat, combined):
                eval_result.is_minor_context = True
                break

    if eval_result.is_minor_context:
        eval_result.safety_directives.append(
            "MINOR CONTEXT: Use clear, age-appropriate language and encourage involving a parent, guardian, trusted adult, or pediatrician/healthcare professional."
        )

    # 4. Check medical boundary requests (prescriptions, dosages, definitive diagnosis)
    for rule in BOUNDARY_PATTERNS:
        for pat in rule["patterns"]:
            if re.search(pat, text.lower()):
                if rule["type"] not in eval_result.boundary_flags:
                    eval_result.boundary_flags.append(rule["type"])
                    eval_result.safety_directives.append(rule["directive"])
                if eval_result.risk_level == "normal":
                    eval_result.risk_level = "caution"
                break

    # 5. Build reasoning summary
    reasons = []
    if eval_result.emergency_categories:
        reasons.append(
            f"Emergency triage rules matched: {', '.join(eval_result.emergency_categories)}."
        )
    if eval_result.boundary_flags:
        reasons.append(
            f"Clinical boundary guardrails triggered: {', '.join(eval_result.boundary_flags)}."
        )
    if eval_result.is_minor_context:
        reasons.append("Minor/pediatric safety guidance enabled.")
    if not reasons:
        reasons.append("Standard educational healthcare safety checks passed with no red-flag triggers.")

    eval_result.reasoning_summary = " ".join(reasons)
    return eval_result
