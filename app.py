# GePeTto AI Lead Qualification
# Full Streamlit + LangChain + Ollama application

import json
from typing import Any, Dict, List

import streamlit as st

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_ollama import ChatOllama

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(page_title="GePeTto AI Lead Qualification", page_icon="🤖", layout="wide")
st.title("🤖 GePeTto AI Lead Qualification")
st.markdown("""
This prototype demonstrates how an open-source LLM pipeline can support the qualification of a lead submitted through a marketing form.

**Features:**
- Completely free and open-source
- Runs locally
- Your data stays on your computer
- Powered by Ollama and open-source models
- Uses AI for interpretation
- Uses deterministic Python rules for scoring

The solution combines form validation, parallel AI analysis, structured fact extraction from free text, evidence verification, transparent business rules, deterministic scoring, and AI-generated explanations and next actions.
""")

# ============================================================
# 2. LOAD CREDENTIALS AND INITIALIZE THE MODEL
# ============================================================

OLLAMA_MODELS = [
    "mistral", 
    "neural-chat", 
    "llama3.2", 
    "qwen2.5"]


OLLAMA_BASE_URL = "http://localhost:11434"

@st.cache_resource
def initialize_llm(model_name: str = "mistral") -> ChatOllama:
    try:
        return ChatOllama(model=model_name, base_url=OLLAMA_BASE_URL, temperature=0.1)  # Low temperature for accuracy and consistency
    except Exception as error:
        raise RuntimeError(
            f"Could not connect to Ollama at {OLLAMA_BASE_URL}. Ensure Ollama is installed and running. "
            f"Run 'ollama pull {model_name}' and then 'ollama serve'."
        ) from error

try:
    selected_model = st.sidebar.selectbox(
        "Select Ollama model", OLLAMA_MODELS, index=0,
        help="The selected model must first be downloaded using 'ollama pull <model-name>'.",
    )
    llm = initialize_llm(selected_model)
    st.sidebar.success(f"Selected model: {selected_model}")
except Exception as error:
    st.sidebar.error(f"Unable to connect to Ollama: {error}")
    st.warning("Ollama is not available. Install Ollama, run `ollama pull mistral`, then `ollama serve`, and refresh this page.")
    st.stop()

# ============================================================
# 3. CONSTANTS AND SCORING CONFIGURATION
# ============================================================


# Score totals: business 20 + contact 15 + demand 25 + timeframe 15 + completeness 10 + AI-extracted buying signals 15 = 100
HIGH_VALUE_BUSINESS_TYPES = {"Hotel", "Restaurant", "Catering", "Office", "Healthcare", "Education"}
RELEVANT_CONTACT_LEVELS = {
    "Owner or General Manager": 15,
    "Procurement or Purchasing": 15,
    "Food and Beverage Management": 15,
    "Operations Management": 12,
    "Facilities or Workplace Management": 12,
    "Marketing": 8,
    "Other": 5,
}
PURCHASE_TIMEFRAME_POINTS = {
    "Immediate": 15,
    "Within 3 months": 15,
    "Within 3 to 6 months": 10,
    "More than 6 months": 5,
    "Not yet defined": 0,
}
REQUIRED_FIELDS = [
    "company_name", "country", "business_type", "contact_name",
    "contact_role", "product_interest", "purchase_timeframe",
]
BUYING_SIGNAL_CONFIGURATION = {
    "pain_point": {"label": "Explicit business pain point", "points": 5},
    "urgency": {"label": "Explicit urgency or deadline", "points": 4},
    "decision_process": {"label": "Explicit decision or approval process", "points": 3},
    "current_solution_limitation": {"label": "Explicit current-solution limitation", "points": 3},
}

STRICT_CONTEXT = """
Use only information explicitly provided in the submitted lead form.
Do not use assumed or remembered knowledge about the company.
Do not browse for additional information.
Do not invent company size, locations, consumers, employees, consumption, sales potential, existing contracts, installed equipment, lead intent, or purchasing authority.
Do not recommend specific products unless a verified product catalogue is provided in the input.
When information is missing, clearly identify it as missing.
Return valid JSON only, without Markdown or explanatory text.
"""

# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def safe_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)

def normalize_text(value: Any) -> str:
    return "" if value is None else str(value).strip().lower()

def has_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return len(value) > 0
    if isinstance(value, (int, float)):
        return value > 0
    return bool(value)

def prepare_lead_for_prompt(lead: Dict[str, Any]) -> Dict[str, str]:
    return {"lead": safe_json_dumps(lead)}

def prepare_free_text_for_extraction(lead: Dict[str, Any]) -> Dict[str, str]:
    free_text_input = {
        "business_need": lead.get("business_need", ""),
        "current_solution": lead.get("current_solution", ""),
    }
    return {"free_text_input": safe_json_dumps(free_text_input)}

def evidence_exists_in_lead(evidence: Any, lead: Dict[str, Any]) -> bool:
    if not isinstance(evidence, str):
        return False
    normalized_evidence = normalize_text(evidence)
    if not normalized_evidence:
        return False
    source_text = normalize_text(" ".join([
        str(lead.get("business_need", "")),
        str(lead.get("current_solution", "")),
    ]))
    return normalized_evidence in source_text

def flatten_missing_information(business_analysis: Dict[str, Any], demand_analysis: Dict[str, Any]) -> List[str]:
    combined = []
    for item in business_analysis.get("missing_information", []):
        if item and item not in combined:
            combined.append(item)
    for item in demand_analysis.get("missing_information", []):
        if item and item not in combined:
            combined.append(item)
    return combined

# ============================================================
# 5. LANGCHAIN PROMPTS
# ============================================================

business_fit_prompt = ChatPromptTemplate.from_messages([
    ("system", STRICT_CONTEXT + """
You support the initial qualification of a business lead for an Out of Home food and beverage business.
Assess only: business type relevance, contact relevance, requirement clarity, and missing qualification information.
Do not calculate a numeric score.
Return exactly this JSON structure:
{{
  "business_type_fit": "high|medium|low|unknown",
  "contact_relevance": "high|medium|low|unknown",
  "requirement_clarity": "high|medium|low|unknown",
  "positive_signals": ["Signal explicitly supported by the form"],
  "risk_signals": ["Risk explicitly supported by the form"],
  "missing_information": ["Information required to qualify the lead"],
  "evidence": ["Exact fact or close paraphrase from the form"]
}}
"""),
    ("user", "Submitted lead form:\n{lead}"),
])

demand_analysis_prompt = ChatPromptTemplate.from_messages([
    ("system", STRICT_CONTEXT + """
Assess potential demand described in the lead form.
Identify whether interest relates to beverages, food, both, or unknown. Use submitted demand when available. Do not invent consumers, quantities, or specific products. If information is insufficient, return null ranges.
Do not calculate a lead qualification score.
Return exactly this JSON structure:
{{
  "interest_category": "beverage|food|both|unknown",
  "general_solution_category": "string or null",
  "estimated_daily_beverage_cups": {{"minimum": null, "maximum": null, "calculation": null, "source": "lead_form|calculated_from_form|insufficient_information"}},
  "estimated_daily_food_portions": {{"minimum": null, "maximum": null, "calculation": null, "source": "lead_form|calculated_from_form|insufficient_information"}},
  "positive_signals": ["Signal explicitly supported by the form"],
  "missing_information": ["Information required to assess demand"],
  "evidence": ["Exact fact or close paraphrase from the form"]
}}
"""),
    ("user", "Submitted lead form:\n{lead}"),
])

structured_fact_extraction_prompt = ChatPromptTemplate.from_messages([
    ("system", STRICT_CONTEXT + """
Extract structured qualification facts from only business_need and current_solution.
For every detected fact, provide a short exact quote copied from the submitted text.
A pain point requires an explicit problem, limitation, dissatisfaction, inefficiency, or unmet need.
Urgency requires an explicit deadline, immediate requirement, or time-sensitive event.
A decision process requires an explicit decision-maker, approval, budget, procurement step, evaluation, tender, pilot, or selection process.
A current-solution limitation requires an explicit problem with the current solution.
Do not infer facts. If a fact is not explicit, set detected to false and evidence to null. Evidence must be an exact quote.
Return exactly this JSON structure:
{{
  "pain_point": {{"detected": false, "summary": null, "evidence": null}},
  "urgency": {{"detected": false, "summary": null, "evidence": null}},
  "decision_process": {{"detected": false, "summary": null, "evidence": null}},
  "current_solution_limitation": {{"detected": false, "summary": null, "evidence": null}}
}}
"""),
    ("user", "Submitted free-text fields:\n{free_text_input}"),
])

# ============================================================
# 6. INDIVIDUAL LANGCHAIN CHAINS
# ============================================================

business_fit_chain = RunnableLambda(prepare_lead_for_prompt) | business_fit_prompt | llm | JsonOutputParser()
demand_analysis_chain = RunnableLambda(prepare_lead_for_prompt) | demand_analysis_prompt | llm | JsonOutputParser()
structured_fact_extraction_chain = RunnableLambda(prepare_free_text_for_extraction) | structured_fact_extraction_prompt | llm | JsonOutputParser()

# ============================================================
# 7. PARALLEL ANALYSIS
# ============================================================

parallel_analysis_chain = RunnableParallel({
    "business_analysis": business_fit_chain,
    "demand_analysis": demand_analysis_chain,
    "extracted_facts": structured_fact_extraction_chain,
    "lead": RunnablePassthrough(),
})


# ============================================================
# 8. DETERMINISTIC LEAD SCORING
# ============================================================

def calculate_lead_score(analysis: Dict[str, Any]) -> Dict[str, Any]:
    lead = analysis["lead"]
    business_analysis = analysis["business_analysis"]
    demand_analysis = analysis["demand_analysis"]
    extracted_facts = analysis.get("extracted_facts", {})
    total_score = 0
    score_breakdown = []

    # --------------------------------------------------------
    # A. BUSINESS TYPE FIT: MAXIMUM 20 POINTS
    # --------------------------------------------------------

    business_type = lead.get("business_type")
    if business_type in HIGH_VALUE_BUSINESS_TYPES:
        points, reason = 20, f"{business_type} is included in the configured target business types."
    elif business_type == "Other":
        points, reason = 8, "The business type requires manual validation."
    else:
        points, reason = 0, "The submitted business type is not currently included in the configured target business types."
    total_score += points
    score_breakdown.append({"criterion": "Business type fit", "points": points, "maximum": 20, "reason": reason})

    # --------------------------------------------------------
    # B. CONTACT RELEVANCE: MAXIMUM 15 POINTS
    # --------------------------------------------------------

    role = lead.get("contact_role_category", "Other")
    points = RELEVANT_CONTACT_LEVELS.get(role, 5)
    total_score += points
    score_breakdown.append({"criterion": "Contact relevance", "points": points, "maximum": 15, "reason": f"Contact category selected: {role}."})

    # --------------------------------------------------------
    # C. DEMAND POTENTIAL: MAXIMUM 25 POINTS
    # --------------------------------------------------------

    demand = lead.get("estimated_daily_demand", 0)
    if not isinstance(demand, (int, float)):
        demand = 0
    if demand >= 50:
        points, reason = 25, "The submitted estimated demand is at least 50 cups or portions per day."
    elif demand >= 15:
        points, reason = 17, "The submitted estimated demand is between 15 and 49 cups or portions per day."
    elif demand > 0:
        points, reason = 5, "The submitted estimated demand is below 15 cups or portions per day."
    else:
        points, reason = 0, "No estimated daily demand was provided."
    total_score += points
    score_breakdown.append({"criterion": "Demand potential", "points": points, "maximum": 25, "reason": reason, "submitted_interest": lead.get("product_interest", [])})

    # --------------------------------------------------------
    # D. PURCHASE TIMEFRAME: MAXIMUM 15 POINTS
    # --------------------------------------------------------   

    timeframe = lead.get("purchase_timeframe", "Not yet defined")
    points = PURCHASE_TIMEFRAME_POINTS.get(timeframe, 0)
    total_score += points
    score_breakdown.append({"criterion": "Purchase timeframe", "points": points, "maximum": 15, "reason": f"Purchase timeframe selected: {timeframe}."})

    # --------------------------------------------------------
    # E. DATA COMPLETENESS: MAXIMUM 10 POINTS
    # --------------------------------------------------------

    completed_fields = sum(1 for field in REQUIRED_FIELDS if has_value(lead.get(field)))
    points = round((completed_fields / len(REQUIRED_FIELDS)) * 10)
    total_score += points
    missing_form_fields = [field for field in REQUIRED_FIELDS if not has_value(lead.get(field))]
    score_breakdown.append({"criterion": "Form completeness", "points": points, "maximum": 10, "reason": f"{completed_fields} of {len(REQUIRED_FIELDS)} required fields completed.", "missing_fields": missing_form_fields})

    # --------------------------------------------------------
    # F. AI-extracted buying signals: MAXIMUM 15 POINTS
    # --------------------------------------------------------

    buying_signal_points = 0
    validated_buying_signals = []
    rejected_buying_signals = []
    for signal_name, configuration in BUYING_SIGNAL_CONFIGURATION.items():
        signal = extracted_facts.get(signal_name, {})
        detected = signal.get("detected", False)
        evidence = signal.get("evidence")
        summary = signal.get("summary")
        evidence_is_valid = evidence_exists_in_lead(evidence, lead)
        if detected is True and evidence_is_valid:
            awarded = configuration["points"]
            buying_signal_points += awarded
            validated_buying_signals.append({"signal": configuration["label"], "summary": summary, "evidence": evidence, "points": awarded})
        elif detected is True:
            rejected_buying_signals.append({"signal": configuration["label"], "summary": summary, "evidence": evidence, "points": 0, "reason": "The evidence could not be verified in the submitted free-text fields."})
    total_score += buying_signal_points
    reason = f"{len(validated_buying_signals)} supported buying signal or signals were extracted and verified." if validated_buying_signals else "No supported buying signals were identified in the submitted free-text fields."
    score_breakdown.append({"criterion": "Structured buying signals", "points": buying_signal_points, "maximum": 15, "reason": reason, "validated_signals": validated_buying_signals, "rejected_signals": rejected_buying_signals})


    # --------------------------------------------------------
    # G. QUALIFICATION STATUS
    # --------------------------------------------------------

    missing_information = flatten_missing_information(business_analysis, demand_analysis)
    critical_missing = not has_value(lead.get("company_name")) or not has_value(lead.get("country")) or not has_value(lead.get("product_interest"))
    if total_score >= 75 and not critical_missing:
        qualification_status, recommended_route = "Sales-qualified lead", "Sales follow-up"
    elif total_score >= 50:
        qualification_status, recommended_route = "Marketing-qualified lead", "Manual review"
    else:
        qualification_status, recommended_route = "Additional information or nurturing required", "Marketing nurture"

    analysis.update({
        "score": total_score,
        "maximum_score": 100,
        "score_breakdown": score_breakdown,
        "qualification_status": qualification_status,
        "recommended_route": recommended_route,
        "missing_information": missing_information,
        "critical_information_missing": critical_missing,
        "validated_buying_signals": validated_buying_signals,
        "rejected_buying_signals": rejected_buying_signals,
    })
    return analysis

scored_analysis_chain = parallel_analysis_chain | RunnableLambda(calculate_lead_score)

# ============================================================
# 9. FINAL SYNTHESIS PROMPT
# ============================================================

final_synthesis_prompt = ChatPromptTemplate.from_messages([
    ("system", STRICT_CONTEXT + """
Prepare an explainable lead qualification response using the supplied lead form, AI analyses, extracted facts, and deterministic score.
The score, maximum score, qualification status, and recommended route were calculated by Python. Copy them exactly and do not recalculate or change them.
Do not invent information or present assumptions as facts. Only use validated buying signals as positive evidence.
The customer message must be professional and must not expose scoring rules or mention LangChain, prompts, scores, or AI.
Return exactly this JSON structure:
{{
  "score": 0,
  "maximum_score": 100,
  "qualification_status": "",
  "recommended_route": "",
  "executive_summary": "",
  "positive_signals": ["Evidence-supported signal"],
  "risk_signals": ["Evidence-supported risk or uncertainty"],
  "missing_information": ["Information needed"],
  "recommended_next_action": "",
  "questions_for_the_lead": ["Question that would improve qualification"],
  "sales_representative_brief": "",
  "customer_message": ""
}}
"""),
    ("user", "Scored lead analysis:\n{scored_analysis}"),
])

def prepare_final_synthesis_input(scored_analysis: Dict[str, Any]) -> Dict[str, str]:
    return {"scored_analysis": safe_json_dumps(scored_analysis)}

def protect_deterministic_results(inputs: Dict[str, Any]) -> Dict[str, Any]:
    scored = inputs["scored_analysis"]
    final = inputs["final_result"]
    for key in ["score", "maximum_score", "qualification_status", "recommended_route", "score_breakdown", "validated_buying_signals", "rejected_buying_signals", "extracted_facts"]:
        final[key] = scored.get(key)
    return final

final_synthesis_generation_chain = RunnableLambda(prepare_final_synthesis_input) | final_synthesis_prompt | llm | JsonOutputParser()

# ============================================================
# 10. COMPLETE PIPELINE
# ============================================================

complete_lead_pipeline = scored_analysis_chain | RunnableParallel({"scored_analysis": RunnablePassthrough(), "final_result": final_synthesis_generation_chain}) | RunnableLambda(protect_deterministic_results)


# ============================================================
# 11. FORM VALIDATION
# ============================================================

def validate_lead_form(lead: Dict[str, Any]) -> List[str]:
    errors = []
    if not has_value(lead.get("company_name")): errors.append("Company name is required.")
    if not has_value(lead.get("country")): errors.append("Country is required.")
    if not has_value(lead.get("contact_name")): errors.append("Contact name is required.")
    if not has_value(lead.get("contact_role")): errors.append("Job title is required.")
    if not has_value(lead.get("email")): errors.append("Business email is required.")
    email_value = normalize_text(lead.get("email"))
    if email_value and ("@" not in email_value or "." not in email_value.split("@")[-1]): errors.append("Please provide a valid business email.")
    if not has_value(lead.get("product_interest")): errors.append("At least one area of interest must be selected.")
    if not lead.get("contact_consent"): errors.append("Consent to be contacted is required.")
    return errors

# ============================================================
# 12. STREAMLIT LEAD FORM
# ============================================================

st.divider()
st.subheader("Lead information")
with st.form("lead_qualification_form"):
    c1, c2 = st.columns(2)
    with c1: company_name = st.text_input("Company name *", placeholder="Example: Alpine Business Hotel")
    with c2: country = st.text_input("Country *", placeholder="Example: Switzerland")
    c1, c2 = st.columns(2)
    with c1: contact_name = st.text_input("Contact name *", placeholder="Example: Maria Example")
    with c2: email = st.text_input("Business email *", placeholder="maria@example-company.com")
    c1, c2 = st.columns(2)
    with c1: contact_role = st.text_input("Job title *", placeholder="Example: Food and Beverage Manager")
    with c2: contact_role_category = st.selectbox("Role category", list(RELEVANT_CONTACT_LEVELS.keys()))
    c1, c2 = st.columns(2)
    with c1: business_type = st.selectbox("Business type *", ["Hotel", "Restaurant", "Catering", "Office", "Healthcare", "Education", "Retail", "Other"])
    with c2: number_of_locations = st.number_input("Number of locations", min_value=0, step=1)
    c1, c2 = st.columns(2)
    with c1: estimated_consumers = st.number_input("Estimated consumers per day", min_value=0, step=1)
    with c2: estimated_daily_demand = st.number_input("Estimated cups or food portions per day", min_value=0, step=1)
    product_interest = st.multiselect("Area of interest *", ["Coffee and hot beverages", "Other beverages", "Food"])
    current_solution = st.text_area("Current solution", placeholder="Describe the current solution and any explicit problems with it.", height=120)
    business_need = st.text_area("Business requirement", placeholder="Describe the business problem, expected outcome, urgency, deadline, decision process, budget, and key requirements.", height=160)
    purchase_timeframe = st.selectbox("Expected purchase timeframe *", list(PURCHASE_TIMEFRAME_POINTS.keys()))
    contact_consent = st.checkbox("I agree to be contacted regarding this business request. *")
    submitted = st.form_submit_button("Assess the lead", type="primary", use_container_width=True)

if submitted:
    lead = {
        "company_name": company_name.strip(), "country": country.strip(), "contact_name": contact_name.strip(), "email": email.strip(),
        "contact_role": contact_role.strip(), "contact_role_category": contact_role_category, "business_type": business_type,
        "number_of_locations": number_of_locations, "estimated_consumers": estimated_consumers,
        "estimated_daily_demand": estimated_daily_demand, "product_interest": product_interest,
        "current_solution": current_solution.strip(), "business_need": business_need.strip(),
        "purchase_timeframe": purchase_timeframe, "contact_consent": contact_consent,
    }
    errors = validate_lead_form(lead)
    if errors:
        st.error("The form cannot be assessed yet. Please correct the following information:")
        for error in errors: st.write(f"• {error}")
    else:
        try:
            with st.spinner("Assessing the lead..."):
                lead_result = complete_lead_pipeline.invoke(lead)
            st.session_state["latest_lead"] = lead
            st.session_state["latest_result"] = lead_result
        except Exception as error:
            st.error("The lead assessment could not be completed.")
            with st.expander("Technical error details"): st.code(str(error))

if "latest_result" in st.session_state:
    result = st.session_state["latest_result"]
    original_lead = st.session_state["latest_lead"]
    st.divider(); st.subheader("Qualification result")
    c1, c2, c3 = st.columns(3)
    with c1: st.metric("Qualification score", f"{result.get('score', 0)}/{result.get('maximum_score', 100)}")
    with c2: st.metric("Qualification status", result.get("qualification_status", "Not available"))
    with c3: st.metric("Recommended route", result.get("recommended_route", "Not available"))
    st.info(result.get("executive_summary", "No executive summary was generated."))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Positive signals")
        for x in result.get("positive_signals", []): st.write(f"✅ {x}")
        st.markdown("#### Missing information")
        for x in result.get("missing_information", []): st.write(f"❓ {x}")
    with c2:
        st.markdown("#### Risks and uncertainties")
        for x in result.get("risk_signals", []): st.write(f"⚠️ {x}")
        st.markdown("#### Recommended next action")
        st.success(result.get("recommended_next_action", "Manual review required."))

    st.markdown("#### AI-extracted buying signals")
    signals = result.get("validated_buying_signals", [])
    if signals:
        for signal in signals:
            st.write(f"✅ **{signal.get('signal', 'Signal')}** ({signal.get('points', 0)} points)")
            if signal.get("summary"): st.write(signal["summary"])
            if signal.get("evidence"): st.caption(f"Verified evidence: “{signal['evidence']}”")
    else:
        st.write("No verified buying signals were identified in the free-text fields.")

    st.markdown("#### Questions for the lead")
    for i, q in enumerate(result.get("questions_for_the_lead", []), 1): st.write(f"{i}. {q}")
    st.markdown("#### Brief for the sales representative")
    st.write(result.get("sales_representative_brief", "No sales brief generated."))
    st.markdown("#### Proposed customer message")
    st.text_area("Customer-facing message", value=result.get("customer_message", ""), height=180)

    with st.expander("View score breakdown"):
        for criterion in result.get("score_breakdown", []):
            st.markdown(f"**{criterion.get('criterion')}**")
            st.write(f"{criterion.get('points', 0)} / {criterion.get('maximum', 0)} points")
            st.write(criterion.get("reason", ""))
            for signal in criterion.get("validated_signals", []):
                st.write(f"- {signal.get('signal')}: “{signal.get('evidence')}” (+{signal.get('points')} points)")
            st.divider()

    with st.expander("View submitted lead data"): st.json(original_lead)
    with st.expander("View extracted structured facts"): st.json(result.get("extracted_facts", {}))
    with st.expander("View complete result"): st.json(result)
