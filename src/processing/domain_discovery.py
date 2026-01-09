import json
import logging


def discover_domain(llm, text: str) -> dict:
    prompt = f"""
    Analyze the following document text and identify its primary domain.

    Rules:
    - Domain: SHORT noun phrase (1–3 words)
    - Description: comma-separated keywords (5-8 words)
    - Be specific (avoid generic terms)
    - Description should explain what kind of content belongs to this domain

    Return JSON ONLY in this format:
    {{
      "domain": "<domain_name>",
      "domain_description": "<comma separated keywords>",
      "confidence": <0-1>
    }}

    Text:
    {text[:1500]}
    """

    response = llm.invoke(prompt)

    try:
        result = json.loads(response.content)

        return {
            "domain": normalize_domain(result.get("domain", "general")),
            "domain_description": result.get("domain_description", ""),
            "confidence": float(result.get("confidence", 0.0)),
        }

    except Exception as e:
        logging.error(f"Domain discovery failed: {e}")
        return {
            "domain": "general",
            "domain_description": "",
            "confidence": 0.0,
        }


def normalize_domain(domain: str) -> str:
    return domain.lower().strip().replace(" ", "_")
