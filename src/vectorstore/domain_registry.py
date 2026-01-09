import requests

def get_domain_descriptions_qdrant(collection_name: str, host="localhost", port=6333) -> list[str]:
    
    url = f"http://{host}:{port}/collections/{collection_name}/points/scroll"
    offset = None
    unique_domains = set()

    while True:
        payload = {
            "limit": 1000,
            "with_payload": True,   
            "with_vector": False
        }
        if offset:
            payload["offset"] = offset

        response = requests.post(url, json=payload)
        response.raise_for_status()  
        data = response.json()
        # print(data)
        for point in data.get("result", []).get("points", []):
            domain = point.get("payload", {}).get("metadata", {}).get("domain")
            domain_description = point.get("payload", {}).get("metadata", {}).get("domain_description")
            if domain:
                unique_domains.add((domain.lower().strip(), domain_description))

        offset = data.get("next_page_offset")
        if not offset:
            break

    return dict(unique_domains)