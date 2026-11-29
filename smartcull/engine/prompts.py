"""Query expansion (spelling / synonym / phrasing variants) for text search."""
from __future__ import annotations

import re

SYNONYM_MAP = {
    "saree": ["sari", "saree"], "sari": ["saree", "sari"], "kurta": ["kurti", "kurta"], "kurti": ["kurta", "kurti"],
    "trousers": ["pants", "trousers"], "pants": ["trousers", "pants"], "jacket": ["coat", "hoodie", "jacket"],
    "coat": ["jacket", "coat"], "shirt": ["t-shirt", "shirt"], "hat": ["cap", "hat"],
    "sneakers": ["shoes", "running shoes", "sneakers"], "shoes": ["sneakers", "footwear", "shoes"],
    "person": ["someone", "individual", "person"], "someone": ["person", "individual", "someone"],
    "man": ["guy", "man"], "woman": ["lady", "woman"], "kid": ["child", "kid"], "child": ["kid", "child"],
    "gray": ["grey", "gray"], "grey": ["gray", "grey"],
    "phone": ["cellphone", "mobile phone", "smartphone", "phone"], "cellphone": ["phone", "mobile phone"],
    "mobile": ["phone", "cellphone", "mobile phone"], "laptop": ["computer", "laptop"],
    "bag": ["backpack", "handbag", "bag"], "backpack": ["bag", "rucksack", "backpack"],
    "car": ["automobile", "vehicle", "car"], "bike": ["bicycle", "bike"], "bicycle": ["bike", "bicycle"],
    "tv": ["television", "tv"], "television": ["tv", "television"],
}

PERSON_QUERY_RE = re.compile(
    r"\b(person|people|man|men|woman|women|someone|somebody|boy|girl|child|children|kid|kids|guy|lady|wearing|dressed)\b",
    re.IGNORECASE)


def is_person_query(query: str) -> bool:
    return bool(PERSON_QUERY_RE.search(query))


def expand_query_prompts(query: str, max_variants: int = 6) -> list[str]:
    base = " ".join(query.strip().split())
    if not base:
        return []
    variants = [base, f"a photo of {base}"]
    for token, alts in SYNONYM_MAP.items():
        pat = re.compile(rf"\b{re.escape(token)}\b", flags=re.IGNORECASE)
        if pat.search(base):
            variants += [pat.sub(alt, base) for alt in alts]
    if "wearing " in base.lower():
        variants.append(re.sub(r"\bwearing\b", "dressed in", base, flags=re.IGNORECASE))
        variants.append(re.sub(r"\bwearing\b", "in", base, flags=re.IGNORECASE))
    out, seen = [], set()
    for v in variants:
        n = " ".join(v.strip().split())
        if n and n.lower() not in seen:
            seen.add(n.lower())
            out.append(n)
        if len(out) >= max_variants:
            break
    return out
