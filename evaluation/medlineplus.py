"""Screen the pinned MedlinePlus release for local reference indexing."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import stat
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from app.rag.corpus import digest, normalized
from app.rag.persistent import checked_document

DATE = "2026-12-15"
FILENAME = f"mplus_topics_compressed_{DATE}.zip"
MEMBER = f"mplus_topics_{DATE}.xml"
ZIP_SIZE, XML_SIZE = 4_817_190, 30_208_522
SHA = "e2dabfa5b5627b6c085275f697476c2d63579710d9843d800d0307edf4449090"
DECLARATION = b'<?xml version="1.0" encoding="UTF-8"?>'
DOCTYPE = b'<!DOCTYPE health-topics PUBLIC "-//NLM//DTD health-topics //EN" "https://medlineplus.gov/xml/mplus_topics.dtd">'
CREDIT = "MedlinePlus, National Library of Medicine"
RIGHTS = ("MedlinePlus Health Topics summary, public domain under U.S. law. "
          "Attribution required. Local indexing only in this candidate.")
TOPICS = {
    "Cardiology": """chestpain heartattack heartfailure arrhythmia coronaryarterydisease heartvalvediseases
    atrialfibrillation highbloodpressure lowbloodpressure hearthealthtests diagnostictestsandscreenings
    angina bloodclots deepveinthrombosis pulmonaryembolism peripheralarterialdisease
    heartdiseaseinwomen diabeticheartdisease heartdiseases""",
    "Neurology": """stroke ischemicstroke hemorrhagicstroke transientischemicattack headache migraine
    dizzinessandvertigo seizures epilepsy fainting peripheralnervedisorders
    concussion parkinsonsdisease memory brainaneurysm bellspalsy multiplesclerosis""",
    "Pulmonology": """asthma copd pneumonia cough breathingproblems pulmonaryembolism
    acutebronchitis chronicbronchitis emphysema lungdiseases pulmonaryhypertension sleepapnea
    tuberculosis pulmonaryfibrosis flu respiratoryfailure""",
    "Gastroenterology": """abdominalpain diarrhea constipation gastrointestinalbleeding endoscopy
    colonoscopy gastroenteritis gerd heartburn pepticulcer gallstones pancreatitis hepatitis
     cirrhosis crohnsdisease ulcerativecolitis
    irritablebowelsyndrome nauseaandvomiting jaundice celiacdisease appendicitis""",
    "GeneralMedicine": """a1c anemia fatigue fever dehydration sepsis
    diabetestype2 diabetes diabetestype1 hypoglycemia chronickidneydisease
    chestpain dizzinessandvertigo breathingproblems cough bloodclots abdominalpain diarrhea
    infectiousdiseases highbloodpressure obesity smoking diagnostictestsandscreenings
    laboratorytests hyperthyroidism hypothyroidism edema poisoning fluidandelectrolytebalance""",
}
ROUTES = {slug: sorted(role for role, slugs in TOPICS.items() if slug in slugs.split())
          for slug in sorted(set(" ".join(TOPICS.values()).split()))}


def rows(archive, attributes):
    with archive.open(MEMBER) as source:
        if source.readline(256).rstrip() != DECLARATION or source.readline(256).rstrip() != DOCTYPE:
            raise ValueError("Unexpected XML declaration.")
        parser = ET.XMLPullParser(events=("start", "end"))
        tail = b""
        root = None
        depth = 0
        size = len(DECLARATION) + len(DOCTYPE) + 2
        while block := source.read(64 * 1024):
            size += len(block)
            if size > XML_SIZE or re.search(rb"<!\s*(?:DOCTYPE|ENTITY)|\x00", tail + block, re.I):
                raise ValueError("Unexpected XML declaration, encoding or decompression size.")
            tail = block[-32:]
            parser.feed(block)
            for event, element in parser.read_events():
                if event == "start":
                    depth += 1
                    if depth > 16:
                        raise ValueError("Unexpected XML nesting.")
                    if depth == 1:
                        root = element
                        if root.tag != "health-topics":
                            raise ValueError("Unexpected XML root.")
                        attributes.update(root.attrib)
                else:
                    if depth == 2:
                        if element.tag != "health-topic":
                            raise ValueError("Unexpected XML record.")
                        yield element
                        root.remove(element)
                    depth -= 1
        parser.close()
        if size != XML_SIZE:
            raise ValueError("Unexpected XML length.")


class Summary(HTMLParser):
    """Preserve list introductions with all associated items and discard markup."""

    blocks = {"p", "h2", "h3", "h4"}
    allowed = blocks | {"strong", "b", "em", "u", "a", "ul", "li", "br"}

    def __init__(self):
        super().__init__()
        self.sections = []
        self.heading = "MedlinePlus summary"
        self.paragraphs = []
        self.buffer = []
        self.rejected = False

    def flush(self):
        if text := normalized("".join(self.buffer)):
            self.paragraphs.append(text)
        self.buffer.clear()

    def section(self):
        self.flush()
        if self.paragraphs:
            self.sections.append({"heading": self.heading, "paragraphs": self.paragraphs})
            self.paragraphs = []

    def handle_starttag(self, tag, attrs):
        if tag not in self.allowed or any(value and key in {"class", "id"} for key, value in attrs):
            self.rejected = True
        if tag in self.blocks:
            self.flush()
        if tag in {"h2", "h3", "h4"}:
            self.section()
        if tag in {"li", "br", "ul"}:
            self.buffer.append(" • " if tag == "li" else " ")

    def handle_endtag(self, tag):
        if tag in {"h2", "h3", "h4"}:
            self.heading = normalized("".join(self.buffer))
            self.buffer.clear()

    def handle_data(self, data):
        self.buffer.append(data)

    def finish(self):
        self.close()
        self.section()
        if self.rejected or not self.sections:
            raise ValueError("complex_markup_or_attribution_review")
        names = Counter()
        for section in self.sections:
            heading = section["heading"]
            names[heading] += 1
            if names[heading] > 1:
                section["heading"] = f"{heading} ({names[heading]})"
        return self.sections


def shingles(text):
    words = re.findall(r"[^\W_]+", text.casefold())
    return set(zip(words, words[1:], words[2:]))


def duplicate(text, earlier):
    candidate = shingles(text)
    for name, body, grams in earlier:
        if text.casefold() == body.casefold():
            return name, "exact_duplicate"
        if candidate and grams and len(candidate & grams) / len(candidate | grams) >= 0.80:
            return name, "near_duplicate"
    return None, None


def candidate(topic, slug, summary):
    if not summary or re.search(r"copyright|all rights reserved|A\.D\.A\.M\.", summary, re.I):
        raise ValueError("missing_or_rights_review")
    parser = Summary()
    parser.feed(summary)
    created = topic.get("date-created")
    return {"purpose": "medical_reference", "id": "medlineplus-" + topic.get("id"),
            "title": topic.get("title"), "url": "https://medlineplus.gov/" + slug + ".html",
            "publisher": CREDIT, "rights": RIGHTS, "accessed_on": DATE,
            "published_on": datetime.strptime(created, "%m/%d/%Y").date().isoformat() if created else None,
            "revised_on": None, "reviewed_on": None,
            "local_processing": True, "external_processing": False, "specialties": ROUTES[slug],
            "sections": parser.finish()}


def report(path, baselines):
    if path.name != FILENAME or path.stat().st_size != ZIP_SIZE:
        raise ValueError("Unexpected archive name or size.")
    with path.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        etag = hashlib.file_digest(source, "md5").hexdigest()
    if checksum != SHA:
        raise ValueError("Pinned archive checksum mismatch.")
    earlier = []
    for baseline in baselines:
        for line in baseline.open(encoding="utf-8"):
            doc = json.loads(line)
            text = normalized(" ".join(p for section in doc["sections"] for p in section["paragraphs"]))
            earlier.append((f"{baseline.name}:{doc['id']}", text, shingles(text)))
    attributes, stats, langs, fields = {}, Counter(), Counter(), Counter()
    categories, institutes, organizations, ids, descriptors, urls = (Counter() for _ in range(6))
    summaries, screened, accepted = Counter(), [], []
    with ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) != 1:
            raise ValueError("Unexpected ZIP members.")
        member = members[0]
        if (member.filename != MEMBER or member.file_size != XML_SIZE or member.file_size > member.compress_size * 10
                or member.flag_bits & 1 or not stat.S_ISREG(member.external_attr >> 16)):
            raise ValueError("Unsafe ZIP member.")
        for topic in rows(archive, attributes):
            identity, url, language = (topic.get(x, "") for x in ("id", "url", "language"))
            title, summary = topic.get("title"), topic.findtext("full-summary")
            fields.update(x.tag for x in topic)
            langs[language] += 1
            ids[identity] += 1
            urls[url] += 1
            if summary:
                summaries[(language, digest(normalized(summary)))] += 1
            stats["missing_summary"] += not bool(summary and summary.strip())
            stats["incomplete_core"] += not all((identity, url, title, language, summary and summary.strip()))
            stats["topics_with_creation_date"] += bool(topic.get("date-created"))
            stats["topics_with_revision_date"] += bool(topic.get("date-revised") or topic.get("date-updated"))
            categories.update(x.text for x in topic.findall("group") if x.text)
            institutes.update(x.text for x in topic.findall("primary-institute") if x.text)
            organizations.update(x.text for x in topic.findall("site/organization") if x.text)
            descriptors.update(x.get("id") for x in topic.findall("mesh-heading/descriptor") if x.get("id"))
            stats["site_links_outside_medlineplus"] += sum(
                not x.get("url", "").startswith("https://medlineplus.gov/") for x in topic.findall("site"))
            match = re.fullmatch(r"https://medlineplus.gov/([a-z0-9]+)\.html", url)
            if language != "English" or not match or (slug := match[1]) not in ROUTES:
                continue
            item = {"id": identity, "title": title, "url": url, "roles": ROUTES[slug]}
            screened.append(item)
            try:
                doc = candidate(topic, slug, summary)
                parsed = checked_document(doc)
                text = normalized(" ".join(p for _, group in parsed["sections"] for p in group))
            except (TypeError, ValueError) as exc:
                item["decision"] = str(exc)
                continue
            existing, reason = duplicate(text, earlier)
            if reason:
                item.update(decision=reason, duplicate_of=existing)
                continue
            earlier.append((doc["id"], text, shingles(text)))
            accepted.append(doc)
            item.update(decision="accepted", document_sha256=digest(text), external_processing=False,
                        local_processing=True, attribution=CREDIT, rights=RIGHTS,
                        published_on=doc["published_on"], revised_on=None)
    if (sum(langs.values()) != int(attributes["total"]) or not attributes["date-generated"].startswith("12/15/2026 ")
            or not 0 < len(screened) <= 250 or not accepted):
        raise ValueError("Unexpected release date, total or screened scope.")
    stats.update(unique_ids=len(ids) - int("" in ids),
                 duplicate_id_rows=sum(n-1 for n in ids.values()), duplicate_url_rows=sum(n-1 for n in urls.values()),
                 duplicate_summary_rows_within_language=sum(n-1 for n in summaries.values()))
    info = {"file": path.name, "sha256": checksum, "md5": etag, "archive_bytes": ZIP_SIZE,
            "xml_bytes": XML_SIZE, "archive_crc_verified": True, "xml_metadata": attributes,
            "languages": langs, "stats": stats, "fields": fields, "categories": categories,
            "institutes": institutes, "unique_site_organizations": len(organizations),
            "top_site_organizations": organizations.most_common(20),
            "unique_mesh_descriptor_ids": len(descriptors),
            "screened": len(screened), "accepted": len(accepted), "rejected": len(screened)-len(accepted),
            "decisions": Counter(x["decision"] for x in screened),
            "unmatched_selection": sorted(set(ROUTES) - {x["url"].rsplit("/",1)[-1][:-5] for x in screened}),
            "role_counts": Counter(role for doc in accepted for role in doc["specialties"]),
            "topics": screened}
    return accepted, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("baselines", type=Path, nargs="+")
    args = parser.parse_args()
    documents, metadata = report(args.archive, args.baselines)
    with args.destination.open("x", encoding="utf-8") as out:
        for doc in documents:
            out.write(json.dumps(doc, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(metadata, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
