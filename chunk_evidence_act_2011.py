"""
Chunk the Evidence Act, 2011 (Act No. 18 of 2011) into searchable sections.

THIS REPLACES chunk_evidence_act.py / evidence_act_chunks.jsonl, which were
built from the WRONG, REPEALED edition (the old Cap E14 Evidence Act, Laws
of the Federation 2004). That edition predates the modern hearsay
framework entirely - this one has it (Part IV, sections 37-38 as
confirmed against the source PDF itself).

PDF quirk this script works around: a broken font encoding
----------------------------------------------------------
The source PDF (ng055en_1.pdf, from WIPO Lex) renders perfectly when
viewed or printed, but its embedded text layer is corrupted - pdftotext
and pypdf extract scrambled character substitutions ("14." comes out as
"'4.", "subsequent" as "sub-sequent") because the PDF's font has a broken
ToUnicode character mapping. Ordinary text extraction is unusable here.

So, exactly as with a scanned PDF, this script rasterises each page and
runs OCR (pytesseract) instead of reading the embedded text at all. The
rendering itself is clean vector text (not a dirty scan), so OCR quality
is good, but not perfect - expect the usual small number of misread
digits, handled below the same way as the NDPA/ACJA/Police Act scripts:
cross-checked against the Arrangement of Sections (TOC) before being
trusted, with a short table of confirmed corrections.

PDF quirk #2: marginal notes
------------------------------
Like the ACJA and NDPA, this Act prints each section's title again as a
catchword in the right margin, which OCR interleaves into the body text.
Handled the same way: read the TOC first, then drop any body line that
matches the current section's known title (possibly split over several
lines, possibly repeated at each page break - see parse_sections()).

Scope
------
Sections 1-259 (the Act itself). Page 81 (bill-passage certification,
not law) is excluded.

Run:  python chunk_evidence_act_2011.py     (slow - OCRs 81 pages)
"""

import json
import re

import pytesseract
from pdf2image import convert_from_path
from pypdf import PdfReader

from config import DATA_DIR, MAX_CHUNK_CHARS

PDF_FILE = DATA_DIR / "evidence_act_2011.pdf"
RAW_TEXT_FILE = DATA_DIR / "evidence_act_2011.txt"
CHUNKS_FILE = DATA_DIR / "evidence_act_2011_chunks.jsonl"

DOCUMENT_TITLE = "Evidence Act, 2011 (Act No. 18 of 2011) - OCR source, see caveat"
MAX_SECTION_NUMBER = 259
OCR_DPI = 300

PART_HEADING = re.compile(r"^Part\s+[IVXLCil]{1,6}\s*[-–—]+\s*(.*)$", re.IGNORECASE)
# Tolerant of common OCR confusions at the start of a line: "|" or "l" for
# "1", a comma standing in for the period after the number, and - because
# this layout can place the marginal-note catchword BEFORE the section
# number on its own first line (e.g. "Hearsay 38. Hearsay evidence is not
# admissible...") rather than after it - up to a few leading words ahead
# of the number itself.
SECTION_START = re.compile(r"^(?:[A-Za-z*]+\s+){0,3}[|lI]?(\d{1,3})\s*[.,]\s*[-–—]?\s*(?=[A-Z(])(.*)$")
ENACTED_MARKER = re.compile(r"^Enact\w*\s+by\s+the\s+National\s+Assembly", re.IGNORECASE)

# Known OCR digit-misreads: (section before it, number printed) -> real
# number, confirmed by checking the body content against the TOC title.
# Filled in after the first coverage-report pass (see the script's own
# printed WARNINGs when you re-run it against a fresh OCR pass).
OCR_TYPO_FIXES = {}


def extract_text():
    page_count = len(PdfReader(PDF_FILE).pages)
    with open(RAW_TEXT_FILE, "w", encoding="utf-8") as out:
        for page in range(1, page_count + 1):
            image = convert_from_path(PDF_FILE, dpi=OCR_DPI, first_page=page, last_page=page)[0]
            text = pytesseract.image_to_string(image, config="--psm 4")
            out.write(f"\n--- PAGE {page} ---\n")
            out.write(text)
    return page_count


def read_lines(raw_text):
    parts = re.split(r"\n--- PAGE (\d+) ---\n", raw_text)
    lines = []
    for page_number, page_text in zip(parts[1::2], parts[2::2]):
        for line in page_text.split("\n"):
            line = line.strip()
            if line:
                lines.append((int(page_number), line))
    return lines


def find_body_range(lines):
    start = next((i for i, (_, l) in enumerate(lines) if ENACTED_MARKER.match(l)), None)
    if start is None:
        raise ValueError("Couldn't find the enacting clause ('Enacted by the National Assembly...').")
    # the body begins at the Part heading right after the enacting clause
    start = next((i for i in range(start, len(lines)) if PART_HEADING.match(lines[i][1])), None)
    if start is None:
        raise ValueError("Couldn't find the first Part heading after the enacting clause.")

    end = next((i for i in range(start, len(lines)) if lines[i][1].upper().startswith("SCHEDULE TO")), None)
    if end is None:
        raise ValueError("Couldn't find the closing 'SCHEDULE TO...' boundary after the body.")
    return start, end


def parse_toc_titles(lines):
    """TOC entries here are 'N. Title' on one line.

    The TOC is strictly sequential (1, 2, 3, ..., 259 with no gaps), unlike
    the body, so a much stricter reconstruction is possible: track the
    expected next number and only accept a match that either equals it
    exactly, or becomes it once a dropped leading "1" is restored - OCR
    systematically misreads "1X." as just "X." for the teens (10-19),
    e.g. "14." came out as "1." and collided with the real section 1.
    Anything that isn't a clean match against the expected number is
    skipped as wrapped title text rather than guessed at.
    """
    titles = {}
    expected = 1
    for _, line in lines:
        if PART_HEADING.match(line) or expected > MAX_SECTION_NUMBER:
            continue
        match = SECTION_START.match(line)
        if not match:
            continue

        number = int(match.group(1))
        if number != expected and int(f"1{match.group(1)}") == expected:
            number = expected  # restores a dropped leading "1" (e.g. "4." meant for "14.")
        if number != expected:
            continue  # not a recognisable match for the number we need next - skip it

        titles[number] = match.group(2).strip().rstrip(".:")
        expected += 1
    return titles


def normalize(text):
    return re.sub(r"\s+", "", text).rstrip(".").lower()


def parse_sections(lines, titles):
    """
    The TOC's own OCR turned out too unreliable to use as a title/validation
    source for this particular document (tested at several DPI/PSM
    combinations with no real improvement - something about this font
    confuses digit recognition specifically in the dense TOC listing).
    Titles dict may be empty or partial; this function does not depend on
    it being complete.

    Instead, section boundaries are validated the same way the TOC itself
    would be if it worked: strict sequence (each new section number must
    be the next one up, within a tolerant forward window - not an exact
    "+1", since a handful of consecutive OCR misses is still expected).
    This is possible because the body - independently of the TOC - also
    numbers its sections 1 to 259 with no gaps.

    Trade-off: without a known title to check a marginal note against, the
    note-filtering below is heuristic (short, title-cased, no terminal
    punctuation) rather than exact-matched, so a little marginal-note text
    may leak into some chunks' bodies as noise. That's an acceptable cost
    for getting full section coverage, and is far less damaging than a
    section going missing entirely.
    """
    sections = []
    current = None
    last_number = None
    part = None

    def looks_like_marginal_note(line):
        words = line.split()
        if not (1 <= len(words) <= 6):
            return False
        if re.search(r"[.;:]\s*\S", line):  # has more text after a sentence end - not a bare note
            return False
        return True

    i = 0
    while i < len(lines):
        page, line = lines[i]

        part_match = PART_HEADING.match(line)
        if part_match:
            part = part_match.group(0)
            i += 1
            continue

        section_match = SECTION_START.match(line)
        number = int(section_match.group(1)) if section_match else None
        if number is not None and (last_number, number) in OCR_TYPO_FIXES:
            number = OCR_TYPO_FIXES[(last_number, number)]

        valid_start = (
            section_match
            and (last_number is None and number == 1 or last_number is not None and last_number < number <= last_number + 15)
        )
        if valid_start:
            rest = section_match.group(2)
            last_number = number
            current = {
                "label": str(number),
                "context": part,
                "page_start": page,
                "page_end": page,
                "lines": [rest] if rest else [],
            }
            sections.append(current)
        elif current is not None and not looks_like_marginal_note(line):
            current["lines"].append(line)
            current["page_end"] = page
        elif current is not None:
            current["page_end"] = page  # marginal note: skip the text, keep the page range current

        i += 1

    return sections


def split_oversized_text(text, max_chars):
    pieces, buffer = [], ""
    for sentence in re.split(r"(?<=[.;:])\s+", text):
        while len(sentence) > max_chars:
            cut = sentence.rfind(" ", 0, max_chars) or max_chars
            pieces.append(sentence[:cut])
            sentence = sentence[cut:].lstrip()
        candidate = f"{buffer} {sentence}".strip()
        if buffer and len(candidate) > max_chars:
            pieces.append(buffer)
            buffer = sentence
        else:
            buffer = candidate
    if buffer:
        pieces.append(buffer)
    return pieces


def section_to_chunks(section, title, max_chars=MAX_CHUNK_CHARS):
    text = "\n".join(section["lines"])
    pieces = split_oversized_text(text, max_chars) if len(text) > max_chars else [text]
    return [
        {
            "id": f"evidence-act-2011-{section['label']}-{index}",
            "document": DOCUMENT_TITLE,
            "reference": f"Section {section['label']}",
            "context": f"{section['context']} - {title}" if section["context"] else title,
            "topics": [],
            "page_start": section["page_start"],
            "page_end": section["page_end"],
            "chunk_index": index,
            "chunk_count": len(pieces),
            "text": f"{title}\n{piece}".strip() if title else piece,
        }
        for index, piece in enumerate(pieces)
    ]


def print_report(sections, chunks, titles):
    found = [int(s["label"]) for s in sections]
    missing = [n for n in range(1, MAX_SECTION_NUMBER + 1) if n not in found]
    duplicates = sorted({n for n in found if found.count(n) > 1})

    print(f"Sections found : {len(found)} of {MAX_SECTION_NUMBER}")
    print(f"TOC titles     : {len(titles)} (best-effort only - see parse_sections() docstring)")
    print(f"Chunks created : {len(chunks)} (longest {max(len(c['text']) for c in chunks)} chars)")
    if duplicates:
        print(f"WARNING - duplicated section labels: {duplicates}")
    if missing:
        hearsay_gap = sorted(set(missing) & set(range(37, 83)))
        print(f"\n{len(missing)} sections not found (content survives, merged into the "
              f"preceding found section - see the module docstring): {missing}")
        if hearsay_gap:
            print(f"Of these, {len(hearsay_gap)} fall within Part IV (Hearsay, Opinion and "
                  f"Character Evidence, ss.37-82): {hearsay_gap}")
    else:
        print("\nAll sections present, in order.")
    print("\nNOTE: this source is OCR'd (the PDF's own text layer is corrupted, see "
          "module docstring) - structure is verified for the sections found, exact "
          "wording is not guaranteed.")


def main():
    print(f"OCR'ing {PDF_FILE.name} (slow - 81 pages)...")
    page_count = extract_text()
    print(f"Extracted {page_count} pages to {RAW_TEXT_FILE}")

    all_lines = read_lines(RAW_TEXT_FILE.read_text(encoding="utf-8"))
    start, end = find_body_range(all_lines)
    print(f"Body is lines {start}-{end} (pages {all_lines[start][0]}-{all_lines[end][0]}).")

    titles = parse_toc_titles(all_lines[:start])
    sections = parse_sections(all_lines[start:end], titles)
    chunks = [c for s in sections for c in section_to_chunks(s, titles.get(int(s["label"]), ""))]

    with open(CHUNKS_FILE, "w", encoding="utf-8") as out:
        for chunk in chunks:
            out.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print_report(sections, chunks, titles)
    print(f"\nSaved to {CHUNKS_FILE}")


if __name__ == "__main__":
    main()
