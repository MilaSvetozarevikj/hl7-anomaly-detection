"""
Rule-based HL7 validator: the baseline that the ML models are compared against.

It checks what a typical conformance profile checks (like HAPI validation):
    1. delimiters      - every segment uses "|" as field separator
    2. structure       - required segments are present and in the right order
    3. required fields - required fields are not empty
    4. data types      - dates are YYYYMMDD / YYYYMMDDHHMMSS, OBX-5 is numeric when OBX-2 = NM
    5. code tables     - coded fields contain only allowed values

On purpose it does NOT check semantic rules that a conformance profile does not
contain (does EVN-1 match MSH-9? does the unit fit the lab test? is the value
physiologically possible?). Those are exactly the errors where we want to see
whether machine learning can find what a standard validator misses.

Run on the test split:
    python src/rule_validator.py
"""
import re
from collections import Counter

import pandas as pd

SEGMENT_SEP = "\r"
FIELD_SEP = "|"

# Expected segment order per message type ("OBX+" = one or more OBX segments)
STRUCTURE = {
    "ADT": ["MSH", "EVN", "PID", "PV1"],
    "ORU": ["MSH", "PID", "OBR", "OBX+"],
}

# (segment, field) that must not be empty
REQUIRED_FIELDS = {
    "MSH": [7, 9, 10, 11, 12],
    "EVN": [2],
    "PID": [3, 5],
    "PV1": [2],
    "OBR": [4],
    "OBX": [2, 3, 11],
}

DATE_FIELDS = {("PID", 7): "%Y%m%d"}
TIMESTAMP_FIELDS = [("MSH", 7), ("EVN", 2), ("OBR", 7), ("OBX", 14)]

CODE_TABLES = {
    ("PID", 8): {"M", "F", "O", "U"},          # HL7 table 0001 (administrative sex)
    ("PV1", 2): {"I", "O", "E", "P", "R", "B"},  # HL7 table 0004 (patient class)
    ("OBX", 2): {"NM", "ST", "TX", "CE", "CWE", "SN", "DT", "TS"},  # value types
    ("OBX", 11): {"F", "P", "C", "R", "X", "D", "I"},  # observation result status
}

DATE_PATTERN = re.compile(r"^\d{8}$")
TIMESTAMP_PATTERN = re.compile(r"^\d{14}$")
NUMBER_PATTERN = re.compile(r"^-?\d+(\.\d+)?$")


def field_value(fields, segment_name, field_number):
    index = field_number - 1 if segment_name == "MSH" else field_number
    return fields[index] if index < len(fields) else ""


def validate(message):
    """
    Return a list of problems as (rule, location), e.g. ("required_field", "PID-3").
    An empty list means the message is valid according to the rules.
    """
    problems = []
    lines = [line for line in message.split(SEGMENT_SEP) if line]

    # 1. Delimiters: a segment name must be followed directly by "|"
    segments = []
    for line in lines:
        name = line[:3]
        if len(line) > 3 and line[3] != FIELD_SEP:
            problems.append(("delimiter", name))
            continue
        fields = line.split(FIELD_SEP)
        # A segment with very few "|" but other separators inside is broken
        if len(fields) < 4 and any(sep in line for sep in (";", ",", "\t")):
            problems.append(("delimiter", name))
            continue
        if any(sep in line[4:] for sep in (";", "\t")) and len(fields) < 6:
            problems.append(("delimiter", name))
            continue
        segments.append(fields)

    names = [fields[0] for fields in segments]
    if not names or names[0] != "MSH":
        problems.append(("structure", names[0] if names else "MSH"))
        return problems

    message_family = field_value(segments[0], "MSH", 9).split("^")[0]
    expected = STRUCTURE.get(message_family)

    # 2. Structure: required segments present and in order
    if expected:
        compact = []                       # collapse repeated OBX into one "OBX+"
        for name in names:
            if name == "OBX" and compact and compact[-1] == "OBX+":
                continue
            compact.append("OBX+" if name == "OBX" else name)
        for required in expected:
            if required not in compact and required.rstrip("+") not in [
                    p[1] for p in problems if p[0] == "delimiter"]:
                problems.append(("missing_segment", required.rstrip("+")))
        present = [name for name in compact if name in expected]
        expected_order = [name for name in expected if name in present]
        if present != expected_order:
            # report the first segment that appears earlier than it should
            for got, want in zip(present, expected_order):
                if got != want:
                    problems.append(("segment_order", got.rstrip("+")))
                    break

    # 3-5. Field-level checks
    for fields in segments:
        name = fields[0]
        for field_number in REQUIRED_FIELDS.get(name, []):
            if field_value(fields, name, field_number) == "":
                problems.append(("required_field", f"{name}-{field_number}"))
        for (seg, field_number), _ in DATE_FIELDS.items():
            value = field_value(fields, name, field_number) if seg == name else ""
            if value and not DATE_PATTERN.match(value):
                problems.append(("date_format", f"{name}-{field_number}"))
        for seg, field_number in TIMESTAMP_FIELDS:
            value = field_value(fields, name, field_number) if seg == name else ""
            if value and not TIMESTAMP_PATTERN.match(value):
                problems.append(("date_format", f"{name}-{field_number}"))
        for (seg, field_number), allowed in CODE_TABLES.items():
            value = field_value(fields, name, field_number) if seg == name else ""
            if value and value not in allowed:
                problems.append(("code_table", f"{name}-{field_number}"))
        if name == "OBX" and field_value(fields, "OBX", 2) == "NM":
            value = field_value(fields, "OBX", 5)
            if value and not NUMBER_PATTERN.match(value):
                problems.append(("data_type", "OBX-5"))
    return problems


def predict(messages):
    """Label 1 if the validator finds any problem; location = first problem found."""
    labels, locations = [], []
    for message in messages:
        problems = validate(message)
        labels.append(int(bool(problems)))
        locations.append(problems[0][1] if problems else "")
    return labels, locations


if __name__ == "__main__":
    data = pd.read_csv("data/hl7_dataset.csv", keep_default_na=False)
    test = data[data.split == "test"]
    predicted, locations = predict(test.message)
    test = test.assign(predicted=predicted, predicted_location=locations)

    valid = test[test.label == 0]
    print(f"False alarms on valid messages: {valid.predicted.sum()} of {len(valid)}")
    print("\nDetected per error type:")
    for error_type, group in test[test.label == 1].groupby("error_type"):
        detected = group.predicted.sum()
        print(f"  {error_type:<18} {detected:>3} / {len(group):<3} ({detected / len(group):.0%})")
    found = test[(test.label == 1) & (test.predicted == 1)]
    correct = (found.predicted_location == found.error_field).sum()
    print(f"\nCorrect location for detected errors: {correct} / {len(found)}")
    print(Counter(found[found.predicted_location != found.error_field].error_type))
