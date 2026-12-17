"""
Turns an HL7 message into a dictionary of numeric and categorical features
for the classical ML models (Random Forest, later XGBoost and Isolation Forest).

The features describe the message in a generic way (counts, positions, lengths,
character types, values). They do NOT contain the validator's rules: the model
has to learn from examples which combinations are normal and which are not.

sklearn's DictVectorizer turns the dictionaries into a matrix; string values
(e.g. "pid8=X") automatically become one-hot columns.
"""
import re

SEGMENT_SEP = "\r"
FIELD_SEP = "|"
KNOWN_SEGMENTS = ["MSH", "EVN", "PID", "PV1", "OBR", "OBX"]

# Fields whose content is described with generic text statistics
FIELD_POSITIONS = [
    ("MSH", 7), ("MSH", 9), ("MSH", 10), ("MSH", 12),
    ("EVN", 1), ("EVN", 2),
    ("PID", 3), ("PID", 5), ("PID", 7), ("PID", 8), ("PID", 11),
    ("PV1", 2), ("PV1", 3), ("PV1", 7),
    ("OBR", 4), ("OBR", 7),
]
# Short coded fields: their value itself becomes a categorical feature
CATEGORICAL_FIELDS = [("MSH", 9), ("EVN", 1), ("PID", 8), ("PV1", 2)]

NUMBER = re.compile(r"^-?\d+(\.\d+)?$")


def split_message(message):
    """List of (segment_name, fields, raw_line)."""
    result = []
    for line in message.split(SEGMENT_SEP):
        if line:
            result.append((line[:3], line.split(FIELD_SEP), line))
    return result


def field_value(fields, segment_name, field_number):
    index = field_number - 1 if segment_name == "MSH" else field_number
    return fields[index] if index < len(fields) else ""


def text_stats(prefix, value):
    """Generic description of a string: emptiness, length and character types."""
    length = len(value)
    return {
        f"{prefix}_empty": int(length == 0),
        f"{prefix}_len": length,
        f"{prefix}_digits": sum(c.isdigit() for c in value) / length if length else 0.0,
        f"{prefix}_letters": sum(c.isalpha() for c in value) / length if length else 0.0,
        f"{prefix}_dash": value.count("-"),
        f"{prefix}_slash": value.count("/"),
        f"{prefix}_colon": value.count(":"),
        f"{prefix}_dot": value.count("."),
        f"{prefix}_space": value.count(" "),
        f"{prefix}_components": value.count("^") + 1 if value else 0,
    }


def message_features(message):
    segments = split_message(message)
    names = [name for name, _, _ in segments]
    features = {
        "n_segments": len(segments),
        "n_unknown_segments": sum(name not in KNOWN_SEGMENTS for name in names),
        "count_semicolon": message.count(";"),
        "count_comma": message.count(","),
        "count_tab": message.count("\t"),
        "min_fields_per_segment": min((len(f) for _, f, _ in segments), default=0),
    }

    # Which segments exist, how often, and where they stand
    for name in KNOWN_SEGMENTS:
        features[f"count_{name}"] = names.count(name)
        features[f"position_{name}"] = names.index(name) if name in names else -1
        lengths = [len(fields) for seg, fields, _ in segments if seg == name]
        features[f"fields_{name}"] = min(lengths) if lengths else -1

    # First segment of each kind, for field-level features
    first = {}
    for name, fields, _ in segments:
        first.setdefault(name, fields)

    for name, number in FIELD_POSITIONS:
        value = field_value(first[name], name, number) if name in first else ""
        features.update(text_stats(f"{name}{number}", value))
    for name, number in CATEGORICAL_FIELDS:
        value = field_value(first[name], name, number) if name in first else "<absent>"
        if name == "MSH":
            value = "^".join(value.split("^")[:2])       # e.g. "ADT^A01"
        features[f"{name}{number}_value"] = value or "<empty>"

    # OBX segments (0..n): aggregate over all of them
    obx = [fields for name, fields, _ in segments if name == "OBX"]
    relative_values, non_numeric, empty_values = [], 0, 0
    for fields in obx:
        value = field_value(fields, "OBX", 5)
        reference = field_value(fields, "OBX", 7)
        code = field_value(fields, "OBX", 3).split("^")[0]
        unit = field_value(fields, "OBX", 6)
        features[f"obx_code_unit={code}|{unit}"] = features.get(f"obx_code_unit={code}|{unit}", 0) + 1
        features[f"obx2_value={field_value(fields, 'OBX', 2) or '<empty>'}"] = 1
        features[f"obx11_value={field_value(fields, 'OBX', 11) or '<empty>'}"] = 1
        if value == "":
            empty_values += 1
        elif not NUMBER.match(value):
            non_numeric += 1
        else:
            try:
                low, high = (float(x) for x in reference.split("-"))
                # 0 = lower limit, 1 = upper limit of the reference range
                relative_values.append((float(value) - low) / (high - low))
            except ValueError:
                pass
        for prefix, number in (("OBX14", 14), ("OBX3", 3)):
            stats = text_stats(prefix, field_value(fields, "OBX", number))
            for key, stat in stats.items():          # keep the "worst" OBX
                features[key] = max(features.get(key, stat), stat)
    features["obx_empty_values"] = empty_values
    features["obx_non_numeric_values"] = non_numeric
    features["obx_relative_min"] = min(relative_values) if relative_values else 0.5
    features["obx_relative_max"] = max(relative_values) if relative_values else 0.5
    return features
