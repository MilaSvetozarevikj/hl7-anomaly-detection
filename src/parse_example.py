"""Print every field of an HL7 v2 message together with its HL7 position (e.g. PID-5)."""
import sys
from pathlib import Path

FIELD_SEP = "|"
COMPONENT_SEP = "^"


def parse_message(text):
    """Split a message into segments, and every segment into fields."""
    lines = text.replace("\r\n", "\r").replace("\n", "\r").split("\r")
    return [line.split(FIELD_SEP) for line in lines if line.strip()]


def field_position(segment_name, index):
    """In MSH the field separator itself is MSH-1, so every field shifts by one."""
    return index + 1 if segment_name == "MSH" else index


def print_message(segments):
    for fields in segments:
        name = fields[0]
        print(f"\n=== {name} ===")
        if name == "MSH":
            print("MSH-1: |")
        for index, value in enumerate(fields[1:], start=1):
            if value == "":
                continue
            position = field_position(name, index)
            print(f"{name}-{position}: {value}")
            is_encoding_field = name == "MSH" and position == 2
            if COMPONENT_SEP in value and not is_encoding_field:
                for number, component in enumerate(value.split(COMPONENT_SEP), start=1):
                    if component:
                        print(f"    {name}-{position}.{number}: {component}")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/samples/adt_a01.hl7")
    print_message(parse_message(path.read_text(encoding="utf-8")))
