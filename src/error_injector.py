import copy
import random
from datetime import datetime

from message_builder import (
    FIELD_SEP, LAB_TESTS, MESSAGE_TYPES, SEGMENT_SEP,
    MessageBuilder, get_field, serialize, set_field,
)

ERROR_TYPES = [
    "missing_required",
    "bad_date_format",
    "invalid_code",
    "segment_order",
    "truncated",
    "bad_delimiter",
    "inconsistent",
    "out_of_range",
]


def is_adt(message_type):
    return message_type.startswith("ADT")


def is_applicable(error_type, message_type):
    """out_of_range needs lab values (OBX), so it exists only in ORU messages."""
    return not (error_type == "out_of_range" and is_adt(message_type))


def segment_indexes(segments, name):
    """Positions of all segments with the given name (OBX can appear several times)."""
    return [i for i, segment in enumerate(segments) if segment[0] == name]


class ErrorInjector:
    def __init__(self, seed=42):
        self.random = random.Random(seed)

    def pick_segment(self, segments, name):
        return self.random.choice(segment_indexes(segments, name))

    @staticmethod
    def label(error_type, segment_name, field_number=None):
        """field_number=None means the error concerns the whole segment."""
        location = f"{segment_name}-{field_number}" if field_number else segment_name
        return {"error_type": error_type, "error_segment": segment_name, "error_field": location}

    def missing_required(self, segments, message_type):
        candidates = [("MSH", 9), ("MSH", 10), ("PID", 3), ("PID", 5), ("PID", 7), ("PID", 8)]
        if is_adt(message_type):
            candidates += [("EVN", 2), ("PV1", 2)]
        else:
            candidates += [("OBR", 4), ("OBX", 3), ("OBX", 5)]
        name, field_number = self.random.choice(candidates)
        set_field(segments[self.pick_segment(segments, name)], field_number, "")
        return self.label("missing_required", name, field_number)

    def bad_date_format(self, segments, message_type):
        # (segment, field, has_time)
        candidates = [("PID", 7, False), ("MSH", 7, True)]
        if is_adt(message_type):
            candidates += [("EVN", 2, True)]
        else:
            candidates += [("OBR", 7, True), ("OBX", 14, True)]
        name, field_number, has_time = self.random.choice(candidates)
        segment = segments[self.pick_segment(segments, name)]
        original = get_field(segment, field_number)
        if has_time:
            moment = datetime.strptime(original, "%Y%m%d%H%M%S")
            wrong_formats = ["%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%d.%m.%Y %H:%M", "%d/%m/%Y"]
        else:
            moment = datetime.strptime(original, "%Y%m%d")
            wrong_formats = ["%Y-%m-%d", "%d/%m/%Y", "%d.%m.%Y", "%m-%d-%Y", "%Y/%m/%d"]
        set_field(segment, field_number, moment.strftime(self.random.choice(wrong_formats)))
        return self.label("bad_date_format", name, field_number)

    def invalid_code(self, segments, message_type):
        candidates = [("PID", 8, ["X", "Male", "1", "MALE"])]
        if is_adt(message_type):
            candidates += [("PV1", 2, ["Z", "IN", "Inpatient", "9"])]
        else:
            candidates += [("OBX", 2, ["NUM", "XX", "N"]), ("OBX", 11, ["Q", "Final", "Z"])]
        name, field_number, bad_values = self.random.choice(candidates)
        set_field(segments[self.pick_segment(segments, name)], field_number,
                  self.random.choice(bad_values))
        return self.label("invalid_code", name, field_number)

    def segment_order(self, segments, message_type):
        if is_adt(message_type):
            pairs = [("EVN", "PID"), ("PID", "PV1"), ("EVN", "PV1")]
        else:
            pairs = [("PID", "OBR"), ("OBR", "OBX")]
        first_name, second_name = self.random.choice(pairs)
        a = segment_indexes(segments, first_name)[0]
        b = segment_indexes(segments, second_name)[0]
        segments[a], segments[b] = segments[b], segments[a]
        return self.label("segment_order", second_name)

    def truncated(self, segments, message_type):
        removed = "PV1" if is_adt(message_type) else "OBX"
        segments[:] = [segment for segment in segments if segment[0] != removed]
        return self.label("truncated", removed)

    def bad_delimiter(self, segments, message_type):
        name = self.random.choice(["PID", "PV1" if is_adt(message_type) else "OBX"])
        index = self.pick_segment(segments, name)
        wrong_separator = self.random.choice([";", ",", "\t"])
        fields = segments[index]
        
        segments[index] = [fields[0] + FIELD_SEP + wrong_separator.join(fields[1:])]
        return self.label("bad_delimiter", name)

    def inconsistent(self, segments, message_type):
        if is_adt(message_type):
            evn = segments[segment_indexes(segments, "EVN")[0]]
            set_field(evn, 1, "A08" if get_field(evn, 1) == "A01" else "A01")
            return self.label("inconsistent", "EVN", 1)
        obx = segments[self.pick_segment(segments, "OBX")]
        if self.random.random() < 0.5:
            set_field(obx, 5, self.random.choice(["positive", "see note", "N/A", "high"]))
            return self.label("inconsistent", "OBX", 5)
        loinc_code = get_field(obx, 3).split("^")[0]
        correct_unit = LAB_TESTS[loinc_code][1]
        wrong_units = sorted({unit for _, unit, _, _ in LAB_TESTS.values()} - {correct_unit})
        set_field(obx, 6, self.random.choice(wrong_units))
        return self.label("inconsistent", "OBX", 6)

    def out_of_range(self, segments, message_type):
        obx = segments[self.pick_segment(segments, "OBX")]
        loinc_code = get_field(obx, 3).split("^")[0]
        high = LAB_TESTS[loinc_code][3]
        value = self.random.choice([-self.random.uniform(1, high),
                                    high * self.random.uniform(5, 20)])
        set_field(obx, 5, f"{value:.0f}")
        return self.label("out_of_range", "OBX", 5)

    def inject(self, segments, message_type, error_type):
        """Return (new_segments, label). The original message is not changed."""
        if not is_applicable(error_type, message_type):
            raise ValueError(f"{error_type} cannot be applied to {message_type}")
        broken = copy.deepcopy(segments)
        label = getattr(self, error_type)(broken, message_type)
        return broken, label

if __name__ == "__main__":
    builder = MessageBuilder(seed=42)
    injector = ErrorInjector(seed=42)
    for error_type in ERROR_TYPES:
        message_type = "ORU^R01" if error_type == "out_of_range" else random.Random(
            error_type).choice(MESSAGE_TYPES)
        valid = builder.build(message_type)
        broken, label = injector.inject(valid, message_type, error_type)
        print(f"===== {error_type} | {message_type} | error at {label['error_field']} =====")
        print(serialize(broken).replace(SEGMENT_SEP, "\n"))
        print()
