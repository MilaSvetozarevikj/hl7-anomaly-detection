"""
Builds valid, synthetic HL7 v2.5 messages.

Supported message types:
    ADT^A01  - patient admission
    ADT^A08  - patient information update
    ORU^R01  - laboratory results

All patient data is fake (generated with Faker). No real patient data is used.

Run the demo:
    python src/message_builder.py
"""
import random
from datetime import date, datetime, timedelta

from faker import Faker

SEGMENT_SEP = "\r"
FIELD_SEP = "|"
ENCODING_CHARS = "^~\\&"

SEX_CODES = ["M", "F"]
PATIENT_CLASSES = ["I", "O", "E"]
WARDS = ["CARD", "NEURO", "SURG", "INT", "PED", "ER"]

LAB_TESTS = {
    "2345-7": ("Glucose", "mg/dL", 70, 140),
    "718-7": ("Hemoglobin", "g/dL", 11.5, 17.5),
    "2160-0": ("Creatinine", "mg/dL", 0.6, 1.3),
    "2951-2": ("Sodium", "mmol/L", 135, 145),
    "2823-3": ("Potassium", "mmol/L", 3.5, 5.1),
    "8867-4": ("Heart rate", "/min", 55, 100),
    "8480-6": ("Systolic blood pressure", "mm[Hg]", 100, 140),
}

MESSAGE_TYPES = ["ADT^A01", "ADT^A08", "ORU^R01"]

# Fixed date ranges. Faker's defaults depend on today's date ("now"),
# which would give a different dataset every day even with the same seed.
MESSAGE_PERIOD_START = datetime(2025, 1, 1)
MESSAGE_PERIOD_END = datetime(2026, 12, 1)
BIRTH_DATE_START = date(1930, 1, 1)
BIRTH_DATE_END = date(2026, 1, 1)

def field_index(segment_name, field_number):
    """
    Convert an HL7 field number (e.g. PID-5) into a list index.

    In MSH, the "|" right after "MSH" is itself MSH-1, so MSH-2 is stored
    at index 1. For every other segment, field N is stored at index N.
    """
    return field_number - 1 if segment_name == "MSH" else field_number


def make_segment(name, fields):
    """Create a segment from a dict {field_number: value}. Missing fields stay empty."""
    segment = [name]
    for field_number, value in fields.items():
        index = field_index(name, field_number)
        while len(segment) <= index:
            segment.append("")
        segment[index] = value
    return segment


def get_field(segment, field_number):
    index = field_index(segment[0], field_number)
    return segment[index] if index < len(segment) else ""


def set_field(segment, field_number, value):
    index = field_index(segment[0], field_number)
    while len(segment) <= index:
        segment.append("")
    segment[index] = value


def serialize(segments):
    """Join segments into one HL7 message string."""
    return SEGMENT_SEP.join(FIELD_SEP.join(segment) for segment in segments)


def hl7_timestamp(moment):
    return moment.strftime("%Y%m%d%H%M%S")      # YYYYMMDDHHMMSS


def hl7_date(day):
    return day.strftime("%Y%m%d")               # YYYYMMDD


class MessageBuilder:
    """Builds valid HL7 messages. The same seed always gives the same messages."""

    def __init__(self, seed=42):
        self.random = random.Random(seed)
        self.fake = Faker("en_US")
        self.fake.seed_instance(seed)
        self.message_counter = 0


    def new_patient(self):
        sex = self.random.choice(SEX_CODES)
        given_name = self.fake.first_name_male() if sex == "M" else self.fake.first_name_female()
        return {
            "mrn": f"MRN{self.random.randint(1_000_000, 9_999_999)}",
            "family_name": self.fake.last_name(),
            "given_name": given_name,
            "birth_date": self.fake.date_between(start_date=BIRTH_DATE_START, end_date=BIRTH_DATE_END),
            "sex": sex,
            "street": self.fake.street_address(),
            "city": self.fake.city(),
            "zip_code": self.fake.postcode(),
            "phone": self.fake.numerify("(###)###-####"),
        }

    def msh(self, message_code, trigger_event, sent_at):
        self.message_counter += 1
        return make_segment("MSH", {
            2: ENCODING_CHARS,
            3: "HIS",                      # sending application
            4: "GENHOSP",                  # sending facility
            5: "LIS",                      # receiving application
            6: "GENHOSP",                  # receiving facility
            7: hl7_timestamp(sent_at),     # date/time of message
            9: f"{message_code}^{trigger_event}^{message_code}_{trigger_event}",
            10: f"MSG{self.message_counter:06d}",  # message control ID
            11: "P",                       # processing ID: production
            12: "2.5",                     # HL7 version
        })

    def evn(self, trigger_event, occurred_at):
        return make_segment("EVN", {1: trigger_event, 2: hl7_timestamp(occurred_at)})

    def pid(self, patient):
        return make_segment("PID", {
            1: "1",
            3: f"{patient['mrn']}^^^GENHOSP^MR",
            5: f"{patient['family_name']}^{patient['given_name']}",
            7: hl7_date(patient["birth_date"]),
            8: patient["sex"],
            11: f"{patient['street']}^^{patient['city']}^^{patient['zip_code']}",
            13: patient["phone"],
        })

    def pv1(self):
        r = self.random
        return make_segment("PV1", {
            1: "1",
            2: r.choice(PATIENT_CLASSES),
            3: f"{r.choice(WARDS)}^{r.randint(100, 499)}^{r.randint(1, 4)}",   # ward^room^bed
            7: f"{r.randint(1000, 9999)}^{self.fake.last_name()}^{self.fake.first_name()}^^^DR",
            19: f"V{r.randint(1_000_000, 9_999_999)}",                       # visit number
        })

    def obr(self, observed_at):
        r = self.random
        return make_segment("OBR", {
            1: "1",
            2: f"ORD{r.randint(100_000, 999_999)}",
            3: f"FIL{r.randint(100_000, 999_999)}",
            4: "24323-8^Comprehensive metabolic panel^LN",
            7: hl7_timestamp(observed_at),
            25: "F",                                 
        })

    def obx(self, set_id, loinc_code, observed_at):
        name, unit, low, high = LAB_TESTS[loinc_code]
        # 80% normal values, 20% slightly outside the normal range
        if self.random.random() < 0.8:
            value = self.random.uniform(low, high)
        else:
            value = self.random.choice([self.random.uniform(low * 0.7, low),
                                        self.random.uniform(high, high * 1.4)])
        value_text = f"{value:.0f}" if high >= 50 else f"{value:.1f}"
        # The abnormal flag is computed from the rounded value, so it always matches OBX-5
        rounded = float(value_text)
        flag = "L" if rounded < low else "H" if rounded > high else "N"
        return make_segment("OBX", {
            1: str(set_id),
            2: "NM",                                   
            3: f"{loinc_code}^{name}^LN",
            5: value_text,
            6: unit,
            7: f"{low}-{high}",                       
            8: flag,
            11: "F",                                 
            14: hl7_timestamp(observed_at),
        })

    def build_adt(self, trigger_event):
        sent_at = self.fake.date_time_between(start_date=MESSAGE_PERIOD_START, end_date=MESSAGE_PERIOD_END)
        patient = self.new_patient()
        return [
            self.msh("ADT", trigger_event, sent_at),
            self.evn(trigger_event, sent_at),
            self.pid(patient),
            self.pv1(),
        ]

    def build_oru(self):
        sent_at = self.fake.date_time_between(start_date=MESSAGE_PERIOD_START, end_date=MESSAGE_PERIOD_END)
        observed_at = sent_at - timedelta(minutes=self.random.randint(10, 600))
        patient = self.new_patient()
        segments = [
            self.msh("ORU", "R01", sent_at),
            self.pid(patient),
            self.obr(observed_at),
        ]
        tests = self.random.sample(list(LAB_TESTS), k=self.random.randint(2, 5))
        for set_id, loinc_code in enumerate(tests, start=1):
            segments.append(self.obx(set_id, loinc_code, observed_at))
        return segments

    def build(self, message_type):
        """Return a valid message as a list of segments."""
        if message_type == "ADT^A01":
            return self.build_adt("A01")
        if message_type == "ADT^A08":
            return self.build_adt("A08")
        if message_type == "ORU^R01":
            return self.build_oru()
        raise ValueError(f"Unknown message type: {message_type}")


if __name__ == "__main__":
    builder = MessageBuilder(seed=42)
    for message_type in MESSAGE_TYPES:
        segments = builder.build(message_type)
        print(f"===== {message_type} =====")
        print(serialize(segments).replace(SEGMENT_SEP, "\n"))
        print()
