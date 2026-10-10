"""The Label Studio config matches the codebook and the names the export/import code uses."""

import xml.etree.ElementTree as ET
from pathlib import Path

from crl_bench.annotation import tasks
from crl_bench.schemas import Category

CONFIG = Path(__file__).resolve().parents[2] / "annotation" / "labelstudio" / "config.xml"
root = ET.fromstring(CONFIG.read_text("utf-8"))  # noqa: S314 (our own committed file)


def choices(name: str) -> ET.Element:
    (el,) = [e for e in root.iter("Choices") if e.get("name") == name]
    return el


def test_category_choices_equal_the_enum_in_order() -> None:
    expected = [c.value for c in Category]
    for name in (tasks.PRIMARY, tasks.SECONDARY):
        assert [c.get("value") for c in choices(name).iter("Choice")] == expected


def test_labels_are_deficiency_and_fda_request_only() -> None:
    (labels,) = root.iter("Labels")
    assert [lab.get("value") for lab in labels] == ["DEFICIENCY", "FDA_REQUEST"]
    assert labels.get("name") == tasks.LABELS


def test_per_region_fields() -> None:
    prim, sec, unread = (choices(n) for n in (tasks.PRIMARY, tasks.SECONDARY, tasks.UNREADABLE))
    assert prim.get("perRegion") == "true"
    assert prim.get("choice") == "single"
    assert prim.get("required") == "true"
    assert sec.get("required") is None
    assert sec.get("choice") == "single"
    assert sec.get("perRegion") == "true"
    assert unread.get("perRegion") == "true"
    assert unread.get("choice") == "multiple"
    assert [c.get("value") for c in unread.iter("Choice")] == ["UNREADABLE"]
    areas = {e.get("name"): e for e in root.iter("TextArea")}
    assert areas[tasks.REFERENCES].get("perRegion") == "true"
    assert areas[tasks.REFERENCES].get("maxSubmissions") == "3"
    assert areas[tasks.NOTE].get("perRegion") == "true"
    assert areas[tasks.ABSTAIN].get("perRegion") is None  # letter level


def test_relation_and_task_text_field() -> None:
    assert [r.get("value") for r in root.iter("Relation")] == ["request_of"]
    (text,) = root.iter("Text")
    assert text.get("name") == tasks.TO_NAME
    assert text.get("value") == "$text"
    assert all(e.get("toName") == tasks.TO_NAME for e in root.iter() if e.get("toName"))
