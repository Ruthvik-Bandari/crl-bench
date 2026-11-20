"""Gold-input T2/T3 items: ``#g<idx>`` ids, built exactly like the model-segmented ``#d`` items."""

from __future__ import annotations

from crl_bench.runs.runner import (
    BatchItem,
    deficiency_item,
    gold_item_id,
    gold_items,
    model_item_id,
)
from crl_bench.schemas import Category, CharSpan, GoldDeficiency, GoldLetter

TEXT = "Alpha deficiency one. Beta deficiency two. Gamma deficiency three."


def _letter(letter_id: str, quotes: list[str]) -> GoldLetter:
    defs = []
    for q in quotes:
        s = TEXT.index(q)
        defs.append(
            GoldDeficiency(
                span=CharSpan(start=s, end=s + len(q)),
                quote=q,
                primary_category=Category.PRODUCT_QUALITY,
            )
        )
    return GoldLetter(letter_id=letter_id, text_sha256="0" * 64, annotator="A1", deficiencies=defs)


def test_gold_items_use_g_ids_1_based_in_gold_order() -> None:
    golds = [
        _letter("crl-x", ["Beta deficiency two.", "Alpha deficiency one."]),
        _letter("crl-y", ["Gamma deficiency three."]),
    ]
    items = gold_items(golds)
    assert [i.item_id for i in items] == ["crl-x#g1", "crl-x#g2", "crl-y#g1"]
    assert items[0].fields == {"deficiency_text": "Beta deficiency two."}  # gold order, not text


def test_gold_fields_equal_model_segmented_fields() -> None:
    quote = "Alpha deficiency one."
    gold_item = gold_items([_letter("crl-x", [quote])])[0]
    model_item = deficiency_item(model_item_id("crl-x", 1), quote)
    assert gold_item.fields == model_item.fields
    assert gold_item == BatchItem("crl-x#g1", model_item.fields)


def test_g_ids_never_collide_with_d_ids() -> None:
    letters = [f"crl-{n}" for n in ("a", "b", "nda210605")]
    d_ids = {model_item_id(lid, i) for lid in letters for i in range(1, 30)}
    g_ids = {gold_item_id(lid, i) for lid in letters for i in range(1, 30)}
    t1_ids = set(letters)
    assert not d_ids & g_ids
    assert not d_ids & t1_ids
    assert not g_ids & t1_ids
    assert all("#g" in i for i in g_ids)
    assert all("#d" in i for i in d_ids)
