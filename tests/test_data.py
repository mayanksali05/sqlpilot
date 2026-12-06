import json

import pytest

from eval.run_bird import load_items, split_items


def _write(tmp_path, items):
    path = tmp_path / "q.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


def _q(qid, question="How many schools?"):
    return {"question_id": qid, "db_id": "school", "difficulty": "simple",
            "question": question, "evidence": "", "SQL": "SELECT COUNT(*) FROM schools"}


def test_exact_duplicates_are_dropped_and_cannot_cross_the_split(tmp_path):
    # mirrors the real file: ids 137 and 138 each appear twice, word for word
    items = [_q(i, f"question {i}") for i in range(150)]
    items += [_q(137, "question 137"), _q(138, "question 138")]
    loaded = load_items(_write(tmp_path, items))
    assert len(loaded) == 150
    dev = {str(i["question_id"]) for i in split_items(loaded, "dev")}
    test = {str(i["question_id"]) for i in split_items(loaded, "test")}
    assert not dev & test
    assert len(dev) + len(test) == 150


def test_same_id_with_different_content_raises(tmp_path):
    path = _write(tmp_path, [_q(1, "first"), _q(1, "second")])
    with pytest.raises(ValueError, match="question_id used by different questions: 1"):
        load_items(path)
