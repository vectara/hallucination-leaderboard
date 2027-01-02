"""Verify that only date groups with a measurable hallucination rate are saved."""

import json

from src.data_model import BasicLLMConfig, BasicSummary, EvalConfig
from src.pipeline.aggregate import MODEL_REGISTRY, aggregate_judgments


def test_skip_date_groups_without_valid_summaries(tmp_path, monkeypatch):
    monkeypatch.setitem(MODEL_REGISTRY, "offline", {"summary_class": BasicSummary})
    model = BasicLLMConfig(company="offline", model_name="example")
    config = EvalConfig(
        eval_name="aggregation",
        eval_date="2026-11-02",
        hhem_version="2.3-API",
        output_dir=str(tmp_path),
        common_LLM_config=BasicLLMConfig(),
        per_LLM_configs=[model],
    )
    output = tmp_path / model.company / model.model_name
    output.mkdir(parents=True)
    with (
        (output / config.summary_file).open("w") as summaries,
        (output / config.judgment_file).open("w") as judgments,
    ):
        for uid, day, valid in [
            ("zero", "2026-10-31", False),
            ("one", "2026-11-01", True),
            ("two", "2026-11-01", False),
            ("three", "2026-11-02", False),
        ]:
            summary = {
                "summary_uid": uid,
                "summary_date": day,
                "date_code": model.date_code,
            }
            judgment = {
                "summary_uid": uid,
                "judgment_date": day,
                "hhem_version": config.hhem_version,
                "is_valid": valid,
                "hhem_score": 0.1,
                "word_count": 7 if valid else 0,
            }
            print(json.dumps(summary), file=summaries)
            print(json.dumps(judgment), file=judgments)

    aggregate_judgments(config)

    rows = (output / config.stats_file).read_text().splitlines()
    assert len(rows) == 1
    stats = json.loads(rows[0])
    assert stats["summary_date"] == "2026-11-01"
    assert stats["hallucination_rate"] == 100.0
    assert stats["answer_rate"] == 50.0
    assert stats["avg_word_count"] == 7
