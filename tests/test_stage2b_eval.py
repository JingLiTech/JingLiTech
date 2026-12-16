import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import eval_stage2b as evaluator


def box(coords):
    return f"<|box_start|>{coords}<|box_end|>"


class Stage2BEvaluationTests(unittest.TestCase):
    def test_localization_matches_each_reference_at_most_once(self):
        row = dict(group="defect_positive", id="positive", reference=box([0, 0, 10, 10]) + box([4, 0, 14, 10]))
        answer = box([2, 0, 12, 10]) + box([0, 0, 10, 10]) + box([0, 0, 10, 10])
        score = evaluator.score_prediction(row, answer)
        self.assertEqual((score["tp"], score["fp"], score["fn"]), (2, 1, 0))

    def test_good_fabric_and_unusable_box_predictions(self):
        row = dict(group="defect_free", reference=evaluator.NO_DEFECT)
        self.assertEqual(evaluator.score_prediction(row, evaluator.NO_DEFECT),
                         dict(false_alarm=False, exact_no_defect=True, invalid_boxes=0))
        for prediction in (box([1, 2, 3, 4]), box([1, 2, 3, 1001]), "[1,2,3,4]", "<|box_start|>"):
            with self.subTest(prediction=prediction):
                self.assertTrue(evaluator.score_prediction(row, prediction)["false_alarm"])

    def test_japanese_cer_preserves_punctuation_and_normalizes_unicode(self):
        row = dict(group="japanese_ocr", reference="が\n綿100％。")
        result = evaluator.score_prediction(row, "か\u3099\n綿100%。")
        self.assertEqual(result, dict(edits=1, reference_chars=len(row["reference"])))

    def test_sample_is_stable_and_compares_identical_rows(self):
        pairs = [("synth_jdoc_ja_ocr", "日文"), ("lusitano_v2_defect_box", box([0, 0, 10, 10])),
                 ("lusitano_v2_defect_box", evaluator.NO_DEFECT)]
        rows = [dict(id=f"{group}-{i}", source=source, images=[f"{group}-{i}.jpg"],
                     conversations=[dict(role="user", content="<image>\n问题"), dict(role="assistant", content=answer)])
                for group, (source, answer) in enumerate(pairs) for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(evaluator, "PER_GROUP", 2):
            directory = Path(tmp)
            validation = directory / "val.jsonl"
            manifest = directory / "sample.jsonl"
            for row in rows:
                (directory / row["images"][0]).touch()
            validation.write_text(evaluator.jsonl(rows), encoding="utf-8")
            evaluator.prepare_sample(validation, manifest, directory)
            validation.write_text(evaluator.jsonl(reversed(rows)), encoding="utf-8")
            evaluator.prepare_sample(validation, manifest, directory)
            best, last = (directory / name for name in ("best.pth", "last.pth"))
            for path in (best, last):
                path.write_bytes(b"stub")

            def predict(checkpoint, samples, *_):
                return [dict(row, score=evaluator.score_prediction(row, row["reference"] if checkpoint == best else ""))
                        for row in samples]

            args = type("Args", (), dict(best=best, last=last, output_dir=directory / "output"))()
            with patch.object(evaluator, "evaluate_checkpoint", side_effect=predict) as mock_predict, patch("builtins.print"):
                evaluator.compare(args, manifest, directory)
            self.assertEqual(mock_predict.call_args_list[0].args[1], mock_predict.call_args_list[1].args[1])
            report = json.loads((args.output_dir / "comparison.json").read_text())
            self.assertEqual(report["best"]["japanese_ocr"]["cer"], 0)
            self.assertEqual(report["best"]["fabric_localization"]["f1"], 1)
            self.assertEqual(report["last"]["fabric_localization"]["recall"], 0)


if __name__ == "__main__":
    unittest.main()
