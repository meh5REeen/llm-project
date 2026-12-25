import json
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from sft.check_cpt_overlap import scan
from ratio_plan import plan


class Checks(unittest.TestCase):
    def test_shared_blocks_and_short_rows(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"mixed_cpt").mkdir()
            (root/"sft/final").mkdir(parents=True)
            text=" ".join(str(i) for i in range(128))
            def write(name, records):
                (root/name).write_text("".join(json.dumps(r)+"\n" for r in records))
            write("mixed_cpt/train.jsonl",[{"text":"start "+text+" end"}]*2)
            write("mixed_cpt/val.jsonl",[{"text":text},{"text":"abc xyz"}])
            write("mixed_cpt/test.jsonl",[{"text":"abc xyz"}])
            write("sft/final/test.jsonl",[{"messages":[{"content":"start"},{"content":"0 1"}]}])
            write("sft/final/val.jsonl",[{"messages":[{"content":"start"},{"content":"unseen"}]}])
            flags=scan(root)["flagged"]
            self.assertEqual(flags,[["cpt","test",1,1,1],["cpt","val",1,4,4],["sft","test",1,1,1]])

    def test_ratio_boundaries(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            src=root/"rows"
            src.write_text("".join(json.dumps({"language":l,"tokens":90})+"\n" for l in ("en","ur")))
            plan(src,root/"ok",100,[25],42)
            self.assertIn("1,en,25",(root/"ok/75_25.csv").read_text())
            for budget,pct in [(100,31),(200,25)]:
                with self.assertRaises(ValueError):
                    plan(src,root/"fail",budget,[pct],42)


if __name__=="__main__":
    unittest.main()
