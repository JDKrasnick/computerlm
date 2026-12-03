import unittest
from copy import deepcopy

from stage3_three.chunk_readiness import assess, confirmed


def scoped_row(choice=0, *, single=False):
    expected = f"Label {choice}"
    plan = ["Confirm selection"] if single else ["Select label", "Confirm selection"]
    actions = [["done"]] * len(plan)
    return dict(expected=expected, goal=expected, initial="synthetic reset", writes=[expected],
                plan=plan, actions=actions, error=None, success=True, correct_steps=True,
                observations=([] if single else ["Selected: " + expected]) + ["Confirmed: " + expected],
                states=[dict(plan=plan, goal=goal, active_index=i, bindings={},
                             last_receipt=actions[i - 1] if i else None)
                        for i, goal in enumerate(plan)])


class ChunkReadinessTests(unittest.TestCase):
    def test_reference_and_legacy_receipts(self):
        self.assertTrue(confirmed(scoped_row()))
        self.assertTrue(confirmed(scoped_row(single=True)))
        legacy = scoped_row(single=True)
        for field in ("plan", "states", "correct_steps"):
            del legacy[field]
        self.assertTrue(confirmed(legacy))

    def test_false_intermediate_done_counts_as_failed_workflow(self):
        refs = [dict(scoped_row(choice), family=family, seed=seed, choice=choice)
                for family in "abc" for seed in range(4) for choice in range(2)]
        rows = deepcopy(refs)
        rows[0].update(observations=["Selected: Other", "Confirmed: Label 0"],
                       correct_steps=False, success=False)
        report = dict(source="seal", hashes=[("model", "digest")],
                      results=dict(reference=refs, model=rows))
        retention = dict(checkpoint="digest",
                         ordered=dict(cases=[dict(mode="a", seed=i, verified=True) for i in range(48)]),
                         broad=dict(workflows=[dict(episode=i, success=True) for i in range(108)],
                                    two_goal_workflows=[dict(seed=i, verified=True) for i in range(12)]))
        result = assess("model", "digest", report, retention, "seal")
        self.assertEqual((result["verified"], result["pairs"]), (23, 11))
        for field in ("correct_steps", "success"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                confirmed(dict(rows[0], **{field: True}))

    def test_trailing_state_on_failed_prediction(self):
        row = scoped_row()
        row.update(actions=row["actions"][:1], observations=row["observations"][:1],
                   error="prediction failed", success=False)
        self.assertFalse(confirmed(row))

    def test_reference_grade_and_state_must_match_trace(self):
        with self.assertRaises(ValueError):
            confirmed(dict(scoped_row(), success=False))
        row = scoped_row()
        row["states"][1]["active_index"] = 0
        with self.assertRaises(ValueError):
            confirmed(row)
