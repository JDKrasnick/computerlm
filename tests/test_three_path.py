import unittest
from dataclasses import asdict

from stage3a.schema import Action
from stage3_three.plan import Condition, Grounding, Plan, PlanCursor, Step
from stage3_three.supervision import TeacherStep, TransitionReview, align, planner_example


class GuardedPlanTests(unittest.TestCase):
    def setUp(self):
        self.click = Step("click", "Settings", Condition("account", "personal"),
                          Condition("settings_visible", True))
        self.confirm = Step("click", "Confirm", Condition("settings_visible", True),
                            Condition("saved", True))
        self.plan = Plan("goal", "episode:0", (self.click, self.confirm))

    def test_provenance_guard_and_single_action_in_flight(self):
        with self.assertRaises(ValueError):
            PlanCursor(self.plan, "goal", "episode:other", {})
        cursor = PlanCursor(self.plan, "goal", "episode:0", {})
        good = {"account": "personal", "unrelated_notice": True}
        move = Grounding("act", "click", 0.5, 0.5)
        self.assertEqual(cursor.poll("goal", "episode:1", good), ("ground", self.click))
        cursor.issue("goal", "episode:1", good, move)
        with self.assertRaises(ValueError):
            cursor.issue("goal", "episode:1", good, move)
        self.assertEqual(cursor.poll("goal", "episode:2", good, settled=False)[0], "wait")
        self.assertEqual(cursor.poll("goal", "episode:3", {"settings_visible": True}),
                         ("ground", self.confirm))
        cursor.issue("goal", "episode:3", {"settings_visible": True}, move)
        self.assertEqual(cursor.poll("goal", "episode:4", {"saved": True})[0], "complete")

    def test_incompatible_and_unobservable_conditions(self):
        cursor = PlanCursor(self.plan, "goal", "episode:0", {})
        self.assertEqual(cursor.poll("goal", "episode:1", {})[0], "replan")
        self.assertEqual(cursor.poll("goal", "episode:2", {"account": "personal"})[0], "replan")
        self.assertFalse(Condition("exists", False).matches({}))
        self.assertFalse(Condition("exists", True).matches({"exists": 1}))

    def test_plan_validation_and_exact_value(self):
        step = Step("type", "Name", Condition("focused", True),
                    Condition("entered", True), "requested")
        plan = Plan("goal", "episode:0", (step,))
        with self.assertRaises(ValueError):
            PlanCursor(plan, "goal", "episode:0", {})
        cursor = PlanCursor(plan, "goal", "episode:0", {"requested": "Zoë 李"})
        with self.assertRaises(ValueError):
            cursor.issue("goal", "episode:0", {"focused": True},
                         Grounding("act", "type", value_ref="other"))
        payload = asdict(plan)
        payload["steps"] = list(payload["steps"])
        self.assertEqual(Plan.from_record(payload), plan)
        with self.assertRaises(ValueError):
            Plan("goal", "episode:0", (step,) * 4)

    def test_reviewed_supervision_does_not_expose_future_frame(self):
        episode = {"id": "episode", "goal": "Open settings", "source": {},
                   "transitions": [{"before": 0, "after": 1, "action": "fixture"}]}
        target = Action("act", "click")  # Ambiguous point stays masked.
        reviewed = TransitionReview("episode", 0, 1, target, "changed", "complete")
        item = align(episode, TeacherStep("episode", 0, 0, self.click), reviewed, {})
        self.assertEqual(item["input"]["observation"], 0)
        self.assertIsNone(item["target"]["action"]["x"])
        self.assertEqual(item["review_observation"], 1)
        with self.assertRaises(ValueError):
            align(episode, TeacherStep("episode", 0, 1, self.click), reviewed, {})
        record = asdict(self.plan)
        record["steps"] = list(record["steps"])
        self.assertEqual(planner_example(episode, 0, record, "goal", {})["input"]["observation"], 0)
        record["source_observation_id"] = "episode:1"
        with self.assertRaises(ValueError):
            planner_example(episode, 0, record, "goal", {})


if __name__ == "__main__":
    unittest.main()
