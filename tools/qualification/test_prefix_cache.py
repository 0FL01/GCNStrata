import copy
import unittest

from tools.qualification.prefix_cache import cpu_render_request, native_frame, turn_boundary, verify_continuation


def fixture(reused=40000):
    # A previous prompt's last assistant header starts at token 40000.
    previous = [10] * 40000 + [248045, 42, 43]
    current = previous + [20] * 1997
    fresh = len(current) - reused
    log = (f"2026-12-11T08:54:00Z strata trace: pp4 prefix prompt={len(current)} live_lcp=40003 "
           f"matched_park_lcp=-1 active_resume={reused} parked_resume=0\n"
           "strata trace: checkpoint at 41995: sync 0.1 ms, save 9.0 ms (4 stage(s))\n"
           f"strata serve: prompt {len(current)} tokens = {reused} reused + {fresh} read in 810 ms "
           "(2469.1 tok/s), 32 generated in 280 ms (114.3 tok/s), drafts accepted 20 of 40, 4 checkpoints\n")
    response = {"usage": {"prompt_tokens": len(current), "prompt_tokens_details": {"cached_tokens": reused}},
                "timings": {"cache_n": reused, "prompt_n": fresh, "predicted_n": 32}}
    observed = {"fresh_tokens": fresh, "reused_tokens": reused, "prefill_ms": 809.8, "decode_ms": 280.2,
                "engine_generated": 32}
    return previous, current, response, observed, native_frame(log)


class PrefixRegression(unittest.TestCase):
    def test_long_append_and_real_summary_rounding(self):
        result = verify_continuation(*fixture())
        self.assertTrue(result["qualifying_long_continuation"])
        self.assertEqual(result["previous_turn_checkpoint"], 40000)
        self.assertEqual(result["input_lcp"], 40003)
        self.assertIsNone(result["first_input_divergence"])
        self.assertEqual(result["native"]["saved_checkpoints"][0]["tokens"], 41995)

    def test_production_cold_reprefill_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "checkpoint was lost"):
            verify_continuation(*fixture(reused=0))

    def test_nonzero_but_inadequate_prefix_does_not_pass(self):
        with self.assertRaisesRegex(ValueError, "checkpoint was lost"):
            verify_continuation(*fixture(reused=32768))

    def test_http_cached_tokens_cannot_disagree_with_native(self):
        data = fixture()
        data[2]["usage"]["prompt_tokens_details"]["cached_tokens"] = 0
        with self.assertRaisesRegex(ValueError, "accounting mismatch"):
            verify_continuation(*data)

    def test_wrong_checkpoint_decision_cannot_pass_good_http_counters(self):
        data = fixture()
        data[4]["active_resume"] = 32768
        with self.assertRaisesRegex(ValueError, "selected checkpoint"):
            verify_continuation(*data)

    def test_renderer_rewrite_is_localized_and_not_a_long_append_pass(self):
        data = fixture()
        data[1][200] = 77
        result = verify_continuation(*data)
        self.assertEqual(result["first_input_divergence"], 200)
        self.assertFalse(result["qualifying_long_continuation"])

    def test_live_tip_can_extend_past_previous_input_lcp(self):
        data = fixture(reused=40500)
        data[4]["live_lcp"] = 40500
        self.assertTrue(verify_continuation(*data)["qualifying_long_continuation"])

    def test_cold_first_request_is_allowed_but_not_qualified_continuation(self):
        data = list(fixture(reused=0))
        data[0] = None
        self.assertFalse(verify_continuation(*data)["qualifying_long_continuation"])

    def test_tail_effort_turn_is_not_in_reusable_checkpoint(self):
        self.assertEqual(turn_boundary([1, 248045, 2, 3, 248045, 4], tail_role_token=2), 1)

    def test_e12_40layer_trace_joins_without_fabricated_live_lcp(self):
        log = ("strata trace: request 42000 0\n"
               "strata trace: checkpoint at 41995: sync 0.1 ms, save 9.0 ms (4 stage(s))\n"
               "strata serve: prompt 42000 tokens = 40000 reused + 2000 read in 810 ms "
               "(2469.1 tok/s), 32 generated in 280 ms (114.3 tok/s), drafts accepted 20 of 40, 4 checkpoints\n")
        data = list(fixture())
        data[4] = native_frame(log)
        result = verify_continuation(*data)
        self.assertTrue(result["qualifying_long_continuation"])
        self.assertIsNone(result["native"]["live_lcp"])
        self.assertIsNone(result["native"]["active_resume"])
        self.assertEqual(result["native"]["decision_observer"], "request-and-completed-summary")

    def test_clean_installed_profile_needs_no_trace_observer(self):
        log = ("strata serve: prompt 42000 tokens = 40000 reused + 2000 read in 810 ms "
               "(2469.1 tok/s), 32 generated in 280 ms (114.3 tok/s), drafts accepted 20 of 40, 4 checkpoints\n")
        data = list(fixture())
        data[4] = native_frame(log)
        result = verify_continuation(*data)
        self.assertTrue(result["qualifying_long_continuation"])
        self.assertEqual(result["native"]["decision_observer"], "completed-summary-only")
        self.assertIsNone(result["native"]["live_lcp"])
        self.assertIsNone(result["native"]["active_resume"])
        with self.assertRaisesRegex(ValueError, "one joined"):
            native_frame(log + log)

    def test_wrong_generated_counters_cannot_pass_clean_cache_accounting(self):
        data = fixture()
        data[3]["engine_generated"] = 31
        with self.assertRaisesRegex(ValueError, "generated counters"):
            verify_continuation(*data)

    def test_actual_opencode_completion_limit_is_normalized_only_in_cpu_copy(self):
        body = {"max_completion_tokens": 64000, "messages": [{"role": "user", "content": "preserve me"}]}
        before = copy.deepcopy(body)
        rendered = cpu_render_request(body)
        self.assertEqual(rendered["max_tokens"], 64000)
        rendered["messages"][0]["content"] = "changed only inside the witness"
        self.assertEqual(body, before)
        self.assertNotIn("max_tokens", body)

    def test_completion_limit_precedence_matches_http_frontend(self):
        for body, expected in (({"max_completion_tokens": 64000, "max_tokens": 256}, 64000),
                               ({"max_completion_tokens": 0, "max_tokens": 256}, 256),
                               ({"max_tokens": 256}, 256), ({}, 0)):
            self.assertEqual(cpu_render_request(body)["max_tokens"], expected)

    def test_unjoined_native_frames_fail_closed(self):
        for log in ("", "strata trace: pp4 prefix prompt=42000 live_lcp=40003 matched_park_lcp=-1 "
                    "active_resume=40000 parked_resume=0\n"):
            with self.assertRaisesRegex(ValueError, "one joined"):
                native_frame(log)


if __name__ == "__main__":
    unittest.main()
