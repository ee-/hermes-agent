import unittest

from agent.turn_watchdog import TurnWatchdog


class WatchdogTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.events = []
        self.w = TurnWatchdog(warn=self.events.append, clock=lambda: self.now)

    def test_long_healthy_turn_warns_once_without_stopping(self):
        for t in range(0, 2400, 120):
            self.now = t
            self.w.observe('text', evidence='working')
            self.assertIsNone(self.w.check())
        self.assertEqual(len(self.events), 1)
        self.assertIn('1800', self.events[0])
        self.assertIsNone(self.w.last_progress)

    def test_duplicate_updates_and_heartbeat_do_not_renew(self):
        self.w.observe('tool', 'a', 'pending')
        for t in (180, 299, 300):
            self.now = t
            self.w.observe('tool', 'a', 'pending')
            self.w.observe('heartbeat')
            if t < 300:
                self.assertIsNone(self.w.check())
        self.assertIn('idle', self.w.check())
        self.assertEqual(len(self.events), 1)

    def test_inflight_has_bounded_grace(self):
        self.w.observe('tool', 'a', 'in_progress')
        self.now = 301
        self.assertIsNone(self.w.check())
        self.now = 601
        self.assertIn('idle', self.w.check())

    def test_replayed_failure_not_counted_and_new_evidence_resets(self):
        for identity in ('1', '1', '2'):
            self.w.observe('failure', identity, 'failed', 'private command: error')
        self.assertIsNone(self.w.check())
        self.assertEqual(len(self.events), 1)
        self.assertNotIn('private', self.events[0])
        self.w.observe('success', '3', 'completed', 'changed code')
        for identity in ('4', '5'):
            self.w.observe('failure', identity, 'failed', 'private command: error')
        self.assertIsNone(self.w.check())
        self.w.observe('failure', '6', 'failed', 'private command: error')
        self.assertIn('repeated', self.w.check())
        self.w.observe('success', '7', 'completed', 'late')
        self.assertIn('repeated', self.w.check())

    def test_explicit_budget_latches(self):
        w = TurnWatchdog(warn=self.events.append, max_tools=1)
        w.observe('tool', 'one', 'pending')
        w.observe('tool', 'one', 'in_progress')
        self.assertIsNone(w.check())
        w.observe('tool', 'two', 'pending')
        self.assertIn('budget', w.check())

    def test_liveness_probe_keeps_alive_turn_running_without_idle_hard_kill(self):
        probes = []
        w = TurnWatchdog(
            warn=self.events.append, clock=lambda: self.now, idle=300, idle_stop=False,
            liveness_probe=lambda: (probes.append(self.now) or True, 'thread active'),
        )
        for t in (180, 299, 300, 350, 599, 600, 900):
            self.now = t
            self.assertIsNone(w.check())
        self.assertEqual(probes, [300, 600, 900])
        self.assertTrue(any('alive (thread active)' in e for e in self.events))

    def test_liveness_probe_failure_stops_immediately(self):
        w = TurnWatchdog(
            warn=self.events.append, clock=lambda: self.now, idle=300, idle_stop=False,
            liveness_probe=lambda: (False, 'codex app-server RPC timed out'),
        )
        self.now = 300
        stop = w.check()
        self.assertIsNotNone(stop)
        self.assertIn('healthcheck failed', stop)
        self.assertIn('RPC timed out', stop)

    def test_idle_stop_false_without_probe_only_warns(self):
        w = TurnWatchdog(warn=self.events.append, clock=lambda: self.now, idle=300, idle_stop=False)
        for t in (300, 450, 600):
            self.now = t
            self.assertIsNone(w.check())
        self.assertEqual(len(self.events), 2)
