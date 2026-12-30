"""Decision admission, cancellation and writer ordering."""
import threading
import unittest

from serve.decision.admission import Control, DecisionError, Gate


class Admission(unittest.TestCase):
    def test_bounded_admission_and_cleanup(self):
        gate = Gate(0)
        with gate.admit():
            with self.assertRaises(DecisionError) as got:
                with gate.admit():
                    pass
            self.assertEqual(got.exception.status, 429)
        self.assertEqual(gate.outstanding, 0)
        with gate.exclusive(Control(threading.Event(), 1)):
            self.assertTrue(gate.writing)
        self.assertFalse(gate.writing)

    def test_expired_writer_releases_waiting_readers(self):
        gate, cancel = Gate(1), threading.Event()
        with gate.shared(cancel):
            with self.assertRaises(DecisionError):
                with gate.exclusive(Control(cancel, 0.01)):
                    pass
        with gate.shared(cancel):
            self.assertEqual(gate.readers, 1)
        self.assertEqual((gate.readers, gate.writers), (0, 0))

    def test_active_chat_finishes_before_decision_and_failure_releases_gate(self):
        gate, cancel = Gate(1), threading.Event()
        acquired, finished = threading.Event(), threading.Event()
        def decide():
            try:
                with gate.exclusive(Control(cancel, 2)):
                    acquired.set()
                    raise RuntimeError("scorer failed")
            except RuntimeError:
                finished.set()
        with gate.shared(cancel):
            thread = threading.Thread(target=decide)
            thread.start()
            self.assertFalse(acquired.wait(0.05))
        self.assertTrue(finished.wait(2))
        thread.join()
        with gate.shared(cancel):
            self.assertFalse(gate.writing)

    def test_transactions_are_fifo_and_cancelled_waiters_leave_the_queue(self):
        gate = Gate(3)
        cancels = [threading.Event() for _ in range(3)]
        order, errors, threads = [], [], []
        def writer(i):
            try:
                with gate.exclusive(Control(cancels[i], 3)):
                    order.append(i)
            except DecisionError as error:
                errors.append((i, error.status))
        with gate.shared(threading.Event()):
            for i in range(3):
                thread = threading.Thread(target=writer, args=(i,))
                threads.append(thread)
                thread.start()
                with gate.cv:
                    self.assertTrue(gate.cv.wait_for(lambda: len(gate.waiters) == i + 1, 2))
            cancels[1].set()
            with gate.cv:
                self.assertTrue(gate.cv.wait_for(lambda: len(gate.waiters) == 2, 2))
        for thread in threads:
            thread.join(3)
            self.assertFalse(thread.is_alive())
        self.assertEqual(order, [0, 2])
        self.assertEqual(errors, [(1, 499)])
        self.assertEqual(gate.waiters, [])
        self.assertEqual((gate.readers, gate.writers, gate.writing), (0, 0, False))
