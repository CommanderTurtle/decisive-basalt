"""Exclusive zero-output target-head transactions."""
from __future__ import annotations

import math
import queue
import time

from serve.engine.errors import EngineDied, EngineError
from serve.engine.media_file import MediaFile
from serve.engine.process_lines import request_err


class EngineDecision:
    def score_many(self, rows, control, completed=None, embeddings=None):
        from serve.decision.trie import common_size
        result = [None] * len(rows)
        pending = sorted(range(len(rows)), key=lambda i: rows[i][0])
        lanes = max(1, min(int(self.info.get("jev_lanes", 1)), 8))
        window = int(self.info.get("jev_window", 1))
        sequences = self.info.get("jev_sequence", 0)
        def publish(indices):
            if completed:
                for i in indices:
                    completed(i, result[i])

        at = 0
        while at < len(pending):
            if sequences or lanes == 1:
                group = pending[at:at + lanes]
                at += len(group)
                if len(group) > 1:
                    # In sorted order the two endpoints determine the prefix for the entire wave.
                    prefix = min(common_size(rows[group[0]][0], rows[group[-1]][0]),
                                 min(len(rows[i][0]) for i in group) - 1)
            else:
                group = [pending.pop(0)]
                prefix = len(rows[group[0]][0]) - 1
                for index in pending[:]:
                    if len(group) >= lanes:
                        break
                    trial = min(prefix, len(rows[index][0]) - 1, common_size(rows[group[0]][0], rows[index][0]))
                    if trial > 0 and sum(len(rows[i][0]) - trial for i in group + [index]) <= window:
                        group.append(index)
                        pending.remove(index)
                        prefix = trial
            if len(group) == 1:
                i = group[0]
                values, stats = self.score(*rows[i], control, embeddings=embeddings)
                result[i] = values, dict(stats, batch_size=1, scored_windows=1, workspace_bytes=0)
                publish(group)
                continue
            ids = rows[group[0]][0][:prefix + 1]
            branches = [(rows[i][0][prefix:], rows[i][1]) for i in group]
            points = sorted({prefix} | {p for i in group for p in rows[i][2] if 0 < p <= prefix})
            values, stats = self.score(ids, rows[group[0]][1], points, any(rows[i][3] for i in group), control,
                                       _branches=branches, embeddings=embeddings)
            if values is None:
                middle = len(group) // 2
                for subset in (group[:middle], group[middle:]):
                    def retried(j, value, subset=subset, group=group, stats=stats):
                        i = subset[j]
                        result[i] = value
                        if i == group[0]:
                            first = value[1]
                            first["prompt_ms"] = first.get("prompt_ms", 0) + stats.get("prompt_ms", 0)
                            first["decode_ms"] = first.get("decode_ms", 0) + stats.get("decode_ms", 0)
                            first["reused"] = min(first.get("reused", 0), stats.get("reused", 0))
                        publish([i])
                    self.score_many([rows[i] for i in subset], control, completed=retried, embeddings=embeddings)
                continue
            for j, i in enumerate(group):
                st = dict(stats, reused=min(prefix, stats.get("reused", 0)) if j == 0 else prefix,
                          prompt_ms=stats.get("prompt_ms", 0) if j == 0 else 0,
                          decode_ms=stats.get("decode_ms", 0) if j == 0 else 0,
                          batch_size=len(group), scored_windows=stats.get("scored_windows", 1) if j == 0 else 0)
                result[i] = values[j], st
            publish(group)
        return result

    def spotlight(self, ids, layers, begin, end, control):
        if self.info.get("spotlight", 0) < layers:
            raise EngineError("rebuild the native engine with Spotlight support")
        if layers not in (12, 20, 28, 36) or not 0 <= begin < end < len(ids) <= 8192:
            raise ValueError("invalid Spotlight window")
        values, _ = self._readout(ids, range(begin, end), (), False, control, spotlight=(layers, begin, end))
        if min(values) < 0 or not math.isclose(math.fsum(values), 1, abs_tol=1e-4):
            raise EngineError("invalid Spotlight attention mass")
        return values

    def score(self, ids, candidates, frontiers, fresh, control, _branches=None, embeddings=None):
        if not isinstance(embeddings, MediaFile):
            return self._readout(ids, candidates, frontiers, fresh, control, _branches, embeddings)
        while True:
            try:
                result = self._readout(ids, candidates, frontiers, fresh, control, _branches, embeddings)
            except EngineError as err:
                # The encoder can need the same engine lock as the score. Supply rows after _readout releases it.
                control.check()
                if not embeddings.supply(str(err)):
                    raise
            else:
                embeddings.read()
                return result

    def _readout(self, ids, candidates, frontiers, fresh, control, _branches=None, embeddings=None, spotlight=None):
        run = self._run
        if not self.alive() or self.info.get("jev", 0) < 1:
            raise EngineError("this engine has no Jev scoring capability; rebuild basalt with this server")
        if not ids or len(ids) + 9 > self.max_context:
            raise ValueError("decision prompt exceeds the context; requests are never truncated")
        control.check()
        ctl = getattr(self, "ctl", None) if self.batch else None
        if ctl:
            while not ctl.acquire(timeout=0.1):
                control.check()
        sent = done = False
        scores, fallback, wave = [], False, {}
        native_ms = None
        stop_at = None
        try:
            # A cancelled batch consumer may still be draining its final BDONE.
            if self.batch:
                with self.slot_cv:
                    while any(self.slot_busy):
                        control.check()
                        self.slot_cv.wait(0.1)
            points = sorted({p for p in frontiers if 0 < p < len(ids)})
            keys = (" spotlight=" + ",".join(map(str, spotlight)) if spotlight else
                    " jev_score=" + ",".join(map(str, candidates)))
            keys += " score_fresh=1" if fresh else ""
            keys += " score_at=" + ",".join(map(str, points)) if points else ""
            if _branches:
                keys += " score_branches=" + "/".join(
                    ",".join(map(str, tokens)) + ":" + ",".join(map(str, options)) for tokens, options in _branches)
            head = f"GENI 1{keys} {embeddings}" if embeddings else f"GEN 1{keys}"
            # A restart must not redirect scoring, its STOP or its cleanup to the new child.
            target = (run.proc, run.wlock)
            self._send(head + " " + ",".join(map(str, ids)), target=target)
            sent = True
            while True:
                if control.is_set() and stop_at is None:
                    self._send("STOP", target=target)
                    stop_at = time.monotonic() + 10
                if stop_at is not None and time.monotonic() >= stop_at:
                    done = True
                    raise self._silent("Jev did not finish after STOP", run)
                try:
                    line = run.lines.get(timeout=0.1)
                except queue.Empty:
                    continue
                if line is None:
                    done = True
                    raise EngineDied("the engine stopped during decision scoring")
                if line.startswith("JATTN " if spotlight else "JLOGITS "):
                    try:
                        scores.append([float(v) for v in line.split()[1:]])
                    except ValueError:
                        raise EngineError("Jev returned malformed target logits") from None
                elif line.strip() == "JFALLBACK":
                    fallback = True
                elif line.startswith("JWAVE "):
                    try:
                        count, size = map(int, line.split()[1:])
                        if not _branches or count != len(_branches) or size < 0:
                            raise ValueError()
                        wave = {"workspace_bytes": size}
                    except ValueError:
                        raise EngineError("Jev returned malformed wave accounting") from None
                elif line.startswith("JTIME "):
                    try:
                        native_ms = float(line.split()[1])
                        if not math.isfinite(native_ms) or native_ms < 0:
                            raise ValueError()
                    except (ValueError, IndexError):
                        raise EngineError("Jev returned malformed native timing") from None
                elif line.startswith("JWINDOWS "):
                    try:
                        count = int(line.split()[1])
                        if not _branches or count < 1:
                            raise ValueError()
                        wave["scored_windows"] = count
                    except (ValueError, IndexError):
                        raise EngineError("Jev returned malformed window accounting") from None
                elif line.startswith("DONE"):
                    done = True
                    control.check()
                    if spotlight:
                        fields = line.split()
                        if fields[:3] != ["DONE", "0", str(len(ids))] or fields[5:9] != ["length", "0", "0", "0"]:
                            raise EngineError("inconsistent Spotlight completion")
                    try:
                        self._parse_done(line)
                    except (ValueError, IndexError, OverflowError):
                        raise EngineError("invalid scoring completion") from None
                    if native_ms is not None:
                        self.last["decode_ms"] = native_ms
                    expected = [options for _, options in _branches] if _branches else [candidates]
                    if fallback and _branches and not scores:
                        return None, dict(self.last)
                    if (len(scores) != len(expected) or _branches and not wave or
                        any(len(score) != len(options) or not all(math.isfinite(v) for v in score)
                            for score, options in zip(scores, expected))):
                        raise EngineError("invalid Spotlight readout" if spotlight else "Jev returned no valid target logits")
                    return (scores if _branches else scores[0]), dict(self.last, **wave)
                elif line.startswith("ERR"):
                    done = True
                    err = request_err(line[4:].strip())
                    retry = getattr(embeddings, "legacy_path", None)
                    if retry is None or scores or stop_at is not None or str(err) != "media cache miss":
                        raise err
                    # As for chat, a stale media handle is refused before prefill. Retry the verified bytes once.
                    control.check()
                    embeddings = retry()
                    self._send(f"GENI 1{keys} {embeddings} " + ",".join(map(str, ids)), target=target)
                    done = False
        finally:
            try:
                if sent and not done:
                    # Protocol parsing failures cannot leave unread lines for an unrelated request.
                    self._silent("Jev scoring lost protocol synchronization", run)
            finally:
                if ctl:
                    ctl.release()
