from itertools import groupby
class TrieTrace:
    def trie_diag_start(self):
        from vllm_gr.constraints.npu_backend import NPUConstraintBackend as Backend
        events = []
        original = Backend.select_for_rows, Backend._invoke
        self._trie_diag_state = (events, original)
        def select(backend, logits, metadata, trie_ids):
            events.append(dict(step=int(metadata.current_step), rows=len(trie_ids),
                               input_runs=[key for key, _ in groupby(trie_ids)], calls=[]))
            return original[0](backend, logits, metadata, trie_ids)
        def invoke(backend, logits, metadata, **kw):
            events[-1]["calls"].append([kw.get("trie_id", 0), int(logits.shape[0])])
            return original[1](backend, logits, metadata, **kw)
        Backend.select_for_rows, Backend._invoke = select, invoke
    def trie_diag_stop(self):
        from vllm_gr.constraints.npu_backend import NPUConstraintBackend as Backend
        events, original = self._trie_diag_state
        Backend.select_for_rows, Backend._invoke = original
        return events
