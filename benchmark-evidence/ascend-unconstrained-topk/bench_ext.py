import hashlib
import importlib.util
from pathlib import Path


class TopkCrossover:
    def topk_variant(self, label, trace=False):
        from vllm_gr.ops.npu import sid_stage_vocab as sid
        from vllm_gr.ops.npu import unconstrained_topk as mod

        if not hasattr(self, "_topk_versions"):
            path = Path(mod.__file__).resolve()
            tree = path.parents[3]
            assert tree.name == "candidate", tree
            old = tree.parent / "baseline" / path.relative_to(tree)
            assert (
                hashlib.sha256(old.read_bytes()).hexdigest()
                == "737b937f4ef4aecb1bab82c4ce0a72c5d0eb156f1f8b548242389dadaedf9821"
            )
            spec = importlib.util.spec_from_file_location("baseline_topk_check", old)
            original = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(original)
            self._topk_versions = {
                "base": original.select_unconstrained_candidates,
                "cand": mod.select_unconstrained_candidates,
            }
        func = self._topk_versions[label]
        if trace:
            self._topk_shapes = []

            def timed_trace(logits, temperatures, top_k):
                self._topk_shapes.append([*logits.shape, top_k])
                return func(logits, temperatures, top_k)

            target = timed_trace
        else:
            target = func
        sid.select_unconstrained_candidates = mod.select_unconstrained_candidates = target
        return label

    def topk_shapes(self):
        return self._topk_shapes
