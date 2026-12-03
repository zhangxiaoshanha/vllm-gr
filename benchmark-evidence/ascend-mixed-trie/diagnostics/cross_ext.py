import hashlib
import importlib.util
import types
from pathlib import Path
class GroupedCrossover:
    def trie_diag_set_variant(self, label):
        from vllm_gr.constraints import npu_backend as backend
        if not hasattr(self, "_diag_variants"):
            path = Path(backend.__file__).resolve()
            tree = path.parents[2]
            assert tree.name == "tree-cand"
            other_path = tree.parent / "tree-base" / path.relative_to(tree)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == "6a46c377806a8c9f78abc8935e5f8f3aceec5e8c13d8a3019c43bb37830a280d"
            assert hashlib.sha256(other_path.read_bytes()).hexdigest() == "295233fbbcfd8dbe9bdb48b643a4f64cd2ec89c947037c623634275793a9aafc"
            spec = importlib.util.spec_from_file_location("vllm_gr.constraints._grouped_diag_base", other_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            base_code = module.NPUConstraintBackend.select_for_rows.__code__
            baseline = types.FunctionType(base_code, backend.__dict__)
            self._diag_variants = {"base":baseline, "cand":backend.NPUConstraintBackend.select_for_rows}
        backend.NPUConstraintBackend.select_for_rows = self._diag_variants[label]
        return label
