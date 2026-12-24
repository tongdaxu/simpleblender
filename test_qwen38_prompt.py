from types import SimpleNamespace
from unittest import TestCase

from qwen38_prompt import scene_prompt


class PromptIsolation(TestCase):
    def test_only_exact_non_thinking_qwen38(self):
        base = "shared instructions"
        for backend in ("copilot", "openai", "kimi", "qwen", "vllm"):
            for model in ("Qwen/Qwen3.8-27B", "Skywalker0410/CodingDINO",
                          "Qwen/Qwen3.5-9B", "Qwen/Qwen3.8-27B-custom"):
                for thinking in (True, False):
                    with self.subTest(backend=backend, model=model, thinking=thinking):
                        llm = SimpleNamespace(backend=backend, model=model, vllm_thinking=thinking)
                        prompt = scene_prompt(base, llm, 256, 256)
                        if (backend, model, thinking) == ("vllm", "Qwen/Qwen3.8-27B", False):
                            self.assertIn("ortho_scale", prompt)
                            self.assertTrue(prompt.startswith(base))
                        else:
                            self.assertEqual(prompt, base)

    def test_embedded_geometry(self):
        import ast
        from qwen38_prompt import prelude
        for w, h in ((256, 256), (256, 512), (512, 256)):
            code = prelude(w, h)
            tree = ast.parse(code)
            self.assertEqual(ast.literal_eval(tree.body[0].value), (w/max(w,h), h/max(w,h)))
            functions = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
            self.assertTrue({'box','panel','loft','tube','rod','oval'} <= functions)

    def test_grounding_removed_only_for_target(self):
        base = 'Geometry\nAnnotate the reconstruction\n- describe\nAllowed features\nRules'
        llm = SimpleNamespace(backend='vllm', model='Qwen/Qwen3.8-27B', vllm_thinking=False)
        prompt = scene_prompt(base, llm, 256, 256)
        self.assertTrue(prompt.startswith('Geometry\nAllowed features\nRules'))
        llm.vllm_thinking = True
        self.assertEqual(scene_prompt(base, llm, 256, 256), base)
