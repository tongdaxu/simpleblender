"""CPU-only scheduling and hook regressions (no Swift, vLLM or Blender)."""
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from scene_async_reward import RewardPipeline, install_async_reward, source_path


class Reward:
    rank = 0
    workers = 2
    device = NS(type='cpu')

    def __init__(self, root):
        self.root = Path(root)
        self.calls = []
        self.scored = threading.Event()

    def load_dino(self):
        pass

    def task_key(self, text, path):
        return text.rsplit('</think>', 1)[-1].strip(), path

    def evaluate_render(self, task):
        self.calls.append(task)
        if task[0] == 'error':
            raise RuntimeError('render failed')
        return task

    def score_results(self, results):
        self.scored.set()
        return [len(t[0]) for t in results], [(t[0], t[2]) for t in results]


class AsyncRewardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.reward = Reward(self.tmp.name)
        self.source = str(Path(self.tmp.name) / 'image.png')
        Path(self.source).touch()

    def pipeline(self):
        p = RewardPipeline(self.reward, batch_size=2, batch_wait=0)
        self.addCleanup(p.close)
        return p

    def test_order_duplicates_and_misses(self):
        p = self.pipeline()
        a, b, c = [(x, self.source) for x in ('a', 'bb', 'ccc')]
        p.submit(b)
        p.submit(a)
        p.submit(a)
        scores, records = p.collect([a, b, a, c])
        self.assertEqual(scores, [1, 2, 1, 3])
        self.assertEqual([r[0] for r in records], ['a', 'bb', 'a', 'ccc'])
        self.assertNotEqual(records[0][1], records[2][1])
        self.assertEqual((p.hits, p.misses, len(self.reward.calls)), (3, 1, 4))

    def test_dino_before_collection(self):
        p = self.pipeline()
        p.submit(('a', self.source))
        self.assertTrue(self.reward.scored.wait(2))
        self.assertEqual(p.collect([('a', self.source)])[0], [1])

    def test_errors_propagate(self):
        p = self.pipeline()
        p.submit(('error', self.source))
        with self.assertRaisesRegex(RuntimeError, 'render failed'):
            p.collect([('error', self.source)])

    def test_source_paths(self):
        self.assertEqual(source_path(NS(images=[self.source])), self.source)
        self.assertEqual(source_path({'extra': {'source_image': self.source}}), self.source)
        self.assertIsNone(source_path({'images': [object()]}))

    def test_engine_hook_preserves_generation_order(self):
        reward, source = self.reward, self.source
        requests = [{'images': [source]}, {'images': [source]}]
        engine = NS()
        outputs = [NS(request_id='1', finished=True, outputs=[NS(index=0, token_ids=[2])]),
                   NS(request_id='0', finished=True, outputs=[NS(index=0, token_ids=[1])])]
        engine.step = lambda: [outputs.pop(0)]
        swift = NS(engine=engine, template=NS(decode_generate_ids=lambda ids, **kw: 'x' * ids[0]))
        swift._batch_encode = lambda reqs: ([{'template_inputs': None} for _ in reqs], [])
        swift._add_request = lambda inputs, cfg, request_id: None
        def infer(reqs):
            inputs, _ = swift._batch_encode(reqs)
            for i, item in enumerate(inputs):
                swift._add_request(item, None, str(i))
            engine.step()
            # The second request completes first. DINO must run while the
            # first request is still in flight, not just during collection.
            self.assertTrue(reward.scored.wait(2))
            engine.step()
            return ['x', 'xx']
        swift.infer = infer
        trainer = NS(args=NS(use_vllm=True, vllm_mode='colocate'), reward_funcs=[reward], engine=swift)
        def rollout():
            text = swift.infer(requests)
            return reward._async_pipeline.collect([(t, source) for t in text])
        trainer._generate_and_score_completions = rollout
        original_step = engine.step
        install_async_reward(trainer)
        scores, records = trainer._generate_and_score_completions()
        self.assertEqual(scores, [1, 2])
        self.assertEqual([r[0] for r in records], ['x', 'xx'])
        self.assertIsNone(reward._async_pipeline)
        self.assertIs(engine.step, original_step)
        self.assertEqual(len(reward.calls), 2)


if __name__ == '__main__':
    unittest.main()
