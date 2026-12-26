"""Pure Python tests of grouping and target formatting (no Blender required)."""
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from sft_spatial_targets import format_thinking


def load_geometry():
    utils = types.ModuleType('bpy_extras.object_utils')
    utils.world_to_camera_view = None
    mathutils = types.ModuleType('mathutils')
    mathutils.Vector = None
    modules = {'bpy': types.ModuleType('bpy'), 'mathutils': mathutils,
               'bpy_extras': types.ModuleType('bpy_extras'),
               'bpy_extras.object_utils': utils}
    spec = importlib.util.spec_from_file_location(
        'geometry_for_tests', Path(__file__).with_name('sft_spatial_geometry.py'))
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


geometry = load_geometry()


class TopObjectTests(unittest.TestCase):
    def test_nested_parent_and_standalone(self):
        bed = types.SimpleNamespace(name='Bed', parent=None, type='EMPTY')
        frame = types.SimpleNamespace(name='Frame', parent=bed)
        leg = types.SimpleNamespace(name='Leg', parent=frame)
        table = types.SimpleNamespace(name='Table', parent=None)
        self.assertIs(geometry.annotation_root(leg), bed)
        self.assertIs(geometry.annotation_root(table), table)
        self.assertIs(geometry.annotation_root(leg, 'mesh'), leg)

    def test_union_and_child_depth(self):
        groups = {}
        geometry.add_projected_mesh(groups, 'Bed', 'Frame', [10, 20, 90, 100], 2., 4.)
        geometry.add_projected_mesh(groups, 'Bed', 'Mattress', [15, 5, 100, 70], 3., 5.)
        calls = []
        def ray(x, y):
            calls.append((x, y))
            return 3.25, 'Mattress'
        row, = geometry.group_records(groups, ray)
        self.assertEqual(row['name'], 'Bed')
        self.assertEqual(row['bbox'], [10, 5, 100, 100])
        self.assertEqual(row['depth_center'], 3.25)
        self.assertEqual(row['depth_3d_center'], 3.5)
        self.assertEqual(calls, [(55., 52.5)])

    def test_occluded_center(self):
        groups = {}
        geometry.add_projected_mesh(groups, 'Bed', 'Frame', [0, 0, 10, 10], 2., 4.)
        row, = geometry.group_records(groups, lambda x, y: (1., 'Chair'))
        self.assertIsNone(row['depth_center'])

    def test_distinct_roots_and_format(self):
        groups = {}
        for name in ('Chair', 'Chair.001'):
            geometry.add_projected_mesh(groups, name, name, [0, 0, 10, 10], 1., 2.)
        rows = geometry.group_records(groups, lambda x, y: (None, None))
        self.assertEqual(len(rows), 2)
        text = format_thinking(dict(width=256, height=256, object_level='top', objects=rows),
                               max_objects=1)
        self.assertIn('top-level object', text)
        self.assertEqual(json.loads(text.splitlines()[1]),
                         dict(name='Chair', bbox=[0, 0, 10, 10], depth=None))
        self.assertEqual(len(text.splitlines()), 2)


if __name__ == '__main__':
    unittest.main()
