"""python3.13 -m unittest -v test_loose2. Tiny random models: checks the wiring of the wear, not the results."""
import tempfile
import unittest

import numpy as np

import loose2
import tiny


class Footprints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.app = loose2.Wearing(tiny.lens(), size=128, per_leg=3, limit=200, runs=cls.dir.name, words='wordnet',
                                 eye_loader=tiny.eye)

    @classmethod
    def tearDownClass(cls):
        cls.app.scar.close()
        cls.dir.cleanup()

    def test_a_leg_wears_the_ground_and_stays_within_the_budget(self):
        app = self.app
        app.leg()
        leg = app.trip.legs[-1]
        self.assertGreater(leg['wear']['scar_size'], 0)
        self.assertLessEqual(app.scar.size(), loose2.OPT.budget + 1e-3)

    def test_the_galaxy_shows_only_the_latest_trip(self):
        app = self.app
        for i in (5, 9):
            app.exp.queue.append(dict(op='go', a=app.exp.sp.words[i]))
            app.leg()
        state, whole = app.state(), app.exp.state()
        self.assertLess(len(state['trail']), len(whole['trail']))
        self.assertIs(state['trail'][0], app.trip_from[0])
        self.assertTrue(all(c['n'] > app.trip_from[1] for c in state['crossings']))

    def test_the_map_by_arithmetic_is_the_map_the_worn_model_reads(self):
        app = self.app
        app.scar.dent(app.exp.body.p, app.W, 0.5)
        app.follow(0, force=True)
        read = loose2.read_states(app.lm, app.exp.sp.words) - app.exp.sp.mu
        self.assertTrue(np.allclose(app.exp.sp.C, read, atol=1e-3))


if __name__ == '__main__':
    unittest.main()
