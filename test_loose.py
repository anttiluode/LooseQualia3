"""python3.13 -m unittest -v test_loose. Tiny random models: checks the wiring, not the pictures."""
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
from PIL import Image

import loose
import eye
import harvest
import painter
import tiny
import wear


class LooseQualia(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.app = loose.Loose(tiny.lens(), size=128, limit=200, runs=cls.dir.name, words='wordnet')

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_the_spot_is_what_the_painter_reads_first(self):
        app = self.app
        raw = app.exp.sp.raw(app.exp.body.p)
        embeds, s, e = painter.spot_embeds(app.lens, app.lm, raw)
        first = embeds[e - 1, :16].float().numpy()        # the first of the three states FLUX reads
        self.assertTrue(np.allclose(first, raw, rtol=1e-2, atol=1e-2))
        other = painter.spot_embeds(app.lens, app.lm, -raw)[0]
        self.assertFalse(np.allclose(embeds[e - 1].float().numpy(), other[e - 1].float().numpy()))
        self.assertTrue(np.allclose(embeds[e:].float().numpy(), other[e:].float().numpy()))        # sealed

    def test_words_knob(self):
        app = self.app
        embeds, s, e = painter.spot_embeds(app.lens, app.lm, app.exp.sp.raw(app.exp.body.p))
        self.assertIs(painter.knob_words(app.lens, embeds, s, e, 1.0)[0], embeds)
        turned = painter.knob_words(app.lens, embeds, s, e, 0.0)[0]
        self.assertFalse(np.allclose(turned[s:e].float().numpy(), embeds[s:e].float().numpy()))

    def test_legs_paint_every_source_and_save_a_film(self):
        app = self.app
        for source, words, picture, mind in (('spot', 1.0, 1.0, 1.0), ('spot', 2.0, 1.5, 1.5), ('word', 1.0, 1.0, 1.0),
                                             ('thought', 1.0, 1.0, 1.0)):
            app.set_knob(dict(source=source, words=words, picture=picture, mind=mind, per_step=2))
            app.exp.thought = 'a quiet harbour'
            app.exp.queue.append(dict(op='go', a=app.exp.sp.words[7 + app.count % 5]))
            before = app.count
            app.leg()
            self.assertGreater(app.count, before, source)
        got = app.new_frames(-1)
        self.assertTrue(got['items'][0]['img'].startswith('data:image/jpeg'))
        app.set_knob(dict(source='spot', per_step=1, words=1.0, picture=1.0, mind=1.0))
        app.leg()                                       # a decision of its own, not one we queued
        self.assertTrue(app.film()['ok'])
        self.assertTrue(app.state()['trail'])

    def test_fence_and_filter(self):
        app = self.app
        self.assertTrue(app.fence.blocked('two corpses'))
        self.assertFalse(app.fence.blocked('a skillful sextant'))
        self.assertIsNone(app.exp.sp.vec('murder'))
        self.assertFalse(any(app.fence.blocked(w) for w in app.exp.sp.words))
        app.filter = painter.PictureFilter(classify=lambda img: [dict(label='nsfw', score=0.9)])
        before = app.count
        app.set_knob(dict(source='spot'))
        app.exp.queue.append(dict(op='go', a=app.exp.sp.words[11]))
        app.leg()
        app.filter = None
        self.assertEqual(app.count, before)
        self.assertGreater(app.skipped, 0)

    def test_it_does_not_stay_stuck(self):
        app = self.app
        app.exp.steer, app.heard_at, app.been = 1.0, None, []
        before = app.exp.stats["listens"]
        self.assertTrue(loose.broken('anime and anime,, and,,,,,,,,,,,,,,'))
        self.assertFalse(loose.broken('I am thinking about the sea and the ships that cross it.'))
        app.exp.listen()
        app.exp.listen()                                     # same spot, same push: asked only once
        self.assertEqual(app.exp.stats['listens'] - before, 1)
        app.exp.steer = 2.0
        app.exp.listen()
        self.assertEqual(app.exp.stats['listens'] - before, 2)
        self.assertEqual([app.circling() for _ in range(4)], [False, False, False, True])
        start = app.exp.body.p.copy()
        app.carry_away()
        self.assertGreater(float(np.linalg.norm(app.exp.body.p - start)), 0.5 * app.exp.sp.m)
        self.assertTrue(any('restless:' in e['text'] for e in app.exp.events))

    def test_the_eye_moves_it_and_gets_bored(self):
        app = self.app
        app.eye_loader = tiny.eye
        app.set_knob(dict(eye='on', eye_moves='pull', pull=1.0, boredom=0.0))
        app.to_see, app.lately = Image.new('RGB', (64, 64), (30, 90, 200)), None
        before = app.exp.body.p.copy()
        app.drift()
        self.assertFalse(np.allclose(before, app.exp.body.p))
        self.assertAlmostEqual(float(np.linalg.norm(app.exp.body.p)) / app.exp.sp.m, 1.0, places=4)
        self.assertIn('the eye saw:', app.new_frames(-1)['saw'])
        img, sp = Image.new('RGB', (64, 64), (200, 40, 40)), app.exp.sp
        v, saw, toward = app.eye.look(img)
        self.assertEqual(saw, toward)                         # the true eye goes where it looks
        _, saw_s, toward_s = app.eye.look(img, shuffled=True)
        self.assertEqual(saw_s, saw)                          # the control sees the same...
        self.assertNotEqual(toward_s, saw_s)                  # ...and goes somewhere else
        bored = app.eye.look(img, lately=sp.vec(saw[0]), boredom=2.0)[1]
        self.assertNotEqual(bored[0], saw[0])                 # it has been there, so another reading wins
        app.set_knob(dict(eye='off'))
        before = app.exp.body.p.copy()
        app.to_see = img
        app.drift()
        self.assertTrue(np.allclose(before, app.exp.body.p))

    def test_a_leg_with_the_eye_open_and_an_eye_that_cannot_open(self):
        app = self.app
        app.eye_loader, app.eye = tiny.eye, None
        app.set_knob(dict(eye='on', source='spot'))
        app.leg()
        app.leg()
        self.assertTrue(any(e['text'].startswith('the eye saw') for e in app.exp.events))

        def no_download():
            raise OSError('no network')
        app.eye_loader, app.eye, app.to_see = no_download, None, Image.new('RGB', (64, 64))
        app.drift()
        self.assertEqual(app.knob['eye'], 'off')
        self.assertTrue(any('could not open' in e['text'] for e in app.exp.events))

    def test_the_trip_is_written_down_and_it_can_wander_alone(self):
        app = self.app
        app.eye_loader, app.eye = tiny.eye, None
        app.set_knob(dict(eye='on', source='spot', restless=False, pull=0.5, boredom=0.5))
        app.to_see = Image.new('RGB', (64, 64), (30, 90, 200))
        before = len(app.trip.legs)
        app.exp.queue.append(dict(op='go', a=app.exp.sp.words[21]))
        path = app.wander(legs=2)
        with open(path, encoding='utf-8') as f:
            trip = json.load(f)
        self.assertEqual(len(trip['legs']), before + 2)
        first = trip['legs'][before]
        self.assertEqual(first['decided_by'], 'user')
        self.assertTrue(first["eye"]["saw"] and first["moved_by_eye"] > 0 and first["moved_by_decision"] > 0)
        self.assertTrue(first['pictures'] and first['near'] and first['walked_past'])
        self.assertTrue(any(e['text'].startswith('the eye saw') for e in trip['log']))
        self.assertEqual(trip['summary']['legs'], before + 2)
        copy = app.save_trip()['path']
        with open(copy, encoding='utf-8') as f:
            self.assertEqual(len(json.load(f)['legs']), before + 2)
        app.set_knob(dict(eye='off'))

    def test_words_are_harvested_and_fenced(self):
        class Tok:
            pieces = [' plant', ' plants', ' wander', ' wandered', ' televis', ' porn', ' blood', ' Paris', 'ing', ' a1b',
                      ' person']

            def __len__(self):
                return len(self.pieces)

            def batch_decode(self, ids):
                return [self.pieces[i[0]] for i in ids]

        checks = dict(english=lambda w: w != 'televis', profane=lambda w: False)
        path, added = harvest.add_to(loose.fenced_words(self.app.fence, self.dir.name), Tok(), self.app.fence, **checks)
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        new = data['w'][-added:]
        self.assertIn('wander', new)
        for bad in ('plants', 'wandered', 'televis', 'porn', 'blood', 'paris', 'Paris', 'ing'):
            self.assertNotIn(bad, new)
        self.assertEqual(len(data['w']), len(data['lexi']))
        self.assertEqual(len(data['p']), 3 * len(data['w']))
        self.assertIn('Paris', harvest.harvest([' x', 'Paris'], [], self.app.fence, names=True,
                                               english=lambda w: True, profane=lambda w: False)[0])

    def test_the_eye_turns_the_body(self):
        app = self.app
        app.eye_loader, app.eye, app.lately = tiny.eye, None, None
        app.set_knob(dict(eye='on', eye_moves='turn', pull=0.5, boredom=0.0))
        app.to_see = Image.new('RGB', (64, 64), (200, 40, 40))
        self.assertTrue(app.open_eye())
        v = app.eye.look(app.to_see)[0]
        p, turns = app.exp.body.p.copy(), app.exp.stats['turns']
        app.drift()
        self.assertGreater(app.exp.stats['turns'], turns)                       # it went through the ring
        self.assertLess(float(np.linalg.norm(v - app.exp.body.p)), float(np.linalg.norm(v - p)))   # and got closer
        self.assertGreater(float(np.linalg.norm(v - app.exp.body.p)), 0.2 * float(np.linalg.norm(v - p)))  # not all the way
        app.set_knob(dict(eye='off'))

    def test_stop_drops_what_the_audience_has_not_seen(self):
        app = self.app
        guard = app.set_guard(dict(freeze=True, black=True))['guard']
        self.assertEqual(guard['drop'], app.count - 1)
        self.assertEqual(guard['stops'], 1)                  # the voice is told to forget what it had queued
        app.exp.thought = 'I will look at the sea.'
        self.assertEqual(app.new_frames(-1)['say'], 'I will look at the sea.')
        app.exp.thought = 'blood everywhere'                 # a fenced thought is never read out
        self.assertEqual(app.new_frames(-1)['say'], '')
        self.assertEqual(app.new_frames(-1)['items'], [])
        self.assertEqual(app.set_guard(dict(freeze=False, black=False))['guard']['drop'], app.count - 1)

    def test_it_paints_the_straight_trip_between_the_last_two_concepts(self):
        app = self.app
        app.set_knob(dict(source='spot', per_step=4, eye='off'))
        app.exp.queue.append(dict(op='go', a=app.exp.sp.words[5]))
        app.leg()
        start = app.exp.body.p.copy()
        app.exp.queue.append(dict(op='go', a=app.exp.sp.words[90]))
        app.leg()
        a, b = app.road
        self.assertTrue(np.allclose(a, start))
        self.assertTrue(np.allclose(b, app.exp.body.p))
        self.assertEqual(len(app.trip.legs[-1]['pictures']), 5)       # 4 between and the end; the start was up
        self.assertTrue(np.allclose(app.last_spot, b))
        state = app.state()
        self.assertTrue(np.allclose(state['trail'][0], app.exp.sp.to3d(a)))
        self.assertTrue(np.allclose(state['trail'][-1], app.exp.sp.to3d(b)))
        app.set_knob(dict(per_step=1))

    def test_both_jumps_are_painted(self):
        app = self.app
        p = [app.exp.sp.C[i] for i in (3, 60, 4)]
        app.jumps, app.last_spot = [(p[0], p[1]), (p[1], p[2])], None
        shots = app.shots(dict(source='spot', per_step=2))
        self.assertEqual(len(shots), 4 + 3)             # the shared middle picture is painted once
        self.assertTrue(np.allclose(shots[3][1], p[1]))
        self.assertTrue(np.allclose(shots[-1][1], p[2]))

    def test_walking_wears_the_model_and_the_wear_is_capped(self):
        with tempfile.TemporaryDirectory() as runs:
            app = loose.Loose(tiny.lens(), size=128, limit=200, runs=runs, words='wordnet', wear=0.2, budget=0.3)
            before = app.exp.sp.C.copy()
            for i in range(wear.REREAD):
                app.exp.queue.append(dict(op='go', a=app.exp.sp.words[5 + 20 * i]))
                app.leg()
            self.assertGreater(app.wear.size(), 0)
            self.assertLessEqual(app.wear.size(), 0.3 + 1e-3)
            self.assertFalse(np.allclose(app.exp.sp.C, before))
            self.assertIn('start', app.exp.markers)

    def test_server(self):
        srv = ThreadingHTTPServer(('127.0.0.1', 0), loose.handler(self.app))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f'http://127.0.0.1:{srv.server_address[1]}'
        try:
            for path in ('/', '/picture.js', '/preview', '/layout', '/state', '/frames?after=-1'):
                self.assertEqual(urllib.request.urlopen(base + path).status, 200, path)
            post = lambda headers: urllib.request.urlopen(urllib.request.Request(
                base + '/knob', data=json.dumps(dict(words=9)).encode(), headers=headers))
            self.assertEqual(json.load(post({'Content-Type': 'application/json'}))['knob']['words'], 3.0)
            with self.assertRaises(urllib.error.HTTPError):
                post({'Content-Type': 'text/plain'})
            self.app.set_knob(dict(words=1.0))
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == '__main__':
    unittest.main()
