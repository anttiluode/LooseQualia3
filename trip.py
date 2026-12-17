"""The trip: everything that moved, leg by leg, as one JSON file you can hand to someone (or to an AI) afterwards.

It is rewritten in the run folder after every leg, so closing the window or losing power costs at most one leg.
Distances are in units of the median word length in Qwen's space: 0.1 is a nudge, 1 is a long way.
"""
import collections
import json
import os
import threading
import time


def stamp():
    return time.strftime('%Y-%m-%d %H:%M:%S')


class Trip:
    def __init__(self, folder, settings):
        self.folder, self.settings, self.started = folder, settings, stamp()
        self.legs, self.log = [], []
        self.lock = threading.Lock()

    def summary(self, legs):
        ended = collections.Counter(leg['near'][0][0] for leg in legs)
        seen = collections.Counter(w for leg in legs if leg['eye'] for w in leg['eye']['saw'][:3])
        return dict(legs=len(legs), pictures=sum(len(leg['pictures']) for leg in legs),
                    decided_by=dict(collections.Counter(leg['decided_by'] for leg in legs)),
                    not_understood=sum(not leg['understood'] for leg in legs),
                    moved_by_eye=round(sum(leg['moved_by_eye'] for leg in legs), 2),
                    moved_by_decision=round(sum(leg['moved_by_decision'] for leg in legs), 2),
                    ended_legs_near=ended.most_common(20), eye_saw_most=seen.most_common(20))

    def write(self, name='trip.json'):
        with self.lock:                     # the page's button and the walking thread may both ask
            legs, log = list(self.legs), list(self.log)
            data = dict(format='loosequalia2 trip 1', started=self.started, saved=stamp(), settings=self.settings,
                        summary=self.summary(legs), legs=legs, log=log)
            path = os.path.join(self.folder, name)
            with open(path + '.tmp', 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, separators=(',', ':'))
            os.replace(path + '.tmp', path)
        return path
