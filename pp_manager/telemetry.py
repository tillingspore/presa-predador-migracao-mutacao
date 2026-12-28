"""Observational telemetry; never participates in simulation/replay inputs."""
import json
import os
from pathlib import Path
import re
import time


class Telemetry:
    def __init__(self, destination, terrain, biology, settings):
        destination = Path(destination)
        self.path = destination.parent / f'.{destination.name}.telemetry.json'
        self.data = dict(schema=1, destination=str(destination), terrain=terrain,
                         biology=biology, simulation=settings, started=time.time(),
                         updated=time.time(), status='starting', pid=None,
                         progress={}, populations={}, backend=None, last_message='')
        self.save()

    def save(self):
        self.data['updated'] = time.time()
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.data, ensure_ascii=False) + '\n')
        os.replace(temporary, self.path)

    def start(self, pid):
        self.data.update(pid=pid, status='running')
        self.save()

    def line(self, line):
        self.data['last_message'] = line.strip()
        match = re.search(r'Backend: (cpu|cuda);', line)
        if match:
            self.data['backend'] = match[1]
        match = re.search(r'(CPU|CUDA) réplicas (\d+)-(\d+): passo (\d+)/(\d+)', line)
        if match:
            backend, first, last, step, total = match.groups()
            self.data['backend'] = backend.lower()
            for index in range(int(first), int(last) + 1):
                self.data['progress'][str(index)] = int(step)
            counts = re.search(r'presas=(\d+) predadores=(\d+)', line)
            if counts and first == last:
                self.data['populations'][first] = dict(step=int(step), prey=int(counts[1]), predators=int(counts[2]))
        self.save()

    def finish(self, code):
        self.data.update(status='native_complete' if code == 0 else 'interrupted' if code == 130 else 'failed',
                         returncode=code, finished=time.time())
        self.save()
