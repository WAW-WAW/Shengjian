"""Prepare one selected saved voice, yielding to synthesis between worker requests."""
from contextlib import closing
from http.client import HTTPException
import json
from threading import Condition, Thread


class GpuVoiceCache:
    tensor_preparation = True

    def __init__(self, engine):
        self.engine = engine
        self.changed = Condition()
        self.states = {}
        self.session = None
        self.request = None
        self.busy = self.claimed = self.closed = False
        self.thread = None

    def prepare(self, vid, path):
        if self.engine.status()[0] != "ready":
            return
        with self.changed:
            if self.closed:
                return
            if self.session != self.engine.folder:
                self.states.clear()
                self.request = None
                self.session = self.engine.folder
            if self.states.get(vid) in ("ready","deferred","error") or self.request and self.request[0] == vid:
                return
            if self.request:
                self.states.pop(self.request[0],None)
            self.request = (vid,str(path),"first")
            self.states[vid] = "queued"
            if self.thread is None:
                self.thread = Thread(target=self._run, name="prepare-saved-voice",daemon=True)
                self.thread.start()
            self.changed.notify_all()

    def _run(self):
        while True:
            with self.changed:
                self.changed.wait_for(lambda:self.closed or self.request and not self.claimed)
                if self.closed:
                    return
                request = self.request
                vid,path,phase = request
                self.busy = True
                self.states[vid] = "preparing"
            next_phase = "error"
            try:
                if self.engine.status()[0] == "ready" and self.session == self.engine.folder:
                    with closing(self.engine.connection()) as conn:
                        conn.request("POST","/v1/reference/prepare",json.dumps({"ref_audio":path,"phase":phase}),
                                     {"Content-Type":"application/json"})
                        response = conn.getresponse()
                        if response.status == 200:
                            result = json.loads(response.read(4096))
                            candidate = result.get("next")
                            allowed = {"first":{"confirm","transcript","deferred"},
                                       "confirm":{"transcript","deferred"},"transcript":{"ready","deferred"}}
                            if candidate in allowed[phase]:
                                next_phase = candidate
            except (HTTPException, OSError, RuntimeError, ValueError):
                pass
            finally:
                with self.changed:
                    if self.request is request:
                        if next_phase in ("confirm","transcript"):
                            self.request = (vid,path,next_phase)
                            self.states[vid] = "queued"
                        else:
                            self.request = None
                            self.states[vid] = next_phase
                    self.busy = False
                    self.changed.notify_all()

    def preparation_states(self):
        with self.changed:
            return dict(self.states) if self.session == self.engine.folder and self.engine.status()[0]=="ready" else {}

    def cached_ids(self):
        return [vid for vid,state in self.preparation_states().items() if state=="ready"]

    def claim_synthesis(self):
        with self.changed:
            self.claimed = True

    def settle_synthesis_admission(self):
        with self.changed:
            self.changed.wait_for(lambda:not self.busy)

    def resolve(self, vid, path):
        return self.engine.voice_path(path)

    def release_synthesis(self, *, resume=True):
        with self.changed:
            self.claimed = not resume
            self.changed.notify_all()

    def close(self):
        with self.changed:
            self.closed = True
            self.request = None
            self.states.clear()
            self.changed.notify_all()
        if self.thread is not None:
            self.thread.join()
