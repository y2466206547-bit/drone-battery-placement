"""Record the existing guarded insertion and timestamp the release phases."""

from contextlib import contextmanager
import json
import threading
import time

import cv2


@contextmanager
def insertion_recording(camera, directory):
    stop = threading.Event()
    ready = threading.Event()
    timestamps = []
    events = []
    errors = []
    started = time.monotonic()

    def record():
        writer = None
        try:
            while not stop.is_set():
                frame = camera.capture_frame().require_color()
                if writer is None:
                    writer = cv2.VideoWriter(str(directory/'insertion-and-release.mp4'),
                                             cv2.VideoWriter_fourcc(*'mp4v'),10.,
                                             (frame.shape[1],frame.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError('Could not start the insertion video encoder.')
                seconds = time.monotonic() - started
                writer.write(frame)
                timestamps.append(seconds)
                ready.set()
        except Exception as error:
            errors.append(str(error))
        finally:
            if writer is not None:
                writer.release()
            ready.set()

    def mark(event):
        events.append({'event':event,'seconds':time.monotonic()-started})

    worker = threading.Thread(target=record,name='insertion-video',daemon=True)
    worker.start()
    try:
        if not ready.wait(timeout=3.) or errors:
            raise RuntimeError(f'The insertion video did not start: {errors}')
        yield mark
    finally:
        stop.set()
        worker.join(timeout=5.)
        if worker.is_alive():
            raise RuntimeError('The insertion video worker did not stop.')
        (directory/'insertion-video-timing.json').write_text(json.dumps({
            'events':events,'frame_seconds':timestamps,'errors':errors,
        },indent=2))
        print('INSERTION VIDEO',len(timestamps),'frames',errors,flush=True)
