"""A seekable remote file that reads small ranges and retries stalled ones."""
import io
import time


class RangeReader(io.RawIOBase):
    """`fetch(start, end)` returns bytes [start, end) of a file of `size` bytes."""

    def __init__(self, fetch, size, piece=8_000_000, attempts=12, wait=time.sleep):
        self.fetch, self.size, self.piece = fetch, size, piece
        self.attempts, self.wait, self.position = attempts, wait, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise ValueError('Negative seek position')
        self.position = base + offset
        return self.position

    def _get(self, start, end):
        for attempt in range(self.attempts):
            try:
                data = self.fetch(start, end)
                if len(data) != end - start:
                    raise OSError(f'Got {len(data)} of {end - start} bytes')
                return data
            except Exception as error:
                if attempt == self.attempts - 1:
                    raise
                pause = min(60, 2 ** attempt)
                print(f'download stalled ({type(error).__name__}); retrying in {pause}s', flush=True)
                self.wait(pause)

    def read(self, size=-1):
        end = self.size if size is None or size < 0 else min(self.size, self.position + size)
        parts = []
        while self.position < end:
            stop = min(end, self.position + self.piece)
            parts.append(self._get(self.position, stop))
            self.position = stop
        return b''.join(parts)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)
