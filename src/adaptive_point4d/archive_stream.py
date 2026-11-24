"""Resume interrupted immutable HTTP archive parts without losing gzip state."""
import io
import re
import time


class ArchiveIntegrityError(ValueError):
    pass


class HTTPArchiveParts(io.RawIOBase):
    """A bounded-read stream over named URLs with verified byte-range retries.

    Only bytes delivered to the caller advance the offset. A failed raw read may
    have consumed transport bytes; reconnecting at the delivered offset prevents
    either duplicating or omitting bytes supplied to the live gzip decoder.
    """
    def __init__(self, parts, *, get, max_retries=8, sleep=time.sleep, on_event=None):
        self.parts=iter(parts);self.get=get;self.max_retries=max_retries
        self.sleep=sleep;self.on_event=on_event or (lambda message:None)
        self.response=None;self.name=None;self.url=None;self.offset=0
        self.size=None;self.etag=None;self.total=0;self.failures=0

    def readable(self):return True

    def _disconnect(self):
        if self.response is not None:self.response.close();self.response=None

    def _connect(self):
        headers={'Accept-Encoding':'identity'}
        if self.offset:headers['Range']=f'bytes={self.offset}-'
        # Resolve a fresh redirect after interruption; never reuse an expired URL.
        suffix=('&' if '?' in self.url else '?')+f'download=true&point4d_resume={self.offset}&attempt={self.failures}'
        response=self.get(self.url+suffix,stream=True,headers=headers,timeout=(30,120))
        try:
            response.raise_for_status()
            if response.status_code==206:
                match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                if not match or int(match[1])!=self.offset:raise ArchiveIntegrityError('wrong resumed byte range')
                size=int(match[3])
                if int(match[2])<self.offset or int(match[2])>=size:raise ArchiveIntegrityError('invalid range endpoint')
            elif response.status_code==200 and self.offset==0:
                value=response.headers.get('Content-Length','')
                if not value.isdigit():raise ArchiveIntegrityError('archive response lacks a byte length')
                size=int(value)
            else:raise ArchiveIntegrityError('server ignored the required byte range')
            etag=response.headers.get('ETag')
            if self.size is not None and size!=self.size:raise ArchiveIntegrityError('archive part size changed')
            if self.etag is not None and etag is not None and self.etag!=etag:raise ArchiveIntegrityError('archive part identity changed')
            self.size=size
            if self.etag is None:self.etag=etag
            self.response=response
            self.on_event(f'ARCHIVE {self.name} offset={self.offset} bytes={size}')
        except Exception:
            response.close();raise

    def read(self,n=-1):
        if n<0:raise ValueError('bounded archive read size required')
        if n==0:return b''
        while True:
            if self.name is None:
                try:self.name,self.url=next(self.parts)
                except StopIteration:return b''
                self.offset=0;self.size=None;self.etag=None;self.failures=0
            if self.size is not None and self.offset==self.size:
                self._disconnect();self.name=None;continue
            try:
                if self.response is None:self._connect()
                if self.offset==self.size:continue
                data=self.response.raw.read(n)
                if not data:raise OSError('archive response ended before its declared size')
                if self.offset+len(data)>self.size:raise ArchiveIntegrityError('archive response exceeds declared size')
                self.offset+=len(data);self.total+=len(data);self.failures=0
                return data
            except ArchiveIntegrityError:
                self._disconnect();raise
            except Exception as error:
                self._disconnect();self.failures+=1
                if self.failures>self.max_retries:
                    raise OSError(f'archive retries exhausted for {self.name} at byte {self.offset}') from error
                self.on_event(f'RETRY_ARCHIVE {self.name} offset={self.offset} attempt={self.failures} error={type(error).__name__}')
                self.sleep(min(2**self.failures,30))

    def close(self):
        self._disconnect();super().close()
