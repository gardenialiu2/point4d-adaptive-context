"""Synthetic transport failures: preserve exact compressed bytes on reconnect."""
import io
import pytest
from adaptive_point4d.archive_stream import HTTPArchiveParts,ArchiveIntegrityError


class Response:
    def __init__(self,data,status=200,headers=None):
        self.raw=io.BytesIO(data);self.status_code=status;self.headers=headers or {'Content-Length':str(len(data)),'ETag':'same'};self.closed=False
    def raise_for_status(self):pass
    def close(self):self.closed=True


def test_connection_failure_resumes_at_last_delivered_byte():
    first=Response(b'abc',headers={'Content-Length':'8','ETag':'same'})
    second=Response(b'defgh',206,{'Content-Range':'bytes 3-7/8','ETag':'same'})
    calls=[];responses=iter([first,second])
    def get(url,**kw):calls.append(kw['headers']);return next(responses)
    stream=HTTPArchiveParts([('part','https://example.invalid/part')],get=get,sleep=lambda _:None)
    assert stream.read(3)==b'abc'
    # EOF before declared Content-Length is also an interrupted connection.
    assert stream.read(5)==b'defgh'
    assert stream.read(1)==b'' and stream.total==8
    assert calls[1]['Range']=='bytes=3-' and first.closed and second.closed


@pytest.mark.parametrize('status,headers',[(200,{'Content-Length':'8'}),(206,{'Content-Range':'bytes 0-7/8'}),(206,{'Content-Range':'bytes 3-8/9'})])
def test_incorrect_resume_response_fails_closed(status,headers):
    responses=iter([Response(b'abc',headers={'Content-Length':'8'}),Response(b'defgh',status,headers)])
    stream=HTTPArchiveParts([('part','https://example.invalid/part')],get=lambda *a,**k:next(responses),sleep=lambda _:None)
    assert stream.read(3)==b'abc'
    with pytest.raises(ArchiveIntegrityError):stream.read(5)
    assert stream.total==3


def test_exact_part_boundaries_are_concatenated_without_retry():
    responses=iter([Response(b'ab'),Response(b'cde')])
    stream=HTTPArchiveParts([('a','https://example.invalid/a'),('b','https://example.invalid/b')],get=lambda *a,**k:next(responses))
    assert stream.read(10)+stream.read(10)==b'abcde'
    assert stream.read(10)==b''
