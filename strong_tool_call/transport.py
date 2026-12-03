"""Direct HTTP(S), environment-supplied credentials, no automatic retries."""
import http.client
import json
import socket
import threading
from urllib.parse import urlsplit, urlunsplit


class APIError(Exception):
    def __init__(self, status):
        self.status = status
        super().__init__(f'HTTP {status}')


def endpoint(base_url):
    url = urlsplit(base_url)
    if url.scheme not in ('http', 'https') or not url.hostname:
        raise ValueError('base-url must be an HTTP(S) API root, e.g. http://localhost:8000/v1')
    if url.username or url.password or url.query or url.fragment:
        raise ValueError('Do not put credentials, queries, or fragments in base-url; use an API key environment variable')
    url.port  # Validate numeric port before creating any outputs.
    path = url.path.rstrip('/')
    if path.endswith('/chat/completions'):
        raise ValueError('base-url must be the API root, not the chat/completions endpoint')
    if not path:
        path = '/v1'
    return urlunsplit((url.scheme, url.netloc, path + '/chat/completions', '', ''))


def post(base_url, payload, *, timeout, api_key=None):
    url = urlsplit(endpoint(base_url))
    cls = http.client.HTTPSConnection if url.scheme == 'https' else http.client.HTTPConnection
    connection = cls(url.hostname, url.port, timeout=timeout)
    expired = threading.Event()
    active_socket = [None]

    def abort():
        expired.set()
        sock = active_socket[0] or connection.sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        connection.close()

    headers = {'Content-Type': 'application/json'}
    if api_key:
        headers['Authorization'] = 'Bearer ' + api_key
    timer = threading.Timer(timeout, abort)
    timer.daemon = True
    timer.start()
    try:
        connection.connect()
        active_socket[0] = connection.sock
        if expired.is_set():
            raise TimeoutError('request deadline exceeded')
        connection.request('POST', url.path, json.dumps(payload, ensure_ascii=False).encode(), headers)
        response = connection.getresponse()
        # Do not log error bodies: gateways can echo request credentials.
        if not 200 <= response.status < 300:
            raise APIError(response.status)
        body = response.read()
        if expired.is_set():
            raise TimeoutError('request deadline exceeded')
        return json.loads(body)
    except Exception as exc:
        if expired.is_set():
            raise TimeoutError('request deadline exceeded') from exc
        raise
    finally:
        timer.cancel()
        connection.close()
