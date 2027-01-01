//! Each test talks to a loopback server. The library has one state, so they take turns.

use super::*;
use std::net::TcpListener;
use std::thread;

const URI: u32 = 0x200;
const OUT: u32 = 0x308;
const BUF: u32 = 0x1_0000;

struct Fixture {
    client: u32,
    port: u16,
    server: TcpListener,
    _turn: MutexGuard<'static, ()>,
}

/// The library up, with client 1 (0 is taken) and `CellHttpUri` for the server.
fn start(scheme: &[u8]) -> Fixture {
    static TURN: Mutex<()> = Mutex::new(());
    let turn = lock(&TURN);
    guest::reset();
    let _ = cellHttpEnd();
    assert_eq!(cellHttpCreateClient(0x300), NOT_INITIALIZED);
    assert_eq!(
        (cellHttpInit(0, 0), cellHttpInit(0, 0)),
        (CELL_OK, ALREADY_INITIALIZED)
    );
    assert_eq!(
        (cellHttpCreateClient(0x300), cellHttpCreateClient(0x300)),
        (CELL_OK, CELL_OK)
    );
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = server.local_addr().unwrap().port();
    for (ea, s) in [
        (0x100, scheme),
        (0x110, b"127.0.0.1"),
        (0x120, b"player"),
        (0x140, b"/list?q=1"),
    ] {
        guest::write(ea, s);
    }
    for (i, v) in [0x100, 0x110, 0x120, 0, 0x140, u32::from(port)]
        .into_iter()
        .enumerate()
    {
        guest::w32(URI + 4 * i as u32, v);
    }
    Fixture {
        client: guest::r32(0x300),
        port,
        server,
        _turn: turn,
    }
}

impl Fixture {
    fn begin(&self, method: &[u8]) -> u32 {
        guest::write(0x180, &[method, b"\0"].concat());
        assert_eq!(
            cellHttpCreateTransaction(0x304, self.client, 0x180, URI),
            CELL_OK
        );
        guest::r32(0x304)
    }

    /// Accepts one connection, reads `body` bytes past the headers, answers, and returns the
    /// request.
    fn answer(&self, body: usize, reply: Vec<u8>) -> thread::JoinHandle<String> {
        let l = self.server.try_clone().unwrap();
        thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut got = Vec::new();
            let mut b = [0; 4096];
            loop {
                let end = got.windows(4).position(|w| w == b"\r\n\r\n");
                if end.is_some_and(|e| got.len() >= e + 4 + body) {
                    break;
                }
                let n = s.read(&mut b).unwrap();
                assert!(n > 0, "the connection ended early");
                got.extend_from_slice(&b[..n]);
            }
            s.write_all(&reply).unwrap();
            String::from_utf8(got).unwrap()
        })
    }
}

/// The whole body, read `step` bytes at a time.
fn drain(id: u32, step: u32) -> Vec<u8> {
    let mut all = Vec::new();
    loop {
        assert_eq!(cellHttpRecvResponse(id, BUF, step, OUT), CELL_OK);
        match guest::r32(OUT) {
            0 => return all,
            n => all.extend(guest::read(BUF, n)),
        }
    }
}

#[test]
fn a_get_with_its_headers_and_a_long_body() {
    let f = start(b"http");
    let body: Vec<u8> = (0..100_000u32).map(|i| b'a' + (i % 26) as u8).collect();
    let head = b"HTTP/1.1 200 OK\r\nContent-Type: text/xml\r\nX-Region:  us\r\nContent-Length: 100000\r\n\r\n";
    let id = f.begin(b"GET");
    let server = f.answer(0, [&head[..], &body].concat());
    assert_eq!(cellHttpSendRequest(id, 0, 0, OUT), CELL_OK);
    let sent = server.join().unwrap();
    assert!(sent.starts_with("GET /list?q=1 HTTP/1.1\r\n"), "{sent}");
    assert!(
        sent.contains(&format!("\r\nHost: 127.0.0.1:{}\r\n", f.port)),
        "{sent}"
    );
    assert_eq!(cellHttpResponseGetStatusCode(id, OUT), CELL_OK);
    assert_eq!(guest::r32(OUT), 200);
    assert_eq!(cellHttpResponseGetContentLength(id, 0x310), CELL_OK);
    assert_eq!((guest::r32(0x310), guest::r32(0x314)), (0, 100_000));
    assert_eq!(
        cellHttpResponseGetAllHeaders(id, 0, 0x318, 0, 0, 0x31C),
        CELL_OK
    );
    let need = guest::r32(0x31C);
    assert_eq!(
        cellHttpResponseGetAllHeaders(id, 0x320, 0x318, 0x1000, need - 1, 0),
        NO_BUFFER
    );
    assert_eq!(
        cellHttpResponseGetAllHeaders(id, 0x320, 0x318, 0x1000, need, 0),
        CELL_OK
    );
    assert_eq!((guest::r32(0x318), guest::r32(0x320)), (3, 0x1000));
    let s = |at| guest::cstr(guest::r32(at), 64);
    assert_eq!(
        (s(0x1008), s(0x100C)),
        (b"X-Region".to_vec(), b"us".to_vec())
    );
    assert!(drain(id, 70_000) == body, "the body differs");
    assert_eq!(cellHttpDestroyTransaction(id), CELL_OK);
    assert_eq!(cellHttpRecvResponse(id, 0, 0, 0), NOT_FOUND);
}

#[test]
fn a_clients_headers_go_out_with_its_requests_only() {
    use settings::*;
    let f = start(b"http");
    guest::write(0x400, b"Old/1\0");
    guest::write(0x410, b"New/2\0");
    guest::write(0x420, b"X-Game\0");
    guest::w32(0x430, 0x420);
    guest::w32(0x434, 0x410);
    assert_eq!(cellHttpClientSetUserAgent(f.client, 0x400), CELL_OK);
    assert_eq!(cellHttpClientSetUserAgent(f.client, 0x410), CELL_OK);
    assert_eq!(cellHttpClientSetHeader(f.client, 0x430), CELL_OK);
    assert_eq!(cellHttpClientSetHeader(f.client, 0), INVALID_PARAMETER);
    assert_eq!(cellHttpClientSetUserAgent(99, 0x400), NOT_FOUND);
    assert_eq!(cellHttpClientSetKeepAlive(f.client, 1), CELL_OK);
    assert_eq!(cellHttpClientSetProxy(99, 0), NOT_FOUND);
    let id = f.begin(b"GET");
    let server = f.answer(0, b"HTTP/1.1 204 None\r\n\r\n".to_vec());
    assert_eq!(cellHttpSendRequest(id, 0, 0, OUT), CELL_OK);
    let sent = server.join().unwrap();
    assert!(
        sent.contains("\r\nUser-Agent: New/2\r\nX-Game: New/2\r\n"),
        "{sent}"
    );
    assert!(!sent.contains("Old/1"), "{sent}");
    assert!(cellHttpClientPollConnections(f.client, 0x440, 0) < 0);
    assert_eq!(cellHttpClientCloseAllConnections(f.client), CELL_OK);
    // The next client with this id starts afresh.
    assert_eq!(cellHttpDestroyClient(f.client), CELL_OK);
    assert_eq!(cellHttpCreateClient(0x300), CELL_OK);
    assert_eq!(guest::r32(0x300), f.client);
    assert!(settings::headers(f.client).is_empty());
}

/// The C passed the guest address to `send` as a host pointer.
#[test]
fn a_post_body_in_two_parts_on_one_connection() {
    let f = start(b"http");
    let id = f.begin(b"POST");
    let server = f.answer(8, b"HTTP/1.1 204 No Content\r\n\r\n".to_vec());
    guest::write(0x800, b"abcdefgh");
    assert_eq!(cellHttpRequestSetContentLength(id, 8), CELL_OK);
    guest::w32(0x400, 0x120);
    guest::w32(0x404, 0x140);
    assert_eq!(cellHttpRequestAddHeader(id, 0x400), CELL_OK);
    assert_eq!(cellHttpSendRequest(id, 0x800, 5, OUT), CELL_OK);
    assert_eq!(guest::r32(OUT), 5);
    assert_eq!(cellHttpSendRequest(id, 0x805, 3, OUT), CELL_OK);
    let sent = server.join().unwrap();
    assert!(
        sent.contains("\r\nContent-Length: 8\r\n") && sent.contains("\r\nplayer: /list?q=1\r\n"),
        "{sent}"
    );
    assert!(sent.ends_with("\r\n\r\nabcdefgh"), "{sent}");
    assert_eq!(drain(id, 64), b"");
    assert_eq!(
        cellHttpResponseGetContentLength(id, 0x310),
        NO_CONTENT_LENGTH
    );
}

#[test]
fn a_chunked_body_arrives_without_its_framing() {
    let f = start(b"http");
    for step in [1, 7, 4096] {
        let id = f.begin(b"GET");
        let reply = "HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n\
                     5;x=y\r\nhello\r\nb\r\n, big world\r\n0\r\nTrailer: 1\r\n\r\n";
        let server = f.answer(0, reply.as_bytes().to_vec());
        assert_eq!(cellHttpSendRequest(id, 0, 0, 0), CELL_OK);
        server.join().unwrap();
        assert_eq!(drain(id, step), b"hello, big world");
        assert_eq!(cellHttpDestroyTransaction(id), CELL_OK);
    }
}

/// The length as a header of the title's own: the second part went out as a new request.
#[test]
fn a_length_in_a_header_counts_too() {
    let f = start(b"http");
    let id = f.begin(b"POST");
    let server = f.answer(8, b"HTTP/1.1 204 No Content\r\n\r\n".to_vec());
    guest::write(0x800, b"abcdefgh");
    guest::write(0x500, b"Content-Length\0");
    guest::write(0x520, b"8\0");
    guest::w32(0x400, 0x500);
    guest::w32(0x404, 0x520);
    assert_eq!(cellHttpRequestAddHeader(id, 0x400), CELL_OK);
    assert_eq!(cellHttpSendRequest(id, 0x800, 5, OUT), CELL_OK);
    assert_eq!(cellHttpSendRequest(id, 0x805, 3, OUT), CELL_OK);
    let sent = server.join().unwrap();
    assert!(sent.ends_with("\r\n\r\nabcdefgh"), "{sent}");
}

/// The server closed before the end: that read as a whole body.
#[test]
fn a_body_cut_short_is_an_error() {
    let f = start(b"http");
    for reply in [
        "HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nabcd",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n9\r\nabcd",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nabcd\r\n",
    ] {
        let id = f.begin(b"GET");
        let server = f.answer(0, reply.as_bytes().to_vec());
        assert_eq!(cellHttpSendRequest(id, 0, 0, 0), CELL_OK);
        server.join().unwrap();
        assert_eq!(cellHttpRecvResponse(id, BUF, 4, OUT), CELL_OK);
        assert_eq!(guest::read(BUF, 4), b"abcd");
        assert_eq!(cellHttpRecvResponse(id, BUF, 4, OUT), RECV_FAILED);
        assert_eq!(cellHttpDestroyTransaction(id), CELL_OK);
    }
}

/// A read that times out between chunks, or in the trailers, goes on where it was.
#[test]
fn a_pause_between_chunks_loses_nothing() {
    let f = start(b"http");
    assert_eq!(cellHttpClientSetRecvTimeout(f.client, 20_000), CELL_OK);
    let id = f.begin(b"GET");
    let l = f.server.try_clone().unwrap();
    let (next, parts) = std::sync::mpsc::channel::<&[u8]>();
    let server = thread::spawn(move || {
        let (mut s, _) = l.accept().unwrap();
        for p in parts {
            s.write_all(p).unwrap();
        }
    });
    let head = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n";
    next.send(head.as_bytes()).unwrap();
    next.send(b"4\r\nabcd\r\n").unwrap();
    assert_eq!(cellHttpSendRequest(id, 0, 0, 0), CELL_OK);
    let read = || {
        let r = cellHttpRecvResponse(id, BUF, 16, OUT);
        (r, guest::read(BUF, guest::r32(OUT).min(16)))
    };
    // Until the bytes sent have come, however long that takes.
    let until = |want: &[u8]| {
        for _ in 0..200 {
            let (r, got) = read();
            if r == CELL_OK {
                assert_eq!(got, want);
                return;
            }
        }
        panic!("nothing came");
    };
    until(b"abcd");
    assert_ne!(read().0, CELL_OK, "nothing more yet");
    next.send(b"5\r\nefghi\r\n0\r\nA: b\r\n").unwrap();
    until(b"efghi");
    assert_ne!(read().0, CELL_OK, "the trailers haven't ended");
    next.send(b"\r\n").unwrap();
    until(b"");
    drop(next);
    server.join().unwrap();
}

#[test]
fn a_body_ends_with_the_connection_and_a_head_has_none() {
    let f = start(b"http");
    for (method, want) in [(&b"GET"[..], &b"until close"[..]), (b"HEAD", b"")] {
        let id = f.begin(method);
        let server = f.answer(0, b"HTTP/1.0 200 OK\r\n\r\nuntil close".to_vec());
        assert_eq!(cellHttpSendRequest(id, 0, 0, 0), CELL_OK);
        server.join().unwrap();
        assert_eq!(drain(id, 4), want);
    }
}

/// The C sent these in the clear.
#[test]
fn https_does_not_go_out_unencrypted() {
    let f = start(b"https");
    f.server.set_nonblocking(true).unwrap();
    let id = f.begin(b"GET");
    assert_eq!(cellHttpSendRequest(id, 0, 0, OUT), CONNECTION_FAILED);
    assert!(f.server.accept().is_err(), "nothing connected");
    assert_eq!(cellHttpRecvResponse(id, BUF, 4, OUT), CONNECTION_FAILED);
}

#[test]
fn an_abort_ends_a_blocked_read() {
    let f = start(b"http");
    let id = f.begin(b"GET");
    let l = f.server.try_clone().unwrap();
    let silent = thread::spawn(move || l.accept().unwrap());
    assert_eq!(cellHttpSendRequest(id, 0, 0, 0), CELL_OK);
    let _open = silent.join().unwrap();
    let other = thread::spawn(move || {
        thread::sleep(Duration::from_millis(50));
        cellHttpAbortTransaction(id)
    });
    assert_eq!(cellHttpRecvResponse(id, BUF, 4, 0), ABORTED);
    assert_eq!(other.join().unwrap(), CELL_OK);
    assert_eq!(cellHttpSendRequest(id, 0, 0, 0), ABORTED);
}

#[test]
fn a_silent_server_times_out() {
    let f = start(b"http");
    assert_eq!(cellHttpClientSetRecvTimeout(f.client, 20_000), CELL_OK);
    assert_eq!(cellHttpClientSetRecvTimeout(7, 1), NOT_FOUND);
    let id = f.begin(b"GET");
    assert_eq!(cellHttpSendRequest(id, 0, 0, 0), CELL_OK);
    assert_eq!(cellHttpResponseGetStatusCode(id, OUT), RECV_FAILED);
    assert_eq!(cellHttpDestroyClient(f.client), CELL_OK);
    assert_eq!(
        cellHttpSendRequest(id, 0, 0, 0),
        NOT_FOUND,
        "its transactions went too"
    );
}
