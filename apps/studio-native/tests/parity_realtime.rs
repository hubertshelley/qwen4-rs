//! The Realtime page's parity with the web Studio: a server event missing a
//! field still lands on the timeline and leaves the call in the right state,
//! the timeline goes on across calls with wall-clock stamps, and picking a
//! WAV runs the thinker at once. The server is a websocket of the test's
//! own, and the call's audio is a stand-in, so no device is opened.

#![allow(clippy::unwrap_used)]

mod common;

use std::{
    io::{Read, Write},
    net::TcpListener,
    sync::{
        Arc, Mutex,
        mpsc::{self, Receiver, Sender},
    },
    thread,
};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use common::*;
use nsh_testing::{Headless, StubResponse};
use tensa_studio_native::{
    audio::{mic::MicStream, output::PcmPlayer},
    store::realtime,
};

const CHAT_OK: &str = r#"{"model":"fish-thinker","content":"The clip says hello.","reasoning_content":"A greeting.","tool_calls":[{"name":"look_up","arguments":{"q":"hello"}}],"generated_tokens":42}"#;

/// The websocket of the test: what the server sends, as the test dictates,
/// and what the client sent, for the test to read.
#[derive(Debug)]
struct Server {
    /// `http://127.0.0.1:<port>`, to point the client at.
    url: String,
    /// Hands the server a text frame to send down every open socket.
    send: Sender<String>,
    /// What the client sent, as text frames, in order.
    received: Arc<Mutex<Vec<String>>>,
}

impl Server {
    /// Starts the server on a port of its own, accepting every connection.
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (send, outgoing) = mpsc::channel::<String>();
        let received = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&received);
        thread::spawn(move || serve(&listener, &outgoing, &log));
        Self {
            url,
            send,
            received,
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        // The thread ends with its listener once the test is done with it.
        let _ = self.send.send(String::new());
    }
}

type Shared = Arc<Mutex<Vec<String>>>;

/// Accepts connections until the channel from the test ends; each socket
/// gets the handshake, then whatever the test sends, while what the client
/// sends is noted.
fn serve(listener: &TcpListener, outgoing: &Receiver<String>, log: &Shared) {
    listener.set_nonblocking(true).unwrap();
    let mut sockets: Vec<Socket> = Vec::new();
    let mut pending = String::new();
    loop {
        match listener.accept() {
            Ok((socket, _)) => {
                socket.set_nonblocking(true).unwrap();
                sockets.push(Socket {
                    stream: socket,
                    request: Vec::new(),
                    up: false,
                });
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(error) => panic!("the test server: {error}"),
        }
        match outgoing.try_recv() {
            Ok(frame) if frame.is_empty() => return,
            Ok(frame) => pending = frame,
            Err(mpsc::TryRecvError::Disconnected) => return,
            Err(mpsc::TryRecvError::Empty) => {}
        }
        for socket in &mut sockets {
            if !socket.up && !handshake(socket) {
                continue;
            }
            socket.up = true;
            if !pending.is_empty() {
                let _ = write_text(&mut socket.stream, &pending);
            }
            let _ = drain(&mut socket.stream, log);
        }
        if !pending.is_empty() {
            pending.clear();
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// A client's socket: what of its handshake has come in, and whether it
/// is up.
struct Socket {
    stream: std::net::TcpStream,
    request: Vec<u8>,
    up: bool,
}

/// The websocket handshake: reads what has come of the request so far and
/// answers once it is whole; whether the socket is up.
fn handshake(socket: &mut Socket) -> bool {
    let mut buffer = [0_u8; 4096];
    match socket.stream.read(&mut buffer) {
        Ok(0) => return false,
        Ok(read) => socket.request.extend_from_slice(&buffer[..read]),
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
            ) => {}
        Err(error) => panic!("the test server: {error}"),
    }
    let request = String::from_utf8_lossy(&socket.request).into_owned();
    if !request.contains("\r\n\r\n") {
        return false;
    }
    let key = request
        .lines()
        .find_map(|line| line.strip_prefix("Sec-WebSocket-Key: "))
        .unwrap_or_default()
        .trim();
    let accept = BASE64.encode(sha1(
        format!("{key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11").as_bytes(),
    ));
    let reply = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: \
         Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
    );
    socket.stream.write_all(reply.as_bytes()).unwrap();
    true
}

/// Notes the client's text frames, as far as the socket has them.
fn drain(socket: &mut std::net::TcpStream, log: &Shared) -> std::io::Result<()> {
    let mut buffer = [0_u8; 16_384];
    loop {
        match socket.read(&mut buffer) {
            Ok(0) => return Ok(()),
            Ok(read) => {
                let Ok(mut log) = log.lock() else {
                    return Ok(());
                };
                let mut offset = 0;
                while offset + 2 <= read {
                    let (frame, next) = frame_of(&buffer[offset..read]);
                    let Some(frame) = frame else { break };
                    log.push(frame);
                    offset += next;
                }
            }
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                ) =>
            {
                return Ok(());
            }
            Err(error) => return Err(error),
        }
    }
}

/// One client frame from `bytes` (masked, as clients send): its text and
/// where the next frame begins.
fn frame_of(bytes: &[u8]) -> (Option<String>, usize) {
    let Some(([first, second], rest)) = bytes.split_first_chunk::<2>() else {
        return (None, 0);
    };
    let masked = second & 0x80 != 0;
    let (length, rest) = match second & 0x7f {
        126 => {
            let Some(([hi, lo], tail)) = rest.split_first_chunk::<2>() else {
                return (None, 0);
            };
            (usize::from(u16::from_be_bytes([*hi, *lo])), tail)
        }
        length => (usize::from(length), rest),
    };
    let mask_len = if masked { 4 } else { 0 };
    if rest.len() < mask_len + length {
        return (None, 0);
    }
    let (mask, payload) = rest.split_at(mask_len);
    let text = payload[..length]
        .iter()
        .enumerate()
        .map(|(index, byte)| byte ^ mask.get(index % 4).copied().unwrap_or(0))
        .collect::<Vec<_>>();
    (
        (first & 0x0f == 0x01).then(|| String::from_utf8_lossy(&text).into_owned()),
        2 + if matches!(second & 0x7f, 126) { 2 } else { 0 } + mask_len + length,
    )
}

/// Writes one text frame, unmasked, as a server sends.
fn write_text(socket: &mut std::net::TcpStream, text: &str) -> std::io::Result<()> {
    let payload = text.as_bytes();
    let mut frame = vec![0x81_u8];
    if payload.len() < 126 {
        frame.push(u8::try_from(payload.len()).unwrap_or(126));
    } else {
        frame.push(126);
        frame.extend(
            u16::try_from(payload.len())
                .unwrap_or(u16::MAX)
                .to_be_bytes(),
        );
    }
    frame.extend_from_slice(payload);
    socket.write_all(&frame)
}

/// SHA-1, as the websocket handshake's accept key needs it.
#[allow(
    clippy::many_single_char_names,
    reason = "the digest's words carry the standard's names"
)]
fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [
        0x6745_2301,
        0xEFCD_AB89,
        0x98BA_DCFE,
        0x1032_5476,
        0xC3D2_E1F0,
    ];
    let mut message = data.to_vec();
    let bits = u64::try_from(data.len()).unwrap_or(u64::MAX) * 8;
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bits.to_be_bytes());
    for block in message.chunks(64) {
        let mut w = [0_u32; 80];
        for (index, word) in block.chunks(4).enumerate() {
            w[index] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for index in 16..80 {
            w[index] = (w[index - 3] ^ w[index - 8] ^ w[index - 14] ^ w[index - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (index, word) in w.iter().enumerate() {
            let (f, k) = match index {
                0..=19 => ((b & c) | (!b & d), 0x5A82_7999_u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(*word);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }
    let mut digest = [0_u8; 20];
    for (index, word) in h.iter().enumerate() {
        digest[index * 4..index * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

/// The app with a Realtime server of the test's own behind it, its audio a
/// stand-in, and the client pointed at the server.
fn start_at(server: &Server) -> Headless {
    realtime::set_call_audio(Arc::new(|| Ok((MicStream::silent(), PcmPlayer::muted()))));
    let mut app = start_with(
        vec![],
        vec![("POST http://127.0.0.1:8420/v1/realtime/chat", ok(CHAT_OK))],
    );
    app.press("role:button[Chat]").unwrap();
    app.press("role:button[Settings]").unwrap();
    app.wait_for("label:Server").unwrap();
    app.clear("label:Server").unwrap();
    app.type_text("label:Server", &server.url).unwrap();
    app.press("role:button[Save]").unwrap();
    app.press("role:button[Realtime]").unwrap();
    app.wait_for("role:button[Start Full-Duplex Call]").unwrap();
    app
}

/// A `200` with `body`.
fn ok(body: &str) -> StubResponse {
    let mut response = StubResponse::default();
    response.status = 200;
    response.body = body.as_bytes().to_vec();
    response
}

/// Whether `text` is a wall-clock stamp, `HH:MM:SS`.
fn is_clock(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() == 8
        && bytes.iter().enumerate().all(|(index, byte)| {
            if index == 2 || index == 5 {
                *byte == b':'
            } else {
                byte.is_ascii_digit()
            }
        })
        && text.as_bytes()[0] <= b'2'
        && text.as_bytes()[3] <= b'5'
        && text.as_bytes()[6] <= b'5'
}

/// Waits until `what` is on screen.
fn wait_text(app: &mut Headless, what: &str) {
    app.wait_until(what, WAIT, |screen| screen.shows(what))
        .unwrap();
}

/// Whether the client sent a frame containing `needle`.
fn sent(server: &Server, needle: &str) -> bool {
    server
        .received
        .lock()
        .unwrap()
        .iter()
        .any(|frame| frame.contains(needle))
}

#[test]
fn a_response_done_without_its_heard_transcript_lands_a_row_and_returns_to_idle() {
    let server = Server::start();
    let mut app = start_at(&server);
    app.press("role:button[Start Full-Duplex Call]").unwrap();
    app.wait_until("the session.update", WAIT, |_| {
        sent(&server, "session.update")
    })
    .unwrap();
    server
        .send
        .send(r#"{"type":"session.created","session_id":"s-1","model":"fish"}"#.to_owned())
        .unwrap();
    wait_text(&mut app, "Session Ready");
    app.wait_for("text:IDLE").unwrap();
    server
        .send
        .send(r#"{"type":"response.created","response_id":"r-1"}"#.to_owned())
        .unwrap();
    app.wait_for("text:ASSISTANT SPEAKING").unwrap();
    // No `heard_transcript`, and no `status` either: the event is still
    // read, lands a row with the web's "(empty)", and the call is idle again
    // rather than stuck in `assistant_speaking`.
    server
        .send
        .send(r#"{"type":"response.done","response_id":"r-1"}"#.to_owned())
        .unwrap();
    wait_text(&mut app, "Response Done");
    app.wait_for("text:(empty)").unwrap();
    app.wait_for("text:IDLE").unwrap();
    app.wait_for_gone("text:ASSISTANT SPEAKING", WAIT).unwrap();
    // The stamp is the wall clock, not seconds into the call.
    assert!(
        app.screen().texts().iter().any(|text| is_clock(text)),
        "no wall-clock stamp: {:?}",
        app.screen().texts()
    );
    assert!(
        !app.screen()
            .texts()
            .iter()
            .any(|text| text.starts_with('+')),
        "an elapsed stamp is still shown: {:?}",
        app.screen().texts()
    );
}

#[test]
fn an_error_without_its_code_shows_the_webs_fallbacks() {
    let server = Server::start();
    let mut app = start_at(&server);
    app.press("role:button[Start Full-Duplex Call]").unwrap();
    app.wait_until("the socket", WAIT, |_| sent(&server, "session.update"))
        .unwrap();
    server
        .send
        .send(r#"{"type":"error","error":{"message":"odd bytes"}}"#.to_owned())
        .unwrap();
    wait_text(&mut app, "odd bytes");
    assert_eq!(app.screen().count("text:error").unwrap(), 1);
    server.send.send(r#"{"type":"error"}"#.to_owned()).unwrap();
    wait_text(&mut app, "unknown");
    assert_eq!(app.screen().count("text:unknown").unwrap(), 1);
}

#[test]
fn a_second_call_keeps_the_first_calls_rows() {
    let server = Server::start();
    let mut app = start_at(&server);
    app.press("role:button[Start Full-Duplex Call]").unwrap();
    app.wait_until("the socket", WAIT, |_| sent(&server, "session.update"))
        .unwrap();
    server
        .send
        .send(r#"{"type":"session.created","session_id":"s-1","model":"fish"}"#.to_owned())
        .unwrap();
    wait_text(&mut app, "Session Ready");
    server
        .send
        .send(r#"{"type":"response.done","response_id":"r-1","status":"completed"}"#.to_owned())
        .unwrap();
    app.wait_until("the first call's row", WAIT, |screen| {
        screen.count("text:Response Done").unwrap() == 1
    })
    .unwrap();
    app.press("role:button[Hang Up]").unwrap();
    app.wait_for("role:button[Start Full-Duplex Call]").unwrap();
    app.press("role:button[Start Full-Duplex Call]").unwrap();
    // The second call's socket: the server's handshake again.
    app.wait_until("the second call's row", WAIT, |screen| {
        screen.count("text:Connecting").unwrap() == 2
    })
    .unwrap();
    server
        .send
        .send(r#"{"type":"session.created","session_id":"s-2","model":"fish"}"#.to_owned())
        .unwrap();
    app.wait_until("the second session", WAIT, |screen| {
        screen.count("text:Session Ready").unwrap() == 2
    })
    .unwrap();
    // The first call's rows are still there, under the new ones.
    assert_eq!(app.screen().count("text:Response Done").unwrap(), 1);
    server
        .send
        .send(r#"{"type":"response.done","response_id":"r-2","status":"cancelled"}"#.to_owned())
        .unwrap();
    app.wait_until("both calls' rows", WAIT, |screen| {
        screen.count("text:Response Done").unwrap() == 1 && screen.shows("Interrupted (Barge-in)")
    })
    .unwrap();
    // The first call's rows are still there, under the new ones.
    assert_eq!(app.screen().count("text:Connecting").unwrap(), 2);
}

#[test]
#[allow(
    clippy::disallowed_types,
    reason = "a test writes its fixture before the engine, which the async file system needs"
)]
fn picking_a_wav_runs_the_thinker_without_a_second_press() {
    realtime::set_call_audio(Arc::new(|| Ok((MicStream::silent(), PcmPlayer::muted()))));
    let mut app = start_with(
        vec![],
        vec![("POST http://127.0.0.1:8420/v1/realtime/chat", ok(CHAT_OK))],
    );
    app.press("role:button[Realtime]").unwrap();
    app.wait_for("role:button[Upload WAV]").unwrap();
    let file = std::env::temp_dir().join("tensa-studio-parity-clip.wav");
    std::io::Write::write_all(&mut std::fs::File::create(&file).unwrap(), b"RIFFparity").unwrap();
    app.on_pick_paths(vec![file]).unwrap();
    app.press("role:button[Upload WAV]").unwrap();
    // The pick is the run: the request goes out with the clip, and no "Run
    // Thinker" press is needed. (The busy look — "Running Thinker..." and the
    // upload button swapped out — lasts only until the stub answers, which
    // under a loaded machine can be before the first sample: not asserted.)
    wait_for_request(&mut app, "the chat request", |request| {
        request.contains("/v1/realtime/chat")
    });
    let body = last_request_body(&mut app, "/v1/realtime/chat").unwrap();
    assert!(body.contains(r#""format":"wav""#), "{body}");
    assert!(body.contains(&BASE64.encode(b"RIFFparity")), "{body}");
    app.wait_for("text:The clip says hello.").unwrap();
    app.wait_for_gone("text:Running Thinker...", WAIT).unwrap();
    app.wait_for("role:button[Upload WAV]").unwrap();
    app.wait_for("role:button[Run Thinker]").unwrap();
}

#[test]
fn the_webs_sha1_is_the_handshakes() {
    assert_eq!(BASE64.encode(sha1(b"abc")), "qZk+NkcGgWq6PiVxeFDCbJzQ2J0=");
    assert_eq!(BASE64.encode(sha1(b"")), "2jmj7l5rSw0yVb/vlWAYkK/YBwk=");
}

#[test]
fn the_test_server_reads_masked_client_frames() {
    let payload = b"hello";
    let mask = [1, 2, 3, 4];
    let mut bytes = vec![0x81_u8, 0x80 | 5];
    bytes.extend_from_slice(&mask);
    bytes.extend(
        payload
            .iter()
            .enumerate()
            .map(|(index, byte)| byte ^ mask[index % 4]),
    );
    let (text, next) = frame_of(&bytes);
    assert_eq!(text.as_deref(), Some("hello"));
    assert_eq!(next, bytes.len());
    let (none, _) = frame_of(&[0x81, 0x80]);
    assert!(none.is_none());
}
