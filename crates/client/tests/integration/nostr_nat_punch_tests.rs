//! End-to-end integration test exercising `crates/client/src/adapters.rs`'s live Host + Guest
//! Nostr kind `30720`/`30721` NAT signaling, `poll_nat_signals`, `send_udp_hole_punch_burst`,
//! and QUIC P2P endpoint discovery against a real local RFC 6455 WebSocket NIP-01 Nostr relay.

#![forbid(unsafe_code)]

use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rw_client::NetBridge;
use rw_client::adapters::build_tactical_arena;
use rw_net::{
    NOSTR_KIND_LOBBY_ANNOUNCEMENT, NOSTR_KIND_NAT_SIGNAL_ENVELOPE, NostrEvent, UDP_PUNCH_MAGIC,
    encode_udp_punch_packet, parse_nat_signal,
};
use rw_types::{BiomeKind, NatSignalKind, P2pMode, RoomTicket};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// Pure-Rust RFC 3174 SHA-1 used exclusively for the RFC 6455 `Sec-WebSocket-Accept` handshake.
#[allow(clippy::many_single_char_names)]
fn sha1_digest(input: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(input.len() + 72);
    msg.extend_from_slice(input);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.as_chunks::<64>().0 {
        let mut w = [0_u32; 80];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999_u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1_u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC_u32),
                _ => (b ^ c ^ d, 0xCA62_C1D6_u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0_u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

async fn ws_server_handshake(stream: &mut TcpStream) -> Result<(), String> {
    let mut req = Vec::with_capacity(1_024);
    let mut buf = [0_u8; 512];
    loop {
        let n = stream
            .read(&mut buf)
            .await
            .map_err(|e| format!("ws read error: {e}"))?;
        if n == 0 {
            return Err(String::from("EOF during WS upgrade"));
        }
        req.extend_from_slice(&buf[..n]);
        if req.windows(4).any(|w| w == b"\r\n\r\n") || req.len() > 16_384 {
            break;
        }
    }
    let text = String::from_utf8_lossy(&req);
    let mut key = None;
    for line in text.lines() {
        if let Some((name, val)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("sec-websocket-key")
        {
            key = Some(val.trim().to_owned());
            break;
        }
    }
    let key = key.ok_or_else(|| String::from("missing Sec-WebSocket-Key"))?;
    let mut accept_src = key;
    accept_src.push_str("258EAFA5-E914-47DA-95CA-C5AB0DC85B11");
    let accept = base64_encode(&sha1_digest(accept_src.as_bytes()));
    let response = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
    );
    stream
        .write_all(response.as_bytes())
        .await
        .map_err(|e| format!("ws write handshake error: {e}"))
}

async fn ws_read_frame(stream: &mut TcpStream) -> Option<(u8, Vec<u8>)> {
    let mut hdr = [0_u8; 2];
    stream.read_exact(&mut hdr).await.ok()?;
    let opcode = hdr[0] & 0x0F;
    let masked = (hdr[1] & 0x80) != 0;
    let mut len = u64::from(hdr[1] & 0x7F);
    if len == 126 {
        let mut ext = [0_u8; 2];
        stream.read_exact(&mut ext).await.ok()?;
        len = u64::from(u16::from_be_bytes(ext));
    } else if len == 127 {
        let mut ext = [0_u8; 8];
        stream.read_exact(&mut ext).await.ok()?;
        len = u64::from_be_bytes(ext);
    }
    if len > 2 * 1024 * 1024 {
        return None;
    }
    let mask = if masked {
        let mut m = [0_u8; 4];
        stream.read_exact(&mut m).await.ok()?;
        Some(m)
    } else {
        None
    };
    let payload_len = usize::try_from(len).ok()?;
    let mut payload = vec![0_u8; payload_len];
    stream.read_exact(&mut payload).await.ok()?;
    if let Some(m) = mask {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= m[i & 3];
        }
    }
    Some((opcode, payload))
}

async fn ws_write_frame(stream: &mut TcpStream, opcode: u8, payload: &[u8]) -> std::io::Result<()> {
    let mut frame = Vec::with_capacity(10 + payload.len());
    frame.push(0x80 | (opcode & 0x0F));
    if let Ok(small_len) = u8::try_from(payload.len())
        && small_len < 126
    {
        frame.push(small_len);
    } else if let Ok(med_len) = u16::try_from(payload.len()) {
        frame.push(126);
        frame.extend_from_slice(&med_len.to_be_bytes());
    } else {
        frame.push(127);
        frame.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    }
    frame.extend_from_slice(payload);
    stream.write_all(&frame).await
}

fn event_matches_filter(ev: &NostrEvent, filter: &serde_json::Value) -> bool {
    if let Some(kinds) = filter.get("kinds").and_then(serde_json::Value::as_array)
        && !kinds
            .iter()
            .filter_map(serde_json::Value::as_u64)
            .any(|k| k == u64::from(ev.kind))
    {
        return false;
    }
    if let Some(since) = filter.get("since").and_then(serde_json::Value::as_u64)
        && ev.created_at < since
    {
        return false;
    }
    for (tag_key, filter_field) in [("p", "#p"), ("d", "#d"), ("t", "#t")] {
        if let Some(required) = filter
            .get(filter_field)
            .and_then(serde_json::Value::as_array)
        {
            let allowed: Vec<&str> = required
                .iter()
                .filter_map(serde_json::Value::as_str)
                .collect();
            if !allowed.is_empty() {
                let matched = ev.tags.iter().any(|t| {
                    t.first().is_some_and(|k| k == tag_key)
                        && t.get(1).is_some_and(|v| allowed.contains(&v.as_str()))
                });
                if !matched {
                    return false;
                }
            }
        }
    }
    true
}

#[derive(Default)]
struct MockNostrRelayStore {
    events: Vec<NostrEvent>,
    req_count: usize,
}

async fn handle_mock_nostr_conn(mut stream: TcpStream, store: Arc<Mutex<MockNostrRelayStore>>) {
    if ws_server_handshake(&mut stream).await.is_err() {
        return;
    }
    while let Some((opcode, payload)) = ws_read_frame(&mut stream).await {
        match opcode {
            0x01 => {
                let Ok(text) = String::from_utf8(payload) else {
                    continue;
                };
                let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) else {
                    continue;
                };
                let Some(arr) = val.as_array() else {
                    continue;
                };
                let Some(msg_type) = arr.first().and_then(serde_json::Value::as_str) else {
                    continue;
                };
                match msg_type {
                    "EVENT" => {
                        if let Some(ev_val) = arr.get(1)
                            && let Ok(ev) = serde_json::from_value::<NostrEvent>(ev_val.clone())
                        {
                            let id = ev.id.clone();
                            if let Ok(mut guard) = store.lock()
                                && !guard.events.iter().any(|e| e.id == ev.id)
                            {
                                guard.events.push(ev);
                            }
                            let ok_msg = serde_json::json!(["OK", id, true, ""]).to_string();
                            let _ = ws_write_frame(&mut stream, 0x01, ok_msg.as_bytes()).await;
                        }
                    }
                    "REQ" => {
                        let Some(sub_id) = arr.get(1).and_then(serde_json::Value::as_str) else {
                            continue;
                        };
                        let filters = &arr[2..];
                        let matching: Vec<NostrEvent> = if let Ok(mut guard) = store.lock() {
                            guard.req_count = guard.req_count.saturating_add(1);
                            guard
                                .events
                                .iter()
                                .filter(|ev| {
                                    filters.is_empty()
                                        || filters.iter().any(|f| event_matches_filter(ev, f))
                                })
                                .cloned()
                                .collect()
                        } else {
                            Vec::new()
                        };
                        for ev in matching {
                            let ev_msg = serde_json::json!(["EVENT", sub_id, ev]).to_string();
                            if ws_write_frame(&mut stream, 0x01, ev_msg.as_bytes())
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                        let eose = serde_json::json!(["EOSE", sub_id]).to_string();
                        let _ = ws_write_frame(&mut stream, 0x01, eose.as_bytes()).await;
                    }
                    _ => {}
                }
            }
            0x08 => {
                let _ = ws_write_frame(&mut stream, 0x08, &[]).await;
                break;
            }
            0x09 => {
                let _ = ws_write_frame(&mut stream, 0x0A, &payload).await;
            }
            _ => {}
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn live_adapters_nostr_30721_nat_signaling_and_udp_hole_punch_connects_host_and_guest() {
    let relay_rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("build mock relay tokio runtime");
    let store = Arc::new(Mutex::new(MockNostrRelayStore::default()));
    let relay_store = Arc::clone(&store);

    let (relay_addr, srv_handle) = relay_rt.block_on(async move {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock nostr relay");
        let addr = listener.local_addr().expect("relay local_addr");
        let handle = tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let st = Arc::clone(&relay_store);
                tokio::spawn(handle_mock_nostr_conn(stream, st));
            }
        });
        (addr, handle)
    });
    let relay_url = format!("ws://{relay_addr}");

    // Bind a local UDP sniffer socket that will stand in as the stale/NAT-blocked address inside
    // the ticket: Guest's initial `send_udp_hole_punch_burst` MUST hit this socket with valid
    // `RWPUNCH1` packets, while Host's REAL QUIC address is ONLY discoverable via Host's Nostr
    // kind `30721` `PunchAnswer`!
    let observer_sock = UdpSocket::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .expect("bind UDP punch observer");
    observer_sock
        .set_nonblocking(true)
        .expect("set observer nonblocking");
    let observer_addr = observer_sock.local_addr().expect("observer local_addr");

    let map = build_tactical_arena(
        "nat_punch_arena",
        "NAT Punch Arena",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mod_hash = [0x42_u8; 32];

    let mut host = NetBridge::new(vec![relay_url.clone()], &map, mod_hash);
    host.stun_enabled = false;
    host.set_callsign("HostRelay");

    let mut guest = NetBridge::new(vec![relay_url.clone()], &map, mod_hash);
    guest.stun_enabled = false;
    guest.set_callsign("GuestRelay");

    // 1. Host starts NostrP2p room -> publishes kind 30720 lobby + initial kind 30721 signal and
    //    spawns the background `adapters.rs` kind 30721 NAT responder loop!
    let host_ticket_rw1 = host
        .host_room(P2pMode::NostrP2p, &map, mod_hash)
        .expect("host_room NostrP2p");

    let wait_pub = Instant::now();
    let mut saw_30720 = false;
    let mut saw_host_30721 = false;
    while wait_pub.elapsed() < Duration::from_secs(4) {
        host.poll_network_events();
        if let Ok(guard) = store.lock() {
            saw_30720 = guard
                .events
                .iter()
                .any(|e| e.kind == NOSTR_KIND_LOBBY_ANNOUNCEMENT);
            saw_host_30721 = guard
                .events
                .iter()
                .any(|e| e.kind == NOSTR_KIND_NAT_SIGNAL_ENVELOPE);
        }
        if saw_30720 && saw_host_30721 && host.last_nostr_error.is_none() {
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(
        saw_30720,
        "Host must publish kind 30720 lobby to Nostr relay"
    );
    assert!(
        saw_host_30721,
        "Host must publish initial kind 30721 NAT signal to Nostr relay"
    );

    // 2. Guest discovers Host's live room from our local mock Nostr WebSocket relay!
    guest.refresh_discovery(&map, mod_hash);
    let wait_disc = Instant::now();
    while wait_disc.elapsed() < Duration::from_secs(3) {
        guest.poll_network_events();
        if guest
            .nostr_lobbies
            .iter()
            .any(|l| l.room_code == host.host_room_code)
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(
        guest
            .nostr_lobbies
            .iter()
            .any(|l| l.room_code == host.host_room_code),
        "Guest must discover Host's room via mock Nostr relay"
    );

    // 3. Replace `direct_addrs` in the ticket with ONLY `observer_addr` so Guest CANNOT connect
    //    directly from the ticket — it MUST receive Host's real QUIC endpoint via kind 30721
    //    `PunchAnswer` from Host's `adapters.rs` responder loop!
    let mut mutated_ticket = RoomTicket::decode_rw1(&host_ticket_rw1).expect("decode host ticket");
    assert_eq!(mutated_ticket.mode, P2pMode::NostrP2p);
    assert_eq!(mutated_ticket.nostr_relays, vec![relay_url]);
    mutated_ticket.direct_addrs = vec![observer_addr.to_string()];
    let mutated_rw1 = mutated_ticket.encode_rw1().expect("re-encode ticket");

    guest
        .start_connect_to_ticket(
            &mutated_rw1,
            map.content_hash,
            mod_hash,
            Some(map.id.clone()),
            Duration::from_secs(6),
        )
        .expect("start_connect_to_ticket");

    let expected_guest_punch_pkt =
        encode_udp_punch_packet(&host.host_room_code, guest.local_peer, 0);
    let mut observed_punch_packets = 0_usize;
    let mut recv_buf = [0_u8; 256];

    let connect_deadline = Instant::now() + Duration::from_secs(8);
    while Instant::now() < connect_deadline {
        host.poll_network_events();
        guest.poll_network_events();

        while let Ok((n, _src)) = observer_sock.recv_from(&mut recv_buf) {
            if n >= UDP_PUNCH_MAGIC.len() && recv_buf[..UDP_PUNCH_MAGIC.len()] == UDP_PUNCH_MAGIC {
                observed_punch_packets += 1;
                if observed_punch_packets == 1 {
                    assert_eq!(
                        &recv_buf[..n],
                        expected_guest_punch_pkt.as_slice(),
                        "first UDP punch datagram must carry exact RWPUNCH1 payload for room + guest peer"
                    );
                }
            }
        }

        if host.is_p2p_connected() && guest.is_p2p_connected() {
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }

    // Drain any trailing UDP punch datagrams
    while let Ok((n, _src)) = observer_sock.recv_from(&mut recv_buf) {
        if n >= UDP_PUNCH_MAGIC.len() && recv_buf[..UDP_PUNCH_MAGIC.len()] == UDP_PUNCH_MAGIC {
            observed_punch_packets += 1;
        }
    }

    assert!(
        observed_punch_packets >= 1,
        "Guest adapters.rs must fire real RWPUNCH1 UDP hole-punch burst packets (observed {observed_punch_packets})"
    );
    assert!(
        guest.is_p2p_connected(),
        "Guest failed to connect via Nostr 30721 PunchAnswer endpoint discovery: status='{}'",
        guest.status_message
    );
    assert!(
        host.is_p2p_connected(),
        "Host failed to accept Guest after Nostr 30721 NAT punch loop: status='{}'",
        host.status_message
    );

    // 4. Verify the mock Nostr relay observed the full bidirectional kind 30721 exchange:
    //    - Guest ReflexiveCandidate -> Host
    //    - Host PunchAnswer -> Guest (carrying Host's real QUIC endpoint!)
    let (saw_guest_offer, saw_host_answer, req_count) = {
        let guard = store.lock().expect("lock relay store");
        let mut guest_offer = false;
        let mut host_answer = false;
        for ev in &guard.events {
            if ev.kind == NOSTR_KIND_NAT_SIGNAL_ENVELOPE
                && let Ok(sig) = parse_nat_signal(ev)
            {
                if sig.room_code == host.host_room_code
                    && sig.from_peer == guest.local_peer
                    && sig.to_peer == host.local_peer
                    && sig.kind == NatSignalKind::ReflexiveCandidate
                {
                    guest_offer = true;
                }
                if sig.room_code == host.host_room_code
                    && sig.from_peer == host.local_peer
                    && sig.to_peer == guest.local_peer
                    && sig.kind == NatSignalKind::PunchAnswer
                    && !sig.endpoints.is_empty()
                {
                    host_answer = true;
                }
            }
        }
        (guest_offer, host_answer, guard.req_count)
    };
    assert!(
        saw_guest_offer,
        "mock Nostr relay must observe Guest's signed kind 30721 ReflexiveCandidate to Host"
    );
    assert!(
        saw_host_answer,
        "mock Nostr relay must observe Host's signed kind 30721 PunchAnswer to Guest"
    );
    assert!(
        req_count >= 2,
        "both Host and Guest must issue live NIP-01 REQ poll_nat_signals queries (saw {req_count})"
    );

    guest.disconnect_p2p();
    host.disconnect_p2p();
    srv_handle.abort();
}
