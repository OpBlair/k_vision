import asyncio
import datetime
import ipaddress
import json
import os
import socket
import ssl

from aiohttp import WSMsgType, web
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from analyzer import PythonVideoAnalyzer

CERT_FILE = "cert.pem"
KEY_FILE = "key.pem"
clients = set()
analyzer = PythonVideoAnalyzer(model_path="yolov8n.pt", conf=0.35)


def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def ensure_self_signed_cert(local_ip):
    if os.path.exists(CERT_FILE) and os.path.exists(KEY_FILE):
        return

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, local_ip),
    ])

    alt_names = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
    ]
    if local_ip != "127.0.0.1":
        alt_names.append(x509.IPAddress(ipaddress.IPv4Address(local_ip)))

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.now(datetime.timezone.utc))
        .not_valid_after(
            datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=365)
        )
        .add_extension(x509.SubjectAlternativeName(alt_names), critical=False)
        .sign(key, hashes.SHA256())
    )

    with open(KEY_FILE, "wb") as f:
        f.write(key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        ))
    with open(CERT_FILE, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))


async def serve_phone(request):
    return web.FileResponse("phone.html")


async def serve_laptop(request):
    return web.FileResponse("laptop.html")


async def serve_favicon(request):
    return web.Response(status=204)


async def websocket_handler(request):
    ws = web.WebSocketResponse(max_msg_size=10 * 1024 * 1024)
    await ws.prepare(request)
    clients.add(ws)
    print(f"[+] Client connected ({len(clients)} active)")

    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                try:
                    payload = json.loads(msg.data)
                except Exception:
                    continue

                if payload.get("type") == "frame" and payload.get("data"):
                    result = await asyncio.to_thread(
                        analyzer.analyze_base64_jpeg, payload["data"]
                    )
                    if not ws.closed:
                        await ws.send_json(result)
                    continue

                for peer in list(clients):
                    if peer is not ws and not peer.closed:
                        await peer.send_str(msg.data)
    finally:
        clients.discard(ws)
        print(f"[-] Client disconnected ({len(clients)} active)")

    return ws


if __name__ == "__main__":
    local_ip = get_local_ip()
    ensure_self_signed_cert(local_ip)

    ssl_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ssl_ctx.load_cert_chain(CERT_FILE, KEY_FILE)

    app = web.Application()
    app.router.add_get("/", serve_phone)
    app.router.add_get("/phone", serve_phone)
    app.router.add_get("/laptop", serve_laptop)
    app.router.add_get("/favicon.ico", serve_favicon)
    app.router.add_get("/ws", websocket_handler)

    print("\n=== WebRTC Camera Bridge Running ===")
    print(f"1. Open on LAPTOP first : https://localhost:8443/laptop")
    print(f"2. Open on PHONE second : https://{local_ip}:8443/phone\n")

    web.run_app(app, host="0.0.0.0", port=8443, ssl_context=ssl_ctx, print=None)